"""
Config-driven GraphPFN fine-tuning on PyG's Reddit2, with run logging and best-model checkpointing.
Same layout and conventions as train_gat_reddit2.py.

Usage:
    python train_graphpfn_reddit2.py --config config_graphpfn.yaml

Any value set to "???" in the config is treated as "you must choose this" and the
script refuses to start until it is filled in. Nothing is defaulted for you.

Each run writes to <output.dir>/<run_name>/:
    train.log    everything printed to the console
    config.yaml  the exact config used
    metrics.csv  per-epoch losses and accuracies
    best.pt      checkpoint from the epoch with the best validation accuracy
    best_lora.pt (LoRA runs only) just the trainable LoRA weights from the same epoch

LoRA
----
Set the `lora` section of the config to fine-tune with LoRA (see lora.py); set `lora: null`
for full fine-tuning. With LoRA, the original weights are frozen and only the low-rank
adapters (plus anything matching `train_also`) are trained. best.pt then holds the full
state_dict with LoRA-wrapped layer names (e.g. `...q_proj.base.weight`), so to reload it,
build the model, call add_lora() with the same settings, then load_state_dict().

How context (C) and query (Q) nodes are chosen
----------------------------------------------
Each NeighborLoader batch is a sampled subgraph around `batch_size` seed nodes, converted
to a DGL graph for GraphPFN.

  Training:   every train-mask node in the subgraph gets one random bit. With probability
              p it is context (its label is given to the model); otherwise it is a query
              candidate. Loss is computed on seed nodes that are queries. Val and test nodes
              are never context, so their labels are never used.
              p = |train| / (|train| + |test|) unless `context_fraction` is set.

  Evaluation: C = every train-mask node in the subgraph (all training labels are known at
              test time), Q = the seed nodes (val or test). Seeds whose subgraph holds no
              training node can't be predicted; they are counted as wrong so the scored
              node set matches train_gat_reddit2.py exactly.

Assumptions about the graphpfn API (its docs don't settle these; check if something fails):
  - forward(graph, features, y_train, train_mask, task_type) returns [n_nodes, n_classes].
    Whether that is logits or probabilities isn't documented, so as_log_probs() detects it.
  - y_train is passed as float32, matching how graphpfn's GraphDataset stores targets.
  - forward() does no feature preprocessing (predict_icl does). This script standardizes
    and optionally PCA-projects features itself; graphpfn's own pipeline uses quantile
    transforms, so results may differ slightly from predict_icl/predict_ft.
"""
import argparse
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List
import pandas as pd

import dgl
import torch
import torch.nn.functional as F
import yaml
from graphpfn import GraphPFN
from torch_geometric.datasets import Reddit2
from torch_geometric.loader import NeighborLoader

from lora import add_lora, check_lora_grads, count_params, list_linear_layers, lora_state_dict

REQUIRED = "???"
logger = logging.getLogger("train")
_OUTPUT_KIND = None  # set on the first forward pass: "logits" or "probabilities"


# ---------------------------------------------------------------------------
# Config handling
# ---------------------------------------------------------------------------
def load_config(path: str) -> Dict[str, Any]:
    with open(path) as f:
        cfg = yaml.safe_load(f)

    unset = find_unset(cfg)
    if unset:
        raise ValueError(
            "These config values are still '???' and must be set:\n  " + "\n  ".join(unset)
        )
    return cfg


def find_unset(node: Any, prefix: str = "") -> List[str]:
    """Return dotted paths of every value equal to REQUIRED."""
    if isinstance(node, dict):
        return [p for k, v in node.items() for p in find_unset(v, f"{prefix}{k}.")]
    if isinstance(node, list):
        return [p for i, v in enumerate(node) for p in find_unset(v, f"{prefix}{i}.")]
    return [prefix.rstrip(".")] if node == REQUIRED else []


# ---------------------------------------------------------------------------
# Run directory + logging
# ---------------------------------------------------------------------------
def setup_run(cfg: Dict[str, Any], cfg_path: str) -> Path:
    """Create the run directory, attach console + file log handlers, and save the config."""
    out_dir = cfg["out_dir"]
    p_cfg_path = Path(cfg_path)
    run_name = p_cfg_path.parts[-1].replace(p_cfg_path.suffix, "") + "_" + datetime.now().strftime("%Y_%m_%d_%H_%M_%S")
    run_dir = Path(out_dir) / run_name
    run_dir.mkdir(parents=True, exist_ok=False)  # refuse to overwrite an existing run

    fmt = logging.Formatter("%(asctime)s | %(levelname)s | %(message)s")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()
    for handler in (logging.StreamHandler(), logging.FileHandler(run_dir / "train.log")):
        handler.setFormatter(fmt)
        logger.addHandler(handler)

    with open(run_dir / "config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)
    return run_dir


# ---------------------------------------------------------------------------
# Builders
# ---------------------------------------------------------------------------
def build_loaders(data, cfg: Dict[str, Any]):
    d = cfg["data"]
    common = dict(num_neighbors=d["num_neighbors"], batch_size=d["batch_size"])
    extra = {k: d[k] for k in ("num_workers",) if k in d}  # optional passthroughs

    return (
        NeighborLoader(data, input_nodes=data.train_mask, shuffle=True, **common, **extra),
        NeighborLoader(data, input_nodes=data.val_mask, **common, **extra),
        NeighborLoader(data, input_nodes=data.test_mask, **common, **extra),
    )


def build_model(cfg: Dict[str, Any], in_dim: int, out_dim: int, device: torch.device) -> torch.nn.Module:
    """Load pretrained GraphPFN. `model.checkpoint: null` uses graphpfn's default checkpoint."""
    m = cfg["model"]
    kwargs = dict(
        n_features=in_dim,
        n_classes=out_dim,
        device=str(device),
        ensemble_kwargs={"n_members": m["n_members"]},
    )
    if m.get("checkpoint"):
        kwargs["checkpoint"] = m["checkpoint"]
    return GraphPFN.from_pretrained(**kwargs)


def build_optimizer(cfg: Dict[str, Any], model: torch.nn.Module) -> torch.optim.Optimizer:
    """Only trainable parameters, so frozen weights under LoRA get no optimizer state."""
    o = cfg["optimizer"]
    cls = getattr(torch.optim, o["name"])
    params = [p for p in model.parameters() if p.requires_grad]
    return cls(params, **(o.get("kwargs") or {}))


def apply_lora(cfg: Dict[str, Any], model: torch.nn.Module) -> bool:
    """Wrap the model's nn.Linear layers per the `lora` config section. Returns True if applied."""
    lc = cfg.get("lora")
    if not lc:
        logger.info("LoRA: off (full fine-tuning)")
        return False

    all_linear = list_linear_layers(model)
    total_before, _ = count_params(model)
    wrapped = add_lora(
        model,
        targets=lc["targets"],
        rank=lc["rank"],
        alpha=lc["alpha"],
        dropout=lc.get("dropout", 0.0),
        train_also=lc.get("train_also"),
    )
    trainable, total = count_params(model)

    logger.info("LoRA: model has %d nn.Linear layers; %d match targets=%r and were wrapped",
                len(all_linear), len(wrapped), lc["targets"])
    for name in wrapped:
        logger.info("LoRA:   wrapped %s", name)
    logger.info("LoRA: rank %d | alpha %s | dropout %s | train_also %r",
                lc["rank"], lc["alpha"], lc.get("dropout", 0.0), lc.get("train_also"))
    logger.info("LoRA: trainable params %d of %d (%.3f%%), down from %d before LoRA",
                trainable, total, 100 * trainable / total, total_before)
    return True


def build_scheduler(cfg: Dict[str, Any], optimizer: torch.optim.Optimizer):
    """Optional. Returns None if `scheduler` is null/absent in the config."""
    s = cfg.get("scheduler")
    if not s:
        return None
    cls = getattr(torch.optim.lr_scheduler, s["name"])
    return cls(optimizer, **(s.get("kwargs") or {}))


# ---------------------------------------------------------------------------
# Checkpointing
# ---------------------------------------------------------------------------
def save_checkpoint(model: torch.nn.Module, path: Path, **meta) -> None:
    """Use the model's own save() if it has one, else fall back to a state_dict-only file."""
    if hasattr(model, "save"):
        model.save(path, **meta)
    else:
        torch.save({"state_dict": model.state_dict(), **meta}, path)


# ---------------------------------------------------------------------------
# GraphPFN helpers
# ---------------------------------------------------------------------------
def fit_pca(x_train: torch.Tensor, k: int):
    """Exact PCA fitted on training nodes only. Returns (mean, projection [d, k])."""
    mean = x_train.mean(dim=0)
    xc = x_train - mean
    cov = xc.T @ xc / (xc.size(0) - 1)
    _, eigvecs = torch.linalg.eigh(cov)  # ascending eigenvalues
    return mean, eigvecs[:, -k:].flip(-1)


def to_dgl(batch, device) -> dgl.DGLGraph:
    """Convert a sampled PyG subgraph to DGL. Node i in DGL is node i in the batch."""
    src, dst = batch.edge_index.cpu()
    g = dgl.graph((src, dst), num_nodes=batch.num_nodes)
    # NeighborLoader keeps only sampled edges pointing toward each target node. Reddit2
    # itself is undirected, so restore both directions (this also drops duplicate edges).
    g = dgl.to_bidirected(g)
    return g.to(device)


def as_log_probs(out: torch.Tensor) -> torch.Tensor:
    """graphpfn doesn't document whether forward() returns logits or probabilities."""
    global _OUTPUT_KIND
    out = out.float()
    looks_like_probs = bool(out.min() >= 0) and torch.allclose(
        out.sum(dim=-1), torch.ones_like(out[:, 0]), atol=1e-3
    )
    kind = "probabilities" if looks_like_probs else "logits"
    if _OUTPUT_KIND is None:
        _OUTPUT_KIND = kind
        logger.info("GraphPFN forward() output looks like %s", kind)
    elif kind != _OUTPUT_KIND:
        logger.warning("GraphPFN output looked like %s earlier but %s now", _OUTPUT_KIND, kind)
    return torch.log(out.clamp_min(1e-12)) if looks_like_probs else F.log_softmax(out, dim=-1)


def pfn_forward(model, batch, context, device):
    """Run GraphPFN on one subgraph with `context` nodes' labels given. Returns log-probs per node."""
    out = model(
        graph=to_dgl(batch, device),
        features=batch.x,
        y_train=batch.y[context].float(),  # float targets, matching graphpfn's GraphDataset
        train_mask=context,
        task_type="multiclass",
    )
    return as_log_probs(out)


# ---------------------------------------------------------------------------
# Train / eval
# ---------------------------------------------------------------------------
def train(model, loader, optimizer, device, context_frac, gen, amp, check_lora=False):
    model.train()
    total_loss, total_examples = 0.0, 0

    for batch in loader:
        batch = batch.to(device)
        n, bs = batch.num_nodes, batch.batch_size
        labeled = batch.train_mask  # only training labels may be used, as context or query

        # One random bit per node: 1 -> context, 0 -> query candidate. C and Q are disjoint.
        bits = (torch.rand(n, generator=gen) < context_frac).to(device)
        context = labeled & bits
        # Only the first `batch_size` nodes are the seed nodes; the rest are sampled
        # neighbors included for message passing. Loss is computed on seed queries only.
        query = torch.zeros(n, dtype=torch.bool, device=device)
        query[:bs] = labeled[:bs] & ~bits[:bs]
        if not context.any() or not query.any():
            continue

        optimizer.zero_grad()
        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            log_probs = pfn_forward(model, batch, context, device)
        if not log_probs.requires_grad:
            raise RuntimeError(
                "GraphPFN.forward() returned a tensor without gradients, so it can't be "
                "fine-tuned this way. Use graphpfn's train_step_forward or predict_ft instead."
            )
        loss = F.nll_loss(log_probs[query], batch.y[query])

        loss.backward()

        # Once, after the first backward pass: LoRA layers that got no gradient are never
        # called as modules by the model's forward, so LoRA does nothing there.
        if check_lora:
            check_lora = False
            missed = check_lora_grads(model)
            n_lora = sum(1 for m in model.modules() if type(m).__name__ == "LoRALinear")
            if missed and len(missed) == n_lora:
                raise RuntimeError(
                    f"None of the {n_lora} LoRA-wrapped layers received a gradient, so LoRA has "
                    "no effect. The model bypasses these modules; choose different `lora.targets`."
                )
            if missed:
                logger.warning("LoRA: %d of %d wrapped layers got no gradient (no effect): %s",
                               len(missed), n_lora, missed)
            else:
                logger.info("LoRA: all %d wrapped layers received gradients", n_lora)

        optimizer.step()

        n_query = int(query.sum())
        total_loss += float(loss.detach().cpu().item()) * n_query
        total_examples += n_query

    return total_loss / total_examples if total_examples else float("nan")


@torch.no_grad()
def evaluate(model, loader, device, num_classes, amp):
    """Returns (mean cross-entropy loss, accuracy) over every seed node in `loader`."""
    model.eval()
    total_loss, correct, total, no_context = 0.0, 0, 0, 0

    for batch in loader:
        batch = batch.to(device)
        bs = batch.batch_size
        y = batch.y[:bs]

        context = batch.train_mask.clone()  # all training labels in the subgraph
        context[:bs] = False  # seeds are val/test nodes; explicit so they are never context
        if not context.any():
            # No labeled node to learn from: count as wrong with uniform-guess loss.
            total_loss += bs * float(torch.log(torch.tensor(float(num_classes))))
            total += bs
            no_context += bs
            continue

        with torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp):
            log_probs = pfn_forward(model, batch, context, device)[:bs]
        pred = log_probs.argmax(dim=-1)

        # Sum (not mean) so the last, smaller batch is weighted correctly.
        total_loss += float(F.nll_loss(log_probs, y, reduction="sum"))
        correct += int((pred == y).sum())
        total += bs

    if no_context:
        logger.warning("%d seed nodes had no training node in their subgraph; counted as wrong", no_context)
    return total_loss / total, correct / total


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True, help="path to a YAML config")
    args = parser.parse_args()
    cfg = load_config(args.config)

    run_dir = setup_run(cfg, args.config)
    best_path = run_dir / "best.pt"
    logger.info("Run directory: %s", run_dir)

    # metric csv
    metric_path = run_dir / "metrics.csv"
    d_metrics = {
        "epoch": list(),
        "train_loss": list(),
        "validation_loss": list(),
        "test_loss_at_best": list(),
        "validation_acc": list(),
        "test_acc_at_best": list()
    }

    seed = cfg.get("seed")
    if seed is not None:
        torch.manual_seed(seed)
    # Separate generator for the C/Q bits, so the split is reproducible on its own.
    mask_gen = torch.Generator().manual_seed(seed if seed is not None else 0)

    device_cfg = cfg.get("device", "auto")
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if device_cfg == "auto" else device_cfg
    )
    amp = bool(cfg.get("amp", False))

    dataset = Reddit2(root=cfg["data"]["root"])
    data = dataset[0]  # single graph with train_mask / val_mask / test_mask

    # normalize dataset
    if cfg.get("norm", False):
        mean = data.x[data.train_mask].mean()
        std = data.x[data.train_mask].std()
        data.x = (data.x - mean) / std
    elif cfg.get("norm_by_feature", False):
        mean = data.x[data.train_mask].mean(dim=0)
        std = data.x[data.train_mask].std(dim=0)
        data.x = (data.x - mean) / std

    # optional PCA, fitted on training nodes only
    pca_dim = cfg["data"].get("pca_dim")
    if pca_dim:
        pca_mean, proj = fit_pca(data.x[data.train_mask], pca_dim)
        data.x = (data.x - pca_mean) @ proj
        logger.info("PCA: %d -> %d features", proj.size(0), pca_dim)

    logger.info("Dataset info: %s", data)

    # Accuracy of guessing uniformly at random. Assumes balanced classes; with
    # imbalanced classes, always predicting the majority class can beat this.
    num_classes = dataset.num_classes
    chance_acc = 1.0 / num_classes
    logger.info("Classes: %d | random-chance accuracy: %.4f", num_classes, chance_acc)

    # Fraction of training nodes used as context in each training subgraph.
    n_train, n_test = int(data.train_mask.sum()), int(data.test_mask.sum())
    context_frac = cfg.get("context_fraction")
    if context_frac is None:
        context_frac = n_train / (n_train + n_test)
        logger.info("Context fraction: %.4f (= %d train / (%d train + %d test))",
                    context_frac, n_train, n_train, n_test)
    else:
        logger.info("Context fraction: %.4f (from config)", context_frac)

    train_loader, val_loader, test_loader = build_loaders(data, cfg)

    model = build_model(cfg, in_dim=data.x.size(1), out_dim=num_classes, device=device).to(device)
    use_lora = apply_lora(cfg, model)  # after .to(device), so the adapters are created on it
    optimizer = build_optimizer(cfg, model)
    scheduler = build_scheduler(cfg, optimizer)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Device: %s | model: %s | trainable params: %d | amp: %s",
                device, type(model).__name__, n_params, amp)
    if not hasattr(model, "save"):
        logger.warning("Model has no save() method; checkpoints will hold the state_dict only.")

    num_epochs = cfg["training"]["num_epochs"]
    best_val_acc, test_acc_at_best_val, best_epoch = 0.0, 0.0, 0
    test_loss_at_best = float("nan")

    for epoch in range(1, num_epochs + 1):
        start = time.perf_counter()
        loss = train(model, train_loader, optimizer, device, context_frac, mask_gen, amp,
                     check_lora=use_lora and epoch == 1)
        val_loss, val_acc = evaluate(model, val_loader, device, num_classes, amp)

        improved = val_acc > best_val_acc
        if improved:
            best_val_acc, best_epoch = val_acc, epoch
            test_loss_at_best, test_acc_at_best_val = evaluate(model, test_loader, device, num_classes, amp)
            save_checkpoint(
                model,
                best_path,
                epoch=epoch,
                val_acc=val_acc,
                test_acc=test_acc_at_best_val,
                config=cfg,
            )
            if use_lora:
                torch.save(
                    {"lora_state_dict": lora_state_dict(model), "epoch": epoch,
                     "val_acc": val_acc, "test_acc": test_acc_at_best_val, "config": cfg},
                    run_dir / "best_lora.pt",
                )

        lr = optimizer.param_groups[0]["lr"]  # lr used during this epoch

        # Step once per epoch, after the optimizer has stepped for the whole epoch.
        if scheduler is not None:
            if isinstance(scheduler, torch.optim.lr_scheduler.ReduceLROnPlateau):
                scheduler.step(val_acc)  # needs a metric; set mode accordingly in kwargs
            else:
                scheduler.step()

        logger.info(
            "Epoch %03d/%03d | lr %.2e | train loss %.4f | val loss %.4f | val acc %.4f (chance %.4f) | test@best-val %.4f | %.1fs%s",
            epoch,
            num_epochs,
            lr,
            loss,
            val_loss,
            val_acc,
            chance_acc,
            test_acc_at_best_val,
            time.perf_counter() - start,
            " | saved best" if improved else "",
        )

        # save metrics
        d_metrics["epoch"].append(epoch)
        d_metrics["train_loss"].append(loss)
        d_metrics["validation_loss"].append(val_loss)
        d_metrics["test_loss_at_best"].append(test_loss_at_best)
        d_metrics["validation_acc"].append(val_acc)
        d_metrics["test_acc_at_best"].append(test_acc_at_best_val)
        pd.DataFrame(d_metrics).to_csv(metric_path, index=False)

    logger.info(
        "Done. Best val %.4f (chance %.4f) at epoch %d (test %.4f). Checkpoint: %s",
        best_val_acc,
        chance_acc,
        best_epoch,
        test_acc_at_best_val,
        best_path,
    )


if __name__ == "__main__":
    main()