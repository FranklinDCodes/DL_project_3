"""
Config-driven GAT training on PyG's Reddit2, with run logging and best-model checkpointing.

Usage:
    python train_gat_reddit2.py --config config.yaml

Any value set to "???" in the config is treated as "you must choose this" and the
script refuses to start until it is filled in. Nothing is defaulted for you.

Each run writes to <output.dir>/<run_name>/:
    train.log    everything printed to the console
    config.yaml  the exact config used
    best.pt      checkpoint from the epoch with the best validation accuracy
"""
import argparse
import importlib
import logging
import time
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Tuple
import pandas as pd

import torch
import torch.nn.functional as F
import yaml
from torch_geometric.datasets import Reddit2
from torch_geometric.loader import NeighborLoader
import model as model_module

REQUIRED = "???"
logger = logging.getLogger("train")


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


def resolve_model_class(name: str):
    """A bare name is looked up in torch_geometric.nn.models; a dotted path is imported."""

    return getattr(model_module, name)


def build_model(cfg: Dict[str, Any], in_dim: int, out_dim: int) -> torch.nn.Module:
    """
    Resolves `model.name`, injects the dataset's in/out dims under the argument names
    given in the config, and passes `model.kwargs` as-is.
    """
    m = cfg["model"]
    cls = resolve_model_class(m["name"])
    kwargs = dict(m.get("kwargs") or {})
    kwargs[m["in_dim_arg"]] = in_dim
    kwargs[m["out_dim_arg"]] = out_dim
    return cls(**kwargs)


def build_optimizer(cfg: Dict[str, Any], model: torch.nn.Module) -> torch.optim.Optimizer:
    o = cfg["optimizer"]
    cls = getattr(torch.optim, o["name"])
    return cls(model.parameters(), **(o.get("kwargs") or {}))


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
# Train / eval
# ---------------------------------------------------------------------------
def train(model, loader, optimizer, device):
    model.train()
    total_loss, total_examples = 0.0, 0

    for batch in loader:
        batch = batch.to(device)
        optimizer.zero_grad()

        # Only the first `batch_size` nodes are the seed nodes; the rest are
        # sampled neighbors included for message passing.
        out = model(batch.x, batch.edge_index)[: batch.batch_size]
        loss = F.cross_entropy(out, batch.y[: batch.batch_size])

        loss.backward()
        optimizer.step()

        total_loss += float(loss.detach().cpu().item()) * batch.batch_size
        total_examples += batch.batch_size

    return total_loss / total_examples


@torch.no_grad()
def evaluate(model, loader, device):
    """Returns (mean cross-entropy loss, accuracy) over every seed node in `loader`."""
    model.eval()
    total_loss, correct, total = 0.0, 0, 0

    for batch in loader:
        batch = batch.to(device)
        out = model(batch.x, batch.edge_index)[: batch.batch_size]
        y = batch.y[: batch.batch_size]
        pred = out.argmax(dim=-1)

        # Sum (not mean) so the last, smaller batch is weighted correctly.
        total_loss += float(F.cross_entropy(out, y, reduction="sum"))
        correct += int((pred == y).sum())
        total += batch.batch_size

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

    device_cfg = cfg.get("device", "auto")
    device = torch.device(
        ("cuda" if torch.cuda.is_available() else "cpu") if device_cfg == "auto" else device_cfg
    )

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

    logger.info("Dataset info: %s", data)

    # Accuracy of guessing uniformly at random. Assumes balanced classes; with
    # imbalanced classes, always predicting the majority class can beat this.
    num_classes = dataset.num_classes
    chance_acc = 1.0 / num_classes
    logger.info("Classes: %d | random-chance accuracy: %.4f", num_classes, chance_acc)

    train_loader, val_loader, test_loader = build_loaders(data, cfg)

    model = build_model(cfg, in_dim=dataset.num_features, out_dim=num_classes).to(device)
    model.to(device)
    optimizer = build_optimizer(cfg, model)
    scheduler = build_scheduler(cfg, optimizer)

    n_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    logger.info("Device: %s | model: %s | trainable params: %d", device, type(model).__name__, n_params)
    if not hasattr(model, "save"):
        logger.warning("Model has no save() method; checkpoints will hold the state_dict only.")

    num_epochs = cfg["training"]["num_epochs"]
    best_val_acc, test_acc_at_best_val, best_epoch = 0.0, 0.0, 0

    for epoch in range(1, num_epochs + 1):
        start = time.perf_counter()
        loss = train(model, train_loader, optimizer, device)
        val_loss, val_acc = evaluate(model, val_loader, device)

        improved = val_acc > best_val_acc
        if improved:
            best_val_acc, best_epoch = val_acc, epoch
            test_loss_at_best, test_acc_at_best_val = evaluate(model, test_loader, device)
            save_checkpoint(
                model,
                best_path,
                epoch=epoch,
                val_acc=val_acc,
                test_acc=test_acc_at_best_val,
                config=cfg,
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