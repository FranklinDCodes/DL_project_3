"""
Minimal LoRA for any PyTorch model (no peft dependency).

Wraps selected nn.Linear layers as  y = W x + (alpha / r) * B A x,  with W frozen and only
A, B trained. B starts at zero, so the wrapped model initially behaves exactly like the original.

Find layer names to target (loads GraphPFN with the Reddit2 + PCA-64 shapes):
    python lora.py                      # every nn.Linear, with shapes
    python lora.py --n-features 602     # if you run without PCA

Use in a training script:
    from lora import add_lora, lora_state_dict
    names = add_lora(model, targets=r"attn|mlp", rank=8, alpha=16)
    optimizer = AdamW([p for p in model.parameters() if p.requires_grad], lr=1e-4)

Caveat: LoRA only takes effect where the model calls the Linear module itself. Code that
reads `layer.weight` directly (e.g. F.linear(x, layer.weight), or nn.MultiheadAttention's
packed in_proj) bypasses it. check_lora_grads() after the first backward pass catches this.
"""
import argparse
import math
import re
from typing import Dict, List

import torch
import torch.nn as nn


class LoRALinear(nn.Module):
    def __init__(self, base: nn.Linear, rank: int, alpha: float, dropout: float = 0.0):
        super().__init__()
        self.base = base
        self.scaling = alpha / rank
        self.dropout = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        dev, dt = base.weight.device, base.weight.dtype
        self.lora_A = nn.Parameter(torch.empty(rank, base.in_features, device=dev, dtype=dt))
        self.lora_B = nn.Parameter(torch.zeros(base.out_features, rank, device=dev, dtype=dt))
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    # Some code reads these attributes off a Linear; forward them to the frozen layer.
    @property
    def weight(self):
        return self.base.weight

    @property
    def bias(self):
        return self.base.bias

    @property
    def in_features(self):
        return self.base.in_features

    @property
    def out_features(self):
        return self.base.out_features

    def forward(self, x):
        lora = (self.dropout(x) @ self.lora_A.T) @ self.lora_B.T
        return self.base(x) + lora * self.scaling


def list_linear_layers(model: nn.Module) -> List[str]:
    """Names and shapes of every nn.Linear, for choosing `targets`."""
    return [
        f"{name}  ({m.in_features} -> {m.out_features})"
        for name, m in model.named_modules()
        if isinstance(m, nn.Linear)
    ]


def add_lora(model: nn.Module, targets: str, rank: int = 8, alpha: float = 16,
             dropout: float = 0.0, train_also: str = None) -> List[str]:
    """
    Freeze the model, then wrap every nn.Linear whose full name matches the regex `targets`.
    `train_also`: optional regex of parameter names to leave trainable (e.g. a task head).
    Returns the wrapped layer names.
    """
    for p in model.parameters():
        p.requires_grad_(False)

    pattern = re.compile(targets)
    wrapped = []
    for parent_name, parent in list(model.named_modules()):
        for child_name, child in list(parent.named_children()):
            full = f"{parent_name}.{child_name}" if parent_name else child_name
            if isinstance(child, nn.Linear) and pattern.search(full):
                setattr(parent, child_name, LoRALinear(child, rank, alpha, dropout))
                wrapped.append(full)
    if not wrapped:
        raise ValueError(f"No nn.Linear matched targets={targets!r}. Run `python lora.py` to list them.")

    if train_also:
        keep = re.compile(train_also)
        for name, p in model.named_parameters():
            if keep.search(name):
                p.requires_grad_(True)
    return wrapped


def count_params(model: nn.Module):
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return trainable, total


def check_lora_grads(model: nn.Module) -> List[str]:
    """Call after the first loss.backward(). Returns wrapped layers that received no gradient,
    i.e. layers the model's forward never calls through the module (LoRA has no effect there)."""
    return [
        name for name, m in model.named_modules()
        if isinstance(m, LoRALinear) and m.lora_A.grad is None
    ]


def lora_state_dict(model: nn.Module) -> Dict[str, torch.Tensor]:
    """Only the trainable parameters: a few MB instead of the whole model."""
    return {n: p.detach().cpu() for n, p in model.named_parameters() if p.requires_grad}


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description="List GraphPFN's nn.Linear layers")
    ap.add_argument("--n-features", type=int, default=64)
    ap.add_argument("--n-classes", type=int, default=41)
    args = ap.parse_args()

    from graphpfn import GraphPFN

    m = GraphPFN.from_pretrained(n_features=args.n_features, n_classes=args.n_classes,
                                 device="cpu", ensemble_kwargs={"n_members": 1})
    layers = list_linear_layers(m)
    print(f"{len(layers)} nn.Linear layers:")
    print("\n".join(layers))
    other = sorted({type(mod).__name__ for mod in m.modules()} & {"MultiheadAttention"})
    if other:
        print(f"\nNote: model also uses {other}; their packed input projections are not nn.Linear.")