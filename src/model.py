"""
Single-stream version of the ClimateSent-GAT attention stack (arXiv:2407.07038), plain PyTorch.

With one input feature matrix x [N, in_dim]:

  e_ij     = ELU( a^T [ W_tgt h_i || W_src h_j ] )
  alpha_ij = softmax_j( e_ij )                      # over j in N(i)
  h_i'     = ||_{k=1..K} ELU( sum_j alpha_ij^k W_src^k h_j )

Edge convention (same as PyG): edge_index[0] = source j, edge_index[1] = target i,
so messages flow j -> i.
"""
from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


def segment_softmax(scores: torch.Tensor, index: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Softmax over `scores` [E, H], normalised across all edges sharing the same target (`index` [E])."""
    num_heads = scores.size(1)
    idx = index.unsqueeze(-1).expand(-1, num_heads)

    max_per_node = scores.new_full((num_nodes, num_heads), float("-inf"))
    max_per_node = max_per_node.scatter_reduce(0, idx, scores, reduce="amax", include_self=True)

    exp = (scores - max_per_node[index]).exp()
    denom = scores.new_zeros(num_nodes, num_heads).scatter_add(0, idx, exp)
    return exp / (denom[index] + 1e-16)

class GATLayer(nn.Module):
    """
    in_dim   : input feature width
    out_dim  : per-head output width
    heads    : number of attention heads K (outputs are concatenated)
    dropout  : dropout probability on the attention coefficients
    """

    def __init__(self, in_dim: int, out_dim: int, heads: int, dropout: float):
        super().__init__()
        self.heads = heads
        self.out_dim = out_dim
        self.dropout = dropout
        self.out_features = heads * out_dim

        self.W_tgt = nn.Linear(in_dim, heads * out_dim, bias=False)  # target-role projection (score only)
        self.W_src = nn.Linear(in_dim, heads * out_dim, bias=False)  # source-role projection (score + message)

        # a^T = [a_tgt || a_src]; splitting it lets us score nodes once and gather per edge.
        self.a_tgt = nn.Parameter(torch.empty(1, heads, out_dim))
        self.a_src = nn.Parameter(torch.empty(1, heads, out_dim))
        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.W_tgt.weight)
        nn.init.xavier_uniform_(self.W_src.weight)
        nn.init.xavier_uniform_(self.a_tgt)
        nn.init.xavier_uniform_(self.a_src)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """
        x          : [N, in_dim]
        edge_index : [2, E] (source j, target i)
        returns    : (h' [N, heads * out_dim], alpha [E, heads])
        """
        src, tgt = edge_index
        N, H = x.size(0), self.heads

        h_tgt = self.W_tgt(x).view(N, H, self.out_dim)
        h_src = self.W_src(x).view(N, H, self.out_dim)

        # Score: a^T [tgt || src] == a_tgt . tgt + a_src . src, then ELU (paper uses ELU, not LeakyReLU).
        s_tgt = (h_tgt * self.a_tgt).sum(-1)  # [N, H]
        s_src = (h_src * self.a_src).sum(-1)  # [N, H]
        e = F.elu(s_tgt[tgt] + s_src[src])    # [E, H]

        # Normalise over each target node's incoming edges.
        alpha = segment_softmax(e, tgt, N)
        alpha_dropped = F.dropout(alpha, p=self.dropout, training=self.training)

        # Weighted sum of source messages, ELU, heads concatenated.
        messages = alpha_dropped.unsqueeze(-1) * h_src[src]             # [E, H, D]
        out = h_src.new_zeros(N, H, self.out_dim).index_add_(0, tgt, messages)
        return F.elu(out).reshape(N, self.out_features), alpha

class GATResBlock(nn.Module):

    def __init__(self, in_dim: int, h_dim: int, heads: int, dropout: float, act: str | None = None):

        super().__init__()

        self.norm = nn.LayerNorm(in_dim)

        self.proj_1 = nn.Linear(in_dim, h_dim)

        self.gat = GATLayer(h_dim, h_dim, heads, dropout)

        # build activation function
        if act:
            self.act = getattr(torch.nn, act)()
        else:
            self.act = None

        self.proj_2 = nn.Linear(h_dim * heads, in_dim)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.proj_1.weight)
        nn.init.xavier_uniform_(self.proj_2.weight)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:

        h = self.norm(x)
        h = self.proj_1(h)
        h, att = self.gat(h, edge_index)
        if self.act:
            h = self.act(h)
        h = self.proj_2(h)

        return x + h

class GATResBlock2(nn.Module):

    # no initial projection

    def __init__(self, in_dim: int, h_dim: int, heads: int, dropout: float, act: str | None = None):

        super().__init__()

        self.norm = nn.LayerNorm(in_dim)

        self.gat = GATLayer(in_dim, h_dim, heads, dropout)

        # build activation function
        if act:
            self.act = getattr(torch.nn, act)()
        else:
            self.act = None

        self.proj_out = nn.Linear(h_dim * heads, in_dim)

        self.reset_parameters()

    def reset_parameters(self):
        nn.init.xavier_uniform_(self.proj_out.weight)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:

        h = self.norm(x)
        h, att = self.gat(h, edge_index)
        if self.act:
            h = self.act(h)
        h = self.proj_out(h)

        return x + h


class ClimateSentGAT(nn.Module):
    """
    Two attention layers (8 heads x 64 channels, then 64) + fusion with the raw node
    features + a linear classifier, following Sec. 3.2.2 of the paper.

    in_dim       : input feature width
    num_classes  : 3 in the paper (disagree / neutral / agree)
    dropout      : not specified in the paper, so required
    """

    def __init__(
        self,
        in_dim: int,
        num_classes: int,
        dropout: float,
        hidden_dim: int = 64,
        heads1: int = 8,
        out_dim: int = 64,
        heads2: int = 1,
    ):
        super().__init__()

        self.dropout = dropout
        self.gat1 = GATLayer(in_dim, hidden_dim, heads1, dropout)
        self.gat2 = GATLayer(self.gat1.out_features, out_dim, heads2, dropout)

        self.classifier = nn.Linear(self.gat2.out_features + in_dim, num_classes)

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor, return_attention: bool = False):

        h, alpha1 = self.gat1(x, edge_index)
        h, alpha2 = self.gat2(h, edge_index)

        logits = self.classifier(torch.cat([h, x], dim=-1))  # raw logits; use F.cross_entropy

        if return_attention:
            return logits, (alpha1, alpha2)  # each [E, heads]
        return logits

class DeepGAT(nn.Module):

    def __init__(self, in_size: int, out_size: int, blocks: int = 20, stream_size: int = 256, h_size: int = 512, heads: int = 8, dropout: float = 0.2, act: str | None = None):

        super().__init__()

        self.in_norm = nn.LayerNorm(in_size)
        self.in_proj = nn.Linear(in_size, stream_size)
        nn.init.xavier_uniform_(self.in_proj.weight)

        self.blocks = nn.ModuleList([GATResBlock(stream_size, h_size, heads, dropout, act) for i in range(blocks)])

        self.out_norm = nn.LayerNorm(stream_size)
        self.out_proj = nn.Linear(stream_size, out_size)

        self._init_kwargs = {"in_dim": in_size, "out_dim": out_size, "blocks": blocks, "stream_size": stream_size, "h_size": h_size, "heads": heads, "dropout": dropout, "act": act}

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:

        h = self.in_norm(x)
        h = self.in_proj(h)
        for block in self.blocks:
            h = block(h, edge_index)
        h = self.out_norm(h)
        h = self.out_proj(h)

        return h

    def save(self, path, **extra):
        """Write weights + everything needed to rebuild the model.

        `extra` is stored alongside (the training script passes epoch, val_acc,
        test_acc and the config). Keep values to plain Python types and tensors.
        """
        torch.save(
            {
                "class": f"{type(self).__module__}.{type(self).__qualname__}",
                "init_kwargs": self._init_kwargs,
                "state_dict": self.state_dict(),
                **extra,
            },
            path,
        )

    @classmethod
    def load(cls, path, map_location=None):
        """Rebuild the model from a checkpoint written by save() and load its weights."""
        ckpt = torch.load(path, map_location=map_location)
        model = cls(**ckpt["init_kwargs"])
        model.load_state_dict(ckpt["state_dict"])
        return model
    

class DeepGAT2(nn.Module):

    def __init__(self, in_size: int, out_size: int, blocks: int = 20, stream_size: int = 256, h_size: int = 512, heads: int = 8, dropout: float = 0.2, act: str | None = None):

        super().__init__()

        self.in_norm = nn.LayerNorm(in_size)
        self.in_proj = nn.Linear(in_size, stream_size)
        nn.init.xavier_uniform_(self.in_proj.weight)

        self.blocks = nn.ModuleList([GATResBlock2(stream_size, h_size, heads, dropout, act) for i in range(blocks)])

        self.out_norm = nn.LayerNorm(stream_size)
        self.out_proj = nn.Linear(stream_size, out_size)

        self._init_kwargs = {"in_dim": in_size, "out_dim": out_size, "blocks": blocks, "stream_size": stream_size, "h_size": h_size, "heads": heads, "dropout": dropout, "act": act}

    def forward(self, x: torch.Tensor, edge_index: torch.Tensor) -> torch.Tensor:

        h = self.in_norm(x)
        h = self.in_proj(h)
        for block in self.blocks:
            h = block(h, edge_index)
        h = self.out_norm(h)
        h = self.out_proj(h)

        return h

    def save(self, path, **extra):
        """Write weights + everything needed to rebuild the model.

        `extra` is stored alongside (the training script passes epoch, val_acc,
        test_acc and the config). Keep values to plain Python types and tensors.
        """
        torch.save(
            {
                "class": f"{type(self).__module__}.{type(self).__qualname__}",
                "init_kwargs": self._init_kwargs,
                "state_dict": self.state_dict(),
                **extra,
            },
            path,
        )

    @classmethod
    def load(cls, path, map_location=None):
        """Rebuild the model from a checkpoint written by save() and load its weights."""
        ckpt = torch.load(path, map_location=map_location)
        model = cls(**ckpt["init_kwargs"])
        model.load_state_dict(ckpt["state_dict"])
        return model
    
