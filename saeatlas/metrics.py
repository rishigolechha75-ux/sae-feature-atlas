"""Reconstruction and sparsity metrics computed over an activation tensor."""
from __future__ import annotations

import math

import torch


def fvu(x: torch.Tensor, xhat: torch.Tensor) -> float:
    """Fraction of variance unexplained: ||x - xhat||^2 / ||x - mean(x)||^2.

    0 means perfect reconstruction; 1 means no better than predicting the mean.
    """
    x = x.double()
    xhat = xhat.double()
    num = (x - xhat).pow(2).sum()
    den = (x - x.mean(0)).pow(2).sum()
    return float(num / den) if den > 0 else math.nan


def cosine_mean(x: torch.Tensor, xhat: torch.Tensor) -> float:
    """Mean per-token cosine similarity between input and reconstruction."""
    return float(torch.nn.functional.cosine_similarity(x.float(), xhat.float(), dim=-1).mean())


def l0(z: torch.Tensor) -> float:
    """Average number of non-zero latents per token."""
    return float((z != 0).float().sum(-1).mean())


def firing_counts(z: torch.Tensor) -> torch.Tensor:
    """How many tokens each latent fired on."""
    return (z != 0).sum(0)


def dead_fraction(counts: torch.Tensor) -> float:
    """Fraction of latents that never fired on the evaluated tokens."""
    return float((counts == 0).float().mean())


def dense_fraction(counts: torch.Tensor, n_tokens: int, thresh: float = 0.1) -> float:
    """Fraction of latents firing on more than ``thresh`` of tokens.

    Very dense latents are usually not interpretable and indicate the SAE is
    using a few directions as a low-rank shortcut.
    """
    return float((counts.float() / max(n_tokens, 1) > thresh).float().mean())


def loss_recovered(ce_clean: float, ce_spliced: float, ce_zero: float) -> float:
    """Share of the CE gap between zero-ablation and clean that the SAE keeps.

    1.0 = splicing in the reconstruction costs nothing; 0.0 = as bad as
    zeroing the residual stream at that layer.
    """
    gap = ce_zero - ce_clean
    if gap <= 0:
        return math.nan
    return (ce_zero - ce_spliced) / gap
