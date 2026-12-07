"""Evaluate an SAE (or baseline) on held-out activations and on model loss."""
from __future__ import annotations

import numpy as np
import torch

from . import metrics as Mx
from .model import mean_ce
from .train import reconstruct_stats


def reconstruction_metrics(coder, acts: torch.Tensor, device: str = "cpu") -> dict:
    """FVU, cosine, L0 and latent-usage statistics on raw activations."""
    rec, counts, mean_l0 = reconstruct_stats(coder, acts, device=device)
    x = acts.float()
    return {
        "fvu": Mx.fvu(x, rec),
        "cosine": Mx.cosine_mean(x, rec),
        "l0": mean_l0,
        "dead_frac": Mx.dead_fraction(counts),
        "dense_frac": Mx.dense_fraction(counts, len(acts)),
        "n_latents": int(len(counts)),
    }


def raw_replacer(coder, device: str):
    """Function mapping raw activations -> reconstruction, for splicing."""
    s = float(getattr(coder, "input_scale", torch.tensor(1.0)))
    if hasattr(coder, "to"):
        coder.to(device)
    else:  # PCA baseline: move its tensors
        coder.mean = coder.mean.to(device)
        coder.components = coder.components.to(device)

    def fn(h: torch.Tensor) -> torch.Tensor:
        x = h.float() * s
        return coder.decode(coder.encode(x)) / s

    return fn


def downstream_metrics(model, tokens: np.ndarray, layer: int, coder, device: str, clean: float, zero: float) -> dict:
    """CE loss with the reconstruction spliced in, and loss recovered."""
    spliced = mean_ce(model, tokens, layer, raw_replacer(coder, device), device=device)
    if hasattr(coder, "cpu"):
        coder.cpu()
    return {
        "ce_spliced": spliced,
        "ce_delta": spliced - clean,
        "loss_recovered": Mx.loss_recovered(clean, spliced, zero),
    }


def reference_losses(model, tokens: np.ndarray, layer: int, device: str) -> dict:
    """Clean CE and CE with the residual at ``layer`` zero-ablated."""
    clean = mean_ce(model, tokens, device=device)
    zero = mean_ce(model, tokens, layer, lambda h: torch.zeros_like(h), device=device)
    return {"ce_clean": clean, "ce_zero_ablation": zero}
