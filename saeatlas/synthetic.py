"""Synthetic ground-truth benchmark: can an SAE recover a known dictionary?

Real LLM features have no ground truth, so we first check the training code on
data generated from a known *overcomplete* dictionary (more features than
dimensions, i.e. superposition). A correct SAE should recover most true
directions; PCA cannot, because it has only d_in orthogonal atoms.

Recovery is scored by mean max cosine similarity (MMCS): for every true
feature take the best |cosine| with any learned atom, then average.
"""
from __future__ import annotations

from dataclasses import dataclass

import torch


@dataclass
class SyntheticSpec:
    d: int = 64
    n_features: int = 256
    mean_active: float = 4.0
    noise_std: float = 0.01
    n_samples: int = 200_000
    seed: int = 0
    # Seed for the samples; None reuses ``seed``. Set it differently to draw a
    # held-out set from the same dictionary.
    sample_seed: int | None = None


def make_dataset(spec: SyntheticSpec) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (X [n_samples, d], true_dictionary [n_features, d]).

    Each feature fires independently with probability mean_active/n_features
    and, when active, has magnitude drawn from Exp(1) + 0.5 (strictly positive,
    as SAE latents are).
    """
    # Offset the seed so the true dictionary can never coincide with an SAE
    # initialised from the same integer seed.
    g = torch.Generator().manual_seed(1_000_003 + spec.seed)
    D = torch.randn(spec.n_features, spec.d, generator=g)
    D = D / D.norm(dim=1, keepdim=True)
    if spec.sample_seed is not None:
        g = torch.Generator().manual_seed(2_000_003 + spec.sample_seed)
    p = spec.mean_active / spec.n_features
    mask = torch.rand(spec.n_samples, spec.n_features, generator=g) < p
    mags = torch.empty(spec.n_samples, spec.n_features).exponential_(1.0, generator=g) + 0.5
    codes = mask * mags
    X = codes @ D + spec.noise_std * torch.randn(spec.n_samples, spec.d, generator=g)
    return X, D


def mmcs(true_dict: torch.Tensor, learned: torch.Tensor) -> tuple[float, float]:
    """(mean max |cos|, fraction of true features with max |cos| > 0.9)."""
    a = true_dict / true_dict.norm(dim=1, keepdim=True)
    b = learned / learned.norm(dim=1, keepdim=True).clamp_min(1e-8)
    best = (a @ b.t()).abs().max(dim=1).values
    return float(best.mean()), float((best > 0.9).float().mean())
