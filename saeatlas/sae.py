"""Sparse autoencoder variants used to decompose transformer activations.

Three encoder nonlinearities are implemented behind one module:

* ``relu``      - ReLU latents trained with an L1 penalty weighted by decoder
                  column norms (the formulation used in Anthropic's April 2024
                  "Towards Monosemanticity" update).
* ``topk``      - keep exactly the k largest pre-activations per token
                  (Gao et al., 2024, "Scaling and evaluating sparse autoencoders").
* ``batchtopk`` - keep the k * batch_size largest pre-activations across the
                  whole batch, so the per-token L0 varies but averages k
                  (Bussmann et al., 2024). At inference a learned global
                  threshold replaces the batch-level selection so that a token's
                  code does not depend on the other tokens in its batch.

All variants share the same affine structure::

    z    = act(W_enc (x - b_dec) + b_enc)
    xhat = W_dec z + b_dec

with decoder rows (one per latent) kept at unit norm for topk/batchtopk.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn

KINDS = ("relu", "topk", "batchtopk")


@dataclass
class SAEConfig:
    """Hyperparameters that define an SAE's architecture."""

    d_in: int
    n_latents: int
    kind: str = "topk"
    k: int = 32
    l1_coeff: float = 5.0

    def __post_init__(self) -> None:
        if self.kind not in KINDS:
            raise ValueError(f"kind must be one of {KINDS}, got {self.kind!r}")
        if self.d_in <= 0 or self.n_latents <= 0:
            raise ValueError("d_in and n_latents must be positive")
        if self.kind != "relu" and not 0 < self.k <= self.n_latents:
            raise ValueError("k must be in (0, n_latents]")


class SparseAutoencoder(nn.Module):
    """A single-layer sparse autoencoder with tied pre-encoder bias."""

    def __init__(self, cfg: SAEConfig, seed: int = 0) -> None:
        super().__init__()
        self.cfg = cfg
        g = torch.Generator().manual_seed(seed)
        w = torch.randn(cfg.n_latents, cfg.d_in, generator=g)
        w = w / w.norm(dim=1, keepdim=True)
        # Decoder rows = feature directions. Encoder initialised as transpose,
        # which Gao et al. found reduces dead latents.
        self.W_dec = nn.Parameter(w.clone())
        self.W_enc = nn.Parameter(w.t().clone())
        self.b_enc = nn.Parameter(torch.zeros(cfg.n_latents))
        self.b_dec = nn.Parameter(torch.zeros(cfg.d_in))
        # Inference threshold for batchtopk, tracked as an EMA of the smallest
        # selected activation in each training batch.
        self.register_buffer("threshold", torch.tensor(-1.0))
        # Multiplier applied to raw activations before encoding so that the
        # mean squared norm is d_in. Stored so raw-space reconstructions work.
        self.register_buffer("input_scale", torch.tensor(1.0))

    # ------------------------------------------------------------------ core
    def pre_acts(self, x: torch.Tensor) -> torch.Tensor:
        """Encoder pre-activations, shape [batch, n_latents]."""
        return (x - self.b_dec) @ self.W_enc + self.b_enc

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        """Sparse codes for ``x`` (inference behaviour)."""
        return self._activate(self.pre_acts(x), training=False)

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        return z @ self.W_dec + self.b_dec

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        z = self._activate(self.pre_acts(x), training=self.training)
        return self.decode(z), z

    @torch.no_grad()
    def reconstruct_raw(self, x_raw: torch.Tensor) -> torch.Tensor:
        """Reconstruct un-normalised activations (used when splicing)."""
        s = self.input_scale
        return self.decode(self.encode(x_raw * s)) / s

    def _activate(self, pre: torch.Tensor, training: bool) -> torch.Tensor:
        kind = self.cfg.kind
        if kind == "relu":
            return torch.relu(pre)
        if kind == "topk":
            return topk_activation(pre, self.cfg.k)
        # batchtopk
        if training or self.threshold.item() < 0:
            z = batch_topk_activation(pre, self.cfg.k)
            if training:
                with torch.no_grad():
                    nz = z[z > 0]
                    if nz.numel():
                        m = nz.min()
                        t = self.threshold
                        self.threshold.copy_(m if t < 0 else 0.99 * t + 0.01 * m)
            return z
        return torch.where(pre > self.threshold, pre, torch.zeros_like(pre))

    # ----------------------------------------------------------- utilities
    @torch.no_grad()
    def normalize_decoder(self) -> None:
        """Project decoder rows back to unit norm."""
        self.W_dec.data /= self.W_dec.data.norm(dim=1, keepdim=True).clamp_min(1e-8)

    @torch.no_grad()
    def remove_parallel_grad(self) -> None:
        """Drop the gradient component parallel to each decoder row.

        Keeps the unit-norm constraint from fighting the optimiser: only the
        direction of each feature is updated, not its length.
        """
        if self.W_dec.grad is None:
            return
        w = self.W_dec.data
        g = self.W_dec.grad
        g -= (g * w).sum(dim=1, keepdim=True) * w

    @torch.no_grad()
    def init_b_dec(self, sample: torch.Tensor) -> None:
        """Initialise the decoder bias to the data mean."""
        self.b_dec.data.copy_(sample.mean(0))

    def state(self) -> dict:
        return {"cfg": asdict(self.cfg), "state_dict": self.state_dict()}

    @classmethod
    def from_state(cls, blob: dict) -> "SparseAutoencoder":
        sae = cls(SAEConfig(**blob["cfg"]))
        sae.load_state_dict(blob["state_dict"])
        return sae


def topk_activation(pre: torch.Tensor, k: int) -> torch.Tensor:
    """Keep the k largest values per row (after ReLU); zero the rest."""
    vals, idx = pre.topk(k, dim=-1)
    out = torch.zeros_like(pre)
    out.scatter_(-1, idx, torch.relu(vals))
    return out


def batch_topk_activation(pre: torch.Tensor, k: int) -> torch.Tensor:
    """Keep the k * batch largest values across the flattened batch."""
    # Select on raw pre-activations, then ReLU. Selecting after ReLU would make
    # topk choose among many exact zeros, a degenerate (very slow) case for
    # quickselect on CPU.
    flat = pre.flatten()
    n_keep = min(k * pre.shape[0], flat.numel())
    vals, idx = flat.topk(n_keep, sorted=False)
    out = torch.zeros_like(flat)
    out.scatter_(0, idx, torch.relu(vals))
    return out.view_as(pre)


def sae_loss(
    sae: SparseAutoencoder,
    x: torch.Tensor,
    xhat: torch.Tensor,
    z: torch.Tensor,
    dead_mask: torch.Tensor | None = None,
    aux_k: int = 256,
    aux_coeff: float = 1 / 32,
) -> tuple[torch.Tensor, dict]:
    """Training loss: reconstruction MSE plus the variant's sparsity term.

    * relu: L1 on ``z * ||W_dec row||``.
    * topk/batchtopk: no sparsity penalty (sparsity is structural), plus the
      AuxK loss: dead latents are asked to reconstruct the residual error,
      which revives them (Gao et al., 2024, section A.2).
    """
    err = x - xhat
    mse = err.pow(2).sum(-1).mean()
    stats = {"mse": mse.item()}
    loss = mse
    if sae.cfg.kind == "relu":
        l1 = (z * sae.W_dec.norm(dim=1)).sum(-1).mean()
        loss = loss + sae.cfg.l1_coeff * l1
        stats["l1"] = l1.item()
    elif dead_mask is not None and dead_mask.any():
        pre = sae.pre_acts(x)
        pre = pre.masked_fill(~dead_mask, float("-inf"))
        k = int(min(aux_k, int(dead_mask.sum())))
        vals, idx = pre.topk(k, dim=-1)
        z_aux = torch.zeros_like(pre).scatter_(-1, idx, torch.relu(vals))
        err_hat = z_aux @ sae.W_dec
        aux = (err.detach() - err_hat).pow(2).sum(-1).mean()
        if torch.isfinite(aux):
            loss = loss + aux_coeff * aux
            stats["aux"] = aux.item()
    return loss, stats
