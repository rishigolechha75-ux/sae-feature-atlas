"""Non-learned sparse-coding baselines with the same interface as an SAE.

``PCATopK`` projects centred activations onto the principal components and
keeps the k coefficients with the largest magnitude per token. It is a sparse
code over a fixed *orthonormal, complete* dictionary (d_in atoms), so it
answers: "how much does learning an *overcomplete* dictionary buy over the
best orthogonal basis at the same L0?"

``PCATruncate`` keeps the first k components for every token (classic dense
rank-k PCA). It is the optimal rank-k linear reconstruction, a useful
reference even though its active set is the same for every token.
"""
from __future__ import annotations

import torch


class PCATopK:
    """Top-|k| coefficients in the PCA basis."""

    def __init__(self, k: int, per_token_topk: bool = True) -> None:
        self.k = k
        self.per_token_topk = per_token_topk
        self.mean: torch.Tensor | None = None
        self.components: torch.Tensor | None = None  # [d_in, d_in], rows = PCs

    def fit(self, x: torch.Tensor) -> "PCATopK":
        x = x.float()
        self.mean = x.mean(0)
        xc = x - self.mean
        cov = xc.t() @ xc / max(len(xc) - 1, 1)
        evals, evecs = torch.linalg.eigh(cov.double())
        order = torch.argsort(evals, descending=True)
        self.components = evecs[:, order].t().float().contiguous()
        return self

    def encode(self, x: torch.Tensor) -> torch.Tensor:
        assert self.components is not None, "call fit() first"
        c = (x.float() - self.mean) @ self.components.t()
        if self.per_token_topk:
            idx = c.abs().topk(self.k, dim=-1).indices
            out = torch.zeros_like(c)
            out.scatter_(-1, idx, c.gather(-1, idx))
            return out
        out = torch.zeros_like(c)
        out[:, : self.k] = c[:, : self.k]
        return out

    def decode(self, c: torch.Tensor) -> torch.Tensor:
        return c @ self.components + self.mean

    def reconstruct(self, x: torch.Tensor) -> torch.Tensor:
        return self.decode(self.encode(x))


def PCATruncate(k: int) -> PCATopK:  # noqa: N802 - factory mirrors a class name
    """Rank-k PCA (same k leading components for every token)."""
    return PCATopK(k, per_token_topk=False)
