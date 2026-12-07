"""Training loop for sparse autoencoders on a fixed activation matrix."""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field

import torch

from .sae import SAEConfig, SparseAutoencoder, sae_loss


@dataclass
class TrainConfig:
    """Optimisation settings (architecture lives in :class:`SAEConfig`)."""

    batch_size: int = 4096
    lr: float = 4e-4
    epochs: float = 1.0
    warmup_steps: int = 100
    dead_after_tokens: int = 2_000_000
    l1_warmup_frac: float = 0.05
    seed: int = 0
    device: str = "cpu"
    log_every: int = 50
    history: list = field(default_factory=list)


def act_scale(x: torch.Tensor) -> float:
    """Scalar s such that E[||s * x||^2] = d_in.

    Normalising this way makes hyperparameters (lr, L1 coefficient) transfer
    between layers and models whose residual norms differ.
    """
    msn = x.float().pow(2).sum(-1).mean().item()
    return math.sqrt(x.shape[1] / msn)


def train_sae(
    acts: torch.Tensor,
    sae_cfg: SAEConfig,
    cfg: TrainConfig,
    verbose: bool = False,
) -> tuple[SparseAutoencoder, dict]:
    """Train an SAE on rows of ``acts`` ([n_tokens, d_in], any float dtype).

    Returns the trained model (on CPU, eval mode) and a summary dict.
    """
    torch.manual_seed(cfg.seed)
    dev = torch.device(cfg.device)
    n = acts.shape[0]
    scale = act_scale(acts[: min(n, 100_000)])

    sae = SparseAutoencoder(sae_cfg, seed=cfg.seed).to(dev)
    sae.input_scale.fill_(scale)
    init = acts[torch.randperm(n)[: min(n, 32_768)]].float().to(dev) * scale
    sae.init_b_dec(init)
    opt = torch.optim.Adam(sae.parameters(), lr=cfg.lr, betas=(0.9, 0.999))

    steps = max(1, int(cfg.epochs * n / cfg.batch_size))
    dead_after_steps = max(1, cfg.dead_after_tokens // cfg.batch_size)
    since_fired = torch.zeros(sae_cfg.n_latents, dtype=torch.long, device=dev)
    l1_target = sae_cfg.l1_coeff
    t0 = time.time()
    perm = torch.randperm(n)
    pos = 0
    for step in range(steps):
        if pos + cfg.batch_size > n:
            perm, pos = torch.randperm(n), 0
        idx = perm[pos : pos + cfg.batch_size]
        pos += cfg.batch_size
        x = acts[idx].float().to(dev, non_blocking=True) * scale

        # Linear LR warmup, then linear decay over the last 20% of steps.
        lr_mult = min(1.0, (step + 1) / cfg.warmup_steps)
        decay_start = int(0.8 * steps)
        if step >= decay_start:
            lr_mult *= max(0.0, (steps - step) / max(1, steps - decay_start))
        for g in opt.param_groups:
            g["lr"] = cfg.lr * lr_mult
        if sae_cfg.kind == "relu":
            sae.cfg.l1_coeff = l1_target * min(1.0, (step + 1) / max(1, cfg.l1_warmup_frac * steps))

        sae.train()
        xhat, z = sae(x)
        dead = since_fired >= dead_after_steps
        loss, stats = sae_loss(sae, x, xhat, z, dead_mask=dead)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        if sae_cfg.kind != "relu":
            sae.remove_parallel_grad()
        torch.nn.utils.clip_grad_norm_(sae.parameters(), 1.0)
        opt.step()
        if sae_cfg.kind != "relu":
            sae.normalize_decoder()

        with torch.no_grad():
            fired = (z != 0).any(0)
            since_fired += 1
            since_fired[fired] = 0
        if step % cfg.log_every == 0 or step == steps - 1:
            rec = {
                "step": step,
                "loss": loss.item(),
                "l0": float((z != 0).float().sum(-1).mean()),
                "dead_frac": float(dead.float().mean()),
                **stats,
            }
            cfg.history.append(rec)
            if verbose:
                print(rec)
    sae.cfg.l1_coeff = l1_target
    sae = sae.cpu().eval()
    summary = {
        "steps": steps,
        "tokens_seen": steps * cfg.batch_size,
        "train_seconds": round(time.time() - t0, 2),
        "act_scale": scale,
    }
    return sae, summary


@torch.no_grad()
def reconstruct_stats(sae, acts: torch.Tensor, bs: int = 8192, device: str = "cpu"):
    """Encode raw activations in chunks without materialising the dense codes.

    Returns ``(reconstructions_raw, firing_counts, mean_l0)``. ``sae`` may be an
    SAE or any object with ``encode``/``decode`` (e.g. a PCA baseline), in which
    case no input scaling is applied.
    """
    s = float(getattr(sae, "input_scale", torch.tensor(1.0)))
    if hasattr(sae, "to"):
        sae = sae.to(device)
    counts = None
    l0_sum = 0.0
    xs = []
    for i in range(0, len(acts), bs):
        x = acts[i : i + bs].float().to(device) * s
        z = sae.encode(x)
        nz = z != 0
        c = nz.sum(0).cpu()
        counts = c if counts is None else counts + c
        l0_sum += float(nz.sum())
        xs.append((sae.decode(z) / s).cpu())
    if hasattr(sae, "cpu"):
        sae.cpu()
    return torch.cat(xs), counts, l0_sum / len(acts)
