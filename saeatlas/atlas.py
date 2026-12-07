"""Build a browsable "feature atlas" for a trained SAE.

For every latent we store:

* firing density on held-out tokens,
* the top-activating token positions with a window of surrounding context
  and per-token activations (for highlighting),
* logit-lens tokens: the vocabulary entries whose unembedding most aligns
  with the latent's decoder direction (what the feature pushes the model
  to predict, ignoring later layers),
* a simple, LLM-free interpretability proxy: *token concentration*, the
  share of top activations that land on the single most common token.

The atlas is a single JSON file that the API serves and the UI renders.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import torch


@torch.no_grad()
def latent_activations(sae, acts: torch.Tensor, bs: int = 8192, device: str = "cpu"):
    """Yield (row_offset, codes[bs, n_latents]) chunks for raw activations."""
    sae = sae.to(device)
    s = sae.input_scale.item()
    for i in range(0, len(acts), bs):
        yield i, sae.encode(acts[i : i + bs].float().to(device) * s)


@torch.no_grad()
def top_examples(sae, acts: torch.Tensor, n_top: int = 12, device: str = "cpu"):
    """Per-latent top-n activation values/rows plus firing counts."""
    n_lat = sae.cfg.n_latents
    best_v = torch.full((n_lat, n_top), -1.0, device=device)
    best_i = torch.zeros((n_lat, n_top), dtype=torch.long, device=device)
    counts = torch.zeros(n_lat, dtype=torch.long, device=device)
    for off, z in latent_activations(sae, acts, device=device):
        counts += (z > 0).sum(0)
        k = min(n_top, z.shape[0])
        v, i = z.topk(k, dim=0)  # [k, n_lat]
        cat_v = torch.cat([best_v, v.t()], dim=1)
        cat_i = torch.cat([best_i, (i + off).t()], dim=1)
        keep_v, keep_j = cat_v.topk(n_top, dim=1)
        best_v, best_i = keep_v, cat_i.gather(1, keep_j)
    sae.cpu()
    return best_v.cpu(), best_i.cpu(), counts.cpu()


def row_to_position(row: int, ctx_len: int) -> tuple[int, int]:
    """Map an activation row back to (context index, token position).

    Rows exclude position 0, so each context contributes ctx_len - 1 rows.
    """
    per = ctx_len - 1
    return row // per, row % per + 1


def token_concentration(token_ids: list[int]) -> float:
    if not token_ids:
        return 0.0
    return Counter(token_ids).most_common(1)[0][1] / len(token_ids)


@torch.no_grad()
def build_atlas(
    sae,
    acts: torch.Tensor,
    tokens: np.ndarray,
    tok,
    unembed: torch.Tensor,
    n_top: int = 12,
    window: int = 10,
    device: str = "cpu",
    meta: dict | None = None,
) -> dict:
    """Assemble the atlas dictionary (see module docstring)."""
    ctx_len = tokens.shape[1]
    top_v, top_i, counts = top_examples(sae, acts, n_top, device)
    W_dec = sae.W_dec.data.float()
    logits = W_dec @ unembed.float().t()  # [n_lat, vocab]
    up = logits.topk(8, dim=1).indices
    down = (-logits).topk(8, dim=1).indices
    s = sae.input_scale.item()
    n_tok = len(acts)

    def dec(ids):
        return [tok.decode([int(t)]) for t in ids]

    features = []
    for f in range(sae.cfg.n_latents):
        examples, ex_tokens = [], []
        for v, row in zip(top_v[f].tolist(), top_i[f].tolist()):
            if v <= 0:
                continue
            c, p = row_to_position(row, ctx_len)
            lo = max(1, p - window)
            hi = min(ctx_len, p + 4)
            # Activations of this latent over the window, for highlighting.
            first_row = c * (ctx_len - 1) + (lo - 1)
            seg = acts[first_row : first_row + (hi - lo)].float() * s
            seg_act = sae.encode(seg)[:, f].tolist()
            ids = tokens[c, lo:hi].tolist()
            ex_tokens.append(int(tokens[c, p]))
            examples.append(
                {
                    "max_act": round(v, 3),
                    "tokens": dec(ids),
                    "acts": [round(a, 3) for a in seg_act],
                    "focus": p - lo,
                }
            )
        features.append(
            {
                "id": f,
                "density": int(counts[f]) / n_tok,
                "max_act": round(float(top_v[f, 0].clamp_min(0)), 3),
                "token_concentration": round(token_concentration(ex_tokens), 3),
                "top_token": tok.decode([Counter(ex_tokens).most_common(1)[0][0]]) if ex_tokens else "",
                "logits_up": dec(up[f]),
                "logits_down": dec(down[f]),
                "examples": examples,
            }
        )
    return {"meta": meta or {}, "n_tokens": n_tok, "features": features}


def save_atlas(atlas: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(atlas, ensure_ascii=False))


def load_atlas(path: Path) -> dict:
    return json.loads(Path(path).read_text())
