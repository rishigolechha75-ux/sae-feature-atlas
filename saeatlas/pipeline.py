"""End-to-end steps shared by the CLI and the benchmark scripts."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import torch

from . import model as M

DATA = Path("data")


def harvest_split(
    split: str,
    max_tokens: int,
    layer: int = 6,
    ctx_len: int = 128,
    model_name: str = "gpt2",
    device: str = "auto",
    data_dir: Path = DATA,
) -> dict:
    """Tokenise a WikiText split and store activations + tokens under data/.

    Files: ``tok_<split>.npy`` int32 [n_ctx, ctx_len] and ``acts_<split>.npy``
    float16 [n_ctx * (ctx_len - 1), d_model].
    """
    device = M.pick_device(device)
    data_dir.mkdir(parents=True, exist_ok=True)
    model, tok = M.load_model(model_name, device)
    tokens = M.chunk_tokens(M.load_corpus(split), tok, ctx_len, max_tokens)
    n_ctx = min(len(tokens), max(1, max_tokens // (ctx_len - 1)))
    tokens = tokens[:n_ctx]
    d = model.config.n_embd
    acts = np.lib.format.open_memmap(
        data_dir / f"acts_{split}.npy", mode="w+", dtype=np.float16, shape=(n_ctx * (ctx_len - 1), d)
    )
    t0 = time.time()
    rows = M.harvest(model, tokens, layer, acts, device=device)
    acts.flush()
    np.save(data_dir / f"tok_{split}.npy", tokens)
    meta = {
        "split": split,
        "model": model_name,
        "layer": layer,
        "ctx_len": ctx_len,
        "n_contexts": int(n_ctx),
        "n_activations": int(rows),
        "d_model": int(d),
        "seconds": round(time.time() - t0, 1),
        "device": device,
    }
    (data_dir / f"meta_{split}.json").write_text(json.dumps(meta, indent=2))
    return meta


def load_acts(split: str, data_dir: Path = DATA, limit: int | None = None) -> torch.Tensor:
    """Load stored activations into memory as a float16 tensor."""
    a = np.load(data_dir / f"acts_{split}.npy", mmap_mode="r")
    if limit is not None:
        a = a[:limit]
    return torch.from_numpy(np.ascontiguousarray(a))


def load_tokens(split: str, data_dir: Path = DATA) -> np.ndarray:
    return np.load(data_dir / f"tok_{split}.npy")


def load_meta(split: str, data_dir: Path = DATA) -> dict:
    return json.loads((data_dir / f"meta_{split}.json").read_text())
