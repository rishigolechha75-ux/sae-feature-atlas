"""GPT-2 plumbing: corpus loading, activation harvesting, splicing and steering.

Hook point
----------
We read the residual stream *entering* transformer block ``layer``
(``hidden_states[layer]`` in Hugging Face terms; "resid_pre" in
TransformerLens terms). Splicing and steering are implemented with a
forward pre-hook on that block, so they edit exactly the tensor we trained on.

Position 0
----------
GPT-2's first position acts as an attention sink and its residual norm is
tens of times larger than other positions. Like most SAE work we exclude it
from training and metrics, and never modify it when splicing.
"""
from __future__ import annotations

from contextlib import contextmanager
from typing import Callable, Iterator

import numpy as np
import torch

DATASET = ("Salesforce/wikitext", "wikitext-2-raw-v1")


def pick_device(pref: str = "auto") -> str:
    if pref != "auto":
        return pref
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def load_model(name: str = "gpt2", device: str = "cpu"):
    """Load a causal LM and its tokenizer in eval mode."""
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(name)
    model = AutoModelForCausalLM.from_pretrained(name).to(device).eval()
    return model, tok


def load_corpus(split: str) -> list[str]:
    """WikiText-2 (raw) lines for a split, downloaded on first use.

    Source: Merity et al., 2016, via the Hugging Face Hub. License: CC BY-SA 3.0.
    """
    from datasets import load_dataset

    ds = load_dataset(*DATASET, split=split)
    return [t for t in ds["text"] if t.strip()]


def chunk_tokens(texts: list[str], tok, ctx_len: int, max_tokens: int | None = None) -> np.ndarray:
    """Tokenise and concatenate ``texts`` and cut into [n, ctx_len] windows."""
    ids: list[int] = []
    for t in texts:
        ids.extend(tok(t)["input_ids"])
        if max_tokens is not None and len(ids) >= max_tokens + ctx_len:
            break
    n = len(ids) // ctx_len
    return np.asarray(ids[: n * ctx_len], dtype=np.int32).reshape(n, ctx_len)


def _blocks(model):
    return model.transformer.h


@contextmanager
def residual_hook(model, layer: int, fn: Callable[[torch.Tensor], torch.Tensor]) -> Iterator[None]:
    """Temporarily replace the residual stream entering block ``layer``.

    ``fn`` receives the hidden states [batch, seq, d] and returns the tensor
    to use instead.
    """

    def pre_hook(module, args, kwargs):
        if args:
            return (fn(args[0]), *args[1:]), kwargs
        kwargs = dict(kwargs)
        kwargs["hidden_states"] = fn(kwargs["hidden_states"])
        return args, kwargs

    handle = _blocks(model)[layer].register_forward_pre_hook(pre_hook, with_kwargs=True)
    try:
        yield
    finally:
        handle.remove()


@torch.no_grad()
def harvest(
    model,
    tokens: np.ndarray,
    layer: int,
    out: np.ndarray,
    batch_size: int = 32,
    device: str = "cpu",
) -> int:
    """Write residual activations (positions 1..ctx-1) for ``tokens`` into ``out``.

    ``out`` must have shape [n_ctx * (ctx_len - 1), d_model]. Returns rows written.
    """
    captured: list[torch.Tensor] = []

    def grab(h: torch.Tensor) -> torch.Tensor:
        captured.append(h[:, 1:, :].detach())
        return h

    row = 0
    with residual_hook(model, layer, grab):
        for i in range(0, len(tokens), batch_size):
            batch = torch.as_tensor(tokens[i : i + batch_size], dtype=torch.long, device=device)
            captured.clear()
            # Stop after the hooked block: later layers are not needed.
            _run_until(model, batch, layer)
            h = captured[0].reshape(-1, captured[0].shape[-1]).to("cpu", torch.float16).numpy()
            out[row : row + len(h)] = h
            row += len(h)
    return row


class _Stop(Exception):
    pass


def _run_until(model, batch: torch.Tensor, layer: int) -> None:
    """Forward pass that aborts right after block ``layer`` has been entered."""

    def stopper(module, args, kwargs):
        raise _Stop

    h = _blocks(model)[layer].register_forward_pre_hook(stopper, with_kwargs=True)
    try:
        model(batch)
    except _Stop:
        pass
    finally:
        h.remove()


@torch.no_grad()
def mean_ce(
    model,
    tokens: np.ndarray,
    layer: int | None = None,
    replace: Callable[[torch.Tensor], torch.Tensor] | None = None,
    batch_size: int = 16,
    device: str = "cpu",
) -> float:
    """Mean next-token cross-entropy, optionally with the residual replaced.

    ``replace`` maps flattened activations [n, d] -> [n, d] and is applied to
    positions 1.. only (position 0 is left untouched).
    """

    def fn(h: torch.Tensor) -> torch.Tensor:
        b, s, d = h.shape
        rest = replace(h[:, 1:, :].reshape(-1, d)).reshape(b, s - 1, d).to(h.dtype)
        return torch.cat([h[:, :1, :], rest], dim=1)

    total, count = 0.0, 0
    ctx = residual_hook(model, layer, fn) if replace is not None else _null()
    with ctx:
        for i in range(0, len(tokens), batch_size):
            batch = torch.as_tensor(tokens[i : i + batch_size], dtype=torch.long, device=device)
            logits = model(batch).logits[:, :-1].float()
            tgt = batch[:, 1:]
            loss = torch.nn.functional.cross_entropy(
                logits.reshape(-1, logits.shape[-1]), tgt.reshape(-1), reduction="sum"
            )
            total += float(loss)
            count += tgt.numel()
    return total / count


@contextmanager
def _null() -> Iterator[None]:
    yield


@torch.no_grad()
def generate_steered(
    model,
    tok,
    prompt: str,
    layer: int,
    direction: torch.Tensor | None,
    alpha: float,
    max_new_tokens: int = 30,
    device: str = "cpu",
    seed: int = 0,
) -> str:
    """Sampled continuation (top-k 40, T=0.8) with ``alpha * direction`` added to
    every position's residual at ``layer`` (activation steering)."""

    def add(h: torch.Tensor) -> torch.Tensor:
        return h + alpha * direction.to(h.device, h.dtype)

    torch.manual_seed(seed)
    ids = tok(prompt, return_tensors="pt").input_ids.to(device)
    ctx = residual_hook(model, layer, add) if direction is not None and alpha else _null()
    with ctx:
        out = model.generate(
            ids,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            top_k=40,
            temperature=0.8,
            pad_token_id=tok.eos_token_id,
        )
    return tok.decode(out[0, ids.shape[1] :])
