"""Shared fixtures: a tiny randomly initialised GPT-2 so tests need no downloads."""
import numpy as np
import pytest
import torch


class CharTokenizer:
    """Minimal tokenizer stand-in: token id -> 't<id>'."""

    eos_token_id = 0

    def decode(self, ids):
        return "".join(f"t{int(i)} " for i in ids)

    def __call__(self, text, return_tensors=None):
        ids = [ord(c) % 97 for c in text][:16] or [1]
        if return_tensors == "pt":
            return type("Enc", (), {"input_ids": torch.tensor([ids])})()
        return {"input_ids": ids}


@pytest.fixture(scope="session")
def tiny_gpt2():
    from transformers import GPT2Config, GPT2LMHeadModel

    torch.manual_seed(0)
    cfg = GPT2Config(vocab_size=97, n_positions=64, n_embd=32, n_layer=3, n_head=4)
    return GPT2LMHeadModel(cfg).eval()


@pytest.fixture(scope="session")
def tiny_tokens():
    rng = np.random.default_rng(0)
    return rng.integers(0, 97, size=(12, 16)).astype(np.int32)


@pytest.fixture()
def tok():
    return CharTokenizer()
