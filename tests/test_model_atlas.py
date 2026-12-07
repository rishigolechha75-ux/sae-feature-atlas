import numpy as np
import torch

from saeatlas import model as M
from saeatlas.atlas import build_atlas, row_to_position, token_concentration
from saeatlas.baselines import PCATopK
from saeatlas.evaluate import downstream_metrics, reconstruction_metrics, reference_losses
from saeatlas.sae import SAEConfig, SparseAutoencoder


def test_harvest_matches_hidden_states(tiny_gpt2, tiny_tokens):
    layer = 2
    out = np.zeros((len(tiny_tokens) * 15, 32), dtype=np.float16)
    rows = M.harvest(tiny_gpt2, tiny_tokens, layer, out, batch_size=5)
    assert rows == len(out)
    with torch.no_grad():
        hs = tiny_gpt2(torch.as_tensor(tiny_tokens, dtype=torch.long), output_hidden_states=True).hidden_states
    expected = hs[layer][:, 1:, :].reshape(-1, 32).numpy().astype(np.float16)
    assert np.allclose(out, expected, atol=1e-2)


def test_hook_is_removed_after_context(tiny_gpt2, tiny_tokens):
    x = torch.as_tensor(tiny_tokens[:2], dtype=torch.long)
    with torch.no_grad():
        before = tiny_gpt2(x).logits
        with M.residual_hook(tiny_gpt2, 1, lambda h: h * 0):
            during = tiny_gpt2(x).logits
        after = tiny_gpt2(x).logits
    assert not torch.allclose(before, during)
    assert torch.equal(before, after)


def test_identity_splice_preserves_loss(tiny_gpt2, tiny_tokens):
    clean = M.mean_ce(tiny_gpt2, tiny_tokens)
    ident = M.mean_ce(tiny_gpt2, tiny_tokens, 1, lambda h: h)
    zero = M.mean_ce(tiny_gpt2, tiny_tokens, 1, torch.zeros_like)
    assert abs(clean - ident) < 1e-5
    assert zero != clean
    assert np.isfinite(clean) and clean > 0


def test_splice_leaves_position_zero(tiny_gpt2, tiny_tokens):
    seen = []

    def spy(h):
        seen.append(h.shape)
        return h

    M.mean_ce(tiny_gpt2, tiny_tokens[:3], 1, spy, batch_size=3)
    # replace() is called on positions 1.. only, flattened.
    assert seen[0] == (3 * 15, 32)


def test_evaluate_with_sae_and_pca(tiny_gpt2, tiny_tokens):
    acts = np.zeros((len(tiny_tokens) * 15, 32), dtype=np.float16)
    M.harvest(tiny_gpt2, tiny_tokens, 1, acts)
    acts = torch.from_numpy(acts)
    ref = reference_losses(tiny_gpt2, tiny_tokens, 1, "cpu")
    full_pca = PCATopK(32).fit(acts.float())
    rec = reconstruction_metrics(full_pca, acts)
    assert rec["fvu"] < 1e-3 and rec["l0"] <= 32
    down = downstream_metrics(tiny_gpt2, tiny_tokens, 1, full_pca, "cpu", ref["ce_clean"], ref["ce_zero_ablation"])
    assert abs(down["ce_delta"]) < 1e-2
    sae = SparseAutoencoder(SAEConfig(32, 64, "topk", k=4))
    rec = reconstruction_metrics(sae, acts)
    assert rec["l0"] <= 4 and 0 <= rec["dead_frac"] <= 1


def test_steering_changes_generation(tiny_gpt2, tok):
    d = torch.zeros(32)
    d[0] = 1.0
    base = M.generate_steered(tiny_gpt2, tok, "abc", 1, None, 0.0, max_new_tokens=8)
    same = M.generate_steered(tiny_gpt2, tok, "abc", 1, None, 0.0, max_new_tokens=8)
    steered = M.generate_steered(tiny_gpt2, tok, "abc", 1, d, 500.0, max_new_tokens=8)
    assert base == same  # seeded
    assert steered != base


def test_row_to_position():
    assert row_to_position(0, 128) == (0, 1)
    assert row_to_position(126, 128) == (0, 127)
    assert row_to_position(127, 128) == (1, 1)


def test_token_concentration():
    assert token_concentration([]) == 0.0
    assert token_concentration([5, 5, 5, 1]) == 0.75


def test_build_atlas(tiny_gpt2, tiny_tokens, tok):
    acts = np.zeros((len(tiny_tokens) * 15, 32), dtype=np.float16)
    M.harvest(tiny_gpt2, tiny_tokens, 1, acts)
    acts = torch.from_numpy(acts)
    sae = SparseAutoencoder(SAEConfig(32, 24, "topk", k=3))
    atlas = build_atlas(sae, acts, tiny_tokens, tok, tiny_gpt2.lm_head.weight.data, n_top=5, window=4)
    feats = atlas["features"]
    assert len(feats) == 24
    assert atlas["n_tokens"] == len(acts)
    total_density = sum(f["density"] for f in feats)
    # Each token activates at most k latents.
    assert total_density <= 3 + 1e-9
    for f in feats:
        assert len(f["logits_up"]) == 8
        acts_sorted = [e["max_act"] for e in f["examples"]]
        assert acts_sorted == sorted(acts_sorted, reverse=True)
        for e in f["examples"]:
            assert len(e["tokens"]) == len(e["acts"])
            # The focus token's activation equals the recorded max.
            assert abs(e["acts"][e["focus"]] - e["max_act"]) < 2e-2
