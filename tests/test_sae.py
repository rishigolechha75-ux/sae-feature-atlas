import math

import pytest
import torch

from saeatlas.baselines import PCATopK, PCATruncate
from saeatlas.metrics import dead_fraction, dense_fraction, fvu, l0, loss_recovered
from saeatlas.sae import (
    SAEConfig,
    SparseAutoencoder,
    batch_topk_activation,
    sae_loss,
    topk_activation,
)
from saeatlas.synthetic import SyntheticSpec, make_dataset, mmcs
from saeatlas.train import TrainConfig, reconstruct_stats, train_sae


def test_config_validation():
    with pytest.raises(ValueError):
        SAEConfig(8, 16, kind="gated")
    with pytest.raises(ValueError):
        SAEConfig(8, 16, kind="topk", k=0)
    with pytest.raises(ValueError):
        SAEConfig(8, 16, kind="topk", k=17)
    SAEConfig(8, 16, kind="relu", k=0)  # k unused for relu


def test_topk_keeps_exactly_k_and_relu():
    pre = torch.randn(32, 100)
    z = topk_activation(pre, 5)
    assert ((z != 0).sum(-1) <= 5).all()
    assert (z >= 0).all()
    # The kept values are the row maxima.
    top = pre.topk(5, dim=-1).values.clamp_min(0)
    assert torch.allclose(z.sort(-1, descending=True).values[:, :5], top)


def test_topk_all_negative_row_is_zero():
    z = topk_activation(-torch.ones(2, 10), 3)
    assert (z == 0).all()


def test_batch_topk_average_l0():
    pre = torch.randn(64, 200).abs() + 0.1  # all positive, so exactly k*B kept
    z = batch_topk_activation(pre, 7)
    assert int((z != 0).sum()) == 7 * 64
    # Per-token counts vary but the mean is exactly k.
    assert (z != 0).sum(-1).float().mean().item() == pytest.approx(7)


def test_batchtopk_uses_threshold_at_inference():
    sae = SparseAutoencoder(SAEConfig(8, 32, kind="batchtopk", k=4))
    x = torch.randn(256, 8)
    sae.train()
    sae(x)
    assert sae.threshold.item() > 0
    sae.eval()
    z_single = sae.encode(x[:1])
    z_batch = sae.encode(x)[:1]
    # Inference codes must not depend on batch composition.
    assert torch.allclose(z_single, z_batch, atol=1e-5)


def test_decoder_normalisation_and_parallel_grad():
    sae = SparseAutoencoder(SAEConfig(16, 64, kind="topk", k=4))
    sae.W_dec.data *= 3
    sae.normalize_decoder()
    assert torch.allclose(sae.W_dec.norm(dim=1), torch.ones(64), atol=1e-5)
    x = torch.randn(32, 16)
    xhat, z = sae(x)
    loss, _ = sae_loss(sae, x, xhat, z)
    loss.backward()
    sae.remove_parallel_grad()
    par = (sae.W_dec.grad * sae.W_dec.data).sum(1)
    assert par.abs().max() < 1e-5


def test_relu_loss_has_l1_and_aux_only_with_dead():
    x = torch.randn(16, 8)
    relu = SparseAutoencoder(SAEConfig(8, 32, kind="relu", l1_coeff=1.0))
    _, stats = sae_loss(relu, x, *relu(x))
    assert "l1" in stats
    topk = SparseAutoencoder(SAEConfig(8, 32, kind="topk", k=2))
    _, stats = sae_loss(topk, x, *topk(x))
    assert "aux" not in stats
    dead = torch.zeros(32, dtype=torch.bool)
    dead[:10] = True
    _, stats = sae_loss(topk, x, *topk(x), dead_mask=dead)
    assert "aux" in stats and math.isfinite(stats["aux"])


def test_state_roundtrip():
    sae = SparseAutoencoder(SAEConfig(8, 16, kind="topk", k=3), seed=3)
    sae.input_scale.fill_(2.5)
    again = SparseAutoencoder.from_state(sae.state())
    x = torch.randn(4, 8)
    assert torch.equal(sae.encode(x), again.encode(x))
    assert again.input_scale.item() == 2.5


def test_metrics_edge_cases():
    x = torch.randn(100, 4)
    assert fvu(x, x) == 0
    assert fvu(x, x.mean(0).expand_as(x)) == pytest.approx(1.0)
    assert math.isnan(fvu(torch.ones(5, 3), torch.zeros(5, 3)))
    assert l0(torch.tensor([[0.0, 1.0], [2.0, 3.0]])) == 1.5
    counts = torch.tensor([0, 5, 50, 0])
    assert dead_fraction(counts) == 0.5
    assert dense_fraction(counts, 100) == 0.25
    assert loss_recovered(3.0, 3.0, 9.0) == 1.0
    assert loss_recovered(3.0, 9.0, 9.0) == 0.0
    assert math.isnan(loss_recovered(3.0, 3.0, 3.0))


def test_pca_baselines():
    g = torch.Generator().manual_seed(0)
    x = torch.randn(2000, 10, generator=g) @ torch.randn(10, 10, generator=g)
    full = PCATopK(10).fit(x)
    assert fvu(x, full.reconstruct(x)) < 1e-6
    k3 = PCATopK(3).fit(x)
    trunc = PCATruncate(3).fit(x)
    # Per-token top-|k| can only do better than a fixed rank-k subspace.
    assert fvu(x, k3.reconstruct(x)) <= fvu(x, trunc.reconstruct(x)) + 1e-9
    assert ((k3.encode(x) != 0).sum(-1) <= 3).all()


@pytest.mark.parametrize("kind,k,l1", [("topk", 4, 0.0), ("relu", 1, 3.0)])
def test_recovers_synthetic_dictionary(kind, k, l1):
    spec = SyntheticSpec(d=64, n_features=256, mean_active=4, n_samples=150_000)
    x, true = make_dataset(spec)
    sae, summary = train_sae(
        x,
        SAEConfig(64, 512, kind=kind, k=k, l1_coeff=l1),
        TrainConfig(batch_size=1024, epochs=5, lr=1e-3, dead_after_tokens=200_000),
    )
    score, frac = mmcs(true, sae.W_dec.data)
    assert score > 0.95 and frac > 0.9
    assert summary["steps"] == int(5 * 150_000 / 1024)
    # PCA can represent at most d of the n_features directions.
    assert mmcs(true, PCATopK(k).fit(x).components)[1] <= 64 / 256


def test_reconstruct_stats_matches_direct():
    sae = SparseAutoencoder(SAEConfig(8, 32, kind="topk", k=3))
    sae.input_scale.fill_(0.5)
    x = torch.randn(100, 8)
    rec, counts, mean_l0 = reconstruct_stats(sae, x, bs=17)
    assert torch.allclose(rec, sae.reconstruct_raw(x), atol=1e-5)
    assert int(counts.sum()) == int((sae.encode(x * 0.5) != 0).sum())
    assert mean_l0 <= 3


def test_synthetic_heldout_shares_dictionary():
    a, da = make_dataset(SyntheticSpec(n_samples=1000))
    b, db = make_dataset(SyntheticSpec(n_samples=1000, sample_seed=7))
    assert torch.equal(da, db)
    assert not torch.allclose(a, b)
