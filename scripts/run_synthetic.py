"""Ground-truth dictionary recovery benchmark (writes reports/synthetic.json).

Two superposition levels (4x and 8x more true features than dimensions),
three seeds each. All SAEs have 2x as many latents as true features.
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from saeatlas.baselines import PCATopK  # noqa: E402
from saeatlas.metrics import fvu  # noqa: E402
from saeatlas.sae import SAEConfig  # noqa: E402
from saeatlas.synthetic import SyntheticSpec, make_dataset, mmcs  # noqa: E402
from saeatlas.train import TrainConfig, reconstruct_stats, train_sae  # noqa: E402

SETTINGS = [
    {"name": "4x_superposition", "d": 64, "n_features": 256},
    {"name": "8x_superposition", "d": 64, "n_features": 512},
]
METHODS = [
    ("topk_k4", "topk", 4, 0.0),
    ("batchtopk_k4", "batchtopk", 4, 0.0),
    ("relu_l1_1", "relu", 1, 1.0),
    ("relu_l1_3", "relu", 1, 3.0),
]
SEEDS = [0, 1, 2]


def main() -> None:
    torch.set_num_threads(4)
    t0 = time.time()
    out = {"seeds": SEEDS, "mean_active": 4.0, "n_samples": 200_000, "epochs": 5, "settings": []}
    for st in SETTINGS:
        rows = {}
        for seed in SEEDS:
            spec = SyntheticSpec(d=st["d"], n_features=st["n_features"], mean_active=4.0, n_samples=200_000, seed=seed)
            x, true = make_dataset(spec)
            # Held-out samples from the same dictionary.
            test_x, test_dict = make_dataset(SyntheticSpec(**{**spec.__dict__, "n_samples": 20_000, "sample_seed": 100 + seed}))
            assert torch.equal(test_dict, true)
            for name, kind, k, l1 in METHODS:
                cfg = SAEConfig(st["d"], 2 * st["n_features"], kind=kind, k=k, l1_coeff=l1)
                sae, _ = train_sae(x, cfg, TrainConfig(batch_size=1024, epochs=5, lr=1e-3, dead_after_tokens=200_000, seed=seed))
                rec, _, l0 = reconstruct_stats(sae, test_x)
                score, frac = mmcs(true, sae.W_dec.data)
                rows.setdefault(name, []).append({"mmcs": score, "frac_recovered": frac, "l0": l0, "fvu": fvu(test_x, rec)})
            pca = PCATopK(4).fit(x)
            score, frac = mmcs(true, pca.components)
            rec, _, l0 = reconstruct_stats(pca, test_x)
            rows.setdefault("pca_topk_k4", []).append({"mmcs": score, "frac_recovered": frac, "l0": l0, "fvu": fvu(test_x, rec)})
            print(st["name"], seed, {k: v[-1] for k, v in rows.items()}, flush=True)
        agg = {}
        for name, runs in rows.items():
            agg[name] = {
                m: {"mean": statistics.mean(r[m] for r in runs), "min": min(r[m] for r in runs), "max": max(r[m] for r in runs)}
                for m in ("mmcs", "frac_recovered", "l0", "fvu")
            }
        out["settings"].append({**st, "results": agg})
    out["wall_seconds"] = round(time.time() - t0, 1)
    Path("reports").mkdir(exist_ok=True)
    Path("reports/synthetic.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
