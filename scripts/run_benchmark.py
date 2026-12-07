"""Train the SAE sweep on GPT-2 layer-6 activations and evaluate everything.

Outputs
  artifacts/<name>.pt      trained SAEs (git-ignored)
  reports/benchmark.json   all metrics, configs and reference losses
  reports/pareto.png       L0 vs FVU and L0 vs loss recovered

Run after `python -m saeatlas.cli harvest`.
"""
from __future__ import annotations

import argparse
import sys
import json
import platform
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from saeatlas import model as M
from saeatlas.baselines import PCATopK, PCATruncate
from saeatlas.evaluate import downstream_metrics, reconstruction_metrics, reference_losses
from saeatlas.pipeline import load_acts, load_meta, load_tokens
from saeatlas.sae import SAEConfig
from saeatlas.train import TrainConfig, train_sae

SWEEP = [
    ("topk_k16", "topk", 16, 0.0),
    ("topk_k32", "topk", 32, 0.0),
    ("topk_k64", "topk", 64, 0.0),
    ("topk_k128", "topk", 128, 0.0),
    ("batchtopk_k32", "batchtopk", 32, 0.0),
    ("batchtopk_k64", "batchtopk", 64, 0.0),
    ("relu_l1_2", "relu", 1, 2.0),
    ("relu_l1_5", "relu", 1, 5.0),
    ("relu_l1_10", "relu", 1, 10.0),
]
PCA_KS = [16, 32, 64, 128]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--expansion", type=int, default=8)
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--ce-contexts", type=int, default=200)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--only", nargs="*", help="subset of sweep names")
    args = ap.parse_args()

    dev = M.pick_device(args.device)
    meta = load_meta("train")
    layer, d = meta["layer"], meta["d_model"]
    train = load_acts("train")
    val = load_acts("validation")
    val_tokens = load_tokens("validation")[: args.ce_contexts]
    model, _ = M.load_model(meta["model"], dev)

    t0 = time.time()
    ref = reference_losses(model, val_tokens, layer, dev)
    print("reference", ref, flush=True)
    results = []
    Path("artifacts").mkdir(exist_ok=True)

    for name, kind, k, l1 in SWEEP:
        if args.only and name not in args.only:
            continue
        cfg = SAEConfig(d, d * args.expansion, kind=kind, k=k, l1_coeff=l1)
        sae, summ = train_sae(train, cfg, TrainConfig(epochs=args.epochs, device=dev))
        torch.save(sae.state(), f"artifacts/{name}.pt")
        rec = reconstruction_metrics(sae, val, device=dev)
        down = downstream_metrics(model, val_tokens, layer, sae, dev, ref["ce_clean"], ref["ce_zero_ablation"])
        row = {"name": name, "method": kind, "k": k if kind != "relu" else None, "l1_coeff": l1 or None,
               **rec, **down, **summ}
        results.append(row)
        print(json.dumps(row), flush=True)

    for k in PCA_KS:
        for label, ctor in (("pca_topk", PCATopK), ("pca_rank", PCATruncate)):
            pca = ctor(k).fit(train[:300_000].float())
            rec = reconstruction_metrics(pca, val, device="cpu")
            down = downstream_metrics(model, val_tokens, layer, pca, dev, ref["ce_clean"], ref["ce_zero_ablation"])
            row = {"name": f"{label}_k{k}", "method": label, "k": k, "l1_coeff": None, **rec, **down}
            results.append(row)
            print(json.dumps(row), flush=True)

    out = {
        "model": meta["model"],
        "layer": layer,
        "hook": "residual stream entering block (resid_pre)",
        "dataset": "WikiText-2 raw v1 (CC BY-SA 3.0)",
        "train_activations": int(len(train)),
        "val_activations": int(len(val)),
        "ce_eval_tokens": int(val_tokens.shape[0] * (val_tokens.shape[1] - 1)),
        "n_latents": d * args.expansion,
        "epochs": args.epochs,
        "device": dev,
        "machine": platform.machine(),
        "torch": torch.__version__,
        "wall_seconds": round(time.time() - t0, 1),
        **ref,
        "results": results,
    }
    Path("reports").mkdir(exist_ok=True)
    prev = Path("reports/benchmark.json")
    if args.only and prev.exists():  # merge partial reruns
        old = json.loads(prev.read_text())
        keep = [r for r in old["results"] if r["name"] not in {r2["name"] for r2 in results}]
        out["results"] = keep + results
    prev.write_text(json.dumps(out, indent=2))
    plot(out)


def plot(out: dict) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    styles = {
        "topk": ("#c2410c", "o", "TopK SAE"),
        "batchtopk": ("#0f766e", "s", "BatchTopK SAE"),
        "relu": ("#7c2d12", "^", "ReLU + L1 SAE"),
        "pca_topk": ("#64748b", "D", "PCA, per-token top-|k|"),
        "pca_rank": ("#94a3b8", "x", "PCA, rank k"),
    }
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for method, (color, marker, label) in styles.items():
        rows = sorted((r for r in out["results"] if r["method"] == method), key=lambda r: r["l0"])
        if not rows:
            continue
        x = [r["l0"] for r in rows]
        axes[0].plot(x, [r["fvu"] for r in rows], marker=marker, color=color, label=label)
        axes[1].plot(x, [r["loss_recovered"] for r in rows], marker=marker, color=color, label=label)
    axes[0].set_ylabel("FVU (lower is better)")
    axes[1].set_ylabel("CE loss recovered (higher is better)")
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_xlabel("L0 (active latents per token)")
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.suptitle(f"GPT-2 small, layer {out['layer']} residual, held-out WikiText-2")
    fig.tight_layout()
    fig.savefig("reports/pareto.png", dpi=130)


if __name__ == "__main__":
    main()
