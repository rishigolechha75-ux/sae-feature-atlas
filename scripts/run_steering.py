"""Does adding a feature's decoder direction make GPT-2 say related things?

For the most token-specific live features of an SAE we steer generation from
neutral prompts and count how often the continuation contains one of the
feature's target tokens (its most common top-activating token plus its top-5
logit-lens tokens). The control adds a random unit direction with the same
norm, so "any big perturbation changes the text" is ruled out.

Writes reports/steering.json. Requires artifacts/atlas.json and the SAE.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from saeatlas import model as M  # noqa: E402
from saeatlas.atlas import load_atlas  # noqa: E402
from saeatlas.sae import SparseAutoencoder  # noqa: E402

# Function words appear in almost any continuation, so they say nothing about
# steering; restrict to content words.
STOPWORDS = set(
    "the a an and or but was were is are be been his her their its this that these those with from "
    "for into also not had has have which who what when where after before over under than then "
    "there they them some such only other more most very about would could should will".split()
)

PROMPTS = [
    "The next thing I remember is",
    "In the morning we",
    "According to the report,",
    "She looked at the",
    "It was not until",
    "My favourite part was",
]


def hits(text: str, targets: list[str]) -> bool:
    low = text.lower()
    return any(t.strip().lower() and t.strip().lower() in low for t in targets)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sae", default="artifacts/topk_k32.pt")
    ap.add_argument("--atlas", default="artifacts/atlas.json")
    ap.add_argument("--n-features", type=int, default=10)
    ap.add_argument("--scales", type=float, nargs="+", default=[0.0, 2.0, 4.0, 8.0])
    ap.add_argument("--samples", type=int, default=2, help="seeds per prompt")
    ap.add_argument("--tokens", type=int, default=24)
    ap.add_argument("--device", default="auto")
    args = ap.parse_args()

    dev = M.pick_device(args.device)
    atlas = load_atlas(Path(args.atlas))
    meta = atlas["meta"]
    sae = SparseAutoencoder.from_state(torch.load(args.sae, map_location="cpu", weights_only=False))
    model, tok = M.load_model(meta["model"], dev)

    # Token-specific, not ultra-rare features whose top token is a real word.
    cands = [
        f for f in atlas["features"]
        if f["density"] > 2e-4 and f["token_concentration"] >= 0.75 and len(f["top_token"].strip()) >= 3
        and f["top_token"].strip().isalpha() and f["top_token"].strip().lower() not in STOPWORDS
    ]
    cands.sort(key=lambda f: -f["density"])
    chosen = cands[: args.n_features]
    gen = torch.Generator().manual_seed(0)

    per_feature = []
    totals = {f"{kind}@{s}": [0, 0] for kind in ("feature", "random") for s in args.scales}
    for f in chosen:
        targets = [f["top_token"]] + f["logits_up"][:5]
        feat_dir = sae.W_dec.data[f["id"]] / sae.input_scale
        rnd = torch.randn(feat_dir.shape, generator=gen)
        rnd_dir = rnd / rnd.norm() * feat_dir.norm()
        row = {"id": f["id"], "top_token": f["top_token"], "targets": targets, "rates": {}, "example": {}}
        for s in args.scales:
            alpha = s * f["max_act"]
            for kind, direction in (("feature", feat_dir), ("random", rnd_dir)):
                if s == 0 and kind == "random":
                    continue
                n_hit = n = 0
                for p in PROMPTS:
                    for seed in range(args.samples):
                        out = M.generate_steered(model, tok, p, meta["layer"], direction, alpha, args.tokens, device=dev, seed=seed)
                        n_hit += hits(out, targets)
                        n += 1
                        if seed == 0 and p == PROMPTS[0]:
                            row["example"][f"{kind}@{s}"] = p + out
                key = f"{kind}@{s}"
                row["rates"][key] = n_hit / n
                totals[key][0] += n_hit
                totals[key][1] += n
                if s == 0:  # unsteered baseline is shared by both kinds
                    row["rates"][f"random@{s}"] = n_hit / n
                    totals[f"random@{s}"][0] += n_hit
                    totals[f"random@{s}"][1] += n
        per_feature.append(row)
        print(json.dumps({"id": row["id"], "tok": row["top_token"], **row["rates"]}), flush=True)

    summary = {k: (v[0] / v[1] if v[1] else None) for k, v in totals.items()}
    out = {
        "sae": Path(args.sae).stem,
        "scales_in_units_of_feature_max_activation": args.scales,
        "prompts": PROMPTS,
        "samples_per_prompt": args.samples,
        "new_tokens": args.tokens,
        "n_features": len(chosen),
        "hit_rate": summary,
        "features": per_feature,
    }
    Path("reports/steering.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
