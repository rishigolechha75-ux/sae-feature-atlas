"""Command-line entry point: ``python -m saeatlas.cli <command>``.

Commands
  harvest   download WikiText-2, run GPT-2, store layer activations
  train     train one SAE and save it to artifacts/
  atlas     build the feature atlas JSON for a trained SAE
  steer     generate text with a feature direction added to the residual
  serve     start the API + feature browser
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from . import model as M
from .pipeline import harvest_split, load_acts, load_meta, load_tokens
from .sae import SAEConfig, SparseAutoencoder
from .train import TrainConfig, train_sae


def cmd_harvest(a) -> None:
    for split, n in (("validation", a.val_tokens), ("train", a.train_tokens)):
        print(json.dumps(harvest_split(split, n, layer=a.layer, model_name=a.model, device=a.device)))


def cmd_train(a) -> None:
    meta = load_meta("train")
    d = meta["d_model"]
    cfg = SAEConfig(d, d * a.expansion, kind=a.kind, k=a.k, l1_coeff=a.l1)
    dev = M.pick_device(a.device)
    sae, summary = train_sae(load_acts("train"), cfg, TrainConfig(epochs=a.epochs, device=dev), verbose=a.verbose)
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    torch.save(sae.state(), out)
    print(json.dumps({"saved": str(out), **summary}))


def load_sae(path: str) -> SparseAutoencoder:
    return SparseAutoencoder.from_state(torch.load(path, map_location="cpu", weights_only=False))


def cmd_atlas(a) -> None:
    from .atlas import build_atlas, save_atlas

    meta = load_meta("validation")
    dev = M.pick_device(a.device)
    model, tok = M.load_model(meta["model"], "cpu")
    sae = load_sae(a.sae)
    atlas = build_atlas(
        sae,
        load_acts("validation"),
        load_tokens("validation"),
        tok,
        model.lm_head.weight.data,
        n_top=a.n_top,
        device=dev,
        meta={"sae": Path(a.sae).stem, "model": meta["model"], "layer": meta["layer"], **sae.state()["cfg"]},
    )
    save_atlas(atlas, Path(a.out))
    print(f"wrote {a.out} with {len(atlas['features'])} features")


def cmd_steer(a) -> None:
    meta = load_meta("train")
    model, tok = M.load_model(meta["model"], "cpu")
    sae = load_sae(a.sae)
    direction = sae.W_dec.data[a.feature] / sae.input_scale
    for alpha in a.alpha:
        text = M.generate_steered(model, tok, a.prompt, meta["layer"], direction, alpha, a.tokens, seed=a.seed)
        print(f"--- alpha={alpha}\n{a.prompt}{text}\n")


def cmd_serve(a) -> None:
    import uvicorn

    from .api import create_app

    uvicorn.run(create_app(Path(a.atlas), sae_path=a.sae), host=a.host, port=a.port)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="saeatlas")
    sub = p.add_subparsers(dest="cmd", required=True)

    h = sub.add_parser("harvest")
    h.add_argument("--model", default="gpt2")
    h.add_argument("--layer", type=int, default=6)
    h.add_argument("--train-tokens", type=int, default=1_200_000)
    h.add_argument("--val-tokens", type=int, default=200_000)
    h.add_argument("--device", default="auto")
    h.set_defaults(fn=cmd_harvest)

    t = sub.add_parser("train")
    t.add_argument("--kind", choices=["topk", "batchtopk", "relu"], default="topk")
    t.add_argument("--k", type=int, default=32)
    t.add_argument("--l1", type=float, default=5.0)
    t.add_argument("--expansion", type=int, default=8)
    t.add_argument("--epochs", type=float, default=3.0)
    t.add_argument("--device", default="auto")
    t.add_argument("--out", default="artifacts/topk_k32.pt")
    t.add_argument("--verbose", action="store_true")
    t.set_defaults(fn=cmd_train)

    at = sub.add_parser("atlas")
    at.add_argument("--sae", default="artifacts/topk_k32.pt")
    at.add_argument("--out", default="artifacts/atlas.json")
    at.add_argument("--n-top", type=int, default=12)
    at.add_argument("--device", default="auto")
    at.set_defaults(fn=cmd_atlas)

    s = sub.add_parser("steer")
    s.add_argument("--sae", default="artifacts/topk_k32.pt")
    s.add_argument("--feature", type=int, required=True)
    s.add_argument("--prompt", default="The weather today is")
    s.add_argument("--alpha", type=float, nargs="+", default=[0.0, 20.0, 40.0])
    s.add_argument("--tokens", type=int, default=30)
    s.add_argument("--seed", type=int, default=0)
    s.set_defaults(fn=cmd_steer)

    sv = sub.add_parser("serve")
    sv.add_argument("--atlas", default="artifacts/atlas.json")
    sv.add_argument("--sae", default="artifacts/topk_k32.pt", help="enables /api/steer if the file exists")
    sv.add_argument("--host", default="127.0.0.1")
    sv.add_argument("--port", type=int, default=8000)
    sv.set_defaults(fn=cmd_serve)

    a = p.parse_args(argv)
    a.fn(a)


if __name__ == "__main__":
    main()
