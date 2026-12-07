"""FastAPI app serving the feature atlas, plus an optional steering endpoint."""
from __future__ import annotations

from pathlib import Path

from fastapi import FastAPI, HTTPException, Query
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from .atlas import load_atlas

STATIC = Path(__file__).parent / "static"
SORT_KEYS = {
    "density": lambda f: -f["density"],
    "max_act": lambda f: -f["max_act"],
    "concentration": lambda f: -f["token_concentration"],
    "id": lambda f: f["id"],
}


class SteerRequest(BaseModel):
    feature: int = Field(ge=0)
    prompt: str = Field(min_length=1, max_length=400)
    alpha: float = Field(default=20.0, ge=-200, le=200)
    tokens: int = Field(default=30, ge=1, le=80)
    seed: int = 0


def summary(f: dict) -> dict:
    return {
        "id": f["id"],
        "density": f["density"],
        "max_act": f["max_act"],
        "token_concentration": f["token_concentration"],
        "top_token": f["top_token"],
        "logits_up": f["logits_up"][:4],
    }


def create_app(atlas_path: Path | None = None, atlas: dict | None = None, sae_path: str | None = None, steerer=None) -> FastAPI:
    """Build the app.

    ``steerer`` is a callable ``(feature, prompt, alpha, tokens, seed) -> str``;
    if omitted and ``sae_path`` exists, GPT-2 and the SAE are loaded lazily on
    the first steering request.
    """
    data = atlas if atlas is not None else load_atlas(atlas_path)
    feats = data["features"]
    app = FastAPI(title="SAE Feature Atlas")
    state = {"steerer": steerer}

    def get_steerer():
        if state["steerer"] is None:
            if not sae_path or not Path(sae_path).exists():
                raise HTTPException(503, "steering needs a trained SAE (artifacts/*.pt)")
            state["steerer"] = _default_steerer(sae_path, data["meta"])
        return state["steerer"]

    @app.get("/api/meta")
    def meta():
        alive = sum(1 for f in feats if f["density"] > 0)
        return {**data["meta"], "n_features": len(feats), "alive": alive, "n_tokens": data["n_tokens"]}

    @app.get("/api/features")
    def list_features(
        sort: str = "density",
        q: str = "",
        min_density: float = Query(0.0, ge=0, le=1),
        offset: int = Query(0, ge=0),
        limit: int = Query(50, ge=1, le=500),
    ):
        if sort not in SORT_KEYS:
            raise HTTPException(400, f"sort must be one of {sorted(SORT_KEYS)}")
        ql = q.strip().lower()
        rows = [f for f in feats if f["density"] >= min_density and f["density"] > 0]
        if ql:
            rows = [
                f for f in rows
                if ql in f["top_token"].lower() or any(ql in t.lower() for t in f["logits_up"])
            ]
        rows.sort(key=SORT_KEYS[sort])
        return {"total": len(rows), "items": [summary(f) for f in rows[offset : offset + limit]]}

    @app.get("/api/features/{fid}")
    def get_feature(fid: int):
        if not 0 <= fid < len(feats):
            raise HTTPException(404, "no such feature")
        return feats[fid]

    @app.post("/api/steer")
    def steer(req: SteerRequest):
        if req.feature >= len(feats):
            raise HTTPException(404, "no such feature")
        fn = get_steerer()
        base = fn(req.feature, req.prompt, 0.0, req.tokens, req.seed)
        steered = fn(req.feature, req.prompt, req.alpha, req.tokens, req.seed)
        return {"prompt": req.prompt, "baseline": base, "steered": steered, "alpha": req.alpha}

    if STATIC.exists():
        app.mount("/static", StaticFiles(directory=STATIC), name="static")

        @app.get("/")
        def index():
            return FileResponse(STATIC / "index.html")

    return app


def _default_steerer(sae_path: str, meta: dict):
    import torch

    from . import model as M
    from .sae import SparseAutoencoder

    model, tok = M.load_model(meta.get("model", "gpt2"), "cpu")
    sae = SparseAutoencoder.from_state(torch.load(sae_path, map_location="cpu", weights_only=False))
    layer = meta.get("layer", 6)

    def run(feature, prompt, alpha, tokens, seed):
        direction = sae.W_dec.data[feature] / sae.input_scale
        return M.generate_steered(model, tok, prompt, layer, direction, alpha, tokens, seed=seed)

    return run
