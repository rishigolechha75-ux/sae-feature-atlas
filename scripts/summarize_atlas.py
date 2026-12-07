"""Summary statistics of a built atlas (writes reports/atlas_summary.json)."""
import json
import statistics
import sys
from pathlib import Path

path = Path(sys.argv[1] if len(sys.argv) > 1 else "artifacts/atlas.json")
atlas = json.loads(path.read_text())
feats = atlas["features"]
alive = [f for f in feats if f["density"] > 0]
dens = [f["density"] for f in alive]
conc = [f["token_concentration"] for f in alive]
out = {
    "sae": atlas["meta"].get("sae"),
    "held_out_tokens": atlas["n_tokens"],
    "n_features": len(feats),
    "alive_on_held_out": len(alive),
    "density_median": statistics.median(dens),
    "features_density_gt_10pct": sum(d > 0.1 for d in dens),
    "features_density_lt_0.01pct": sum(d < 1e-4 for d in dens),
    "token_concentration_median": statistics.median(conc),
    "features_single_token_ge_0.9": sum(c >= 0.9 for c in conc),
    "densest": [{"id": f["id"], "density": f["density"], "top_token": f["top_token"]}
                for f in sorted(alive, key=lambda f: -f["density"])[:5]],
}
Path("reports/atlas_summary.json").write_text(json.dumps(out, indent=2, ensure_ascii=False))
print(json.dumps(out, indent=2, ensure_ascii=False))
