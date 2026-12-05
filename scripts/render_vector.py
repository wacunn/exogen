"""Render one genome (JSON object {'cats': ..., 'vector': [...]}, 120-number JSON list, or .npy file).

  python scripts/render_vector.py --vector liked.json --out liked.png --device METAL
  python scripts/render_vector.py --vector "[0.12, -0.4, ...]" --cats '{"mouth_type":"none","eye_count":"cyclops"}' --out liked.png
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from exogen.latent import normalize_cats
from exogen.render import AlienRenderer, settings_for

ap = argparse.ArgumentParser()
ap.add_argument("--vector", required=True, help="JSON genome file, .npy file, or JSON literal")
ap.add_argument("--cats", default=None, help="Optional JSON dict overriding categorical traits")
ap.add_argument("--out", required=True)
ap.add_argument("--views", type=float, nargs="+", default=[0.0])
ap.add_argument("--quality", default="draft", choices=["realtime", "preview", "draft", "final"])
ap.add_argument("--expr", default=None, help="Optional expression name (e.g. flare, coil, flush, gular) or 10-number JSON list")
ap.add_argument("--intensity", type=float, default=1.0, help="Expression intensity in [0.0, 1.0]")
ap.add_argument("--engine", default=None, choices=["EEVEE", "CYCLES"])
ap.add_argument("--size", type=int, default=None)
ap.add_argument("--samples", type=int, default=None)
ap.add_argument("--texture-size", type=int, default=None)
ap.add_argument("--lighting", default="studio")
ap.add_argument("--device", default="AUTO")
a = ap.parse_args()

src = a.vector
cats = None
if src.endswith(".npy"):
    v = np.load(src)
else:
    raw = json.load(open(src)) if os.path.exists(src) else json.loads(src)
    if isinstance(raw, dict) and "vector" in raw:
        v = np.array(raw["vector"], float)
        cats = raw.get("cats")
    else:
        v = np.array(raw, float)

assert v.shape == (120,), f"expected 120 numbers, got {v.shape}"
v = np.clip(v, -1, 1).astype(np.float32)
cats = normalize_cats(cats, v)
if a.cats:
    cats.update(json.loads(a.cats))
    cats = normalize_cats(cats, v)

r = AlienRenderer(settings_for(
    a.quality,
    engine=a.engine,
    size=a.size,
    samples=a.samples,
    texture_size=a.texture_size,
    lighting=a.lighting,
    device=a.device,
))
expr_val = None
if a.expr:
    s_ex = a.expr.strip()
    expr_val = json.loads(s_ex) if s_ex.startswith(("[", "{")) else s_ex

stem, ext = os.path.splitext(a.out)
for yaw in a.views:
    path = a.out if len(a.views) == 1 else f"{stem}_yaw{int(yaw):+d}{ext or '.png'}"
    r.render(v, path, yaw_deg=yaw, cats=cats, expr=expr_val, intensity=a.intensity)
    print("wrote", path)
np.save(stem + ".npy", v)
with open(stem + ".json", "w") as f:
    json.dump({"cats": cats, "vector": [round(float(x), 5) for x in v]}, f, indent=2)
