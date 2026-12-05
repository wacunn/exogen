"""Render one vector, e.g. one copied from the browser slider page ("API / Vector" -> Copy JSON).

  python scripts/render_vector.py --vector liked.json --out liked.png --device METAL
  python scripts/render_vector.py --vector "[0.12, -0.4, ...]" --out liked.png
Also saves the vector as .npy next to the image (usable with render_stimuli.py --base).
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from exogen.render import AlienRenderer, settings_for

ap = argparse.ArgumentParser()
ap.add_argument("--vector", required=True, help="JSON file, .npy file, or a JSON list literal")
ap.add_argument("--out", required=True)
ap.add_argument("--views", type=float, nargs="+", default=[0.0])
ap.add_argument("--quality", default="draft", choices=["preview", "draft", "final"],
                help="preview: Eevee 384px (sub-second on a GPU); draft: Cycles 384px/24 samples; final: Cycles 768px/128 samples")
ap.add_argument("--engine", default=None, choices=["EEVEE", "CYCLES"])
ap.add_argument("--size", type=int, default=None)
ap.add_argument("--samples", type=int, default=None)
ap.add_argument("--texture-size", type=int, default=None)
ap.add_argument("--lighting", default="studio")
ap.add_argument("--device", default="AUTO", help="AUTO uses Metal on Apple silicon")
a = ap.parse_args()

src = a.vector
if src.endswith(".npy"):
    v = np.load(src)
elif os.path.exists(src):
    v = np.array(json.load(open(src)), float)
else:
    v = np.array(json.loads(src), float)
assert v.shape == (120,), f"expected 120 numbers, got {v.shape}"
v = np.clip(v, -1, 1).astype(np.float32)

r = AlienRenderer(settings_for(a.quality, engine=a.engine, size=a.size, samples=a.samples, texture_size=a.texture_size,
                                 lighting=a.lighting, device=a.device))
stem, ext = os.path.splitext(a.out)
for yaw in a.views:
    path = a.out if len(a.views) == 1 else f"{stem}_yaw{int(yaw):+d}{ext or '.png'}"
    r.render(v, path, yaw_deg=yaw)
    print("wrote", path)
np.save(stem + ".npy", v)
