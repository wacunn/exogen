"""Render a stimulus set: high-quality images plus a CSV of every vector, for experiments.

  # 40 individuals of one species, front and 3/4 views, Metal GPU on a Mac
  python scripts/render_stimuli.py --out stimuli/spire --species spire --n 40 --views 0 30 --quality final

  # a population across all species
  python scripts/render_stimuli.py --out stimuli/mixed --n 60

  # individuals of the same species as an existing vector (e.g. one you liked)
  python scripts/render_stimuli.py --out stimuli/family --base liked.npy --n 24
Every image is reproducible from its row in vectors.csv (same settings -> same pixels).
"""
import argparse, csv, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from PIL import Image
from exogen.latent import sample, sample_individual, sample_population, DIM_NAMES
from exogen.render import AlienRenderer, settings_for

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=24)
ap.add_argument("--species", default=None, help="one species for all; default = mixed population")
ap.add_argument("--base", default=None, help=".npy vector: render new individuals of its species")
ap.add_argument("--seed", default="stimuli")
ap.add_argument("--views", type=float, nargs="+", default=[0.0])
ap.add_argument("--quality", default="draft", choices=["preview", "draft", "final"],
                help="preview: Eevee 384px (sub-second on a GPU); draft: Cycles 384px/24 samples; final: Cycles 768px/128 samples")
ap.add_argument("--engine", default=None, choices=["EEVEE", "CYCLES"])
ap.add_argument("--size", type=int, default=None)
ap.add_argument("--samples", type=int, default=None)
ap.add_argument("--texture-size", type=int, default=None)
ap.add_argument("--lighting", default="studio")
ap.add_argument("--background", type=float, nargs=3, default=[0.02, 0.025, 0.03])
ap.add_argument("--device", default="AUTO", help="AUTO uses Metal on Apple silicon")
ap.add_argument("--sheet", action="store_true", help="also write a contact sheet")
a = ap.parse_args()

os.makedirs(a.out, exist_ok=True)
if a.base:
    base = np.load(a.base)
    vecs = np.stack([sample_individual(base, f"{a.seed}-{i}") for i in range(a.n)]); labels = ["individual"] * a.n
elif a.species:
    vecs = np.stack([sample(f"{a.seed}-{i}", a.species) for i in range(a.n)]); labels = [a.species] * a.n
else:
    vecs, labels = sample_population(a.n, a.seed)

r = AlienRenderer(settings_for(a.quality, engine=a.engine, size=a.size, samples=a.samples, texture_size=a.texture_size, lighting=a.lighting,
                                 background=tuple(a.background), device=a.device))
paths = []
with open(os.path.join(a.out, "vectors.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["stimulus_id", "species", "yaw_deg", "file", *DIM_NAMES])
    for i, v in enumerate(vecs):
        for yaw in a.views:
            fn = f"alien_{i:04d}_yaw{int(yaw):+d}.png"
            r.render(v, os.path.join(a.out, fn), yaw_deg=yaw)
            paths.append(fn)
            w.writerow([f"alien_{i:04d}", labels[i], yaw, fn, *[f"{x:.4f}" for x in v]])
np.save(os.path.join(a.out, "vectors.npy"), vecs)
json.dump(vars(a), open(os.path.join(a.out, "settings.json"), "w"), indent=1)

if a.sheet:
    t = 192
    cols = min(8, len(paths))
    rows = (len(paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * t, rows * t))
    for k, fn in enumerate(paths):
        sheet.paste(Image.open(os.path.join(a.out, fn)).convert("RGB").resize((t, t)), ((k % cols) * t, (k // cols) * t))
    sheet.save(os.path.join(a.out, "contact_sheet.jpg"), quality=90)
print(f"wrote {len(paths)} images to {a.out}")
