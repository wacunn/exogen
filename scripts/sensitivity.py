"""Measure per-dimension pixel sensitivity across base genomes (independent of any trained model).

Holds each base specimen's categorical bauplan fixed while flipping continuous dimension `d`
between -0.8 and +0.8. Because skin textures use continuous 3D spherical fields (no vector hashing),
inert dimension 110 measures the true renderer floor (~0.00000).

  python scripts/sensitivity.py --out models/sensitivity.csv --bases 3
"""
import argparse, csv, os, sys, tempfile
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from PIL import Image
from exogen.latent import DIM_CATEGORY, DIM_NAMES, SPECIES_NAMES, sample_genome
from exogen.render import AlienRenderer, RenderSettings

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--bases", type=int, default=3)
ap.add_argument("--size", type=int, default=128)
ap.add_argument("--samples", type=int, default=12)
ap.add_argument("--engine", default="CYCLES", choices=["CYCLES", "EEVEE"])
ap.add_argument("--device", default="AUTO")
a = ap.parse_args()

r = AlienRenderer(RenderSettings(size=a.size, samples=a.samples, texture_size=512, engine=a.engine, device=a.device))
tmp = os.path.join(tempfile.gettempdir(), f"_exogen_sens_{os.getpid()}.png")


def img(v, cats):
    r.render(v, tmp, cats=cats)
    return np.asarray(Image.open(tmp).convert("RGB"), float) / 255.0


eff = np.zeros((a.bases, 120))
for b in range(a.bases):
    sp = SPECIES_NAMES[(b * 3 + 1) % len(SPECIES_NAMES)]
    base_v, base_cats = sample_genome(f"sens-{b}", sp)
    for d in range(120):
        lo, hi = base_v.copy(), base_v.copy()
        lo[d], hi[d] = -0.8, 0.8
        eff[b, d] = np.abs(img(hi, base_cats) - img(lo, base_cats)).mean()
    print(f"base {b} ({sp}) done", flush=True)

with open(a.out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["dim", "name", "category", "mean_abs_pixel_change", *[f"base{b}" for b in range(a.bases)]])
    for d in range(120):
        w.writerow([d, DIM_NAMES[d], DIM_CATEGORY[d], f"{eff[:, d].mean():.5f}", *[f"{x:.5f}" for x in eff[:, d]]])
print("wrote", a.out)
