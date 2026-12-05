"""How much does each dimension change the rendered image? (independent of any trained model)

For several base vectors, render with dimension d at -0.8 and +0.8 and measure mean absolute pixel change.
Dimensions with ~0 change are invisible under these render settings; an encoder cannot recover them.

  python scripts/sensitivity.py --out models/sensitivity.csv --bases 3
"""
import argparse, csv, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from PIL import Image
from exogen.latent import sample, DIM_NAMES, DIM_CATEGORY, SPECIES_NAMES
from exogen.render import AlienRenderer, RenderSettings

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--bases", type=int, default=3)
ap.add_argument("--size", type=int, default=128)
ap.add_argument("--samples", type=int, default=12)
ap.add_argument("--device", default="AUTO")
a = ap.parse_args()

r = AlienRenderer(RenderSettings(size=a.size, samples=a.samples, texture_size=512, device=a.device))
tmp = "/tmp/_sens.png"


def img(v):
    r.render(v, tmp)
    return np.asarray(Image.open(tmp).convert("RGB"), float) / 255.0


eff = np.zeros((a.bases, 120))
for b in range(a.bases):
    base = sample(f"sens-{b}", SPECIES_NAMES[(b * 3 + 1) % len(SPECIES_NAMES)])
    for d in range(120):
        lo, hi = base.copy(), base.copy()
        lo[d], hi[d] = -0.8, 0.8
        eff[b, d] = np.abs(img(hi) - img(lo)).mean()
    print(f"base {b} done", flush=True)
with open(a.out, "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["dim", "name", "category", "mean_abs_pixel_change", *[f"base{b}" for b in range(a.bases)]])
    for d in range(120):
        w.writerow([d, DIM_NAMES[d], DIM_CATEGORY[d], f"{eff[:, d].mean():.5f}", *[f"{x:.5f}" for x in eff[:, d]]])
print("wrote", a.out)
