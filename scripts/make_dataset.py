"""Render a training set of (image, 120-D vector) pairs.

  python scripts/make_dataset.py --out data/train --n 20000 --size 128 --samples 12 --device METAL
Shard across processes with --start/--stop (same --seed gives the same vectors).
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from exogen.latent import sample_population
from exogen.render import AlienRenderer, RenderSettings

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=5000)
ap.add_argument("--seed", default="train")
ap.add_argument("--size", type=int, default=128)
ap.add_argument("--samples", type=int, default=12)
ap.add_argument("--texture-size", type=int, default=512)
ap.add_argument("--device", default="AUTO")
ap.add_argument("--lighting", default="studio")
ap.add_argument("--engine", default="CYCLES", choices=["CYCLES", "EEVEE"],
                help="EEVEE is far faster on a GPU; train and invert with the same engine")
ap.add_argument("--yaw", type=float, default=0.0)
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--stop", type=int, default=None)
a = ap.parse_args()

os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
vecs, species = sample_population(a.n, a.seed)
np.save(os.path.join(a.out, "vectors.npy"), vecs)
json.dump(dict(vars(a), species=species), open(os.path.join(a.out, "meta.json"), "w"))
r = AlienRenderer(RenderSettings(size=a.size, samples=a.samples, texture_size=a.texture_size,
                                 device=a.device, lighting=a.lighting, yaw_deg=a.yaw, engine=a.engine))
stop = a.stop or a.n
t0 = time.time()
for i in range(a.start, stop):
    path = os.path.join(a.out, "images", f"{i:06d}.png")
    if not os.path.exists(path):
        r.render(vecs[i], path)
    if (i - a.start) % 100 == 99:
        el = time.time() - t0
        print(f"[{i + 1}/{stop}] {el / (i - a.start + 1):.2f}s/img", flush=True)
print("done", flush=True)
