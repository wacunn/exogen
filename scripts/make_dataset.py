"""Render a training set of (image, 120-D continuous vector, 10 categorical bauplan indices, observability mask).

  python scripts/make_dataset.py --out data/train --n 30000 --size 224 --samples 16 --device METAL
Shard safely across processes with --start/--stop (same --seed produces identical genomes without write races).
Mixes species-prior draws with `--uncorrelated-frac` (default 0.45) uniform/hybrid draws so inverse models
decode arbitrary out-of-distribution combinations without relying on species stereotypes.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from exogen.latent import indices_to_cats, observability_mask, sample_population_genomes
from exogen.render import AlienRenderer, RenderSettings

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=10000)
ap.add_argument("--seed", default="train")
ap.add_argument("--uncorrelated-frac", type=float, default=0.45,
                help="fraction of decorrelated uniform [-1,1]^120 + uniform categorical draws for OOD robustness")
ap.add_argument("--size", type=int, default=224)
ap.add_argument("--samples", type=int, default=16)
ap.add_argument("--texture-size", type=int, default=512)
ap.add_argument("--device", default="AUTO")
ap.add_argument("--lighting", default="studio")
ap.add_argument("--engine", default="CYCLES", choices=["CYCLES", "EEVEE"])
ap.add_argument("--yaw", type=float, default=0.0)
ap.add_argument("--yaw-jitter", type=float, default=0.0, help="optional +/- yaw degrees jitter per sample")
ap.add_argument("--start", type=int, default=0)
ap.add_argument("--stop", type=int, default=None)
a = ap.parse_args()

os.makedirs(os.path.join(a.out, "images"), exist_ok=True)
vecs, cat_idx, species = sample_population_genomes(a.n, a.seed, uncorrelated_frac=a.uncorrelated_frac)
masks = observability_mask(vecs, cat_idx)


def _atomic_save_npy(path: str, arr: np.ndarray):
    tmp = f"{path}.tmp.{os.getpid()}.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)


vec_path = os.path.join(a.out, "vectors.npy")
if a.start == 0 or not os.path.exists(vec_path):
    _atomic_save_npy(vec_path, vecs)
    _atomic_save_npy(os.path.join(a.out, "cats.npy"), cat_idx)
    _atomic_save_npy(os.path.join(a.out, "masks.npy"), masks)
    meta_tmp = os.path.join(a.out, f"meta.json.tmp.{os.getpid()}")
    with open(meta_tmp, "w") as f:
        json.dump(dict(vars(a), species=species), f)
    os.replace(meta_tmp, os.path.join(a.out, "meta.json"))

r = AlienRenderer(RenderSettings(
    size=a.size,
    samples=a.samples,
    texture_size=a.texture_size,
    device=a.device,
    lighting=a.lighting,
    yaw_deg=a.yaw,
    engine=a.engine,
))
rng = np.random.default_rng(42)
yaws = a.yaw + (rng.uniform(-a.yaw_jitter, a.yaw_jitter, size=a.n) if a.yaw_jitter > 0 else np.zeros(a.n))

stop = a.stop or a.n
t0 = time.time()
for i in range(a.start, stop):
    path = os.path.join(a.out, "images", f"{i:06d}.png")
    if not os.path.exists(path):
        r.render(vecs[i], path, yaw_deg=float(yaws[i]), cats=indices_to_cats(cat_idx[i]))
    if (i - a.start) % 100 == 99:
        el = time.time() - t0
        print(f"[{i + 1}/{stop}] {el / (i - a.start + 1):.2f}s/img", flush=True)
print("done", flush=True)
