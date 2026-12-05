"""Render a stimulus set: high-quality images plus CSV/NPY of every hybrid genome (10 categorical + 120 continuous).

  # 40 individuals of one species (sharing categorical bauplan, varying individuating anatomy)
  python scripts/render_stimuli.py --out stimuli/spire --species spire --n 40 --views 0 30 --quality final

  # diverse population across all 11 species priors
  python scripts/render_stimuli.py --out stimuli/mixed --n 60 --sheet

  # individuals of the same species/bauplan as an existing genome (.json or .npy)
  python scripts/render_stimuli.py --out stimuli/family --base liked.json --n 24
"""
import argparse, csv, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from PIL import Image
from exogen.latent import (
    CAT_NAMES,
    DIM_NAMES,
    cats_to_indices,
    indices_to_cats,
    infer_cats_from_vector,
    normalize_cats,
    sample_genome,
    sample_individual_genome,
    sample_population_genomes,
)
from exogen.render import AlienRenderer, settings_for

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--n", type=int, default=24)
ap.add_argument("--species", default=None, help="one species for all; default = mixed population across all priors")
ap.add_argument("--base", default=None, help=".json or .npy genome: render new individuals of its species bauplan")
ap.add_argument("--uncorrelated-frac", type=float, default=0.0, help="fraction of prior-free hybrid draws")
ap.add_argument("--seed", default="stimuli")
ap.add_argument("--views", type=float, nargs="+", default=[0.0])
ap.add_argument("--quality", default="draft", choices=["realtime", "preview", "draft", "final"])
ap.add_argument("--engine", default=None, choices=["EEVEE", "CYCLES"])
ap.add_argument("--size", type=int, default=None)
ap.add_argument("--samples", type=int, default=None)
ap.add_argument("--texture-size", type=int, default=None)
ap.add_argument("--lighting", default="studio")
ap.add_argument("--background", type=float, nargs=3, default=[0.02, 0.025, 0.03])
ap.add_argument("--device", default="AUTO", help="AUTO uses Metal on Apple silicon")
ap.add_argument("--workers", type=int, default=1, help="parallel render worker processes")
ap.add_argument("--format", default="png", choices=["png", "jpg"])
ap.add_argument("--sheet", action="store_true", help="also write a contact sheet")
a = ap.parse_args()

os.makedirs(a.out, exist_ok=True)
if a.base:
    if a.base.endswith(".json"):
        raw = json.load(open(a.base))
        base_v = np.array(raw["vector"] if isinstance(raw, dict) else raw, dtype=np.float32)
        base_cats = normalize_cats(raw.get("cats") if isinstance(raw, dict) else None, base_v)
    else:
        base_v = np.load(a.base).astype(np.float32)
        base_cats = infer_cats_from_vector(base_v)
    genomes = [sample_individual_genome(base_v, base_cats, f"{a.seed}-{i}") for i in range(a.n)]
    vecs = np.stack([g[0] for g in genomes])
    cat_idx = np.stack([cats_to_indices(g[1]) for g in genomes])
    labels = ["individual"] * a.n
elif a.species:
    genomes = [sample_genome(f"{a.seed}-{i}", a.species) for i in range(a.n)]
    vecs = np.stack([g[0] for g in genomes])
    cat_idx = np.stack([cats_to_indices(g[1]) for g in genomes])
    labels = [a.species] * a.n
else:
    vecs, cat_idx, labels = sample_population_genomes(a.n, a.seed, uncorrelated_frac=a.uncorrelated_frac)

settings = settings_for(
    a.quality,
    engine=a.engine,
    size=a.size,
    samples=a.samples,
    texture_size=a.texture_size,
    lighting=a.lighting,
    background=tuple(a.background),
    device=a.device,
    file_format="JPEG" if a.format == "jpg" else "PNG",
)

ext = "jpg" if a.format == "jpg" else "png"
paths = []
jobs = []
with open(os.path.join(a.out, "vectors.csv"), "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["stimulus_id", "species", "yaw_deg", "file", *CAT_NAMES, *DIM_NAMES])
    for i, v in enumerate(vecs):
        cats_d = indices_to_cats(cat_idx[i])
        cat_vals = [cats_d[cid] for cid in CAT_NAMES]
        for yaw in a.views:
            fn = f"alien_{i:04d}_yaw{int(yaw):+d}.{ext}"
            paths.append(fn)
            jobs.append((v, cats_d, os.path.join(a.out, fn), float(yaw)))
            w.writerow([f"alien_{i:04d}", labels[i], yaw, fn, *cat_vals, *[f"{x:.4f}" for x in v]])

if a.workers <= 1:
    r = AlienRenderer(settings)
    for v, cats_d, full_p, yaw in jobs:
        r.render(v, full_p, yaw_deg=yaw, cats=cats_d)
else:
    from exogen.realtime import AlienRenderPool
    with AlienRenderPool(n_workers=a.workers, settings=settings) as pool:
        pool.render_batch(
            [(j[0], j[1]) for j in jobs],
            [j[2] for j in jobs],
            yaw_deg=[j[3] for j in jobs],
        )

np.save(os.path.join(a.out, "vectors.npy"), vecs)
np.save(os.path.join(a.out, "cats.npy"), cat_idx)
json.dump(vars(a), open(os.path.join(a.out, "settings.json"), "w"), indent=2)

if a.sheet:
    t = 224
    cols = min(8, len(paths))
    rows = (len(paths) + cols - 1) // cols
    sheet = Image.new("RGB", (cols * t, rows * t))
    for k, fn in enumerate(paths):
        sheet.paste(Image.open(os.path.join(a.out, fn)).convert("RGB").resize((t, t), Image.LANCZOS), ((k % cols) * t, (k // cols) * t))
    sheet.save(os.path.join(a.out, "contact_sheet.jpg"), quality=92)
print(f"wrote {len(paths)} images to {a.out}")
