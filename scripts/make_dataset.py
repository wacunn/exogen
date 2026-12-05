"""Render a training set of (image, 120-D continuous vector, 10 categorical bauplan indices, observability mask).

  # Standard Cycles dataset
  python scripts/make_dataset.py --out data/train --n 30000 --size 224 --samples 16 --device METAL

  # Million-scale high-throughput dataset (multi-worker Eevee + GPU textures + fast LOD + compact JPEG)
  python scripts/make_dataset.py --out data/train_1m --n 1000000 --engine EEVEE --samples 8 --fast --format jpg --workers 4

Shard safely across machines/processes with --start/--stop (same --seed produces identical genomes without write races).
Automatically uses 1,000-file shard subdirectories (`images/0000/0000000.jpg`) when `--n >= 100000` so million-image
datasets never hit filesystem single-directory bottlenecks.
"""
import argparse, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from exogen.latent import indices_to_cats, observability_mask, sample_population_genomes
from exogen.render import AlienRenderer, RenderSettings


def _atomic_save_npy(path: str, arr: np.ndarray):
    tmp = f"{path}.tmp.{os.getpid()}.npy"
    np.save(tmp, arr)
    os.replace(tmp, path)


def _image_relpath(i: int, total_n: int, ext: str, sharded: bool) -> str:
    if sharded:
        width = max(7, len(str(max(0, total_n - 1))))
        return os.path.join(f"{i // 1000:04d}", f"{i:0{width}d}.{ext}")
    width = max(6, len(str(max(0, total_n - 1))))
    return f"{i:0{width}d}.{ext}"


if __name__ == "__main__":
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
    ap.add_argument("--format", default="png", choices=["png", "jpg"],
                    help="image format (use jpg for 100k-10M datasets: ~6x smaller on disk and faster I/O)")
    ap.add_argument("--jpeg-quality", type=int, default=94)
    ap.add_argument("--fast", action="store_true",
                    help="use fast foveated mesh LOD (144x108) + GPU texture synthesis")
    ap.add_argument("--texture-backend", default="auto", choices=["auto", "gpu", "numpy"])
    ap.add_argument("--workers", type=int, default=1,
                    help="number of persistent parallel render worker processes")
    ap.add_argument("--yaw", type=float, default=0.0)
    ap.add_argument("--yaw-jitter", type=float, default=0.0, help="optional +/- yaw degrees jitter per sample")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=None)
    a = ap.parse_args()

    img_root = os.path.join(a.out, "images")
    os.makedirs(img_root, exist_ok=True)
    sharded = a.n >= 100_000
    ext = "jpg" if a.format == "jpg" else "png"

    vecs, cat_idx, species = sample_population_genomes(a.n, a.seed, uncorrelated_frac=a.uncorrelated_frac)
    masks = observability_mask(vecs, cat_idx)

    vec_path = os.path.join(a.out, "vectors.npy")
    if a.start == 0 or not os.path.exists(vec_path):
        _atomic_save_npy(vec_path, vecs)
        _atomic_save_npy(os.path.join(a.out, "cats.npy"), cat_idx)
        _atomic_save_npy(os.path.join(a.out, "masks.npy"), masks)
        meta_tmp = os.path.join(a.out, f"meta.json.tmp.{os.getpid()}")
        meta = dict(vars(a), sharded=sharded, format=ext)
        if a.n <= 100_000:
            meta["species"] = species
        with open(meta_tmp, "w") as f:
            json.dump(meta, f)
        os.replace(meta_tmp, os.path.join(a.out, "meta.json"))

    settings = RenderSettings(
        size=a.size,
        samples=a.samples,
        texture_size=a.texture_size,
        device=a.device,
        lighting=a.lighting,
        yaw_deg=a.yaw,
        engine=a.engine,
        texture_backend=a.texture_backend,
        mesh_lod="fast" if a.fast else "high",
        file_format="JPEG" if ext == "jpg" else "PNG",
        jpeg_quality=a.jpeg_quality,
    )

    rng = np.random.default_rng(42)
    yaws = a.yaw + (rng.uniform(-a.yaw_jitter, a.yaw_jitter, size=a.n) if a.yaw_jitter > 0 else np.zeros(a.n))

    stop = min(a.n, a.stop if a.stop is not None else a.n)
    todo_idx = []
    todo_paths = []
    for i in range(a.start, stop):
        p = os.path.join(img_root, _image_relpath(i, a.n, ext, sharded))
        if not os.path.exists(p):
            todo_idx.append(i)
            todo_paths.append(p)

    total_todo = len(todo_idx)
    if total_todo == 0:
        print("all requested images already exist; done", flush=True)
        sys.exit(0)

    t0 = time.time()
    if a.workers <= 1:
        r = AlienRenderer(settings)
        for count, (i, path) in enumerate(zip(todo_idx, todo_paths), start=1):
            os.makedirs(os.path.dirname(path), exist_ok=True)
            r.render(vecs[i], path, yaw_deg=float(yaws[i]), cats=indices_to_cats(cat_idx[i]))
            if count % 100 == 0 or count == total_todo:
                el = time.time() - t0
                rate = count / max(el, 1e-6)
                print(f"[{count}/{total_todo}] {rate:.2f} img/s ({1000.0 / rate:.1f} ms/img)", flush=True)
    else:
        from exogen.realtime import AlienRenderPool
        step = max(64, a.workers * 32)
        with AlienRenderPool(n_workers=a.workers, settings=settings) as pool:
            done_n = 0
            for k in range(0, total_todo, step):
                sl_i = todo_idx[k:k + step]
                sl_p = todo_paths[k:k + step]
                sl_genomes = (vecs[sl_i], cat_idx[sl_i])
                sl_yaws = [float(yaws[i]) for i in sl_i]
                pool.render_batch(sl_genomes, sl_p, yaw_deg=sl_yaws)
                done_n += len(sl_i)
                el = time.time() - t0
                rate = done_n / max(el, 1e-6)
                print(f"[{done_n}/{total_todo}] {rate:.2f} img/s ({1000.0 / rate:.1f} ms/img across {a.workers} workers)", flush=True)
    print("done", flush=True)
