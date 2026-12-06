"""Pure High-LOD (`224x168` foveated mesh + `1024x1024` PBR textures) `320x320` shard producer for `Set 3`.

Continuously streams razor-sharp High-LOD multi-factor shards (`mesh_lod="high"`, `texture_size=1024`,
`size=320`, `samples=10`, `jpeg_quality=96`) with elevated `uncorrelated_frac=0.28` and `humanoid_frac=0.14`
so fine oral (`Upper/Lower Lip Fullness`, `Philtrum`, `Lip Pigmentation`), nasal (`Septum Hang`, `Nose Tip`,
`Nasal Crest`, `Bridge Bump`), orbital (`Orbital Depth`, `Eye Protrusion`), dermal (`Pore Roughness`,
`Scar / Callus Relief`, `Clearcoat Gloss`, `Spot Density`), and bioluminescent (`Glyph/Cheek/Neck`) traits
are rendered at full geometric and texture fidelity without fast-LOD aliasing.
"""
from __future__ import annotations

import argparse
import os
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, SCRIPT_DIR)

import numpy as np

from exogen.latent import observability_mask
from exogen.realtime import AlienRenderPool
from exogen.render import LIGHT_PRESET_NAMES, RenderSettings
from make_dataset import _atomic_save_npy, _image_relpath, _mark_dropbox_ignored, sample_multifactor_population


def count_completed_images(stream_dir: str) -> int:
    if not os.path.isdir(stream_dir):
        return 0
    tot = 0
    for entry in os.scandir(stream_dir):
        if entry.is_dir() and os.path.exists(os.path.join(entry.path, "_COMPLETE")):
            vp = os.path.join(entry.path, "vectors.npy")
            if os.path.exists(vp):
                tot += len(np.load(vp, mmap_mode="r"))
    return tot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--stream-dir", default=os.path.join(REPO_ROOT, "data", "v3_pipeline", "set3_highlod_shards"))
    ap.add_argument("--shard-size", type=int, default=2000, help="specimens per pure High-LOD 1024px shard")
    ap.add_argument("--target-new", type=int, default=80000, help="stop once target-new High-LOD faces are generated")
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--texture-size", type=int, default=1024)
    ap.add_argument("--samples", type=int, default=10)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed-prefix", default="set3_highlod_1024")
    a = ap.parse_args()

    _mark_dropbox_ignored(a.stream_dir)
    os.makedirs(a.stream_dir, exist_ok=True)

    settings = RenderSettings(
        engine="EEVEE",
        size=a.size,
        samples=a.samples,
        texture_size=a.texture_size,
        device="AUTO",
        texture_backend="gpu",
        mesh_lod="high",
        file_format="JPEG",
        jpeg_quality=96,
    )

    shard_idx = 0
    with AlienRenderPool(n_workers=a.workers, settings=settings) as pool:
        while True:
            cur_new = count_completed_images(a.stream_dir)
            if cur_new >= a.target_new:
                print(f"[set3_producer] Reached target ({cur_new:,} >= {a.target_new:,} pure High-LOD faces); exiting.", flush=True)
                break

            sdir = os.path.join(a.stream_dir, f"shard_{shard_idx:04d}")
            done_flag = os.path.join(sdir, "_COMPLETE")
            if os.path.exists(done_flag):
                shard_idx += 1
                continue

            os.makedirs(os.path.join(sdir, "images"), exist_ok=True)
            n = min(a.shard_size, a.target_new - cur_new)
            seed = f"{a.seed_prefix}_{shard_idx:04d}"

            vecs, cats, exprs, poses, lights, bgs, ids, _ = sample_multifactor_population(
                n,
                seed=seed,
                uncorrelated_frac=0.28,
                mutation_frac=0.22,
                pair_frac=0.24,
                humanoid_frac=0.14,
            )
            masks = observability_mask(vecs, cats)
            _atomic_save_npy(os.path.join(sdir, "vectors.npy"), vecs)
            _atomic_save_npy(os.path.join(sdir, "cats.npy"), cats)
            _atomic_save_npy(os.path.join(sdir, "masks.npy"), masks)
            _atomic_save_npy(os.path.join(sdir, "expressions.npy"), exprs)
            _atomic_save_npy(os.path.join(sdir, "poses.npy"), poses)
            _atomic_save_npy(os.path.join(sdir, "lightings.npy"), lights)
            _atomic_save_npy(os.path.join(sdir, "backgrounds.npy"), bgs)
            _atomic_save_npy(os.path.join(sdir, "identity_ids.npy"), ids)

            todo_i, todo_p = [], []
            for i in range(n):
                p = os.path.join(sdir, "images", _image_relpath(i, n, "jpg", False))
                if not os.path.exists(p):
                    todo_i.append(i)
                    todo_p.append(p)

            t0 = time.time()
            if todo_i:
                step = max(64, a.workers * 24)
                for k in range(0, len(todo_i), step):
                    sl_i = todo_i[k:k + step]
                    sl_p = todo_p[k:k + step]
                    pool.render_batch(
                        (vecs[sl_i], cats[sl_i]),
                        sl_p,
                        yaw_deg=[float(poses[i, 0]) for i in sl_i],
                        pitch_deg=[float(poses[i, 1]) for i in sl_i],
                        roll_deg=[float(poses[i, 2]) for i in sl_i],
                        expressions=exprs[sl_i],
                        lightings=[LIGHT_PRESET_NAMES[int(lights[i])] for i in sl_i],
                        backgrounds=bgs[sl_i],
                    )

            with open(done_flag, "w") as f:
                f.write(f"n={n}\nlod=high-1024\nsize={a.size}\n")

            dt = max(1e-3, time.time() - t0)
            tot_done = count_completed_images(a.stream_dir)
            print(
                f"[set3_producer] Published shard_{shard_idx:04d} ({n} High-LOD 1024px faces at {len(todo_i)/dt:.1f} img/s) "
                f"-> {tot_done:,} / {a.target_new:,} new High-LOD faces",
                flush=True,
            )
            shard_idx += 1


if __name__ == "__main__":
    main()
