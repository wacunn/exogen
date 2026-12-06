"""Continuous background ad-hoc specimen producer for EXO-GEN continual training.

Runs alongside `train_continual_v2.py`, continuously rendering fresh `shard_size` multi-factor
shards into `--stream-dir/shard_0000`, `shard_0001`, ... up to `--target-total` cumulative faces
(accounting for already-existing base datasets such as `data/train_v04` [45k] + `shard_a` [30k]).

Each shard writes an atomic `_COMPLETE` sentinel only after all images and `.npy` label arrays
are flushed to disk, so the parallel GPU trainer can absorb new shards on the fly with zero races.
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


def count_completed_stream_images(stream_dir: str) -> int:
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
    ap.add_argument("--stream-dir", required=True, help="directory where shard_0000, shard_0001, ... are written")
    ap.add_argument("--shard-size", type=int, default=4000, help="specimens per ad-hoc shard (~1.5-2.5 min per shard)")
    ap.add_argument("--base-existing", type=int, default=75000, help="count of pre-existing cumulative faces")
    ap.add_argument("--target-total", type=int, default=1000000, help="stop once base + streamed >= target-total")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--workers", type=int, default=4, help="persistent render workers (4 leaves ample Metal headroom for GPU training)")
    ap.add_argument("--seed-prefix", default="adhoc_stream")
    a = ap.parse_args()

    _mark_dropbox_ignored(a.stream_dir)
    os.makedirs(a.stream_dir, exist_ok=True)

    # Keep two warm render settings alternating: fast LOD (rapid ad-hoc throughput) and high LOD (224x168 fine lip/pore mesh)
    settings_fast = RenderSettings(
        engine="EEVEE",
        size=a.size,
        samples=6,
        texture_size=512,
        device="AUTO",
        texture_backend="gpu",
        mesh_lod="fast",
        file_format="JPEG",
        jpeg_quality=95,
    )
    settings_high = RenderSettings(
        engine="EEVEE",
        size=a.size,
        samples=8,
        texture_size=512,
        device="AUTO",
        texture_backend="gpu",
        mesh_lod="high",
        file_format="JPEG",
        jpeg_quality=96,
    )

    shard_idx = 0
    while True:
        cur_total = a.base_existing + count_completed_stream_images(a.stream_dir)
        if cur_total >= a.target_total:
            print(f"[adhoc_producer] Reached target cumulative dataset size ({cur_total} >= {a.target_total}); exiting cleanly.", flush=True)
            break

        sdir = os.path.join(a.stream_dir, f"shard_{shard_idx:04d}")
        done_flag = os.path.join(sdir, "_COMPLETE")
        if os.path.exists(done_flag):
            shard_idx += 1
            continue

        os.makedirs(os.path.join(sdir, "images"), exist_ok=True)
        n = min(a.shard_size, a.target_total - cur_total)
        seed = f"{a.seed_prefix}_{shard_idx:04d}"

        vecs, cats, exprs, poses, lights, bgs, ids, _ = sample_multifactor_population(n, seed=seed)
        masks = observability_mask(vecs, cats)
        _atomic_save_npy(os.path.join(sdir, "vectors.npy"), vecs)
        _atomic_save_npy(os.path.join(sdir, "cats.npy"), cats)
        _atomic_save_npy(os.path.join(sdir, "masks.npy"), masks)
        _atomic_save_npy(os.path.join(sdir, "expressions.npy"), exprs)
        _atomic_save_npy(os.path.join(sdir, "poses.npy"), poses)
        _atomic_save_npy(os.path.join(sdir, "lightings.npy"), lights)
        _atomic_save_npy(os.path.join(sdir, "backgrounds.npy"), bgs)
        _atomic_save_npy(os.path.join(sdir, "identity_ids.npy"), ids)

        # Alternate 2 fast-LOD shards (rapid ad-hoc diversity) + 1 high-LOD shard (224x168 micro-anatomical mesh)
        use_high = (shard_idx % 3 == 0)
        lod_tag = "high-LOD" if use_high else "fast-LOD"
        settings = settings_high if use_high else settings_fast

        todo_i, todo_p = [], []
        for i in range(n):
            p = os.path.join(sdir, "images", _image_relpath(i, n, "jpg", False))
            if not os.path.exists(p):
                todo_i.append(i)
                todo_p.append(p)

        t0 = time.time()
        if todo_i:
            step = max(64, a.workers * 32)
            with AlienRenderPool(n_workers=a.workers, settings=settings) as pool:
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
            f.write(f"n={n}\nlod={lod_tag}\n")

        dt = max(1e-3, time.time() - t0)
        new_total = a.base_existing + count_completed_stream_images(a.stream_dir)
        print(
            f"[adhoc_producer] Published shard_{shard_idx:04d} ({n} {lod_tag} faces at {len(todo_i)/dt:.1f} img/s) "
            f"-> cumulative pool now {new_total:,} / {a.target_total:,}",
            flush=True,
        )
        shard_idx += 1


if __name__ == "__main__":
    main()
