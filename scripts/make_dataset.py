"""Render a multi-factor training dataset of EXO-GEN specimens:
  - 120-D continuous morphological vectors (`vectors.npy`)
  - 10 discrete bauplan indices (`cats.npy`)
  - Conditional observability masks (`masks.npy`)
  - 10-D continuous non-human expression vectors (`expressions.npy`)
  - 3D camera poses `[yaw_deg, pitch_deg, roll_deg]` (`poses.npy`)
  - Illumination preset indices (`lightings.npy`) & RGB backdrops (`backgrounds.npy`)
  - Split-safe specimen identity IDs (`identity_ids.npy`) including conspecific mutations
    and multi-condition same-identity pairs for expression/lighting/pose disentanglement.

Examples:
  # Multi-factor GPU-accelerated dataset on Apple Silicon / CUDA
  python scripts/make_dataset.py --out data/train_v04 --n 45000 --size 224 --engine EEVEE --samples 6 --fast --format jpg --workers 8

  # Million-scale high-throughput dataset (sharded automatically across 1,000-file subdirs)
  python scripts/make_dataset.py --out data/train_1m --n 1000000 --size 224 --engine EEVEE --samples 6 --fast --format jpg --workers 8

Shard safely across machines/processes with `--start` / `--stop` (same `--seed` produces identical genomes and nuisance factors).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np

from exogen.expressions import N_EXPRESSIONS
from exogen.latent import (
    DEFAULT_CATS,
    N_CATS,
    N_DIMS,
    SPECIES_NAMES,
    cats_to_indices,
    indices_to_cats,
    observability_mask,
    sample_genome,
    sample_individual_genome,
    sample_population_genomes,
    sample_uncorrelated_genomes,
)
from exogen.render import AlienRenderer, LIGHT_PRESET_NAMES, RenderSettings


def _rng(seed_str: str) -> np.random.Generator:
    h = hashlib.sha256(seed_str.encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def _mark_dropbox_ignored(path: str):
    """Prevent cloud-sync daemons on macOS/Linux from uploading multi-GB dataset shards."""
    if sys.platform == "darwin":
        targets = [os.path.abspath(path)]
        parent = os.path.dirname(os.path.abspath(path))
        if os.path.basename(parent) == "data":
            targets.insert(0, parent)
        for t in targets:
            os.makedirs(t, exist_ok=True)
            try:
                subprocess.run(
                    ["xattr", "-w", "com.dropbox.ignored", "1", t],
                    check=False,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                )
            except Exception:
                pass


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


def _sample_humanoid_bridge_genome(rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray]:
    """Sample a bilateral lidded/bridged/lipped humanoid-bauplan genome spanning broad craniofacial & skin diversity."""
    v = np.clip(rng.normal(0.0, 0.56, size=N_DIMS), -1.0, 1.0).astype(np.float32)
    # Keep appendages, extreme non-human scales/carapace, and biolum subdued while varying facial structure & tone widely
    v[[1, 2, 8, 19, 20, 27, 35, 47, 65, 66, 68, 69, 72, 73, 74, 75, 76, 89, 105]] = rng.uniform(-1.0, -0.45, size=19)
    # Broad human-spanning skin hue (warm crimson/peach/amber), saturation, luminance, and melanin
    v[90] = float(rng.uniform(-0.92, -0.58))
    v[91] = float(rng.uniform(-0.65, 0.35))
    v[92] = float(rng.uniform(-0.75, 0.78))
    v[101] = float(rng.uniform(-0.35, 0.65))
    v[104] = float(rng.uniform(-0.75, 0.75))
    v[21] = float(rng.uniform(-1.0, -0.45))  # round pupil
    v[23] = float(rng.uniform(-0.95, -0.35))  # light sclera
    cats = dict(DEFAULT_CATS)
    if rng.random() < 0.12:
        cats["ear_type"] = "none"  # simulates hair-occluded ears in tight portrait crops
        v[60] = -0.92
    return v, cats_to_indices(cats)


def sample_multifactor_population(
    n: int,
    seed: str = "train",
    uncorrelated_frac: float = 0.20,
    mutation_frac: float = 0.20,
    pair_frac: float = 0.20,
    humanoid_frac: float = 0.06,
    static_studio: bool = False,
    base_yaw: float = 0.0,
    yaw_jitter: float = 26.0,
    block_size: int = 500,
):
    """Generate `n` genomes + expressions + poses + lighting + backgrounds in leak-free blocks.

    Every `identity_id` stays strictly inside a single `block_size` window so deterministic
    block/identity train-val splits never leak an individual across train and validation.
    """
    vecs = np.zeros((n, N_DIMS), dtype=np.float32)
    cat_idx = np.zeros((n, N_CATS), dtype=np.int64)
    exprs = np.zeros((n, N_EXPRESSIONS), dtype=np.float32)
    poses = np.zeros((n, 3), dtype=np.float32)
    lightings = np.zeros(n, dtype=np.int64)
    backgrounds = np.zeros((n, 3), dtype=np.float32)
    identity_ids = np.zeros(n, dtype=np.int64)
    origins: list[str] = [""] * n

    if static_studio:
        vecs, cat_idx, origins = sample_population_genomes(n, seed, uncorrelated_frac=uncorrelated_frac)
        identity_ids = np.arange(n, dtype=np.int64)
        rng = _rng(f"static|{seed}")
        if yaw_jitter > 0:
            poses[:, 0] = base_yaw + rng.uniform(-yaw_jitter, yaw_jitter, size=n)
        else:
            poses[:, 0] = base_yaw
        poses[:, 1] = 1.0
        backgrounds[:] = np.array([0.02, 0.025, 0.03], dtype=np.float32)
        return vecs, cat_idx, exprs, poses, lightings, backgrounds, identity_ids, origins

    next_id = 0
    n_blocks = (n + block_size - 1) // block_size
    sp_names = list(SPECIES_NAMES)

    for bi in range(n_blocks):
        b0 = bi * block_size
        b1 = min(n, b0 + block_size)
        m = b1 - b0
        rng = _rng(f"mfblock|{seed}|{bi}")

        # Partition block slots so founders come first, followed by conspecific mutants, OOD, humanoid bridge, and same-ID pairs
        n_pair = int(round(m * pair_frac)) if m >= 8 else 0
        n_mut = int(round(m * mutation_frac)) if m >= 8 else 0
        n_ood = int(round(m * uncorrelated_frac))
        n_hum = int(round(m * humanoid_frac))
        n_found = max(1, m - n_pair - n_mut - n_ood - n_hum)
        # Re-adjust n_pair if rounding overflowed m
        while n_found + n_mut + n_ood + n_hum + n_pair > m:
            if n_pair > 0:
                n_pair -= 1
            elif n_mut > 0:
                n_mut -= 1
            elif n_ood > 0:
                n_ood -= 1
            else:
                n_found -= 1

        b_vecs = np.zeros((m, N_DIMS), dtype=np.float32)
        b_cats = np.zeros((m, N_CATS), dtype=np.int64)
        b_ids = np.zeros(m, dtype=np.int64)
        b_orig: list[str] = [""] * m

        cursor = 0
        # 1. Diverse species founders
        for k in range(n_found):
            sp = sp_names[int(rng.integers(0, len(sp_names)))]
            v, c = sample_genome(f"{seed}-b{bi}-f{k}", species=sp, spread=float(rng.uniform(0.42, 0.56)))
            b_vecs[cursor] = v
            b_cats[cursor] = cats_to_indices(c)
            b_ids[cursor] = next_id
            b_orig[cursor] = sp
            next_id += 1
            cursor += 1

        # 2. Conspecific mutated relatives (new individual_id, mutated from a founder in this block)
        for k in range(n_mut):
            src = int(rng.integers(0, n_found))
            v_mut, c_mut = sample_individual_genome(
                b_vecs[src],
                indices_to_cats(b_cats[src]),
                seed=f"{seed}-b{bi}-m{k}",
                identity_sd=float(rng.uniform(0.26, 0.50)),
                species_sd=float(rng.uniform(0.04, 0.12)),
                cat_mutation_prob=0.06,
            )
            b_vecs[cursor] = v_mut
            b_cats[cursor] = cats_to_indices(c_mut)
            b_ids[cursor] = next_id
            b_orig[cursor] = f"mutant:{b_orig[src]}"
            next_id += 1
            cursor += 1

        # 3. Uncorrelated OOD genomes
        if n_ood > 0:
            uv, uc = sample_uncorrelated_genomes(n_ood, seed=f"{seed}-b{bi}-ood")
            for k in range(n_ood):
                b_vecs[cursor] = uv[k]
                b_cats[cursor] = uc[k]
                b_ids[cursor] = next_id
                b_orig[cursor] = "uncorrelated"
                next_id += 1
                cursor += 1

        # 4. Humanoid-bauplan bridge genomes (for zero-shot human portrait inversion & alienify)
        for k in range(n_hum):
            hv, hc = _sample_humanoid_bridge_genome(rng)
            b_vecs[cursor] = hv
            b_cats[cursor] = hc
            b_ids[cursor] = next_id
            b_orig[cursor] = "humanoid_bridge"
            next_id += 1
            cursor += 1

        # 5. Same-identity multi-condition pairs (identical genome & identity_id, rendered under new expr/light/pose/bg)
        pool_unique = max(1, cursor)
        for k in range(n_pair):
            src = int(rng.integers(0, pool_unique))
            b_vecs[cursor] = b_vecs[src]
            b_cats[cursor] = b_cats[src]
            b_ids[cursor] = b_ids[src]
            b_orig[cursor] = f"pair:{b_orig[src]}"
            cursor += 1

        # Permute slots within this block so batches see a balanced mix
        perm = rng.permutation(m)
        vecs[b0:b1] = b_vecs[perm]
        cat_idx[b0:b1] = b_cats[perm]
        identity_ids[b0:b1] = b_ids[perm]
        for loc_i, p_i in enumerate(perm):
            origins[b0 + loc_i] = b_orig[int(p_i)]

        # Sample continuous expressions, poses, lightings, and backgrounds for every item in the block
        for j in range(b0, b1):
            u_e = rng.random()
            if u_e < 0.30:
                pass  # pure neutral (0.0)
            elif u_e < 0.78:
                ei = int(rng.integers(0, N_EXPRESSIONS))
                exprs[j, ei] = float(rng.uniform(0.12, 1.0))
            else:
                e_pair = rng.choice(N_EXPRESSIONS, size=2, replace=False)
                exprs[j, int(e_pair[0])] = float(rng.uniform(0.20, 0.95))
                exprs[j, int(e_pair[1])] = float(rng.uniform(0.15, 0.75))

            # Camera pose: 30% near-frontal, 70% broad 3D yaw/pitch/roll
            if rng.random() < 0.30:
                yaw = base_yaw + float(rng.uniform(-4.0, 4.0))
                pitch = 1.0 + float(rng.uniform(-2.5, 3.0))
                roll = float(rng.uniform(-1.5, 1.5))
            else:
                yj = yaw_jitter if yaw_jitter > 0 else 26.0
                yaw = base_yaw + float(rng.uniform(-yj, yj))
                pitch = 1.0 + float(rng.uniform(-10.0, 11.5))
                roll = float(rng.uniform(-5.0, 5.0))
            poses[j] = (yaw, pitch, roll)

            # Lighting preset: [studio, portrait, neutral, cinematic]
            lightings[j] = int(rng.choice(4, p=[0.34, 0.24, 0.22, 0.20]))

            # Background tone: 45% dark studio, 30% mid-tone studio, 25% bright/tinted portrait backdrop
            u_bg = rng.random()
            if u_bg < 0.45:
                base_l = float(rng.uniform(0.015, 0.065))
                tint = rng.uniform(-0.012, 0.015, size=3)
            elif u_bg < 0.75:
                base_l = float(rng.uniform(0.08, 0.28))
                tint = rng.uniform(-0.035, 0.035, size=3)
            else:
                base_l = float(rng.uniform(0.28, 0.68))
                tint = rng.uniform(-0.06, 0.06, size=3)
            backgrounds[j] = np.clip(base_l + tint, 0.008, 0.78).astype(np.float32)

    return vecs, cat_idx, exprs, poses, lightings, backgrounds, identity_ids, origins


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--n", type=int, default=45000)
    ap.add_argument("--seed", default="train_v04")
    ap.add_argument("--uncorrelated-frac", type=float, default=0.20,
                    help="fraction of decorrelated uniform [-1,1]^120 x uniform bauplan draws")
    ap.add_argument("--mutation-frac", type=float, default=0.20,
                    help="fraction of conspecific mutated relatives (`sample_individual_genome`)")
    ap.add_argument("--pair-frac", type=float, default=0.20,
                    help="fraction of same-identity multi-condition pairs (new expression/lighting/pose/bg)")
    ap.add_argument("--humanoid-frac", type=float, default=0.06,
                    help="fraction of bilateral humanoid-bauplan bridge genomes")
    ap.add_argument("--static-studio", action="store_true",
                    help="disable multi-expression/multi-lighting/background variation (legacy neutral studio mode)")
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--samples", type=int, default=6)
    ap.add_argument("--texture-size", type=int, default=512)
    ap.add_argument("--device", default="AUTO")
    ap.add_argument("--lighting", default="studio", choices=LIGHT_PRESET_NAMES)
    ap.add_argument("--engine", default="EEVEE", choices=["CYCLES", "EEVEE"])
    ap.add_argument("--format", default="jpg", choices=["png", "jpg"],
                    help="image format (jpg is ~6x smaller on disk and faster for 50k-10M datasets)")
    ap.add_argument("--jpeg-quality", type=int, default=94)
    ap.add_argument("--fast", action="store_true",
                    help="use fast foveated mesh LOD (144x108) + GPU texture synthesis")
    ap.add_argument("--texture-backend", default="auto", choices=["auto", "gpu", "numpy"])
    ap.add_argument("--workers", type=int, default=8,
                    help="number of persistent parallel render worker processes")
    ap.add_argument("--yaw", type=float, default=0.0)
    ap.add_argument("--yaw-jitter", type=float, default=26.0, help="+/- yaw degrees range")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--stop", type=int, default=None)
    a = ap.parse_args()

    _mark_dropbox_ignored(a.out)
    img_root = os.path.join(a.out, "images")
    os.makedirs(img_root, exist_ok=True)
    sharded = a.n >= 50_000
    ext = "jpg" if a.format == "jpg" else "png"

    vecs, cat_idx, exprs, poses, lightings, backgrounds, identity_ids, origins = sample_multifactor_population(
        a.n,
        seed=a.seed,
        uncorrelated_frac=a.uncorrelated_frac,
        mutation_frac=a.mutation_frac,
        pair_frac=a.pair_frac,
        humanoid_frac=a.humanoid_frac,
        static_studio=a.static_studio,
        base_yaw=a.yaw,
        yaw_jitter=a.yaw_jitter,
    )
    masks = observability_mask(vecs, cat_idx)

    vec_path = os.path.join(a.out, "vectors.npy")
    if a.start == 0 or not os.path.exists(vec_path):
        _atomic_save_npy(vec_path, vecs)
        _atomic_save_npy(os.path.join(a.out, "cats.npy"), cat_idx)
        _atomic_save_npy(os.path.join(a.out, "masks.npy"), masks)
        _atomic_save_npy(os.path.join(a.out, "expressions.npy"), exprs)
        _atomic_save_npy(os.path.join(a.out, "poses.npy"), poses)
        _atomic_save_npy(os.path.join(a.out, "lightings.npy"), lightings)
        _atomic_save_npy(os.path.join(a.out, "backgrounds.npy"), backgrounds)
        _atomic_save_npy(os.path.join(a.out, "identity_ids.npy"), identity_ids)
        meta_tmp = os.path.join(a.out, f"meta.json.tmp.{os.getpid()}")
        meta = dict(
            vars(a),
            sharded=sharded,
            format=ext,
            lighting_names=LIGHT_PRESET_NAMES,
            n_unique_identities=int(len(np.unique(identity_ids))),
        )
        if a.n <= 100_000:
            meta["origins"] = origins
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
            r.render(
                vecs[i],
                path,
                yaw_deg=float(poses[i, 0]),
                pitch_deg=float(poses[i, 1]),
                roll_deg=float(poses[i, 2]),
                cats=indices_to_cats(cat_idx[i]),
                expr=exprs[i],
                lighting=LIGHT_PRESET_NAMES[int(lightings[i])],
                background=tuple(float(x) for x in backgrounds[i]),
            )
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
                sl_yaws = [float(poses[i, 0]) for i in sl_i]
                sl_pitches = [float(poses[i, 1]) for i in sl_i]
                sl_rolls = [float(poses[i, 2]) for i in sl_i]
                sl_exprs = exprs[sl_i]
                sl_lights = [LIGHT_PRESET_NAMES[int(lightings[i])] for i in sl_i]
                sl_bgs = backgrounds[sl_i]
                pool.render_batch(
                    sl_genomes,
                    sl_p,
                    yaw_deg=sl_yaws,
                    pitch_deg=sl_pitches,
                    roll_deg=sl_rolls,
                    expressions=sl_exprs,
                    lightings=sl_lights,
                    backgrounds=sl_bgs,
                )
                done_n += len(sl_i)
                el = time.time() - t0
                rate = done_n / max(el, 1e-6)
                print(
                    f"[{done_n}/{total_todo}] {rate:.2f} img/s "
                    f"({1000.0 / rate:.1f} ms/img across {a.workers} workers)",
                    flush=True,
                )
    print("done", flush=True)
