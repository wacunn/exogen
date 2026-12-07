"""Benchmark Multi-View & Multi-State Bayesian Precision Pooling (`invert_multiview`) vs. Single-View Inversion.

Evaluates frozen `models/inverse/encoder.pt` (`Set 3`) across `N` strictly unseen multi-species identities
(`N * 4` High-LOD renders per run), comparing:
  1. Single Oblique Expressive View (`yaw = -28 deg`, active expression)
  2. Single Frontal View (`yaw = 0 deg`, active expression)
  3. 2-View Precision Pool (`0 deg` + `+28 deg`)
  4. 3-View Turntable Precision Pool (`-28 deg`, `0 deg`, `+28 deg` across varied expressions/lightings)
  5. 4-View Multi-Angle + Neutral/Expressive Pool (`-28, 0, +28, +16 deg`)

Outputs `models/inverse/multiview_metrics.json` and `models/inverse/per_dim_multiview.csv` showing exact
per-dimension `R^2` gains on Z-depth foreshortened, occluded, and expression-masked dimensions.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import tempfile

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, SCRIPT_DIR)

import numpy as np
from PIL import Image

from exogen.expressions import N_EXPRESSIONS
from exogen.latent import (
    CAT_NAMES,
    DIM_CATEGORY,
    DIM_NAMES,
    N_DIMS,
    SPECIES_NAMES,
    STILL_IMAGE_INERT_DIMS,
    cats_to_indices,
    indices_to_cats,
    observability_mask,
    sample_genome,
    sample_uncorrelated_genomes,
)
from exogen.realtime import AlienRenderPool
from exogen.render import LIGHT_PRESET_NAMES, RenderSettings
from invert import invert_full, invert_multiview, load
from train_inverse import r2_per_dim


def eval_predictions(V_true: np.ndarray, C_true: np.ndarray, M_true: np.ndarray, V_pred: np.ndarray, C_pred: np.ndarray) -> dict:
    r2 = r2_per_dim(V_pred, V_true, M_true)
    live = np.ones(N_DIMS, dtype=bool)
    for d in STILL_IMAGE_INERT_DIMS:
        live[d] = False
    cat_accs = {
        CAT_NAMES[ci]: float((C_pred[:, ci] == C_true[:, ci]).mean())
        for ci in range(len(CAT_NAMES))
    }
    sec_r2 = {}
    for sec in sorted(set(DIM_CATEGORY)):
        s_idx = [d for d in range(N_DIMS) if DIM_CATEGORY[d] == sec and live[d]]
        sec_r2[sec] = round(float(r2[s_idx].mean()), 4)

    depth_dims = [1, 10, 11, 17, 24, 28, 30, 33, 36, 38, 39, 40, 43, 46, 65, 67]
    oral_dims = [48, 49, 50, 55, 58, 98]
    return dict(
        median_r2=round(float(np.median(r2[live])), 4),
        mean_r2=round(float(np.mean(r2[live])), 4),
        depth16_mean_r2=round(float(np.mean(r2[depth_dims])), 4),
        oral6_mean_r2=round(float(np.mean(r2[oral_dims])), 4),
        dims_r2_over_0_8=int((r2[live] > 0.8).sum()),
        dims_r2_over_0_6=int((r2[live] > 0.6).sum()),
        dims_r2_under_0_1=int((r2[live] < 0.1).sum()),
        mean_cat_accuracy=round(float(np.mean(list(cat_accs.values()))), 4),
        section_mean_r2=sec_r2,
        r2_vec=r2,
    )


def main():
    ap = argparse.ArgumentParser(description="Multi-View Bayesian Precision Pooling Benchmark")
    ap.add_argument("--model", default=os.path.join(REPO_ROOT, "models", "inverse", "encoder.pt"))
    ap.add_argument("--n-identities", type=int, default=400, help="unseen identities (4 views each = 1,600 High-LOD renders)")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out-json", default=os.path.join(REPO_ROOT, "models", "inverse", "multiview_metrics.json"))
    ap.add_argument("--out-csv", default=os.path.join(REPO_ROOT, "models", "inverse", "per_dim_multiview.csv"))
    a = ap.parse_args()

    rng = np.random.default_rng(20261207)
    N = a.n_identities
    V_gt = np.zeros((N, N_DIMS), dtype=np.float32)
    C_gt = np.zeros((N, len(CAT_NAMES)), dtype=np.int64)

    n_uncorr = int(round(N * 0.22))
    uv, uc = sample_uncorrelated_genomes(n_uncorr, seed="mv-unseen-ood-2026")
    for i in range(N):
        if i < n_uncorr:
            V_gt[i] = uv[i]
            C_gt[i] = uc[i]
        else:
            sp = SPECIES_NAMES[(i - n_uncorr) % len(SPECIES_NAMES)]
            v, c = sample_genome(f"mv-unseen-sp-{i:04d}", species=sp, spread=0.48)
            V_gt[i] = v
            C_gt[i] = cats_to_indices(c)
    M_gt = observability_mask(V_gt, C_gt)

    # 4 views per identity:
    #   v0: oblique left (-28 deg), expressive, random light
    #   v1: near-frontal (0 deg), expressive, random light
    #   v2: oblique right (+28 deg), different expression, random light
    #   v3: moderate 3/4 (+18 deg, pitch +6 deg), calm/neutral, studio light
    view_configs = [
        (-28.0, -2.0, 0.80),
        (0.0,    1.0, 0.65),
        (+28.0,  3.0, 0.70),
        (+18.0,  6.0, 0.00),
    ]

    settings = RenderSettings(
        engine="EEVEE",
        size=320,
        samples=10,
        texture_size=1024,
        device="AUTO",
        texture_backend="gpu",
        mesh_lod="high",
        file_format="JPEG",
        jpeg_quality=96,
    )

    model, ck = load(a.model)

    with tempfile.TemporaryDirectory() as td:
        jobs_v, jobs_c, jobs_p, jobs_yaw, jobs_pitch, jobs_roll, jobs_expr, jobs_light = [], [], [], [], [], [], [], []
        view_paths = [["" for _ in range(4)] for _ in range(N)]

        for i in range(N):
            for vi, (base_yaw, base_pitch, expr_prob) in enumerate(view_configs):
                fp = os.path.join(td, f"id{i:04d}_v{vi}.jpg")
                view_paths[i][vi] = fp
                jobs_v.append(V_gt[i])
                jobs_c.append(C_gt[i])
                jobs_p.append(fp)
                jobs_yaw.append(float(base_yaw + rng.uniform(-3.0, 3.0)))
                jobs_pitch.append(float(base_pitch + rng.uniform(-2.5, 2.5)))
                jobs_roll.append(float(rng.uniform(-2.5, 2.5)))
                e_vec = np.zeros(N_EXPRESSIONS, dtype=np.float32)
                if rng.random() < expr_prob:
                    e_vec[int(rng.integers(0, N_EXPRESSIONS))] = float(rng.uniform(0.35, 0.90))
                jobs_expr.append(e_vec)
                jobs_light.append(LIGHT_PRESET_NAMES[int(rng.integers(0, len(LIGHT_PRESET_NAMES)))] if vi < 3 else "studio")

        tot = len(jobs_p)
        print(f"[multiview] Rendering {tot:,} unseen High-LOD frames ({N} identities x 4 views)...", flush=True)
        V_arr = np.stack(jobs_v, axis=0)
        C_arr = np.stack(jobs_c, axis=0)
        E_arr = np.stack(jobs_expr, axis=0)

        step = max(96, a.workers * 32)
        with AlienRenderPool(n_workers=a.workers, settings=settings) as pool:
            for k in range(0, tot, step):
                sl = slice(k, min(tot, k + step))
                pool.render_batch(
                    (V_arr[sl], C_arr[sl]),
                    jobs_p[sl],
                    yaw_deg=jobs_yaw[sl],
                    pitch_deg=jobs_pitch[sl],
                    roll_deg=jobs_roll[sl],
                    expressions=E_arr[sl],
                    lightings=jobs_light[sl],
                )

        conds = ["1_view_oblique", "1_view_frontal", "2_view_0_28", "3_view_turntable", "4_view_pooled"]
        pred_V = {k: np.zeros_like(V_gt) for k in conds}
        pred_C = {k: np.zeros_like(C_gt) for k in conds}

        for i in range(N):
            ims = [Image.open(p).convert("RGB") for p in view_paths[i]]
            r_ob = invert_full(model, ck, ims[0], center_crop=False)
            r_fr = invert_full(model, ck, ims[1], center_crop=False)
            r_2v = invert_multiview(model, ck, [ims[1], ims[2]], center_crop=False)
            r_3v = invert_multiview(model, ck, [ims[0], ims[1], ims[2]], center_crop=False)
            r_4v = invert_multiview(model, ck, ims, center_crop=False)

            for key, res in (
                ("1_view_oblique", r_ob),
                ("1_view_frontal", r_fr),
                ("2_view_0_28", r_2v),
                ("3_view_turntable", r_3v),
                ("4_view_pooled", r_4v),
            ):
                pred_V[key][i] = res["vector"]
                pred_C[key][i] = cats_to_indices(res["cats"])

    results = {}
    r2_vecs = {}
    for key in conds:
        ev = eval_predictions(V_gt, C_gt, M_gt, pred_V[key], pred_C[key])
        r2_vecs[key] = ev.pop("r2_vec")
        results[key] = ev
        print(
            f"  [{key:18s}] med R2 = {ev['median_r2']:.4f} | mean R2 = {ev['mean_r2']:.4f} | "
            f"depth16 R2 = {ev['depth16_mean_r2']:.4f} | >0.60 dims = {ev['dims_r2_over_0_6']:2d} | cat = {ev['mean_cat_accuracy']*100:.2f}%"
        )

    os.makedirs(os.path.dirname(os.path.abspath(a.out_csv)), exist_ok=True)
    with open(a.out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dim", "name", "category", "r2_1v_oblique", "r2_1v_frontal", "r2_2v", "r2_3v", "r2_4v", "gain_4v_vs_1v_oblique"])
        for d in range(N_DIMS):
            r_ob = float(r2_vecs["1_view_oblique"][d])
            r_4v = float(r2_vecs["4_view_pooled"][d])
            w.writerow([
                d, DIM_NAMES[d], DIM_CATEGORY[d],
                f"{r_ob:.4f}",
                f"{float(r2_vecs['1_view_frontal'][d]):.4f}",
                f"{float(r2_vecs['2_view_0_28'][d]):.4f}",
                f"{float(r2_vecs['3_view_turntable'][d]):.4f}",
                f"{r_4v:.4f}",
                f"{r_4v - r_ob:+.4f}",
            ])

    summary = dict(model=a.model, n_unseen_identities=N, conditions=results)
    with open(a.out_json, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"[multiview] Saved {a.out_json} and {a.out_csv}")


if __name__ == "__main__":
    main()
