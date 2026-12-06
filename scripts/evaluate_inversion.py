"""Standalone Reproducible Benchmark & Demo-Sheet Evaluator for EXO-GEN Inverse Models.

Evaluates any checkpoint (`models/inverse/encoder.pt` by default) on either:
  - an existing multi-factor dataset directory (`--data path/to/holdout`), OR
  - a freshly rendered, zero-leakage unseen High-LOD multi-factor benchmark (`--render-unseen N`,
    `mesh_lod="high"`, `texture_size=1024`, `size=320`, disjoint seed `"exogen_repro_unseen_2026"`).

Outputs:
  - `eval_summary.json`: median/mean `R^2`, per-section `R^2`, 10-trait bauplan accuracy, 10-state
    expression `R^2` & MAE, head-pose yaw MAE, lighting accuracy, and cross-condition identity `r`.
  - `per_dim_eval.csv`: exact Jacobian-masked `R^2` and MAE across all 120 continuous dimensions.
  - Optional `--demo-sheet`: 6-specimen Cycles path-traced side-by-side target-vs-decoded plate.

Examples:
  # Quick self-contained unseen benchmark + Cycles demo sheet (zero external dataset required)
  python scripts/evaluate_inversion.py --model models/inverse/encoder.pt \
    --render-unseen 500 --workers 4 --demo-sheet out_eval/inversion_demo_sheet.png --out out_eval/

  # Full 2,500-face unseen High-LOD benchmark matching the paper/README protocol
  python scripts/evaluate_inversion.py --model models/inverse/encoder.pt \
    --render-unseen 2500 --workers 4 --out out_eval_2500/
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import subprocess
import sys
import tempfile

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, SCRIPT_DIR)

import numpy as np
import torch
from PIL import Image

from exogen.expressions import normalize_expr
from exogen.latent import (
    DIM_CATEGORY,
    DIM_NAMES,
    N_DIMS,
    cats_to_indices,
    observability_mask,
    sample_genome,
)
from exogen.render import AlienRenderer, RenderSettings
from invert import invert_full, load, save_labeled_sheet
from train_inverse import load_images_from_paths
from train_set3_highlod import _load_folder_arrays_exact_mask, evaluate_encoder


def render_demo_sheet(model, ck: dict, out_path: str):
    """Render the 6-species Cycles path-traced target-vs-decoded inversion plate."""
    renderer = AlienRenderer(
        RenderSettings(
            engine="CYCLES",
            size=384,
            samples=32,
            texture_size=1024,
            device="AUTO",
            lighting="portrait",
        )
    )
    specs = [
        ("horned", "flare", 0.85, -16.0, 2.0, "cinematic"),
        ("spire", "trill", 0.80, 14.0, -1.5, "studio"),
        ("saurian", "coil", 0.90, -10.0, 3.0, "portrait"),
        ("abyss", "gular", 0.85, 18.0, -2.0, "neutral"),
        ("cephalo", "cant", 0.85, -8.0, 1.0, "studio"),
        ("mantid", "neutral", 0.0, 12.0, 2.5, "cinematic"),
    ]
    row1, row2 = [], []
    with tempfile.TemporaryDirectory() as td:
        for i, (sp, ename, eint, yaw, pitch, light) in enumerate(specs):
            v_gt, cats_gt = sample_genome(f"unseen-eval-v04-{i}-{sp}", species=sp)
            e_gt = normalize_expr(ename, intensity=eint)
            gt_p = os.path.join(td, f"gt_{i}.png")
            renderer.render(v_gt, gt_p, yaw_deg=yaw, pitch_deg=pitch, cats=cats_gt, expr=e_gt, lighting=light)
            gt_im = Image.open(gt_p).convert("RGB")

            res = invert_full(model, ck, gt_im, center_crop=False)
            v_pr, cats_pr, e_pr, pose_pr = res["vector"], res["cats"], res["expression"], res["pose_deg"]

            pr_p = os.path.join(td, f"pr_{i}.png")
            renderer.render(
                v_pr, pr_p,
                yaw_deg=pose_pr["yaw"], pitch_deg=pose_pr["pitch"], roll_deg=pose_pr["roll"],
                cats=cats_pr, expr=e_pr, lighting=res["lighting"],
            )
            pr_im = Image.open(pr_path := pr_p).convert("RGB")

            mask = observability_mask(v_gt, cats_to_indices(cats_gt)) > 0.5
            r_val = float(np.corrcoef(v_gt[mask], v_pr[mask])[0, 1])
            cat_hits = sum(int(cats_gt[k] == cats_pr[k]) for k in cats_gt)
            top_e = res["top_expressions"][0] if res["top_expressions"] else "neutral"

            gt_cell = (gt_im, f"Target ({sp})", f"true: {ename} ({eint:.2f}), yaw {yaw:+.0f} deg")
            pr_cell = (pr_im, f"Decoded (r={r_val:.2f}, {cat_hits}/10 cat)", f"pred: {top_e}, yaw {pose_pr['yaw']:+.0f} deg")
            (row1 if i < 3 else row2).extend([gt_cell, pr_cell])

    save_labeled_sheet([row1, row2], out_path, cell_size=280)
    print(f"Saved Cycles inversion demo sheet -> {out_path}")


def main():
    ap = argparse.ArgumentParser(description="Reproducible Unseen Holdout Evaluation for EXO-GEN Inverse Models")
    ap.add_argument("--model", default=os.path.join(REPO_ROOT, "models", "inverse", "encoder.pt"))
    ap.add_argument("--data", default=None, help="existing dataset directory to evaluate")
    ap.add_argument("--render-unseen", type=int, default=0, help="render N fresh unseen High-LOD 320x320 specimens and evaluate")
    ap.add_argument("--seed", default="exogen_repro_unseen_2026", help="seed for --render-unseen (disjoint from all training seeds)")
    ap.add_argument("--workers", type=int, default=4, help="parallel Blender workers when --render-unseen > 0")
    ap.add_argument("--demo-sheet", default=None, help="optional output path for 6-specimen Cycles comparison sheet")
    ap.add_argument("--out", default="out_eval")
    a = ap.parse_args()

    if not a.data and a.render_unseen <= 0 and not a.demo_sheet:
        ap.error("Specify `--data <dir>`, `--render-unseen <N>`, and/or `--demo-sheet <path>`.")

    os.makedirs(a.out, exist_ok=True)
    model, ck = load(a.model)
    dev = ck["_device"]
    in_size = int(ck.get("size", 320))

    if a.data or a.render_unseen > 0:
        data_dir = a.data
        if not data_dir:
            data_dir = os.path.join(a.out, f"unseen_highlod_{a.render_unseen}")
            print(f"[eval] Rendering {a.render_unseen:,} unseen High-LOD (1024px PBR, 320x320) specimens -> {data_dir}")
            subprocess.run(
                [
                    sys.executable,
                    os.path.join(SCRIPT_DIR, "make_dataset.py"),
                    "--out", data_dir,
                    "--n", str(a.render_unseen),
                    "--seed", a.seed,
                    "--size", "320",
                    "--engine", "EEVEE",
                    "--samples", "10",
                    "--texture-size", "1024",
                    "--format", "jpg",
                    "--jpeg-quality", "96",
                    "--workers", str(a.workers),
                ],
                check=True,
            )

        bundle = _load_folder_arrays_exact_mask(data_dir)
        X = torch.from_numpy(load_images_from_paths(bundle["paths"], in_size))
        metrics = evaluate_encoder(model, X, bundle, dev)

        csv_path = os.path.join(a.out, "per_dim_eval.csv")
        with open(csv_path, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["dim", "name", "category", "r2", "mae_masked", "val_active_frac"])
            for d in range(N_DIMS):
                w.writerow([
                    d, DIM_NAMES[d], DIM_CATEGORY[d],
                    f"{float(metrics['r2_vec'][d]):.4f}",
                    f"{float(metrics['mae_vec'][d]):.4f}",
                    f"{bundle['M'][:, d].mean():.3f}",
                ])

        summary = dict(
            model=a.model,
            kind=ck.get("kind"),
            input_size=in_size,
            n_faces=len(X),
            metrics={k: v for k, v in metrics.items() if k not in ("r2_vec", "mae_vec")},
        )
        json_path = os.path.join(a.out, "eval_summary.json")
        with open(json_path, "w") as f:
            json.dump(summary, f, indent=2)

        print(
            f"[eval] {len(X):,} unseen faces | med R2 = {metrics['median_r2']:.4f} | "
            f"mean R2 = {metrics['mean_r2']:.4f} | micro20 R2 = {metrics['micro20_mean_r2']:.4f} | "
            f"cat = {metrics['mean_cat_accuracy']*100:.2f}% | expr R2 = {metrics['mean_expr_r2']:.4f} | "
            f"yaw MAE = {metrics['pose_yaw_mae_deg']:.2f} deg"
        )
        print(f"[eval] Wrote {json_path} and {csv_path}")

    if a.demo_sheet:
        render_demo_sheet(model, ck, a.demo_sheet)


if __name__ == "__main__":
    main()
