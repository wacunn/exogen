"""Benchmark Feedforward Ventral Pass (`invert_full`) vs. Recurrent Analysis-by-Synthesis (`--refine`).

Evaluates frozen `models/inverse/encoder.pt` (`Set 3`) across `N` unseen multi-species faces rendered
under challenging oblique angles, lighting presets, and active expressions (testing both Eevee and
Cycles path-traced target stimuli while the inner AbS loop uses fast Eevee rendering).

Quantifies improvements across:
  1. True Latent Recovery: active-dim Pearson `r(v_true, v_hat)`, MAE, Pose Yaw Error (deg), Expression MAE
  2. Matched Reconstruction `(a)`: PSNR (dB), Foreground RGB `r`, 3D Silhouette IoU
  3. Causal Frontalization `(b1)`: PSNR (dB), Foreground RGB `r`, 3D Silhouette IoU against unseen Face-On GT

Saves `models/inverse/abs_refinement_metrics.json` and `docs/analysis_by_synthesis_demo.jpg`.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, SCRIPT_DIR)

import numpy as np
from PIL import Image

from causal_reconstruct import BENCHMARK_SPECS, STUDIO_BG, compute_pair_metrics
from exogen.expressions import N_EXPRESSIONS, normalize_expr
from exogen.latent import (
    CAT_NAMES,
    indices_to_cats,
    observability_mask,
    sample_genome,
    sample_uncorrelated_genomes,
)
from exogen.render import AlienRenderer, RenderSettings
from invert import invert_full, load, refine_inversion_abs, save_labeled_sheet


def main():
    ap = argparse.ArgumentParser(description="Benchmark Feedforward Pass vs. Recurrent Analysis-by-Synthesis")
    ap.add_argument("--model", default=os.path.join(REPO_ROOT, "models", "inverse", "encoder.pt"))
    ap.add_argument("--n-subjects", type=int, default=16, help="unseen subjects (first half Cycles targets, second half Eevee targets)")
    ap.add_argument("--refine-steps", type=int, default=22)
    ap.add_argument("--out-json", default=os.path.join(REPO_ROOT, "models", "inverse", "abs_refinement_metrics.json"))
    ap.add_argument("--out-sheet", default=os.path.join(REPO_ROOT, "docs", "analysis_by_synthesis_demo.jpg"))
    a = ap.parse_args()

    model, ck = load(a.model)

    # Single persistent `AlienRenderer` (Blender `bpy` owns one C scene per process; switch engine via `apply_settings()`)
    renderer = AlienRenderer(
        RenderSettings(
            engine="EEVEE",
            size=320,
            samples=8,
            texture_size=1024,
            device="AUTO",
            texture_backend="gpu",
            mesh_lod="high",
            file_format="JPEG",
            jpeg_quality=96,
            background=STUDIO_BG,
        )
    )

    def _set_engine(eng: str):
        if eng == "CYCLES":
            renderer.s.engine = "CYCLES"
            renderer.s.samples = 20
            renderer.s.file_format = "PNG"
        else:
            renderer.s.engine = "EEVEE"
            renderer.s.samples = 8
            renderer.s.file_format = "JPEG"
        renderer.apply_settings()

    ff_records, abs_records = [], []
    sheet_rows = []
    e_zero = np.zeros(N_EXPRESSIONS, dtype=np.float32)

    with tempfile.TemporaryDirectory() as td:
        for i in range(a.n_subjects):
            sp_mode, in_yaw, in_pitch, in_roll, in_ename, in_light, _, _ = BENCHMARK_SPECS[i % len(BENCHMARK_SPECS)]
            seed_str = f"exogen-abs-holdout-2026-{i:04d}"
            if sp_mode == "uncorrelated":
                uv, uc = sample_uncorrelated_genomes(1, seed=seed_str)
                v_gt, c_gt = uv[0], indices_to_cats(uc[0])
            else:
                v_gt, c_gt = sample_genome(seed_str, species=sp_mode)

            e_gt = normalize_expr(in_ename, intensity=0.86)
            use_cycles = i < (a.n_subjects // 2)
            domain_tag = "CYCLES" if use_cycles else "EEVEE"
            ext = ".png" if use_cycles else ".jpg"

            # Render observed stimulus + unseen Face-On Neutral ground truth in target domain
            _set_engine(domain_tag)
            fp_in = os.path.join(td, f"s{i:02d}_in{ext}")
            fp_gt_fo = os.path.join(td, f"s{i:02d}_gt_fo{ext}")
            renderer.render(v_gt, fp_in, yaw_deg=in_yaw, pitch_deg=in_pitch, roll_deg=in_roll, cats=c_gt, expr=e_gt, lighting=in_light, background=STUDIO_BG)
            renderer.render(v_gt, fp_gt_fo, yaw_deg=0.0, pitch_deg=1.0, roll_deg=0.0, cats=c_gt, expr=e_zero, lighting="studio", background=STUDIO_BG)
            im_in = Image.open(fp_in).convert("RGB")
            im_gt_fo = Image.open(fp_gt_fo).convert("RGB")

            # Pass 1: Fast Feedforward (~4 ms)
            t0 = time.perf_counter()
            res_ff = invert_full(model, ck, im_in, center_crop=False)
            ff_ms = (time.perf_counter() - t0) * 1000.0

            # Pass 2: Recurrent Analysis-by-Synthesis (--refine, always using fast Eevee inner loop!)
            _set_engine("EEVEE")
            t1 = time.perf_counter()
            res_abs = refine_inversion_abs(model, ck, im_in, res_ff, renderer, steps=a.refine_steps)
            abs_sec = time.perf_counter() - t1

            mask = observability_mask(v_gt, c_gt) > 0.5
            _set_engine(domain_tag)

            def _score_pass(res_d: dict, tag: str) -> tuple[dict, Image.Image, Image.Image]:
                vp, cp, ep, pp, lp = res_d["vector"], res_d["cats"], res_d["expression"], res_d["pose_deg"], res_d["lighting"]
                fp_m = os.path.join(td, f"s{i:02d}_{tag}_m{ext}")
                fp_fo = os.path.join(td, f"s{i:02d}_{tag}_fo{ext}")
                renderer.render(vp, fp_m, yaw_deg=pp["yaw"], pitch_deg=pp["pitch"], roll_deg=pp["roll"], cats=cp, expr=ep, lighting=lp, background=STUDIO_BG)
                renderer.render(vp, fp_fo, yaw_deg=0.0, pitch_deg=1.0, roll_deg=0.0, cats=cp, expr=e_zero, lighting="studio", background=STUDIO_BG)
                im_m = Image.open(fp_m).convert("RGB")
                im_fo = Image.open(fp_fo).convert("RGB")

                lat_r = float(np.corrcoef(v_gt[mask], vp[mask])[0, 1]) if mask.sum() > 4 else 0.0
                lat_mae = float(np.abs(v_gt[mask] - vp[mask]).mean())
                yaw_err = abs(float(pp["yaw"]) - float(in_yaw))
                expr_mae = float(np.mean(np.abs(ep - e_gt)))
                mm = compute_pair_metrics(im_m, im_in, bg_rgb=STUDIO_BG)
                mfo = compute_pair_metrics(im_fo, im_gt_fo, bg_rgb=STUDIO_BG)
                return dict(
                    domain=domain_tag,
                    latent_r=lat_r,
                    latent_mae=lat_mae,
                    yaw_err_deg=yaw_err,
                    expr_mae=expr_mae,
                    matched_psnr_db=mm["psnr_db"],
                    matched_fg_r=mm["fg_rgb_r"],
                    matched_iou=mm["silhouette_iou"],
                    faceon_psnr_db=mfo["psnr_db"],
                    faceon_fg_r=mfo["fg_rgb_r"],
                    faceon_iou=mfo["silhouette_iou"],
                ), im_m, im_fo

            s_ff, im_ff_m, _ = _score_pass(res_ff, "ff")
            s_abs, im_abs_m, im_abs_fo = _score_pass(res_abs, "abs")
            s_ff["latency_ms"] = round(ff_ms, 2)
            s_abs["latency_sec"] = round(abs_sec, 2)
            s_abs["accepted_steps"] = res_abs["abs_refinement"]["accepted_steps"]
            ff_records.append(s_ff)
            abs_records.append(s_abs)

            print(
                f"[{i+1:02d}/{a.n_subjects} {domain_tag:6s} {sp_mode:10s}] "
                f"lat r: {s_ff['latent_r']:.3f} -> {s_abs['latent_r']:.3f} | "
                f"Matched PSNR: {s_ff['matched_psnr_db']:.2f} -> {s_abs['matched_psnr_db']:.2f} dB | "
                f"FaceOn PSNR: {s_ff['faceon_psnr_db']:.2f} -> {s_abs['faceon_psnr_db']:.2f} dB | "
                f"yaw err: {s_ff['yaw_err_deg']:.2f} -> {s_abs['yaw_err_deg']:.2f} deg "
                f"({res_abs['abs_refinement']['accepted_steps']} acc, {abs_sec:.1f}s)",
                flush=True,
            )

            if len(sheet_rows) < 4:
                sheet_rows.append([
                    (im_in.copy(), f"Target ({sp_mode}, {domain_tag})", f"yaw {in_yaw:+.0f}d, {in_ename}:0.86, {in_light}"),
                    (im_ff_m.copy(), "Pass 1: Feedforward (~4ms)", f"lat r={s_ff['latent_r']:.3f} | PSNR {s_ff['matched_psnr_db']:.1f}dB"),
                    (im_abs_m.copy(), f"Pass 2: AbS Refine ({res_abs['abs_refinement']['accepted_steps']} steps)", f"lat r={s_abs['latent_r']:.3f} | PSNR {s_abs['matched_psnr_db']:.1f}dB"),
                    (im_abs_fo.copy(), "AbS Face-On Neutral (0 deg)", f"GT Face-On PSNR {s_abs['faceon_psnr_db']:.1f}dB | IoU {s_abs['faceon_iou']:.2f}"),
                    (im_gt_fo.copy(), "True Face-On Neutral (GT)", "unseen ground-truth @ yaw 0, neutral"),
                ])

    def _agg(recs: list[dict], domain_filter: str | None = None) -> dict:
        sub = [r for r in recs if (domain_filter is None or r["domain"] == domain_filter)]
        keys = [
            "latent_r", "latent_mae", "yaw_err_deg", "expr_mae",
            "matched_psnr_db", "matched_fg_r", "matched_iou",
            "faceon_psnr_db", "faceon_fg_r", "faceon_iou",
        ]
        return {k: round(float(np.mean([r[k] for r in sub])), 4) for k in keys}

    summary = dict(
        model=a.model,
        n_subjects=a.n_subjects,
        refine_steps=a.refine_steps,
        mean_feedforward_ms=round(float(np.mean([r["latency_ms"] for r in ff_records])), 2),
        mean_abs_sec=round(float(np.mean([r["latency_sec"] for r in abs_records])), 2),
        mean_accepted_steps=round(float(np.mean([r["accepted_steps"] for r in abs_records])), 2),
        overall=dict(feedforward=_agg(ff_records), abs_refined=_agg(abs_records)),
        cycles_ood_targets=dict(feedforward=_agg(ff_records, "CYCLES"), abs_refined=_agg(abs_records, "CYCLES")),
        eevee_targets=dict(feedforward=_agg(ff_records, "EEVEE"), abs_refined=_agg(abs_records, "EEVEE")),
    )

    os.makedirs(os.path.dirname(os.path.abspath(a.out_json)), exist_ok=True)
    with open(a.out_json, "w") as f:
        json.dump(summary, f, indent=2)
    save_labeled_sheet(sheet_rows, a.out_sheet, cell_size=264)
    print(f"[abs] Saved {a.out_json} and {a.out_sheet}")
    print(json.dumps(summary["overall"], indent=2))


if __name__ == "__main__":
    main()
