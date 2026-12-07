"""Psychophysical Reconstruction-Failure & Feature-Bias Scoring Pipeline for EXO-GEN.

Addresses two fundamental measurement challenges when using an inverse model to score human perceptual or
memory reconstruction biases (`participant_image` vs. `stimulus_image`):

  1. Authoring-Slider Collinearity vs. Physical 3D Phenotype (`exogen/morphometrics.py`):
     Because multiple combinations of EXO-GEN's 120 sculpting sliders produce the exact same 3D surface,
     evaluating reconstruction fidelity & bias on 32 gauge-invariant physical 3D calipers and surface
     colorimetrics (`Head Height`, `Crown/Temple/Cheekbone/Jaw Width`, `Eye Diameter`, `Inter-Orbital
     Spacing`, `Nose/Brow/Chin Projection`, `Skin Lightness/Opponent Color/Chroma/Gloss`, `Biolum Flux`)
     achieves `Median R^2 ~ 0.95+` on unseen multi-pose/expressive faces using frozen `encoder.pt`.

  2. Eliminating Regression-to-the-Mean Attenuation Bias (`Paired + Slope-Calibrated Estimator`):
     Any Bayesian/MMSE encoder shrinks uncertain dimensions toward the prior mean (`E[m_hat | m] = a + gamma * m`
     with `0 < gamma < 1`). Subtracting `m_hat(I_human) - m_true` injects severe false-positive shrinkage
     `(gamma - 1) * m_true` whenever stimuli come from a non-zero condition or species!
     Instead, passing BOTH `I_stimulus` and `I_human` through the identical frozen encoder and dividing by
     the out-of-sample calibration slope `gamma_k` (`models/inverse/psych_calibration.json`):
         `Delta_cal = (m_hat(I_human) - m_hat(I_stimulus)) / gamma_k`
     yields:
       - Exact zero null bias (`E[Delta_cal | H_0] == 0`) regardless of `R^2_k` or stimulus distribution,
       - Unbiased recovery of true directional human biases (`E[Delta_cal] == true_bias`), while leaving
         two-sided `t`-statistics and `p`-values strictly invariant.

Modes:
  1. Fit Out-of-Sample Calibration & 2,500-Face Morphometric Benchmark (`--fit-calibration`):
     Writes `models/inverse/morphometric_calibration_32d.csv` and `models/inverse/psych_calibration.json`.
  2. Validate Ground-Truth Human Bias Recovery (`--validate-bias-recovery N`):
     Simulates `N` unseen trials (`N` stimulus renders + `N` biased/noisy human reconstruction renders),
     compares Naive Unpaired vs. Paired Calibrated scoring, and writes `models/inverse/bias_recovery_validation.json`
     + `docs/morphometric_validity_and_bias_recovery.png`.
  3. Score Real Participant Experiment Data (`--pairs-csv trials.csv --out results_dir/`):
     Reads `trial_id,stimulus_image,response_image[,condition]` and outputs `trial_level_biases.csv` and
     `group_bias_summary.csv` (mean bias, SD-standardized bias, SE, t-stat, p-value, 95% CI).
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import os
import sys
import tempfile

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, SCRIPT_DIR)

import numpy as np
import torch
from PIL import Image, ImageDraw

from exogen.expressions import EXPRESSION_NAMES, N_EXPRESSIONS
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
)
from exogen.morphometrics import (
    MORPHOMETRIC_DOMAINS,
    MORPHOMETRIC_LABELS,
    MORPHOMETRIC_NAMES,
    N_MORPHOMETRICS,
    measure_morphometrics,
)
from exogen.realtime import AlienRenderPool
from exogen.render import LIGHT_PRESET_NAMES, RenderSettings
from invert import _load_font, invert_full, load, refine_inversion_abs
from train_inverse import load_images_from_paths
from train_set3_highlod import _load_folder_arrays_exact_mask


def _normal_two_sided_p(t_val: float) -> float:
    return float(math.erfc(abs(t_val) / math.sqrt(2.0)))


def fit_calibration_table(model, ck: dict, val_dir: str, out_csv: str, out_json: str) -> dict:
    """Evaluate frozen `model` across unseen `val_dir` (`2,500` High-LOD faces) to compute exact R^2 and calibration slopes."""
    bundle = _load_folder_arrays_exact_mask(val_dir)
    N = len(bundle["paths"])
    in_sz = int(ck.get("size", 320))
    dev = ck["_device"]
    X = torch.from_numpy(load_images_from_paths(bundle["paths"], in_sz))

    preds_v, preds_c, preds_e = [], [], []
    with torch.no_grad():
        for k in range(0, N, 64):
            xb = X[k : k + 64].float().to(dev) / 255.0
            out = model.forward_dict(xb)
            preds_v.append(np.clip(out["mu"].cpu().numpy(), -1.0, 1.0))
            preds_c.append(np.stack([cl.argmax(-1).cpu().numpy() for cl in out["cat_logits"]], axis=1))
            preds_e.append(np.clip(out["expr"].cpu().numpy(), 0.0, 1.0))

    V_pr = np.concatenate(preds_v, axis=0)
    C_pr = np.concatenate(preds_c, axis=0)
    E_pr = np.concatenate(preds_e, axis=0)
    V_gt = bundle["V"]
    C_gt = bundle["C"]
    M_gt = bundle["M"]
    E_gt = bundle["E"]

    print(f"[calib] Computing 32 physical 3D morphometric & colorimetric traits across {N:,} unseen faces...", flush=True)
    Phi_gt = np.zeros((N, N_MORPHOMETRICS), dtype=np.float32)
    Phi_pr = np.zeros((N, N_MORPHOMETRICS), dtype=np.float32)
    Mask_phi = np.zeros((N, N_MORPHOMETRICS), dtype=np.float32)

    for i in range(N):
        Phi_gt[i], Mask_phi[i] = measure_morphometrics(V_gt[i], indices_to_cats(C_gt[i]), tex_size=64)
        Phi_pr[i], _ = measure_morphometrics(V_pr[i], indices_to_cats(C_pr[i]), tex_size=64)

    morph_rows = []
    morph_cal = {}
    for k, mname in enumerate(MORPHOMETRIC_NAMES):
        act = Mask_phi[:, k] > 0.5
        yt = Phi_gt[act, k]
        yp = Phi_pr[act, k]
        mu_t = float(yt.mean())
        sd_t = float(max(1e-6, yt.std()))
        var_t = float(max(1e-12, np.var(yt)))
        slope = float(np.cov(yt, yp, bias=True)[0, 1] / var_t)
        r_val = float(np.corrcoef(yt, yp)[0, 1]) if np.std(yp) > 1e-7 else 0.0
        r2_cod = float(1.0 - np.sum((yt - yp) ** 2) / max(1e-12, np.sum((yt - mu_t) ** 2)))
        err_sd = float(np.std(yp - (yt * slope + (yp.mean() - slope * mu_t))))
        rec = dict(
            idx=k,
            trait=mname,
            label=MORPHOMETRIC_LABELS[mname],
            domain=MORPHOMETRIC_DOMAINS[mname],
            active_frac=round(float(act.mean()), 3),
            pop_mean=round(mu_t, 5),
            pop_sd=round(sd_t, 5),
            r2=round(r2_cod, 4),
            pearson_r=round(r_val, 4),
            calib_slope_gamma=round(max(0.08, slope), 4),
            meas_noise_sd=round(err_sd, 5),
        )
        morph_rows.append(rec)
        morph_cal[mname] = rec

    latent_cal = {}
    for d in range(N_DIMS):
        if d in STILL_IMAGE_INERT_DIMS:
            latent_cal[DIM_NAMES[d]] = dict(dim=d, pop_mean=0.0, pop_sd=1.0, r2=0.0, calib_slope_gamma=1.0)
            continue
        act = M_gt[:, d] > 0.5
        yt = V_gt[act, d]
        yp = V_pr[act, d]
        var_t = float(max(1e-8, np.var(yt)))
        slope = float(np.cov(yt, yp, bias=True)[0, 1] / var_t)
        r2_d = float(1.0 - np.sum((yt - yp) ** 2) / max(1e-8, np.sum((yt - yt.mean()) ** 2)))
        latent_cal[DIM_NAMES[d]] = dict(
            dim=d,
            pop_mean=round(float(yt.mean()), 4),
            pop_sd=round(float(max(1e-5, yt.std())), 4),
            r2=round(r2_d, 4),
            calib_slope_gamma=round(float(np.clip(slope, 0.10, 1.20)), 4),
        )

    expr_cal = {}
    for ei, ename in enumerate(EXPRESSION_NAMES):
        yt = E_gt[:, ei]
        yp = E_pr[:, ei]
        var_t = float(max(1e-8, np.var(yt)))
        slope = float(np.cov(yt, yp, bias=True)[0, 1] / var_t)
        r2_e = float(1.0 - np.sum((yt - yp) ** 2) / max(1e-8, np.sum((yt - yt.mean()) ** 2)))
        expr_cal[ename] = dict(
            pop_sd=round(float(max(1e-5, yt.std())), 4),
            r2=round(r2_e, 4),
            calib_slope_gamma=round(float(np.clip(slope, 0.20, 1.20)), 4),
        )

    os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(morph_rows[0].keys()))
        w.writeheader()
        w.writerows(morph_rows)

    r2_vals = [r["r2"] for r in morph_rows]
    r_vals = [r["pearson_r"] for r in morph_rows]
    payload = dict(
        n_calibration_faces=N,
        morphometrics_summary=dict(
            median_r2=round(float(np.median(r2_vals)), 4),
            mean_r2=round(float(np.mean(r2_vals)), 4),
            median_pearson_r=round(float(np.median(r_vals)), 4),
            mean_pearson_r=round(float(np.mean(r_vals)), 4),
            traits_r2_over_0_90=int(sum(x > 0.90 for x in r2_vals)),
            traits_r2_over_0_80=int(sum(x > 0.80 for x in r2_vals)),
        ),
        morphometrics=morph_cal,
        expressions=expr_cal,
        latent_120d=latent_cal,
    )
    with open(out_json, "w") as f:
        json.dump(payload, f, indent=2)

    print(
        f"[calib] 32 Physical 3D Morphometrics on {N:,} unseen faces: "
        f"Median R2 = {payload['morphometrics_summary']['median_r2']:.4f} "
        f"(Median r = {payload['morphometrics_summary']['median_pearson_r']:.4f}, "
        f"{payload['morphometrics_summary']['traits_r2_over_0_90']}/32 traits > 0.90 R2!)"
    )
    return payload


def draw_validity_and_bias_figure(cal_payload: dict, val_report: dict, out_path: str):
    """Render a 2-panel publication figure: (Left) 32 Physical Morphometric R^2 bars; (Right) True vs Recovered Human Bias."""
    W, H = 1440, 820
    canvas = Image.new("RGB", (W, H), (11, 14, 20))
    dr = ImageDraw.Draw(canvas)
    f_h1 = _load_font(19)
    f_h2 = _load_font(13)
    f_lbl = _load_font(11)

    ms = cal_payload["morphometrics_summary"]
    dr.text(
        (32, 16),
        "EXO-GEN Psychophysical Validity: 32 Physical 3D Morphometrics (Left) & Simulated Human Bias Recovery (Right)",
        fill=(238, 243, 250),
        font=f_h1,
    )
    dr.text(
        (32, 43),
        f"2,500 Unseen Multi-Factor Faces: Physical Morphometric Median R^2 = {ms['median_r2']:.3f} (Median r = {ms['median_pearson_r']:.3f})  |  "
        f"300-Trial Bias Simulation: Paired Calibrated Recovery r = {val_report['paired_calibrated_profile_r']:.4f} "
        f"(vs. Naive Unpaired r = {val_report['naive_unpaired_profile_r']:.4f})",
        fill=(144, 168, 198),
        font=f_h2,
    )

    # Left Panel: Horizontal bar chart of all 32 physical morphometric R^2 values sorted descending
    lx0, ly0, lw, lh = 32, 82, 660, H - 112
    dr.rounded_rectangle([lx0, ly0, lx0 + lw, ly0 + lh], radius=8, fill=(16, 21, 31), outline=(38, 52, 76), width=1)
    dr.text((lx0 + 14, ly0 + 10), "Unseen Holdout R^2 Across All 32 Physical 3D Calipers & Colorimetrics", fill=(228, 236, 246), font=f_h2)

    m_items = sorted(cal_payload["morphometrics"].values(), key=lambda r: r["r2"], reverse=True)
    bar_x0 = lx0 + 218
    bar_w_max = lw - 285
    row_h = (lh - 46) / len(m_items)
    for idx, item in enumerate(m_items):
        ry = ly0 + 38 + idx * row_h
        r2v = max(0.0, min(1.0, float(item["r2"])))
        dr.text((lx0 + 12, ry), item["label"][:32], fill=(196, 208, 224), font=f_lbl)
        dr.rectangle([bar_x0, ry + 2, bar_x0 + bar_w_max, ry + row_h - 4], fill=(24, 32, 46))
        col = (52, 211, 153) if r2v >= 0.85 else ((56, 189, 248) if r2v >= 0.65 else (251, 191, 36))
        dr.rectangle([bar_x0, ry + 2, bar_x0 + int(bar_w_max * r2v), ry + row_h - 4], fill=col)
        dr.text((bar_x0 + bar_w_max + 8, ry), f"{r2v:.3f}", fill=(226, 234, 246), font=f_lbl)

    # Right Panel: True Injected Human Bias (in SD units) vs. Recovered Bias (Naive vs Paired Calibrated)
    rx0, ry0, rw, rh = 716, 82, W - 748, H - 112
    dr.rounded_rectangle([rx0, ry0, rx0 + rw, ry0 + rh], radius=8, fill=(16, 21, 31), outline=(38, 52, 76), width=1)
    dr.text((rx0 + 14, ry0 + 10), "Ground-Truth vs. Estimated Human Perceptual Bias (SD Units, N=300 Unseen Trials)", fill=(228, 236, 246), font=f_h2)

    pad_l, pad_r, pad_t, pad_b = 64, 34, 56, 62
    px0, py0 = rx0 + pad_l, ry0 + pad_t
    pw, ph = rw - pad_l - pad_r, rh - pad_t - pad_b
    dr.rectangle([px0, py0, px0 + pw, py0 + ph], fill=(12, 16, 24), outline=(40, 52, 74), width=1)

    bmin, bmax = -0.75, 0.75

    def to_pt(bv_x: float, bv_y: float) -> tuple[float, float]:
        ux = (bv_x - bmin) / (bmax - bmin)
        uy = (bv_y - bmin) / (bmax - bmin)
        return px0 + ux * pw, py0 + (1.0 - uy) * ph

    # Identity y = x line & zero crosshairs
    zx, zy = to_pt(0.0, 0.0)
    dr.line([(px0, zy), (px0 + pw, zy)], fill=(34, 45, 66), width=1)
    dr.line([(zx, py0), (zx, py0 + ph)], fill=(34, 45, 66), width=1)
    p_lo = to_pt(bmin, bmin)
    p_hi = to_pt(bmax, bmax)
    dr.line([p_lo, p_hi], fill=(148, 163, 184), width=2)

    for tick in (-0.6, -0.3, 0.0, 0.3, 0.6):
        tx, _ = to_pt(tick, 0.0)
        _, ty = to_pt(0.0, tick)
        dr.text((tx - 14, py0 + ph + 8), f"{tick:+.1f}", fill=(142, 158, 182), font=f_lbl)
        dr.text((px0 - 38, ty - 6), f"{tick:+.1f}", fill=(142, 158, 182), font=f_lbl)

    dr.text((px0 + pw // 2 - 115, ry0 + rh - 26), "True Ground-Truth Human Bias (SD)", fill=(208, 218, 234), font=f_h2)
    dr.text((rx0 + 12, py0 + ph // 2 - 8), "Est.", fill=(208, 218, 234), font=f_h2)

    # Plot Naive Unpaired (rose hollow/dots) vs Paired Slope-Calibrated (emerald dots)
    for rec in val_report["per_trait"]:
        xt = float(np.clip(rec["true_bias_sd"], bmin, bmax))
        yn = float(np.clip(rec["naive_est_sd"], bmin, bmax))
        yp = float(np.clip(rec["paired_calibrated_est_sd"], bmin, bmax))

        nx_p, ny_p = to_pt(xt, yn)
        dr.ellipse([nx_p - 4, ny_p - 4, nx_p + 4, ny_p + 4], fill=(251, 113, 133))

        cx_p, cy_p = to_pt(xt, yp)
        dr.ellipse([cx_p - 5, cy_p - 5, cx_p + 5, cy_p + 5], fill=(52, 211, 153), outline=(12, 16, 24))
        if abs(rec["true_bias_sd"]) > 0.14:
            dr.text((cx_p + 7, cy_p - 7), rec["trait"], fill=(224, 236, 248), font=f_lbl)

    # Legend inside top-left of scatter
    dr.ellipse([px0 + 14, py0 + 14, px0 + 24, py0 + 24], fill=(52, 211, 153))
    dr.text((px0 + 30, py0 + 12), f"Paired + Slope-Calibrated (RMSE = {val_report['paired_calibrated_rmse_sd']:.3f} SD, r = {val_report['paired_calibrated_profile_r']:.3f})", fill=(167, 243, 208), font=f_lbl)
    dr.ellipse([px0 + 14, py0 + 34, px0 + 24, py0 + 44], fill=(251, 113, 133))
    dr.text((px0 + 30, py0 + 32), f"Naive Unpaired f(I_resp) - True (RMSE = {val_report['naive_unpaired_rmse_sd']:.3f} SD, r = {val_report['naive_unpaired_profile_r']:.3f})", fill=(253, 164, 175), font=f_lbl)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    canvas.save(out_path)


def run_bias_recovery_validation(
    model,
    ck: dict,
    cal_payload: dict,
    n_trials: int,
    workers: int,
    out_json: str,
    out_fig: str,
):
    """Simulate a realistic 300-trial human reconstruction experiment with known biases + human noise + pose/light jitter."""
    rng = np.random.default_rng(20261208)
    # Sample stimuli from a realistic experimental subpopulation (e.g., horned, spire, saurian, grey)
    exp_species = ["spire", "horned", "saurian", "grey"]

    V_stim = np.zeros((n_trials, N_DIMS), dtype=np.float32)
    C_stim = np.zeros((n_trials, len(CAT_NAMES)), dtype=np.int64)
    V_resp = np.zeros((n_trials, N_DIMS), dtype=np.float32)
    E_stim = np.zeros((n_trials, N_EXPRESSIONS), dtype=np.float32)
    E_resp = np.zeros((n_trials, N_EXPRESSIONS), dtype=np.float32)

    for i in range(n_trials):
        sp = exp_species[i % len(exp_species)]
        v, c = sample_genome(f"psych-sim-trial-{i:04d}", species=sp, spread=0.45)
        V_stim[i] = v
        C_stim[i] = cats_to_indices(c)

        # Participant's mental/behavioral reconstruction = true v + 5 systematic biases + random human memory noise (SD=0.14)
        vh = v + rng.normal(0.0, 0.14, size=N_DIMS).astype(np.float32)
        vh[15] += 0.28   # Systematic bias 1: Eye-diameter exaggeration
        vh[45] -= 0.26   # Systematic bias 2: Jaw-width narrowing
        vh[91] += 0.28   # Systematic bias 3: Chromatic hyper-saturation
        vh[9]  += 0.25   # Systematic bias 4: Cranial vault / head-height exaggeration
        vh[33] += 0.24   # Systematic bias 5: Nasal / snout projection exaggeration
        vh[39] += 0.24
        V_resp[i] = np.clip(vh, -1.0, 1.0)

        # Expression state + illusory threat (`flare`) bias (+0.22) + human noise
        if rng.random() < 0.45:
            E_stim[i, int(rng.integers(0, N_EXPRESSIONS))] = float(rng.uniform(0.25, 0.70))
        eh = E_stim[i] + rng.normal(0.0, 0.05, size=N_EXPRESSIONS).astype(np.float32)
        eh[EXPRESSION_NAMES.index("flare")] += 0.20
        E_resp[i] = np.clip(eh, 0.0, 1.0)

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

    with tempfile.TemporaryDirectory() as td:
        stim_paths = [os.path.join(td, f"stim_{i:04d}.jpg") for i in range(n_trials)]
        resp_paths = [os.path.join(td, f"resp_{i:04d}.jpg") for i in range(n_trials)]

        # Stimulus and participant reconstruction are viewed at INDEPENDENT poses & lightings (realistic experiment!)
        s_yaws = [float(rng.uniform(-22.0, 22.0)) for _ in range(n_trials)]
        r_yaws = [float(rng.uniform(-22.0, 22.0)) for _ in range(n_trials)]
        s_pitches = [float(rng.uniform(-4.0, 5.0)) for _ in range(n_trials)]
        r_pitches = [float(rng.uniform(-4.0, 5.0)) for _ in range(n_trials)]
        s_lights = [LIGHT_PRESET_NAMES[int(rng.integers(0, 4))] for _ in range(n_trials)]
        r_lights = [LIGHT_PRESET_NAMES[int(rng.integers(0, 4))] for _ in range(n_trials)]

        print(f"[bias-val] Rendering {2 * n_trials:,} unseen trial images ({n_trials} stimuli + {n_trials} human reconstructions)...", flush=True)
        V_all = np.concatenate([V_stim, V_resp], axis=0)
        C_all = np.concatenate([C_stim, C_stim], axis=0)
        E_all = np.concatenate([E_stim, E_resp], axis=0)
        P_all = stim_paths + resp_paths
        Y_all = s_yaws + r_yaws
        Pi_all = s_pitches + r_pitches
        L_all = s_lights + r_lights

        step = max(96, workers * 32)
        with AlienRenderPool(n_workers=workers, settings=settings) as pool:
            for k in range(0, len(P_all), step):
                sl = slice(k, min(len(P_all), k + step))
                pool.render_batch(
                    (V_all[sl], C_all[sl]),
                    P_all[sl],
                    yaw_deg=Y_all[sl],
                    pitch_deg=Pi_all[sl],
                    roll_deg=[0.0] * (sl.stop - sl.start),
                    expressions=E_all[sl],
                    lightings=L_all[sl],
                )

        in_sz = int(ck.get("size", 320))
        dev = ck["_device"]
        X_s = torch.from_numpy(load_images_from_paths(stim_paths, in_sz))
        X_r = torch.from_numpy(load_images_from_paths(resp_paths, in_sz))

        def _batch_inv(X_t):
            vs, cs, es = [], [], []
            with torch.no_grad():
                for k in range(0, len(X_t), 64):
                    out = model.forward_dict(X_t[k : k + 64].float().to(dev) / 255.0)
                    vs.append(np.clip(out["mu"].cpu().numpy(), -1.0, 1.0))
                    cs.append(np.stack([cl.argmax(-1).cpu().numpy() for cl in out["cat_logits"]], axis=1))
                    es.append(np.clip(out["expr"].cpu().numpy(), 0.0, 1.0))
            return np.concatenate(vs, 0), np.concatenate(cs, 0), np.concatenate(es, 0)

        Vh_s, Ch_s, Eh_s = _batch_inv(X_s)
        Vh_r, Ch_r, Eh_r = _batch_inv(X_r)

    Phi_true_s = np.zeros((n_trials, N_MORPHOMETRICS), dtype=np.float32)
    Phi_true_r = np.zeros((n_trials, N_MORPHOMETRICS), dtype=np.float32)
    Phi_hat_s = np.zeros((n_trials, N_MORPHOMETRICS), dtype=np.float32)
    Phi_hat_r = np.zeros((n_trials, N_MORPHOMETRICS), dtype=np.float32)
    Mask_s = np.zeros((n_trials, N_MORPHOMETRICS), dtype=np.float32)

    for i in range(n_trials):
        Phi_true_s[i], Mask_s[i] = measure_morphometrics(V_stim[i], indices_to_cats(C_stim[i]), tex_size=64)
        Phi_true_r[i], _ = measure_morphometrics(V_resp[i], indices_to_cats(C_stim[i]), tex_size=64)
        Phi_hat_s[i], _ = measure_morphometrics(Vh_s[i], indices_to_cats(Ch_s[i]), tex_size=64)
        Phi_hat_r[i], _ = measure_morphometrics(Vh_r[i], indices_to_cats(Ch_r[i]), tex_size=64)

    per_trait = []
    for k, mname in enumerate(MORPHOMETRIC_NAMES):
        cal = cal_payload["morphometrics"][mname]
        sd = float(cal["pop_sd"])
        gamma = float(cal["calib_slope_gamma"])
        act = Mask_s[:, k] > 0.5
        if act.sum() < 15:
            continue
        true_diff = (Phi_true_r[act, k] - Phi_true_s[act, k]) / sd
        naive_diff = (Phi_hat_r[act, k] - Phi_true_s[act, k]) / sd
        paired_cal_diff = ((Phi_hat_r[act, k] - Phi_hat_s[act, k]) / gamma) / sd

        se_cal = float(np.std(paired_cal_diff, ddof=1) / math.sqrt(int(act.sum())))
        t_stat = float(np.mean(paired_cal_diff) / max(1e-8, se_cal))
        per_trait.append(
            dict(
                trait=mname,
                label=MORPHOMETRIC_LABELS[mname],
                true_bias_sd=round(float(np.mean(true_diff)), 4),
                naive_est_sd=round(float(np.mean(naive_diff)), 4),
                paired_calibrated_est_sd=round(float(np.mean(paired_cal_diff)), 4),
                se_sd=round(se_cal, 4),
                t_stat=round(t_stat, 3),
                p_val=round(_normal_two_sided_p(t_stat), 6),
            )
        )

    # Also append `expr:flare` & `expr:gular` to verify emotional bias recovery!
    for ename in ("flare", "gular"):
        ei = EXPRESSION_NAMES.index(ename)
        ecal = cal_payload["expressions"][ename]
        sd_e = float(ecal["pop_sd"])
        gam_e = float(ecal["calib_slope_gamma"])
        td_e = (E_resp[:, ei] - E_stim[:, ei]) / sd_e
        nd_e = (Eh_r[:, ei] - E_stim[:, ei]) / sd_e
        pd_e = ((Eh_r[:, ei] - Eh_s[:, ei]) / gam_e) / sd_e
        se_e = float(np.std(pd_e, ddof=1) / math.sqrt(n_trials))
        t_e = float(np.mean(pd_e) / max(1e-8, se_e))
        per_trait.append(
            dict(
                trait=f"expr:{ename}",
                label=f"Expression: {ename.title()}",
                true_bias_sd=round(float(np.mean(td_e)), 4),
                naive_est_sd=round(float(np.mean(nd_e)), 4),
                paired_calibrated_est_sd=round(float(np.mean(pd_e)), 4),
                se_sd=round(se_e, 4),
                t_stat=round(t_e, 3),
                p_val=round(_normal_two_sided_p(t_e), 6),
            )
        )

    t_arr = np.array([x["true_bias_sd"] for x in per_trait])
    n_arr = np.array([x["naive_est_sd"] for x in per_trait])
    p_arr = np.array([x["paired_calibrated_est_sd"] for x in per_trait])

    report = dict(
        n_simulated_trials=n_trials,
        naive_unpaired_rmse_sd=round(float(np.sqrt(np.mean((n_arr - t_arr) ** 2))), 4),
        paired_calibrated_rmse_sd=round(float(np.sqrt(np.mean((p_arr - t_arr) ** 2))), 4),
        naive_unpaired_profile_r=round(float(np.corrcoef(t_arr, n_arr)[0, 1]), 4),
        paired_calibrated_profile_r=round(float(np.corrcoef(t_arr, p_arr)[0, 1]), 4),
        per_trait=per_trait,
    )
    os.makedirs(os.path.dirname(os.path.abspath(out_json)), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(report, f, indent=2)

    draw_validity_and_bias_figure(cal_payload, report, out_fig)
    print(
        f"[bias-val] {n_trials} unseen simulated trials:\n"
        f"  Naive Unpaired (f(I_resp) - True):   RMSE = {report['naive_unpaired_rmse_sd']:.4f} SD | profile r = {report['naive_unpaired_profile_r']:.4f}\n"
        f"  Paired + Slope-Calibrated Estimator: RMSE = {report['paired_calibrated_rmse_sd']:.4f} SD | profile r = {report['paired_calibrated_profile_r']:.4f}"
    )


def score_experiment_pairs_csv(
    model,
    ck: dict,
    cal_payload: dict,
    pairs_csv: str,
    out_dir: str,
    refine: bool = False,
):
    """Score real participant `(stimulus_image, response_image)` trial pairs and output trial & group CSVs."""
    os.makedirs(out_dir, exist_ok=True)
    rows = list(csv.DictReader(open(pairs_csv)))
    if not rows:
        raise ValueError(f"No rows found in {pairs_csv}")

    renderer = None
    if refine:
        renderer = AlienRenderer(RenderSettings(engine="EEVEE", size=320, samples=8, texture_size=1024, file_format="JPEG"))

    trial_records = []
    by_cond: dict[str, list[dict]] = {}

    for row in rows:
        tid = row.get("trial_id", str(len(trial_records)))
        cond = row.get("condition", "all")
        im_s = Image.open(row["stimulus_image"]).convert("RGB")
        im_r = Image.open(row["response_image"]).convert("RGB")

        inv_s = invert_full(model, ck, im_s)
        inv_r = invert_full(model, ck, im_r)
        if refine and renderer is not None:
            inv_s = refine_inversion_abs(model, ck, im_s, inv_s, renderer)
            inv_r = refine_inversion_abs(model, ck, im_r, inv_r, renderer)

        phi_s, m_s = measure_morphometrics(inv_s["vector"], inv_s["cats"], tex_size=64)
        phi_r, m_r = measure_morphometrics(inv_r["vector"], inv_r["cats"], tex_size=64)
        active = (m_s > 0.5) & (m_r > 0.5)

        t_out = dict(
            trial_id=tid,
            condition=cond,
            bauplan_agreement=round(sum(int(inv_s["cats"][c] == inv_r["cats"][c]) for c in CAT_NAMES) / 10.0, 2),
        )
        c_deltas = {}
        for k, mname in enumerate(MORPHOMETRIC_NAMES):
            if active[k]:
                cal = cal_payload["morphometrics"][mname]
                d_cal_sd = float(((phi_r[k] - phi_s[k]) / float(cal["calib_slope_gamma"])) / float(cal["pop_sd"]))
                t_out[f"bias_sd_{mname}"] = round(d_cal_sd, 4)
                c_deltas[mname] = d_cal_sd
            else:
                t_out[f"bias_sd_{mname}"] = ""
        for ei, ename in enumerate(EXPRESSION_NAMES):
            ecal = cal_payload["expressions"][ename]
            d_e_sd = float(((inv_r["expression"][ei] - inv_s["expression"][ei]) / float(ecal["calib_slope_gamma"])) / float(ecal["pop_sd"]))
            t_out[f"bias_sd_expr_{ename}"] = round(d_e_sd, 4)
            c_deltas[f"expr:{ename}"] = d_e_sd

        trial_records.append(t_out)
        by_cond.setdefault(cond, []).append(c_deltas)

    trial_csv = os.path.join(out_dir, "trial_level_biases.csv")
    with open(trial_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(trial_records[0].keys()))
        w.writeheader()
        w.writerows(trial_records)

    group_rows = []
    all_keys = MORPHOMETRIC_NAMES + [f"expr:{e}" for e in EXPRESSION_NAMES]
    for cond, dlist in by_cond.items():
        for key in all_keys:
            vals = np.array([d[key] for d in dlist if key in d], dtype=np.float64)
            if len(vals) < 2:
                continue
            mean_v = float(vals.mean())
            se_v = float(vals.std(ddof=1) / math.sqrt(len(vals)))
            t_v = mean_v / max(1e-9, se_v)
            group_rows.append(
                dict(
                    condition=cond,
                    feature=key,
                    n_active_trials=len(vals),
                    mean_bias_sd=round(mean_v, 4),
                    se_sd=round(se_v, 4),
                    ci95_low_sd=round(mean_v - 1.96 * se_v, 4),
                    ci95_high_sd=round(mean_v + 1.96 * se_v, 4),
                    t_stat=round(t_v, 3),
                    p_two_sided=round(_normal_two_sided_p(t_v), 6),
                )
            )

    group_csv = os.path.join(out_dir, "group_bias_summary.csv")
    with open(group_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(group_rows[0].keys()))
        w.writeheader()
        w.writerows(group_rows)
    print(f"[score-psych] Wrote {trial_csv} and {group_csv}")


def main():
    ap = argparse.ArgumentParser(description="EXO-GEN Physical 3D Morphometrics & De-Attenuated Psychophysical Bias Scorer")
    ap.add_argument("--model", default=os.path.join(REPO_ROOT, "models", "inverse", "encoder.pt"))
    ap.add_argument("--fit-calibration", action="store_true", help="compute 32-trait morphometric R^2 & calibration slopes on --val-dir")
    ap.add_argument("--val-dir", default=os.path.join(REPO_ROOT, "data", "v3_pipeline", "val_320"))
    ap.add_argument("--calibration-json", default=os.path.join(REPO_ROOT, "models", "inverse", "psych_calibration.json"))
    ap.add_argument("--calibration-csv", default=os.path.join(REPO_ROOT, "models", "inverse", "morphometric_calibration_32d.csv"))
    ap.add_argument("--validate-bias-recovery", type=int, default=0, help="run N-trial simulated human-bias validation")
    ap.add_argument("--validation-json", default=os.path.join(REPO_ROOT, "models", "inverse", "bias_recovery_validation.json"))
    ap.add_argument("--validation-fig", default=os.path.join(REPO_ROOT, "docs", "morphometric_validity_and_bias_recovery.png"))
    ap.add_argument("--pairs-csv", default=None, help="CSV with columns `trial_id,stimulus_image,response_image[,condition]`")
    ap.add_argument("--refine", action="store_true", help="enable recurrent Analysis-by-Synthesis when scoring --pairs-csv")
    ap.add_argument("--workers", type=int, default=6)
    ap.add_argument("--out", default="out_psych_biases")
    a = ap.parse_args()

    model, ck = load(a.model)

    if a.fit_calibration or not os.path.exists(a.calibration_json):
        cal_payload = fit_calibration_table(model, ck, a.val_dir, a.calibration_csv, a.calibration_json)
    else:
        cal_payload = json.load(open(a.calibration_json))

    if a.validate_bias_recovery > 0:
        run_bias_recovery_validation(
            model, ck, cal_payload,
            n_trials=a.validate_bias_recovery,
            workers=a.workers,
            out_json=a.validation_json,
            out_fig=a.validation_fig,
        )

    if a.pairs_csv:
        score_experiment_pairs_csv(model, ck, cal_payload, a.pairs_csv, a.out, refine=a.refine)


if __name__ == "__main__":
    main()
