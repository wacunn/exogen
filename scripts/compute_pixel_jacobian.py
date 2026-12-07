"""Compute the 120-D Physical 2D Pixel-Jacobian & Psychophysical Identifiability Baseline for EXO-GEN.

In human and computational psychophysics studies using EXO-GEN stimuli, raw per-dimension reconstruction
`R^2(v_true, v_hat)` confounds two distinct factors:
  1. Physical 2D Signal Energy (`||d Render(v) / d v_d||`): how strongly perturbing latent dimension `d`
     physically alters rendered 2D RGB pixels under natural poses, illuminations, and expressions.
  2. Inverse / Perceptual Efficiency: how well an observer (neural model or human participant) extracts
     the signal that IS physically present on the retina/screen.

For each of the 119 static-image dimensions (`dim 110` is temporal pulse speed), this script:
  - Selects `K` active multi-species specimens (`observability_mask(v, c)[d] > 0.5`) across natural poses
    (`yaw in [-28, +28]` deg), lighting presets, and expressions.
  - Renders paired finite-difference interventions `v_d = -0.70` vs `v_d = +0.70` (`Delta v = 1.40`, ~2.5 SD)
    at High-LOD (`320x320`, `224x168` foveated mesh, `1024px` PBR maps) holding all other 119 traits,
    bauplan, expression, pose, and lighting bit-identical.
  - Also measures the `30 deg / 0 deg` oblique-vs-frontal pixel energy ratio to identify Z-depth traits
    that are foreshortened face-on (`Orbital Depth`, `Eye Protrusion`, `Nose/Chin Projection`).
  - Fits a psychometric ceiling model predicting `R^2` from physical 2D pixel observability and outputs:
      * `models/inverse/pixel_jacobian_120d.csv` (ready-to-use covariate table for psychology regressions)
      * `models/inverse/identifiability_report.json`
      * `docs/identifiability_vs_r2.png`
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
from PIL import Image, ImageDraw

from exogen.expressions import EXPRESSION_NAMES, N_EXPRESSIONS
from exogen.geometry import build_parts
from exogen.latent import (
    CAT_NAMES,
    CAT_OPTIONS,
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
from invert import _load_font


SECTION_COLORS = {
    "cranial": (56, 189, 248),
    "orbital": (52, 211, 153),
    "nasal": (251, 191, 36),
    "mandibular": (251, 113, 133),
    "appendages": (167, 139, 250),
    "epidermal": (244, 114, 182),
    "pigmentation": (96, 165, 250),
    "biolum": (74, 222, 128),
}


def build_covering_specimen_bank(k_per_dim: int = 8, seed: int = 20261206) -> tuple[list[dict], dict[int, list[int]]]:
    """Construct a diverse multi-species specimen bank guaranteeing >= `k_per_dim` active faces per dimension."""
    rng = np.random.default_rng(seed)
    bank: list[dict] = []

    def _make_state() -> dict:
        yaw = float(rng.uniform(-27.0, 27.0))
        pitch = float(rng.uniform(-6.0, 7.0))
        roll = float(rng.uniform(-4.0, 4.0))
        expr = np.zeros(N_EXPRESSIONS, dtype=np.float32)
        if rng.random() < 0.65:
            ei = int(rng.integers(0, N_EXPRESSIONS))
            expr[ei] = float(rng.uniform(0.30, 0.85))
        light = LIGHT_PRESET_NAMES[int(rng.integers(0, len(LIGHT_PRESET_NAMES)))]
        return dict(yaw=yaw, pitch=pitch, roll=roll, expr=expr, light=light)

    # Seed bank with 3 specimens per species + 12 uncorrelated specimens
    for si, sp in enumerate(SPECIES_NAMES):
        for j in range(3):
            v, c = sample_genome(f"jac-sp-{sp}-{j}", species=sp)
            st = _make_state()
            bank.append(dict(v=v, cats=c, mask=observability_mask(v, c), **st))

    uv, uc = sample_uncorrelated_genomes(16, seed="jac-uncorr-init")
    for j in range(len(uv)):
        c = indices_to_cats(uc[j])
        st = _make_state()
        bank.append(dict(v=uv[j], cats=c, mask=observability_mask(uv[j], c), **st))

    # Top up any sparse bauplan-gated dimension (e.g., tertiary ocellus, compound eye, cheek spines, lipped mouth)
    extra_step = 0
    for d in range(N_DIMS):
        if d in STILL_IMAGE_INERT_DIMS:
            continue
        while sum(int(item["mask"][d] > 0.5) for item in bank) < k_per_dim:
            extra_step += 1
            uv1, uc1 = sample_uncorrelated_genomes(1, seed=f"jac-topup-{d}-{extra_step}")
            v, c = uv1[0], indices_to_cats(uc1[0])
            # Targeted bauplan override when a rare discrete state gates dimension `d`
            if d == 20:
                c["eye_count"] = "triad"
                c["eye_type"] = "lidded"
            elif d == 19:
                c["eye_count"] = "quad"
            elif d == 27:
                c["eye_count"] = "pair"
                c["eye_type"] = "compound"
            elif d in (48, 55, 58, 98):
                c["mouth_type"] = "lipped"
            elif d == 72:
                c["tendril_type"] = "cheek"
            elif d == 108:
                c["biolum_pattern"] = "photophores"
                v[105] = 0.65
            elif d in (105, 106, 107, 109):
                c["biolum_pattern"] = "glyphs"
                v[105] = 0.65
            m = observability_mask(v, c)
            if m[d] > 0.5:
                st = _make_state()
                bank.append(dict(v=v, cats=c, mask=m, **st))

    dim_to_idxs: dict[int, list[int]] = {}
    for d in range(N_DIMS):
        if d in STILL_IMAGE_INERT_DIMS:
            dim_to_idxs[d] = []
            continue
        elig = [idx for idx, item in enumerate(bank) if item["mask"][d] > 0.5]
        rng.shuffle(elig)
        dim_to_idxs[d] = elig[:k_per_dim]

    return bank, dim_to_idxs


def compute_mesh_collinearity(n_samples: int = 16) -> tuple[np.ndarray, list[str]]:
    """Compute exact 3D vertex-displacement Jacobian cosine collinearity across all 120 dimensions."""
    vecs = []
    cats_l = []
    for si, sp in enumerate(SPECIES_NAMES):
        v, c = sample_genome(f"collin-{sp}", species=sp)
        vecs.append(v)
        cats_l.append(c)
    uv, uc = sample_uncorrelated_genomes(max(0, n_samples - len(vecs)), seed="collin-uncorr")
    for j in range(len(uv)):
        vecs.append(uv[j])
        cats_l.append(indices_to_cats(uc[j]))

    jac_rows = []
    for d in range(N_DIMS):
        parts_diff = []
        for v0, c0 in zip(vecs, cats_l):
            v_lo = v0.copy(); v_lo[d] = -0.65
            v_hi = v0.copy(); v_hi[d] = +0.65
            p_lo = {p.name: p.verts for p in build_parts(v_lo, cats=c0, lod="fast")}
            p_hi = {p.name: p.verts for p in build_parts(v_hi, cats=c0, lod="fast")}
            dv_head = (p_hi["head"] - p_lo["head"]).ravel()
            parts_diff.append(dv_head)
        jac_rows.append(np.concatenate(parts_diff, axis=0))

    J = np.stack(jac_rows, axis=0)  # (120, M)
    norms = np.linalg.norm(J, axis=1, keepdims=True)
    valid = (norms[:, 0] > 1e-5)
    Jn = J / np.maximum(1e-8, norms)
    Cmat = np.abs(Jn @ Jn.T)
    np.fill_diagonal(Cmat, 0.0)
    Cmat[~valid, :] = 0.0
    Cmat[:, ~valid] = 0.0

    max_cos = np.zeros(N_DIMS, dtype=np.float32)
    partners = [""] * N_DIMS
    for d in range(N_DIMS):
        if valid[d]:
            j_best = int(np.argmax(Cmat[d]))
            if Cmat[d, j_best] >= 0.35:
                max_cos[d] = float(Cmat[d, j_best])
                partners[d] = f"[{j_best}] {DIM_NAMES[j_best]}"
    return max_cos, partners


def draw_identifiability_plot(rows: list[dict], corr_stats: dict, out_path: str):
    """Render a high-resolution scatter + psychometric curve figure (`docs/identifiability_vs_r2.png`)."""
    W, H = 1280, 760
    canvas = Image.new("RGB", (W, H), (12, 15, 22))
    dr = ImageDraw.Draw(canvas)
    f_h1 = _load_font(20)
    f_h2 = _load_font(13)
    f_ax = _load_font(12)
    f_lbl = _load_font(11)

    dr.text((36, 18), "Physical 2D Pixel Identifiability vs. Unseen Latent Recovery Across All 120 EXO-GEN Dimensions", fill=(238, 243, 250), font=f_h1)
    dr.text(
        (36, 46),
        f"Log-Signal Correlation with Set 3 R^2: r = {corr_stats['pearson_r_log_sig_vs_set3']:.3f} "
        f"(Spearman rho = {corr_stats['spearman_rho_sig_vs_set3']:.3f}, 2-Predictor Ceiling R^2 Fit r = {corr_stats['multivariate_fit_r']:.3f})",
        fill=(146, 168, 196),
        font=f_h2,
    )

    pad_l, pad_r, pad_t, pad_b = 78, 240, 92, 68
    pw, ph = W - pad_l - pad_r, H - pad_t - pad_b
    dr.rectangle([pad_l, pad_t, pad_l + pw, pad_t + ph], fill=(17, 22, 32), outline=(42, 55, 78), width=1)

    live_rows = [r for r in rows if r["dim"] not in STILL_IMAGE_INERT_DIMS]
    xs = [float(r["log10_eff_signal"]) for r in live_rows]
    x_min, x_max = min(xs) - 0.12, max(xs) + 0.12
    y_min, y_max = -0.04, 1.04

    def to_px(xv: float, yv: float) -> tuple[float, float]:
        px = pad_l + ((xv - x_min) / (x_max - x_min)) * pw
        py = pad_t + (1.0 - (yv - y_min) / (y_max - y_min)) * ph
        return px, py

    # Grid lines
    for yv in (0.0, 0.2, 0.4, 0.6, 0.8, 1.0):
        _, py = to_px(x_min, yv)
        dr.line([(pad_l, py), (pad_l + pw, py)], fill=(30, 40, 58), width=1)
        dr.text((pad_l - 38, py - 7), f"{yv:.1f}", fill=(140, 158, 182), font=f_ax)

    for xv in np.arange(math.ceil(x_min * 2) / 2.0, x_max, 0.5):
        px, _ = to_px(float(xv), y_min)
        dr.line([(px, pad_t), (px, pad_t + ph)], fill=(30, 40, 58), width=1)
        dr.text((px - 16, pad_t + ph + 10), f"{xv:.1f}", fill=(140, 158, 182), font=f_ax)

    dr.text((pad_l + pw // 2 - 190, H - 30), "Log10 Effective 2D Pixel Signal  log10( RMS_RGB * sqrt(Active_Bauplan_Frac) )", fill=(205, 216, 232), font=f_h2)
    dr.text((16, pad_t + ph // 2 - 10), "R^2", fill=(205, 216, 232), font=f_h2)

    # Smooth psychometric curve (1D logistic curve fit stored in corr_stats)
    a_c, b_c = corr_stats["logistic_1d_a"], corr_stats["logistic_1d_b"]
    curve_pts = []
    for xg in np.linspace(x_min, x_max, 160):
        yg = 1.0 / (1.0 + math.exp(-(a_c * float(xg) + b_c)))
        curve_pts.append(to_px(float(xg), yg))
    dr.line(curve_pts, fill=(226, 232, 240), width=2)

    # Plot points + annotate notable high/low/depth outliers
    highlight_dims = {10, 17, 28, 48, 55, 81, 98, 95, 79, 44, 15, 16, 90, 2, 51, 36, 99}
    for r in live_rows:
        xv = float(r["log10_eff_signal"])
        yv = float(r["set3_r2"])
        px, py = to_px(xv, yv)
        col = SECTION_COLORS.get(r["category"], (180, 190, 210))
        rad = 5
        dr.ellipse([px - rad, py - rad, px + rad, py + rad], fill=col, outline=(12, 15, 22))
        if r["dim"] in highlight_dims:
            short = r["name"][:18]
            ox = 7 if xv < (x_max - 0.55) else -112
            oy = -13 if (r["dim"] % 2 == 0) else 4
            dr.text((px + ox, py + oy), short, fill=(215, 224, 238), font=f_lbl)

    # Legend on right panel
    lx, ly = pad_l + pw + 18, pad_t + 8
    dr.text((lx, ly), "Anatomical Sections", fill=(235, 240, 248), font=f_h2)
    ly += 26
    for sec, col in SECTION_COLORS.items():
        dr.ellipse([lx, ly + 3, lx + 10, ly + 13], fill=col)
        dr.text((lx + 18, ly), sec.title(), fill=(190, 204, 222), font=f_ax)
        ly += 24

    ly += 16
    dr.line([(lx, ly + 7), (lx + 20, ly + 7)], fill=(226, 232, 240), width=2)
    dr.text((lx + 26, ly), "Psychometric Fit", fill=(215, 224, 238), font=f_ax)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    canvas.save(out_path)


def main():
    ap = argparse.ArgumentParser(description="Compute 120-D Physical Pixel-Jacobian & Identifiability Baseline")
    ap.add_argument("--k-per-dim", type=int, default=8, help="active specimens perturbed per dimension")
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--texture-size", type=int, default=1024)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--per-dim-csv", default=os.path.join(REPO_ROOT, "models", "inverse", "per_dim_set3.csv"))
    ap.add_argument("--out-csv", default=os.path.join(REPO_ROOT, "models", "inverse", "pixel_jacobian_120d.csv"))
    ap.add_argument("--out-json", default=os.path.join(REPO_ROOT, "models", "inverse", "identifiability_report.json"))
    ap.add_argument("--out-plot", default=os.path.join(REPO_ROOT, "docs", "identifiability_vs_r2.png"))
    ap.add_argument("--enrich-existing", action="store_true", help="add 3D mesh collinearity columns to existing pixel_jacobian_120d.csv without re-rendering")
    a = ap.parse_args()

    max_cos, partners = compute_mesh_collinearity(n_samples=16)
    if a.enrich_existing and os.path.exists(a.out_csv):
        existing = list(csv.DictReader(open(a.out_csv)))
        for r in existing:
            d = int(r["dim"])
            r["max_mesh_collinear_cos"] = f"{max_cos[d]:.4f}"
            r["collinear_partner"] = partners[d]
            if max_cos[d] >= 0.72 and float(r["perceptual_efficiency_residual"]) < -0.15:
                r["limiting_regime"] = "coupled_collinear_basis"
        with open(a.out_csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(existing[0].keys()))
            w.writeheader()
            w.writerows(existing)
        rep = json.load(open(a.out_json))
        rc = {}
        for r in existing:
            rc[r["limiting_regime"]] = rc.get(r["limiting_regime"], 0) + 1
        rep["regime_counts"] = rc
        rep["top_collinear_pairs"] = [
            dict(dim=int(r["dim"]), name=r["name"], partner=r["collinear_partner"], abs_cos=float(r["max_mesh_collinear_cos"]), set3_r2=float(r["set3_r2"]))
            for r in sorted(existing, key=lambda x: float(x["max_mesh_collinear_cos"]), reverse=True)[:10]
        ]
        with open(a.out_json, "w") as f:
            json.dump(rep, f, indent=2)
        print(f"[jacobian] Enriched {a.out_csv} and {a.out_json} with 3D mesh collinearity:")
        print(json.dumps(rep["top_collinear_pairs"][:8], indent=2))
        return

    r2_lookup = {}
    with open(a.per_dim_csv) as f:
        for row in csv.DictReader(f):
            r2_lookup[int(row["dim"])] = dict(
                set1=float(row["set1_40k_r2"]),
                set2=float(row["set2_495k_r2"]),
                set3=float(row["set3_highlod_r2"]),
                val_active_frac=float(row["val_active_frac"]),
            )

    bank, dim_to_idxs = build_covering_specimen_bank(k_per_dim=a.k_per_dim)
    print(f"[jacobian] Built covering bank of {len(bank)} multi-species specimens ({a.k_per_dim} active per dim)")

    settings = RenderSettings(
        engine="EEVEE",
        size=a.size,
        samples=8,
        texture_size=a.texture_size,
        device="AUTO",
        texture_backend="gpu",
        mesh_lod="high",
        file_format="JPEG",
        jpeg_quality=97,
    )

    jobs = []  # (job_kind, dim, sample_slot, sign_tag, vec, cats_idx, yaw, pitch, roll, expr, light, path)
    with tempfile.TemporaryDirectory() as td:
        for d in range(N_DIMS):
            if d in STILL_IMAGE_INERT_DIMS:
                continue
            idxs = dim_to_idxs[d]
            for slot, b_idx in enumerate(idxs):
                item = bank[b_idx]
                for tag, val in (("lo", -0.70), ("hi", +0.70)):
                    vd = item["v"].copy()
                    vd[d] = val
                    fp = os.path.join(td, f"nat_d{d:03d}_s{slot}_{tag}.jpg")
                    jobs.append((
                        "nat", d, slot, tag, vd, cats_to_indices(item["cats"]),
                        item["yaw"], item["pitch"], item["roll"], item["expr"], item["light"], fp,
                    ))
            # Also evaluate canonical 0-deg vs 30-deg yaw on 2 active specimens to quantify Z-depth parallax
            for slot, b_idx in enumerate(idxs[:2]):
                item = bank[b_idx]
                e0 = np.zeros(N_EXPRESSIONS, dtype=np.float32)
                for ptag, pyaw in (("y0", 0.0), ("y30", 30.0)):
                    for vtag, val in (("lo", -0.70), ("hi", +0.70)):
                        vd = item["v"].copy()
                        vd[d] = val
                        fp = os.path.join(td, f"par_d{d:03d}_s{slot}_{ptag}_{vtag}.jpg")
                        jobs.append((
                            f"par_{ptag}", d, slot, vtag, vd, cats_to_indices(item["cats"]),
                            pyaw, 1.0, 0.0, e0, "studio", fp,
                        ))

        print(f"[jacobian] Rendering {len(jobs):,} paired finite-difference High-LOD frames across {a.workers} workers...", flush=True)
        V_all = np.stack([j[4] for j in jobs], axis=0)
        C_all = np.stack([j[5] for j in jobs], axis=0)
        paths_all = [j[11] for j in jobs]
        yaws_all = [j[6] for j in jobs]
        pitches_all = [j[7] for j in jobs]
        rolls_all = [j[8] for j in jobs]
        exprs_all = np.stack([j[9] for j in jobs], axis=0)
        lights_all = [j[10] for j in jobs]

        step = max(96, a.workers * 32)
        with AlienRenderPool(n_workers=a.workers, settings=settings) as pool:
            for k in range(0, len(jobs), step):
                sl = slice(k, min(len(jobs), k + step))
                pool.render_batch(
                    (V_all[sl], C_all[sl]),
                    paths_all[sl],
                    yaw_deg=yaws_all[sl],
                    pitch_deg=pitches_all[sl],
                    roll_deg=rolls_all[sl],
                    expressions=exprs_all[sl],
                    lightings=lights_all[sl],
                )
                if (k // step) % 4 == 0 or k + step >= len(jobs):
                    print(f"  rendered {min(len(jobs), k + step):,}/{len(jobs):,}", flush=True)

        # Group paths and compute exact finite-difference pixel norms
        path_map = {(j[0], j[1], j[2], j[3]): j[11] for j in jobs}
        raw_stats = {}
        for d in range(N_DIMS):
            if d in STILL_IMAGE_INERT_DIMS:
                raw_stats[d] = dict(rms=0.0, p99=0.0, area=0.0, y30_ratio=1.0)
                continue
            rms_l, p99_l, area_l = [], [], []
            for slot in range(len(dim_to_idxs[d])):
                im_lo = np.asarray(Image.open(path_map[("nat", d, slot, "lo")]).convert("RGB"), dtype=np.float32) / 255.0
                im_hi = np.asarray(Image.open(path_map[("nat", d, slot, "hi")]).convert("RGB"), dtype=np.float32) / 255.0
                diff = im_hi - im_lo
                px_mag = np.linalg.norm(diff, axis=-1) / math.sqrt(3.0)
                rms_l.append(float(np.sqrt(np.mean(diff * diff))))
                p99_l.append(float(np.percentile(px_mag, 99.0)))
                area_l.append(float((px_mag > 0.02).mean()))

            r0_l, r30_l = [], []
            for slot in range(min(2, len(dim_to_idxs[d]))):
                i0_lo = np.asarray(Image.open(path_map[("par_y0", d, slot, "lo")]).convert("RGB"), dtype=np.float32) / 255.0
                i0_hi = np.asarray(Image.open(path_map[("par_y0", d, slot, "hi")]).convert("RGB"), dtype=np.float32) / 255.0
                i3_lo = np.asarray(Image.open(path_map[("par_y30", d, slot, "lo")]).convert("RGB"), dtype=np.float32) / 255.0
                i3_hi = np.asarray(Image.open(path_map[("par_y30", d, slot, "hi")]).convert("RGB"), dtype=np.float32) / 255.0
                r0_l.append(float(np.sqrt(np.mean((i0_hi - i0_lo) ** 2))))
                r30_l.append(float(np.sqrt(np.mean((i3_hi - i3_lo) ** 2))))
            y30_ratio = float(np.mean(r30_l) / max(1e-5, np.mean(r0_l)))
            raw_stats[d] = dict(
                rms=float(np.mean(rms_l)),
                p99=float(np.mean(p99_l)),
                area=float(np.mean(area_l)),
                y30_ratio=y30_ratio,
            )

    # Fit smooth psychometric ceiling curve predicting Set 3 R^2 from physical 2D pixel observability
    live_dims = [d for d in range(N_DIMS) if d not in STILL_IMAGE_INERT_DIMS]
    log_eff = np.array([
        math.log10(max(1e-5, raw_stats[d]["rms"] * math.sqrt(max(0.05, r2_lookup[d]["val_active_frac"]))))
        for d in live_dims
    ])
    log_p99 = np.array([math.log10(max(1e-5, raw_stats[d]["p99"])) for d in live_dims])
    y_r2 = np.clip(np.array([r2_lookup[d]["set3"] for d in live_dims]), 0.002, 0.995)
    logit_y = np.log(y_r2 / (1.0 - y_r2))

    # 1D logistic fit on log_eff (for clean plot curve) + 2D logistic fit on (log_eff, log_p99)
    X1 = np.column_stack([log_eff, np.ones_like(log_eff)])
    w1, _, _, _ = np.linalg.lstsq(X1, logit_y, rcond=None)
    X2 = np.column_stack([log_eff, log_p99, np.ones_like(log_eff)])
    w2, _, _, _ = np.linalg.lstsq(X2, logit_y, rcond=None)
    pred_r2_2d = 1.0 / (1.0 + np.exp(-(X2 @ w2)))

    r_raw = np.array([r2_lookup[d]["set3"] for d in live_dims])
    pearson_r = float(np.corrcoef(log_eff, r_raw)[0, 1])
    ranks_x = np.argsort(np.argsort(log_eff)).astype(float)
    ranks_y = np.argsort(np.argsort(r_raw)).astype(float)
    spearman_rho = float(np.corrcoef(ranks_x, ranks_y)[0, 1])
    fit2_r = float(np.corrcoef(pred_r2_2d, r_raw)[0, 1])

    out_rows = []
    live_cursor = 0
    for d in range(N_DIMS):
        st = raw_stats[d]
        rl = r2_lookup[d]
        if d in STILL_IMAGE_INERT_DIMS:
            leff = -5.0
            exp_r2 = 0.0
            resid = 0.0
            regime = "temporal_inert_in_stills"
        else:
            leff = float(log_eff[live_cursor])
            exp_r2 = float(pred_r2_2d[live_cursor])
            resid = float(rl["set3"] - exp_r2)
            live_cursor += 1
            if st["rms"] < 0.0045 or st["area"] < 0.008:
                regime = "occluded_or_subpixel"
            elif st["y30_ratio"] > 1.32 and rl["set3"] < 0.40:
                regime = "depth_foreshortened"
            elif max_cos[d] >= 0.72 and resid < -0.15:
                regime = "coupled_collinear_basis"
            elif resid < -0.22:
                regime = "stochastic_microtexture_or_expression_masked"
            elif rl["val_active_frac"] < 0.32 and rl["set3"] < 0.35:
                regime = "bauplan_sparse"
            else:
                regime = "well_identified"

        out_rows.append(
            dict(
                dim=d,
                name=DIM_NAMES[d],
                category=DIM_CATEGORY[d],
                val_active_frac=round(rl["val_active_frac"], 3),
                rms_rgb=round(st["rms"], 5),
                peak_p99_rgb=round(st["p99"], 5),
                salient_area_frac=round(st["area"], 4),
                yaw30_to_frontal_ratio=round(st["y30_ratio"], 3),
                max_mesh_collinear_cos=round(float(max_cos[d]), 4),
                collinear_partner=partners[d],
                log10_eff_signal=round(leff, 4),
                set1_r2=round(rl["set1"], 4),
                set2_r2=round(rl["set2"], 4),
                set3_r2=round(rl["set3"], 4),
                expected_r2_from_pixel_snr=round(exp_r2, 4),
                perceptual_efficiency_residual=round(resid, 4),
                limiting_regime=regime,
            )
        )

    os.makedirs(os.path.dirname(os.path.abspath(a.out_csv)), exist_ok=True)
    with open(a.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)

    regime_counts = {}
    for r in out_rows:
        regime_counts[r["limiting_regime"]] = regime_counts.get(r["limiting_regime"], 0) + 1

    corr_stats = dict(
        pearson_r_log_sig_vs_set3=round(pearson_r, 4),
        spearman_rho_sig_vs_set3=round(spearman_rho, 4),
        multivariate_fit_r=round(fit2_r, 4),
        variance_explained_by_pixel_snr=round(fit2_r ** 2, 4),
        logistic_1d_a=float(w1[0]),
        logistic_1d_b=float(w1[1]),
        regime_counts=regime_counts,
    )
    with open(a.out_json, "w") as f:
        json.dump(corr_stats, f, indent=2)

    draw_identifiability_plot(out_rows, corr_stats, a.out_plot)
    print(f"[jacobian] Saved {a.out_csv}, {a.out_json}, and {a.out_plot}")
    print(json.dumps(corr_stats, indent=2))


if __name__ == "__main__":
    main()
