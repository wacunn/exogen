"""Causal Counterfactual Reconstruction & Latent Intervention Pipeline for EXO-GEN.

Given ONLY raw 2D pixels of a face (at an arbitrary oblique 3D pose, illumination, and active expression),
this script tests whether the inverse encoder recovers a true disentangled 3D generative latent `(c_hat, v_hat)`
by performing two classes of forward synthesis from the single inverted representation:

  (a) Matched Reconstruction:
      `Render(v_hat, c_hat, pose=p_hat, expr=e_hat, light=l_hat)` — reproduces the observed image in its
      original viewing angle, illumination, and emotional state.

  (b) Causal `do(...)` Counterfactual Interventions (holding `(v_hat, c_hat)` strictly invariant):
      - `b1` Canonical Frontalization & De-Expression: `do(yaw=0, pitch=1, roll=0, expr=0, light="studio")`
      - `b2` Opposite-Hemisphere 3D Mental Rotation:   `do(yaw=-sign(yaw_in)*28, pitch=2, expr=0)` (~54 deg turn)
      - `b3` Counterfactual Emotion Transfer A:        `do(yaw=0, pitch=1, expr=e_novel_1)`
      - `b4` Joint Novel View + Emotion Transfer B:    `do(yaw=+22 or -22, pitch=2, expr=e_novel_2)`
      - Optional 32-frame 3D turntable + emotion trajectory `.gif` synthesized from the single 2D input image.

Modes:
  1. Arbitrary Raw Images (`--images face1.jpg ...`):
     Runs `(a)` + `(b)` on any image file(s) (synthetic stimuli or real human portraits via `--human-portrait`).

  2. Unseen Ground-Truth Counterfactual Verification (`--verify-unseen N`):
     Generates `N` unseen multi-species identities at oblique poses (`|yaw| in [23, 29]` deg) + active expressions,
     feeds ONLY the single oblique expressive 2D render to the encoder, renders paired Ground-Truth vs. Model
     counterfactuals across `(a, b1, b2, b3, b4)`, and logs quantitative PSNR, foreground RGB Pearson `r`,
     pixel MAE, and 3D silhouette IoU (compared against a non-causal 2D pixel-copy baseline).

Examples:
  # Reconstruct + frontalize + rotate + re-express any raw face image (plus animated 3D turntable GIF)
  python scripts/causal_reconstruct.py --model models/inverse/encoder.pt \
    --images portrait.jpg --human-portrait --turntable-gif --out out_causal/

  # Quantitative unseen counterfactual verification + GitHub showcase plate & turntable GIF
  python scripts/causal_reconstruct.py --model models/inverse/encoder.pt \
    --verify-unseen 12 --showcase-subjects 3 \
    --human-showcase portrait.jpg \
    --showcase-out docs/causal_counterfactual_demo.jpg \
    --turntable-out docs/causal_turntable.gif \
    --metrics-out models/inverse/causal_counterfactual_metrics.json
"""
from __future__ import annotations

import argparse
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

from exogen.expressions import EXPRESSION_LABELS, EXPRESSION_NAMES, N_EXPRESSIONS, normalize_expr
from exogen.latent import (
    CAT_NAMES,
    SPECIES_NAMES,
    indices_to_cats,
    observability_mask,
    sample_genome,
    sample_uncorrelated_genomes,
)
from exogen.render import AlienRenderer, LIGHT_PRESET_NAMES, RenderSettings
from invert import (
    _center_square_crop,
    _load_font,
    alienify_genome,
    invert_full,
    invert_multiview,
    load,
    parse_expr_spec,
    parse_pose_spec,
    refine_inversion_abs,
    render_causal_turntable_gif,
    save_labeled_sheet,
)


# Curated unseen counterfactual test protocol covering all 10 species + uncorrelated faces, oblique poses, lighting, and expressions
BENCHMARK_SPECS = [
    # (species_or_mode, in_yaw, in_pitch, in_roll, in_expr, in_light, cf_expr1, cf_expr2)
    ("spire",        -26.0,  3.5, -3.5, "cant",    "cinematic", "flare",   "gular"),
    ("horned",       +27.0, -3.0,  2.5, "clench",  "portrait",  "trill",   "flare"),
    ("saurian",      -25.0,  4.0,  3.0, "coil",    "studio",    "gular",   "bristle"),
    ("mantid",       +26.0, -2.5, -3.0, "pinback", "neutral",   "flare",   "cant"),
    ("cephalo",      -27.0,  2.0,  2.0, "pallor",  "cinematic", "flush",   "trill"),
    ("grey",         +25.0,  4.5, -2.5, "flare",   "portrait",  "coil",    "clench"),
    ("chitin",       -24.0, -3.5,  3.5, "bristle", "studio",    "gular",   "flush"),
    ("abyss",        +28.0,  2.5, -2.0, "gular",   "cinematic", "pinback", "flare"),
    ("oracle",       -26.0,  3.0, -3.0, "trill",   "neutral",   "clench",  "coil"),
    ("uncorrelated", +25.5, -4.0,  3.0, "flush",   "portrait",  "flare",   "cant"),
    ("troglodyte",   -25.0,  2.5,  2.5, "clench",  "studio",    "gular",   "trill"),
    ("uncorrelated", +26.5,  3.5, -3.5, "coil",    "cinematic", "flare",   "flush"),
]

STUDIO_BG = (0.02, 0.025, 0.03)


def _img_to_float(im: Image.Image, size: int | None = None) -> np.ndarray:
    if size is not None and (im.width != size or im.height != size):
        im = im.resize((size, size), Image.BILINEAR)
    return np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0


def compute_pair_metrics(
    pred_im: Image.Image,
    gt_im: Image.Image,
    bg_rgb: tuple[float, float, float] = STUDIO_BG,
) -> dict[str, float]:
    """Compute PSNR (dB), L1 MAE, full-image & foreground RGB Pearson `r`, and 3D silhouette IoU."""
    sz = gt_im.width
    p = _img_to_float(pred_im, size=sz)
    g = _img_to_float(gt_im, size=sz)

    diff = p - g
    mse = float(np.mean(diff * diff))
    psnr = float(10.0 * math.log10(1.0 / max(mse, 1e-10)))
    mae = float(np.mean(np.abs(diff)))

    # Measure post-AgX tone-mapped background RGB directly from empty top-left & top-right corners
    corners = np.concatenate([g[:8, :8].reshape(-1, 3), g[:8, -8:].reshape(-1, 3)], axis=0)
    bg = np.median(corners, axis=0)[None, None, :]
    fg_p = np.linalg.norm(p - bg, axis=-1) > 0.045
    fg_g = np.linalg.norm(g - bg, axis=-1) > 0.045
    union = fg_p | fg_g
    inter = fg_p & fg_g
    iou = float(inter.sum() / max(1, union.sum()))

    r_all = float(np.corrcoef(p.ravel(), g.ravel())[0, 1]) if np.std(p) > 1e-6 and np.std(g) > 1e-6 else 0.0
    if union.sum() > 32:
        p_fg = p[union].ravel()
        g_fg = g[union].ravel()
        r_fg = float(np.corrcoef(p_fg, g_fg)[0, 1]) if np.std(p_fg) > 1e-6 and np.std(g_fg) > 1e-6 else 0.0
    else:
        r_fg = r_all

    return dict(
        psnr_db=round(psnr, 3),
        mae=round(mae, 4),
        rgb_r=round(r_all, 4),
        fg_rgb_r=round(r_fg, 4),
        silhouette_iou=round(iou, 4),
    )


def run_raw_images_mode(
    model,
    ck: dict,
    renderer: AlienRenderer,
    a: argparse.Namespace,
):
    os.makedirs(a.out, exist_ok=True)
    poses = [parse_pose_spec(s) for s in a.novel_poses]
    exprs = [parse_expr_spec(s, default_intensity=0.88) for s in a.novel_expressions]
    sheet_rows: list[list[tuple[Image.Image, str, str]]] = []
    manifest = []

    if a.multiview and len(a.images) > 1:
        mv_imgs = [Image.open(p).convert("RGB") for p in a.images]
        mv_res = invert_multiview(model, ck, mv_imgs, portrait_framing=a.human_portrait)
        img_jobs = [(a.images[0], mv_imgs[0], mv_res, "multiview_pooled")]
    else:
        img_jobs = [(p, Image.open(p).convert("RGB"), None, os.path.splitext(os.path.basename(p))[0]) for p in a.images]

    for img_path, src_raw, pre_res, stem in img_jobs:
        src_crop = _center_square_crop(src_raw, portrait_framing=a.human_portrait)
        res = pre_res if pre_res is not None else invert_full(model, ck, src_raw, portrait_framing=a.human_portrait)
        if a.refine and not a.human_portrait:
            res = refine_inversion_abs(model, ck, src_raw, res, renderer, steps=a.refine_steps, portrait_framing=a.human_portrait)
        v_hat, c_hat, e_hat = res["vector"], res["cats"], res["expression"]
        p_hat, l_hat = res["pose_deg"], res["lighting"]

        expr_summary = ", ".join(res["top_expressions"][:2]) if res["top_expressions"] else "neutral"
        row: list[tuple[Image.Image, str, str]] = [
            (src_crop, f"Raw Input: {stem}", f"est: {expr_summary} | yaw {p_hat['yaw']:+.0f} deg")
        ]

        # (a) Matched Reconstruction
        fp_match = os.path.join(a.out, f"{stem}_a_matched.png")
        renderer.render(
            v_hat, fp_match,
            yaw_deg=p_hat["yaw"], pitch_deg=p_hat["pitch"], roll_deg=p_hat["roll"],
            cats=c_hat, expr=e_hat, lighting=l_hat, background=STUDIO_BG,
        )
        row.append((
            Image.open(fp_match).convert("RGB"),
            "(a) Matched Recon",
            f"yaw {p_hat['yaw']:+.0f} deg, {expr_summary}, {l_hat}",
        ))

        # (b1) Canonical Face-On Neutral
        fp_front = os.path.join(a.out, f"{stem}_b1_face_on_neutral.png")
        renderer.render(
            v_hat, fp_front,
            yaw_deg=0.0, pitch_deg=1.0, roll_deg=0.0,
            cats=c_hat, expr=np.zeros(N_EXPRESSIONS, dtype=np.float32),
            lighting="studio", background=STUDIO_BG,
        )
        row.append((
            Image.open(fp_front).convert("RGB"),
            "(b1) Face-On Neutral",
            "do(yaw=0 deg, expr=neutral, studio)",
        ))

        # (b2) Novel 3D rotations
        pose_files = []
        for pi, (nyaw, npitch, nroll) in enumerate(poses):
            fp_p = os.path.join(a.out, f"{stem}_b2_pose_{pi}_{int(round(nyaw)):+d}deg.png")
            renderer.render(
                v_hat, fp_p,
                yaw_deg=nyaw, pitch_deg=npitch, roll_deg=nroll,
                cats=c_hat, expr=np.zeros(N_EXPRESSIONS, dtype=np.float32),
                lighting="studio", background=STUDIO_BG,
            )
            pose_files.append(fp_p)
            row.append((
                Image.open(fp_p).convert("RGB"),
                f"(b2) Rotated {nyaw:+.0f} deg",
                f"do(yaw={nyaw:+.0f}, pitch={npitch:+.0f}, neutral)",
            ))

        # (b3+) Novel counterfactual emotions (rendered face-on so morphology + emotion are maximally clear)
        expr_files = {}
        for ename, evec, ew in exprs:
            fp_e = os.path.join(a.out, f"{stem}_b3_expr_{ename}.png")
            renderer.render(
                v_hat, fp_e,
                yaw_deg=0.0, pitch_deg=1.0, roll_deg=0.0,
                cats=c_hat, expr=evec, lighting="studio", background=STUDIO_BG,
            )
            expr_files[ename] = fp_e
            row.append((
                Image.open(fp_e).convert("RGB"),
                f"(b3) {EXPRESSION_LABELS.get(ename, ename.title())}",
                f"do(expr={ename}:{ew:.2f}, yaw=0 deg)",
            ))

        sheet_rows.append(row)

        # Optional Alienified counterfactual row for human portraits
        if a.alienify_species:
            va, ca, ea = alienify_genome(res, species=a.alienify_species, seed_suffix=stem)
            arow: list[tuple[Image.Image, str, str]] = [
                (src_crop, f"Source: {stem}", f"Alienify -> {a.alienify_species}")
            ]
            fp_am = os.path.join(a.out, f"{stem}_alien_{a.alienify_species}_matched.png")
            renderer.render(
                va, fp_am, yaw_deg=p_hat["yaw"], pitch_deg=p_hat["pitch"], roll_deg=p_hat["roll"],
                cats=ca, expr=ea, lighting="portrait", background=STUDIO_BG,
            )
            arow.append((Image.open(fp_am).convert("RGB"), f"Alien ({a.alienify_species}) Matched", f"yaw {p_hat['yaw']:+.0f} deg"))

            fp_af = os.path.join(a.out, f"{stem}_alien_{a.alienify_species}_face_on.png")
            renderer.render(
                va, fp_af, yaw_deg=0.0, pitch_deg=1.0, roll_deg=0.0,
                cats=ca, expr=np.zeros(N_EXPRESSIONS, dtype=np.float32), lighting="studio", background=STUDIO_BG,
            )
            arow.append((Image.open(fp_af).convert("RGB"), "Alien Face-On Neutral", "do(yaw=0 deg, neutral)"))

            for pi, (nyaw, npitch, nroll) in enumerate(poses):
                fp_ap = os.path.join(a.out, f"{stem}_alien_{a.alienify_species}_pose_{pi}.png")
                renderer.render(
                    va, fp_ap, yaw_deg=nyaw, pitch_deg=npitch, roll_deg=nroll,
                    cats=ca, expr=np.zeros(N_EXPRESSIONS, dtype=np.float32), lighting="studio", background=STUDIO_BG,
                )
                arow.append((Image.open(fp_ap).convert("RGB"), f"Alien Rotated {nyaw:+.0f} deg", f"do(yaw={nyaw:+.0f} deg)"))

            for ename, evec, ew in exprs:
                fp_ae = os.path.join(a.out, f"{stem}_alien_{a.alienify_species}_expr_{ename}.png")
                renderer.render(
                    va, fp_ae, yaw_deg=0.0, pitch_deg=1.0, roll_deg=0.0,
                    cats=ca, expr=evec, lighting="studio", background=STUDIO_BG,
                )
                arow.append((Image.open(fp_ae).convert("RGB"), f"Alien {EXPRESSION_LABELS.get(ename, ename)}", f"do(expr={ename}:{ew:.2f})"))
            sheet_rows.append(arow)

        gif_path = None
        if a.turntable_gif:
            gif_path = os.path.join(a.out, f"{stem}_causal_turntable.gif")
            e_pair = (exprs[0][0], exprs[1][0]) if len(exprs) >= 2 else ("flare", "gular")
            render_causal_turntable_gif(
                renderer, v_hat, c_hat, gif_path,
                input_img=src_crop,
                expr_pair=e_pair,
                n_frames=a.gif_frames,
                fps=a.gif_fps,
                input_subtitle=f"est: {expr_summary} | yaw {p_hat['yaw']:+.0f} deg",
            )
            print(f"[{stem}] Saved 3D turntable GIF -> {gif_path}")

        rec = dict(
            image=img_path,
            decoded_cats=c_hat,
            decoded_pose_deg=p_hat,
            decoded_lighting=l_hat,
            decoded_top_expressions=res["top_expressions"],
            outputs=dict(
                matched=fp_match,
                face_on_neutral=fp_front,
                novel_poses=pose_files,
                novel_expressions=expr_files,
                turntable_gif=gif_path,
            ),
        )
        manifest.append(rec)
        print(f"[{stem}] Inverted -> matched + face-on + {len(poses)} poses + {len(exprs)} expressions")

    sheet_out = a.sheet or os.path.join(a.out, "causal_comparison_sheet.jpg")
    save_labeled_sheet(sheet_rows, sheet_out, cell_size=min(320, a.render_size))
    with open(os.path.join(a.out, "causal_manifest.json"), "w") as f:
        json.dump(manifest, f, indent=2)
    print(f"Saved causal sheet -> {sheet_out}")


def _draw_showcase_plate(
    subject_blocks: list[dict],
    human_block: dict | None,
    summary_stats: dict,
    out_path: str,
    cell_size: int = 264,
):
    """Compose a multi-block Ground-Truth vs. Causal Latent Prediction comparison plate."""
    n_cols = 5
    pad = 12
    col_gap = 10
    hdr_h = 42
    banner_h = 66
    block_hdr_h = 30
    block_gap = 16

    w_tot = 2 * pad + n_cols * cell_size + (n_cols - 1) * col_gap
    n_gt_blocks = len(subject_blocks)
    h_gt = n_gt_blocks * (block_hdr_h + 2 * (hdr_h + cell_size) + 18) + max(0, n_gt_blocks - 1) * block_gap
    h_hum = (block_hdr_h + 2 * (hdr_h + cell_size) + 18 + block_gap) if human_block else 0
    h_tot = banner_h + pad + h_gt + h_hum + pad

    canvas = Image.new("RGB", (w_tot, h_tot), (11, 14, 20))
    dr = ImageDraw.Draw(canvas)
    f_h1 = _load_font(19)
    f_h2 = _load_font(13)
    f_blk = _load_font(14)
    f_title = _load_font(13)
    f_sub = _load_font(11)

    # Top title banner
    dr.rectangle([0, 0, w_tot, banner_h], fill=(16, 21, 31))
    dr.line([(0, banner_h), (w_tot, banner_h)], fill=(38, 50, 74), width=1)
    dr.text(
        (pad, 11),
        "EXO-GEN Causal Counterfactual Verification: Raw 2D Pixels -> Latent Genome -> Novel Poses & Emotions",
        fill=(238, 243, 250),
        font=f_h1,
    )
    agg = summary_stats["aggregate"]
    sub_banner = (
        f"Unseen Oblique+Expressive Test (N={summary_stats['n_unseen']}):  "
        f"Active Latent r = {agg['latent_r_mean']:.3f}  |  Bauplan = {agg['cat_acc_mean']*100:.1f}%  |  "
        f"Face-On PSNR = {agg['b1_face_on_neutral']['psnr_db']:.1f} dB (Naive Copy {agg['naive_copy_b1']['psnr_db']:.1f} dB)  |  "
        f"54-deg Opposite Rotation IoU = {agg['b2_opposite_pose']['silhouette_iou']:.3f}"
    )
    dr.text((pad, 39), sub_banner, fill=(142, 166, 196), font=f_h2)

    y_cur = banner_h + pad

    for bi, blk in enumerate(subject_blocks):
        box_h = block_hdr_h + 2 * (hdr_h + cell_size) + 16
        dr.rounded_rectangle(
            [pad - 4, y_cur, w_tot - pad + 4, y_cur + box_h],
            radius=9,
            fill=(16, 21, 30),
            outline=(36, 48, 70),
            width=1,
        )
        dr.text((pad + 6, y_cur + 7), blk["header_left"], fill=(110, 231, 183), font=f_blk)
        hr_w = dr.textbbox((0, 0), blk["header_right"], font=f_h2)[2]
        dr.text((w_tot - pad - 6 - hr_w, y_cur + 8), blk["header_right"], fill=(148, 168, 194), font=f_h2)

        for r_idx, row_cells in enumerate((blk["top_row"], blk["bot_row"])):
            ry = y_cur + block_hdr_h + r_idx * (hdr_h + cell_size + 6)
            for c_idx, cell in enumerate(row_cells):
                cx = pad + c_idx * (cell_size + col_gap)
                im_rsz = cell["img"].convert("RGB").resize((cell_size, cell_size), Image.LANCZOS)
                canvas.paste(im_rsz, (cx, ry + hdr_h))
                border_col = cell.get("border", (42, 55, 78))
                dr.rectangle([cx, ry + hdr_h, cx + cell_size - 1, ry + hdr_h + cell_size - 1], outline=border_col, width=2 if c_idx == 0 and r_idx == 0 else 1)
                dr.text((cx + 3, ry + 3), cell["title"], fill=cell.get("title_color", (234, 240, 248)), font=f_title)
                dr.text((cx + 3, ry + 21), cell["sub"][:42], fill=(140, 158, 182), font=f_sub)

        y_cur += box_h + block_gap

    if human_block is not None:
        box_h = block_hdr_h + 2 * (hdr_h + cell_size) + 16
        dr.rounded_rectangle(
            [pad - 4, y_cur, w_tot - pad + 4, y_cur + box_h],
            radius=9,
            fill=(18, 20, 32),
            outline=(68, 56, 112),
            width=1,
        )
        dr.text((pad + 6, y_cur + 7), human_block["header_left"], fill=(196, 181, 253), font=f_blk)
        hr_w = dr.textbbox((0, 0), human_block["header_right"], font=f_h2)[2]
        dr.text((w_tot - pad - 6 - hr_w, y_cur + 8), human_block["header_right"], fill=(160, 168, 198), font=f_h2)

        for r_idx, row_cells in enumerate((human_block["top_row"], human_block["bot_row"])):
            ry = y_cur + block_hdr_h + r_idx * (hdr_h + cell_size + 6)
            for c_idx, cell in enumerate(row_cells):
                cx = pad + c_idx * (cell_size + col_gap)
                im_rsz = cell["img"].convert("RGB").resize((cell_size, cell_size), Image.LANCZOS)
                canvas.paste(im_rsz, (cx, ry + hdr_h))
                dr.rectangle([cx, ry + hdr_h, cx + cell_size - 1, ry + hdr_h + cell_size - 1], outline=cell.get("border", (58, 52, 92)), width=1)
                dr.text((cx + 3, ry + 3), cell["title"], fill=cell.get("title_color", (236, 240, 248)), font=f_title)
                dr.text((cx + 3, ry + 21), cell["sub"][:42], fill=(148, 158, 186), font=f_sub)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    ext = os.path.splitext(out_path)[1].lower()
    if ext in (".jpg", ".jpeg"):
        canvas.save(out_path, quality=94)
    else:
        canvas.save(out_path)


def run_verify_unseen(
    model,
    ck: dict,
    renderer: AlienRenderer,
    a: argparse.Namespace,
):
    os.makedirs(a.out, exist_ok=True)
    n_eval = int(a.verify_unseen)
    per_subject = []
    showcase_blocks = []

    cond_keys = ["a_matched", "b1_face_on_neutral", "b2_opposite_pose", "b3_novel_expr1", "b4_novel_pose_expr2"]
    cond_accum = {k: [] for k in cond_keys}
    naive_b1_accum = []
    naive_b2_accum = []

    turntable_seed_data = None
    img_ext = ".jpg" if renderer.s.file_format.upper() in ("JPG", "JPEG") else ".png"

    with tempfile.TemporaryDirectory() as td:
        for i in range(n_eval):
            sp_mode, in_yaw, in_pitch, in_roll, in_ename, in_light, cf_e1, cf_e2 = BENCHMARK_SPECS[i % len(BENCHMARK_SPECS)]
            seed_str = f"exogen-causal-holdout-2026-subj-{i:04d}"
            if sp_mode == "uncorrelated":
                uv, uc = sample_uncorrelated_genomes(1, seed=seed_str)
                v_gt, c_gt = uv[0], indices_to_cats(uc[0])
            else:
                v_gt, c_gt = sample_genome(seed_str, species=sp_mode)

            e_in_gt = normalize_expr(in_ename, intensity=0.88)
            opp_yaw = -math.copysign(28.0, in_yaw)
            cf4_yaw = -math.copysign(22.0, in_yaw)
            e_cf1 = normalize_expr(cf_e1, intensity=0.88)
            e_cf2 = normalize_expr(cf_e2, intensity=0.88)
            e_zero = np.zeros(N_EXPRESSIONS, dtype=np.float32)

            # 1. Render the SINGLE raw 2D input image (oblique pose + active expression + varied lighting)
            fp_in = os.path.join(td, f"s{i:02d}_input{img_ext}")
            renderer.render(
                v_gt, fp_in,
                yaw_deg=in_yaw, pitch_deg=in_pitch, roll_deg=in_roll,
                cats=c_gt, expr=e_in_gt, lighting=in_light, background=STUDIO_BG,
            )
            im_in = Image.open(fp_in).convert("RGB")

            # 2. Invert from ONLY that single oblique expressive image (plus optional --refine AbS)
            inv = invert_full(model, ck, im_in, center_crop=False)
            if a.refine:
                inv = refine_inversion_abs(model, ck, im_in, inv, renderer, steps=a.refine_steps, portrait_framing=False)
            v_hat, c_hat, e_hat = inv["vector"], inv["cats"], inv["expression"]
            p_hat, l_hat = inv["pose_deg"], inv["lighting"]

            mask = observability_mask(v_gt, c_gt) > 0.5
            r_lat = float(np.corrcoef(v_gt[mask], v_hat[mask])[0, 1]) if mask.sum() > 4 else 0.0
            cat_hits = sum(int(c_hat[k] == c_gt[k]) for k in CAT_NAMES)
            yaw_err = abs(float(p_hat["yaw"]) - float(in_yaw))
            expr_mae = float(np.mean(np.abs(e_hat - e_in_gt)))

            # 3. Render (a) Matched Reconstruction (using decoded p_hat, e_hat, l_hat)
            fp_pred_a = os.path.join(td, f"s{i:02d}_pred_a{img_ext}")
            renderer.render(
                v_hat, fp_pred_a,
                yaw_deg=p_hat["yaw"], pitch_deg=p_hat["pitch"], roll_deg=p_hat["roll"],
                cats=c_hat, expr=e_hat, lighting=l_hat, background=STUDIO_BG,
            )
            im_pred_a = Image.open(fp_pred_a).convert("RGB")
            m_a = compute_pair_metrics(im_pred_a, im_in, bg_rgb=STUDIO_BG)
            cond_accum["a_matched"].append(m_a)

            # 4. Render Ground-Truth & Model Counterfactuals (b1, b2, b3, b4)
            cf_specs = [
                ("b1_face_on_neutral", 0.0, 1.0, 0.0, e_zero, "(b1) Face-On Neutral", "do(yaw=0 deg, expr=0)"),
                ("b2_opposite_pose", opp_yaw, 2.0, 0.0, e_zero, f"(b2) Opposite {opp_yaw:+.0f} deg", f"do(yaw={opp_yaw:+.0f} deg, expr=0)"),
                ("b3_novel_expr1", 0.0, 1.0, 0.0, e_cf1, f"(b3) {EXPRESSION_LABELS[cf_e1]}", f"do(yaw=0, {cf_e1}:0.88)"),
                ("b4_novel_pose_expr2", cf4_yaw, 2.0, 0.0, e_cf2, f"(b4) {cf4_yaw:+.0f}d + {cf_e2.title()}", f"do(yaw={cf4_yaw:+.0f}, {cf_e2}:0.88)"),
            ]

            cf_imgs_gt = {}
            cf_imgs_pred = {}
            subj_metrics = dict(a_matched=m_a)

            for ckey, cyaw, cpitch, croll, cexpr, _, _ in cf_specs:
                fp_gt_c = os.path.join(td, f"s{i:02d}_gt_{ckey}{img_ext}")
                fp_pr_c = os.path.join(td, f"s{i:02d}_pr_{ckey}{img_ext}")
                renderer.render(
                    v_gt, fp_gt_c, yaw_deg=cyaw, pitch_deg=cpitch, roll_deg=croll,
                    cats=c_gt, expr=cexpr, lighting="studio", background=STUDIO_BG,
                )
                renderer.render(
                    v_hat, fp_pr_c, yaw_deg=cyaw, pitch_deg=cpitch, roll_deg=croll,
                    cats=c_hat, expr=cexpr, lighting="studio", background=STUDIO_BG,
                )
                im_gt_c = Image.open(fp_gt_c).convert("RGB")
                im_pr_c = Image.open(fp_pr_c).convert("RGB")
                mc = compute_pair_metrics(im_pr_c, im_gt_c, bg_rgb=STUDIO_BG)
                cond_accum[ckey].append(mc)
                subj_metrics[ckey] = mc
                cf_imgs_gt[ckey] = im_gt_c
                cf_imgs_pred[ckey] = im_pr_c

            naive_b1 = compute_pair_metrics(im_in, cf_imgs_gt["b1_face_on_neutral"], bg_rgb=STUDIO_BG)
            naive_b2 = compute_pair_metrics(im_in, cf_imgs_gt["b2_opposite_pose"], bg_rgb=STUDIO_BG)
            naive_b1_accum.append(naive_b1)
            naive_b2_accum.append(naive_b2)

            if i == 0:
                turntable_seed_data = dict(
                    v_hat=v_hat.copy(),
                    c_hat=dict(c_hat),
                    v_gt=v_gt.copy(),
                    c_gt=dict(c_gt),
                    im_in=im_in.copy(),
                    in_sub=f"yaw {in_yaw:+.0f} deg, {in_ename}:0.88, {in_light}",
                    expr_pair=(cf_e1, cf_e2),
                )

            per_subject.append(
                dict(
                    subject_id=seed_str,
                    species=sp_mode,
                    input_state=dict(yaw=in_yaw, pitch=in_pitch, roll=in_roll, expr=in_ename, lighting=in_light),
                    decoded_pose=p_hat,
                    latent_r=round(r_lat, 4),
                    cat_hits=cat_hits,
                    yaw_err_deg=round(yaw_err, 2),
                    expr_mae=round(expr_mae, 4),
                    metrics=subj_metrics,
                    naive_copy_b1=naive_b1,
                )
            )
            print(
                f"[Unseen {i+1:02d}/{n_eval} | {sp_mode:12s} | in yaw={in_yaw:+5.1f} {in_ename:7s}] "
                f"lat r={r_lat:.3f} ({cat_hits}/10 cat) | "
                f"Face-On PSNR={subj_metrics['b1_face_on_neutral']['psnr_db']:.1f}dB IoU={subj_metrics['b1_face_on_neutral']['silhouette_iou']:.3f} | "
                f"OppPose PSNR={subj_metrics['b2_opposite_pose']['psnr_db']:.1f}dB IoU={subj_metrics['b2_opposite_pose']['silhouette_iou']:.3f}",
                flush=True,
            )

            if len(showcase_blocks) < a.showcase_subjects:
                pred_top = ", ".join(inv["top_expressions"][:1]) or "neutral"
                top_row = [
                    dict(
                        img=im_in.copy(),
                        title="Raw 2D Input (Only Input)",
                        sub=f"true: yaw {in_yaw:+.0f}d, {in_ename}:0.88, {in_light}",
                        title_color=(56, 189, 248),
                        border=(56, 189, 248),
                    ),
                    dict(
                        img=cf_imgs_gt["b1_face_on_neutral"].copy(),
                        title="GT: Face-On Neutral",
                        sub="true genome @ yaw 0 deg, neutral",
                    ),
                    dict(
                        img=cf_imgs_gt["b2_opposite_pose"].copy(),
                        title=f"GT: Opposite ({opp_yaw:+.0f} deg)",
                        sub=f"true genome rotated {abs(opp_yaw - in_yaw):.0f} deg",
                    ),
                    dict(
                        img=cf_imgs_gt["b3_novel_expr1"].copy(),
                        title=f"GT: {EXPRESSION_LABELS[cf_e1]}",
                        sub=f"true genome @ yaw 0, {cf_e1}:0.88",
                    ),
                    dict(
                        img=cf_imgs_gt["b4_novel_pose_expr2"].copy(),
                        title=f"GT: {cf4_yaw:+.0f}d + {cf_e2.title()}",
                        sub=f"true genome @ yaw {cf4_yaw:+.0f}, {cf_e2}:0.88",
                    ),
                ]
                bot_row = [
                    dict(
                        img=im_pred_a.copy(),
                        title="(a) Matched Recon",
                        sub=f"pred: yaw {p_hat['yaw']:+.0f}d, {pred_top} ({m_a['psnr_db']:.1f}dB)",
                        title_color=(110, 231, 183),
                    ),
                    dict(
                        img=cf_imgs_pred["b1_face_on_neutral"].copy(),
                        title="(b1) Pred: Face-On Neutral",
                        sub=f"PSNR {subj_metrics['b1_face_on_neutral']['psnr_db']:.1f}dB | IoU {subj_metrics['b1_face_on_neutral']['silhouette_iou']:.2f}",
                        title_color=(110, 231, 183),
                    ),
                    dict(
                        img=cf_imgs_pred["b2_opposite_pose"].copy(),
                        title=f"(b2) Pred: Opposite ({opp_yaw:+.0f} deg)",
                        sub=f"PSNR {subj_metrics['b2_opposite_pose']['psnr_db']:.1f}dB | IoU {subj_metrics['b2_opposite_pose']['silhouette_iou']:.2f}",
                        title_color=(110, 231, 183),
                    ),
                    dict(
                        img=cf_imgs_pred["b3_novel_expr1"].copy(),
                        title=f"(b3) Pred: {EXPRESSION_LABELS[cf_e1]}",
                        sub=f"PSNR {subj_metrics['b3_novel_expr1']['psnr_db']:.1f}dB | IoU {subj_metrics['b3_novel_expr1']['silhouette_iou']:.2f}",
                        title_color=(110, 231, 183),
                    ),
                    dict(
                        img=cf_imgs_pred["b4_novel_pose_expr2"].copy(),
                        title=f"(b4) Pred: {cf4_yaw:+.0f}d + {cf_e2.title()}",
                        sub=f"PSNR {subj_metrics['b4_novel_pose_expr2']['psnr_db']:.1f}dB | IoU {subj_metrics['b4_novel_pose_expr2']['silhouette_iou']:.2f}",
                        title_color=(110, 231, 183),
                    ),
                ]
                showcase_blocks.append(
                    dict(
                        header_left=f"Unseen Test #{i+1} ({sp_mode}) — Top: True 3D Counterfactual  |  Bottom: Model Causal Intervention from Top-Left Pixels Only",
                        header_right=f"Latent r = {r_lat:.3f}  |  Bauplan = {cat_hits}/10  |  Pose Err = {yaw_err:.1f} deg  |  Expr MAE = {expr_mae:.3f}",
                        top_row=top_row,
                        bot_row=bot_row,
                    )
                )

        # Optional OOD Real-Human Portrait block at bottom of showcase plate
        human_block = None
        if a.human_showcase and os.path.exists(a.human_showcase):
            im_h_raw = Image.open(a.human_showcase).convert("RGB")
            im_h_crop = _center_square_crop(im_h_raw, portrait_framing=True)
            inv_h = invert_full(model, ck, im_h_raw, portrait_framing=True)
            vh, ch, eh, ph = inv_h["vector"], inv_h["cats"], inv_h["expression"], inv_h["pose_deg"]
            va, ca, ea = alienify_genome(inv_h, species="spire", seed_suffix="causal_showcase_human")

            def _r(vec, cats, yaw, pitch, roll, expr, light, tag):
                fp = os.path.join(td, f"hum_{tag}{img_ext}")
                renderer.render(vec, fp, yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll, cats=cats, expr=expr, lighting=light, background=STUDIO_BG)
                return Image.open(fp).convert("RGB")

            e_zero = np.zeros(N_EXPRESSIONS, dtype=np.float32)
            e_flare = normalize_expr("flare", intensity=0.88)
            e_gular = normalize_expr("gular", intensity=0.88)

            h_top = [
                dict(img=im_h_crop, title="OOD Real Human Input", sub=f"est yaw {ph['yaw']:+.0f}d, {', '.join(inv_h['top_expressions'][:1]) or 'neutral'}", title_color=(196, 181, 253), border=(167, 139, 250)),
                dict(img=_r(vh, ch, ph["yaw"], ph["pitch"], ph["roll"], eh, "portrait", "m"), title="(a) Matched Recon", sub=f"{ch['eye_count']}/{ch['eye_type']}, {ch['nose_type']}, {ch['mouth_type']}"),
                dict(img=_r(vh, ch, 0.0, 1.0, 0.0, e_zero, "studio", "f"), title="(b1) Face-On Neutral", sub="do(yaw=0 deg, expr=0)"),
                dict(img=_r(vh, ch, +28.0, 2.0, 0.0, e_zero, "studio", "r28"), title="(b2) Rotated +28 deg", sub="do(yaw=+28 deg, neutral)"),
                dict(img=_r(vh, ch, 0.0, 1.0, 0.0, e_flare, "studio", "fl"), title="(b3) Coronal Flare", sub="do(yaw=0 deg, flare:0.88)"),
            ]
            h_bot = [
                dict(img=_r(va, ca, ph["yaw"], ph["pitch"], ph["roll"], ea, "portrait", "am"), title="Spire Twin (Matched)", sub="preserves personal bone/orbital vector", title_color=(196, 181, 253)),
                dict(img=_r(va, ca, 0.0, 1.0, 0.0, e_zero, "studio", "af"), title="Twin: Face-On Neutral", sub="do(yaw=0 deg, expr=0)", title_color=(196, 181, 253)),
                dict(img=_r(va, ca, -28.0, 2.0, 0.0, e_zero, "studio", "al28"), title="Twin: Rotated -28 deg", sub="do(yaw=-28 deg, neutral)", title_color=(196, 181, 253)),
                dict(img=_r(va, ca, +28.0, 2.0, 0.0, e_zero, "studio", "ar28"), title="Twin: Rotated +28 deg", sub="do(yaw=+28 deg, neutral)", title_color=(196, 181, 253)),
                dict(img=_r(va, ca, -18.0, 2.0, 0.0, e_gular, "studio", "ag"), title="Twin: -18d + Gular", sub="do(yaw=-18 deg, gular:0.88)", title_color=(196, 181, 253)),
            ]
            human_block = dict(
                header_left="Out-of-Distribution Real Human Portrait — Direct Latent Manipulation (Top) & Causal Spire Xenotype Twin (Bottom)",
                header_right=f"Zero human training images  |  Bauplan: {ch['eye_count']} {ch['eye_type']} eyes, {ch['integument']} skin",
                top_row=h_top,
                bot_row=h_bot,
            )

    def _avg_dict(lst: list[dict[str, float]]) -> dict[str, float]:
        keys = lst[0].keys()
        return {k: round(float(np.mean([d[k] for d in lst])), 4) for k in keys}

    aggregate = dict(
        latent_r_mean=round(float(np.mean([s["latent_r"] for s in per_subject])), 4),
        latent_r2_mean=round(float(np.mean([s["latent_r"] ** 2 for s in per_subject])), 4),
        cat_acc_mean=round(float(np.mean([s["cat_hits"] / 10.0 for s in per_subject])), 4),
        yaw_mae_deg=round(float(np.mean([s["yaw_err_deg"] for s in per_subject])), 3),
        expr_mae_mean=round(float(np.mean([s["expr_mae"] for s in per_subject])), 4),
        naive_copy_b1=_avg_dict(naive_b1_accum),
        naive_copy_b2=_avg_dict(naive_b2_accum),
    )
    for k in cond_keys:
        aggregate[k] = _avg_dict(cond_accum[k])

    summary = dict(
        model_path=a.model,
        model_kind=ck.get("kind"),
        n_unseen=n_eval,
        render_engine=a.engine,
        render_size=a.render_size,
        aggregate=aggregate,
        subjects=per_subject,
    )

    metrics_path = a.metrics_out or os.path.join(a.out, "causal_counterfactual_metrics.json")
    os.makedirs(os.path.dirname(os.path.abspath(metrics_path)), exist_ok=True)
    with open(metrics_path, "w") as f:
        json.dump(summary, f, indent=2)
    print(f"Saved quantitative counterfactual benchmark -> {metrics_path}")

    if a.showcase_out and showcase_blocks:
        _draw_showcase_plate(showcase_blocks, human_block, summary, a.showcase_out, cell_size=min(272, a.render_size))
        print(f"Saved causal counterfactual showcase plate -> {a.showcase_out}")

    if a.turntable_out and turntable_seed_data is not None:
        render_causal_turntable_gif(
            renderer,
            turntable_seed_data["v_hat"],
            turntable_seed_data["c_hat"],
            a.turntable_out,
            input_img=turntable_seed_data["im_in"],
            gt_genome=(turntable_seed_data["v_gt"], turntable_seed_data["c_gt"]),
            expr_pair=turntable_seed_data["expr_pair"],
            n_frames=a.gif_frames,
            fps=a.gif_fps,
            input_subtitle=turntable_seed_data["in_sub"],
        )
        print(f"Saved ground-truth verified 3D turntable GIF -> {a.turntable_out}")


def main():
    ap = argparse.ArgumentParser(description="Causal Counterfactual Latent Reconstruction & Manipulation for EXO-GEN")
    ap.add_argument("--model", default="models/inverse/encoder.pt")
    ap.add_argument("--images", nargs="*", default=None, help="raw input face image(s) to invert and manipulate causally")
    ap.add_argument("--human-portrait", action="store_true", help="apply bust framing crop for real human portraits")
    ap.add_argument("--alienify-species", default=None, choices=SPECIES_NAMES, help="optional xenotype twin row in --images mode")
    ap.add_argument("--novel-poses", nargs="*", default=["-28,2", "+28,2"], help="target 3D rotations 'yaw,pitch[,roll]'")
    ap.add_argument("--novel-expressions", nargs="*", default=["flare", "gular", "cant", "clench"], help="target expressions 'name[:intensity]'")
    ap.add_argument("--turntable-gif", action="store_true", help="render animated 3D turntable + emotion GIF per input image")
    ap.add_argument("--multiview", action="store_true", help="fuse multiple `--images` of the same subject via Bayesian precision pooling")
    ap.add_argument("--refine", action="store_true", help="run recurrent test-time Analysis-by-Synthesis refinement")
    ap.add_argument("--refine-steps", type=int, default=22, help="max forward renders per subject when --refine is set")
    ap.add_argument("--sheet", default=None, help="output comparison sheet path for --images mode")
    ap.add_argument("--out", default="out_causal")

    # Unseen counterfactual verification flags
    ap.add_argument("--verify-unseen", type=int, default=0, help="run ground-truth counterfactual verification on N unseen oblique+expressive faces")
    ap.add_argument("--showcase-subjects", type=int, default=3, help="number of unseen GT-vs-Pred pairs to display on showcase plate")
    ap.add_argument("--human-showcase", default=None, help="optional real human portrait to include at bottom of showcase plate")
    ap.add_argument("--showcase-out", default=None, help="path to save publication showcase plate (.jpg/.png)")
    ap.add_argument("--turntable-out", default=None, help="path to save verified 3-panel (Input | Causal Pred | True 3D) turntable .gif")
    ap.add_argument("--metrics-out", default=None, help="path to save counterfactual quantitative JSON report")

    # Render & device settings
    ap.add_argument("--render-size", type=int, default=320)
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--texture-size", type=int, default=1024)
    ap.add_argument("--engine", default="CYCLES", choices=["CYCLES", "EEVEE"])
    ap.add_argument("--device", default="AUTO", help="Blender device: AUTO, CPU, METAL, CUDA")
    ap.add_argument("--texture-backend", default="auto", choices=["auto", "gpu", "numpy"])
    ap.add_argument("--encoder-device", default="auto", choices=["auto", "cpu"], help="PyTorch inference device ('cpu' avoids GPU contention during training)")
    ap.add_argument("--gif-frames", type=int, default=32)
    ap.add_argument("--gif-fps", type=int, default=16)
    a = ap.parse_args()

    if not a.images and a.verify_unseen <= 0:
        ap.error("Provide either `--images <path ...>` or `--verify-unseen <N>`.")

    enc_dev = torch.device("cpu") if a.encoder_device == "cpu" else None
    model, ck = load(a.model, dev=enc_dev)

    img_fmt = "JPEG" if a.verify_unseen > 0 and a.engine == "EEVEE" else "PNG"
    renderer = AlienRenderer(
        RenderSettings(
            size=a.render_size,
            samples=a.samples,
            texture_size=a.texture_size,
            engine=a.engine,
            device=a.device,
            texture_backend=a.texture_backend,
            lighting="studio",
            background=STUDIO_BG,
            file_format=img_fmt,
        )
    )

    if a.verify_unseen > 0:
        run_verify_unseen(model, ck, renderer, a)
    if a.images:
        run_raw_images_mode(model, ck, renderer, a)


if __name__ == "__main__":
    main()
