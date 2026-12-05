"""One-command 'Alienify Yourself' CLI using EXO-GEN's pretrained HybridEncoderV2 (`models/inverse/encoder.pt`).

Extracts a human subject's craniofacial geometry, complexion luminance, head pose, and expression state,
renders both the direct 3D EXO-GEN latent projection ("what the encoder sees") and xenotype-transferred
alien twins, and saves a labeled comparison sheet (plus an optional animated expression `.gif`).

Examples:
  # Default: Direct Readout + spire, horned, saurian, abyss twins + comparison sheet
  python scripts/alienify.py photo.jpg

  # Custom xenotypes + animated expression pulse GIF of the first alien twin
  python scripts/alienify.py photo.jpg --species spire cephalo horned --gif gular --out out/my_alien
"""
from __future__ import annotations

import argparse
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, SCRIPT_DIR)

from PIL import Image

from exogen.expressions import EXPRESSION_NAMES
from exogen.latent import DIM_NAMES, SPECIES_NAMES
from exogen.render import AlienRenderer, RenderSettings
from invert import (
    DEFAULT_ALIENIFY_SPECIES,
    HUMAN_LIKENESS_DIMS,
    _center_square_crop,
    alienify_genome,
    invert_full,
    load,
    save_labeled_sheet,
)


def main():
    default_model = os.path.join(REPO_ROOT, "models", "inverse", "encoder.pt")
    ap = argparse.ArgumentParser(description="Project one or more portraits into EXO-GEN and render alienified twins.")
    ap.add_argument("images", nargs="+", help="one or more input portrait image paths (.jpg, .png, .webp)")
    ap.add_argument("--model", default=default_model, help="path to HybridEncoderV2 checkpoint")
    ap.add_argument(
        "--species",
        nargs="+",
        default=list(DEFAULT_ALIENIFY_SPECIES),
        choices=SPECIES_NAMES,
        help="target alien xenotypes to render",
    )
    ap.add_argument("--out", default="alienified", help="output directory")
    ap.add_argument("--size", type=int, default=384, help="render resolution in pixels")
    ap.add_argument("--samples", type=int, default=28, help="render samples")
    ap.add_argument("--engine", default="CYCLES", choices=["CYCLES", "EEVEE"])
    ap.add_argument("--neutral-pose", action="store_true", help="render frontal pose instead of subject's estimated pose")
    ap.add_argument("--no-crop", action="store_true", help="disable head-and-neck portrait margin trim")
    ap.add_argument(
        "--gif",
        default=None,
        choices=EXPRESSION_NAMES,
        help="optional expression name to render an animated `.gif` pulse on the first target species",
    )
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    model, ck = load(a.model)
    renderer = AlienRenderer(
        RenderSettings(
            engine=a.engine,
            size=a.size,
            samples=a.samples,
            texture_size=1024 if a.engine == "CYCLES" else 512,
            device="AUTO",
            lighting="portrait",
        )
    )

    portrait_framing = not a.no_crop
    rows = []

    for img_path in a.images:
        src = Image.open(img_path).convert("RGB")
        res = invert_full(model, ck, src, portrait_framing=portrait_framing)
        v_h, cats_h, expr_h, pose_h = res["vector"], res["cats"], res["expression"], res["pose_deg"]
        stem = os.path.splitext(os.path.basename(img_path))[0]

        yaw = 0.0 if a.neutral_pose else pose_h["yaw"]
        pitch = 1.0 if a.neutral_pose else pose_h["pitch"]
        roll = 0.0 if a.neutral_pose else pose_h["roll"]

        direct_path = os.path.join(a.out, f"{stem}_direct_readout.png")
        renderer.render(v_h, direct_path, yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll, cats=cats_h, expr=expr_h, lighting="portrait")
        direct_im = Image.open(direct_path).convert("RGB")

        top_traits = sorted(
            [(abs(float(v_h[d])), DIM_NAMES[d], round(float(v_h[d]), 3)) for d in HUMAN_LIKENESS_DIMS],
            reverse=True,
        )[:10]
        expr_tag = res["top_expressions"][0] if res["top_expressions"] else "neutral"
        cropped_in = _center_square_crop(src, portrait_framing=portrait_framing)

        row = [
            (cropped_in, f"Input: {stem}", f"decoded expr: {expr_tag}"),
            (direct_im, "EXO-GEN Direct Readout", f"{cats_h['eye_count']}/{cats_h['eye_type']}, {cats_h['nose_type']}, {cats_h['mouth_type']}"),
        ]

        twins_meta = {}
        for si, sp in enumerate(a.species):
            va, ca, ea = alienify_genome(res, species=sp)
            out_png = os.path.join(a.out, f"{stem}_alien_{sp}.png")
            renderer.render(va, out_png, yaw_deg=yaw, pitch_deg=pitch, roll_deg=roll, cats=ca, expr=ea, lighting="portrait")
            al_im = Image.open(out_png).convert("RGB")
            feat = ca["horn_type"] if ca["horn_type"] != "none" else (ca["tendril_type"] if ca["tendril_type"] != "none" else ca["bust_type"])
            row.append((al_im, f"Alienified: {sp}", f"{ca['eye_count']} eyes, {ca['integument']}, {feat}"))
            twins_meta[sp] = dict(cats=ca, image=os.path.basename(out_png), vector=[round(float(x), 4) for x in va])

            if si == 0 and a.gif:
                gif_path = os.path.join(a.out, f"{stem}_alien_{sp}_{a.gif}.gif")
                renderer.render_expression_clip(va, gif_path, expr=a.gif, peak=0.90, n_frames=18, fps=18, yaw_deg=yaw, pitch_deg=pitch, cats=ca)
                print(f"Saved animated expression clip -> {gif_path}")

        with open(os.path.join(a.out, f"{stem}_alienify.json"), "w") as f:
            json.dump(
                dict(
                    input=img_path,
                    direct_cats=cats_h,
                    decoded_expression=res["expression_dict"],
                    pose_deg=pose_h,
                    top_identity_traits=[{"trait": nm, "value": val} for _, nm, val in top_traits],
                    direct_vector=[round(float(x), 4) for x in v_h],
                    alienified_twins=twins_meta,
                ),
                f,
                indent=2,
            )

        rows.append(row)
        print(f"{stem}: direct={cats_h['eye_count']}/{cats_h['eye_type']} | top traits={[f'{nm}={val:+.2f}' for _, nm, val in top_traits[:4]]}")

    sheet_name = f"{os.path.splitext(os.path.basename(a.images[0]))[0]}_alienified_sheet.jpg" if len(a.images) == 1 else "alienified_sheet.jpg"
    sheet_path = os.path.join(a.out, sheet_name)
    save_labeled_sheet(rows, sheet_path, cell_size=min(340, a.size))
    print(f"Saved comparison sheet -> {sheet_path}")


if __name__ == "__main__":
    main()
