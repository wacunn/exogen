"""Render continuous expression displays, intensity sweeps, or dynamic clips for a fixed EXO-GEN identity.

  # Render neutral + all 10 expressions at subtle (0.35) and apex (1.0) intensity + contact sheet
  python scripts/render_expressions.py --out renders/expr_demo --species saurian --intensities 0.35 1.0 --sheet

  # Render animated dynamic onset-apex-offset GIF/WebP clips for selected expressions
  python scripts/render_expressions.py --out renders/clips --species cephalo --expressions gular trill cant --clip --frames 20
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
from PIL import Image, ImageDraw
from exogen.expressions import EXPRESSION_LABELS, EXPRESSION_NAMES, normalize_expr
from exogen.latent import infer_cats_from_vector, normalize_cats, sample_genome
from exogen.render import AlienRenderer, settings_for

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--vector", default=None, help="Existing .json or .npy genome; if omitted, samples --species/--seed")
ap.add_argument("--species", default="saurian")
ap.add_argument("--seed", default="expr-specimen-01")
ap.add_argument("--expressions", nargs="+", default=EXPRESSION_NAMES, choices=EXPRESSION_NAMES)
ap.add_argument("--intensities", type=float, nargs="+", default=[0.35, 1.0])
ap.add_argument("--quality", default="draft", choices=["realtime", "preview", "draft", "final"])
ap.add_argument("--engine", default=None, choices=["EEVEE", "CYCLES"])
ap.add_argument("--size", type=int, default=None)
ap.add_argument("--samples", type=int, default=None)
ap.add_argument("--device", default="AUTO")
ap.add_argument("--yaw", type=float, default=0.0)
ap.add_argument("--clip", action="store_true", help="also render dynamic .gif onset-apex-offset clips")
ap.add_argument("--frames", type=int, default=20)
ap.add_argument("--fps", type=int, default=20)
ap.add_argument("--sheet", action="store_true", help="write annotated comparison sheet")
a = ap.parse_args()

os.makedirs(a.out, exist_ok=True)
if a.vector:
    if a.vector.endswith(".npy"):
        v = np.load(a.vector).astype(np.float32)
        cats = infer_cats_from_vector(v)
    else:
        raw = json.load(open(a.vector))
        v = np.array(raw["vector"] if isinstance(raw, dict) else raw, dtype=np.float32)
        cats = normalize_cats(raw.get("cats") if isinstance(raw, dict) else None, v)
else:
    v, cats = sample_genome(a.seed, species=a.species)

renderer = AlienRenderer(settings_for(
    a.quality,
    engine=a.engine,
    size=a.size,
    samples=a.samples,
    device=a.device,
))

neutral_path = os.path.join(a.out, "00_neutral.png")
renderer.render(v, neutral_path, yaw_deg=a.yaw, cats=cats, expr=None)

rows_meta = [("neutral", 0.0, "00_neutral.png")]
grid_imgs: dict[tuple[str, float], str] = {}

for idx, ename in enumerate(a.expressions, start=1):
    for w in a.intensities:
        fn = f"{idx:02d}_{ename}_w{int(round(w * 100)):03d}.png"
        full = os.path.join(a.out, fn)
        renderer.render(v, full, yaw_deg=a.yaw, cats=cats, expr=ename, intensity=w)
        rows_meta.append((ename, w, fn))
        grid_imgs[(ename, w)] = full

    if a.clip:
        clip_fn = f"{idx:02d}_{ename}_pulse.gif"
        renderer.render_expression_clip(
            v,
            os.path.join(a.out, clip_fn),
            expr=ename,
            peak=max(a.intensities),
            n_frames=a.frames,
            fps=a.fps,
            yaw_deg=a.yaw,
            cats=cats,
        )

with open(os.path.join(a.out, "manifest.csv"), "w", newline="") as f:
    wr = csv.writer(f)
    wr.writerow(["expression", "label", "intensity", "file", *[f"e_{n}" for n in EXPRESSION_NAMES]])
    for ename, w, fn in rows_meta:
        e_vec = normalize_expr(None if ename == "neutral" else ename, intensity=w)
        lbl = "Neutral" if ename == "neutral" else EXPRESSION_LABELS[ename]
        wr.writerow([ename, lbl, f"{w:.3f}", fn, *[f"{x:.3f}" for x in e_vec]])

with open(os.path.join(a.out, "genome.json"), "w") as f:
    json.dump({"cats": cats, "vector": [round(float(x), 5) for x in v]}, f, indent=2)

if a.sheet:
    tile = 240
    cols = 1 + len(a.expressions)
    rows = len(a.intensities)
    sheet = Image.new("RGB", (cols * tile, rows * tile), (8, 12, 18))
    draw = ImageDraw.Draw(sheet)
    neu_im = Image.open(neutral_path).convert("RGB").resize((tile, tile), Image.LANCZOS)
    for ri, w in enumerate(a.intensities):
        sheet.paste(neu_im, (0, ri * tile))
        draw.text((8, ri * tile + 8), "Neutral (0.00)", fill=(200, 215, 230))
        for ci, ename in enumerate(a.expressions, start=1):
            im = Image.open(grid_imgs[(ename, w)]).convert("RGB").resize((tile, tile), Image.LANCZOS)
            x0, y0 = ci * tile, ri * tile
            sheet.paste(im, (x0, y0))
            draw.text((x0 + 8, y0 + 8), f"{ename} ({w:.2f})", fill=(220, 235, 250))
    sheet.save(os.path.join(a.out, "expression_sheet.jpg"), quality=93)

print(f"wrote {len(rows_meta)} images to {a.out}")
