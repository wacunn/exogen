"""Invert any face or stimulus image -> EXO-GEN genome, expression state, uncertainty, and optional 'Alienify' twins.

Supports:
  - `HybridEncoderV2` (`kind="hybrid_v2"`): 10 bauplan posteriors + 120 continuous means & uncertainties
    + 10 continuous ethological expression states (`[0, 1]^10`) + 3D head pose & illumination estimates.
  - `HybridEncoder` (`kind="hybrid_v1"`) and legacy v0.2 `Encoder` checkpoints.
  - `--alienify [SPECIES ...]`: Xenotype identity transfer preserving the subject's extracted individuating
    craniofacial geometry (`INDIVIDUAL_DIMS` + `Eigen-Identity 1..9`), relative complexion luminance, head pose,
    and decoded expression state while projecting species/bauplan traits onto target alien xenotypes.

Examples:
  # Direct inversion + (a) matched 3D re-render + (b) causal frontalization, novel rotations, and novel emotions
  python scripts/invert.py --model models/inverse/encoder.pt --images face.jpg --rerender \
    --frontalize --novel-poses=-28,+2 +28,+2 --novel-expressions flare gular cant \
    --sheet out_inv/causal_sheet.jpg --out out_inv/

  # Inspect what the encoder sees on a human portrait AND generate alienified twins + comparison sheet
  python scripts/invert.py --model models/inverse/encoder.pt --images portrait.png --human-portrait --rerender \
    --frontalize --alienify spire horned saurian abyss --sheet out_inv/alienify_sheet.jpg --out out_inv/
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, SCRIPT_DIR)

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from exogen.expressions import EXPRESSION_LABELS, EXPRESSION_NAMES, N_EXPRESSIONS, normalize_expr
from exogen.latent import (
    CAT_NAMES,
    CAT_OPTIONS,
    DIM_NAMES,
    INDIVIDUAL_DIMS,
    SPECIES_NAMES,
    _sync_vector_with_cats,
    infer_cats_from_vector,
    sample_genome,
)
from exogen.render import LIGHT_PRESET_NAMES
from train_inverse import Encoder, HybridEncoder, HybridEncoderV2, HybridEncoderV2Foveal, device

DEFAULT_ALIENIFY_SPECIES = ["spire", "horned", "saurian", "abyss"]

# Extended personal likeness indices: INDIVIDUAL_DIMS + primary eye size (15), brow overhang (24), jaw width (45)
HUMAN_LIKENESS_DIMS = sorted(set(INDIVIDUAL_DIMS) | {24, 45})


def load(model_path: str, dev: torch.device | None = None):
    dev = dev or device()
    ck = torch.load(model_path, map_location="cpu", weights_only=False)
    kind = ck.get("kind")
    if kind == "hybrid_v2_foveal":
        m = HybridEncoderV2Foveal(
            arch=ck.get("arch", "base"),
            cat_sizes=ck.get("cat_sizes", [len(CAT_OPTIONS[c]) for c in CAT_NAMES]),
            n_expr=ck.get("n_expr", N_EXPRESSIONS),
        )
        sd = {k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in ck["state"].items()}
        m.load_state_dict(sd)
    elif kind == "hybrid_v2":
        m = HybridEncoderV2(
            arch=ck.get("arch", "base"),
            cat_sizes=ck.get("cat_sizes", [len(CAT_OPTIONS[c]) for c in CAT_NAMES]),
            n_expr=ck.get("n_expr", N_EXPRESSIONS),
        )
        sd = {k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in ck["state"].items()}
        m.load_state_dict(sd)
    elif kind == "hybrid_v1":
        m = HybridEncoder(arch=ck.get("arch", "base"), cat_sizes=ck["cat_sizes"])
        m.load_state_dict(ck["state"])
    else:
        m = Encoder()
        m(torch.zeros(1, 3, ck["size"], ck["size"]))
        m.load_state_dict(ck["state"])
    m.to(dev).eval()
    ck["_device"] = dev
    return m, ck


def _center_square_crop(img: Image.Image, portrait_framing: bool = False) -> Image.Image:
    """Center-crop non-square portraits (and optionally trim wide shoulder margins to match EXO-GEN bust framing)."""
    w, h = img.size
    if w != h:
        side = min(w, h)
        left = (w - side) // 2
        top = int((h - side) * 0.35) if h > w else 0
        img = img.crop((left, top, left + side, top + side))
    if portrait_framing:
        s = img.size[0]
        # Trim outer 5% sides and bottom 9% torso/t-shirt margin so head & neck match EXO-GEN's 36-deg bust frustum
        c_side = int(round(s * 0.90))
        x0 = (s - c_side) // 2
        y0 = int(round(s * 0.01))
        img = img.crop((x0, y0, x0 + c_side, min(s, y0 + c_side)))
    return img


def _unpack_v2_dict(out: dict) -> dict:
    vec = np.clip(out["mu"][0].cpu().numpy(), -1.0, 1.0).astype(np.float32)
    sigma = torch.exp(0.5 * out["logvar"][0]).cpu().numpy().astype(np.float32)
    expr = np.clip(out["expr"][0].cpu().numpy(), 0.0, 1.0).astype(np.float32)
    pose_n = out["pose_norm"][0].cpu().numpy()
    pose_deg = dict(
        yaw=round(float(np.clip(pose_n[0] * 30.0, -45.0, 45.0)), 2),
        pitch=round(float(np.clip(pose_n[1] * 15.0, -25.0, 25.0)), 2),
        roll=round(float(np.clip(pose_n[2] * 10.0, -20.0, 20.0)), 2),
    )
    l_probs = torch.softmax(out["light_logits"][0], dim=-1).cpu().numpy()
    lighting = LIGHT_PRESET_NAMES[int(l_probs.argmax())]

    cats, cat_probs = {}, {}
    for ci, cid in enumerate(CAT_NAMES):
        probs = torch.softmax(out["cat_logits"][ci][0], dim=-1).cpu().numpy()
        opts = CAT_OPTIONS[cid]
        cats[cid] = opts[int(probs.argmax())]
        cat_probs[cid] = {opts[j]: round(float(probs[j]), 4) for j in range(len(opts))}

    expr_dict = {EXPRESSION_NAMES[i]: round(float(expr[i]), 4) for i in range(N_EXPRESSIONS)}
    top_expr = [
        f"{EXPRESSION_NAMES[i]}:{expr[i]:.2f}"
        for i in np.argsort(-expr)
        if expr[i] >= 0.12
    ][:3]
    return dict(
        vector=vec,
        uncertainty=sigma,
        cats=cats,
        cat_probs=cat_probs,
        expression=expr,
        expression_dict=expr_dict,
        top_expressions=top_expr,
        pose_deg=pose_deg,
        lighting=lighting,
    )


def invert_full(
    model,
    ck,
    img: Image.Image,
    center_crop: bool = True,
    portrait_framing: bool = False,
) -> dict:
    dev = ck.get("_device", torch.device("cpu"))
    src = _center_square_crop(img.convert("RGB"), portrait_framing=portrait_framing) if center_crop else img.convert("RGB")
    sz = ck["size"]
    im = src.resize((sz, sz), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(im).transpose(2, 0, 1).copy()).float()[None].to(dev) / 255.0
    kind = ck.get("kind")

    with torch.no_grad():
        if kind in ("hybrid_v2", "hybrid_v2_foveal"):
            out = model.forward_dict(x)
            return _unpack_v2_dict(out)

        if kind == "hybrid_v1":
            mu, lv, cat_logits = model(x)
            vec = np.clip(mu[0].cpu().numpy(), -1.0, 1.0).astype(np.float32)
            sigma = torch.exp(0.5 * lv[0]).cpu().numpy().astype(np.float32)
            cats, cat_probs = {}, {}
            for ci, cid in enumerate(CAT_NAMES):
                probs = torch.softmax(cat_logits[ci][0], dim=-1).cpu().numpy()
                opts = CAT_OPTIONS[cid]
                cats[cid] = opts[int(probs.argmax())]
                cat_probs[cid] = {opts[j]: round(float(probs[j]), 4) for j in range(len(opts))}
            return dict(
                vector=vec,
                uncertainty=sigma,
                cats=cats,
                cat_probs=cat_probs,
                expression=np.zeros(N_EXPRESSIONS, dtype=np.float32),
                expression_dict={k: 0.0 for k in EXPRESSION_NAMES},
                top_expressions=[],
                pose_deg=dict(yaw=0.0, pitch=1.0, roll=0.0),
                lighting="studio",
            )

        y = model(x)[0].cpu().numpy()
        vec = np.clip(y * ck["sd"] + ck["mu"], -1.0, 1.0).astype(np.float32)
        return dict(
            vector=vec,
            uncertainty=None,
            cats=infer_cats_from_vector(vec),
            cat_probs=None,
            expression=np.zeros(N_EXPRESSIONS, dtype=np.float32),
            expression_dict={k: 0.0 for k in EXPRESSION_NAMES},
            top_expressions=[],
            pose_deg=dict(yaw=0.0, pitch=1.0, roll=0.0),
            lighting="studio",
        )


def invert(model, ck, img: Image.Image) -> np.ndarray:
    """Backward-compatible helper returning the 120-D numpy vector."""
    return invert_full(model, ck, img)["vector"]


def alienify_genome(
    inv_result: dict,
    species: str = "spire",
    likeness_gain: float = 1.12,
    complexion_blend: float = 0.55,
    seed_suffix: str = "",
) -> tuple[np.ndarray, dict[str, str], np.ndarray]:
    """Project an inverted subject's individuating facial geometry & expression onto a target alien xenotype.

    Preserves personal craniofacial proportions (`HUMAN_LIKENESS_DIMS`, including inter-orbital spacing,
    canthal tilt, brow ridge, nose bridge/length/flare, cheekbone prominence/height, lip fullness, jaw/chin
    proportions, dermal age, and Eigen-Identity 1..9) plus decoded expression `e` while adopting `species`'s
    non-human bauplan and chromatic/appendage signature.
    """
    if species not in SPECIES_NAMES:
        raise ValueError(f"Unknown species {species!r}; choose from {SPECIES_NAMES}")

    v_src = np.asarray(inv_result["vector"], dtype=np.float32)
    expr_src = np.asarray(inv_result.get("expression", np.zeros(N_EXPRESSIONS)), dtype=np.float32)

    # Stable species template seed: if `seed_suffix` is explicitly supplied (e.g., tracking the same
    # subject across frames or training epochs), anchor strictly to `seed_suffix`; otherwise use coarse
    # macro-cranial signs rather than raw IEEE-754 float bits so 1e-4 jitter never scrambles appendages.
    if seed_suffix:
        anchor_key = f"{species}|{seed_suffix}"
    else:
        coarse = "".join("+" if float(v_src[d]) >= 0.0 else "-" for d in (0, 3, 16, 45, 51))
        anchor_key = f"{species}|{coarse}"
    sig = hashlib.sha256(anchor_key.encode()).hexdigest()[:12]
    v_sp, cats_sp = sample_genome(f"alienify-{sig}", species=species, spread=0.36)

    # Retain facial homology where helpful so personal nasal/oral traits remain recognizable on the alien twin
    src_cats = inv_result.get("cats", {})
    if species in ("spire", "horned") and cats_sp["nose_type"] == "none":
        cats_sp["nose_type"] = "bridged" if src_cats.get("nose_type") == "bridged" else "slits"
    if species in ("spire", "horned", "saurian"):
        if src_cats.get("mouth_type") == "lipped":
            cats_sp["mouth_type"] = "lipped"
        elif cats_sp["mouth_type"] == "none":
            cats_sp["mouth_type"] = "slit"
    elif species == "abyss" and cats_sp["mouth_type"] == "none":
        cats_sp["mouth_type"] = "orifice"
    if species == "abyss" and cats_sp["eye_count"] == "none":
        cats_sp["eye_count"] = "pair"

    v_out = v_sp.copy()
    idx = np.array(HUMAN_LIKENESS_DIMS, dtype=np.int64)
    # Preserve personal craniofacial bone, orbital, nasal, labial, jaw, and Eigen-Identity proportions
    v_out[idx] = np.clip(v_src[idx] * likeness_gain, -1.0, 1.0)
    # Moderate micro-dermal furrow/scar relief and high-order horizontal harmonic so beard stubble stays smooth
    for d_derm in (77, 81, 83, 115):
        v_out[d_derm] = np.clip(0.65 * v_sp[d_derm] + 0.35 * v_src[d_derm], -1.0, 1.0)

    # Carry over a fraction of the subject's decoded skin luminance (92) and melanin/albinism (104) onto the alien hue
    for c_dim in (92, 104):
        v_out[c_dim] = np.clip(
            (1.0 - complexion_blend) * v_sp[c_dim] + complexion_blend * v_src[c_dim],
            -1.0,
            1.0,
        )

    # Re-harmonize appendage/integument/biolum gates with the target alien bauplan
    rng = np.random.default_rng(int(sig[:8], 16))
    v_out = _sync_vector_with_cats(v_out, cats_sp, rng)
    return v_out.astype(np.float32), cats_sp, expr_src


def _load_font(size: int):
    for fp in (
        "/System/Library/Fonts/Supplemental/Helvetica.ttc",
        "/System/Library/Fonts/SFNS.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
    ):
        if os.path.exists(fp):
            try:
                return ImageFont.truetype(fp, size)
            except Exception:
                pass
    return ImageFont.load_default()


def save_labeled_sheet(rows: list[list[tuple[Image.Image, str, str]]], out_path: str, cell_size: int = 320):
    """Render a clean labeled comparison sheet `[(img, title, subtitle), ...]` per subject row."""
    if not rows:
        return
    n_rows = len(rows)
    n_cols = max(len(r) for r in rows)
    header_h = 46
    pad = 10
    w_tot = pad + n_cols * (cell_size + pad)
    h_tot = pad + n_rows * (cell_size + header_h + pad)
    canvas = Image.new("RGB", (w_tot, h_tot), (14, 16, 20))
    draw = ImageDraw.Draw(canvas)
    f_title = _load_font(15)
    f_sub = _load_font(12)

    for ri, row in enumerate(rows):
        y0 = pad + ri * (cell_size + header_h + pad)
        for ci, (im, title, subtitle) in enumerate(row):
            x0 = pad + ci * (cell_size + pad)
            thumb = _center_square_crop(im.convert("RGB")).resize((cell_size, cell_size), Image.LANCZOS)
            canvas.paste(thumb, (x0, y0 + header_h))
            draw.text((x0 + 4, y0 + 4), title, fill=(235, 240, 246), font=f_title)
            if subtitle:
                draw.text((x0 + 4, y0 + 24), subtitle[:46], fill=(150, 165, 182), font=f_sub)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    ext = os.path.splitext(out_path)[1].lower()
    if ext in (".jpg", ".jpeg"):
        canvas.save(out_path, quality=94)
    else:
        canvas.save(out_path)


def parse_pose_spec(spec: str) -> tuple[float, float, float]:
    """Parse `'yaw'`, `'yaw,pitch'`, or `'yaw,pitch,roll'` (degrees) into `(yaw, pitch, roll)`."""
    parts = [float(x.strip()) for x in spec.split(",") if x.strip()]
    if len(parts) == 1:
        return (parts[0], 1.0, 0.0)
    if len(parts) == 2:
        return (parts[0], parts[1], 0.0)
    if len(parts) == 3:
        return (parts[0], parts[1], parts[2])
    raise ValueError(f"Invalid pose spec {spec!r}; expected 'yaw', 'yaw,pitch', or 'yaw,pitch,roll'")


def parse_expr_spec(spec: str, default_intensity: float = 0.85) -> tuple[str, np.ndarray, float]:
    """Parse `'flare'`, `'gular:0.9'`, or `'neutral'` into `(label, expr_vec_10d, intensity)`."""
    s = spec.strip().lower()
    if ":" in s:
        name, w_str = s.split(":", 1)
        w = float(np.clip(float(w_str), 0.0, 1.0))
    else:
        name, w = s, float(default_intensity)
    if name in ("neutral", "none"):
        return ("neutral", np.zeros(N_EXPRESSIONS, dtype=np.float32), 0.0)
    vec = normalize_expr(name, intensity=w)
    return (name, vec, w)


def render_causal_turntable_gif(
    renderer,
    v: np.ndarray,
    cats: dict[str, str],
    out_path: str,
    input_img: Image.Image | None = None,
    gt_genome: tuple[np.ndarray, dict[str, str]] | None = None,
    expr_pair: tuple[str, str] = ("flare", "gular"),
    yaw_amp: float = 28.0,
    n_frames: int = 32,
    fps: int = 16,
    lighting: str = "studio",
    background: tuple[float, float, float] = (0.02, 0.025, 0.03),
    input_subtitle: str = "Single static 2D input",
) -> str:
    """Synthesize a seamless 3D turntable + counterfactual expression `.gif` from a decoded genome."""
    import math
    import tempfile

    sz = renderer.s.size
    header_h = 44
    pad = 8
    f_title = _load_font(14)
    f_sub = _load_font(11)

    in_thumb = None
    if input_img is not None:
        in_thumb = _center_square_crop(input_img.convert("RGB")).resize((sz, sz), Image.LANCZOS)

    e1_vec = normalize_expr(expr_pair[0], intensity=1.0)
    e2_vec = normalize_expr(expr_pair[1], intensity=1.0)
    img_ext = ".jpg" if renderer.s.file_format.upper() in ("JPG", "JPEG") else ".png"

    frames_pil: list[Image.Image] = []
    with tempfile.TemporaryDirectory() as td:
        for fi in range(n_frames):
            u = fi / float(n_frames)
            theta = 2.0 * math.pi * u
            yaw = yaw_amp * math.sin(theta)
            pitch = 1.0 + 4.5 * math.sin(2.0 * theta)

            if 0.20 <= u <= 0.56:
                w = 0.88 * (math.sin(math.pi * (u - 0.20) / 0.36) ** 2)
                e_cur = e1_vec * float(w)
                e_lbl = f"{expr_pair[0]}:{w:.2f}" if w >= 0.08 else "neutral"
            elif 0.60 <= u <= 0.94:
                w = 0.88 * (math.sin(math.pi * (u - 0.60) / 0.34) ** 2)
                e_cur = e2_vec * float(w)
                e_lbl = f"{expr_pair[1]}:{w:.2f}" if w >= 0.08 else "neutral"
            else:
                e_cur = np.zeros(N_EXPRESSIONS, dtype=np.float32)
                e_lbl = "neutral"

            fp_pred = os.path.join(td, f"pred_{fi:04d}{img_ext}")
            renderer.render(
                v, fp_pred, yaw_deg=yaw, pitch_deg=pitch, roll_deg=0.0,
                cats=cats, expr=e_cur, lighting=lighting, background=background,
            )
            im_pred = Image.open(fp_pred).convert("RGB")

            panels: list[tuple[Image.Image, str, str]] = []
            if in_thumb is not None:
                panels.append((in_thumb, "Raw 2D Input (Fixed)", input_subtitle))
            panels.append((
                im_pred,
                "Causal Latent Intervention",
                f"do(yaw={yaw:+.0f} deg, expr={e_lbl})",
            ))

            if gt_genome is not None:
                v_gt, c_gt = gt_genome
                fp_gt = os.path.join(td, f"gt_{fi:04d}{img_ext}")
                renderer.render(
                    v_gt, fp_gt, yaw_deg=yaw, pitch_deg=pitch, roll_deg=0.0,
                    cats=c_gt, expr=e_cur, lighting=lighting, background=background,
                )
                im_gt = Image.open(fp_gt).convert("RGB")
                panels.append((
                    im_gt,
                    "True 3D Identity (Unseen)",
                    f"true @ yaw={yaw:+.0f} deg, {e_lbl}",
                ))

            n_p = len(panels)
            w_tot = pad + n_p * (sz + pad)
            h_tot = header_h + sz + 2 * pad
            canvas = Image.new("RGB", (w_tot, h_tot), (13, 16, 22))
            dr = ImageDraw.Draw(canvas)
            for pi, (pim, ptitle, psub) in enumerate(panels):
                x0 = pad + pi * (sz + pad)
                canvas.paste(pim, (x0, header_h + pad))
                dr.text((x0 + 4, 6), ptitle, fill=(236, 241, 248), font=f_title)
                dr.text((x0 + 4, 25), psub[:44], fill=(138, 158, 182), font=f_sub)
            frames_pil.append(canvas)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    dur_ms = max(25, int(round(1000.0 / max(1, fps))))
    ext_out = os.path.splitext(out_path)[1].lower()
    if ext_out == ".webp":
        frames_pil[0].save(out_path, save_all=True, append_images=frames_pil[1:], duration=dur_ms, loop=0, quality=90)
    else:
        # Build a shared 256-color palette sampled across frames (neutral + expressive) to prevent hue banding
        sample_idxs = sorted({0, n_frames // 3, (2 * n_frames) // 3})
        strip = Image.new("RGB", (frames_pil[0].width, frames_pil[0].height * len(sample_idxs)))
        for si, fidx in enumerate(sample_idxs):
            strip.paste(frames_pil[fidx], (0, si * frames_pil[0].height))
        pal = strip.quantize(colors=256, method=Image.Quantize.MEDIANCUT)
        q_frames = [im.quantize(palette=pal, dither=Image.Dither.FLOYDSTEINBERG) for im in frames_pil]
        q_frames[0].save(out_path, save_all=True, append_images=q_frames[1:], duration=dur_ms, loop=0, optimize=False)
    return out_path


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--out", default="inversions")
    ap.add_argument("--rerender", action="store_true", help="render direct 3D EXO-GEN latent projection")
    ap.add_argument(
        "--alienify",
        nargs="*",
        default=None,
        help="transfer extracted identity & expression onto alien species (default if flag passed empty: spire horned saurian abyss)",
    )
    ap.add_argument("--sheet", default=None, help="optional path to save a labeled multi-column comparison sheet")
    ap.add_argument("--human-portrait", action="store_true",
                    help="trim wide shoulder/shirt margins on real head-and-shoulders portraits to match EXO-GEN bust framing")
    ap.add_argument("--neutral-pose", action="store_true", help="re-render primary output at canonical frontal pose instead of estimated pose")
    ap.add_argument(
        "--frontalize",
        action="store_true",
        help="causal intervention (b1): also render canonical Face-On Neutral (yaw=0, pitch=1, roll=0, expr=0, studio light)",
    )
    ap.add_argument(
        "--novel-poses",
        nargs="*",
        default=None,
        help="causal 3D pose interventions 'yaw' or 'yaw,pitch[,roll]' in deg (default if flag passed empty: -28,2 +28,2)",
    )
    ap.add_argument(
        "--novel-expressions",
        nargs="*",
        default=None,
        help="causal expression interventions 'name[:intensity]' (default if flag passed empty: flare gular cant clench)",
    )
    ap.add_argument(
        "--turntable-gif",
        action="store_true",
        help="synthesize a 3D turntable + counterfactual expression animated .gif from each single 2D input image",
    )
    ap.add_argument("--render-size", type=int, default=384)
    ap.add_argument("--samples", type=int, default=24)
    ap.add_argument("--engine", default="CYCLES", choices=["CYCLES", "EEVEE"])
    ap.add_argument("--device", default="AUTO")
    ap.add_argument("--texture-backend", default="auto", choices=["auto", "gpu", "numpy"])
    a = ap.parse_args()

    alien_species: list[str] = []
    if a.alienify is not None:
        alien_species = a.alienify if len(a.alienify) > 0 else list(DEFAULT_ALIENIFY_SPECIES)

    novel_poses: list[tuple[float, float, float]] = []
    if a.novel_poses is not None:
        raw_poses = a.novel_poses if len(a.novel_poses) > 0 else ["-28,2", "+28,2"]
        novel_poses = [parse_pose_spec(s) for s in raw_poses]

    novel_exprs: list[tuple[str, np.ndarray, float]] = []
    if a.novel_expressions is not None:
        raw_exprs = a.novel_expressions if len(a.novel_expressions) > 0 else ["flare", "gular", "cant", "clench"]
        novel_exprs = [parse_expr_spec(s) for s in raw_exprs]

    needs_render = bool(a.rerender or alien_species or a.frontalize or novel_poses or novel_exprs or a.turntable_gif)

    os.makedirs(a.out, exist_ok=True)
    model, ck = load(a.model)
    r = None
    if needs_render:
        from exogen.render import AlienRenderer, RenderSettings
        r = AlienRenderer(
            RenderSettings(
                size=a.render_size,
                samples=a.samples,
                engine=a.engine,
                device=a.device,
                texture_backend=a.texture_backend,
                lighting="portrait",
            )
        )

    sheet_rows = []
    for p in a.images:
        src_img = Image.open(p)
        res = invert_full(model, ck, src_img, portrait_framing=a.human_portrait)
        v, cats, expr = res["vector"], res["cats"], res["expression"]
        pose = res["pose_deg"]
        stem = os.path.splitext(os.path.basename(p))[0]

        np.save(os.path.join(a.out, f"{stem}.npy"), v)
        notable_dims = sorted(
            [(abs(float(v[d])), DIM_NAMES[d], round(float(v[d]), 3)) for d in HUMAN_LIKENESS_DIMS],
            reverse=True,
        )[:10]
        payload = dict(
            cats=cats,
            expression=res["expression_dict"],
            top_expressions=res["top_expressions"],
            pose_deg=pose,
            lighting=res["lighting"],
            notable_identity_traits=[{"trait": name, "value": val} for _, name, val in notable_dims],
            vector=[round(float(x), 4) for x in v],
            uncertainty=([round(float(s), 4) for s in res["uncertainty"]] if res["uncertainty"] is not None else None),
            cat_probs=res["cat_probs"],
        )
        with open(os.path.join(a.out, f"{stem}.json"), "w") as f:
            json.dump(payload, f, indent=2)

        expr_tag = ", ".join(res["top_expressions"][:2]) if res["top_expressions"] else "neutral"
        row_cells = [(
            _center_square_crop(src_img, portrait_framing=a.human_portrait),
            f"Input: {stem}",
            f"expr: {expr_tag} | yaw {pose['yaw']:+.0f} deg",
        )]

        yaw_r = 0.0 if a.neutral_pose else pose["yaw"]
        pitch_r = 1.0 if a.neutral_pose else pose["pitch"]
        roll_r = 0.0 if a.neutral_pose else pose["roll"]

        if r and (a.rerender or alien_species or a.frontalize or novel_poses or novel_exprs):
            rp = os.path.join(a.out, f"{stem}_rerender.png")
            r.render(v, rp, yaw_deg=yaw_r, pitch_deg=pitch_r, roll_deg=roll_r, cats=cats, expr=expr, lighting=res["lighting"])
            re_im = Image.open(rp).convert("RGB")
            src_sq = _center_square_crop(src_img.convert("RGB"), portrait_framing=a.human_portrait).resize(
                (a.render_size, a.render_size), Image.LANCZOS
            )
            pair = Image.new("RGB", (a.render_size * 2, a.render_size))
            pair.paste(src_sq, (0, 0))
            pair.paste(re_im, (a.render_size, 0))
            pair.save(os.path.join(a.out, f"{stem}_pair.png"))
            bau_sub = f"{cats['eye_count']}/{cats['eye_type']}, {cats['nose_type']}, {cats['mouth_type']}"
            row_cells.append((re_im, "(a) Matched Reconstruction", bau_sub))

        if r and a.frontalize:
            fp_front = os.path.join(a.out, f"{stem}_face_on_neutral.png")
            r.render(
                v, fp_front, yaw_deg=0.0, pitch_deg=1.0, roll_deg=0.0,
                cats=cats, expr=np.zeros(N_EXPRESSIONS, dtype=np.float32), lighting="studio",
            )
            row_cells.append((
                Image.open(fp_front).convert("RGB"),
                "(b) Face-On Neutral",
                "do(yaw=0, expr=neutral, studio)",
            ))

        if r and novel_poses:
            for pi, (nyaw, npitch, nroll) in enumerate(novel_poses):
                fp_pose = os.path.join(a.out, f"{stem}_pose_{pi}_{int(round(nyaw)):+d}deg.png")
                r.render(
                    v, fp_pose, yaw_deg=nyaw, pitch_deg=npitch, roll_deg=nroll,
                    cats=cats, expr=np.zeros(N_EXPRESSIONS, dtype=np.float32), lighting="studio",
                )
                row_cells.append((
                    Image.open(fp_pose).convert("RGB"),
                    f"(b) Rotated {nyaw:+.0f} deg",
                    f"do(yaw={nyaw:+.0f}, pitch={npitch:+.0f}, neutral)",
                ))

        if r and novel_exprs:
            for ename, evec, ew in novel_exprs:
                fp_ex = os.path.join(a.out, f"{stem}_expr_{ename}.png")
                r.render(
                    v, fp_ex, yaw_deg=0.0, pitch_deg=1.0, roll_deg=0.0,
                    cats=cats, expr=evec, lighting="studio",
                )
                lbl_pretty = EXPRESSION_LABELS.get(ename, ename.title())
                row_cells.append((
                    Image.open(fp_ex).convert("RGB"),
                    f"(b) {lbl_pretty}",
                    f"do(expr={ename}:{ew:.2f}, yaw=0)",
                ))

        if r and a.turntable_gif:
            gif_out = os.path.join(a.out, f"{stem}_causal_turntable.gif")
            render_causal_turntable_gif(
                r, v, cats, gif_out,
                input_img=_center_square_crop(src_img, portrait_framing=a.human_portrait),
                input_subtitle=f"est: {expr_tag} | yaw {pose['yaw']:+.0f} deg",
            )
            print(f"Saved causal 3D turntable GIF -> {gif_out}")

        if r and alien_species:
            for sp in alien_species:
                va, ca, ea = alienify_genome(res, species=sp)
                ap_out = os.path.join(a.out, f"{stem}_alien_{sp}.png")
                r.render(va, ap_out, yaw_deg=yaw_r, pitch_deg=pitch_r, roll_deg=roll_r, cats=ca, expr=ea, lighting="portrait")
                with open(os.path.join(a.out, f"{stem}_alien_{sp}.json"), "w") as f:
                    json.dump(dict(species=sp, cats=ca, expression=res["expression_dict"], vector=[round(float(x), 4) for x in va]), f, indent=2)
                al_im = Image.open(ap_out).convert("RGB")
                sp_sub = f"{ca['eye_count']} eyes, {ca['integument']}, {ca['horn_type'] if ca['horn_type'] != 'none' else ca['tendril_type']}"
                row_cells.append((al_im, f"Alienified ({sp})", sp_sub))

        sheet_rows.append(row_cells)
        print(f"{stem}: bauplan={cats['eye_count']}/{cats['eye_type']}/{cats['integument']} | expr={expr_tag} | pose={pose}")

    if a.sheet and sheet_rows:
        save_labeled_sheet(sheet_rows, a.sheet, cell_size=min(360, a.render_size))
        print(f"Saved comparison sheet -> {a.sheet}")
