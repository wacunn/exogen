"""Continuous 10-channel xenobiological expression model for EXO-GEN.

Separates static morphological identity (`120-D continuous + 10 discrete bauplan traits`)
from dynamic physiological/muscular display state (`e in [0.0, 1.0]^10`).

Each of the 10 displays coordinates multiple non-human anatomical and autonomic channels
(orbital aperture, pupil dilation/slit, eyeball proptosis/retraction, gular throat sac,
branchial/nostril flare, dermal pilomotor ridging, subdermal vascular flush/pallor,
ear/frill/tendril posture, and adaptive oral/mandibular/siphon tension) so every expression
remains perceptible across all bauplans—including mouthless, earless, and multi-eyed species—
while leaving neutral identity (`e = 0`) bit-identical.
"""
from __future__ import annotations

from typing import Mapping, Sequence
import numpy as np

# (id, label, concise technical description of coordinated cues)
EXPRESSION_SPECS: list[tuple[str, str, str]] = [
    (
        "flare",
        "Coronal Flare",
        "Wide orbital retraction, constricted pupil, flared naris/gills, fanned ears/frills, splayed oral rim, biolum surge",
    ),
    (
        "coil",
        "Focal Narrowing",
        "Taut horizontal lid squint, slit-focused pupil, lowered medial brow, forward-angled ears, stilled taut tendrils",
    ),
    (
        "flush",
        "Vascular Flush",
        "Subdermal ichor engorgement, dilated pupil, increased mucosal gloss, softened upper lid, warm throat expansion",
    ),
    (
        "pallor",
        "Autonomic Torpor",
        "Vasoconstrictive blanching, sunken retracted eyes, heavy hooded lids, pinched naris, deflated throat, drooped appendages",
    ),
    (
        "gular",
        "Gular Inflation",
        "Submandibular throat-sac expansion, flared neck gills, rounded/sealed oral chamber, slight upward head pitch",
    ),
    (
        "bristle",
        "Dermal Bristle",
        "Pilomotor crest and malar micro-ridge erection, raised inner orbit, bared/taut oral margin, erect curling tendrils",
    ),
    (
        "pinback",
        "Recoil Pin-Back",
        "Ears/frills pinned flat against skull, compressed nasal/midface bridge, protective squint, retracted chin/neck",
    ),
    (
        "cant",
        "Asymmetric Cant",
        "Hemifacial orienting: contralateral orbit widen vs. squint, asymmetric ear/nostril/commissure twitch, slight head roll",
    ),
    (
        "trill",
        "Chromatophore Ripple",
        "Rounded luminous eyes with iris ring flare, concentric dermal banding boost, outward tendril/frill curl, lifted cheeks",
    ),
    (
        "clench",
        "Mandibular Clench",
        "Bulged masseter/temple musculature, compressed oral seam/locked mandibles, lowered brow, flared naris, taut neck cords",
    ),
]

EXPRESSION_NAMES: list[str] = [s[0] for s in EXPRESSION_SPECS]
EXPRESSION_LABELS: dict[str, str] = {s[0]: s[1] for s in EXPRESSION_SPECS}
EXPRESSION_DESCRIPTIONS: dict[str, str] = {s[0]: s[2] for s in EXPRESSION_SPECS}
EXPRESSION_INDEX: dict[str, int] = {name: i for i, name in enumerate(EXPRESSION_NAMES)}
N_EXPRESSIONS: int = len(EXPRESSION_SPECS)


# Mapping from 10 expression intensities -> 25 physiological Action Channels.
# Each channel is softly bounded via `tanh` after linear combination so blending
# multiple expressions never produces self-intersecting geometry.
CHANNEL_NAMES: list[str] = [
    "lid_open",          # + widens palpebral aperture, - narrows/hoods upper lid
    "lid_squint",        # lower-lid upward push + horizontal palpebral tightening
    "asym_lid",          # left-vs-right orbital aperture & brow asymmetry
    "eye_protrude",      # + proptosis (bulge forward), - enophthalmos (sink back)
    "pupil_dilate",      # + mydriasis (wide dark pupil), - miosis (pinpoint pupil)
    "pupil_slit",        # + sharpens pupil slit aspect ratio
    "iris_flare",        # + brightens perilimbal/collarette iris ring
    "brow_lower",        # + depresses & projects supraorbital ridge
    "brow_inner_up",     # + lifts medial/inner supraorbital ridge
    "midface_scrunch",   # + compresses nasal bridge / infraorbital skin upward
    "cheek_lift",        # + elevates zygomatic dermal pads
    "nostril_flare",     # + dilates naris/olfactory slits, - pinches shut
    "gill_flare",        # + flares cervical/cheek respiratory slits
    "gular_inflate",     # + inflates throat/gular sac, - hollows throat
    "jaw_clench",        # + bulges masseter/temporalis & tenses neck cords
    "jaw_drop",          # + lowers mandible/chin slightly, - retracts upward
    "mouth_splay",       # + widens commissures / splays lateral mandibles
    "mouth_pucker",      # + contracts/puckers oral ring or clamps lips/mandibles
    "mouth_open",        # + parts lip seam / dilates siphon orifice
    "ear_flare",         # + fans pinnae/frills forward-outward, - pins flat back
    "asym_ear",          # asymmetric left/right ear swivel & commissure twitch
    "tendril_curl",      # + curls/erects tendrils outward-up, - droops limp/inward
    "pilomotor",         # + raises dermal micro-ridges, crest relief & bump contrast
    "vascular_flush",    # + warm ichor engorgement, - vasoconstrictive pallor
    "mottle_ripple",     # + intensifies chromatophore banding/ring contrast
    "wet_boost",         # + increases autonomic mucosal gloss, - dries/mattes skin
    "biolum_surge",      # + boosts photophore/coronal emission, - dims glow
    "head_pitch_deg",    # subtle autonomic head pitch delta (degrees)
    "head_roll_deg",     # subtle head roll/tilt delta (degrees)
]

_MATRIX_DICT: dict[str, dict[str, float]] = {
    "flare": dict(
        lid_open=0.88, eye_protrude=0.62, pupil_dilate=-0.72, iris_flare=0.45,
        brow_lower=-0.28, nostril_flare=0.85, gill_flare=0.82, mouth_splay=0.72,
        mouth_open=0.45, ear_flare=0.92, tendril_curl=0.55, pilomotor=0.40,
        mottle_ripple=0.45, biolum_surge=0.75, head_pitch_deg=-1.8,
    ),
    "coil": dict(
        lid_squint=0.86, eye_protrude=-0.15, pupil_dilate=-0.40, pupil_slit=0.85,
        brow_lower=0.65, nostril_flare=-0.35, mouth_pucker=0.35, ear_flare=0.42,
        tendril_curl=0.30, wet_boost=-0.30, vascular_flush=-0.18, head_pitch_deg=-2.4,
    ),
    "flush": dict(
        lid_open=-0.30, pupil_dilate=0.82, iris_flare=0.25, cheek_lift=0.32,
        nostril_flare=0.28, gular_inflate=0.32, mouth_open=0.28, ear_flare=0.18,
        tendril_curl=0.22, vascular_flush=0.95, wet_boost=0.72, biolum_surge=0.30,
        head_pitch_deg=1.0,
    ),
    "pallor": dict(
        lid_open=-0.78, eye_protrude=-0.78, pupil_dilate=-0.25, brow_inner_up=0.25,
        nostril_flare=-0.70, gill_flare=-0.45, gular_inflate=-0.65, jaw_drop=0.18,
        mouth_pucker=0.25, ear_flare=-0.68, tendril_curl=-0.82, vascular_flush=-0.92,
        wet_boost=-0.48, biolum_surge=-0.65, head_pitch_deg=3.2,
    ),
    "gular": dict(
        lid_open=0.22, pupil_dilate=0.30, nostril_flare=0.48, gill_flare=0.88,
        gular_inflate=1.00, jaw_drop=0.42, mouth_pucker=0.52, mouth_open=0.35,
        ear_flare=0.36, tendril_curl=0.40, vascular_flush=0.32, biolum_surge=0.55,
        head_pitch_deg=-3.6,
    ),
    "bristle": dict(
        lid_open=0.38, lid_squint=0.34, pupil_slit=0.52, iris_flare=0.38,
        brow_inner_up=0.75, midface_scrunch=0.42, nostril_flare=0.52, gill_flare=0.45,
        mouth_splay=0.55, mouth_open=0.30, ear_flare=0.58, tendril_curl=0.92,
        pilomotor=1.00, mottle_ripple=0.52, head_pitch_deg=-1.2,
    ),
    "pinback": dict(
        lid_squint=0.78, eye_protrude=-0.52, pupil_dilate=0.35, brow_inner_up=0.48,
        midface_scrunch=0.88, nostril_flare=-0.55, gular_inflate=-0.40, jaw_drop=-0.45,
        mouth_pucker=0.72, ear_flare=-0.98, tendril_curl=-0.55, pilomotor=0.28,
        vascular_flush=-0.30, head_pitch_deg=2.4,
    ),
    "cant": dict(
        asym_lid=0.95, pupil_dilate=0.18, pupil_slit=0.32, brow_lower=0.22,
        nostril_flare=0.25, asym_ear=0.95, mouth_splay=0.20, tendril_curl=0.28,
        mottle_ripple=0.25, head_pitch_deg=-0.8, head_roll_deg=4.2,
    ),
    "trill": dict(
        lid_open=0.48, eye_protrude=0.22, pupil_dilate=0.76, iris_flare=0.88,
        cheek_lift=0.72, nostril_flare=0.22, gill_flare=0.35, gular_inflate=0.24,
        mouth_splay=0.38, ear_flare=0.48, tendril_curl=0.76, mottle_ripple=0.92,
        wet_boost=0.38, biolum_surge=0.68, head_roll_deg=-1.8,
    ),
    "clench": dict(
        lid_squint=0.58, pupil_dilate=-0.48, brow_lower=0.88, midface_scrunch=0.30,
        nostril_flare=0.76, gill_flare=0.30, jaw_clench=1.00, jaw_drop=-0.35,
        mouth_pucker=0.86, mouth_splay=-0.35, ear_flare=-0.38, tendril_curl=-0.25,
        pilomotor=0.45, vascular_flush=0.38, head_pitch_deg=1.5,
    ),
}

EXPRESSION_MATRIX = np.zeros((N_EXPRESSIONS, len(CHANNEL_NAMES)), dtype=np.float32)
for _ei, _ename in enumerate(EXPRESSION_NAMES):
    for _cname, _val in _MATRIX_DICT[_ename].items():
        EXPRESSION_MATRIX[_ei, CHANNEL_NAMES.index(_cname)] = _val


def normalize_expr(
    expr: str | Mapping[str, float] | Sequence[float] | np.ndarray | None = None,
    intensity: float = 1.0,
) -> np.ndarray:
    """Normalize any expression input into a `(10,)` float32 vector in `[0.0, 1.0]^10`."""
    out = np.zeros(N_EXPRESSIONS, dtype=np.float32)
    if expr is None:
        return out
    w = float(np.clip(intensity, 0.0, 1.0))
    if isinstance(expr, str):
        key = expr.strip().lower()
        if key in ("", "none", "neutral"):
            return out
        if key not in EXPRESSION_INDEX:
            raise ValueError(f"Unknown expression {expr!r}; choose from {EXPRESSION_NAMES}")
        out[EXPRESSION_INDEX[key]] = w
        return out
    if isinstance(expr, Mapping):
        for k, v in expr.items():
            key = str(k).strip().lower()
            if key in EXPRESSION_INDEX:
                out[EXPRESSION_INDEX[key]] = float(np.clip(float(v) * w, 0.0, 1.0))
        return out
    arr = np.asarray(expr, dtype=np.float32).ravel()
    if arr.size == 0:
        return out
    if arr.size != N_EXPRESSIONS:
        raise ValueError(f"Expected expression vector of length {N_EXPRESSIONS}, got {arr.size}")
    return np.clip(arr * w, 0.0, 1.0).astype(np.float32)


def is_neutral_expr(expr) -> bool:
    """True when `expr` is None or all 10 intensities are effectively zero."""
    if expr is None:
        return True
    if isinstance(expr, str):
        return expr.strip().lower() in ("", "none", "neutral")
    e = normalize_expr(expr)
    return bool(float(np.max(e)) < 1e-6)


def psychophysical_curve(e: np.ndarray) -> np.ndarray:
    """Smooth onset curve preserving subtle cues at 0.15-0.35 while avoiding abrupt saturation."""
    e = np.clip(np.asarray(e, dtype=np.float32), 0.0, 1.0)
    return np.where(e > 0.0, 0.38 * e + 0.62 * (e ** 1.25), 0.0).astype(np.float32)


def expression_channels(expr=None, intensity: float = 1.0) -> dict[str, float]:
    """Compute bounded physiological Action Channels for a given 10-D expression state."""
    e = normalize_expr(expr, intensity=intensity)
    if float(np.max(e)) < 1e-6:
        return {k: 0.0 for k in CHANNEL_NAMES}
    eff = psychophysical_curve(e)
    raw = eff @ EXPRESSION_MATRIX
    out: dict[str, float] = {}
    for i, k in enumerate(CHANNEL_NAMES):
        val = float(raw[i])
        if k.endswith("_deg"):
            out[k] = float(np.clip(val, -8.0, 8.0))
        else:
            # Soft saturation keeps multi-expression blends smooth and artifact-free
            out[k] = float(np.tanh(val * 1.08) / np.tanh(1.08))
    return out


def expression_pose_delta(expr=None, intensity: float = 1.0) -> tuple[float, float]:
    """Return `(pitch_delta_deg, roll_delta_deg)` induced by an active expression."""
    if is_neutral_expr(expr):
        return 0.0, 0.0
    ch = expression_channels(expr, intensity=intensity)
    return ch["head_pitch_deg"], ch["head_roll_deg"]


def expression_envelope(
    n_frames: int = 24,
    peak: float = 1.0,
    mode: str = "pulse",
    onset_frac: float = 0.28,
    hold_frac: float = 0.34,
) -> np.ndarray:
    """Generate a `float32` intensity trajectory in `[0, peak]` for dynamic clip rendering.

    `mode`:
      - `"pulse"`: smooth biological onset -> apex hold -> offset return to neutral (`0 -> peak -> 0`)
      - `"ramp"`:  smooth onset from neutral to held apex (`0 -> peak`)
    """
    if n_frames <= 1:
        return np.array([float(np.clip(peak, 0.0, 1.0))], dtype=np.float32)
    t = np.linspace(0.0, 1.0, n_frames, dtype=np.float32)
    peak = float(np.clip(peak, 0.0, 1.0))

    def _sstep(a: float, b: float, x: np.ndarray) -> np.ndarray:
        u = np.clip((x - a) / max(1e-6, b - a), 0.0, 1.0)
        return u * u * (3.0 - 2.0 * u)

    if mode == "ramp":
        env = _sstep(0.0, max(0.15, 1.0 - hold_frac), t)
        return (env * peak).astype(np.float32)

    t1 = float(np.clip(onset_frac, 0.08, 0.60))
    t2 = float(np.clip(t1 + hold_frac, t1 + 0.05, 0.92))
    rise = _sstep(0.0, t1, t)
    fall = 1.0 - _sstep(t2, 1.0, t)
    # Subtle micro-overshoot/settle at apex onset for organic muscular dynamics
    settle = 1.0 + 0.035 * np.exp(-(((t - t1) / 0.08) ** 2)) * np.sin((t - t1) * 28.0)
    return np.clip(rise * fall * settle * peak, 0.0, 1.0).astype(np.float32)
