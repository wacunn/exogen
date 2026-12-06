"""Hybrid alien face latent space: 10 categorical bauplan traits + 120 continuous dimensions.

- The 10 categorical traits (`CATEGORICAL_TRAITS`) switch discrete anatomical topologies:
  eye count (0, 1, 2, 3, 4, 6), eye structure (lidded, lidless, compound, slit_pit),
  nose type (none, slits, bridged, snout), mouth type (none, lipped, slit, mandible, orifice),
  ear type (none, pinna, frill, tympanic), horn type (none, swept, ram, crown, central),
  tendril type (none, jaw, oral, cheek), integument (dermis, scales, carapace, mucosal),
  bioluminescence pattern (none, glyphs, photophores, veins, rings), and bust type
  (humanoid, stalk, cowl, gilled).
- The 120 continuous dimensions (`CATEGORIES`, each in [-1, 1]) smoothly control proportions,
  feature geometry, micro-relief, chromatics, and 9 Eigen-Identity harmonics without any
  discontinuous texture re-seeding.
- Backward-compatible: callers passing only a 120-D vector `v` (with `cats=None`) have
  categorical traits deterministically inferred via `normalize_cats(None, v)`.
"""
from __future__ import annotations

import hashlib
import numpy as np

CATEGORIES = [
    ("cranial", "Cranium & Face Shape", [
        "Cranial Elongation", "Occipital Crest", "Sagittal Ridge", "Face / Temporal Width", "Face Length",
        "Crown Tapering", "Skull Asymmetry", "Parietal Bulge", "Cranial Ridges", "Vault Height",
        "Occipital Protrusion", "Forehead Slope", "Forehead Height", "Temple Hollowing", "Facial Robustness"]),
    ("orbital", "Eyes, Brows & Orbits", [
        "Primary Eye Size", "Inter-Orbital Spacing", "Orbital Depth", "Canthal Tilt (Slant)", "Secondary Eye Pair",
        "Tertiary Ocellus", "Pupil Slit Ratio", "Iris Luminance", "Sclera Darkness", "Brow Ridge Overhang",
        "Brow Height", "Brow Arch", "Compound Faceting", "Eye Protrusion", "Under-Eye Tear Trough"]),
    ("nasal", "Nose & Olfactory Anatomy", [
        "Nose Bridge Height", "Nostril Slit Width", "Olfactory Pit Depth", "Snout Projection", "Septum Hang",
        "Breathing Gills", "Nose Length", "Nose Bridge Width", "Nose Tip Upturn", "Nose Tip Projection",
        "Bridge Bump / Aquiline", "Nostril Wing Flare", "Nose Tip Width", "Nasal Crest", "Nasolabial Fold"]),
    ("mandibular", "Mouth, Jaw & Cheeks", [
        "Jaw Width", "Chin Projection", "Mandible Split / Cleft", "Upper Lip Fullness", "Mouth Width",
        "Mouth Corner Slant", "Cheekbone Prominence", "Cheekbone Height", "Cheek Hollow / Fullness", "Jaw Angle (Gonial)",
        "Lower Lip Fullness", "Chin Width", "Chin Height", "Philtrum Depth", "Neck Thickness"]),
    ("appendages", "Ears, Horns & Appendages", [
        "Ear Size", "Ear Pointiness", "Ear Flare", "Ear Height", "Ear Lobe Length",
        "Ear Swept Frill", "Cranial Horn Size", "Horn Curvature", "Brow Horns", "Jaw Tendril Density",
        "Tendril Length", "Ear Fin Taper", "Cheek Spines", "Crest Serration", "Lateral Flanges"]),
    ("epidermal", "Skin Sculpting & Micro-Detail", [
        "Dermal Scale Density", "Chitinous Plating", "Skin Furrow / Age", "Vascular Veining", "Pore Roughness",
        "Nodule Scatter", "Scar / Callus Relief", "Subdermal Ridges", "Wrinkle Frequency", "Specular Wetness",
        "Iridescent Sheen", "Metallic Luster", "Subsurface Warmth", "Clearcoat Gloss", "Armor Segmentation"]),
    ("pigmentation", "Pigmentation & Chromatics", [
        "Base Skin Hue", "Base Saturation", "Base Luminance", "Mottling Hue Shift", "Mottling Contrast",
        "Spot / Freckle Density", "Dorsal-Ventral Gradient", "Orbital Shadowing", "Lip Pigmentation", "Vein Tint Shift",
        "Chitin Darkness", "Undertone Warmth", "Stripe Frequency", "Camouflage Noise", "Albinism / Melanism"]),
    ("biolum", "Bioluminescence & Eigen-Identity", [
        "Biolum Intensity", "Biolum Hue", "Forehead Glyph Density", "Cheek Biolum Lines", "Neck Pulse Veins",
        "Biolum Pulse Speed", "Eigen-Identity 1", "Eigen-Identity 2", "Eigen-Identity 3", "Eigen-Identity 4",
        "Eigen-Identity 5", "Eigen-Identity 6", "Eigen-Identity 7", "Eigen-Identity 8", "Eigen-Identity 9"]),
]

DIM_NAMES = [name for _, _, dims in CATEGORIES for name in dims]
DIM_CATEGORY = [cid for cid, _, dims in CATEGORIES for _ in dims]
N_DIMS = len(DIM_NAMES)
assert N_DIMS == 120

# 10 Categorical Bauplan Dimensions: (id, human_label, options)
CATEGORICAL_TRAITS: list[tuple[str, str, list[str]]] = [
    ("eye_count", "Eye Count", ["none", "cyclops", "pair", "triad", "quad", "hex"]),
    ("eye_type", "Eye Structure", ["lidded", "lidless", "compound", "slit_pit"]),
    ("nose_type", "Olfactory Organ", ["none", "slits", "bridged", "snout"]),
    ("mouth_type", "Oral Structure", ["none", "lipped", "slit", "mandible", "orifice"]),
    ("ear_type", "Auditory Organ", ["none", "pinna", "frill", "tympanic"]),
    ("horn_type", "Cranial Armament", ["none", "swept", "ram", "crown", "central"]),
    ("tendril_type", "Sensory Appendages", ["none", "jaw", "oral", "cheek"]),
    ("integument", "Integument Class", ["dermis", "scales", "carapace", "mucosal"]),
    ("biolum_pattern", "Biolum Pattern", ["none", "glyphs", "photophores", "veins", "rings"]),
    ("bust_type", "Neck & Bust", ["humanoid", "stalk", "cowl", "gilled"]),
]

CAT_NAMES = [cid for cid, _, _ in CATEGORICAL_TRAITS]
CAT_LABELS = {cid: label for cid, label, _ in CATEGORICAL_TRAITS}
CAT_OPTIONS = {cid: opts for cid, _, opts in CATEGORICAL_TRAITS}
CAT_SIZES = [len(opts) for _, _, opts in CATEGORICAL_TRAITS]
N_CATS = len(CATEGORICAL_TRAITS)

DEFAULT_CATS: dict[str, str] = {
    "eye_count": "pair",
    "eye_type": "lidded",
    "nose_type": "bridged",
    "mouth_type": "lipped",
    "ear_type": "pinna",
    "horn_type": "none",
    "tendril_type": "none",
    "integument": "dermis",
    "biolum_pattern": "none",
    "bust_type": "humanoid",
}

# Dimension 110 only animates glow pulsing in real-time viewports; it has no effect on a still image.
STILL_IMAGE_INERT_DIMS = {110}

# Salient categorical / rule-based continuous cues (for heuristic vs. individuation psychology designs).
HEURISTIC_DIMS = sorted({
    0, 1, 2, 8, 9,
    19, 20, 21, 23, 27,
    35, 47,
    60, 61, 65, 66, 68, 69, 72, 73, 74,
    75, 76, 84, 85, 86, 89,
    90, 102, 103, 104,
    105, 106, 107, 108, 109,
})

# Continuous dimensions that vary strongly between individuals of one species (configural & micro-anatomical identity).
INDIVIDUAL_DIMS = sorted({
    3, 4, 6, 11, 12, 13, 14,
    16, 17, 18, 22, 25, 26, 28, 29,
    30, 31, 32, 34, 36, 37, 38, 39, 40, 41, 42, 44,
    46, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59,
    62, 63, 64,
    77, 79, 81, 83,
    92, 94, 95, 97, 98, 101,
    111, 112, 113, 114, 115, 116, 117, 118, 119,
})

SPECIES_ANCHORED_INDIVIDUAL_DIMS = sorted({15, 33, 45, 91})


def infer_cats_from_vector(v: np.ndarray) -> dict[str, str]:
    """Deterministically derive a coherent categorical bauplan when a caller passes only a 120-D vector."""
    v = np.asarray(v, dtype=float)
    sec, tert = v[19], v[20]
    if sec > 0.72 and tert > 0.35:
        eye_count = "hex"
    elif sec > 0.15:
        eye_count = "quad"
    elif tert > 0.32:
        eye_count = "triad"
    else:
        eye_count = "pair"

    if v[27] > 0.45:
        eye_type = "compound"
    elif v[23] > 0.65 and v[15] > 0.55:
        eye_type = "lidless"
    else:
        eye_type = "lidded"

    if v[33] > 0.42:
        nose_type = "snout"
    elif v[30] < -0.72 and v[39] < -0.55:
        nose_type = "none" if v[32] < -0.4 else "slits"
    else:
        nose_type = "bridged"

    if v[47] > 0.42:
        mouth_type = "mandible"
    elif v[48] < -0.72 and v[55] < -0.72 and v[49] < -0.55:
        mouth_type = "none" if v[49] < -0.80 else "slit"
    else:
        mouth_type = "lipped"

    ear_s = (v[60] + 0.75) * 0.6
    if ear_s <= 0.08:
        ear_type = "none"
    elif v[65] > 0.42:
        ear_type = "frill"
    else:
        ear_type = "pinna"

    if v[66] > 0.12:
        horn_type = "ram" if v[67] < -0.45 else "swept"
    elif v[68] > 0.45 and v[73] > 0.35:
        horn_type = "crown"
    else:
        horn_type = "none"

    if v[69] > 0.05:
        tendril_type = "oral" if v[69] > 0.72 and mouth_type != "lipped" else "jaw"
    elif v[72] > 0.20:
        tendril_type = "cheek"
    else:
        tendril_type = "none"

    if v[76] > 0.42 or v[89] > 0.45:
        integument = "carapace"
    elif v[75] > 0.40:
        integument = "scales"
    elif v[84] > 0.52:
        integument = "mucosal"
    else:
        integument = "dermis"

    biolum = (v[105] + 0.15) / 1.15
    if biolum <= 0.08:
        biolum_pattern = "none"
    elif v[107] >= max(v[108], v[109]):
        biolum_pattern = "glyphs"
    elif v[108] >= v[109]:
        biolum_pattern = "photophores"
    else:
        biolum_pattern = "veins"

    if v[35] > 0.38:
        bust_type = "gilled"
    elif v[74] > 0.42 or integument == "carapace":
        bust_type = "cowl"
    elif v[59] < -0.45:
        bust_type = "stalk"
    else:
        bust_type = "humanoid"

    return {
        "eye_count": eye_count,
        "eye_type": eye_type,
        "nose_type": nose_type,
        "mouth_type": mouth_type,
        "ear_type": ear_type,
        "horn_type": horn_type,
        "tendril_type": tendril_type,
        "integument": integument,
        "biolum_pattern": biolum_pattern,
        "bust_type": bust_type,
    }


def normalize_cats(cats: dict[str, str] | np.ndarray | list | None, v: np.ndarray | None = None) -> dict[str, str]:
    """Convert None, an integer index array, or a partial dict into a validated {trait: option} dict."""
    if cats is None:
        return infer_cats_from_vector(v) if v is not None else dict(DEFAULT_CATS)
    if isinstance(cats, (np.ndarray, list, tuple)):
        arr = np.asarray(cats, dtype=int).ravel()
        assert len(arr) == N_CATS, f"expected {N_CATS} categorical indices, got {len(arr)}"
        return {cid: opts[int(np.clip(arr[i], 0, len(opts) - 1))] for i, (cid, _, opts) in enumerate(CATEGORICAL_TRAITS)}
    base = infer_cats_from_vector(v) if v is not None else dict(DEFAULT_CATS)
    for k, val in cats.items():
        if k in CAT_OPTIONS and val in CAT_OPTIONS[k]:
            base[k] = val
    return base


def cats_to_indices(cats: dict[str, str] | np.ndarray | list) -> np.ndarray:
    c = normalize_cats(cats)
    return np.array([CAT_OPTIONS[cid].index(c[cid]) for cid in CAT_NAMES], dtype=np.int64)


def indices_to_cats(indices: np.ndarray | list) -> dict[str, str]:
    return normalize_cats(indices)


def observability_mask(v: np.ndarray, cats: dict[str, str] | np.ndarray | None = None) -> np.ndarray:
    """Per-dimension visibility weights in [0, 1] for continuous vector(s) `v` given categorical bauplan `cats`.

    Supports both a single vector `(120,)` and a batch `(B, 120)` with `(B, 10)` categorical indices.
    """
    arr = np.asarray(v, dtype=np.float32)
    single = arr.ndim == 1
    if single:
        arr = arr[None, :]
        c_idx = cats_to_indices(normalize_cats(cats, arr[0]))[None, :]
    else:
        if cats is None:
            c_idx = np.stack([cats_to_indices(infer_cats_from_vector(row)) for row in arr])
        else:
            c_idx = np.asarray(cats, dtype=np.int64)
            if c_idx.ndim == 1:
                c_idx = np.broadcast_to(c_idx[None, :], (len(arr), N_CATS))

    m = np.ones_like(arr, dtype=np.float32)
    for d in STILL_IMAGE_INERT_DIMS:
        m[:, d] = 0.0

    # 0: eye_count -> ["none", "cyclops", "pair", "triad", "quad", "hex"]
    ec = c_idx[:, 0]
    no_eyes = ec == 0
    cyclops = ec == 1
    m[no_eyes, 15:24] = 0.0
    m[no_eyes, 26:30] = 0.0  # brow_arch (26), compound (27), protrusion (28), tear_trough (29) unused when eyeless
    m[cyclops, 16] = 0.0
    m[cyclops, 18:21] = 0.0
    m[cyclops, 29] = 0.0     # tear_trough unused on cyclops
    m[ec != 4, 19] = 0.0     # secondary eye pair dim only active on quad (ec == 4)
    m[ec != 3, 20] = 0.0     # tertiary ocellus dim only active on triad (ec == 3)

    # 1: eye_type -> ["lidded", "lidless", "compound", "slit_pit"]
    et = c_idx[:, 1]
    m[et == 2, 17] = 0.0     # compound socket depth is fixed
    m[et == 2, 21] = 0.0     # compound eyes have no pupil slit
    m[et == 2, 23] = 0.0     # or sclera
    m[et != 2, 27] = 0.0     # compound faceting only read when eye_type == "compound"

    # 2: nose_type -> ["none", "slits", "bridged", "snout"]
    nt = c_idx[:, 2]
    for d in (30, 31, 32, 33, 34, 36, 37, 38, 39, 40, 41, 42, 43):
        m[nt == 0, d] = 0.0
    for d in (30, 33, 34, 37, 38, 39, 40, 42, 43):
        m[nt == 1, d] = 0.0

    # 3: mouth_type -> ["none", "lipped", "slit", "mandible", "orifice"]
    mt = c_idx[:, 3]
    for d in (48, 49, 50, 55, 58, 98):
        m[mt == 0, d] = 0.0
    for d in (48, 55, 58, 98):
        m[mt == 2, d] = 0.0  # thin slit has no lips, philtrum, or lip pigment
    for d in (50, 55, 58, 98):
        m[mt == 3, d] = 0.0  # mandible uses 47 (spread) & 48 (length), no lower lip/slant/philtrum/lip_pig
    for d in (50, 55, 58, 98):
        m[mt == 4, d] = 0.0  # orifice uses 48 (ring) & 49 (radius), no lower lip/slant/philtrum/lip_pig
    m[nt == 0, 58] = 0.0     # philtrum requires a nose/olfactory structure above the upper lip
    m[(mt == 0) & (nt < 2), 44] = 0.0  # nasolabial fold gated off when mouthless and nose not bridged/snout

    # 4: ear_type -> ["none", "pinna", "frill", "tympanic"]
    eart = c_idx[:, 4]
    for d in (60, 61, 62, 63, 64, 65, 71):
        m[eart == 0, d] = 0.0
    for d in (61, 62, 64, 65, 71):
        m[eart == 3, d] = 0.0  # tympanic membrane only uses ear size & height

    # 5: horn_type -> ["none", "swept", "ram", "crown", "central"]
    ht = c_idx[:, 5]
    m[ht == 0, 66] = 0.0
    m[ht == 0, 67] = 0.0
    m[ht == 0, 68] = 0.0

    # 6: tendril_type -> ["none", "jaw", "oral", "cheek"]
    tt = c_idx[:, 6]
    m[tt == 0, 69] = 0.0
    m[tt == 0, 70] = 0.0
    m[tt == 3, 70] = 0.0     # cheek spines use dim 72 for length, not dim 70
    m[tt != 3, 72] = 0.0     # cheek spine length only read when tendril_type == "cheek"

    # 7: integument -> ["dermis", "scales", "carapace", "mucosal"]
    integ = c_idx[:, 7]
    m[integ == 2, 78] = 0.0  # vascular veining gated off on carapace
    m[integ == 2, 87] = 0.0  # subsurface warmth gated off on carapace
    m[integ == 2, 99] = 0.0  # vein tint gated off on carapace
    m[integ >= 2, 88] = 0.0  # clearcoat gloss overridden by carapace (0.45) and mucosal (0.82)
    m[integ == 3, 79] = 0.0  # pore roughness overwritten by mucosal roughness

    # 8: biolum_pattern -> ["none", "glyphs", "photophores", "veins", "rings"]
    bp = c_idx[:, 8]
    for d in (105, 106, 107, 108, 109):
        m[bp == 0, d] = 0.0
    m[(bp == 1) | (bp == 3), 108] = 0.0  # cheek biolum lines unused on glyphs and veins
    m[bp == 4, 109] = 0.0                # neck pulse veins unused on rings

    # Continuous gating for vein tint shift
    m[:, 99] *= np.clip((arr[:, 78] + 0.65) / 0.25, 0.0, 1.0)

    return m[0] if single else m


def hue_to_latent(deg: float) -> float:
    """Skin/biolum hue scale is monotonic and non-wrapping: -1 -> 0 deg (crimson) ... +1 -> 315 deg (violet)."""
    return float(np.clip(deg / 315.0 * 2.0 - 1.0, -1, 1))


def latent_to_hue(x: float) -> float:
    return (float(x) + 1.0) * 0.5 * 315.0


# Continuous species priors: dim -> (low, high) uniform override applied after the Gaussian draw.
SPECIES = {
    "mixed": {},
    "spire": {  # Voss / Aether: elongated, multi-eyed, sleek bioluminescent
        0: (0.5, 0.95), 19: (0.3, 0.95), 60: (0.1, 0.55), 61: (0.45, 0.9), 69: (0.2, 0.8),
        90: (-0.08, 0.2), 105: (0.45, 0.95), 106: (0.05, 0.3)},
    "abyss": {  # Nyx: pelagic aquatic, tendrils, wet mucosal skin, finned ears, gilled
        15: (0.35, 0.85), 35: (0.4, 0.95), 60: (0.35, 0.9), 65: (0.45, 0.95), 69: (0.5, 1.0), 70: (0.4, 0.95),
        84: (0.55, 0.98), 90: (0.18, 0.53), 105: (0.35, 0.95), 106: (0.15, 0.5)},
    "chitin": {  # Xith: armored exoskeleton, multi-eyed, mandibles
        1: (0.4, 0.95), 19: (0.55, 1.0), 23: (0.5, 0.95), 47: (0.4, 0.95), 60: (-0.6, 0.0), 76: (0.55, 0.98),
        86: (0.25, 0.8), 89: (0.4, 0.95), 90: (-0.62, -0.2)},
    "horned": {  # Krall / Drak: horned, ridged, heavy brow, warm basalt/crimson hues
        8: (0.35, 0.9), 24: (0.4, 0.95), 60: (0.1, 0.55), 61: (0.1, 0.6), 66: (0.45, 1.0),
        67: (-0.5, 0.7), 68: (0.3, 0.95), 45: (0.3, 0.85), 90: (-0.96, -0.72), 105: (0.2, 0.7),
        106: (-0.9, -0.68)},
    "grey": {  # classic grey: huge dark lidless eyes, vaulted skull, olfactory slits, minimal/no mouth, no ears
        15: (0.72, 1.0), 23: (0.8, 1.0), 9: (0.5, 1.0), 0: (0.1, 0.5), 30: (-1.0, -0.65),
        33: (-1.0, -0.6), 39: (-1.0, -0.55), 48: (-1.0, -0.65), 55: (-1.0, -0.65), 49: (-0.95, -0.45),
        46: (-0.8, -0.3), 45: (-0.9, -0.4), 59: (-0.8, -0.35), 60: (-1.0, -0.9), 66: (-1.0, -0.5), 69: (-1.0, -0.5),
        91: (-1.0, -0.62), 92: (-0.15, 0.45), 105: (-1.0, -0.4), 18: (0.3, 0.8)},
    "mantid": {  # insectoid: compound slanted eyes, split mandibles, plated green carapace
        27: (0.65, 1.0), 15: (0.5, 1.0), 18: (0.5, 1.0), 23: (0.6, 1.0), 47: (0.6, 1.0),
        45: (-0.9, -0.3), 76: (0.5, 0.95), 89: (0.45, 0.95), 90: (-0.45, -0.25), 91: (0.2, 0.8),
        60: (-0.4, 0.2), 5: (0.3, 0.8), 66: (-1.0, -0.4)},
    "cephalo": {  # cephalopod: dense oral tentacles, slit pupils, wet violet mucosal skin
        69: (0.65, 1.0), 70: (0.55, 1.0), 21: (0.6, 1.0), 84: (0.65, 1.0), 90: (0.6, 0.95),
        0: (0.3, 0.8), 60: (-1.0, -0.85), 102: (0.2, 0.8), 105: (0.25, 0.85), 106: (0.4, 0.9),
        30: (-0.9, -0.4), 49: (-0.6, 0.2)},
    "saurian": {  # reptilian: interlocking scales, projecting snout, slit pupils, tympanic ear
        75: (0.55, 1.0), 33: (0.45, 0.95), 21: (0.6, 1.0), 24: (0.3, 0.8), 90: (-0.55, -0.25),
        60: (-0.2, 0.4), 73: (0.2, 0.8), 13: (0.2, 0.7), 102: (-0.2, 0.6), 66: (-1.0, -0.2)},
    "oracle": {  # mouthless & noseless psionic xenotype: cyclops or triad eye, vaulted crown, cowl bust
        0: (0.35, 0.9), 9: (0.55, 1.0), 15: (0.35, 0.85), 20: (0.45, 0.95), 30: (-1.0, -0.8),
        48: (-1.0, -0.8), 49: (-1.0, -0.8), 74: (0.35, 0.9), 85: (0.35, 0.95),
        90: (0.35, 0.85), 91: (-0.5, 0.25), 92: (0.1, 0.65), 105: (0.45, 0.98), 106: (0.3, 0.85)},
    "troglodyte": {  # blind subterranean echolocator: eyeless, flared acoustic frills/ears, pale veined dermis
        15: (-1.0, -0.6), 31: (0.4, 0.95), 32: (0.45, 0.95), 60: (0.5, 1.0), 62: (0.4, 0.95),
        65: (0.35, 0.95), 72: (0.3, 0.85), 78: (0.45, 0.95), 87: (0.45, 0.95),
        90: (-0.95, -0.65), 91: (-0.85, -0.35), 92: (0.25, 0.75), 104: (-0.95, -0.45)},
}
SPECIES_NAMES = list(SPECIES)

# Categorical distributions per species: trait -> [(option, weight), ...]
SPECIES_CAT_PRIORS: dict[str, dict[str, list[tuple[str, float]]]] = {
    "mixed": {
        "eye_count": [("pair", 0.40), ("quad", 0.20), ("triad", 0.14), ("cyclops", 0.10), ("hex", 0.08), ("none", 0.08)],
        "eye_type": [("lidded", 0.42), ("lidless", 0.28), ("compound", 0.16), ("slit_pit", 0.14)],
        "nose_type": [("bridged", 0.36), ("slits", 0.30), ("none", 0.18), ("snout", 0.16)],
        "mouth_type": [("lipped", 0.36), ("slit", 0.20), ("mandible", 0.16), ("none", 0.16), ("orifice", 0.12)],
        "ear_type": [("pinna", 0.36), ("none", 0.26), ("frill", 0.20), ("tympanic", 0.18)],
        "horn_type": [("none", 0.56), ("swept", 0.16), ("ram", 0.10), ("crown", 0.10), ("central", 0.08)],
        "tendril_type": [("none", 0.56), ("jaw", 0.18), ("oral", 0.14), ("cheek", 0.12)],
        "integument": [("dermis", 0.40), ("scales", 0.22), ("carapace", 0.20), ("mucosal", 0.18)],
        "biolum_pattern": [("none", 0.44), ("glyphs", 0.16), ("photophores", 0.18), ("veins", 0.12), ("rings", 0.10)],
        "bust_type": [("humanoid", 0.42), ("stalk", 0.22), ("cowl", 0.20), ("gilled", 0.16)],
    },
    "spire": {
        "eye_count": [("quad", 0.65), ("triad", 0.25), ("pair", 0.10)],
        "eye_type": [("lidded", 0.65), ("lidless", 0.35)],
        "nose_type": [("bridged", 0.55), ("slits", 0.30), ("none", 0.15)],
        "mouth_type": [("lipped", 0.55), ("slit", 0.30), ("none", 0.15)],
        "ear_type": [("pinna", 0.80), ("frill", 0.20)],
        "horn_type": [("none", 0.80), ("crown", 0.20)],
        "tendril_type": [("jaw", 0.65), ("none", 0.35)],
        "integument": [("dermis", 0.80), ("mucosal", 0.20)],
        "biolum_pattern": [("glyphs", 0.55), ("photophores", 0.25), ("rings", 0.20)],
        "bust_type": [("stalk", 0.55), ("humanoid", 0.45)],
    },
    "abyss": {
        "eye_count": [("pair", 0.55), ("quad", 0.25), ("none", 0.20)],
        "eye_type": [("lidless", 0.60), ("slit_pit", 0.25), ("lidded", 0.15)],
        "nose_type": [("slits", 0.70), ("none", 0.30)],
        "mouth_type": [("orifice", 0.40), ("slit", 0.35), ("lipped", 0.25)],
        "ear_type": [("frill", 0.85), ("tympanic", 0.15)],
        "horn_type": [("none", 0.85), ("crown", 0.15)],
        "tendril_type": [("jaw", 0.65), ("oral", 0.35)],
        "integument": [("mucosal", 0.85), ("scales", 0.15)],
        "biolum_pattern": [("photophores", 0.60), ("veins", 0.25), ("rings", 0.15)],
        "bust_type": [("gilled", 0.75), ("humanoid", 0.25)],
    },
    "chitin": {
        "eye_count": [("quad", 0.45), ("hex", 0.40), ("cyclops", 0.15)],
        "eye_type": [("compound", 0.60), ("lidless", 0.25), ("slit_pit", 0.15)],
        "nose_type": [("none", 0.60), ("slits", 0.40)],
        "mouth_type": [("mandible", 0.70), ("none", 0.20), ("orifice", 0.10)],
        "ear_type": [("none", 0.65), ("tympanic", 0.35)],
        "horn_type": [("crown", 0.40), ("central", 0.25), ("swept", 0.15), ("none", 0.20)],
        "tendril_type": [("none", 0.60), ("cheek", 0.40)],
        "integument": [("carapace", 1.0)],
        "biolum_pattern": [("none", 0.65), ("veins", 0.20), ("rings", 0.15)],
        "bust_type": [("cowl", 0.80), ("humanoid", 0.20)],
    },
    "horned": {
        "eye_count": [("pair", 0.80), ("triad", 0.20)],
        "eye_type": [("lidded", 0.85), ("slit_pit", 0.15)],
        "nose_type": [("bridged", 0.65), ("snout", 0.35)],
        "mouth_type": [("lipped", 0.80), ("mandible", 0.20)],
        "ear_type": [("pinna", 0.80), ("tympanic", 0.20)],
        "horn_type": [("swept", 0.45), ("ram", 0.35), ("crown", 0.20)],
        "tendril_type": [("none", 0.80), ("cheek", 0.20)],
        "integument": [("dermis", 0.60), ("scales", 0.30), ("carapace", 0.10)],
        "biolum_pattern": [("veins", 0.40), ("glyphs", 0.25), ("none", 0.35)],
        "bust_type": [("humanoid", 0.75), ("cowl", 0.25)],
    },
    "grey": {
        "eye_count": [("pair", 0.90), ("triad", 0.10)],
        "eye_type": [("lidless", 0.80), ("lidded", 0.20)],
        "nose_type": [("slits", 0.70), ("none", 0.30)],
        "mouth_type": [("slit", 0.60), ("none", 0.40)],
        "ear_type": [("none", 0.85), ("tympanic", 0.15)],
        "horn_type": [("none", 1.0)],
        "tendril_type": [("none", 1.0)],
        "integument": [("dermis", 0.85), ("mucosal", 0.15)],
        "biolum_pattern": [("none", 0.90), ("veins", 0.10)],
        "bust_type": [("stalk", 0.85), ("humanoid", 0.15)],
    },
    "mantid": {
        "eye_count": [("pair", 0.45), ("hex", 0.35), ("quad", 0.20)],
        "eye_type": [("compound", 0.85), ("lidless", 0.15)],
        "nose_type": [("none", 0.75), ("slits", 0.25)],
        "mouth_type": [("mandible", 0.85), ("orifice", 0.15)],
        "ear_type": [("tympanic", 0.60), ("none", 0.40)],
        "horn_type": [("none", 0.65), ("crown", 0.35)],
        "tendril_type": [("cheek", 0.45), ("none", 0.55)],
        "integument": [("carapace", 1.0)],
        "biolum_pattern": [("none", 0.75), ("rings", 0.25)],
        "bust_type": [("stalk", 0.55), ("cowl", 0.45)],
    },
    "cephalo": {
        "eye_count": [("pair", 0.75), ("quad", 0.15), ("cyclops", 0.10)],
        "eye_type": [("lidless", 0.65), ("lidded", 0.35)],
        "nose_type": [("none", 0.75), ("slits", 0.25)],
        "mouth_type": [("orifice", 0.55), ("none", 0.45)],
        "ear_type": [("none", 0.75), ("frill", 0.25)],
        "horn_type": [("none", 1.0)],
        "tendril_type": [("oral", 0.80), ("jaw", 0.20)],
        "integument": [("mucosal", 1.0)],
        "biolum_pattern": [("photophores", 0.55), ("rings", 0.25), ("none", 0.20)],
        "bust_type": [("gilled", 0.45), ("humanoid", 0.30), ("cowl", 0.25)],
    },
    "saurian": {
        "eye_count": [("pair", 0.85), ("triad", 0.15)],
        "eye_type": [("lidded", 0.80), ("slit_pit", 0.20)],
        "nose_type": [("snout", 0.75), ("slits", 0.25)],
        "mouth_type": [("lipped", 0.55), ("slit", 0.45)],
        "ear_type": [("tympanic", 0.75), ("frill", 0.25)],
        "horn_type": [("none", 0.45), ("crown", 0.35), ("central", 0.20)],
        "tendril_type": [("none", 0.80), ("jaw", 0.20)],
        "integument": [("scales", 1.0)],
        "biolum_pattern": [("none", 0.85), ("photophores", 0.15)],
        "bust_type": [("humanoid", 0.55), ("cowl", 0.45)],
    },
    "oracle": {
        "eye_count": [("cyclops", 0.50), ("triad", 0.35), ("none", 0.15)],
        "eye_type": [("lidless", 0.55), ("slit_pit", 0.30), ("lidded", 0.15)],
        "nose_type": [("none", 0.85), ("slits", 0.15)],
        "mouth_type": [("none", 0.85), ("slit", 0.15)],
        "ear_type": [("none", 0.70), ("tympanic", 0.30)],
        "horn_type": [("crown", 0.35), ("central", 0.25), ("none", 0.40)],
        "tendril_type": [("none", 0.80), ("jaw", 0.20)],
        "integument": [("dermis", 0.65), ("carapace", 0.35)],
        "biolum_pattern": [("rings", 0.50), ("glyphs", 0.35), ("veins", 0.15)],
        "bust_type": [("cowl", 0.70), ("stalk", 0.30)],
    },
    "troglodyte": {
        "eye_count": [("none", 0.75), ("pair", 0.25)],
        "eye_type": [("slit_pit", 0.80), ("lidless", 0.20)],
        "nose_type": [("slits", 0.65), ("snout", 0.20), ("none", 0.15)],
        "mouth_type": [("orifice", 0.35), ("mandible", 0.30), ("slit", 0.20), ("none", 0.15)],
        "ear_type": [("frill", 0.55), ("pinna", 0.30), ("tympanic", 0.15)],
        "horn_type": [("none", 0.80), ("crown", 0.20)],
        "tendril_type": [("cheek", 0.55), ("oral", 0.25), ("none", 0.20)],
        "integument": [("dermis", 0.60), ("mucosal", 0.40)],
        "biolum_pattern": [("veins", 0.45), ("none", 0.40), ("photophores", 0.15)],
        "bust_type": [("gilled", 0.50), ("stalk", 0.30), ("humanoid", 0.20)],
    },
}

APPENDAGE_OFFSET = np.zeros(N_DIMS)
APPENDAGE_OFFSET[[66, 68, 72, 69]] = -0.45
APPENDAGE_OFFSET[105] = -0.35


def _rng(seed) -> np.random.Generator:
    h = hashlib.sha256(str(seed).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def _sample_cats_from_prior(rng: np.random.Generator, species: str) -> dict[str, str]:
    priors = SPECIES_CAT_PRIORS.get(species, SPECIES_CAT_PRIORS["mixed"])
    out = {}
    for cid, _, opts in CATEGORICAL_TRAITS:
        if cid in priors:
            items = priors[cid]
            names = [k for k, _ in items]
            probs = np.array([w for _, w in items], dtype=float)
            probs /= probs.sum()
            out[cid] = str(rng.choice(names, p=probs))
        else:
            out[cid] = str(rng.choice(opts))
    return out


def _sync_vector_with_cats(v: np.ndarray, cats: dict[str, str], rng: np.random.Generator) -> np.ndarray:
    """Ensure continuous gates harmonize with sampled categorical traits when drawing fresh specimens."""
    v = v.copy()
    if cats["horn_type"] != "none" and v[66] < 0.25:
        v[66] = float(rng.uniform(0.30, 0.92))
    if cats["tendril_type"] != "none" and v[69] < 0.20:
        v[69] = float(rng.uniform(0.28, 0.95))
    if cats["ear_type"] in ("pinna", "frill", "tympanic") and v[60] < -0.45:
        v[60] = float(rng.uniform(-0.15, 0.75))
    if cats["ear_type"] == "none":
        v[60] = float(rng.uniform(-1.0, -0.75))
    if cats["biolum_pattern"] != "none" and v[105] < 0.15:
        v[105] = float(rng.uniform(0.25, 0.92))
    if cats["biolum_pattern"] == "none":
        v[105] = float(rng.uniform(-1.0, -0.35))
    if cats["integument"] == "scales" and v[75] < 0.35:
        v[75] = float(rng.uniform(0.42, 0.95))
    if cats["integument"] == "carapace" and v[76] < 0.35:
        v[76] = float(rng.uniform(0.45, 0.95))
    if cats["integument"] == "mucosal" and v[84] < 0.40:
        v[84] = float(rng.uniform(0.48, 0.96))
    return v


def sample_genome(seed, species: str = "mixed", spread: float = 0.48) -> tuple[np.ndarray, dict[str, str]]:
    """Deterministic draw returning `(vector_120, cats_dict)`."""
    rng = _rng(f"{seed}|{species}")
    v = rng.normal(0.0, spread, N_DIMS) + APPENDAGE_OFFSET
    v = np.clip(v, -1, 1)
    for dim, (lo, hi) in SPECIES[species].items():
        v[dim] = lo + rng.random() * (hi - lo)
    cats = _sample_cats_from_prior(rng, species)
    v = _sync_vector_with_cats(v, cats, rng)
    return v.astype(np.float32), cats


def sample(seed, species: str = "mixed", spread: float = 0.48) -> np.ndarray:
    """Backward-compatible deterministic draw returning the 120-D continuous vector."""
    v, _ = sample_genome(seed, species=species, spread=spread)
    return v


def sample_individual(
    base: np.ndarray,
    seed,
    identity_sd: float = 0.44,
    species_sd: float = 0.08,
) -> np.ndarray:
    """New individual sharing `base`'s species traits while varying configural & micro-identity features."""
    rng = _rng(f"ind|{seed}")
    base64 = np.asarray(base, dtype=np.float64)
    z = rng.normal(0.0, 1.0, N_DIMS)
    v = base64 + z * species_sd

    idx = np.array(INDIVIDUAL_DIMS)
    extremity = np.clip((np.abs(base64[idx]) - 0.55) / 0.35, 0.0, 1.0)
    keep = 0.38 + 0.48 * extremity
    sd_scale = 1.0 - 0.50 * extremity
    v[idx] = base64[idx] * keep + z[idx] * (identity_sd * sd_scale)

    anc = np.array(SPECIES_ANCHORED_INDIVIDUAL_DIMS)
    v[anc] = base64[anc] * 0.82 + z[anc] * 0.22

    if base64[60] <= -0.62:
        v[60] = min(-0.68, base64[60] + z[60] * species_sd)
    else:
        v[60] = max(-0.45, base64[60] * 0.78 + z[60] * 0.24)

    return np.clip(v, -1, 1).astype(np.float32)


def sample_individual_genome(
    base_v: np.ndarray,
    base_cats: dict[str, str] | None,
    seed,
    identity_sd: float = 0.44,
    species_sd: float = 0.08,
    cat_mutation_prob: float = 0.0,
) -> tuple[np.ndarray, dict[str, str]]:
    """New individual keeping the species' categorical bauplan `base_cats` fixed (unless `cat_mutation_prob > 0`)."""
    cats = dict(normalize_cats(base_cats, base_v))
    v = sample_individual(base_v, seed, identity_sd=identity_sd, species_sd=species_sd)
    if cat_mutation_prob > 0.0:
        rng = _rng(f"indcat|{seed}")
        for cid, _, opts in CATEGORICAL_TRAITS:
            if rng.random() < cat_mutation_prob:
                cats[cid] = str(rng.choice(opts))
    return v, cats


def sample_uncorrelated_genomes(n: int, seed="uncorr") -> tuple[np.ndarray, np.ndarray]:
    """Uniform / decorrelated draws across BOTH [-1, 1]^120 and all 10 categorical bauplans (for OOD encoders)."""
    rng = _rng(f"uncorr|{seed}")
    u = rng.uniform(-1.0, 1.0, size=(n, N_DIMS))
    g = np.clip(rng.normal(0.0, 0.62, size=(n, N_DIMS)), -1.0, 1.0)
    vecs = np.where(rng.random((n, 1)) < 0.65, u, g).astype(np.float32)
    cat_idx = np.column_stack([rng.integers(0, len(opts), size=n) for _, _, opts in CATEGORICAL_TRAITS]).astype(np.int64)
    return vecs, cat_idx


def sample_population_genomes(
    n: int,
    seed="pop",
    species_weights: dict | None = None,
    uncorrelated_frac: float = 0.0,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Sample `n` `(vec_120, cat_indices_10, species_label)` tuples."""
    names = list(species_weights or SPECIES_NAMES)
    w = np.array([(species_weights or {}).get(s, 1.0) for s in names], float)
    w /= w.sum()
    rng = _rng(f"pop|{seed}")
    picks = rng.choice(len(names), size=n, p=w)
    vecs = np.zeros((n, N_DIMS), dtype=np.float32)
    cat_idx = np.zeros((n, N_CATS), dtype=np.int64)
    labels = []
    for i, k in enumerate(picks):
        sp = names[k]
        vi, ci = sample_genome(f"{seed}-{i}", sp)
        vecs[i] = vi
        cat_idx[i] = cats_to_indices(ci)
        labels.append(sp)
    if uncorrelated_frac > 0.0:
        u_mask = rng.random(n) < uncorrelated_frac
        if u_mask.any():
            uv, uc = sample_uncorrelated_genomes(int(u_mask.sum()), seed=f"{seed}-u")
            vecs[u_mask] = uv
            cat_idx[u_mask] = uc
            for idx_u in np.flatnonzero(u_mask):
                labels[int(idx_u)] = "uncorrelated"
    return vecs, cat_idx, labels


def sample_population(n: int, seed="pop", species_weights: dict | None = None) -> tuple[np.ndarray, list[str]]:
    """Backward-compatible `(vecs, labels)` population sampler."""
    vecs, _, labels = sample_population_genomes(n, seed=seed, species_weights=species_weights)
    return vecs, labels
