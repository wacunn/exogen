"""120-dimensional alien face space: dimension names, species priors, samplers.

Every value lives in [-1, 1]. A vector fully determines the mesh, textures and
materials, so (vector, render settings) -> image is a deterministic function.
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

# Dimension 110 only animates glow pulsing in the browser; it has no effect on a still image.
STILL_IMAGE_INERT_DIMS = {110}

# Dimensions that vary between individuals of one species (FaceGen-style identity);
# the rest are species-level macro traits.
INDIVIDUAL_DIMS = sorted({
    3, 4, 6, 11, 12, 13, 14,
    15, 16, 17, 18, 25, 26, 29,
    30, 31, 32, 34, 36, 37, 38, 39, 40, 41, 42, 44,
    45, 46, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59,
    60, 62, 63, 64,
    77, 79, 83,
    91, 92, 94, 95, 97, 98,
    111, 112, 113, 114, 115, 116, 117, 118, 119,
})


def hue_to_latent(deg: float) -> float:
    """Skin/biolum hue scale is monotonic and non-wrapping: -1 -> 0 deg (crimson) ... +1 -> 315 deg (violet)."""
    return float(np.clip(deg / 315.0 * 2.0 - 1.0, -1, 1))


def latent_to_hue(x: float) -> float:
    return (float(x) + 1.0) * 0.5 * 315.0


# Species priors: dim -> (low, high) uniform override applied after the Gaussian draw.
SPECIES = {
    "mixed": {},
    "spire": {  # Voss / Aether: elongated, four-eyed, bioluminescent
        0: (0.5, 0.95), 19: (0.3, 0.95), 60: (0.1, 0.55), 61: (0.45, 0.9), 69: (0.2, 0.8),
        90: (-0.08, 0.2), 105: (0.45, 0.95), 106: (0.05, 0.3)},
    "abyss": {  # Nyx: aquatic, tendrils, wet skin, finned ears
        15: (0.35, 0.85), 60: (0.35, 0.9), 65: (0.45, 0.95), 69: (0.5, 1.0), 70: (0.4, 0.95),
        84: (0.5, 0.95), 90: (0.18, 0.53), 105: (0.3, 0.9), 106: (0.15, 0.5)},
    "chitin": {  # Xith: armored, multi-eyed, metallic
        1: (0.4, 0.95), 19: (0.55, 1.0), 23: (0.5, 0.95), 60: (-0.4, 0.1), 76: (0.5, 0.95),
        86: (0.25, 0.8), 89: (0.3, 0.9), 90: (-0.62, -0.2)},
    "horned": {  # Krall / Drak: horned, ridged, heavy brow, warm hues
        8: (0.35, 0.9), 24: (0.4, 0.95), 60: (0.1, 0.55), 61: (0.1, 0.6), 66: (0.45, 1.0),
        67: (-0.4, 0.7), 68: (0.3, 0.95), 45: (0.3, 0.85), 90: (-0.96, -0.72), 105: (0.2, 0.7),
        106: (-0.9, -0.68)},
    "grey": {  # classic grey: huge dark eyes, vaulted skull, vestigial nose/mouth, no ears
        15: (0.75, 1.0), 23: (0.8, 1.0), 9: (0.5, 1.0), 0: (0.1, 0.5), 30: (-1.0, -0.6),
        33: (-1.0, -0.6), 39: (-1.0, -0.5), 48: (-1.0, -0.6), 55: (-1.0, -0.6), 49: (-0.9, -0.4),
        46: (-0.8, -0.3), 45: (-0.9, -0.4), 60: (-1.0, -0.9), 66: (-1.0, -0.5), 69: (-1.0, -0.5),
        91: (-1.0, -0.6), 92: (-0.2, 0.4), 105: (-1.0, -0.4), 18: (0.3, 0.8)},
    "mantid": {  # insectoid: faceted slanted eyes, split mandible, plated green shell
        27: (0.6, 1.0), 15: (0.5, 1.0), 18: (0.5, 1.0), 23: (0.6, 1.0), 47: (0.6, 1.0),
        45: (-0.9, -0.3), 76: (0.4, 0.9), 89: (0.4, 0.95), 90: (-0.45, -0.25), 91: (0.2, 0.8),
        60: (-1.0, -0.8), 5: (0.3, 0.8), 66: (-1.0, -0.4)},
    "cephalo": {  # cephalopod: dense long tendrils, slit pupils, wet violet skin
        69: (0.6, 1.0), 70: (0.6, 1.0), 21: (0.6, 1.0), 84: (0.6, 1.0), 90: (0.6, 0.95),
        0: (0.3, 0.8), 60: (-1.0, -0.85), 102: (0.2, 0.8), 105: (0.2, 0.8), 106: (0.4, 0.9),
        30: (-0.8, -0.3), 49: (-0.9, -0.4)},
    "saurian": {  # reptilian: scaled, snouted, slit pupils, olive-green
        75: (0.5, 1.0), 33: (0.4, 0.9), 21: (0.6, 1.0), 24: (0.3, 0.8), 90: (-0.55, -0.25),
        60: (-1.0, -0.7), 73: (0.2, 0.8), 13: (0.2, 0.7), 102: (-0.2, 0.6), 66: (-1.0, -0.2)},
}
SPECIES_NAMES = list(SPECIES)

# Discrete appendages (horns, brow horns, cheek spines, tendrils) appear only above a threshold;
# shift their prior down so species that don't specify them only occasionally sprout them.
APPENDAGE_OFFSET = np.zeros(N_DIMS)
APPENDAGE_OFFSET[[66, 68, 72, 69]] = -0.45
APPENDAGE_OFFSET[105] = -0.35  # bioluminescence likewise


def _rng(seed) -> np.random.Generator:
    h = hashlib.sha256(str(seed).encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


def sample(seed, species: str = "mixed", spread: float = 0.48) -> np.ndarray:
    """Deterministic draw: Gaussian base (sd=spread, clipped) plus species overrides."""
    rng = _rng(f"{seed}|{species}")
    v = rng.normal(0.0, spread, N_DIMS) + APPENDAGE_OFFSET
    v = np.clip(v, -1, 1)
    for dim, (lo, hi) in SPECIES[species].items():
        v[dim] = lo + rng.random() * (hi - lo)
    return v.astype(np.float32)


def sample_individual(base: np.ndarray, seed, identity_sd: float = 0.46, species_sd: float = 0.10) -> np.ndarray:
    """A new individual of the same species as `base`: identity dims vary strongly, macro traits stay close."""
    rng = _rng(f"ind|{seed}")
    z = rng.normal(0.0, 1.0, N_DIMS)
    v = base.astype(np.float64) + z * species_sd
    idx = np.array(INDIVIDUAL_DIMS)
    v[idx] = base[idx] * 0.35 + z[idx] * identity_sd
    return np.clip(v, -1, 1).astype(np.float32)


def sample_population(n: int, seed="pop", species_weights: dict | None = None) -> tuple[np.ndarray, list[str]]:
    """n vectors with species drawn from species_weights (default: uniform over all species)."""
    names = list(species_weights or SPECIES_NAMES)
    w = np.array([(species_weights or {}).get(s, 1.0) for s in names], float)
    w /= w.sum()
    rng = _rng(f"pop|{seed}")
    picks = rng.choice(len(names), size=n, p=w)
    vecs = np.stack([sample(f"{seed}-{i}", names[k]) for i, k in enumerate(picks)])
    return vecs, [names[k] for k in picks]
