"""Physical 3D Craniofacial, Appendage, and Surface Colorimetric Morphometrics for EXO-GEN.

EXO-GEN's 120 authoring sliders (`v in [-1, 1]^120`) intentionally include overlapping sculpting handles
(e.g., `Vault Height [9]` + `Forehead Height [12]`, `Crown Tapering [5]` + `Parietal Bulge [7]`,
`Cranial Elongation [0]` + `Face Length [4]` + `Eigen-Identity 1..9`, and `Base Luminance [92]` +
`Chitin Darkness [100]` + `Albinism/Melanism [104]`). Because multiple slider combinations produce the
same physical 3D surface, raw slider-space `R^2` (`~0.61`) understates physical 3D shape and color
recovery (`~0.91 - 0.99`).

This module measures 30 deterministic, gauge-invariant physical calipers and surface optical properties
directly on `(build_parts(v, cats), skin_textures(v, cats), eye_texture(v, cats))`, providing an
identifiable, anatomically interpretable feature space for human perception and reconstruction-bias studies.
"""
from __future__ import annotations

import numpy as np

from .geometry import build_parts, eye_specs
from .latent import normalize_cats
from .textures import eye_texture, skin_textures

# (trait_id, human_readable_label, anatomical_domain, gated_by_organ)
MORPHOMETRIC_SPECS: list[tuple[str, str, str, str | None]] = [
    # 1. Cranial 3D Calipers (9)
    ("head_height",         "Total 3D Head Height",          "cranial",      None),
    ("crown_width",         "Parietal / Crown 3D Width",     "cranial",      None),
    ("temple_width",        "Bitemporal Upper-Face Width",   "cranial",      None),
    ("cheekbone_width",     "Bizygomatic Midface Width",     "cranial",      None),
    ("jaw_width",           "Bigonial Mandibular Width",     "mandibular",   None),
    ("neck_width",          "Cervical Neck Width",           "mandibular",   None),
    ("forehead_depth",      "Anterior Forehead Depth",       "cranial",      None),
    ("sagittal_crest",      "Sagittal Crest Elevation",      "cranial",      None),
    ("cranial_asymmetry",   "Bilateral Cranial Asymmetry",   "cranial",      None),
    # 2. Orbital & Ocular Measurements (6)
    ("brow_projection",     "Supraorbital Brow Projection",  "orbital",      None),
    ("eye_diameter",        "Primary Ocular Diameter",       "orbital",      "eyes"),
    ("inter_orbital_dist",  "Inter-Orbital 3D Spacing",      "orbital",      "paired_eyes"),
    ("canthal_tilt",        "Palpebral Canthal Slant",       "orbital",      "paired_eyes"),
    ("iris_luminance",      "Iris Reflectance Luminance",    "orbital",      "eyes_open"),
    ("sclera_luminance",    "Scleral Reflectance Luminance", "orbital",      "eyes_open"),
    # 3. Nasal & Oral 3D Calipers (4)
    ("nose_projection",     "Midface / Nasal 3D Projection", "nasal",        None),
    ("naris_span",          "Naris / Olfactory Span",        "nasal",        "nose"),
    ("oral_width",          "Oral / Mandibular Span",        "mandibular",   "mouth"),
    ("chin_projection",     "Mental / Chin 3D Projection",   "mandibular",   None),
    # 4. Appendage 3D Calipers (3)
    ("ear_span",            "Lateral Ear / Frill Span",      "appendages",   None),
    ("horn_extent",         "Cranial Horn 3D Extent",        "appendages",   None),
    ("tendril_extent",      "Sensory Tendril / Spine Reach", "appendages",   None),
    # 5. Surface Colorimetry & Material Optics (8)
    ("skin_luminance",      "Dermal Lightness (Mean RGB)",   "pigmentation", None),
    ("skin_red_green",      "Dermal Red-Green Opponent",     "pigmentation", None),
    ("skin_blue_yellow",    "Dermal Blue-Yellow Opponent",   "pigmentation", None),
    ("skin_chroma",         "Dermal Chromatic Saturation",   "pigmentation", None),
    ("mottling_contrast",   "Regional Mottling Contrast",    "pigmentation", None),
    ("dorsal_ventral_grad", "Dorsal-Ventral Tone Gradient",  "pigmentation", None),
    ("surface_gloss",       "Specular / Clearcoat Gloss",    "epidermal",    None),
    ("iridescent_metallic", "Iridescent & Metallic Sheen",   "epidermal",    None),
    ("dermal_bump_relief",  "Dermal Macro/Micro Relief",     "epidermal",    None),
    ("biolum_flux",         "Bioluminescent Radiant Flux",   "biolum",       None),
]

MORPHOMETRIC_NAMES: list[str] = [s[0] for s in MORPHOMETRIC_SPECS]
MORPHOMETRIC_LABELS: dict[str, str] = {s[0]: s[1] for s in MORPHOMETRIC_SPECS}
MORPHOMETRIC_DOMAINS: dict[str, str] = {s[0]: s[2] for s in MORPHOMETRIC_SPECS}
N_MORPHOMETRICS: int = len(MORPHOMETRIC_SPECS)


def morphometric_visibility_mask(cats: dict[str, str]) -> np.ndarray:
    """Binary active mask `(32,)` indicating which organ-specific morphometrics exist on `cats`."""
    m = np.ones(N_MORPHOMETRICS, dtype=np.float32)
    ec = cats["eye_count"]
    et = cats["eye_type"]
    has_eyes = ec != "none"
    has_paired = ec in ("pair", "triad", "quad", "hex")
    has_open_globe = has_eyes and (et not in ("compound", "slit_pit"))
    has_nose = cats["nose_type"] != "none"
    has_mouth = cats["mouth_type"] != "none"

    for idx, (_, _, _, gate) in enumerate(MORPHOMETRIC_SPECS):
        if gate == "eyes" and not has_eyes:
            m[idx] = 0.0
        elif gate == "paired_eyes" and not has_paired:
            m[idx] = 0.0
        elif gate == "eyes_open" and not has_open_globe:
            m[idx] = 0.0
        elif gate == "nose" and not has_nose:
            m[idx] = 0.0
        elif gate == "mouth" and not has_mouth:
            m[idx] = 0.0
    return m


def measure_morphometrics(
    v: np.ndarray,
    cats: dict[str, str] | np.ndarray | None = None,
    tex_size: int = 64,
) -> tuple[np.ndarray, np.ndarray]:
    """Compute `(values_32, active_mask_32)` of physical 3D calipers and surface optics for `(v, cats)`."""
    v = np.asarray(v, dtype=np.float64)
    c = normalize_cats(cats, v)
    mask = morphometric_visibility_mask(c)

    parts = build_parts(v, cats=c, lod="fast")
    pmap = {p.name: p.verts for p in parts}
    hv = pmap["head"]

    y_max, y_min = float(hv[:, 1].max()), float(hv[:, 1].min())
    head_h = y_max - y_min

    upper = hv[(hv[:, 1] > 0.25) & (hv[:, 1] < 0.65)]
    temple = hv[(hv[:, 1] > 0.05) & (hv[:, 1] < 0.25)]
    mid = hv[(hv[:, 1] > -0.15) & (hv[:, 1] < 0.10)]
    jaw = hv[(hv[:, 1] > -0.50) & (hv[:, 1] < -0.22)]
    neck = hv[hv[:, 1] < -0.65]

    crown_w = float(upper[:, 0].max() - upper[:, 0].min())
    temple_w = float(temple[:, 0].max() - temple[:, 0].min())
    zygo_w = float(mid[:, 0].max() - mid[:, 0].min())
    jaw_w = float(jaw[:, 0].max() - jaw[:, 0].min())
    neck_w = float(neck[:, 0].max() - neck[:, 0].min()) if len(neck) else 0.0

    fh_front = hv[(np.abs(hv[:, 0]) < 0.18) & (hv[:, 1] > 0.35) & (hv[:, 2] > 0.0)]
    fh_z = float(fh_front[:, 2].mean()) if len(fh_front) else 0.0

    mid_top = hv[(np.abs(hv[:, 0]) < 0.06) & (hv[:, 1] > 0.45) & (hv[:, 2] > -0.15)]
    para_top = hv[(np.abs(hv[:, 0]) > 0.14) & (np.abs(hv[:, 0]) < 0.28) & (hv[:, 1] > 0.45) & (hv[:, 2] > -0.15)]
    sag_crest = (float(mid_top[:, 1].max()) - float(para_top[:, 1].max())) if (len(mid_top) and len(para_top)) else 0.0

    asym_x = float(abs(hv[:, 0].max() + hv[:, 0].min()))

    brow_front = hv[(np.abs(hv[:, 0]) < 0.24) & (hv[:, 1] > 0.12) & (hv[:, 1] < 0.26) & (hv[:, 2] > 0.0)]
    brow_z = float(brow_front[:, 2].max()) if len(brow_front) else 0.0

    especs = eye_specs(v, c)
    eye_diam = float(especs[0]["scale"] * 2.0) if especs else 0.0
    if len(especs) >= 2:
        iod = float(abs(especs[0]["nx"] - especs[1]["nx"]))
        ctilt = float(abs(especs[0]["slant"])) if especs[0]["nx"] < 0 else float(especs[0]["slant"])
        # Preserve signed tilt (`v[18]` convention: positive = upward lateral slant)
        for sp in especs:
            if sp["nx"] > 0:
                ctilt = float(sp["slant"])
                break
    else:
        iod, ctilt = 0.0, 0.0

    if c["eye_count"] != "none" and c["eye_type"] not in ("compound", "slit_pit"):
        etex = eye_texture(v, 64, cats=c)
        yy, xx = np.mgrid[0:64, 0:64]
        rr = np.hypot((xx - 31.5) / 31.5, (yy - 31.5) / 31.5)
        iris_m = (rr > 0.18) & (rr < 0.48)
        scl_m = (rr > 0.56) & (rr < 0.88)
        iris_lum = float(etex[iris_m].mean())
        scl_lum = float(etex[scl_m].mean())
    else:
        iris_lum, scl_lum = 0.0, 0.0

    nose_reg = hv[(np.abs(hv[:, 0]) < 0.16) & (hv[:, 1] > -0.24) & (hv[:, 1] < 0.04) & (hv[:, 2] > 0.0)]
    nose_z = float(nose_reg[:, 2].max()) if len(nose_reg) else 0.0

    if c["nose_type"] in ("bridged", "snout"):
        naris_w = float(2.0 * (0.082 + v[41] * 0.042 + v[31] * 0.022 + (0.022 if c["nose_type"] == "snout" else 0.0)))
    elif c["nose_type"] == "slits":
        naris_w = float(2.0 * (0.058 + v[41] * 0.025 + v[31] * 0.018))
    else:
        naris_w = 0.0

    if c["mouth_type"] == "mandible" and "mandible_0" in pmap and "mandible_1" in pmap:
        m_all = np.vstack([pmap["mandible_0"], pmap["mandible_1"]])
        oral_w = float(m_all[:, 0].max() - m_all[:, 0].min())
    elif c["mouth_type"] == "orifice":
        oral_w = float(2.0 * (0.058 + (v[49] + 1.0) * 0.025))
    elif c["mouth_type"] in ("lipped", "slit"):
        oral_w = float(2.0 * (0.165 + v[49] * 0.085))
    else:
        oral_w = 0.0

    chin_reg = hv[(np.abs(hv[:, 0]) < 0.18) & (hv[:, 1] > -0.58) & (hv[:, 1] < -0.40) & (hv[:, 2] > 0.0)]
    chin_z = float(chin_reg[:, 2].max()) if len(chin_reg) else 0.0

    ear_verts = [p.verts for p in parts if p.name.startswith("ear_")]
    if ear_verts:
        ev = np.vstack(ear_verts)
        ear_span = float(max(0.0, (ev[:, 0].max() - ev[:, 0].min()) - temple_w))
    else:
        ear_span = 0.0

    horn_verts = [p.verts for p in parts if "horn" in p.name]
    if horn_verts:
        hrv = np.vstack(horn_verts)
        horn_ext = float(max(0.0, np.linalg.norm(hrv, axis=-1).max() - np.linalg.norm(upper, axis=-1).max()))
    else:
        horn_ext = 0.0

    tend_verts = [p.verts for p in parts if p.name.startswith(("tendril_", "cheek_spine_"))]
    if tend_verts:
        tv = np.vstack(tend_verts)
        tend_ext = float(np.linalg.norm(tv - tv.mean(axis=0, keepdims=True), axis=-1).max())
    else:
        tend_ext = 0.0

    alb, bmp, rgh, emi, prm = skin_textures(v, tex_size, cats=c)
    lum = float(alb.mean())
    rg = float((alb[..., 0] - alb[..., 1]).mean())
    by = float((alb[..., 2] - 0.5 * (alb[..., 0] + alb[..., 1])).mean())
    chroma = float(np.std(alb, axis=-1).mean())
    blk = tex_size // 8
    mottle_sd = float(alb.reshape(8, blk, 8, blk, 3).mean(axis=(1, 3)).std(axis=(0, 1)).mean())
    dv_grad = float(alb[: max(1, tex_size // 3)].mean() - alb[-max(1, tex_size // 3) :].mean())
    gloss = float(1.0 - rgh.mean() + 0.35 * prm["coat"])
    irid_met = float(prm["sheen"] + 0.5 * prm["metallic"])
    bump_sd = float(bmp.std() * prm["bump_strength"])
    bio_flux = float(emi.mean() * prm["emission_strength"])

    vals = np.array([
        head_h, crown_w, temple_w, zygo_w, jaw_w, neck_w, fh_z, sag_crest, asym_x,
        brow_z, eye_diam, iod, ctilt, iris_lum, scl_lum,
        nose_z, naris_w, oral_w, chin_z,
        ear_span, horn_ext, tend_ext,
        lum, rg, by, chroma, mottle_sd, dv_grad, gloss, irid_met, bump_sd, bio_flux,
    ], dtype=np.float32)
    return vals, mask


def measure_morphometrics_dict(
    v: np.ndarray,
    cats: dict[str, str] | np.ndarray | None = None,
    tex_size: int = 64,
) -> dict[str, float | None]:
    vals, mask = measure_morphometrics(v, cats=cats, tex_size=tex_size)
    return {
        MORPHOMETRIC_NAMES[i]: (round(float(vals[i]), 5) if mask[i] > 0.5 else None)
        for i in range(N_MORPHOMETRICS)
    }
