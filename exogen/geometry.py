"""Hybrid (120-D continuous + 10 categorical) -> 3D parts as numpy arrays.

Coordinates use EXO-GEN's studio convention: +x right, +y up, +z toward the viewer.
UV convention on the head sphere: u = 0.5 is the front face centerline (+z),
u = 0 / 1 is the posterior cranial seam (-z), and v = 1 is the crown (+y).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import numpy as np

from .expressions import expression_channels, expression_pose_delta, is_neutral_expr
from .latent import normalize_cats


@dataclass
class Part:
    name: str
    verts: np.ndarray          # (N, 3) float
    faces: list                # list of index tuples (tris or quads)
    uvs: np.ndarray | None     # (N, 2) per-vertex UVs, or None
    material: str              # "skin" | "skin_tube" | "eye" | "horn"
    loop_uvs: np.ndarray | None = None  # (total corners, 2) per-corner UVs; used when seams are welded
    closed: bool = False       # True for welded UV spheres (orientation already consistent)
    smooth: bool = True
    extra: dict = field(default_factory=dict)


def _g2(x, y, cx, cy, sx, sy):
    return np.exp(-0.5 * (((x - cx) / sx) ** 2 + ((y - cy) / sy) ** 2))


def _smoothstep(edge0, edge1, x):
    t = np.clip((x - edge0) / (edge1 - edge0 + 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@lru_cache(maxsize=8)
def _uv_sphere(ws: int, hs: int, foveated: bool = True):
    """Foveated unit sphere with posterior seam (u=0/1 at -z, u=0.5 at +z front face), welded once."""
    raw, uvs, faces = _uv_sphere_raw(ws, hs, foveated=foveated)
    keys = np.round(raw, 6) + 0.0
    _, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inv = np.asarray(inv).ravel()
    loop_uv = np.concatenate([uvs[list(f)] for f in faces])
    welded = [tuple(int(i) for i in inv[list(f)]) for f in faces]
    return raw[first], loop_uv, welded


def _uv_sphere_raw(ws: int, hs: int, foveated: bool = True):
    u_lin = np.linspace(0.0, 1.0, ws + 1)
    v_lin = np.linspace(0.0, 1.0, hs + 1)
    if foveated:
        # Concentrate ~2.2x more vertices across the front face (u ~ 0.5, th ~ pi/2) for crisp eyelids/nostrils/lips
        phi = 2.0 * np.pi * u_lin - 0.28 * np.sin(2.0 * np.pi * (u_lin - 0.5))
        th = np.pi * v_lin + 0.16 * np.sin(2.0 * np.pi * v_lin)
    else:
        phi = 2.0 * np.pi * u_lin
        th = np.pi * v_lin

    TH, PH = np.meshgrid(th, phi, indexing="ij")
    x = -np.sin(PH) * np.sin(TH)
    y = np.cos(TH)
    z = -np.cos(PH) * np.sin(TH)
    verts = np.stack([x, y, z], -1).reshape(-1, 3)
    # Exact spherical UVs matching (nx, ny, nz) so 3D spherical textures align pixel-for-pixel
    uvs = np.stack([PH / (2.0 * np.pi), 1.0 - TH / np.pi], -1).reshape(-1, 2)
    faces = []
    W = ws + 1
    for iy in range(hs):
        for ix in range(ws):
            a, b = iy * W + ix + 1, iy * W + ix
            c, d = (iy + 1) * W + ix, (iy + 1) * W + ix + 1
            if iy == 0:
                faces.append((b, c, d))
            elif iy == hs - 1:
                faces.append((a, b, d))
            else:
                faces.append((a, b, c, d))
    return verts, uvs, faces


def _noise3(x, y, z):
    return (np.sin(x * 3.1 + np.cos(y * 2.7)) * np.cos(z * 2.9 + np.sin(x * 2.3)) * 0.5
            + np.sin(x * 7.3 - z * 6.1) * np.sin(y * 6.7 + x * 4.9) * 0.25
            + np.cos(x * 13.7 + y * 12.3 - z * 11.9) * 0.125)


def eye_specs(v: np.ndarray, cats: dict[str, str] | None = None) -> list[dict]:
    """Return anatomical eye descriptors for 0, 1, 2, 3, 4, or 6 eyes."""
    cats = normalize_cats(cats, v)
    ec = cats["eye_count"]
    if ec == "none":
        return []

    eye_x = 0.27 + v[16] * 0.085
    eye_y = 0.115
    base_s = 0.90 + v[15] * 0.42
    slant = v[18]

    if ec == "cyclops":
        return [dict(name="eye_cyclops", nx=0.0, ny=eye_y + 0.03, scale=base_s * 1.32, slant=0.0, role="cyclops")]

    if ec == "hex":
        # Crisp 6-eye arachnid/mantid arc: inner primary pair, upper-mid pair, and lateral pair
        p_x = max(0.16, eye_x * 0.74)
        specs = []
        for i, side in enumerate((-1, 1)):
            specs.append(dict(name=f"eye_primary_{i}", nx=side * p_x, ny=eye_y - 0.01, scale=base_s * 0.88, slant=side * slant, role="primary"))
            specs.append(dict(name=f"eye_secondary_{i}", nx=side * (p_x + 0.14), ny=eye_y + 0.145, scale=base_s * 0.68, slant=side * slant * 0.85, role="secondary"))
            specs.append(dict(name=f"eye_cluster_{i}", nx=side * (p_x + 0.25), ny=eye_y - 0.02, scale=base_s * 0.56, slant=side * slant * 1.1, role="cluster"))
        return specs

    specs = []
    for i, side in enumerate((-1, 1)):
        specs.append(dict(
            name=f"eye_primary_{i}",
            nx=side * eye_x,
            ny=eye_y,
            scale=base_s,
            slant=side * slant,
            role="primary",
        ))

    if ec == "quad":
        sec_s = base_s * (0.68 + 0.16 * max(0.0, (v[19] + 1.0) * 0.5))
        for i, side in enumerate((-1, 1)):
            specs.append(dict(
                name=f"eye_secondary_{i}",
                nx=side * min(0.54, eye_x * 1.12),
                ny=eye_y + 0.175,
                scale=sec_s,
                slant=side * slant * 0.85,
                role="secondary",
            ))

    if ec == "triad":
        tert_s = base_s * (0.66 + 0.20 * max(0.0, (v[20] + 1.0) * 0.5))
        specs.append(dict(
            name="eye_tertiary",
            nx=0.0,
            ny=eye_y + 0.215,
            scale=tert_s,
            slant=0.0,
            role="tertiary",
        ))
    return specs


def _deform_cranium_and_bust(v: np.ndarray, cats: dict[str, str], nx: np.ndarray, ny: np.ndarray, nz: np.ndarray):
    """Evaluate macro cranium, jaw, cheeks, bust/neck, dermal relief, and eigen-harmonics at arbitrary sphere dirs."""
    absx = np.abs(nx)
    sgn = np.sign(nx)
    front = np.maximum(0.0, nz)
    back = np.maximum(0.0, -nz)

    cran_elong, occ_crest, sag_ridge, temp_w, face_len = v[0], v[1], v[2], v[3], v[4]
    crown_taper, skull_asym, par_bulge, cran_ridges, vault_h = v[5], v[6], v[7], v[8], v[9]
    occ_prot, fore_slope, fore_h, temp_hollow, robust = v[10], v[11], v[12], v[13], v[14]
    jaw_w, chin_proj, mand_split = v[45], v[46], v[47]
    cheek_prom, cheek_h, buccal, jaw_angle = v[51], v[52], v[53], v[54]
    chin_w, chin_h, neck_thick = v[56], v[57], v[59]
    crest_serr, lat_flanges = v[73], v[74]
    chitin, furrow, nodules, sub_ridges, wrinkles, armor = v[76], v[77], v[80], v[82], v[83], v[89]
    eig = v[111:120]

    y_scale = 1.06 + cran_elong * 0.14 + face_len * 0.11

    x = nx * (0.76 + temp_w * 0.12 + robust * 0.05)
    y = ny * y_scale
    # Restrict occ_prot strictly to posterior cranium (nz < 0) so front face never swallows the eyes
    z = nz * (0.84 + robust * 0.04) - back * (occ_prot * 0.18)

    # --- Cranial vault (C1-smooth upper hemisphere ramp)
    top_f = _smoothstep(-0.04, 0.92, ny)
    top = ny > -0.04
    y += top_f * (0.14 + vault_h * 0.24 + fore_h * 0.10)
    x *= 1.0 + top_f * (par_bulge * 0.18 - crown_taper * 0.22)
    z -= top_f * fore_slope * 0.15 * (0.35 + 0.65 * front)
    z -= back * top_f * (0.18 + cran_elong * 0.28 + max(0.0, occ_prot) * 0.16)

    center = np.exp(-((absx / 0.13) ** 2))
    serr = np.maximum(0.0, np.sin(nz * 22.0 + ny * 10.0)) * crest_serr * 0.085 if crest_serr > 0.05 else 0.0
    crest = (sag_ridge * 0.13 + occ_crest * 0.15 * back + serr) * top_f * center
    y += np.where(top, np.maximum(-0.04, crest), 0.0)
    z += np.where(top, np.maximum(-0.04, crest * nz * 0.65), 0.0)

    # Temporal line & temple hollowing
    temp_m = _g2(absx, ny, 0.62, 0.32, 0.17, 0.18)
    x -= np.where(top, sgn * temp_m * (0.018 + temp_hollow * 0.065), 0.0)
    if abs(cran_ridges) > 0.05:
        ridge = np.sin(absx * 25.0 + ny * 8.5) * top_f * cran_ridges * 0.030
        x += nx * ridge
        z += nz * ridge

    # --- Lateral flanges
    if abs(lat_flanges) > 0.05:
        fm = _g2(absx, ny, 0.78, -0.04, 0.18, 0.34) * (1.0 - front * 0.65)
        x += sgn * fm * lat_flanges * 0.16
        z -= fm * max(0.0, lat_flanges) * 0.10

    # --- Lower face, jaw, chin (C2-smooth ramp across ny=0 so zero equatorial crease ever appears)
    low = _smoothstep(0.10, -0.12, ny)
    low_f = _smoothstep(0.08, -0.88, ny)
    x *= 1.0 - low_f * (0.31 - jaw_w * 0.18 - robust * 0.06)

    hollow = _g2(absx, ny, 0.43, -0.25, 0.16, 0.16) * front * low
    x -= sgn * hollow * (0.024 + buccal * 0.085)
    z -= hollow * (0.020 + buccal * 0.070)

    chin_span = 0.17 + chin_w * 0.08
    chin = _g2(absx, ny, 0.0, -0.52 - chin_h * 0.03, chin_span, 0.105) * front * low
    z += chin * (0.085 + chin_proj * 0.135 + robust * 0.04)
    y -= chin * (0.03 + chin_h * 0.07 + chin_proj * 0.03)

    if cats["mouth_type"] == "mandible" or mand_split > 0.05:
        split_amt = max(0.45, (mand_split + 1.0) * 0.5) if cats["mouth_type"] == "mandible" else mand_split
        z -= _g2(absx, ny, 0.0, -0.49, 0.048, 0.13) * front * low * split_amt * 0.14

    jc = _g2(absx, ny, 0.54, -0.37, 0.15, 0.12) * low
    x += sgn * jc * (0.015 + jaw_angle * 0.095 + robust * 0.03)
    z += jc * jaw_angle * 0.030

    # --- Zygomatic arch / cheekbones
    cm = _g2(absx, ny, 0.46, -0.035 + cheek_h * 0.08, 0.19, 0.125) * (0.42 + 0.58 * front)
    x += sgn * cm * (0.065 + cheek_prom * 0.12)
    z += cm * (0.045 + cheek_prom * 0.095)

    # --- True cylindrical portrait neck & bust (eliminates south-pole turnip pinching)
    horiz_r = np.hypot(nx, nz)
    ux = np.where(horiz_r > 1e-6, nx / np.maximum(horiz_r, 1e-6), 0.0)
    uz = np.where(horiz_r > 1e-6, nz / np.maximum(horiz_r, 1e-6), -1.0)
    bust = cats["bust_type"]

    neck_start = -0.53
    nt = np.clip((-ny - (-neck_start)) / (1.0 + neck_start), 0.0, 1.0)
    blend = _smoothstep(0.0, 0.58, nt)
    # Close bottom cap cleanly below camera frame so mesh remains manifold
    cap_taper = 1.0 - 0.88 * _smoothstep(0.92, 1.0, nt)

    if bust == "stalk":
        nr = 0.21 + neck_thick * 0.055 + robust * 0.02
        sh_w = (nr + (nt ** 2.6) * 0.34) * cap_taper
        sh_d = (nr * 0.92 + (nt ** 2.6) * 0.22) * cap_taper
        ty = -0.60 * y_scale - nt * 0.88
        ring_wave = np.sin(nt * 34.0) * 0.008 * (1.0 - nt * 0.5)
        tx = ux * (sh_w + ring_wave)
        tz = uz * (sh_d + ring_wave) - 0.12 * blend
    elif bust == "cowl":
        nr = 0.42 + neck_thick * 0.08 + robust * 0.04 + max(0.0, lat_flanges) * 0.08
        sh_w = (nr + (nt ** 1.55) * 0.62) * cap_taper
        sh_d = (nr * 0.88 + (nt ** 1.8) * 0.34) * cap_taper
        ty = -0.56 * y_scale - nt * 0.86
        cowl_ridge = np.cos(ux * 3.2) * 0.025 * (1.0 - front * 0.5)
        tx = ux * sh_w
        tz = uz * (sh_d + cowl_ridge) - 0.08 * blend
    else:  # "humanoid" or "gilled"
        nr = 0.31 + neck_thick * 0.075 + robust * 0.03
        # Elliptical neck flaring into trapezius & clavicles
        trap_w = (nt ** 1.95) * 0.56
        trap_d = (nt ** 2.2) * 0.26
        sh_w = (nr + trap_w) * cap_taper
        sh_d = (nr * 0.90 + trap_d) * cap_taper
        ty = -0.58 * y_scale - nt * 0.86
        # Sternocleidomastoid (SCM) muscle cords + suprasternal throat hollow
        scm_path = 0.34 * (1.0 - nt * 0.72)
        scm = np.exp(-(((np.abs(ux) - scm_path) / 0.15) ** 2)) * np.maximum(0.0, uz) * np.sin(nt * np.pi) * 0.036
        notch = _g2(ux, nt, 0.0, 0.62, 0.16, 0.16) * np.maximum(0.0, uz) * 0.032
        clav = _g2(np.abs(ux), nt, 0.55, 0.74, 0.28, 0.08) * np.maximum(0.0, uz) * 0.028
        gill_cut = 0.0
        if bust == "gilled":
            gill_zone = _g2(np.abs(ux), nt, 0.78, 0.38, 0.22, 0.22) * (0.3 + 0.7 * np.maximum(0.0, uz))
            gill_cut = gill_zone * np.sin(nt * 46.0) * 0.032
        tx = ux * (sh_w - gill_cut * 0.7)
        tz = uz * sh_d + scm + clav - notch - gill_cut * 0.4 - 0.10 * blend

    # Submental tuck under the chin so jawline casts a crisp portrait shadow onto the neck
    submental = _g2(absx, ny, 0.0, -0.58, 0.24, 0.065) * front
    z -= submental * 0.045

    x = x * (1.0 - blend) + tx * blend
    y = y * (1.0 - blend) + ty * blend
    z = z * (1.0 - blend) + tz * blend

    # --- Tympanic ear membrane sculpted into temporal cranium when ear_type == "tympanic"
    if cats["ear_type"] == "tympanic":
        ear_s = 0.085 + (v[60] + 1.0) * 0.035
        ear_cy = 0.03 + v[63] * 0.10
        side_m = (absx > 0.55).astype(float)
        d_tymp = np.hypot((ny - ear_cy) / ear_s, (nz + 0.05) / (ear_s * 0.82))
        ring = np.exp(-(((d_tymp - 1.0) / 0.18) ** 2)) * side_m
        drum = _smoothstep(0.95, 0.25, d_tymp) * side_m
        x += sgn * (ring * 0.024 - drum * 0.028)

    # --- Epidermal macro-relief (smooth sin^2 plates so no C0 ridge cusps)
    if cats["integument"] == "carapace" or chitin > 0.35 or armor > 0.35:
        c_amt = max(0.35 if cats["integument"] == "carapace" else 0.0, max(0.0, chitin) * 0.5 + max(0.0, armor) * 0.45)
        pb = c_amt * 0.032 * (np.cos(ny * 12.0 + absx * 3.8) * 0.5 + 0.5) ** 2
        x += nx * pb
        z += nz * pb
    if abs(furrow) > 0.08 or abs(sub_ridges) > 0.08:
        d = _noise3(nx * 2.2, ny * 2.2, nz * 2.2) * (furrow * 0.024 + sub_ridges * 0.024)
        x += nx * d
        y += ny * d
        z += nz * d
    if nodules > 0.1:
        nod = np.maximum(0.0, np.sin(nx * 19.0) * np.cos(ny * 19.0) * np.sin(nz * 19.0)) ** 3 * nodules * 0.040
        x += nx * nod
        y += ny * nod
        z += nz * nod
    if wrinkles > 0.08:
        wm = (front > 0.25) & (ny > 0.16) & (ny < 0.56)
        z += np.where(wm, np.sin(ny * (44.0 + wrinkles * 34.0)) * wrinkles * 0.009 * front, 0.0)

    # --- 9 Eigen-Identity harmonics
    e = eig
    ed = (e[0] * np.sin(ny * 5.0) * np.cos(absx * 4.0) * 0.022
          + e[1] * np.cos(nz * 6.0) * np.sin(ny * 3.0) * 0.020
          + e[2] * np.sin(absx * 9.0 + ny * 4.0) * 0.017
          + e[3] * np.cos(ny * 8.0 - nz * 5.0) * 0.017
          + e[4] * np.sin(nx * 7.0 * nz) * 0.014
          + e[5] * np.cos((absx + ny) * 10.0) * 0.013
          + e[6] * np.sin((ny - nz) * 9.0) * 0.013
          + e[7] * np.cos(absx * 12.0) * np.sin(nz * 6.0) * 0.011
          + e[8] * np.sin(ny * 11.0) * 0.011)
    x += nx * ed
    y += ny * ed
    z += nz * ed
    x += skull_asym * 0.028 * np.sin(ny * 3.5) * (1.0 - blend * 0.8)

    return x, y, z


def _eval_surface_point(v: np.ndarray, cats: dict[str, str], dx: float, dy: float, dz: float) -> np.ndarray:
    """Evaluate exact 3D point on the deformed cranial/bust base at direction `(dx, dy, dz)`."""
    nrm = float(np.hypot(np.hypot(dx, dy), dz)) or 1.0
    nx = np.array([dx / nrm])
    ny = np.array([dy / nrm])
    nz = np.array([dz / nrm])
    x, y, z = _deform_cranium_and_bust(v, cats, nx, ny, nz)
    return np.array([float(x[0]), float(y[0]), float(z[0])])


def _sculpt_mid_and_lower_face(v: np.ndarray, cats: dict[str, str], nx, ny, nz, x, y, z):
    """Sculpt brows, nose_type, gills, and mouth_type before socket/eyelid carving."""
    absx = np.abs(nx)
    sgn = np.sign(nx)
    front = np.maximum(0.0, nz)
    F = front * _smoothstep(0.08, 0.30, front)

    orb_depth, eye_slant = v[17], v[18]
    brow_over, brow_h, brow_arch, tear = v[24], v[25], v[26], v[29]
    nose_h, nostril_w, olf_pit, snout, septum = v[30], v[31], v[32], v[33], v[34]
    gills, nose_len, bridge_w, tip_up, tip_proj = v[35], v[36], v[37], v[38], v[39]
    bridge_bump, nostril_flare, tip_w, nose_crest, nasolabial = v[40], v[41], v[42], v[43], v[44]
    upper_lip, mouth_w, mouth_slant, lower_lip, philtrum = v[48], v[49], v[50], v[55], v[58]
    robust = v[14]

    specs = eye_specs(v, cats)
    eye_x = 0.27 + v[16] * 0.085
    eye_y = 0.115

    # --- Supraorbital brow ridge (adapts to eye_count)
    if cats["eye_count"] == "none":
        # Subtle fused vestigial orbital plate depression under continuous skin
        vest = _g2(absx, ny, eye_x, eye_y, 0.14, 0.08) * F
        z -= vest * (0.045 + max(0.0, orb_depth) * 0.04)
        z += _g2(absx, ny, eye_x * 0.9, eye_y + 0.11 + brow_h * 0.04, 0.22, 0.06) * F * (0.045 + brow_over * 0.08)
    elif cats["eye_count"] == "cyclops":
        arch = np.exp(-((absx / 0.22) ** 2)) * brow_arch * 0.05
        by = eye_y + 0.19 + brow_h * 0.045 + arch
        z += _g2(absx, ny, 0.0, by, 0.28, 0.065) * F * (0.075 + brow_over * 0.11 + robust * 0.04)
    else:
        top_eye_y = max(s["ny"] for s in specs)
        slant = (absx - eye_x) * eye_slant * 0.18
        arch = np.exp(-(((absx - eye_x * 1.02) / 0.15) ** 2)) * brow_arch * 0.055
        by = top_eye_y + 0.125 + brow_h * 0.045 + arch
        z += _g2(absx, ny - slant * 0.45, eye_x * 0.92, by, 0.21, 0.058) * F * (0.068 + brow_over * 0.11 + robust * 0.035)
        # Glabellar furrow between heavy brows
        if brow_over > 0.1:
            z -= _g2(absx, ny, 0.0, by - 0.03, 0.032, 0.055) * F * brow_over * 0.032

    if cats["eye_count"] not in ("none", "cyclops") and abs(tear) > 0.03:
        # Tear trough / infraorbital groove running obliquely from medial canthus
        tt_y = eye_y - 0.095 - np.maximum(0.0, absx - eye_x * 0.55) * 0.18
        z -= _g2(absx, ny, eye_x * 0.82, tt_y, 0.095, 0.032) * F * (0.015 + tear * 0.045)

    # --- Nose & Olfactory Anatomy (4 categorical bauplans)
    ntype = cats["nose_type"]
    tip_y = -0.145 - nose_len * 0.065

    if ntype == "slits":
        # Streamlined flat/slightly ridged nasal plate with crisp oblique recessed nostril slits
        slit_x = 0.058 + nostril_flare * 0.025 + nostril_w * 0.018
        slit_cy = -0.09 - nose_len * 0.05
        # Oblique coordinate along slit axis
        dx_s = absx - slit_x
        dy_s = ny - slit_cy
        u_along = dx_s * 0.55 + dy_s * 0.83
        u_perp = -dx_s * 0.83 + dy_s * 0.55
        slit_len = 0.048 + max(-0.015, nose_len * 0.018)
        slit_w_s = 0.011 + (nostril_w + 1.0) * 0.007
        pit = np.exp(-0.5 * ((u_along / slit_len) ** 2 + (u_perp / slit_w_s) ** 2)) * F
        rim = np.exp(-0.5 * ((u_along / (slit_len * 1.25)) ** 2 + ((np.abs(u_perp) - slit_w_s * 1.6) / (slit_w_s * 0.9)) ** 2)) * F
        z -= pit * (0.065 + (olf_pit + 1.0) * 0.045)
        z += rim * 0.022

    elif ntype in ("bridged", "snout"):
        is_snout = ntype == "snout"
        snout_boost = (0.14 + max(0.0, snout) * 0.12) if is_snout else max(0.0, snout) * 0.09
        bridge_cy = (0.075 + tip_y) * 0.5
        bridge_sx = (0.095 if is_snout else 0.058) + bridge_w * 0.032

        # Dorsum / bridge + aquiline bump + nasal crest
        dorsum = _g2(absx, ny, 0.0, bridge_cy, bridge_sx, 0.145 + nose_len * 0.038) * F
        z += dorsum * (0.082 + nose_h * 0.105 + nose_crest * 0.050 + snout_boost * 0.75)
        z += _g2(absx, ny, 0.0, bridge_cy + 0.025, bridge_sx * 0.80, 0.048) * F * bridge_bump * 0.065

        # Broad rostrum projection for snout bauplan integrating upper jaw
        if is_snout:
            rostrum = _g2(absx, ny, 0.0, -0.22, 0.22 + bridge_w * 0.05, 0.17) * F
            z += rostrum * (0.11 + (snout + 1.0) * 0.085)

        # Nasal tip
        tip_sx = 0.064 + tip_w * 0.038 + (0.025 if is_snout else 0.0)
        tip = _g2(absx, ny, 0.0, tip_y, tip_sx, 0.056) * F
        z += tip * (0.095 + tip_proj * 0.115 + snout_boost)
        y += tip * (tip_up * 0.062)

        # Alar nostril wings + crisp alar-facial crease
        wing_x = 0.082 + nostril_flare * 0.042 + nostril_w * 0.022 + (0.022 if is_snout else 0.0)
        wing_y = tip_y - 0.014
        wing = _g2(absx, ny, wing_x, wing_y, 0.042 + nostril_flare * 0.016, 0.038) * F
        z += wing * (0.048 + (nostril_flare + 1.0) * 0.032)
        x += sgn * wing * (0.015 + (nostril_flare + 1.0) * 0.022)
        # Alar-facial groove (sharp crease separating nostril wing from cheek)
        alar_groove = _g2(absx, ny, wing_x + 0.036, wing_y + 0.005, 0.016, 0.040) * F
        z -= alar_groove * 0.034

        # Recessed dark nostril cavities + columella septum
        naris_x = wing_x * 0.72
        naris_y = tip_y - 0.030 + tip_up * 0.018
        naris = _g2(absx, ny, naris_x, naris_y, 0.024 + (nostril_w + 1.0) * 0.012, 0.020) * F
        z -= naris * (0.068 + (olf_pit + 1.0) * 0.048)
        y += naris * 0.018  # tuck nostril cavity upward under tip

        sept = _g2(absx, ny, 0.0, tip_y - 0.032, 0.020, 0.034) * F
        z += sept * (0.032 + septum * 0.042)
        y -= sept * (0.012 + septum * 0.028)

    # Cheek breathing gills (continuous dim 35)
    if gills > 0.10:
        gz = _g2(absx, ny, 0.38, -0.18, 0.11, 0.12) * F
        z -= gz * np.sin(ny * 68.0 + absx * 12.0) * gills * 0.032

    # Nasolabial fold (only when nose or mouth is present, or explicitly positive)
    if (cats["mouth_type"] != "none" or cats["nose_type"] in ("bridged", "snout")) and nasolabial > -0.2:
        nl_amt = max(0.0, (nasolabial + 0.25) * 0.8)
        fold_x = 0.12 + np.maximum(0.0, -0.11 - ny) * 0.34
        z -= _g2(absx, ny, fold_x, -0.25, 0.022, 0.11) * F * nl_amt * 0.042

    # --- Oral Anatomy (5 categorical bauplans)
    mtype = cats["mouth_type"]
    mouth_span = 0.165 + mouth_w * 0.085
    arch_curve = ((absx / max(0.08, mouth_span)) ** 2) * mouth_slant * 0.065
    mouth_cy = -0.355 + arch_curve
    horiz_gate = _smoothstep(mouth_span * 1.18, mouth_span * 0.72, absx) * F

    if mtype == "lipped":
        # Philtral groove + twin philtral columns + Cupid's bow
        if ntype in ("bridged", "snout", "slits"):
            phil_cy = (tip_y - 0.035 + mouth_cy + 0.025) * 0.5
            phil_groove = _g2(absx, ny, 0.0, phil_cy, 0.024, 0.052) * F
            phil_cols = _g2(absx, ny, 0.032, phil_cy, 0.012, 0.050) * F
            p_amt = 0.022 + (philtrum + 1.0) * 0.022
            z -= phil_groove * p_amt
            z += phil_cols * (p_amt * 0.55)

        cupid = -0.008 * np.exp(-((absx / 0.028) ** 2)) + 0.006 * np.exp(-(((absx - 0.036) / 0.024) ** 2))
        ul_y = mouth_cy + 0.022 + cupid
        ll_y = mouth_cy - 0.028

        ul_profile = np.exp(-0.5 * (((ny - ul_y) / 0.022) ** 2)) * horiz_gate
        ll_profile = np.exp(-0.5 * (((ny - ll_y) / 0.026) ** 2)) * _smoothstep(mouth_span * 1.05, mouth_span * 0.62, absx) * F
        # Crisp recessed oral fissure + pinched lip parting crease
        seam = np.exp(-0.5 * (((ny - mouth_cy) / 0.0085) ** 2)) * _smoothstep(mouth_span * 1.06, mouth_span * 0.82, absx) * F
        # Oral commissure corner dimples
        comm = _g2(absx, ny, mouth_span * 0.98, mouth_cy, 0.024, 0.020) * F
        # Mentolabial sulcus between lower lip and chin
        mento = _g2(absx, ny, 0.0, mouth_cy - 0.072, mouth_span * 0.65, 0.022) * F

        z += ul_profile * (0.048 + (upper_lip + 1.0) * 0.038)
        z += ll_profile * (0.052 + (lower_lip + 1.0) * 0.042)
        z -= seam * 0.095
        z -= comm * 0.038
        z -= mento * 0.028

    elif mtype == "slit":
        # Taut lipless dermal fissure with subtle muscular rim
        seam = np.exp(-0.5 * (((ny - mouth_cy) / 0.009) ** 2)) * horiz_gate
        rim = np.exp(-0.5 * (((np.abs(ny - mouth_cy) - 0.016) / 0.010) ** 2)) * horiz_gate
        z -= seam * 0.075
        z += rim * 0.014

    elif mtype == "mandible":
        # Deep central oral cavity flanked by raised mandibular sockets
        cav = _g2(absx, ny, 0.0, -0.37, 0.075 + max(0.0, mouth_w) * 0.03, 0.075) * F
        ridge = _g2(absx, ny, 0.12 + max(0.0, mouth_w) * 0.03, -0.37, 0.045, 0.085) * F
        z -= cav * 0.135
        z += ridge * 0.048

    elif mtype == "orifice":
        # Circular/pleated cephalopod-style muscular oral ring
        rad_r = 0.058 + (mouth_w + 1.0) * 0.025
        d_or = np.hypot(absx / rad_r, (ny + 0.36) / (rad_r * 0.92))
        ang_or = np.arctan2(ny + 0.36, nx)
        pleats = (0.75 + 0.25 * np.cos(ang_or * 10.0))
        lip_ring = np.exp(-(((d_or - 1.0) / 0.32) ** 2)) * F * pleats
        throat = _smoothstep(0.95, 0.20, d_or) * F
        z += lip_ring * (0.045 + (upper_lip + 1.0) * 0.028)
        z -= throat * 0.125

    return x, y, z


def _apply_expression_cranium_and_face(
    v: np.ndarray,
    cats: dict[str, str],
    ch: dict[str, float],
    nx,
    ny,
    nz,
    x,
    y,
    z,
):
    """Apply continuous xenobiological expression deformations across throat, gills, cranium, brow, naris, and mouth."""
    absx = np.abs(nx)
    sgn = np.sign(nx)
    front = np.maximum(0.0, nz)
    F = front * _smoothstep(0.06, 0.28, front)

    # 1. Gular / cervical throat sac inflation or retraction (works across all bust types)
    gul = ch["gular_inflate"]
    if abs(gul) > 1e-4:
        g_zone = _g2(absx, ny, 0.0, -0.56, 0.26, 0.17) * np.maximum(0.0, nz + 0.18)
        g_lat = _g2(absx, ny, 0.28, -0.56, 0.19, 0.16) * (0.4 + 0.6 * front)
        z = z + g_zone * (gul * 0.185)
        y = y - g_zone * (max(0.0, gul) * 0.062)
        x = x + sgn * g_lat * (gul * 0.082)

    # 2. Branchial / lateral neck & cheek gill flare
    gf = ch["gill_flare"]
    if abs(gf) > 1e-4:
        neck_gill = _g2(absx, ny, 0.42, -0.60, 0.19, 0.15) * (0.35 + 0.65 * front)
        cheek_gill = _g2(absx, ny, 0.40, -0.19, 0.12, 0.11) * F
        ripple = np.sin(ny * 56.0) * max(0.0, gf) * 0.024
        x = x + sgn * (neck_gill * gf * 0.065 + cheek_gill * gf * 0.032)
        z = z + (neck_gill + cheek_gill) * ripple

    # 3. Masseter / temporalis clench & sternocleidomastoid neck tendon tension
    jc = ch["jaw_clench"]
    if abs(jc) > 1e-4:
        masseter = _g2(absx, ny, 0.52, -0.32, 0.16, 0.14) * (0.35 + 0.65 * front)
        temporalis = _g2(absx, ny, 0.62, 0.22, 0.15, 0.14) * (0.35 + 0.65 * front)
        scm_cord = np.exp(-(((absx - 0.24) / 0.075) ** 2)) * _smoothstep(-0.48, -0.62, ny) * _smoothstep(-0.88, -0.72, ny) * front
        x = x + sgn * (masseter * 0.070 + temporalis * 0.040) * jc
        z = z + masseter * 0.030 * jc + scm_cord * 0.048 * max(0.0, jc)

    # 4. Mandible / chin drop vs. recoil tuck
    jd = ch["jaw_drop"]
    if abs(jd) > 1e-4:
        jaw_m = _smoothstep(-0.26, -0.44, ny) * _smoothstep(-0.66, -0.50, ny) * _smoothstep(0.46, 0.14, absx) * F
        y = y - jaw_m * (jd * 0.072)
        z = z - jaw_m * (max(0.0, -jd) * 0.048 + max(0.0, jd) * 0.020)

    # 5. Pilomotor dermal crest & malar bristle micro-ridges
    pm = ch["pilomotor"]
    if pm > 1e-4:
        crown_m = _smoothstep(0.08, 0.42, ny) * (0.55 + 0.45 * np.exp(-((absx / 0.28) ** 2)))
        malar_r = _g2(absx, ny, 0.40, -0.04, 0.17, 0.11) * F
        wave_p = (np.cos(ny * 28.0 + absx * 10.0) * 0.5 + 0.5) ** 3
        br = pm * (crown_m * 0.034 + malar_r * 0.030) * (0.35 + 0.65 * wave_p)
        x = x + nx * br
        y = y + ny * br * 0.75
        z = z + nz * br

    # 6. Supraorbital brow depression, inner-brow lift & hemifacial cant asymmetry
    bl, biu, asym = ch["brow_lower"], ch["brow_inner_up"], ch["asym_lid"]
    specs = eye_specs(v, cats)
    top_ey = max((s["ny"] for s in specs), default=0.115)
    eye_x = 0.27 + v[16] * 0.085
    if abs(bl) > 1e-4:
        brow_band = _g2(absx, ny, eye_x * 0.85, top_ey + 0.115, 0.23, 0.068) * F
        glabella = _g2(absx, ny, 0.0, top_ey + 0.085, 0.038, 0.058) * F
        y = y - brow_band * (bl * 0.052)
        z = z + brow_band * (bl * 0.044) - glabella * (max(0.0, bl) * 0.038)
    if abs(biu) > 1e-4:
        inner_b = _g2(absx, ny, eye_x * 0.42, top_ey + 0.125, 0.12, 0.068) * F
        y = y + inner_b * (biu * 0.054)
        z = z + inner_b * (biu * 0.025)
    if abs(asym) > 1e-4:
        hemi_b = _g2(absx, ny, eye_x * 0.88, top_ey + 0.115, 0.19, 0.068) * F * sgn
        y = y + hemi_b * (asym * 0.048)
        z = z + hemi_b * (asym * 0.022)

    # 7. Midface bridge scrunch & zygomatic cheek pad lift
    scrunch, clift = ch["midface_scrunch"], ch["cheek_lift"]
    if abs(scrunch) > 1e-4:
        mf = _g2(absx, ny, 0.12, -0.05, 0.21, 0.11) * F
        wr = np.sin(ny * 62.0) * _g2(absx, ny, 0.0, 0.02, 0.085, 0.075) * F
        y = y + mf * (scrunch * 0.052)
        z = z + mf * (scrunch * 0.022) + wr * (max(0.0, scrunch) * 0.022)
    if abs(clift) > 1e-4:
        ch_m = _g2(absx, ny, 0.36, -0.06, 0.17, 0.11) * F
        y = y + ch_m * (clift * 0.046)
        z = z + ch_m * (clift * 0.038)

    # 8. Olfactory naris / slit dilation vs. pinching
    nf = ch["nostril_flare"]
    if abs(nf) > 1e-4:
        ntype = cats["nose_type"]
        tip_y = -0.145 - v[36] * 0.065
        if ntype in ("bridged", "snout"):
            wx = 0.082 + v[41] * 0.042 + v[31] * 0.022 + (0.022 if ntype == "snout" else 0.0)
            nw = _g2(absx, ny, wx, tip_y - 0.015, 0.048, 0.040) * F
            npit = _g2(absx, ny, wx * 0.72, tip_y - 0.030, 0.030, 0.024) * F
            x = x + sgn * nw * (nf * 0.042)
            z = z + nw * (nf * 0.028) - npit * (nf * 0.042)
        elif ntype == "slits":
            sx_l = 0.058 + v[41] * 0.025 + v[31] * 0.018
            sl_z = _g2(absx, ny, sx_l, -0.09 - v[36] * 0.05, 0.045, 0.038) * F
            x = x + sgn * sl_z * (nf * 0.032)
            z = z - sl_z * (nf * 0.038)
        else:
            # Subtle mid-nasal plate tension on noseless species
            np_z = _g2(absx, ny, 0.07, -0.12, 0.065, 0.045) * F
            z = z + np_z * (nf * 0.024)

    # 9. Adaptive Oral / Siphon / Dermal-Plate Mechanics
    msplay, mpuck, mopen, aear = ch["mouth_splay"], ch["mouth_pucker"], ch["mouth_open"], ch["asym_ear"]
    if abs(msplay) + abs(mpuck) + abs(mopen) + abs(aear) > 1e-4:
        mtype = cats["mouth_type"]
        mspan = 0.165 + v[49] * 0.085
        mcy = -0.355 + ((absx / max(0.08, mspan)) ** 2) * v[50] * 0.065

        if mtype in ("lipped", "slit"):
            comm = _g2(absx, ny, mspan * 0.92, mcy, 0.068, 0.048) * F
            center_m = _g2(absx, ny, 0.0, mcy, mspan * 0.78, 0.052) * F
            ul_band = np.exp(-0.5 * (((ny - (mcy + 0.018)) / 0.024) ** 2)) * _smoothstep(mspan * 1.05, mspan * 0.45, absx) * F
            ll_band = np.exp(-0.5 * (((ny - (mcy - 0.020)) / 0.026) ** 2)) * _smoothstep(mspan * 1.05, mspan * 0.45, absx) * F
            fiss = np.exp(-0.5 * (((ny - mcy) / 0.015) ** 2)) * _smoothstep(mspan * 0.98, mspan * 0.40, absx) * F

            x = x + sgn * comm * (msplay * 0.058 - mpuck * 0.050)
            z = z + center_m * (mpuck * 0.042 - msplay * 0.018) - fiss * (max(0.0, mopen) * 0.082)
            y = y + ul_band * (max(0.0, mopen) * 0.032) - ll_band * (max(0.0, mopen) * 0.040)
            y = y - (ul_band - ll_band) * (max(0.0, mpuck) * 0.016)
            if abs(aear) > 1e-4:
                y = y + comm * sgn * (aear * 0.032)
                x = x + comm * (aear * 0.016)

        elif mtype == "orifice":
            rad_r = 0.058 + (v[49] + 1.0) * 0.025
            d_or = np.hypot(absx / rad_r, (ny + 0.36) / (rad_r * 0.92))
            ring_m = np.exp(-(((d_or - 1.0) / 0.42) ** 2)) * F
            core_m = _smoothstep(0.95, 0.15, d_or) * F
            dilate = 0.65 * mopen + 0.55 * msplay - 0.75 * mpuck
            x = x + sgn * ring_m * (dilate * 0.028)
            y = y + np.sign(ny + 0.36) * ring_m * (dilate * 0.025)
            z = z + ring_m * (mpuck * 0.036) - core_m * (max(0.0, dilate) * 0.055)

        elif mtype == "mandible":
            cav_m = _g2(absx, ny, 0.0, -0.37, 0.085, 0.075) * F
            sock_m = _g2(absx, ny, 0.14, -0.37, 0.055, 0.075) * F
            gape = 0.6 * mopen + 0.7 * msplay - 0.7 * mpuck
            z = z - cav_m * (max(0.0, gape) * 0.048)
            x = x + sgn * sock_m * (gape * 0.028)

        else:  # mtype == "none": subtle lower-face dermal plate tension & submalar dimpling
            plate_c = _g2(absx, ny, 0.0, -0.36, 0.14, 0.075) * F
            plate_l = _g2(absx, ny, 0.22, -0.34, 0.085, 0.065) * F
            z = z - plate_c * (mpuck * 0.028) + plate_l * (msplay * 0.022)
            x = x + sgn * plate_l * (msplay * 0.024 - mpuck * 0.020)

    return x, y, z


def _carve_sockets_and_place_eyes(
    v: np.ndarray,
    cats: dict[str, str],
    nx,
    ny,
    nz,
    x,
    y,
    z,
    expr_ch: dict[str, float] | None = None,
):
    """Carve orbital cavities & eyelids directly relative to the actual midface surface, and return exact eye anchors."""
    specs = eye_specs(v, cats)
    if not specs:
        return x, y, z, []

    front = np.maximum(0.0, nz)
    F = front * _smoothstep(0.08, 0.28, front)
    etype = cats["eye_type"]
    orb_depth = v[17]
    protrusion = v[28]

    placed = []
    for sp in specs:
        enx, eny = sp["nx"], sp["ny"]
        enz = float(np.sqrt(max(0.06, 1.0 - enx * enx - eny * eny)))
        # Sample exact pre-socket facial surface depth at this eye's center
        near = (np.abs(nx - enx) < 0.036) & (np.abs(ny - eny) < 0.036) & (nz > 0.0)
        if np.any(near):
            w_near = np.exp(-(((nx[near] - enx) / 0.016) ** 2 + ((ny[near] - eny) / 0.016) ** 2))
            w_near /= w_near.sum() + 1e-12
            sx = float((x[near] * w_near).sum())
            sy = float((y[near] * w_near).sum())
            sz = float((z[near] * w_near).sum())
        else:
            p0 = _eval_surface_point(v, cats, enx, eny, enz)
            sx, sy, sz = float(p0[0]), float(p0[1]), float(p0[2])

        R = 0.106 * sp["scale"]
        ang = sp["slant"] * 0.34
        ca, sa = np.cos(ang), np.sin(ang)
        # Measure offset in actual 3D facial coordinates (x - sx, y - sy) so eyeballs & sockets never drift under head scaling
        dx = x - sx
        dy = y - sy
        u = dx * ca + dy * sa
        w = -dx * sa + dy * ca

        rx = R * 1.14
        ry = R * 0.86
        r_ell = np.hypot(u / rx, w / ry)

        ap_scale = 1.0
        squint_amt = 0.0
        prot_delta = 0.0
        if expr_ch is not None:
            hemi = float(np.sign(enx)) if abs(enx) > 0.025 else 0.0
            local_open = (
                expr_ch["lid_open"]
                - 0.75 * expr_ch["lid_squint"]
                + 0.62 * expr_ch["asym_lid"] * hemi
            )
            ap_scale = float(np.clip(1.0 + 0.36 * local_open, 0.48, 1.40))
            squint_amt = float(np.clip(expr_ch["lid_squint"] - 0.45 * expr_ch["asym_lid"] * hemi, 0.0, 1.0))
            prot_delta = float(expr_ch["eye_protrude"]) * R * 0.22

        if etype == "lidded":
            sock = np.exp(-0.5 * (r_ell ** 2)) * F
            sock_depth = R * (0.52 + (orb_depth + 1.0) * 0.16)

            norm_u = np.clip(u / (rx * 0.96), -1.0, 1.0)
            open_half_h = ry * 0.58 * ap_scale * np.maximum(0.0, 1.0 - norm_u ** 2) ** 0.70
            # Lower lid pushes slightly higher during focal squint (`lid_squint`)
            w_shifted = w - squint_amt * ry * 0.07
            lid_band = np.exp(-(((np.abs(w_shifted) - open_half_h * 1.08) / (ry * 0.25)) ** 2)) * _smoothstep(1.18, 0.65, np.abs(norm_u)) * F
            tarsal_crease = np.exp(-(((w_shifted - (open_half_h * 1.08 + ry * 0.35)) / (ry * 0.11)) ** 2)) * _smoothstep(1.12, 0.55, np.abs(norm_u)) * F

            z = z - sock * sock_depth + lid_band * (R * (0.32 + squint_amt * 0.08)) - tarsal_crease * (R * 0.16)
            eye_cz = sz - sock_depth - R * (0.28 - protrusion * 0.16) + prot_delta
            placed.append(dict(
                **sp,
                pos=(sx, sy, eye_cz),
                rot=(0.0, np.sign(enx) * 0.16 if abs(enx) > 0.02 else 0.0, ang),
                radii=(R * 1.12, R * 0.92, R * 1.05),
                ap_rx=rx * 0.90,
                ap_ry=ry * 0.55 * ap_scale,
            ))

        elif etype == "lidless":
            rx_l, ry_l = R * 1.12, R * (1.00 * np.clip(0.70 + 0.30 * ap_scale, 0.76, 1.18))
            r_l = np.hypot(u / rx_l, w / ry_l)
            collar = np.exp(-(((r_l - 1.05) / 0.18) ** 2)) * F
            pit = _smoothstep(1.04, 0.55, r_l) * F
            pit_depth = R * (0.56 + (orb_depth + 1.0) * 0.14)
            z = z + collar * (R * (0.18 + squint_amt * 0.07)) - pit * pit_depth

            eye_cz = sz - pit_depth * 0.52 - R * (0.20 - protrusion * 0.16) + prot_delta
            placed.append(dict(
                **sp,
                pos=(sx, sy, eye_cz),
                rot=(0.0, np.sign(enx) * 0.18 if abs(enx) > 0.02 else 0.0, ang),
                radii=(R * 1.14, R * 1.02, R * 1.08),
                ap_rx=rx_l * 0.92,
                ap_ry=ry_l * 0.92,
            ))

        elif etype == "compound":
            rx_c, ry_c = R * 1.22, R * 1.00
            r_c = np.hypot(u / rx_c, w / ry_c)
            sclerite = np.exp(-(((r_c - 1.04) / 0.16) ** 2)) * F
            seat = _smoothstep(1.02, 0.52, r_c) * F
            z = z + sclerite * (R * (0.22 + squint_amt * 0.06)) - seat * (R * 0.42)

            eye_cz = sz - R * (0.18 - protrusion * 0.15) + prot_delta * 0.8
            placed.append(dict(
                **sp,
                pos=(sx, sy, eye_cz),
                rot=(-0.04, np.sign(enx) * 0.22 if abs(enx) > 0.02 else 0.0, ang),
                radii=(R * 1.24, R * 1.02, R * 1.14),
                ap_rx=rx_c * 0.94,
                ap_ry=ry_c * 0.92,
            ))

        else:  # "slit_pit"
            rx_s, ry_s = R * 1.14, max(0.020, R * 0.46 * ap_scale)
            r_s = np.hypot(u / rx_s, w / ry_s)
            rim_s = np.exp(-(((r_s - 1.14) / 0.24) ** 2)) * F
            fissure = _smoothstep(1.08, 0.35, r_s) * F
            f_depth = R * (0.64 + (orb_depth + 1.0) * 0.14)
            z = z + rim_s * (R * 0.15) - fissure * f_depth

            eye_cz = sz - f_depth * 0.55 - R * (0.10 - protrusion * 0.10) + prot_delta * 0.7
            placed.append(dict(
                **sp,
                pos=(sx, sy, eye_cz),
                rot=(0.0, np.sign(enx) * 0.16 if abs(enx) > 0.02 else 0.0, ang),
                radii=(R * 1.12, max(0.022, R * 0.48 * np.clip(ap_scale, 0.72, 1.25)), R * 0.74),
                ap_rx=rx_s * 0.90,
                ap_ry=ry_s * 0.94,
            ))

    # Final multi-eye aperture clearance pass: guarantees adjacent eyes (e.g. hex/quad) never push skin over a neighbor cornea
    for pe in placed:
        psx, psy, pcz = pe["pos"]
        ang = pe["rot"][2]
        ca, sa = np.cos(ang), np.sin(ang)
        dx, dy = x - psx, y - psy
        u = dx * ca + dy * sa
        w = -dx * sa + dy * ca
        r_ap = np.hypot(u / pe["ap_rx"], w / pe["ap_ry"])
        inside = _smoothstep(1.0, 0.45, r_ap) * (nz > 0.0)
        front_dome_z = pcz + pe["radii"][2]
        clear_z = front_dome_z - pe["radii"][2] * (0.46 * inside)
        z = np.where(inside > 0.02, np.minimum(z, clear_z), z)

    return x, y, z, placed


HEAD_LOD_RES = {
    "high": (224, 168),
    "fast": (144, 108),
}


def build_head_and_eyes(
    v: np.ndarray,
    cats: dict[str, str] | None = None,
    ws: int | None = None,
    hs: int | None = None,
    lod: str = "high",
    expr=None,
) -> list[Part]:
    if ws is None or hs is None:
        ws_d, hs_d = HEAD_LOD_RES.get(lod, HEAD_LOD_RES["high"])
        ws = ws_d if ws is None else ws
        hs = hs_d if hs is None else hs
    cats = normalize_cats(cats, v)
    expr_ch = None if is_neutral_expr(expr) else expression_channels(expr)
    n, loop_uvs, faces = _uv_sphere(ws, hs, foveated=True)
    nx, ny, nz = n[:, 0].copy(), n[:, 1].copy(), n[:, 2].copy()

    x, y, z = _deform_cranium_and_bust(v, cats, nx, ny, nz)
    x, y, z = _sculpt_mid_and_lower_face(v, cats, nx, ny, nz, x, y, z)
    if expr_ch is not None:
        x, y, z = _apply_expression_cranium_and_face(v, cats, expr_ch, nx, ny, nz, x, y, z)
    x, y, z, placed_eyes = _carve_sockets_and_place_eyes(v, cats, nx, ny, nz, x, y, z, expr_ch=expr_ch)

    head_part = Part("head", np.stack([x, y, z], -1), faces, None, "skin", loop_uvs=loop_uvs, closed=True)
    eye_parts = _build_eye_parts(placed_eyes, cats["eye_type"], lod=lod)
    return [head_part, *eye_parts]


def build_head(
    v: np.ndarray,
    cats: dict[str, str] | None = None,
    ws: int | None = None,
    hs: int | None = None,
    lod: str = "high",
    expr=None,
) -> Part:
    return build_head_and_eyes(v, cats=cats, ws=ws, hs=hs, lod=lod, expr=expr)[0]


# ---------------------------------------------------------------- transforms
def _euler_xyz(rx, ry, rz):
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rx @ Ry @ Rz


def _xform(verts, pos=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1)):
    return (verts * np.asarray(scale)) @ _euler_xyz(*rot).T + np.asarray(pos)


# ---------------------------------------------------------------- eyes
@lru_cache(maxsize=4)
def _eye_unit_mesh(corneal_bulge: bool = True, lod: str = "high"):
    """Unit-radius eye mesh with convex corneal dome in front (+z) for realistic specular catchlights."""
    ews, ehs = (40, 30) if lod == "fast" else (56, 42)
    n, _, faces = _uv_sphere(ews, ehs, foveated=False)
    verts = n.copy()
    if corneal_bulge:
        # Subtle anatomical corneal dome bulge over anterior pole (r_xy < 0.52, z > 0)
        r_xy = np.hypot(verts[:, 0], verts[:, 1])
        dome = np.where(verts[:, 2] > 0, np.clip(1.0 - (r_xy / 0.54) ** 2, 0.0, 1.0) ** 1.6, 0.0)
        verts[:, 2] += dome * 0.085
    # Planar front UV projection facing +z
    uv = np.where(n[:, 2:3] > 0, 0.5 + n[:, :2] * 0.5, 0.02)
    loop_uv = np.concatenate([uv[list(f)] for f in faces])
    return verts, loop_uv, faces


def _build_eye_parts(placed_eyes: list[dict], eye_type: str, lod: str = "high") -> list[Part]:
    if not placed_eyes:
        return []
    base, uv, faces = _eye_unit_mesh(corneal_bulge=(eye_type in ("lidded", "lidless")), lod=lod)
    parts = []
    for sp in placed_eyes:
        parts.append(Part(
            sp["name"],
            _xform(base, sp["pos"], sp["rot"], sp["radii"]),
            faces,
            None,
            "eye",
            loop_uvs=uv,
            closed=True,
        ))
    return parts


def build_eyes(v: np.ndarray, cats: dict[str, str] | None = None) -> list[Part]:
    return build_head_and_eyes(v, cats=cats)[1:]


# ---------------------------------------------------------------- ears (pinna & frill)
def _quad_bezier(p0, p1, p2, n=18):
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2


def build_ears(v: np.ndarray, cats: dict[str, str] | None = None, expr=None) -> list[Part]:
    cats = normalize_cats(cats, v)
    etype = cats["ear_type"]
    if etype in ("none", "tympanic"):
        return []
    expr_ch = None if is_neutral_expr(expr) else expression_channels(expr)

    ear_size = max(0.14, (v[60] + 0.85) * 0.62)
    point = max(0.0, (v[61] + 0.3) * 0.9)
    flare, height = v[62], v[63] * 0.11
    lobe = 0.085 + (v[64] + 1) * 0.055
    frill = max(0.38 if etype == "frill" else 0.0, (v[65] + 0.2) * 0.85 if etype == "frill" else max(0.0, v[65] * 0.4))
    taper = (v[71] + 1) * 0.5
    s = 0.15 + ear_size * 0.21
    wm = (1.22 if etype == "frill" else 1.12) - taper * 0.36

    parts = []
    for i, side in enumerate((-1, 1)):
        P = lambda a, b: np.array([side * a, b])
        p0 = P(0.0, -lobe)
        p1 = P(s * (0.58 + frill * 0.62) * wm, -s * 0.08)
        p2 = P(s * (0.52 + point * 0.75 + frill * 0.92 + taper * 0.25), s * (0.76 + point * 0.55 + frill * 0.38 + taper * 0.20))
        p3 = P(0.0, s * 0.46)
        outline = np.concatenate([
            _quad_bezier(p0, P(s * 0.45 * wm, -lobe * 1.18), p1),
            _quad_bezier(p1, P(s * (0.84 + frill * 0.65) * wm, s * 0.34), p2),
            _quad_bezier(p2, P(s * 0.32 * wm, s * (0.84 + point * 0.16)), p3),
            _quad_bezier(p3, (p3 + p0) * 0.5, p0),
        ])
        if etype == "frill":
            # Scalloped webbed membrane edge + radial fin-rays
            ang_o = np.linspace(0, 2 * np.pi, len(outline), endpoint=False)
            scallop = 1.0 + 0.055 * np.sin(ang_o * 7.0)
            outline = outline * scallop[:, None]

        c = np.array([side * s * 0.24, s * 0.12])
        # Closed smooth cross-section around rim (eliminates sharp 90-deg cliff shadow-terminator artifacts)
        K = 9
        M = len(outline)
        # Parameterize full wrap from front center -> outer rounded helix -> back center
        u_ring = np.linspace(0.0, 1.0, 2 * K, endpoint=False)  # 0: front center, 0.5: outer rim, -> 1: back center
        verts_list = [np.array([[c[0], c[1], 0.022]])]  # front center pole (idx 0)
        uv_list = [np.array([[0.74 if side > 0 else 0.26, 0.52]])]

        thick = max(0.016, (0.020 if etype == "frill" else 0.036) - taper * 0.012)
        ang_m = np.arctan2(outline[:, 1] - c[1], (outline[:, 0] - c[0]) * side)

        for ir in range(1, 2 * K):
            tau = ir / (2.0 * K)  # 0..1
            # Radial position from center c to outline: peaks smoothly at tau = 0.5
            rr = np.sin(np.pi * tau) ** 0.82
            xy = c[None, :] + (outline - c[None, :]) * rr
            side_sign = np.cos(np.pi * tau)  # +1 on front sheet, 0 right on rounded rim, -1 on back sheet
            if etype == "pinna":
                # Concha bowl concavity + antihelix fold + curled helix rim on front surface
                concha = -0.045 * s * np.exp(-(((rr - 0.36) / 0.22) ** 2)) * max(0.0, side_sign)
                antihelix = 0.024 * s * np.exp(-(((rr - 0.66) / 0.12) ** 2)) * max(0.0, side_sign)
                helix_curl = 0.042 * s * np.exp(-(((tau - 0.44) / 0.10) ** 2))
                zz = side_sign * thick * (0.45 + 0.55 * np.sqrt(max(0.05, 1.0 - (rr * 0.85) ** 2))) + concha + antihelix + helix_curl
                zz = np.full(M, zz)
            else:
                # Webbed aquatic fin with 5 radial cartilaginous fin-rays
                rays = 0.020 * s * (np.cos(ang_m * 5.0) ** 4) * rr * side_sign
                zz = side_sign * thick * (1.0 - 0.55 * rr) + rays
            verts_list.append(np.c_[xy, zz])
            # Clean lateral head skin UVs away from facial features and posterior seam
            u_base = 0.74 if side > 0 else 0.26
            uv_ring = np.c_[u_base + (xy[:, 0] - c[0]) * 0.08, 0.52 + (xy[:, 1] - c[1]) * 0.08]
            uv_list.append(uv_ring)

        back_pole_idx = 1 + (2 * K - 1) * M
        verts_list[0][0, 2] = float(verts_list[1][:, 2].mean())
        verts_list.append(np.array([[c[0], c[1], float(verts_list[-1][:, 2].mean())]]))
        uv_list.append(np.array([[0.74 if side > 0 else 0.26, 0.52]]))

        verts = np.vstack(verts_list)
        uv = np.vstack(uv_list)
        faces = []
        ring_idx = lambda r, m: 1 + (r - 1) * M + (m % M)

        for m in range(M):
            a, b = ring_idx(1, m), ring_idx(1, m + 1)
            faces.append((0, a, b) if side > 0 else (0, b, a))
        for r in range(1, 2 * K - 1):
            for m in range(M):
                a, b = ring_idx(r, m), ring_idx(r, m + 1)
                cc, d = ring_idx(r + 1, m + 1), ring_idx(r + 1, m)
                faces.append((a, b, cc, d) if side > 0 else (a, d, cc, b))
        for m in range(M):
            a, b = ring_idx(2 * K - 1, m), ring_idx(2 * K - 1, m + 1)
            faces.append((a, back_pole_idx, b) if side > 0 else (a, b, back_pole_idx))

        anchor = _eval_surface_point(v, cats, side * 0.98, 0.02 + height, -0.06)
        anchor[0] -= side * 0.045  # seat root snugly inside temporal skull
        ry_ear = side * (-0.50 + flare * 0.36)
        rz_ear = side * (0.08 + point * 0.08)
        rx_ear = 0.0
        if expr_ch is not None:
            ef = expr_ch["ear_flare"] + 0.55 * expr_ch["asym_ear"] * side
            ry_ear += side * (ef * 0.44)
            rz_ear += side * (ef * 0.16)
            rx_ear += -ef * 0.08
        verts = _xform(verts, anchor, (rx_ear, ry_ear, rz_ear))
        parts.append(Part(f"ear_{i}", verts, faces, uv, "skin", closed=True))
    return parts


# ---------------------------------------------------------------- tubes & appendages
def _catmull_rom(pts, n=200):
    """Centripetal Catmull-Rom through pts, resampled uniformly by arc length."""
    P = np.asarray(pts, float)
    P = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out = []
    for i in range(1, len(P) - 2):
        p0, p1, p2, p3 = P[i - 1], P[i], P[i + 1], P[i + 2]
        t0 = 0.0
        t1 = t0 + np.linalg.norm(p1 - p0) ** 0.5 + 1e-9
        t2 = t1 + np.linalg.norm(p2 - p1) ** 0.5 + 1e-9
        t3 = t2 + np.linalg.norm(p3 - p2) ** 0.5 + 1e-9
        t = np.linspace(t1, t2, 64, endpoint=False)[:, None]
        A1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
        A2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
        A3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
        B1 = (t2 - t) / (t2 - t0) * A1 + (t - t0) / (t2 - t0) * A2
        B2 = (t3 - t) / (t3 - t1) * A2 + (t - t1) / (t3 - t1) * A3
        out.append((t2 - t) / (t2 - t1) * B1 + (t - t1) / (t2 - t1) * B2)
    out.append(P[-2][None])
    C = np.concatenate(out)
    s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
    u = np.linspace(0, s[-1], n)
    return np.stack([np.interp(u, s, C[:, k]) for k in range(3)], -1)


def _tube(pts, radius, taper_pow, rings=40, radial=16, ridges=0.0, name="tube", material="horn"):
    C = _catmull_rom(pts, rings + 1)
    T = np.gradient(C, axis=0)
    T /= np.linalg.norm(T, axis=1, keepdims=True) + 1e-12
    ref = np.array([0, 0, 1.0]) if abs(T[0, 2]) < 0.9 else np.array([1.0, 0, 0])
    N = [np.cross(T[0], ref)]
    N[0] /= np.linalg.norm(N[0]) + 1e-12
    for i in range(1, len(C)):
        nn = N[-1] - T[i] * np.dot(N[-1], T[i])
        N.append(nn / (np.linalg.norm(nn) + 1e-12))
    N = np.array(N)
    B = np.cross(T, N)
    t = np.linspace(0, 1, len(C))
    # Subtle organic root collar flare where appendage emerges from skull/dermis
    collar = 1.0 + 0.22 * np.exp(-((t / 0.08) ** 2))
    r = radius * collar * np.maximum(0.035, (1 - t) ** taper_pow)
    if ridges > 0:
        r = r * (1 + ridges * 0.085 * np.sin(t * 46.0) ** 8 * (1 - t))
    a = np.linspace(0, 2 * np.pi, radial, endpoint=False)
    ring = (np.cos(a)[None, :, None] * N[:, None, :] + np.sin(a)[None, :, None] * B[:, None, :]) * r[:, None, None]
    verts = (C[:, None, :] + ring).reshape(-1, 3)
    faces = []
    for i in range(len(C) - 1):
        for j in range(radial):
            a0, a1 = i * radial + j, i * radial + (j + 1) % radial
            faces.append((a0, a0 + radial, a1 + radial, a1))
    tip = len(verts)
    base_cap = len(verts) + 1
    verts = np.vstack([
        verts,
        C[-1] + T[-1] * radius * 0.02,
        C[0] - T[0] * radius * 0.02,
    ])
    base = (len(C) - 1) * radial
    for j in range(radial):
        faces.append((base + j, tip, base + (j + 1) % radial))
        faces.append((j, (j + 1) % radial, base_cap))

    if material == "skin_tube":
        u_t = 0.20 + 0.08 * (np.tile(np.arange(radial) / radial, len(C)))
        v_t = 0.22 + 0.18 * np.repeat(t, radial)
        uv = np.vstack([np.stack([u_t, v_t], -1), [[0.24, 0.40]], [[0.24, 0.22]]])
    else:
        uv = np.stack([np.tile(np.arange(radial) / radial, len(C)), np.repeat(t, radial)], -1)
        uv = np.vstack([uv, [[0.5, 1.0]], [[0.5, 0.0]]])
    return Part(name, verts, faces, uv, material, closed=True)


def _anchored_root(v: np.ndarray, cats: dict[str, str], dx: float, dy: float, dz: float, inset: float = 0.04) -> np.ndarray:
    p = _eval_surface_point(v, cats, dx, dy, dz)
    u = p / (np.linalg.norm(p) + 1e-12)
    return p - u * inset


def build_appendages(v: np.ndarray, cats: dict[str, str] | None = None, expr=None) -> list[Part]:
    cats = normalize_cats(cats, v)
    expr_ch = None if is_neutral_expr(expr) else expression_channels(expr)
    parts = []
    horn_sz = max(0.15, (v[66] + 1.0) * 0.5)
    curve = v[67]
    htype = cats["horn_type"]

    # 1. Cranial Armament (5 categorical types)
    if htype == "swept":
        L = 0.32 + horn_sz * 0.72
        for i, side in enumerate((-1, 1)):
            r0 = _anchored_root(v, cats, side * 0.42, 0.62, 0.18, inset=0.045)
            pts = [
                r0,
                r0 + np.array([side * (0.14 + L * 0.22), 0.22 + L * 0.26, -0.08 - curve * 0.26]),
                r0 + np.array([side * (0.20 + L * 0.34 - curve * 0.14), 0.38 + L * 0.54, -0.32 - curve * 0.44]),
            ]
            parts.append(_tube(pts, 0.074 + horn_sz * 0.018, 0.86, 48, 18, ridges=1.0, name=f"horn_{i}"))
    elif htype == "ram":
        L = 0.44 + horn_sz * 0.62
        for i, side in enumerate((-1, 1)):
            r0 = _anchored_root(v, cats, side * 0.56, 0.48, 0.08, inset=0.095)
            u_out = r0 / (np.linalg.norm(r0) + 1e-12)
            pts = [
                r0,
                r0 + u_out * 0.11 + np.array([side * (0.14 * L), 0.16 * L, -0.08 * L]),
                r0 + u_out * 0.14 + np.array([side * (0.32 * L), -0.06 * L, -0.28 * L]),
                r0 + u_out * 0.12 + np.array([side * (0.30 * L), -0.32 * L, -0.02 * L]),
                r0 + u_out * 0.10 + np.array([side * (0.22 * L), -0.24 * L, 0.26 * L + curve * 0.12]),
            ]
            parts.append(_tube(pts, 0.080 + horn_sz * 0.02, 0.78, 56, 18, ridges=1.2, name=f"horn_ram_{i}"))
    elif htype == "crown":
        L = 0.16 + horn_sz * 0.28
        angles = (-0.85, -0.52, -0.20, 0.20, 0.52, 0.85)
        for k, ang in enumerate(angles):
            dx = np.sin(ang) * 0.58
            dy = 0.68 - abs(ang) * 0.16
            dz = 0.24 - abs(ang) * 0.28
            r0 = _anchored_root(v, cats, dx, dy, dz, inset=0.035)
            u_out = r0 / (np.linalg.norm(r0) + 1e-12)
            lk = L * (1.08 - 0.22 * abs(ang))
            pts = [
                r0,
                r0 + u_out * (lk * 0.55) + np.array([0.0, lk * 0.20, -curve * 0.06]),
                r0 + u_out * lk + np.array([0.0, lk * 0.38, -0.08 - curve * 0.14]),
            ]
            parts.append(_tube(pts, 0.036, 0.92, 24, 14, ridges=0.7, name=f"horn_crown_{k}"))
    elif htype == "central":
        L = 0.30 + horn_sz * 0.62
        r0 = _anchored_root(v, cats, 0.0, 0.56, 0.52, inset=0.045)
        pts = [
            r0,
            r0 + np.array([0.0, 0.20 + L * 0.28, 0.18 + L * 0.22 - curve * 0.16]),
            r0 + np.array([0.0, 0.44 + L * 0.56, 0.12 + L * 0.10 - curve * 0.36]),
        ]
        parts.append(_tube(pts, 0.072 + horn_sz * 0.018, 0.88, 44, 18, ridges=1.0, name="horn_central"))

    # Optional secondary supraorbital brow horns when horn_type != "none" and v[68] > 0.20
    if htype != "none" and v[68] > 0.20:
        L = 0.12 + v[68] * 0.26
        for i, side in enumerate((-1, 1)):
            r0 = _anchored_root(v, cats, side * 0.34, 0.30, 0.68, inset=0.03)
            pts = [
                r0,
                r0 + np.array([side * L * 0.25, L * 0.25, L * 0.32]),
                r0 + np.array([side * L * 0.42, L * 0.48, L * 0.20]),
            ]
            parts.append(_tube(pts, 0.032, 0.92, 22, 12, ridges=0.6, name=f"brow_horn_{i}"))

    # 2. Articulated Lateral Mandibles when mouth_type == "mandible"
    if cats["mouth_type"] == "mandible":
        m_spread = 0.03 + max(-0.015, v[47] * 0.03)
        if expr_ch is not None:
            m_gape = 0.85 * expr_ch["mouth_splay"] + 0.45 * expr_ch["mouth_open"] - 0.80 * expr_ch["mouth_pucker"] - 0.55 * expr_ch["jaw_clench"]
            m_spread = float(np.clip(m_spread + m_gape * 0.065, -0.025, 0.14))
        m_len = 0.22 + (v[48] + 1.0) * 0.06
        m_mat = "horn" if cats["integument"] in ("carapace", "scales") else "skin_tube"
        for i, side in enumerate((-1, 1)):
            r0 = _anchored_root(v, cats, side * 0.25, -0.33, 0.72, inset=0.045)
            pts = [
                r0,
                r0 + np.array([side * (0.045 + max(0.0, m_spread - 0.03) * 0.45), -0.035, m_len * 0.45]),
                r0 + np.array([side * (0.015 + (m_spread - 0.03) * 0.75), -0.075, m_len * 0.78]),
                r0 + np.array([-side * (0.055 - m_spread), -0.090, m_len * 0.88]),
            ]
            parts.append(_tube(pts, 0.052, 0.78, 28, 16, ridges=0.55, name=f"mandible_{i}", material=m_mat))

    # 3. Sensory Appendages / Tendrils (4 categorical types)
    ttype = cats["tendril_type"]
    t_dens = (v[69] + 1.0) * 0.5
    t_len = 0.28 + (v[70] + 1.0) * 0.30
    tc = expr_ch["tendril_curl"] if expr_ch is not None else 0.0

    if ttype == "jaw":
        pairs = 2 if t_dens > 0.58 else 1
        for p in range(pairs):
            for i, side in enumerate((-1, 1)):
                r0 = _anchored_root(v, cats, side * 0.48, -0.24 - p * 0.13, 0.34 - p * 0.08, inset=0.03)
                pts = [
                    r0,
                    r0 + np.array([side * (0.10 + p * 0.04 + tc * 0.04), -t_len * (0.36 - tc * 0.05), 0.04 + tc * 0.03]),
                    r0 + np.array([side * (0.14 + p * 0.06 + tc * 0.09), -t_len * (0.76 - tc * 0.14), -0.06 + tc * 0.08]),
                    r0 + np.array([side * (0.08 + p * 0.08 + tc * 0.16), -t_len * (1.08 - tc * 0.26), -0.01 + tc * 0.15]),
                ]
                parts.append(_tube(pts, 0.032, 0.90, 38, 14, name=f"tendril_jaw_{p}_{i}", material="skin_tube"))

    elif ttype == "oral":
        # Cephalopod perioral tentacles draping around lower face
        n_pairs = 3 if t_dens > 0.55 else 2
        for p in range(n_pairs):
            frac = p / max(1, n_pairs - 1)
            for i, side in enumerate((-1, 1)):
                dx = side * (0.10 + frac * 0.22)
                dy = -0.32 - frac * 0.06
                r0 = _anchored_root(v, cats, dx, dy, 0.78, inset=0.03)
                curl = (0.06 if p % 2 == 0 else -0.04) + tc * 0.11
                pts = [
                    r0,
                    r0 + np.array([side * (0.04 + frac * 0.08 + tc * 0.04), -t_len * (0.32 - tc * 0.05), 0.06 + tc * 0.04]),
                    r0 + np.array([side * (0.08 + frac * 0.12 + tc * 0.10), -t_len * (0.70 - tc * 0.15), curl]),
                    r0 + np.array([side * (0.03 + frac * 0.14 + tc * 0.18), -t_len * (1.02 - tc * 0.28), -curl * 0.6 + tc * 0.16]),
                ]
                parts.append(_tube(pts, 0.034 - frac * 0.005, 0.86, 40, 14, name=f"tendril_oral_{p}_{i}", material="skin_tube"))

    elif ttype == "cheek":
        n_sp = 3 if (v[72] > 0.45 or t_dens > 0.6) else 2
        sp_mat = "horn" if cats["integument"] in ("carapace", "scales") else "skin_tube"
        for k in range(n_sp):
            L = (0.14 + max(0.05, (v[72] + 1.0) * 0.12)) * (1.0 - k * 0.16)
            for i, side in enumerate((-1, 1)):
                r0 = _anchored_root(v, cats, side * 0.64, -0.04 - k * 0.11, 0.48 - k * 0.10, inset=0.025)
                pts = [
                    r0,
                    r0 + np.array([side * L * (0.55 + tc * 0.18), -0.03 + tc * 0.03, -L * (0.35 - tc * 0.16)]),
                    r0 + np.array([side * L * (0.98 + tc * 0.30), -0.08 + tc * 0.07, -L * (0.78 - tc * 0.28)]),
                ]
                parts.append(_tube(pts, 0.024, 0.94, 20, 12, name=f"cheek_spine_{k}_{i}", material=sp_mat))

    return parts


def build_parts(v: np.ndarray, cats: dict[str, str] | None = None, lod: str = "high", expr=None) -> list[Part]:
    v = np.asarray(v, dtype=np.float64)
    cats = normalize_cats(cats, v)
    return [
        *build_head_and_eyes(v, cats, lod=lod, expr=expr),
        *build_ears(v, cats, expr=expr),
        *build_appendages(v, cats, expr=expr),
    ]
