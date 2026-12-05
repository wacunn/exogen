"""Vector -> 3D parts (head, eyes, ears, horns, spines, tendrils) as numpy arrays.

Coordinates use the browser prototype's convention: y up, +z toward the viewer.
The renderer converts to Blender's z-up frame.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from functools import lru_cache
import numpy as np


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


@lru_cache(maxsize=8)
def _uv_sphere(ws: int, hs: int):
    """three.js SphereGeometry(1, ws, hs) layout, with seam/pole duplicates welded.

    Returns unit vertices (M, 3), per-corner UVs (sum of face sizes, 2), faces (indices into the M vertices).
    Welding happens once per resolution, so the topology is identical for every vector and the renderer
    can update vertex positions in place.
    """
    raw, uvs, faces = _uv_sphere_raw(ws, hs)
    keys = np.round(raw, 6) + 0.0
    _, first, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    inv = np.asarray(inv).ravel()
    loop_uv = np.concatenate([uvs[list(f)] for f in faces])
    welded = [tuple(int(i) for i in inv[list(f)]) for f in faces]
    return raw[first], loop_uv, welded


def _uv_sphere_raw(ws: int, hs: int):
    phi = np.linspace(0, 2 * np.pi, ws + 1)
    th = np.linspace(0, np.pi, hs + 1)
    TH, PH = np.meshgrid(th, phi, indexing="ij")
    x = -np.cos(PH) * np.sin(TH)
    y = np.cos(TH)
    z = np.sin(PH) * np.sin(TH)
    verts = np.stack([x, y, z], -1).reshape(-1, 3)
    uvs = np.stack([PH / (2 * np.pi), 1 - TH / np.pi], -1).reshape(-1, 2)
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


def eye_layout(v):
    eye_x = 0.28 + v[16] * 0.085
    eye_y = 0.11
    sec_active = max(0.0, (v[19] + 0.1) / 1.1)
    return eye_x, eye_y, sec_active


def build_head(v, ws: int = 160, hs: int = 120) -> Part:
    n, loop_uvs, faces = _uv_sphere(ws, hs)
    nx, ny, nz = n[:, 0].copy(), n[:, 1].copy(), n[:, 2].copy()
    absx = np.abs(nx)
    sgn = np.sign(nx)
    front = np.maximum(0, nz)

    cran_elong, occ_crest, sag_ridge, temp_w, face_len = v[0], v[1], v[2], v[3], v[4]
    crown_taper, skull_asym, par_bulge, cran_ridges, vault_h = v[5], v[6], v[7], v[8], v[9]
    occ_prot, fore_slope, fore_h, temp_hollow, robust = v[10], v[11], v[12], v[13], v[14]
    eye_size, orb_depth, eye_slant = v[15], v[17], v[18]
    tert_eye, brow_over, brow_h, brow_arch, tear = v[20], v[24], v[25], v[26], v[29]
    nose_h, nostril_w, olf_pit, snout, septum = v[30], v[31], v[32], v[33], v[34]
    gills, nose_len, bridge_w, tip_up, tip_proj = v[35], v[36], v[37], v[38], v[39]
    bridge_bump, nostril_flare, tip_w, nose_crest, nasolabial = v[40], v[41], v[42], v[43], v[44]
    jaw_w, chin_proj, mand_split, upper_lip, mouth_w = v[45], v[46], v[47], v[48], v[49]
    mouth_slant, cheek_prom, cheek_h, buccal, jaw_angle = v[50], v[51], v[52], v[53], v[54]
    lower_lip, chin_w, chin_h, philtrum, neck_thick = v[55], v[56], v[57], v[58], v[59]
    crest_serr, lat_flanges = v[73], v[74]
    chitin, furrow, nodules, sub_ridges, wrinkles, armor = v[76], v[77], v[80], v[82], v[83], v[89]
    eig = v[111:120]

    eye_x, eye_y, sec_active = eye_layout(v)
    y_scale = 1.06 + cran_elong * 0.14 + face_len * 0.11
    neck_start_y = -0.62 * y_scale

    x = nx * (0.76 + temp_w * 0.12 + robust * 0.05)
    y = ny * y_scale
    z = nz * (0.84 + occ_prot * 0.12 + robust * 0.04)

    # --- cranial vault (upper hemisphere)
    top = ny > 0.05
    top_f = np.where(top, np.power(np.clip(ny, 0, None), 1.3), 0.0)
    y += top_f * (0.14 + vault_h * 0.24 + fore_h * 0.10)
    x *= 1.0 + top_f * (par_bulge * 0.18 - crown_taper * 0.22)
    z -= top_f * fore_slope * 0.16
    z += np.where(nz < 0, nz * top_f * (0.18 + cran_elong * 0.28 + occ_prot * 0.2), 0.0)
    center = np.exp(-(absx / 0.14) ** 2)
    serr = np.maximum(0, np.sin(nz * 22.0 + ny * 10.0)) * crest_serr * 0.085 if crest_serr > 0.05 else 0.0
    crest = (sag_ridge * 0.13 + occ_crest * 0.14 * np.maximum(0, -nz) + serr) * top_f * center
    y += np.where(top, np.maximum(-0.04, crest), 0.0)
    z += np.where(top, np.maximum(-0.04, crest * nz * 0.7), 0.0)
    x -= np.where(top, sgn * _g2(absx, ny, 0.62, 0.34, 0.18, 0.18) * temp_hollow * 0.065, 0.0)
    if abs(cran_ridges) > 0.05:
        ridge = np.sin(absx * 26.0 + ny * 8.0) * top_f * cran_ridges * 0.032
        x += nx * ridge
        z += nz * ridge

    # --- lateral flanges
    if abs(lat_flanges) > 0.05:
        fm = _g2(absx, ny, 0.78, -0.05, 0.18, 0.34) * (1 - front * 0.65)
        x += sgn * fm * lat_flanges * 0.16
        z -= fm * max(0.0, lat_flanges) * 0.10

    # --- lower face, jaw, chin, neck (single pass; smoothstep neck blend)
    low = (ny < 0).astype(float)
    low_f = np.minimum(1, -ny) * low
    x *= 1.0 - low_f * (0.32 - jaw_w * 0.18 - robust * 0.06)
    hollow = _g2(absx, ny, 0.42, -0.26, 0.17, 0.17) * front * low
    x -= sgn * hollow * (0.02 + buccal * 0.085)
    z -= hollow * (0.02 + buccal * 0.075)
    chin_span = 0.18 + chin_w * 0.08
    chin = _g2(absx, ny, 0.0, -0.52 - chin_h * 0.03, chin_span, 0.11) * front * low
    z += chin * (0.09 + chin_proj * 0.14 + robust * 0.04)
    y -= chin * (0.03 + chin_h * 0.07 + chin_proj * 0.03)
    if mand_split > 0.05:
        z -= _g2(absx, ny, 0.0, -0.52, 0.045, 0.12) * front * low * mand_split * 0.12
    jc = _g2(absx, ny, 0.52, -0.38, 0.16, 0.13) * low
    x += sgn * jc * (jaw_angle * 0.095 + robust * 0.03)
    z += jc * jaw_angle * 0.035
    neck = ny < -0.58
    nt = np.clip((-ny - 0.58) / 0.42, 0, 1) * neck
    blend = nt * nt * (3 - 2 * nt)
    nr = 0.34 + neck_thick * 0.08 + robust * 0.03
    flare = nt ** 2.1 * 0.36
    tx = nx * (nr + flare)
    tz = nz * (nr * 0.95 + flare * 0.65) - 0.10 * blend
    ty = neck_start_y - nt * 0.54
    x = x * (1 - blend) + tx * blend
    z = z * (1 - blend) + tz * blend
    y = y * (1 - blend) + ty * blend
    z += np.exp(-((absx - 0.28) / 0.14) ** 2) * front * np.sin(nt * np.pi) * 0.042 * neck

    # --- cheekbones
    cm = _g2(absx, ny, 0.46, -0.04 + cheek_h * 0.08, 0.20, 0.14) * (0.4 + 0.6 * front)
    x += sgn * cm * (0.06 + cheek_prom * 0.12)
    z += cm * (0.05 + cheek_prom * 0.11)

    # --- front face: orbits, brows, nose, mouth
    F = front * (front > 0.15)
    slant = (absx - eye_x) * eye_slant * 0.18
    z -= _g2(absx, ny - slant, eye_x, eye_y, 0.145 + eye_size * 0.055, 0.095 + eye_size * 0.035) * F * (0.15 + orb_depth * 0.09)
    if sec_active > 0.05:
        z -= _g2(absx, ny - slant * 0.8, eye_x * 1.06, eye_y + 0.175, 0.125, 0.075) * F * sec_active * (0.13 + orb_depth * 0.06)
    if tert_eye > 0.25:
        z -= _g2(absx, ny, 0.0, 0.34, 0.09, 0.07) * F * (tert_eye - 0.25) * 0.16
    arch = np.exp(-((absx - eye_x * 1.05) / 0.16) ** 2) * brow_arch * 0.055
    brow_y = eye_y + (0.26 if sec_active > 0.25 else 0.13) + brow_h * 0.045 + arch
    z += _g2(absx, ny - slant * 0.45, eye_x * 0.95, brow_y, 0.22, 0.065) * F * (0.065 + brow_over * 0.11 + robust * 0.04)
    if abs(tear) > 0.05:
        z -= _g2(absx, ny, eye_x * 0.82, eye_y - 0.11, 0.09, 0.05) * F * tear * 0.045

    tip_y = -0.15 - nose_len * 0.065
    bridge_cy = (0.07 + tip_y) * 0.5
    bridge_sx = 0.068 + bridge_w * 0.038
    z += _g2(absx, ny, 0.0, bridge_cy, bridge_sx, 0.15 + nose_len * 0.04) * F * (0.075 + nose_h * 0.11 + nose_crest * 0.055)
    z += _g2(absx, ny, 0.0, bridge_cy + 0.02, bridge_sx * 0.85, 0.055) * F * bridge_bump * 0.065
    tip = _g2(absx, ny, 0.0, tip_y, 0.075 + tip_w * 0.045, 0.065) * F
    z += tip * (0.085 + tip_proj * 0.12 + snout * 0.14)
    y += tip * tip_up * 0.065
    wing_x = 0.085 + nostril_flare * 0.045 + nostril_w * 0.025
    wing = _g2(absx, ny, wing_x, tip_y - 0.015, 0.045 + nostril_flare * 0.018, 0.042) * F
    z += wing * (0.04 + nostril_flare * 0.055)
    x += sgn * wing * nostril_flare * 0.04
    z -= _g2(absx, ny, wing_x * 0.78, tip_y - 0.032, 0.032 + nostril_w * 0.014, 0.030) * F * (0.045 + olf_pit * 0.075)
    sept = _g2(absx, ny, 0.0, tip_y - 0.035, 0.024, 0.04) * F
    z += sept * (0.02 + septum * 0.045)
    y -= sept * septum * 0.03
    if nasolabial > 0.05:
        fold_x = 0.16 + np.maximum(0, -0.14 - ny) * 0.25
        z -= _g2(absx, ny, fold_x, -0.26, 0.035, 0.12) * F * nasolabial * 0.038
    if gills > 0.15:
        z -= _g2(absx, ny, 0.36, -0.18, 0.11, 0.12) * F * np.sin(ny * 65.0) * gills * 0.028

    mouth_span = 0.17 + mouth_w * 0.085
    corner_y = -0.36 + (absx / max(0.1, mouth_span)) ** 2 * mouth_slant * 0.065
    z += _g2(absx, ny, 0.0, corner_y + 0.025, mouth_span, 0.030) * F * (0.042 + upper_lip * 0.065)
    z += _g2(absx, ny, 0.0, corner_y - 0.032, mouth_span * 0.86, 0.035) * F * (0.044 + lower_lip * 0.068)
    z -= _g2(absx, ny, 0.0, corner_y - 0.002, mouth_span * 0.95, 0.015) * F * 0.065
    z -= _g2(absx, ny, 0.0, (tip_y - 0.03 + corner_y) * 0.5, 0.032, 0.055) * F * (0.02 + philtrum * 0.038)

    # --- macro skin relief
    if chitin > 0.15 or armor > 0.15:
        pb = (chitin * 0.025 + armor * 0.02) * np.abs(np.sin(ny * 14.0 + absx * 4.0))
        x += nx * pb
        z += nz * pb
    if abs(furrow) > 0.1 or abs(sub_ridges) > 0.1:
        d = _noise3(nx * 2.1, ny * 2.1, nz * 2.1) * (furrow * 0.025 + sub_ridges * 0.025)
        x += nx * d; y += ny * d; z += nz * d
    if nodules > 0.1:
        nod = np.maximum(0, np.sin(nx * 19.0) * np.cos(ny * 19.0) * np.sin(nz * 19.0)) ** 3 * nodules * 0.045
        x += nx * nod; y += ny * nod; z += nz * nod
    if wrinkles > 0.1:
        wm = (front > 0.25) & (ny > 0.15) & (ny < 0.55)
        z += np.where(wm, np.sin(ny * (42.0 + wrinkles * 36.0)) * wrinkles * 0.010 * front, 0.0)

    # --- eigen-identity harmonics
    e = eig
    ed = (e[0] * np.sin(ny * 5.0) * np.cos(absx * 4.0) * 0.022
          + e[1] * np.cos(nz * 6.0) * np.sin(ny * 3.0) * 0.022
          + e[2] * np.sin(absx * 9.0 + ny * 4.0) * 0.018
          + e[3] * np.cos(ny * 8.0 - nz * 5.0) * 0.018
          + e[4] * np.sin(nx * 7.0 * nz) * 0.015
          + e[5] * np.cos((absx + ny) * 10.0) * 0.014
          + e[6] * np.sin((ny - nz) * 9.0) * 0.014
          + e[7] * np.cos(absx * 12.0) * np.sin(nz * 6.0) * 0.012
          + e[8] * np.sin(ny * 11.0) * 0.012)
    x += nx * ed; y += ny * ed; z += nz * ed
    x += skull_asym * 0.03 * np.sin(ny * 3.5)

    return Part("head", np.stack([x, y, z], -1), faces, None, "skin", loop_uvs=loop_uvs, closed=True)


# ---------------------------------------------------------------- transforms
def _euler_xyz(rx, ry, rz):
    cx, sx, cy, sy, cz, sz = np.cos(rx), np.sin(rx), np.cos(ry), np.sin(ry), np.cos(rz), np.sin(rz)
    Rx = np.array([[1, 0, 0], [0, cx, -sx], [0, sx, cx]])
    Ry = np.array([[cy, 0, sy], [0, 1, 0], [-sy, 0, cy]])
    Rz = np.array([[cz, -sz, 0], [sz, cz, 0], [0, 0, 1]])
    return Rx @ Ry @ Rz  # three.js 'XYZ' order


def _xform(verts, pos=(0, 0, 0), rot=(0, 0, 0), scale=(1, 1, 1)):
    return (verts * np.asarray(scale)) @ _euler_xyz(*rot).T + np.asarray(pos)


# ---------------------------------------------------------------- eyes
@lru_cache(maxsize=1)
def _eye_mesh():
    n, _, faces = _uv_sphere(48, 36)
    # planar front projection so the iris faces +z (the browser version's iris pointed sideways)
    uv = np.where(n[:, 2:3] > 0, 0.5 + n[:, :2] * 0.5, 0.02)
    loop_uv = np.concatenate([uv[list(f)] for f in faces])
    return n * 0.11, loop_uv, faces


def build_eyes(v) -> list[Part]:
    eye_x, eye_y, sec_active = eye_layout(v)
    eye_size, orb_depth, eye_slant, tert = v[15], v[17], v[18], v[20]
    base, uv, faces = _eye_mesh()
    parts = []
    s = 0.92 + eye_size * 0.45
    ez = 0.67 + v[28] * 0.07 - orb_depth * 0.04
    for i, side in enumerate((-1, 1)):
        parts.append(Part(f"eye_primary_{i}", _xform(base, (side * eye_x * 0.82, eye_y * 1.05, ez),
                                                     (0, side * 0.16, side * eye_slant * 0.35),
                                                     (s * 1.15, s * 0.85, s)), faces, None, "eye", loop_uvs=uv, closed=True))
    if sec_active > 0.12:
        ss = s * 0.78 * min(1.0, sec_active * 1.2)
        for i, side in enumerate((-1, 1)):
            parts.append(Part(f"eye_secondary_{i}", _xform(base, (side * eye_x * 0.88, (eye_y + 0.18) * 1.05, ez - 0.04),
                                                           (-0.08, side * 0.18, side * eye_slant * 0.3),
                                                           (ss * 1.15, ss * 0.8, ss)), faces, None, "eye", loop_uvs=uv, closed=True))
    if tert > 0.3:
        ts = (tert - 0.25) * 0.85
        parts.append(Part("eye_tertiary", _xform(base, (0, 0.36, 0.72), (0, 0, 0), (ts * 1.1, ts * 0.75, ts)),
                          faces, None, "eye", loop_uvs=uv, closed=True))
    return parts


# ---------------------------------------------------------------- ears
def _quad_bezier(p0, p1, p2, n=16):
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    return (1 - t) ** 2 * p0 + 2 * (1 - t) * t * p1 + t ** 2 * p2


def build_ears(v) -> list[Part]:
    ear_size = (v[60] + 0.75) * 0.6
    if ear_size <= 0.08:
        return []
    point = max(0.0, (v[61] + 0.3) * 0.9)
    flare, height = v[62], v[63] * 0.12
    lobe = 0.09 + (v[64] + 1) * 0.06
    frill = max(0.0, v[65])
    taper = (v[71] + 1) * 0.5
    s = 0.16 + ear_size * 0.22
    wm = 1.15 - taper * 0.42
    parts = []
    for i, side in enumerate((-1, 1)):
        P = lambda a, b: np.array([side * a, b])
        p0 = P(0, -lobe)
        p1 = P(s * (0.58 + frill * 0.5) * wm, -s * 0.1)
        p2 = P(s * (0.52 + point * 0.75 + frill * 0.85 + taper * 0.28), s * (0.78 + point * 0.55 + frill * 0.35 + taper * 0.22))
        p3 = P(0, s * 0.48)
        outline = np.concatenate([
            _quad_bezier(p0, P(s * 0.45 * wm, -lobe * 1.2), p1),
            _quad_bezier(p1, P(s * (0.82 + frill * 0.6) * wm, s * 0.35), p2),
            _quad_bezier(p2, P(s * 0.32 * wm, s * (0.85 + point * 0.15)), p3),
            _quad_bezier(p3, (p3 + p0) / 2, p0),
        ])
        c = np.array([side * s * 0.26, s * 0.12])
        K, M = 7, len(outline)
        rings = [c + (outline - c) * (k / K) for k in range(1, K + 1)]
        grid = np.concatenate([[c], *rings])                      # (1 + K*M, 2)
        rr = np.concatenate([[0.0], *[np.full(M, k / K) for k in range(1, K + 1)]])
        # front surface: cupped concha + outward-curled helix rim
        thick = max(0.014, 0.036 - taper * 0.016)
        zf = thick - 0.05 * s * np.sin(np.pi * np.clip(rr, 0, 1)) ** 1.5 + 0.06 * s * np.clip(rr - 0.8, 0, None) / 0.2
        zb = np.zeros_like(rr) - 0.012 * rr
        verts = np.concatenate([np.c_[grid, zf], np.c_[grid, zb]])
        nf = len(grid)
        faces = []
        idx = lambda k, m: 0 if k == 0 else 1 + (k - 1) * M + (m % M)
        for m in range(M):
            a, b = idx(1, m), idx(1, m + 1)
            faces.append((0, a, b) if side > 0 else (0, b, a))
            faces.append((nf, nf + b, nf + a) if side > 0 else (nf, nf + a, nf + b))
        for k in range(1, K):
            for m in range(M):
                a, b, cc, d = idx(k, m), idx(k, m + 1), idx(k + 1, m + 1), idx(k + 1, m)
                faces.append((a, d, cc, b) if side < 0 else (a, b, cc, d))
                faces.append((nf + a, nf + b, nf + cc, nf + d) if side < 0 else (nf + a, nf + d, nf + cc, nf + b))
        for m in range(M):  # rim wall
            a, b = idx(K, m), idx(K, m + 1)
            faces.append((a, b, nf + b, nf + a) if side < 0 else (a, nf + a, nf + b, b))
        head_half_w = 0.72 + v[3] * 0.11
        verts = _xform(verts, (side * head_half_w, 0.02 + height, -0.05),
                       (0, side * (-0.52 + flare * 0.36), side * (0.08 + point * 0.08)))
        # borrow skin from the side of the head in the texture atlas (u=0 / 0.5 are the head's sides)
        uv = np.c_[(0.5 if side > 0 else 0.0) + (grid[:, 0] - c[0]) * 0.15, 0.55 + (grid[:, 1] - c[1]) * 0.15]
        parts.append(Part(f"ear_{i}", verts, faces, np.vstack([uv, uv]), "skin"))
    return parts


# ---------------------------------------------------------------- tubes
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
    T /= np.linalg.norm(T, axis=1, keepdims=True)
    # parallel-transport frames
    ref = np.array([0, 0, 1.0]) if abs(T[0, 2]) < 0.9 else np.array([1.0, 0, 0])
    N = [np.cross(T[0], ref)]
    N[0] /= np.linalg.norm(N[0])
    for i in range(1, len(C)):
        nn = N[-1] - T[i] * np.dot(N[-1], T[i])
        N.append(nn / (np.linalg.norm(nn) + 1e-12))
    N = np.array(N)
    B = np.cross(T, N)
    t = np.linspace(0, 1, len(C))
    r = radius * np.maximum(0.04, (1 - t) ** taper_pow)
    if ridges > 0:  # keratin growth rings, fading toward the tip
        r = r * (1 + ridges * 0.09 * np.sin(t * 46.0) ** 8 * (1 - t))
    a = np.linspace(0, 2 * np.pi, radial, endpoint=False)
    ring = (np.cos(a)[None, :, None] * N[:, None, :] + np.sin(a)[None, :, None] * B[:, None, :]) * r[:, None, None]
    verts = (C[:, None, :] + ring).reshape(-1, 3)
    faces = []
    for i in range(len(C) - 1):
        for j in range(radial):
            a0, a1 = i * radial + j, i * radial + (j + 1) % radial
            faces.append((a0, a0 + radial, a1 + radial, a1))
    tip = len(verts)
    verts = np.vstack([verts, C[-1] + T[-1] * radius * 0.02])
    base = (len(C) - 1) * radial
    for j in range(radial):
        faces.append((base + j, tip, base + (j + 1) % radial))
    uv = np.stack([np.tile(np.arange(radial) / radial, len(C)), np.repeat(t, radial)], -1)
    uv = np.vstack([uv, [[0, 1]]])
    return Part(name, verts, faces, uv, material)


def build_appendages(v) -> list[Part]:
    parts = []
    horn, curve = v[66], v[67]
    if horn > 0.12:
        L = 0.35 + horn * 0.75
        for i, side in enumerate((-1, 1)):
            pts = [(side * 0.34, 0.56, 0.16),
                   (side * (0.48 + L * 0.22), 0.78 + L * 0.25, 0.05 - curve * 0.28),
                   (side * (0.55 + L * 0.35 - curve * 0.15), 0.92 + L * 0.52, -0.18 - curve * 0.45)]
            parts.append(_tube(pts, 0.078, 0.85, 48, 18, ridges=1.0, name=f"horn_{i}"))
    if v[68] > 0.15:
        L = 0.14 + v[68] * 0.32
        for i, side in enumerate((-1, 1)):
            pts = [(side * 0.30, 0.30, 0.62), (side * (0.36 + L * 0.22), 0.38 + L * 0.22, 0.72 + L * 0.25),
                   (side * (0.42 + L * 0.35), 0.48 + L * 0.42, 0.66 + L * 0.12)]
            parts.append(_tube(pts, 0.036, 0.9, 24, 12, ridges=0.6, name=f"brow_horn_{i}"))
    if v[72] > 0.15:
        for k in range(3 if v[72] > 0.55 else 2):
            for i, side in enumerate((-1, 1)):
                L = 0.12 + v[72] * 0.22 * (1 - k * 0.18)
                y0, z0 = -0.04 - k * 0.11, 0.44 - k * 0.10
                pts = [(side * 0.52, y0, z0), (side * (0.64 + L * 0.55), y0 - 0.03, z0 - L * 0.35),
                       (side * (0.70 + L * 0.95), y0 - 0.07, z0 - L * 0.75)]
                parts.append(_tube(pts, 0.026, 0.95, 16, 10, name=f"cheek_spine_{k}_{i}"))
    if v[69] > 0.05:
        L = 0.35 + (v[70] + 1) * 0.32
        for p in range(2 if v[69] > 0.55 else 1):
            for i, side in enumerate((-1, 1)):
                y0, z0 = -0.22 - p * 0.14, 0.24 - p * 0.08
                pts = [(side * 0.46, y0, z0), (side * (0.66 + p * 0.06), y0 - L * 0.38, z0 + 0.05),
                       (side * (0.72 + p * 0.08), y0 - L * 0.78, z0 - 0.08),
                       (side * (0.64 + p * 0.12), y0 - L * 1.05, z0 - 0.02)]
                parts.append(_tube(pts, 0.034, 0.92, 40, 12, name=f"tendril_{p}_{i}", material="skin_tube"))
    return parts


def build_parts(v) -> list[Part]:
    v = np.asarray(v, dtype=np.float64)
    return [build_head(v), *build_eyes(v), *build_ears(v), *build_appendages(v)]
