"""Hybrid (120-D continuous + 10 categorical) -> seamless 3D procedural skin & eye textures.

All dermal micro-structures (mottling, pores, Langer sulci, Voronoi scales, chitin plates,
freckles, nodules, branching veins, and photophores) are synthesized from cached 3D fields
evaluated directly on the unit sphere (nx, ny, nz):
  1. Zero UV seams across u = 0 <-> 1 and zero polar stretching.
  2. Smooth & continuous in the 120-D vector `v` (no hash-scrambling when dragging sliders).
  3. Anatomically synchronized with `cats` (0/1/2/3/4/6 eyes, mouthless/lipped/mandible/orifice,
     noseless/slits/bridged/snout, dermis/scales/carapace/mucosal, and 5 biolum patterns).

UV convention matches `geometry.py`: u = 0.5 is the front face centerline (+z),
u = 0 / 1 is the posterior skull (-z), and image row 0 is v_uv = 1 (crown, +y).
"""
from __future__ import annotations

import colorsys
from functools import lru_cache
import numpy as np

from .expressions import expression_channels, is_neutral_expr
from .geometry import eye_specs
from .latent import latent_to_hue, normalize_cats


def hsl(h, s, l):
    """h in degrees, s and l in 0..100 (CSS style) -> rgb 0..1."""
    r, g, b = colorsys.hls_to_rgb((float(h) % 360.0) / 360.0, np.clip(l, 0, 100) / 100.0, np.clip(s, 0, 100) / 100.0)
    return np.array([r, g, b], dtype=np.float32)


def _smoothstep(e0, e1, x):
    t = np.clip((x - e0) / (e1 - e0 + 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _hash3(ix: np.ndarray, iy: np.ndarray, iz: np.ndarray, seed: int = 0) -> np.ndarray:
    """Fast vectorized 3D integer lattice hash -> float32 in [0, 1)."""
    h = (ix * np.int64(73856093)) ^ (iy * np.int64(19349663)) ^ (iz * np.int64(83492791)) ^ np.int64(seed * 2654435761)
    h = ((h >> 16) ^ h) * np.int64(0x45D9F3B)
    h = ((h >> 16) ^ h) & np.int64(0xFFFFFF)
    return h.astype(np.float32) / np.float32(0x1000000)


def _vnoise3(px: np.ndarray, py: np.ndarray, pz: np.ndarray, seed: int = 0) -> np.ndarray:
    """Smooth 3D trilinear value noise in [0, 1] evaluated on arrays of arbitrary shape."""
    ix = np.floor(px).astype(np.int64)
    iy = np.floor(py).astype(np.int64)
    iz = np.floor(pz).astype(np.int64)
    fx = (px - ix).astype(np.float32)
    fy = (py - iy).astype(np.float32)
    fz = (pz - iz).astype(np.float32)
    ux = fx * fx * (3.0 - 2.0 * fx)
    uy = fy * fy * (3.0 - 2.0 * fy)
    uz = fz * fz * (3.0 - 2.0 * fz)

    c000 = _hash3(ix, iy, iz, seed)
    c100 = _hash3(ix + 1, iy, iz, seed)
    c010 = _hash3(ix, iy + 1, iz, seed)
    c110 = _hash3(ix + 1, iy + 1, iz, seed)
    c001 = _hash3(ix, iy, iz + 1, seed)
    c101 = _hash3(ix + 1, iy, iz + 1, seed)
    c011 = _hash3(ix, iy + 1, iz + 1, seed)
    c111 = _hash3(ix + 1, iy + 1, iz + 1, seed)

    c00 = c000 + ux * (c100 - c000)
    c10 = c010 + ux * (c110 - c010)
    c01 = c001 + ux * (c101 - c001)
    c11 = c011 + ux * (c111 - c011)
    c0 = c00 + uy * (c10 - c00)
    c1 = c01 + uy * (c11 - c01)
    return c0 + uz * (c1 - c0)


def _worley3(px: np.ndarray, py: np.ndarray, pz: np.ndarray, seed: int = 1):
    """Fast 8-neighbor 3D Worley/Voronoi cellular field -> (f1, border=f2-f1, cell_rank in [0,1])."""
    bx = np.floor(px - 0.5).astype(np.int64)
    by = np.floor(py - 0.5).astype(np.int64)
    bz = np.floor(pz - 0.5).astype(np.int64)

    d1 = np.full(px.shape, 1e9, dtype=np.float32)
    d2 = np.full(px.shape, 1e9, dtype=np.float32)
    rank = np.zeros(px.shape, dtype=np.float32)

    for dx in (0, 1):
        cx = bx + dx
        for dy in (0, 1):
            cy = by + dy
            for dz in (0, 1):
                cz = bz + dz
                jx = cx + 0.18 + 0.64 * _hash3(cx, cy, cz, seed)
                jy = cy + 0.18 + 0.64 * _hash3(cx, cy, cz, seed + 17)
                jz = cz + 0.18 + 0.64 * _hash3(cx, cy, cz, seed + 31)
                dist2 = (px - jx) ** 2 + (py - jy) ** 2 + (pz - jz) ** 2
                closer = dist2 < d1
                second = (~closer) & (dist2 < d2)
                d2 = np.where(closer, d1, np.where(second, dist2, d2))
                d1 = np.where(closer, dist2, d1)
                r_cell = _hash3(cx, cy, cz, seed + 53)
                rank = np.where(closer, r_cell, rank)

    f1 = np.sqrt(np.maximum(d1, 0.0))
    f2 = np.sqrt(np.maximum(d2, 0.0))
    return f1, f2 - f1, rank


def blur_wrap_u(img: np.ndarray, sigma: float) -> np.ndarray:
    """Fast 3-pass box blur wrapping horizontally (axis 1, seamless u) and clamping vertically (axis 0)."""
    w = max(1, int(round(np.sqrt(12.0 * sigma * sigma / 3.0 + 1.0))))
    if w <= 1:
        return img.astype(np.float32)
    out = img.astype(np.float32)
    pad_lo, pad_hi = w // 2 + 1, w - w // 2
    for axis, mode in ((0, "edge"), (1, "wrap")):
        for _ in range(3):
            pad = [(0, 0)] * out.ndim
            pad[axis] = (pad_lo, pad_hi)
            c = np.cumsum(np.pad(out, pad, mode=mode), axis=axis)
            hi = np.take(c, np.arange(w, w + out.shape[axis]), axis=axis)
            lo = np.take(c, np.arange(0, out.shape[axis]), axis=axis)
            out = (hi - lo) / np.float32(w)
    return out


@lru_cache(maxsize=4)
def _spherical_basis(size: int) -> dict[str, np.ndarray]:
    """Precompute seamless 3D spherical basis textures once per resolution (~120 ms at 1024x1024)."""
    u = (np.arange(size, dtype=np.float32) + 0.5) / size
    v_uv = 1.0 - (np.arange(size, dtype=np.float32) + 0.5) / size
    PH = (2.0 * np.pi * u)[None, :]
    TH = (np.pi * (1.0 - v_uv))[:, None]

    nx = (-np.sin(PH) * np.sin(TH)).astype(np.float32)
    ny = np.broadcast_to(np.cos(TH).astype(np.float32), (size, size)).copy()
    nz = (-np.cos(PH) * np.sin(TH)).astype(np.float32)

    # Multi-octave 3D fBM for organic pigment clouding & mottling
    n1 = _vnoise3(nx * 2.4, ny * 2.4, nz * 2.4, seed=11)
    n2 = _vnoise3(nx * 5.1 + 3.7, ny * 5.1 - 1.9, nz * 5.1 + 2.3, seed=22)
    n3 = _vnoise3(nx * 10.7 - 2.1, ny * 10.7 + 4.4, nz * 10.7 - 3.3, seed=33)
    n4 = _vnoise3(nx * 22.3 + 1.4, ny * 22.3 - 2.8, nz * 22.3 + 5.1, seed=44)
    fbm_macro = (0.52 * n1 + 0.28 * n2 + 0.14 * n3 + 0.06 * n4).astype(np.float32)

    # Domain-warped biological camouflage / chromatophore field
    wx = nx * 4.2 + (n1 - 0.5) * 1.4
    wy = ny * 4.2 + (n2 - 0.5) * 1.4
    wz = nz * 4.2 + (n3 - 0.5) * 1.4
    camo_field = (0.62 * _vnoise3(wx, wy, wz, seed=55) + 0.38 * _vnoise3(wx * 2.1, wy * 2.1, wz * 2.1, seed=66)).astype(np.float32)

    # Branching 3D ridged-multifractal vascular capillary/vein tree
    vx = nx * 5.8 + (n2 - 0.5) * 0.85
    vy = ny * 5.8 + (n3 - 0.5) * 0.85
    vz = nz * 5.8 + (n1 - 0.5) * 0.85
    r1 = 1.0 - np.abs(2.0 * _vnoise3(vx, vy, vz, seed=77) - 1.0)
    r2 = 1.0 - np.abs(2.0 * _vnoise3(vx * 2.15 + 1.7, vy * 2.15 - 1.3, vz * 2.15 + 0.9, seed=88) - 1.0)
    vein_tree = np.clip(0.68 * (r1 ** 7) + 0.42 * (r1 ** 3) * (r2 ** 6), 0.0, 1.0).astype(np.float32)

    # 3D Worley polygonal scales (finer around midface eyes/mouth, broader on vault/jaw like real reptiles)
    # Use two octave grids so `Dermal Scale Density` blends smoothly from coarse shields to fine scales
    sf_coarse_f1, sf_coarse_edge, sf_coarse_rank = _worley3(nx * 18.0, ny * 18.0, nz * 18.0, seed=101)
    sf_fine_f1, sf_fine_edge, sf_fine_rank = _worley3(nx * 34.0, ny * 34.0, nz * 34.0, seed=131)

    # Chitinous armor plate Voronoi cells (macro exoskeletal plates)
    ch_f1, ch_edge, ch_rank = _worley3(nx * 6.5, ny * 7.5, nz * 6.5, seed=151)

    # Continuous freckle & dermal nodule 3D spot lattices (rank-thresholded for smooth slider behavior)
    fr_f1, _, fr_rank = _worley3(nx * 29.0, ny * 29.0, nz * 29.0, seed=181)
    nd_f1, _, nd_rank = _worley3(nx * 16.5, ny * 16.5, nz * 16.5, seed=211)

    # Fine skin micro-relief: pores + crisscross Langer skin sulci
    pore_f1, sulci_edge, pore_rank = _worley3(nx * 68.0, ny * 68.0, nz * 68.0, seed=241)
    micro_grain = _vnoise3(nx * 95.0, ny * 95.0, nz * 95.0, seed=271)

    return dict(
        nx=nx, ny=ny, nz=nz,
        fbm_macro=fbm_macro,
        camo_field=camo_field,
        vein_tree=vein_tree,
        sf_coarse_f1=sf_coarse_f1, sf_coarse_edge=sf_coarse_edge, sf_coarse_rank=sf_coarse_rank,
        sf_fine_f1=sf_fine_f1, sf_fine_edge=sf_fine_edge, sf_fine_rank=sf_fine_rank,
        ch_edge=ch_edge, ch_rank=ch_rank,
        fr_f1=fr_f1, fr_rank=fr_rank,
        nd_f1=nd_f1, nd_rank=nd_rank,
        pore_f1=pore_f1, sulci_edge=sulci_edge, pore_rank=pore_rank,
        micro_grain=micro_grain,
    )


def skin_textures(v: np.ndarray, size: int = 1024, cats: dict[str, str] | None = None, expr=None):
    """Return `(albedo (S,S,3), bump (S,S), roughness (S,S), emission (S,S,3), material_params)`."""
    v = np.asarray(v, dtype=np.float64)
    cats = normalize_cats(cats, v)
    expr_ch = None if is_neutral_expr(expr) else expression_channels(expr)
    B = _spherical_basis(size)
    nx, ny, nz = B["nx"], B["ny"], B["nz"]
    absx = np.abs(nx)
    front = np.maximum(0.0, nz)

    integ = cats["integument"]
    ntype = cats["nose_type"]
    mtype = cats["mouth_type"]
    bpat = cats["biolum_pattern"]

    # ---- Chromatics & Pigmentation parameters
    undertone = v[101] * 18.0
    base_hue = (latent_to_hue(v[90]) + undertone) % 360.0
    base_sat = float(np.clip(36.0 + v[91] * 32.0, 6.0, 86.0))
    base_lum = float(np.clip(38.0 + v[92] * 22.0 - v[104] * 15.0, 12.0, 76.0))
    mottle_hue = (base_hue + v[93] * 85.0) % 360.0
    mottle_c = (v[94] + 1.0) * 0.5
    spot_d = (v[95] + 1.0) * 0.5
    dv = v[96]
    orb_shadow = (v[97] + 1.0) * 0.5
    lip_pig = (v[98] + 1.0) * 0.5
    chitin_dark = (v[100] + 1.0) * 0.5
    stripes = (v[102] + 1.0) * 0.5
    camo = (v[103] + 1.0) * 0.5

    scale_d = max(0.55 if integ == "scales" else 0.0, (v[75] + 1.0) * 0.5)
    chitin_amt = max(0.60 if integ == "carapace" else 0.0, (v[76] + 1.0) * 0.5)
    veins = (v[78] + 1.0) * 0.5
    pores = (v[79] + 1.0) * 0.5
    nodules = (v[80] + 1.0) * 0.5
    scars = (v[81] + 1.0) * 0.5
    wrinkles = (v[83] + 1.0) * 0.5
    wet = max(0.68 if integ == "mucosal" else 0.0, (v[84] + 1.0) * 0.5)
    sss_warm = (v[87] + 1.0) * 0.5

    vf = mr = wb = pm = bs = gul_fl = 0.0
    if expr_ch is not None:
        vf = expr_ch["vascular_flush"]
        mr = max(0.0, expr_ch["mottle_ripple"])
        wb = expr_ch["wet_boost"]
        pm = max(0.0, expr_ch["pilomotor"])
        bs = expr_ch["biolum_surge"]
        gul_fl = max(0.0, vf * 0.75 + expr_ch["gular_inflate"] * 0.55)
        base_sat = float(np.clip(base_sat * (1.0 + 0.32 * vf), 4.0, 92.0))
        base_lum = float(np.clip(base_lum - max(0.0, vf) * 3.5 + max(0.0, -vf) * 3.0, 10.0, 80.0))
        orb_shadow = float(np.clip(orb_shadow + max(0.0, -vf) * 0.38, 0.0, 1.0))
        sss_warm = float(np.clip(sss_warm + vf * 0.55, 0.0, 1.25))
        veins = float(np.clip(veins + max(0.0, vf) * 0.28, 0.0, 1.0))
        mottle_c = float(np.clip(mottle_c + mr * 0.36, 0.0, 1.0))
        stripes = float(np.clip(stripes + mr * 0.25, 0.0, 1.0))
        wet = float(np.clip(wet + wb * 0.34, 0.0, 1.0))

    # ---- 1. Base Albedo: Dorsal-Ventral & Countershading Gradient in 3D (ny, nz)
    c_dorsal = hsl(base_hue, base_sat, max(7.0, base_lum - dv * 15.0 - chitin_dark * 9.0))
    c_mid = hsl(base_hue, base_sat, base_lum)
    c_ventral = hsl((base_hue + 14.0) % 360.0, max(6.0, base_sat - 10.0), min(82.0, base_lum + dv * 14.0 + 4.0))

    # Dorsal = crown/back, Ventral = under-jaw/throat/central face countershading
    vent_f = np.clip((0.35 - ny) * 0.65 + front * 0.25, 0.0, 1.0)[..., None]
    dors_f = np.clip((ny - 0.05) * 0.75 + np.maximum(0.0, -nz) * 0.30, 0.0, 1.0)[..., None]
    albedo = c_mid[None, None, :] * (1.0 - 0.55 * dors_f) + c_dorsal[None, None, :] * (0.55 * dors_f)
    albedo = albedo * (1.0 - 0.48 * vent_f) + c_ventral[None, None, :] * (0.48 * vent_f)

    # Subdermal blood/ichor warmth across thin vascularized zones (cheeks, nose, ears, eyelids, gular pouch)
    if sss_warm > 0.08 and integ != "carapace":
        ichor_col = hsl((base_hue * 0.30 + 8.0) % 360.0, min(88.0, base_sat + 28.0), min(62.0, base_lum + 8.0))
        cheek_flush = np.exp(-(((absx - 0.32) / 0.22) ** 2 + ((ny + 0.06) / 0.18) ** 2)) * front
        nose_flush = np.exp(-((absx / 0.12) ** 2 + ((ny + 0.14) / 0.12) ** 2)) * front * (0.0 if ntype == "none" else 1.0)
        ear_flush = np.exp(-(((absx - 0.92) / 0.18) ** 2 + ((ny - 0.04) / 0.22) ** 2))
        throat_flush = np.exp(-((absx / 0.24) ** 2 + ((ny + 0.58) / 0.16) ** 2)) * front * gul_fl
        flush = np.clip(cheek_flush * 0.75 + nose_flush * 0.85 + ear_flush * 0.65 + throat_flush * 0.85, 0.0, 1.0)[..., None] * min(0.62, sss_warm * 0.32)
        albedo = albedo * (1.0 - flush) + ichor_col[None, None, :] * flush

    # Continuous 3D multi-octave dermal mottling (zero discontinuous jumps)
    fbm = B["fbm_macro"]
    c_mottle_hi = hsl(mottle_hue, min(90.0, base_sat + 12.0), min(82.0, base_lum + 13.0))
    c_mottle_lo = hsl((mottle_hue - 18.0) % 360.0, min(90.0, base_sat + 8.0), max(6.0, base_lum - 14.0))
    m_hi = _smoothstep(0.50, 0.80, fbm)[..., None] * (0.08 + mottle_c * 0.34)
    m_lo = _smoothstep(0.50, 0.20, fbm)[..., None] * (0.08 + mottle_c * 0.34)
    albedo = albedo * (1.0 - m_hi) + c_mottle_hi[None, None, :] * m_hi
    albedo = albedo * (1.0 - m_lo) + c_mottle_lo[None, None, :] * m_lo

    # Biological Camouflage / Chromatophore blotches (smoothly controlled by v[103])
    if camo > 0.18 or integ == "mucosal":
        c_eff = max(0.28 if integ == "mucosal" else 0.0, camo)
        cf = B["camo_field"]
        blotch1 = _smoothstep(0.56, 0.68, cf)[..., None] * ((c_eff - 0.12) * 0.48)
        blotch2 = _smoothstep(0.42, 0.30, cf)[..., None] * ((c_eff - 0.12) * 0.42)
        col_b1 = hsl((mottle_hue + 32.0) % 360.0, min(88.0, base_sat + 14.0), max(6.0, base_lum - 16.0))
        col_b2 = hsl((mottle_hue - 26.0) % 360.0, max(8.0, base_sat - 6.0), min(84.0, base_lum + 12.0))
        if integ == "mucosal":
            # Cephalopod ring-chromatophores around blotch perimeters
            ring_c = np.exp(-(((cf - 0.60) / 0.028) ** 2))[..., None] * (c_eff * 0.42)
            albedo = albedo * (1.0 - ring_c) + col_b1[None, None, :] * ring_c
        albedo = albedo * (1.0 - blotch1) + col_b1[None, None, :] * blotch1
        albedo = albedo * (1.0 - blotch2) + col_b2[None, None, :] * blotch2

    # Contoured 3D Tiger/Zebra Bio-Striping (smoothly warped around anatomy)
    if stripes > 0.25:
        freq_s = 10.0 + stripes * 22.0
        phase = ny * freq_s + np.abs(nx) * 3.8 + (fbm - 0.5) * 3.6 - nz * 2.2
        band = (_smoothstep(0.55, 0.92, np.sin(phase)))[..., None] * ((stripes - 0.22) * 0.45)
        col_st = hsl(mottle_hue, min(88.0, base_sat + 10.0), max(5.0, base_lum - 20.0))
        albedo = albedo * (1.0 - band) + col_st[None, None, :] * band

    # Rank-gated 3D Freckles / Dermal Spots (fade in smoothly without jumping)
    if spot_d > 0.06:
        active_sp = _smoothstep(B["fr_rank"] - 0.06, B["fr_rank"] + 0.06, spot_d * 0.88)
        spot_shape = _smoothstep(0.36, 0.10, B["fr_f1"]) * active_sp
        col_sp = hsl((mottle_hue - 12.0) % 360.0, min(90.0, base_sat + 16.0), max(5.0, base_lum - 22.0))
        a_sp = (spot_shape * (0.28 + spot_d * 0.42))[..., None]
        albedo = albedo * (1.0 - a_sp) + col_sp[None, None, :] * a_sp

    # ---- 2. Bump (0.5 neutral) & Roughness Map Initialization
    bump = np.full((size, size), 0.5, dtype=np.float32)
    base_rough = float(np.clip(0.56 - wet * 0.38 + pores * 0.12, 0.09, 0.82))
    rough = np.full((size, size), base_rough, dtype=np.float32)

    # Dermal Micro-Relief by Integument Class
    if integ == "dermis":
        # Fine Langer skin sulci + micro-pores + grain
        sulci = _smoothstep(0.09, 0.0, B["sulci_edge"])
        pore_pit = _smoothstep(0.24, 0.04, B["pore_f1"]) * _smoothstep(0.35, 0.75, B["pore_rank"])
        p_strength = 0.05 + pores * 0.14
        bump -= sulci * (p_strength * 0.45) + pore_pit * p_strength
        bump += (B["micro_grain"] - 0.5) * 0.035
        rough += sulci * 0.06 + pore_pit * 0.08 - (B["fbm_macro"] - 0.5) * 0.05

    elif integ == "scales" or v[75] > 0.35:
        # Blend fine midface scales and larger cranial/jaw shields
        midface_f = np.exp(-((absx / 0.36) ** 2 + ((ny - 0.0) / 0.38) ** 2)) * front
        w_fine = np.clip(0.35 + 0.45 * scale_d + 0.35 * midface_f, 0.0, 1.0)
        s_edge = B["sf_fine_edge"] * w_fine + B["sf_coarse_edge"] * (1.0 - w_fine)
        s_f1 = B["sf_fine_f1"] * w_fine + B["sf_coarse_f1"] * (1.0 - w_fine)

        groove = _smoothstep(0.11, 0.01, s_edge)
        dome = np.clip(1.0 - (s_f1 * 1.45) ** 2, 0.0, 1.0)
        sc_amt = max(0.55 if integ == "scales" else 0.0, max(0.0, (v[75] - 0.30) / 0.70))
        bump = bump + (dome * 0.26 - groove * 0.30) * sc_amt
        # Darken inter-scale hinge crevices & make scale crowns glossier than crevices
        crevice_ao = (groove * sc_amt * 0.42)[..., None]
        albedo *= 1.0 - crevice_ao
        rough = np.clip(rough - dome * 0.14 * sc_amt + groove * 0.22 * sc_amt, 0.08, 0.90)

    if integ == "carapace" or v[76] > 0.45:
        c_eff = max(0.60 if integ == "carapace" else 0.0, max(0.0, (v[76] - 0.40) / 0.60))
        suture = _smoothstep(0.068, 0.008, B["ch_edge"])
        plate_var = (B["ch_rank"] - 0.5) * 0.08
        bump = bump - suture * (0.34 * c_eff) + plate_var * c_eff + (B["micro_grain"] - 0.5) * 0.02
        suture_col = hsl(base_hue, max(5.0, base_sat - 14.0), max(4.0, base_lum * 0.35 - chitin_dark * 10.0))
        s_a = (suture * c_eff * 0.62)[..., None]
        albedo = albedo * (1.0 - s_a) + suture_col[None, None, :] * s_a
        rough = np.clip(rough * (1.0 - 0.35 * c_eff) + suture * 0.28 * c_eff, 0.08, 0.88)

    if integ == "mucosal":
        # Glistening wet mucus sheen with smooth organic undulations
        bump += (B["camo_field"] - 0.5) * 0.05
        rough = np.clip(0.11 + (1.0 - wet) * 0.16 + (B["fbm_macro"] - 0.5) * 0.04, 0.06, 0.34)

    # Dermal Nodules (rank-gated 3D bumps)
    if nodules > 0.12:
        act_nd = _smoothstep(B["nd_rank"] - 0.07, B["nd_rank"] + 0.07, (nodules - 0.08) * 0.75)
        nod_dome = _smoothstep(0.34, 0.05, B["nd_f1"]) * act_nd
        bump += nod_dome * (0.28 * nodules)
        col_nd = hsl(base_hue, max(6.0, base_sat - 10.0), min(85.0, base_lum + 10.0))
        albedo = albedo * (1.0 - (nod_dome * 0.25)[..., None]) + col_nd[None, None, :] * (nod_dome * 0.25)[..., None]

    # Branching Subdermal Vascular Veining (3D ridged multifractal)
    if veins > 0.12 and integ != "carapace":
        thin_skin = np.clip(0.45 + 0.55 * np.exp(-(((absx - 0.42) / 0.32) ** 2)) + 0.35 * np.maximum(0.0, -ny - 0.35), 0.0, 1.2)
        v_mask = B["vein_tree"] * thin_skin * veins
        vein_col = hsl((base_hue + 145.0 + v[99] * 65.0) % 360.0, 52.0, max(10.0, base_lum * 0.52))
        va = np.clip(v_mask * 0.58, 0.0, 0.65)[..., None]
        albedo = albedo * (1.0 - va) + vein_col[None, None, :] * va
        bump += v_mask * 0.14

    # Fixed-trajectory Scar / Callus Relief (smoothly controlled by v[81])
    if scars > 0.22:
        sc_eff = (scars - 0.20) / 0.80
        # Asymmetric diagonal scar across brow/cheek + secondary jaw scar
        d_s1 = np.abs((nx - 0.18) * 0.82 + (ny - 0.08) * 0.57 + (B["fbm_macro"] - 0.5) * 0.03)
        l_s1 = _smoothstep(0.22, 0.08, np.hypot(nx - 0.18, ny - 0.08)) * front
        s1 = _smoothstep(0.014, 0.002, d_s1) * l_s1 * sc_eff
        scar_col = hsl(base_hue, max(5.0, base_sat - 18.0), min(84.0, base_lum + 16.0))
        albedo = albedo * (1.0 - (s1 * 0.52)[..., None]) + scar_col[None, None, :] * (s1 * 0.52)[..., None]
        bump -= s1 * 0.26
        rough += s1 * 0.14

    # Forehead & Periorbital Wrinkles
    if wrinkles > 0.18:
        w_eff = (wrinkles - 0.15) / 0.85
        fh_zone = np.exp(-((absx / 0.28) ** 2 + ((ny - 0.34) / 0.11) ** 2)) * front
        w_wave = _smoothstep(0.65, 0.98, np.sin(ny * (52.0 + wrinkles * 28.0) + (fbm - 0.5) * 2.2))
        bump -= fh_zone * w_wave * w_eff * 0.16
        albedo *= 1.0 - (fh_zone * w_wave * w_eff * 0.12)[..., None]

    # ---- 3. Synchronized Anatomical Cavity & Feature Pigmentation (Eyes, Nostrils, Lips)
    # Periorbital shadowing & wet eyelid margin matched to exact `eye_specs(v, cats)`
    specs = eye_specs(v, cats)
    if specs:
        for sp in specs:
            enx, eny = sp["nx"], sp["ny"]
            rx = 0.145 * sp["scale"]
            ry = 0.108 * sp["scale"]
            d_eye = np.hypot((nx - enx) / rx, (ny - eny) / ry)
            peri = np.exp(-0.5 * (d_eye ** 2)) * front
            sh_col = hsl((base_hue + 210.0) % 360.0, min(60.0, base_sat + 10.0), max(4.0, base_lum * 0.22))
            a_peri = (peri * (0.20 + orb_shadow * 0.42))[..., None]
            albedo = albedo * (1.0 - a_peri) + sh_col[None, None, :] * a_peri
            # Wet glossy tear-line rim along eyelid margin
            lid_rim = np.exp(-(((d_eye - 0.58) / 0.14) ** 2)) * front
            rough = np.where(lid_rim > 0.05, rough * (1.0 - 0.55 * lid_rim) + 0.08 * (0.55 * lid_rim), rough)
    else:
        # Blind / eyeless subtle fused-socket shading
        eye_x = 0.27 + v[16] * 0.085
        peri = np.exp(-0.5 * (((absx - eye_x) / 0.15) ** 2 + ((ny - 0.115) / 0.09) ** 2)) * front
        albedo *= 1.0 - (peri * orb_shadow * 0.18)[..., None]

    # Nostril / olfactory cavity darkening (prevents glowing pink/green nostrils under SSS)
    tip_y = -0.145 - v[36] * 0.065
    if ntype in ("bridged", "snout"):
        wing_x = 0.082 + v[41] * 0.042 + v[31] * 0.022 + (0.022 if ntype == "snout" else 0.0)
        naris_x = wing_x * 0.72
        naris_y = tip_y - 0.030 + v[38] * 0.018
        naris_m = np.exp(-0.5 * (((absx - naris_x) / (0.026 + (v[31] + 1.0) * 0.011)) ** 2 + ((ny - naris_y) / 0.020) ** 2)) * front
        albedo *= 1.0 - (naris_m * 0.78)[..., None]
        # Subtle dewy nose tip specular highlight
        tip_dew = np.exp(-0.5 * ((absx / 0.08) ** 2 + ((ny - tip_y) / 0.06) ** 2)) * front
        rough *= 1.0 - tip_dew * 0.24
    elif ntype == "slits":
        slit_x = 0.058 + v[41] * 0.025 + v[31] * 0.018
        slit_cy = -0.09 - v[36] * 0.05
        dx_s, dy_s = absx - slit_x, ny - slit_cy
        u_al = dx_s * 0.55 + dy_s * 0.83
        u_pe = -dx_s * 0.83 + dy_s * 0.55
        sl_m = np.exp(-0.5 * ((u_al / 0.048) ** 2 + (u_pe / (0.012 + (v[31] + 1.0) * 0.006)) ** 2)) * front
        albedo *= 1.0 - (sl_m * 0.80)[..., None]

    # Oral pigmentation & vermilion micro-creases synchronized with `mouth_type`
    mouth_span = 0.165 + v[49] * 0.085
    mouth_cy = -0.355 + ((absx / max(0.08, mouth_span)) ** 2) * v[50] * 0.065
    if mtype == "lipped":
        lip_h = 0.038 + (v[48] + v[55] + 2.0) * 0.008
        lip_m = np.exp(-0.5 * (((ny - (mouth_cy - 0.003)) / lip_h) ** 2)) * _smoothstep(mouth_span * 1.08, mouth_span * 0.65, absx) * front
        if lip_pig > 0.05:
            lip_col = hsl((base_hue + 336.0) % 360.0, min(88.0, base_sat + 22.0), max(8.0, base_lum - 13.0))
            la = (lip_m * lip_pig * 0.72)[..., None]
            albedo = albedo * (1.0 - la) + lip_col[None, None, :] * la
        # Fine vertical vermilion lip lines + moist lip gloss + dark oral parting seam
        lip_lines = np.sin(nx * 210.0 + (fbm - 0.5) * 4.0) * 0.045 * lip_m
        bump += lip_lines
        rough = np.where(lip_m > 0.05, rough * (1.0 - 0.42 * lip_m) + 0.14 * (0.42 * lip_m), rough)
        seam_m = np.exp(-0.5 * (((ny - mouth_cy) / 0.009) ** 2)) * _smoothstep(mouth_span * 1.04, mouth_span * 0.80, absx) * front
        albedo *= 1.0 - (seam_m * 0.82)[..., None]
    elif mtype == "slit":
        seam_m = np.exp(-0.5 * (((ny - mouth_cy) / 0.009) ** 2)) * _smoothstep(mouth_span * 1.10, mouth_span * 0.72, absx) * front
        albedo *= 1.0 - (seam_m * 0.78)[..., None]
    elif mtype in ("mandible", "orifice"):
        cav_m = np.exp(-0.5 * ((absx / 0.075) ** 2 + ((ny + 0.365) / 0.068) ** 2)) * front
        albedo *= 1.0 - (cav_m * 0.84)[..., None]

    # ---- 4. Organic Bioluminescence Patterns (5 categorical modes)
    emit = np.zeros((size, size, 3), dtype=np.float32)
    biolum = max(0.0, (v[105] + 0.15) / 1.15) if bpat != "none" else 0.0
    if expr_ch is not None and bpat != "none":
        biolum = float(np.clip(biolum * (1.0 + 0.65 * bs) + max(0.0, bs) * 0.22, 0.0, 1.35))
    if biolum > 0.05:
        glow_hue = latent_to_hue(v[106])
        glow_core = hsl(glow_hue, 96.0, 72.0)
        glow_edge = hsl((glow_hue + 18.0) % 360.0, 92.0, 52.0)
        glyphs_d, cheek_d, neck_d = (v[107] + 1.0) * 0.5, (v[108] + 1.0) * 0.5, (v[109] + 1.0) * 0.5
        bio_mask = np.zeros((size, size), dtype=np.float32)

        if bpat == "glyphs":
            # Tapered symmetrical dermal arcs on forehead/crown + subtle cheek/throat channels
            n_arcs = 2.0 + glyphs_d * 4.5
            r_fh = np.hypot(absx * 1.35, (ny - 0.34) * 1.15)
            arc_wave = np.cos(r_fh * (18.0 + n_arcs * 4.5) - ny * 4.0)
            fh_env = _smoothstep(0.42, 0.12, r_fh) * _smoothstep(0.025, 0.08, absx) * _smoothstep(0.14, 0.24, ny) * front
            bio_mask += _smoothstep(0.84, 0.985, arc_wave) * fh_env
            if neck_d > 0.15:
                nk_env = _smoothstep(-0.50, -0.68, ny) * _smoothstep(-0.96, -0.78, ny) * _smoothstep(0.32, 0.06, absx) * front
                nk_lines = _smoothstep(0.86, 0.99, np.cos(absx * 58.0))
                bio_mask += nk_lines * nk_env * neck_d

        elif bpat == "photophores":
            # Clustered deep-sea photophore organs sweeping along brow, zygomatic arch, and jaw
            zygo_band = np.exp(-(((ny - (-0.06 + absx * 0.22)) / 0.055) ** 2)) * _smoothstep(0.12, 0.24, absx) * _smoothstep(0.68, 0.48, absx) * front
            brow_band = np.exp(-(((ny - (0.28 + absx * 0.10)) / 0.045) ** 2)) * _smoothstep(0.08, 0.18, absx) * _smoothstep(0.55, 0.38, absx) * front
            jaw_band = np.exp(-(((ny - (-0.42 + absx * 0.28)) / 0.045) ** 2)) * _smoothstep(0.10, 0.22, absx) * front
            band_env = np.clip(zygo_band * (0.5 + 0.6 * cheek_d) + brow_band * (0.4 + 0.6 * glyphs_d) + jaw_band * neck_d, 0.0, 1.0)
            spots = _smoothstep(0.28, 0.06, B["fr_f1"]) * _smoothstep(0.25, 0.75, B["fr_rank"])
            bio_mask += spots * band_env * 1.35

        elif bpat == "veins":
            # Glowing subdermal circulatory vessels
            v_glow = B["vein_tree"] * (0.45 + 0.55 * front) * (0.5 + 0.5 * max(glyphs_d, neck_d))
            bio_mask += _smoothstep(0.12, 0.55, v_glow)

        elif bpat == "rings":
            # Glowing ocellar / psionic sensory rings around crown, temples, and orbits
            crown_r = np.hypot(absx, ny - 0.38)
            r_crown = np.exp(-(((crown_r - (0.14 + glyphs_d * 0.08)) / 0.012) ** 2)) * front
            temp_d = np.hypot(absx - 0.58, ny - 0.08)
            r_temp = np.exp(-(((temp_d - (0.10 + cheek_d * 0.05)) / 0.011) ** 2))
            bio_mask += np.clip(r_crown + r_temp * 0.85, 0.0, 1.0)
            for sp in specs:
                de = np.hypot((nx - sp["nx"]) / (0.135 * sp["scale"]), (ny - sp["ny"]) / (0.102 * sp["scale"]))
                bio_mask += np.exp(-(((de - 1.08) / 0.08) ** 2)) * front * 0.85

        bio_mask = np.clip(bio_mask, 0.0, 1.0)
        halo = blur_wrap_u(bio_mask, sigma=max(2.0, size / 110.0))
        emit = (bio_mask[..., None] * glow_core[None, None, :]
                + np.clip(halo * 1.35, 0.0, 1.0)[..., None] * glow_edge[None, None, :] * 0.65)
        # Subtle recessed/convex photophore relief + subsurface glow bleed into albedo
        bump += bio_mask * 0.06
        albedo = np.clip(albedo + halo[..., None] * glow_edge[None, None, :] * (biolum * 0.18), 0.0, 1.0)

    # ---- Material parameters for Principled BSDF
    sss_weight = (
        0.05 if integ == "carapace"
        else (0.16 + sss_warm * 0.18 if integ == "scales" else 0.28 + sss_warm * 0.30)
    )
    # Biological subsurface scattering radius (tinted by alien ichor/blood hue rather than hardcoded human red)
    ichor_rgb = hsl((base_hue * 0.35 + 10.0 + v[101] * 25.0) % 360.0, 75.0, 52.0)
    sss_radius = np.clip(0.25 + ichor_rgb * 0.95, 0.15, 1.25).tolist()

    params = dict(
        roughness=base_rough,
        metallic=float(max(0.18 if integ == "carapace" else 0.0, max(0.0, (v[86] + 0.2) * 0.48))),
        coat=float(np.clip(max(0.82 if integ == "mucosal" else (0.45 if integ == "carapace" else 0.0), (v[88] + 1.0) * 0.5 * 0.42) + max(0.0, wb) * 0.25, 0.0, 1.0)),
        coat_roughness=float(0.04 if integ == "mucosal" else 0.18),
        sheen=float(max(0.0, (v[85] + 0.3) / 1.3)),
        sheen_hue=float((base_hue + 130.0) % 360.0),
        bump_strength=float(np.clip(0.28 + scale_d * 0.38 + pores * 0.18 + scars * 0.16 + pm * 0.24, 0.15, 1.0)),
        emission_strength=float(biolum * 2.8),
        subsurface=float(sss_weight),
        sss_scale=float(0.038 if integ in ("dermis", "mucosal") else 0.018),
        sss_radius=sss_radius,
        horn_color=hsl(latent_to_hue(v[90]), 22.0, max(6.0, 34.0 - chitin_dark * 24.0)).tolist(),
    )
    return (
        np.clip(albedo, 0.0, 1.0).astype(np.float32),
        np.clip(bump, 0.0, 1.0).astype(np.float32),
        np.clip(rough, 0.04, 0.96).astype(np.float32),
        np.clip(emit, 0.0, 1.0).astype(np.float32),
        params,
    )


def eye_texture(v: np.ndarray, size: int = 512, cats: dict[str, str] | None = None, expr=None) -> np.ndarray:
    """Photorealistic procedural eye texture tailored to `eye_type` (`lidded`, `lidless`, `compound`, `slit_pit`)."""
    v = np.asarray(v, dtype=np.float64)
    cats = normalize_cats(cats, v)
    expr_ch = None if is_neutral_expr(expr) else expression_channels(expr)
    etype = cats["eye_type"]

    slit = (v[21] + 1.0) * 0.5
    iris_l = (v[22] + 1.0) * 0.5
    sclera_d = (v[23] + 1.0) * 0.5
    facet = max(0.85 if etype == "compound" else 0.0, (v[27] + 1.0) * 0.5)
    pupil_scale = 1.0
    if expr_ch is not None:
        slit = float(np.clip(slit + max(0.0, expr_ch["pupil_slit"]) * 0.52, 0.0, 1.0))
        iris_l = float(np.clip(iris_l + max(0.0, expr_ch["iris_flare"]) * 0.32, 0.0, 1.0))
        pupil_scale = float(np.clip(1.0 + 0.46 * expr_ch["pupil_dilate"], 0.44, 1.50))

    S = size
    k = S / 256.0
    yy, xx = np.mgrid[0:S, 0:S].astype(np.float32)
    c = S * 0.5
    dx = (xx - c) / k
    dy = (yy - c) / k
    d = np.hypot(dx, dy)
    ang = np.arctan2(dy, dx)

    # Rich iris hue: harmonize with biolum hue when glowing, else derive diverse natural pigment from v[106] & v[90]
    iris_hue = (latent_to_hue(v[106]) * 0.75 + latent_to_hue(v[90]) * 0.25 + 35.0) % 360.0

    if etype == "compound":
        # Full-dome insectoid/crustacean hexagonal ommatidia array with iridescent dome falloff & pseudopupil
        base_dome = hsl(iris_hue, 78.0, 28.0 + iris_l * 32.0)
        rim_dome = hsl((iris_hue + 65.0) % 360.0, 88.0, 42.0 + iris_l * 24.0)
        rad_f = np.clip(d / 110.0, 0.0, 1.0)[..., None]
        img = base_dome[None, None, :] * (1.0 - rad_f * 0.72) + rim_dome[None, None, :] * (rad_f * 0.72)

        step = 7.5 * k
        row = np.floor(yy / (step * 0.866))
        ox = (row % 2.0) * (step * 0.5)
        hx = np.round((xx - ox) / step) * step + ox
        hy = row * (step * 0.866)
        hd = np.hypot(xx - hx, yy - hy) / (step * 0.52)
        ommatidium_dome = np.clip(1.0 - hd ** 2, 0.0, 1.0)
        septum = _smoothstep(0.68, 0.98, hd)
        img = img * (0.58 + 0.68 * ommatidium_dome[..., None]) * (1.0 - septum[..., None] * (0.55 + 0.30 * facet))
        pseudo = np.exp(-0.5 * ((d / 22.0) ** 2))[..., None]
        img *= 1.0 - pseudo * 0.78
        return np.clip(img, 0.0, 1.0).astype(np.float32)

    # ---- Sclera with peripheral eyelid AO + fine radial episcleral capillaries
    sc_base = (12.0 + (1.0 - sclera_d) * 185.0) / 255.0
    sclera_rgb = np.array([sc_base, min(1.0, sc_base * 0.99 + 0.008), min(1.0, sc_base * 0.97 + 0.018)], dtype=np.float32)
    # Soft scleral edge darkening so eyeball sits inside socket with natural ambient occlusion
    edge_ao = np.clip(1.0 - 0.52 * _smoothstep(68.0, 122.0, d), 0.35, 1.0)[..., None]
    img = np.broadcast_to(sclera_rgb, (S, S, 3)).copy() * edge_ao

    if sclera_d < 0.75:
        cap_wave = (1.0 - np.abs(np.sin(ang * 19.0 + np.sin(d * 0.14) * 2.4))) ** 12
        cap_m = cap_wave * _smoothstep(76.0, 96.0, d) * (1.0 - sclera_d) * 0.22
        cap_col = np.array([0.52, 0.12, 0.14], dtype=np.float32)
        img = img * (1.0 - cap_m[..., None]) + cap_col[None, None, :] * cap_m[..., None]

    # ---- Multi-layered Iris (stroma fibers, collarette ring, ciliary crypts, dark limbal ring)
    r_iris = 80.0 if etype == "lidless" else 74.0
    lum = 22.0 + iris_l * 46.0
    if etype == "lidless" and sclera_d > 0.72:
        # Classic deep obsidian/midnight glossy orb with subtle deep-nebula iris sheen
        lum *= 0.45

    c_pup_ring = hsl((iris_hue - 22.0) % 360.0, 88.0, min(84.0, lum + 18.0))
    c_collarette = hsl((iris_hue + 18.0) % 360.0, 90.0, min(88.0, lum + 24.0))
    c_stroma = hsl(iris_hue, 78.0, lum)
    c_limbal = hsl(iris_hue, 65.0, max(4.0, lum * 0.18))

    stops_r = [14.0, r_iris * 0.42, r_iris * 0.80, r_iris]
    stops_c = [c_pup_ring, c_collarette, c_stroma, c_limbal]
    iris = np.zeros((S, S, 3), dtype=np.float32)
    for ch in range(3):
        iris[..., ch] = np.interp(d, stops_r, [col[ch] for col in stops_c])

    # Intricate multi-frequency radial stroma fibers & dark crypts
    fib1 = (np.cos(ang * 64.0 + np.sin(d * 0.18) * 0.9) * 0.5 + 0.5) ** 4
    fib2 = (np.cos(ang * 29.0 - np.cos(d * 0.12) * 1.2) * 0.5 + 0.5) ** 6
    crypts = (np.sin(ang * 17.0 + d * 0.08) * np.cos(ang * 23.0 - d * 0.11))
    stroma_zone = _smoothstep(14.0, 24.0, d) * _smoothstep(r_iris, r_iris - 8.0, d)
    fib_col = hsl((iris_hue + 12.0) % 360.0, 95.0, min(92.0, lum + 30.0))
    iris = iris + ((fib1 * 0.22 + fib2 * 0.18) * stroma_zone)[..., None] * (fib_col[None, None, :] - iris)
    iris *= 1.0 - (np.maximum(0.0, crypts) ** 3 * stroma_zone * 0.32)[..., None]

    # Collarette irregular scalloped ring
    coll_r = r_iris * 0.44 + np.sin(ang * 13.0) * 2.2 + np.cos(ang * 21.0) * 1.4
    coll_m = np.exp(-(((d - coll_r) / 2.6) ** 2)) * stroma_zone
    iris = iris + (coll_m * 0.28)[..., None] * (c_collarette[None, None, :] - iris)

    # Dark limbal ring framing the iris
    limbal_m = _smoothstep(r_iris - 10.0, r_iris - 1.5, d) * _smoothstep(r_iris + 2.5, r_iris - 1.0, d)
    iris *= 1.0 - (limbal_m * 0.68)[..., None]

    blend_iris = _smoothstep(r_iris + 1.5, r_iris - 2.0, d)[..., None]
    img = img * (1.0 - blend_iris) + iris * blend_iris

    # Optional subtle faceting overlay on non-compound eyes if continuous v[27] > 0.25
    if v[27] > 0.25:
        f_eff = (v[27] - 0.25) / 0.75
        step = 10.0 * k
        row = np.floor(yy / step)
        cx_f = np.round((xx - (row % 2.0) * step * 0.5) / step) * step + (row % 2.0) * step * 0.5
        cy_f = np.round(yy / step) * step
        ring = _smoothstep(1.2 * k, 0.3 * k, np.abs(np.hypot(xx - cx_f, yy - cy_f) - step * 0.46))
        m_f = (ring * _smoothstep(r_iris + 4.0, r_iris - 4.0, d))[..., None]
        img *= 1.0 - m_f * (f_eff * 0.55)

    # ---- Pupil (round -> vertical reptilian/feline slit, or horizontal slit for slit_pit)
    if etype == "slit_pit":
        pw, ph = 52.0 * k * pupil_scale, max(4.0, 14.0 * (1.0 - slit * 0.55)) * k * pupil_scale
    else:
        pw = max(3.5, 28.0 * (1.0 - slit * 0.84)) * k * pupil_scale
        ph = (28.0 + slit * 30.0) * k * pupil_scale
    p_dist = np.hypot((xx - c) / pw, (yy - c) / ph)
    pupil_m = _smoothstep(1.06, 0.92, p_dist)[..., None]
    pupil_rgb = np.array([0.006, 0.008, 0.014], dtype=np.float32)
    img = img * (1.0 - pupil_m) + pupil_rgb[None, None, :] * pupil_m

    return np.clip(img, 0.0, 1.0).astype(np.float32)
