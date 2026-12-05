"""GPU-accelerated (PyTorch MPS / CUDA) 3D spherical texture synthesis for EXO-GEN.

Keeps the spherical fBM & 3D Worley cellular basis tensors resident in GPU memory so
synthesizing all four PBR maps (albedo, bump, roughness, emission) + eye texture runs
entirely on Apple Silicon Metal (MPS) or NVIDIA CUDA with single-transfer RGBA packing.
"""
from __future__ import annotations

import colorsys
from functools import lru_cache
import numpy as np

try:
    import torch
    HAS_TORCH = True
except ImportError:
    torch = None  # type: ignore
    HAS_TORCH = False

from .expressions import expression_channels, is_neutral_expr
from .geometry import eye_specs
from .latent import latent_to_hue, normalize_cats
from .textures import _spherical_basis, hsl


def gpu_available() -> bool:
    if not HAS_TORCH:
        return False
    return bool(torch.backends.mps.is_available() or torch.cuda.is_available())


def best_torch_device():
    if not HAS_TORCH:
        return None
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def _rgb_tuple(h: float, s: float, l: float) -> tuple[float, float, float]:
    return colorsys.hls_to_rgb(
        (float(h) % 360.0) / 360.0,
        float(np.clip(l, 0.0, 100.0)) / 100.0,
        float(np.clip(s, 0.0, 100.0)) / 100.0,
    )


def _ss(e0, e1, x):
    t = torch.clamp((x - e0) / (e1 - e0 + 1e-12), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


@lru_cache(maxsize=8)
def _blur_kernels(sigma_key: int, dev_str: str):
    dev = torch.device(dev_str)
    sigma = sigma_key / 100.0
    r = max(2, int(round(sigma * 2.2)))
    ks = 2 * r + 1
    coords = torch.arange(ks, device=dev, dtype=torch.float32) - r
    g = torch.exp(-0.5 * (coords / max(sigma, 0.5)) ** 2)
    g = g / g.sum()
    return r, g.view(1, 1, 1, ks), g.view(1, 1, ks, 1)


def _blur_gpu(mask_2d: torch.Tensor, sigma: float) -> torch.Tensor:
    """Fast GPU separable Gaussian blur with horizontal wrap (seamless u) and vertical edge pad."""
    r, gh, gv = _blur_kernels(int(round(sigma * 100.0)), str(mask_2d.device))
    x = mask_2d.unsqueeze(0).unsqueeze(0)
    x = torch.cat([x[..., -r:], x, x[..., :r]], dim=-1)
    x = torch.nn.functional.conv2d(x, gh)
    x = torch.nn.functional.pad(x, (0, 0, r, r), mode="replicate")
    x = torch.nn.functional.conv2d(x, gv)
    return x[0, 0]


@lru_cache(maxsize=6)
def _gpu_basis(size: int, dev_str: str) -> dict[str, torch.Tensor]:
    dev = torch.device(dev_str)
    cpu_b = _spherical_basis(size)
    out = {k: torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32)).to(dev) for k, arr in cpu_b.items()}
    out["ones_4"] = torch.ones((4, size, size, 1), dtype=torch.float32, device=dev)
    out["ones_3"] = torch.ones((3, size, size, 1), dtype=torch.float32, device=dev)
    return out


@lru_cache(maxsize=4)
def _gpu_eye_grid(size: int, dev_str: str) -> dict[str, torch.Tensor]:
    dev = torch.device(dev_str)
    k = size / 256.0
    yy, xx = torch.meshgrid(
        torch.arange(size, device=dev, dtype=torch.float32),
        torch.arange(size, device=dev, dtype=torch.float32),
        indexing="ij",
    )
    c = size * 0.5
    dx = (xx - c) / k
    dy = (yy - c) / k
    d = torch.hypot(dx, dy)
    ang = torch.atan2(dy, dx)
    ones_1 = torch.ones((size, size, 1), dtype=torch.float32, device=dev)
    return dict(xx=xx, yy=yy, dx=dx, dy=dy, d=d, ang=ang, ones_1=ones_1)


def skin_textures_gpu(
    v: np.ndarray,
    size: int = 1024,
    cats: dict[str, str] | None = None,
    device=None,
    pack_blender_rgba: bool = False,
    expr=None,
):
    """GPU equivalent of `textures.skin_textures` returning `(albedo, bump, rough, emit, params)`.

    When `pack_blender_rgba=True`, returns flat float32 RGBA buffers (vertically flipped for
    `bpy.types.Image.pixels.foreach_set`) via a single batched device-to-host transfer.
    """
    dev = best_torch_device() if device is None else torch.device(device)
    v = np.asarray(v, dtype=np.float64)
    cats = normalize_cats(cats, v)
    expr_ch = None if is_neutral_expr(expr) else expression_channels(expr)
    B = _gpu_basis(size, str(dev))

    with torch.no_grad():
        return _skin_textures_gpu_impl(v, size, cats, dev, B, pack_blender_rgba, expr_ch=expr_ch)


def _skin_textures_gpu_impl(
    v: np.ndarray,
    size: int,
    cats: dict[str, str],
    dev: torch.device,
    B: dict[str, torch.Tensor],
    pack_blender_rgba: bool,
    expr_ch: dict[str, float] | None = None,
):
    nx, ny, nz = B["nx"], B["ny"], B["nz"]
    absx = torch.abs(nx)
    front = torch.clamp(nz, min=0.0)
    fbm = B["fbm_macro"]

    integ = cats["integument"]
    ntype = cats["nose_type"]
    mtype = cats["mouth_type"]
    bpat = cats["biolum_pattern"]

    undertone = v[101] * 18.0
    base_hue = (latent_to_hue(v[90]) + undertone) % 360.0
    base_sat = float(np.clip(36.0 + v[91] * 32.0, 6.0, 86.0))
    base_lum = float(np.clip(38.0 + v[92] * 22.0 - v[104] * 15.0, 12.0, 76.0))
    mottle_hue = (base_hue + v[93] * 85.0) % 360.0
    mottle_c = float((v[94] + 1.0) * 0.5)
    spot_d = float((v[95] + 1.0) * 0.5)
    dv = float(v[96])
    orb_shadow = float((v[97] + 1.0) * 0.5)
    lip_pig = float((v[98] + 1.0) * 0.5)
    chitin_dark = float((v[100] + 1.0) * 0.5)
    stripes = float((v[102] + 1.0) * 0.5)
    camo = float((v[103] + 1.0) * 0.5)

    scale_d = float(max(0.55 if integ == "scales" else 0.0, (v[75] + 1.0) * 0.5))
    veins = float((v[78] + 1.0) * 0.5)
    pores = float((v[79] + 1.0) * 0.5)
    nodules = float((v[80] + 1.0) * 0.5)
    scars = float((v[81] + 1.0) * 0.5)
    wrinkles = float((v[83] + 1.0) * 0.5)
    wet = float(max(0.68 if integ == "mucosal" else 0.0, (v[84] + 1.0) * 0.5))
    sss_warm = float((v[87] + 1.0) * 0.5)
    biolum = float(max(0.0, (v[105] + 0.15) / 1.15) if bpat != "none" else 0.0)
    ghue = latent_to_hue(v[106])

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
        if bpat != "none":
            biolum = float(np.clip(biolum * (1.0 + 0.65 * bs) + max(0.0, bs) * 0.22, 0.0, 1.35))

    # Batch all palette colors into a single CPU->GPU upload (avoids 17 separate small MPS syncs)
    palette_cpu = np.array([
        _rgb_tuple(base_hue, base_sat, max(7.0, base_lum - dv * 15.0 - chitin_dark * 9.0)),        # 0: c_dorsal
        _rgb_tuple(base_hue, base_sat, base_lum),                                                   # 1: c_mid
        _rgb_tuple((base_hue + 14.0) % 360.0, max(6.0, base_sat - 10.0), min(82.0, base_lum + dv * 14.0 + 4.0)),  # 2: c_ventral
        _rgb_tuple((base_hue * 0.30 + 8.0) % 360.0, min(88.0, base_sat + 28.0), min(62.0, base_lum + 8.0)),       # 3: ichor_col
        _rgb_tuple(mottle_hue, min(90.0, base_sat + 12.0), min(82.0, base_lum + 13.0)),             # 4: c_mhi
        _rgb_tuple((mottle_hue - 18.0) % 360.0, min(90.0, base_sat + 8.0), max(6.0, base_lum - 14.0)),            # 5: c_mlo
        _rgb_tuple((mottle_hue + 32.0) % 360.0, min(88.0, base_sat + 14.0), max(6.0, base_lum - 16.0)),           # 6: cb1
        _rgb_tuple((mottle_hue - 26.0) % 360.0, max(8.0, base_sat - 6.0), min(84.0, base_lum + 12.0)),            # 7: cb2
        _rgb_tuple(mottle_hue, min(88.0, base_sat + 10.0), max(5.0, base_lum - 20.0)),              # 8: cst
        _rgb_tuple((mottle_hue - 12.0) % 360.0, min(90.0, base_sat + 16.0), max(5.0, base_lum - 22.0)),           # 9: csp
        _rgb_tuple(base_hue, max(5.0, base_sat - 14.0), max(4.0, base_lum * 0.35 - chitin_dark * 10.0)),          # 10: chitin scol
        _rgb_tuple(base_hue, max(6.0, base_sat - 10.0), min(85.0, base_lum + 10.0)),                # 11: cnd
        _rgb_tuple((base_hue + 145.0 + v[99] * 65.0) % 360.0, 52.0, max(10.0, base_lum * 0.52)),    # 12: vcol
        _rgb_tuple(base_hue, max(5.0, base_sat - 18.0), min(84.0, base_lum + 16.0)),                # 13: scar scol
        _rgb_tuple((base_hue + 210.0) % 360.0, min(60.0, base_sat + 10.0), max(4.0, base_lum * 0.22)),            # 14: sh_col
        _rgb_tuple((base_hue + 336.0) % 360.0, min(88.0, base_sat + 22.0), max(8.0, base_lum - 13.0)),            # 15: lcol
        _rgb_tuple(ghue, 96.0, 72.0),                                                               # 16: gcore
        _rgb_tuple((ghue + 18.0) % 360.0, 92.0, 52.0),                                              # 17: gedge
    ], dtype=np.float32)
    P = torch.from_numpy(palette_cpu).to(dev).view(-1, 1, 1, 3)

    # 1. Dorsal-ventral base albedo
    vent_f = torch.clamp((0.35 - ny) * 0.65 + front * 0.25, 0.0, 1.0).unsqueeze(-1)
    dors_f = torch.clamp((ny - 0.05) * 0.75 + torch.clamp(-nz, min=0.0) * 0.30, 0.0, 1.0).unsqueeze(-1)
    albedo = P[1] * (1.0 - 0.55 * dors_f) + P[0] * (0.55 * dors_f)
    albedo = albedo * (1.0 - 0.48 * vent_f) + P[2] * (0.48 * vent_f)

    if sss_warm > 0.08 and integ != "carapace":
        cheek_fl = torch.exp(-(((absx - 0.32) / 0.22) ** 2 + ((ny + 0.06) / 0.18) ** 2)) * front
        nose_fl = torch.exp(-((absx / 0.12) ** 2 + ((ny + 0.14) / 0.12) ** 2)) * front * (0.0 if ntype == "none" else 1.0)
        ear_fl = torch.exp(-(((absx - 0.92) / 0.18) ** 2 + ((ny - 0.04) / 0.22) ** 2))
        throat_fl = torch.exp(-((absx / 0.24) ** 2 + ((ny + 0.58) / 0.16) ** 2)) * front * gul_fl
        flush = torch.clamp(cheek_fl * 0.75 + nose_fl * 0.85 + ear_fl * 0.65 + throat_fl * 0.85, 0.0, 1.0).unsqueeze(-1) * min(0.62, sss_warm * 0.32)
        albedo = albedo * (1.0 - flush) + P[3] * flush

    m_hi = _ss(0.50, 0.80, fbm).unsqueeze(-1) * (0.08 + mottle_c * 0.34)
    m_lo = _ss(0.50, 0.20, fbm).unsqueeze(-1) * (0.08 + mottle_c * 0.34)
    albedo = albedo * (1.0 - m_hi) + P[4] * m_hi
    albedo = albedo * (1.0 - m_lo) + P[5] * m_lo

    if camo > 0.18 or integ == "mucosal":
        c_eff = max(0.28 if integ == "mucosal" else 0.0, camo)
        cf = B["camo_field"]
        b1 = _ss(0.56, 0.68, cf).unsqueeze(-1) * ((c_eff - 0.12) * 0.48)
        b2 = _ss(0.42, 0.30, cf).unsqueeze(-1) * ((c_eff - 0.12) * 0.42)
        if integ == "mucosal":
            ring_c = torch.exp(-(((cf - 0.60) / 0.028) ** 2)).unsqueeze(-1) * (c_eff * 0.42)
            albedo = albedo * (1.0 - ring_c) + P[6] * ring_c
        albedo = albedo * (1.0 - b1) + P[6] * b1
        albedo = albedo * (1.0 - b2) + P[7] * b2

    if stripes > 0.25:
        freq_s = 10.0 + stripes * 22.0
        phase = ny * freq_s + absx * 3.8 + (fbm - 0.5) * 3.6 - nz * 2.2
        band = _ss(0.55, 0.92, torch.sin(phase)).unsqueeze(-1) * ((stripes - 0.22) * 0.45)
        albedo = albedo * (1.0 - band) + P[8] * band

    if spot_d > 0.06:
        act_sp = _ss(B["fr_rank"] - 0.06, B["fr_rank"] + 0.06, spot_d * 0.88)
        sp_shape = _ss(0.36, 0.10, B["fr_f1"]) * act_sp
        asp = (sp_shape * (0.28 + spot_d * 0.42)).unsqueeze(-1)
        albedo = albedo * (1.0 - asp) + P[9] * asp

    # 2. Bump & Roughness
    bump = torch.full((size, size), 0.5, dtype=torch.float32, device=dev)
    base_rough = float(np.clip(0.56 - wet * 0.38 + pores * 0.12, 0.09, 0.82))
    rough = torch.full((size, size), base_rough, dtype=torch.float32, device=dev)

    if integ == "dermis":
        sulci = _ss(0.09, 0.0, B["sulci_edge"])
        pore_pit = _ss(0.24, 0.04, B["pore_f1"]) * _ss(0.35, 0.75, B["pore_rank"])
        ps = 0.05 + pores * 0.14
        bump = bump - sulci * (ps * 0.45) - pore_pit * ps + (B["micro_grain"] - 0.5) * 0.035
        rough = rough + sulci * 0.06 + pore_pit * 0.08 - (fbm - 0.5) * 0.05
    elif integ == "scales" or v[75] > 0.35:
        mid_f = torch.exp(-((absx / 0.36) ** 2 + (ny / 0.38) ** 2)) * front
        wf = torch.clamp(0.35 + 0.45 * scale_d + 0.35 * mid_f, 0.0, 1.0)
        s_edge = B["sf_fine_edge"] * wf + B["sf_coarse_edge"] * (1.0 - wf)
        s_f1 = B["sf_fine_f1"] * wf + B["sf_coarse_f1"] * (1.0 - wf)
        groove = _ss(0.11, 0.01, s_edge)
        dome = torch.clamp(1.0 - (s_f1 * 1.45) ** 2, 0.0, 1.0)
        sc_amt = float(max(0.55 if integ == "scales" else 0.0, max(0.0, (v[75] - 0.30) / 0.70)))
        bump = bump + (dome * 0.26 - groove * 0.30) * sc_amt
        albedo = albedo * (1.0 - (groove * sc_amt * 0.42).unsqueeze(-1))
        rough = torch.clamp(rough - dome * 0.14 * sc_amt + groove * 0.22 * sc_amt, 0.08, 0.90)

    if integ == "carapace" or v[76] > 0.45:
        c_eff = float(max(0.60 if integ == "carapace" else 0.0, max(0.0, (v[76] - 0.40) / 0.60)))
        suture = _ss(0.068, 0.008, B["ch_edge"])
        p_var = (B["ch_rank"] - 0.5) * 0.08
        bump = bump - suture * (0.34 * c_eff) + p_var * c_eff + (B["micro_grain"] - 0.5) * 0.02
        sa = (suture * c_eff * 0.62).unsqueeze(-1)
        albedo = albedo * (1.0 - sa) + P[10] * sa
        rough = torch.clamp(rough * (1.0 - 0.35 * c_eff) + suture * 0.28 * c_eff, 0.08, 0.88)

    if integ == "mucosal":
        bump = bump + (B["camo_field"] - 0.5) * 0.05
        rough = torch.clamp(0.11 + (1.0 - wet) * 0.16 + (fbm - 0.5) * 0.04, 0.06, 0.34)

    if nodules > 0.12:
        act_nd = _ss(B["nd_rank"] - 0.07, B["nd_rank"] + 0.07, (nodules - 0.08) * 0.75)
        nd_dome = _ss(0.34, 0.05, B["nd_f1"]) * act_nd
        bump = bump + nd_dome * (0.28 * nodules)
        nda = (nd_dome * 0.25).unsqueeze(-1)
        albedo = albedo * (1.0 - nda) + P[11] * nda

    if veins > 0.12 and integ != "carapace":
        thin = torch.clamp(0.45 + 0.55 * torch.exp(-(((absx - 0.42) / 0.32) ** 2)) + 0.35 * torch.clamp(-ny - 0.35, min=0.0), 0.0, 1.2)
        vmask = B["vein_tree"] * thin * veins
        va = torch.clamp(vmask * 0.58, 0.0, 0.65).unsqueeze(-1)
        albedo = albedo * (1.0 - va) + P[12] * va
        bump = bump + vmask * 0.14

    if scars > 0.22:
        sc_eff = (scars - 0.20) / 0.80
        ds1 = torch.abs((nx - 0.18) * 0.82 + (ny - 0.08) * 0.57 + (fbm - 0.5) * 0.03)
        ls1 = _ss(0.22, 0.08, torch.hypot(nx - 0.18, ny - 0.08)) * front
        s1 = _ss(0.014, 0.002, ds1) * ls1 * sc_eff
        sca = (s1 * 0.52).unsqueeze(-1)
        albedo = albedo * (1.0 - sca) + P[13] * sca
        bump = bump - s1 * 0.26
        rough = rough + s1 * 0.14

    if wrinkles > 0.18:
        weff = (wrinkles - 0.15) / 0.85
        fhz = torch.exp(-((absx / 0.28) ** 2 + ((ny - 0.34) / 0.11) ** 2)) * front
        ww = _ss(0.65, 0.98, torch.sin(ny * (52.0 + wrinkles * 28.0) + (fbm - 0.5) * 2.2))
        bump = bump - fhz * ww * weff * 0.16
        albedo = albedo * (1.0 - (fhz * ww * weff * 0.12).unsqueeze(-1))

    # 3. Eye, Nostril, and Oral Cavity Shading
    specs = eye_specs(v, cats)
    if specs:
        for sp in specs:
            enx, eny = float(sp["nx"]), float(sp["ny"])
            rx_e, ry_e = float(0.145 * sp["scale"]), float(0.108 * sp["scale"])
            de = torch.hypot((nx - enx) / rx_e, (ny - eny) / ry_e)
            peri = torch.exp(-0.5 * (de ** 2)) * front
            ap = (peri * (0.20 + orb_shadow * 0.42)).unsqueeze(-1)
            albedo = albedo * (1.0 - ap) + P[14] * ap
            lid_r = torch.exp(-(((de - 0.58) / 0.14) ** 2)) * front
            rough = torch.where(lid_r > 0.05, rough * (1.0 - 0.55 * lid_r) + 0.08 * (0.55 * lid_r), rough)
    else:
        ex_v = float(0.27 + v[16] * 0.085)
        peri = torch.exp(-0.5 * (((absx - ex_v) / 0.15) ** 2 + ((ny - 0.115) / 0.09) ** 2)) * front
        albedo = albedo * (1.0 - (peri * orb_shadow * 0.18).unsqueeze(-1))

    tip_y = float(-0.145 - v[36] * 0.065)
    if ntype in ("bridged", "snout"):
        wx = float(0.082 + v[41] * 0.042 + v[31] * 0.022 + (0.022 if ntype == "snout" else 0.0))
        nar_x, nar_y = wx * 0.72, float(tip_y - 0.030 + v[38] * 0.018)
        nar_m = torch.exp(-0.5 * (((absx - nar_x) / float(0.026 + (v[31] + 1.0) * 0.011)) ** 2 + ((ny - nar_y) / 0.020) ** 2)) * front
        albedo = albedo * (1.0 - (nar_m * 0.78).unsqueeze(-1))
        tip_dew = torch.exp(-0.5 * ((absx / 0.08) ** 2 + ((ny - tip_y) / 0.06) ** 2)) * front
        rough = rough * (1.0 - tip_dew * 0.24)
    elif ntype == "slits":
        sx_l = float(0.058 + v[41] * 0.025 + v[31] * 0.018)
        sy_l = float(-0.09 - v[36] * 0.05)
        dxs, dys = absx - sx_l, ny - sy_l
        ual = dxs * 0.55 + dys * 0.83
        upe = -dxs * 0.83 + dys * 0.55
        slm = torch.exp(-0.5 * ((ual / 0.048) ** 2 + (upe / float(0.012 + (v[31] + 1.0) * 0.006)) ** 2)) * front
        albedo = albedo * (1.0 - (slm * 0.80).unsqueeze(-1))

    mspan = float(0.165 + v[49] * 0.085)
    mcy = -0.355 + ((absx / max(0.08, mspan)) ** 2) * float(v[50] * 0.065)
    if mtype == "lipped":
        lh = float(0.038 + (v[48] + v[55] + 2.0) * 0.008)
        lip_m = torch.exp(-0.5 * (((ny - (mcy - 0.003)) / lh) ** 2)) * _ss(mspan * 1.08, mspan * 0.65, absx) * front
        if lip_pig > 0.05:
            la = (lip_m * lip_pig * 0.72).unsqueeze(-1)
            albedo = albedo * (1.0 - la) + P[15] * la
        bump = bump + torch.sin(nx * 210.0 + (fbm - 0.5) * 4.0) * 0.045 * lip_m
        rough = torch.where(lip_m > 0.05, rough * (1.0 - 0.42 * lip_m) + 0.14 * (0.42 * lip_m), rough)
        seam_m = torch.exp(-0.5 * (((ny - mcy) / 0.009) ** 2)) * _ss(mspan * 1.04, mspan * 0.80, absx) * front
        albedo = albedo * (1.0 - (seam_m * 0.82).unsqueeze(-1))
    elif mtype == "slit":
        seam_m = torch.exp(-0.5 * (((ny - mcy) / 0.009) ** 2)) * _ss(mspan * 1.10, mspan * 0.72, absx) * front
        albedo = albedo * (1.0 - (seam_m * 0.78).unsqueeze(-1))
    elif mtype in ("mandible", "orifice"):
        cav_m = torch.exp(-0.5 * ((absx / 0.075) ** 2 + ((ny + 0.365) / 0.068) ** 2)) * front
        albedo = albedo * (1.0 - (cav_m * 0.84).unsqueeze(-1))

    # 4. Bioluminescence
    has_emit = biolum > 0.05
    if has_emit:
        gd, cd, nd = float((v[107] + 1.0) * 0.5), float((v[108] + 1.0) * 0.5), float((v[109] + 1.0) * 0.5)
        bmask = torch.zeros((size, size), dtype=torch.float32, device=dev)

        if bpat == "glyphs":
            narcs = 2.0 + gd * 4.5
            rfh = torch.hypot(absx * 1.35, (ny - 0.34) * 1.15)
            aw = torch.cos(rfh * (18.0 + narcs * 4.5) - ny * 4.0)
            fhenv = _ss(0.42, 0.12, rfh) * _ss(0.025, 0.08, absx) * _ss(0.14, 0.24, ny) * front
            bmask = bmask + _ss(0.84, 0.985, aw) * fhenv
            if nd > 0.15:
                nkenv = _ss(-0.50, -0.68, ny) * _ss(-0.96, -0.78, ny) * _ss(0.32, 0.06, absx) * front
                bmask = bmask + _ss(0.86, 0.99, torch.cos(absx * 58.0)) * nkenv * nd
        elif bpat == "photophores":
            zb = torch.exp(-(((ny - (-0.06 + absx * 0.22)) / 0.055) ** 2)) * _ss(0.12, 0.24, absx) * _ss(0.68, 0.48, absx) * front
            bb = torch.exp(-(((ny - (0.28 + absx * 0.10)) / 0.045) ** 2)) * _ss(0.08, 0.18, absx) * _ss(0.55, 0.38, absx) * front
            jb = torch.exp(-(((ny - (-0.42 + absx * 0.28)) / 0.045) ** 2)) * _ss(0.10, 0.22, absx) * front
            benv = torch.clamp(zb * (0.5 + 0.6 * cd) + bb * (0.4 + 0.6 * gd) + jb * nd, 0.0, 1.0)
            spots = _ss(0.28, 0.06, B["fr_f1"]) * _ss(0.25, 0.75, B["fr_rank"])
            bmask = bmask + spots * benv * 1.35
        elif bpat == "veins":
            vg = B["vein_tree"] * (0.45 + 0.55 * front) * (0.5 + 0.5 * max(gd, nd))
            bmask = bmask + _ss(0.12, 0.55, vg)
        elif bpat == "rings":
            cr = torch.hypot(absx, ny - 0.38)
            rc = torch.exp(-(((cr - (0.14 + gd * 0.08)) / 0.012) ** 2)) * front
            td = torch.hypot(absx - 0.58, ny - 0.08)
            rt = torch.exp(-(((td - (0.10 + cd * 0.05)) / 0.011) ** 2))
            bmask = bmask + torch.clamp(rc + rt * 0.85, 0.0, 1.0)
            for sp in specs:
                de = torch.hypot((nx - float(sp["nx"])) / float(0.135 * sp["scale"]), (ny - float(sp["ny"])) / float(0.102 * sp["scale"]))
                bmask = bmask + torch.exp(-(((de - 1.08) / 0.08) ** 2)) * front * 0.85

        bmask = torch.clamp(bmask, 0.0, 1.0)
        halo = _blur_gpu(bmask, sigma=max(2.0, size / 110.0))
        emit = bmask.unsqueeze(-1) * P[16] + torch.clamp(halo * 1.35, 0.0, 1.0).unsqueeze(-1) * P[17] * 0.65
        bump = bump + bmask * 0.06
        albedo = torch.clamp(albedo + halo.unsqueeze(-1) * P[17] * (biolum * 0.18), 0.0, 1.0)
    else:
        emit = None

    sss_weight = (
        0.05 if integ == "carapace"
        else (0.16 + sss_warm * 0.18 if integ == "scales" else 0.28 + sss_warm * 0.30)
    )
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

    albedo_c = torch.clamp(albedo, 0.0, 1.0)
    bump_c = torch.clamp(bump, 0.0, 1.0)
    rough_c = torch.clamp(rough, 0.04, 0.96)

    if pack_blender_rgba:
        bump3 = bump_c.unsqueeze(-1).expand(-1, -1, 3)
        rough3 = rough_c.unsqueeze(-1).expand(-1, -1, 3)
        if emit is not None:
            emit_c = torch.clamp(emit, 0.0, 1.0)
            rgb4 = torch.stack([albedo_c, bump3, rough3, emit_c], dim=0)
            rgba4 = torch.cat([torch.flip(rgb4, dims=[1]), B["ones_4"]], dim=-1).contiguous()
            np4 = rgba4.view(4, -1).cpu().numpy()
            return np4[0], np4[1], np4[2], np4[3], params
        else:
            rgb3 = torch.stack([albedo_c, bump3, rough3], dim=0)
            rgba3 = torch.cat([torch.flip(rgb3, dims=[1]), B["ones_3"]], dim=-1).contiguous()
            np3 = rgba3.view(3, -1).cpu().numpy()
            return np3[0], np3[1], np3[2], None, params

    emit_np = (
        torch.clamp(emit, 0.0, 1.0).cpu().numpy()
        if emit is not None
        else np.zeros((size, size, 3), dtype=np.float32)
    )
    return (
        albedo_c.cpu().numpy(),
        bump_c.cpu().numpy(),
        rough_c.cpu().numpy(),
        emit_np,
        params,
    )


def eye_texture_gpu(
    v: np.ndarray,
    size: int = 512,
    cats: dict[str, str] | None = None,
    device=None,
    pack_blender_rgba: bool = False,
    expr=None,
) -> np.ndarray:
    """GPU equivalent of `textures.eye_texture`."""
    dev = best_torch_device() if device is None else torch.device(device)
    v = np.asarray(v, dtype=np.float64)
    cats = normalize_cats(cats, v)
    expr_ch = None if is_neutral_expr(expr) else expression_channels(expr)
    G = _gpu_eye_grid(size, str(dev))

    with torch.no_grad():
        return _eye_texture_gpu_impl(v, size, cats, dev, G, pack_blender_rgba, expr_ch=expr_ch)


def _eye_texture_gpu_impl(
    v: np.ndarray,
    size: int,
    cats: dict[str, str],
    dev: torch.device,
    G: dict[str, torch.Tensor],
    pack_blender_rgba: bool,
    expr_ch: dict[str, float] | None = None,
) -> np.ndarray:
    etype = cats["eye_type"]
    slit = float((v[21] + 1.0) * 0.5)
    iris_l = float((v[22] + 1.0) * 0.5)
    sclera_d = float((v[23] + 1.0) * 0.5)
    facet = float(max(0.85 if etype == "compound" else 0.0, (v[27] + 1.0) * 0.5))
    pupil_scale = 1.0
    if expr_ch is not None:
        slit = float(np.clip(slit + max(0.0, expr_ch["pupil_slit"]) * 0.52, 0.0, 1.0))
        iris_l = float(np.clip(iris_l + max(0.0, expr_ch["iris_flare"]) * 0.32, 0.0, 1.0))
        pupil_scale = float(np.clip(1.0 + 0.46 * expr_ch["pupil_dilate"], 0.44, 1.50))

    k = size / 256.0
    c = size * 0.5
    xx, yy, d, ang = G["xx"], G["yy"], G["d"], G["ang"]
    iris_hue = (latent_to_hue(v[106]) * 0.75 + latent_to_hue(v[90]) * 0.25 + 35.0) % 360.0

    if etype == "compound":
        pal = torch.from_numpy(np.array([
            _rgb_tuple(iris_hue, 78.0, 28.0 + iris_l * 32.0),
            _rgb_tuple((iris_hue + 65.0) % 360.0, 88.0, 42.0 + iris_l * 24.0),
        ], dtype=np.float32)).to(dev).view(2, 1, 1, 3)
        rad_f = torch.clamp(d / 110.0, 0.0, 1.0).unsqueeze(-1)
        img = pal[0] * (1.0 - rad_f * 0.72) + pal[1] * (rad_f * 0.72)

        step = 7.5 * k
        row = torch.floor(yy / (step * 0.866))
        ox = torch.remainder(row, 2.0) * (step * 0.5)
        hx = torch.round((xx - ox) / step) * step + ox
        hy = row * (step * 0.866)
        hd = torch.hypot(xx - hx, yy - hy) / (step * 0.52)
        ommatidium_dome = torch.clamp(1.0 - hd ** 2, 0.0, 1.0)
        septum = _ss(0.68, 0.98, hd)
        img = img * (0.58 + 0.68 * ommatidium_dome.unsqueeze(-1)) * (1.0 - septum.unsqueeze(-1) * (0.55 + 0.30 * facet))
        pseudo = torch.exp(-0.5 * ((d / 22.0) ** 2)).unsqueeze(-1)
        img = torch.clamp(img * (1.0 - pseudo * 0.78), 0.0, 1.0)
    else:
        sc_base = (12.0 + (1.0 - sclera_d) * 185.0) / 255.0
        r_iris = 80.0 if etype == "lidless" else 74.0
        lum = 22.0 + iris_l * 46.0
        if etype == "lidless" and sclera_d > 0.72:
            lum *= 0.45

        pal = torch.from_numpy(np.array([
            (sc_base, min(1.0, sc_base * 0.99 + 0.008), min(1.0, sc_base * 0.97 + 0.018)),  # 0: sclera
            (0.52, 0.12, 0.14),                                                              # 1: cap_col
            _rgb_tuple((iris_hue - 22.0) % 360.0, 88.0, min(84.0, lum + 18.0)),              # 2: c_pup_ring
            _rgb_tuple((iris_hue + 18.0) % 360.0, 90.0, min(88.0, lum + 24.0)),              # 3: c_collarette
            _rgb_tuple(iris_hue, 78.0, lum),                                                 # 4: c_stroma
            _rgb_tuple(iris_hue, 65.0, max(4.0, lum * 0.18)),                                # 5: c_limbal
            _rgb_tuple((iris_hue + 12.0) % 360.0, 95.0, min(92.0, lum + 30.0)),              # 6: fib_col
            (0.006, 0.008, 0.014),                                                           # 7: pupil
        ], dtype=np.float32)).to(dev).view(-1, 1, 1, 3)

        edge_ao = torch.clamp(1.0 - 0.52 * _ss(68.0, 122.0, d), 0.35, 1.0).unsqueeze(-1)
        img = pal[0] * edge_ao

        if sclera_d < 0.75:
            cap_wave = (1.0 - torch.abs(torch.sin(ang * 19.0 + torch.sin(d * 0.14) * 2.4))) ** 12
            cap_m = (cap_wave * _ss(76.0, 96.0, d) * ((1.0 - sclera_d) * 0.22)).unsqueeze(-1)
            img = img * (1.0 - cap_m) + pal[1] * cap_m

        r0, r1, r2, r3 = 14.0, r_iris * 0.42, r_iris * 0.80, r_iris
        du = d.unsqueeze(-1)
        t01 = torch.clamp((du - r0) / (r1 - r0), 0.0, 1.0)
        t12 = torch.clamp((du - r1) / (r2 - r1), 0.0, 1.0)
        t23 = torch.clamp((du - r2) / (r3 - r2), 0.0, 1.0)
        iris = torch.where(
            du < r1,
            pal[2] + t01 * (pal[3] - pal[2]),
            torch.where(du < r2, pal[3] + t12 * (pal[4] - pal[3]), pal[4] + t23 * (pal[5] - pal[4])),
        )

        fib1 = (torch.cos(ang * 64.0 + torch.sin(d * 0.18) * 0.9) * 0.5 + 0.5) ** 4
        fib2 = (torch.cos(ang * 29.0 - torch.cos(d * 0.12) * 1.2) * 0.5 + 0.5) ** 6
        crypts = torch.sin(ang * 17.0 + d * 0.08) * torch.cos(ang * 23.0 - d * 0.11)
        stroma_zone = _ss(14.0, 24.0, d) * _ss(r_iris, r_iris - 8.0, d)
        iris = iris + ((fib1 * 0.22 + fib2 * 0.18) * stroma_zone).unsqueeze(-1) * (pal[6] - iris)
        iris = iris * (1.0 - (torch.clamp(crypts, min=0.0) ** 3 * stroma_zone * 0.32).unsqueeze(-1))

        coll_r = r_iris * 0.44 + torch.sin(ang * 13.0) * 2.2 + torch.cos(ang * 21.0) * 1.4
        coll_m = torch.exp(-(((d - coll_r) / 2.6) ** 2)) * stroma_zone
        iris = iris + (coll_m * 0.28).unsqueeze(-1) * (pal[3] - iris)

        limbal_m = _ss(r_iris - 10.0, r_iris - 1.5, d) * _ss(r_iris + 2.5, r_iris - 1.0, d)
        iris = iris * (1.0 - (limbal_m * 0.68).unsqueeze(-1))

        blend_iris = _ss(r_iris + 1.5, r_iris - 2.0, d).unsqueeze(-1)
        img = img * (1.0 - blend_iris) + iris * blend_iris

        if v[27] > 0.25:
            f_eff = float((v[27] - 0.25) / 0.75)
            step = 10.0 * k
            row = torch.floor(yy / step)
            ox = torch.remainder(row, 2.0) * (step * 0.5)
            cx_f = torch.round((xx - ox) / step) * step + ox
            cy_f = torch.round(yy / step) * step
            ring = _ss(1.2 * k, 0.3 * k, torch.abs(torch.hypot(xx - cx_f, yy - cy_f) - step * 0.46))
            m_f = (ring * _ss(r_iris + 4.0, r_iris - 4.0, d)).unsqueeze(-1)
            img = img * (1.0 - m_f * (f_eff * 0.55))

        if etype == "slit_pit":
            pw, ph = 52.0 * k * pupil_scale, max(4.0, 14.0 * (1.0 - slit * 0.55)) * k * pupil_scale
        else:
            pw = max(3.5, 28.0 * (1.0 - slit * 0.84)) * k * pupil_scale
            ph = (28.0 + slit * 30.0) * k * pupil_scale
        p_dist = torch.hypot((xx - c) / pw, (yy - c) / ph)
        pupil_m = _ss(1.06, 0.92, p_dist).unsqueeze(-1)
        img = torch.clamp(img * (1.0 - pupil_m) + pal[7] * pupil_m, 0.0, 1.0)

    if pack_blender_rgba:
        rgba = torch.cat([torch.flip(img, dims=[0]), G["ones_1"]], dim=-1).contiguous()
        return rgba.view(-1).cpu().numpy()
    return img.cpu().numpy()
