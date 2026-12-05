"""Vector -> procedural skin textures (albedo, bump, emission) and eye texture, as float arrays.

UV layout follows the head's UV sphere: u = 0.25 is the face centre line, v = 1 the crown.
Image row 0 is the top (v = 1).
"""
from __future__ import annotations

import colorsys
import hashlib
import numpy as np

from .latent import latent_to_hue


def hsl(h, s, l):
    """h in degrees, s and l in 0..100 (CSS style) -> rgb 0..1."""
    r, g, b = colorsys.hls_to_rgb((h % 360) / 360.0, np.clip(l, 0, 100) / 100.0, np.clip(s, 0, 100) / 100.0)
    return np.array([r, g, b])


def _rng(v, salt):
    h = hashlib.sha256(np.round(np.asarray(v, float), 4).tobytes() + salt.encode()).digest()
    return np.random.default_rng(int.from_bytes(h[:8], "little"))


class Painter:
    def __init__(self, size, base=None, channels=3):
        self.S = size
        self.img = np.zeros((size, size, channels)) if base is None else base

    def blob(self, cx, cy, r, color, alpha, r0=2.0, ellipse=1.0):
        S = self.S
        x0, x1 = int(max(0, cx - r)), int(min(S, cx + r + 1))
        y0, y1 = int(max(0, cy - r * ellipse)), int(min(S, cy + r * ellipse + 1))
        if x0 >= x1 or y0 >= y1:
            return
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d = np.hypot(xx - cx, (yy - cy) / ellipse)
        a = alpha * np.clip((r - d) / max(r - r0, 1e-6), 0, 1)[..., None]
        reg = self.img[y0:y1, x0:x1]
        self.img[y0:y1, x0:x1] = reg * (1 - a) + np.asarray(color) * a

    def strokes(self, polylines, color, alpha, width):
        """Anti-aliased polylines (distance-to-segment coverage), composited with alpha. Pure numpy."""
        a = stroke_coverage(self.S, polylines, width)[..., None] * alpha
        self.img = self.img * (1 - a) + np.asarray(color) * a


def stroke_coverage(S, polylines, width):
    cov = np.zeros((S, S))
    r = max(0.5, width / 2)
    for pl in polylines:
        P = np.asarray(pl, float)
        for a, b in zip(P[:-1], P[1:]):
            x0, x1 = int(max(0, min(a[0], b[0]) - r - 1)), int(min(S, max(a[0], b[0]) + r + 2))
            y0, y1 = int(max(0, min(a[1], b[1]) - r - 1)), int(min(S, max(a[1], b[1]) + r + 2))
            if x0 >= x1 or y0 >= y1:
                continue
            yy, xx = np.mgrid[y0:y1, x0:x1] + 0.5
            ab = b - a
            t = np.clip(((xx - a[0]) * ab[0] + (yy - a[1]) * ab[1]) / (ab @ ab + 1e-12), 0, 1)
            d = np.hypot(xx - a[0] - t * ab[0], yy - a[1] - t * ab[1])
            np.maximum(cov[y0:y1, x0:x1], np.clip(r + 0.5 - d, 0, 1), out=cov[y0:y1, x0:x1])
    return cov


def blur(img, sigma):
    """Approximate Gaussian blur: three box-blur passes per axis via cumulative sums."""
    w = max(1, int(round(np.sqrt(12 * sigma * sigma / 3 + 1))))
    out = img.astype(float)
    for axis in (0, 1):
        for _ in range(3):
            pad = [(0, 0)] * out.ndim
            pad[axis] = (w // 2 + 1, w - w // 2)
            c = np.cumsum(np.pad(out, pad, mode="edge"), axis=axis)
            hi = np.take(c, np.arange(w, w + out.shape[axis]), axis=axis)
            lo = np.take(c, np.arange(0, out.shape[axis]), axis=axis)
            out = (hi - lo) / w
    return out


def _qcurve(p0, p1, p2, n=24):
    t = np.linspace(0, 1, n)[:, None]
    return [tuple(p) for p in ((1 - t) ** 2 * np.array(p0) + 2 * (1 - t) * t * np.array(p1) + t ** 2 * np.array(p2))]


def skin_textures(v, size=1024):
    v = np.asarray(v, float)
    S = size
    k = S / 512.0  # all pixel constants below were authored at 512
    fu = S * 0.25  # face centre line in texture space

    undertone = v[101] * 18
    base_hue = (latent_to_hue(v[90]) + undertone) % 360
    base_sat = np.clip(36 + v[91] * 32, 8, 84)
    base_lum = np.clip(36 + v[92] * 22 - v[104] * 14, 14, 72)
    mottle_hue = (base_hue + v[93] * 95) % 360
    mottle_c = (v[94] + 1) / 2
    spot_d = (v[95] + 1) / 2
    dv = v[96]
    orb_shadow = (v[97] + 1) / 2
    lip_pig = (v[98] + 1) / 2
    chitin_dark = (v[100] + 1) / 2
    stripes = (v[102] + 1) / 2
    camo = (v[103] + 1) / 2
    scale_d = (v[75] + 1) / 2
    veins = (v[78] + 1) / 2
    pores = (v[79] + 1) / 2
    nodules = (v[80] + 1) / 2
    scars = (v[81] + 1) / 2
    wrinkles = (v[83] + 1) / 2
    sss_warm = (v[87] + 1) / 2

    rng = _rng(v, "skin")

    # ---- albedo
    t = np.linspace(0, 1, S)[:, None, None]
    c_top = hsl(base_hue, base_sat, max(8, base_lum - dv * 14 - chitin_dark * 8))
    c_mid = hsl(base_hue, base_sat, base_lum)
    c_bot = hsl(base_hue + 12, max(8, base_sat - 8), min(78, base_lum + dv * 12))
    grad = np.where(t < 0.55, c_top + (c_mid - c_top) * (t / 0.55), c_mid + (c_bot - c_mid) * ((t - 0.55) / 0.45))
    A = Painter(S, np.broadcast_to(grad, (S, S, 3)).copy())

    if sss_warm > 0.15:
        A.blob(fu, S * 0.52, S * 0.22, hsl(base_hue * 0.25 + 12, 78, 48), sss_warm * 0.24, r0=8 * k)
    for _ in range(int(45 + mottle_c * 110)):
        A.blob(rng.random() * S, rng.random() * S, (14 + rng.random() * 54) * k,
               hsl(mottle_hue, base_sat + 10, max(8, base_lum - 12 + rng.random() * 24)), 0.06 + mottle_c * 0.14, r0=2 * k)
    if camo > 0.25:
        for b in range(int((camo - 0.2) * 45)):
            A.blob(rng.random() * S, rng.random() * S, (18 + rng.random() * 38) * k,
                   hsl(mottle_hue + (35 if b % 2 else -25), base_sat, max(8, base_lum + (-14 if b % 2 else 10))),
                   (camo - 0.2) * 0.28, r0=(14 + rng.random() * 20) * k, ellipse=0.55)
    if stripes > 0.35:
        n = int(8 + stripes * 18)
        lines = []
        for s_ in range(n):
            sy = s_ / n * S
            tt = np.linspace(0, 1, 60)
            xs = tt * S
            ys = sy + 3 * tt * (1 - tt) * (18 * k) * (1 - 2 * tt)  # cubic bezier with controls at +/-18px
            lines.append(list(zip(xs, ys)))
        A.strokes(lines, hsl(mottle_hue, base_sat, max(6, base_lum - 18)), (stripes - 0.3) * 0.25, 4 * k)
    for _ in range(int(spot_d * 180)):
        A.blob(rng.random() * S, rng.random() * S, (1.5 + rng.random() * 3.5) * k,
               hsl(mottle_hue, base_sat + 12, max(5, base_lum - 20)), 0.15 + rng.random() * 0.25, r0=0.5)
    for dx in (-34, 34):
        A.blob(fu + dx * k, S * 0.46, 34 * k, np.array([4, 8, 14]) / 255, 0.25 + orb_shadow * 0.45, r0=4 * k)
    if lip_pig > 0.1:
        A.blob(fu, S * 0.62, 32 * k, hsl(base_hue + 335, min(90, base_sat + 24), max(10, base_lum - 14)),
               lip_pig * 0.68, r0=4 * k, ellipse=11 / 32)

    # ---- bump (0.5 = neutral)
    Bp = Painter(S, np.full((S, S, 1), 0.5))
    n_p = int((600 + pores * 1600) * k * k)
    px, py = (rng.random(n_p) * S).astype(int), (rng.random(n_p) * S).astype(int)
    shade = np.where(rng.random(n_p) > 0.5, 165, 92) / 255.0
    pw = max(1, int(2 * k))
    for dx in range(pw):
        for dy in range(pw):
            yy, xx = np.clip(py + dy, 0, S - 1), np.clip(px + dx, 0, S - 1)
            Bp.img[yy, xx, 0] = Bp.img[yy, xx, 0] * 0.65 + shade * 0.35
    if nodules > 0.2:
        for _ in range(int((nodules - 0.15) * 90)):
            Bp.blob(rng.random() * S, rng.random() * S, (2 + rng.random() * 4.5) * k, [0.96], 0.85, r0=0.5)
    scar_lines = []
    if scars > 0.25:
        for _ in range(int(1 + (scars - 0.2) * 5)):
            sx, sy = fu + (rng.random() - 0.5) * 110 * k, S * 0.34 + rng.random() * S * 0.32
            ang, L = (rng.random() - 0.5) * 1.4, (18 + rng.random() * 34) * k
            scar_lines.append([(sx, sy), (sx + np.cos(ang) * L, sy + np.sin(ang) * L)])
        Bp.strokes(scar_lines, [0.1], (scars - 0.2) * 0.8, 2.6 * k)
        A.strokes(scar_lines, hsl(base_hue, max(5, base_sat - 15), min(82, base_lum + 16)), (scars - 0.2) * 0.45, 2 * k)
    if wrinkles > 0.25:
        nl = int(3 + wrinkles * 7)
        wl = [_qcurve((fu - 52 * k, S * 0.28 + w * 70 * k / nl), (fu, S * 0.28 + w * 70 * k / nl - 4 * k),
                      (fu + 52 * k, S * 0.28 + w * 70 * k / nl)) for w in range(nl)]
        Bp.strokes(wl, [0.22], (wrinkles - 0.2) * 0.55, 1.2 * k)
    if scale_d > 0.22:
        step = max(9, round(24 - scale_d * 13)) * k
        yy, xx = np.mgrid[0:S, 0:S].astype(float)
        row = np.floor(yy / step)
        cx = (np.round((xx - (row % 2) * step * 0.5) / step)) * step + (row % 2) * step * 0.5
        cy = (np.round(yy / step)) * step
        d = np.hypot(xx - cx, yy - cy) / (step * 0.5)
        dome = np.clip(1 - d ** 2, 0, 1)  # each scale is a small dome, edges are grooves
        Bp.img[..., 0] = Bp.img[..., 0] * (1 - scale_d * 0.6) + (0.3 + 0.5 * dome) * scale_d * 0.6
    if veins > 0.15:
        vl = []
        for _ in range(int(10 + veins * 26)):
            x_, y_ = rng.random() * S, rng.random() * S
            pl = [(x_, y_)]
            for _s in range(6):
                x_ += (rng.random() - 0.5) * 42 * k
                y_ += (rng.random() - 0.35) * 38 * k
                pl.append((x_, y_))
            vl.append(pl)
        A.strokes(vl, hsl(base_hue + 150 + v[99] * 60, 45, 22), veins * 0.28, 1.2 * k)
        Bp.strokes(vl, [0.88], veins * 0.4, 1.6 * k)

    # ---- emission
    E = Painter(S)
    biolum = max(0.0, (v[105] + 0.15) / 1.15)
    if biolum > 0.08:
        glow = hsl(latent_to_hue(v[106]), 95, 62)
        glyphs, cheek, neck = (v[107] + 1) / 2, (v[108] + 1) / 2, (v[109] + 1) / 2
        gl = []
        if glyphs > 0.15:
            for i in range(int(2 + glyphs * 6)):
                dx, yt, yb = (10 + i * 11) * k, S * 0.22 + i * 7 * k, S * 0.39 - i * 3 * k
                for side in (-1, 1):
                    gl.append(_qcurve((fu + side * dx, yt), (fu + side * (dx + 14 * k), (yt + yb) / 2), (fu + side * dx * 0.65, yb)))
        if neck > 0.2:
            for dx in (-24, -12, 12, 24):
                gl.append([(fu + dx * k, S * 0.72), (fu + dx * 1.35 * k, S * 0.94)])
        if gl:
            E.strokes(gl, glow, 1.0, 2.2 * k)
        if cheek > 0.15:
            for i in range(int(3 + cheek * 9)):
                for side in (-1, 1):
                    E.blob(fu + side * (22 + i * 6.5) * k, S * 0.54 + np.sin(i * 0.6) * 14 * k, 2.6 * k, glow, 1.0, r0=1.2 * k)
        halo = blur(np.clip(E.img, 0, 1), 6 * k)
        E.img = np.clip(E.img + halo * 0.8, 0, 1)

    params = dict(
        roughness=float(np.clip(0.62 - (v[84] + 1) / 2 * 0.4 + pores * 0.12, 0.22, 0.8)),
        metallic=float(max(0.0, (v[86] + 0.2) * 0.45)),
        coat=float((v[88] + 1) / 2 * 0.35),
        sheen=float(max(0.0, (v[85] + 0.3) / 1.3)),
        sheen_hue=float((base_hue + 130) % 360),
        bump_strength=float(0.25 + scale_d * 0.4 + pores * 0.2 + scars * 0.2),
        emission_strength=float(biolum * 3.0),
        subsurface=float(0.15 + sss_warm * 0.25),
        sss_hue=float(base_hue * 0.25 + 8),
        horn_color=hsl(latent_to_hue(v[90]), 24, max(6, 34 - chitin_dark * 24)).tolist(),
    )
    return np.clip(A.img, 0, 1), np.clip(Bp.img[..., 0], 0, 1), np.clip(E.img, 0, 1), params


def eye_texture(v, size=512):
    v = np.asarray(v, float)
    slit, iris_l, sclera, facet = (v[21] + 1) / 2, (v[22] + 1) / 2, (v[23] + 1) / 2, (v[27] + 1) / 2
    S = size
    k = S / 256.0
    sc = (14 + (1 - sclera) * 140) / 255
    P = Painter(S, np.broadcast_to(np.array([sc, min(1, sc + 8 / 255), min(1, sc + 16 / 255)]), (S, S, 3)).copy())
    c = S / 2
    hue = latent_to_hue(v[106])
    lum = 28 + iris_l * 48
    yy, xx = np.mgrid[0:S, 0:S]
    d = np.hypot(xx - c, yy - c) / k
    stops = [(8, hsl(hue, 90, min(88, lum + 25))), (8 + 0.55 * 70, hsl(hue + 25, 80, lum)),
             (8 + 0.88 * 70, hsl(hue, 70, 14)), (78, np.zeros(3))]
    iris = np.zeros((S, S, 3))
    for ch in range(3):
        iris[..., ch] = np.interp(d, [s for s, _ in stops], [col[ch] for _, col in stops])
    ang = np.arctan2(yy - c, xx - c)
    fib = (np.cos(ang * 56) * 0.5 + 0.5) ** 6 * ((d > 18) & (d < 74))
    iris = iris + fib[..., None] * (hsl(hue, 100, 75) - iris) * 0.25
    inside = (d < 78)[..., None]
    edge = np.clip(78 - d, 0, 1)[..., None]
    P.img = np.where(inside, P.img * (1 - edge) + iris * edge, P.img)
    if facet > 0.15:
        step = 12 * k
        row = np.floor(yy / step)
        cx = np.round((xx - (row % 2) * step / 2) / step) * step + (row % 2) * step / 2
        cy = np.round(yy / step) * step
        ring = np.abs(np.hypot(xx - cx, yy - cy) - step * 0.45) < 0.8 * k
        m = (ring & (d < 88))[..., None]
        P.img = np.where(m, P.img * (1 - facet * 0.65), P.img)
    pw, ph = max(6, 32 * (1 - slit * 0.82)) * k, (34 + slit * 28) * k
    pupil = (((xx - c) / pw) ** 2 + ((yy - c) / ph) ** 2) < 1
    P.img[pupil] = np.array([2, 4, 8]) / 255
    return np.clip(P.img, 0, 1)
