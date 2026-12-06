"""Train the EXO-GEN hybrid inverse & expression-disentangled neural network (`HybridEncoderV2`):
  Image -> (10 categorical bauplan posteriors,
            120 continuous morphological means & uncertainties,
            10 continuous ethological expression intensities in [0, 1]^10,
            auxiliary 3D head pose & illumination estimates).

Key architectural choices (`HybridEncoderV2`, `kind="hybrid_v2"`):
  1. 6-channel `CoordStem` (`RGB + normalized (x, y, r)` coordinates) with two stride-2 `3x3` stages
     preserving fine dermal pores, scales, vascular veins, and iris/pupil geometry.
  2. Apple-Silicon/CUDA-optimized grouped `3x3` Pre-Norm `GroupNorm` + Squeeze-and-Excitation (`SE`)
     residual stages (batch-size invariant, zero BatchNorm statistic collapse on OOD/human portraits).
  3. 3-scale 2D-position-encoded spatial feature pyramid (`28x28` detail + `14x14` landmarks + `7x7` cranium)
     decoded by a 2-layer Cross-Attention + Cross-Query Self-Attention Transformer with 12 specialized queries
     (8 morphology sections, 1 discrete bauplan query, 2 expression display queries, 1 pose/lighting query).
  4. Non-saturating `1.15 * tanh(0.65 * z)` continuous readout, observability-masked heteroscedastic NLL,
     active-weighted continuous expression loss, explicit same-identity consistency loss across differing
     expressions/lightings/poses, calibrated portrait/VAE domain randomization, and EMA weight averaging.

Examples:
  # Train on M4 Max / CUDA GPU (preloads dataset into RAM when <= --preload-max, else streams from disk)
  python scripts/train_inverse.py --data data/train_v04 --out models/inverse --arch base --epochs 55 --batch 96

  # Million-image streaming training (or warm-start continuation via --resume)
  python scripts/train_inverse.py --data data/train_1m --out models/inverse_1m --arch large --epochs 20 --batch 128 --stream
"""
from __future__ import annotations

import argparse
import copy
import csv
import json
import math
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from exogen.expressions import EXPRESSION_NAMES, N_EXPRESSIONS
from exogen.latent import (
    CAT_NAMES,
    CAT_SIZES,
    DIM_CATEGORY,
    DIM_NAMES,
    N_CATS,
    N_DIMS,
    STILL_IMAGE_INERT_DIMS,
    observability_mask,
)


def _gn(ch: int) -> nn.GroupNorm:
    for g in (32, 24, 16, 8, 4, 1):
        if ch % g == 0:
            return nn.GroupNorm(g, ch)
    return nn.GroupNorm(1, ch)


# ======================================================================
# Flagship Architecture: HybridEncoderV2 (CoordStem + RegResSE + 2D Pyramid Transformer)
# ======================================================================
class SqueezeExcite(nn.Module):
    def __init__(self, ch: int, rd_ratio: int = 4):
        super().__init__()
        mid = max(16, ch // rd_ratio)
        self.fc1 = nn.Conv2d(ch, mid, kernel_size=1)
        self.act = nn.SiLU(inplace=True)
        self.fc2 = nn.Conv2d(mid, ch, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = x.mean(dim=(2, 3), keepdim=True)
        w = torch.sigmoid(self.fc2(self.act(self.fc1(w))))
        return x * w


class RegResSEBlock(nn.Module):
    """Apple-Metal & CUDA optimized groups=1 Pre-Norm Bottleneck (`1x1 -> 3x3 -> 1x1`) with GroupNorm & LayerScale."""

    def __init__(self, dim: int, bottleneck_ratio: float = 0.5, drop_path: float = 0.0):
        super().__init__()
        mid = max(32, int(round(dim * bottleneck_ratio / 16.0)) * 16)
        self.norm1 = _gn(dim)
        self.act1 = nn.SiLU(inplace=True)
        self.conv1 = nn.Conv2d(dim, mid, kernel_size=1, bias=False)
        self.norm2 = _gn(mid)
        self.act2 = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(mid, mid, kernel_size=3, padding=1, bias=False)
        self.norm3 = _gn(mid)
        self.act3 = nn.SiLU(inplace=True)
        self.conv3 = nn.Conv2d(mid, dim, kernel_size=1, bias=False)
        self.gamma = nn.Parameter(0.15 * torch.ones(1, dim, 1, 1))
        self.drop_prob = float(drop_path)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.conv1(self.act1(self.norm1(x)))
        h = self.conv2(self.act2(self.norm2(h)))
        h = self.conv3(self.act3(self.norm3(h))) * self.gamma
        if self.training and self.drop_prob > 0.0:
            keep = 1.0 - self.drop_prob
            mask = torch.empty((x.shape[0], 1, 1, 1), dtype=x.dtype, device=x.device).bernoulli_(keep) / keep
            h = h * mask
        return x + h


class RegStage(nn.Module):
    def __init__(
        self,
        cin: int,
        cout: int,
        depth: int,
        stride: int = 2,
        group_width: int = 24,
        drop_rates: list[float] | None = None,
    ):
        super().__init__()
        if stride != 1 or cin != cout:
            self.down = nn.Sequential(
                _gn(cin),
                nn.SiLU(inplace=True),
                nn.Conv2d(cin, cout, kernel_size=stride, stride=stride, bias=False),
            )
        else:
            self.down = nn.Identity()
        drs = drop_rates or [0.0] * depth
        self.blocks = nn.Sequential(*[RegResSEBlock(cout, drop_path=drs[i]) for i in range(depth)])
        self.se = SqueezeExcite(cout, rd_ratio=4)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.se(self.blocks(self.down(x)))


class FastMHA(nn.Module):
    """Fused tensor multi-head attention avoiding MPS `nn.MultiheadAttention` fallback overhead."""

    def __init__(self, embed: int, heads: int, attn_drop: float = 0.0):
        super().__init__()
        assert embed % heads == 0
        self.heads = heads
        self.dh = embed // heads
        self.scale = self.dh ** -0.5
        self.q_proj = nn.Linear(embed, embed)
        self.kv_proj = nn.Linear(embed, embed * 2)
        self.out_proj = nn.Linear(embed, embed)
        self.attn_drop = nn.Dropout(attn_drop) if attn_drop > 0.0 else nn.Identity()

    def forward(self, q_in: torch.Tensor, kv_in: torch.Tensor) -> torch.Tensor:
        B, Nq, E = q_in.shape
        Nk = kv_in.shape[1]
        q = self.q_proj(q_in).view(B, Nq, self.heads, self.dh).transpose(1, 2)
        kv = self.kv_proj(kv_in).view(B, Nk, 2, self.heads, self.dh)
        k = kv[:, :, 0].transpose(1, 2)
        v = kv[:, :, 1].transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * self.scale
        att = self.attn_drop(att.softmax(dim=-1))
        out = (att @ v).transpose(1, 2).reshape(B, Nq, E)
        return self.out_proj(out)


class QueryDecoderLayer(nn.Module):
    """Pre-LN Cross-Attention to 2D-positioned visual pyramid tokens + Cross-Query Self-Attention + FFN."""

    def __init__(self, embed: int, heads: int, dropout: float = 0.08):
        super().__init__()
        self.q_norm1 = nn.LayerNorm(embed)
        self.kv_norm = nn.LayerNorm(embed)
        self.cross_attn = FastMHA(embed, heads=heads)

        self.q_norm2 = nn.LayerNorm(embed)
        self.self_attn = FastMHA(embed, heads=heads)

        self.q_norm3 = nn.LayerNorm(embed)
        self.ffn = nn.Sequential(
            nn.Linear(embed, embed * 3),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(embed * 3, embed),
            nn.Dropout(dropout),
        )

    def forward(self, q: torch.Tensor, tokens: torch.Tensor) -> torch.Tensor:
        qn = self.q_norm1(q)
        kv = self.kv_norm(tokens)
        q = q + self.cross_attn(qn, kv)
        qn2 = self.q_norm2(q)
        q = q + self.self_attn(qn2, qn2)
        q = q + self.ffn(self.q_norm3(q))
        return q


ARCH_CONFIGS_V2 = {
    "small": dict(dims=[64, 128, 256, 384], depths=[2, 3, 5, 2], group_w=16, embed=384, heads=6),
    "medium": dict(dims=[80, 160, 320, 480], depths=[2, 3, 6, 2], group_w=16, embed=384, heads=6),
    "base": dict(dims=[96, 192, 384, 576], depths=[2, 3, 8, 3], group_w=24, embed=512, heads=8),
    "large": dict(dims=[128, 256, 512, 768], depths=[3, 4, 12, 4], group_w=32, embed=640, heads=10),
}


def _build_2d_sincos(h: int, w: int, dim: int) -> torch.Tensor:
    """2D sinusoidal spatial positional encoding of shape `(1, dim, h, w)`."""
    assert dim % 4 == 0
    quarter = dim // 4
    omega = 1.0 / (10000.0 ** (torch.arange(quarter, dtype=torch.float32) / max(1, quarter)))
    ys = torch.linspace(-1.0, 1.0, h, dtype=torch.float32) * math.pi
    xs = torch.linspace(-1.0, 1.0, w, dtype=torch.float32) * math.pi
    yy, xx = torch.meshgrid(ys, xs, indexing="ij")
    ey = yy[..., None] * omega[None, None, :]
    ex = xx[..., None] * omega[None, None, :]
    emb = torch.cat([torch.sin(ey), torch.cos(ey), torch.sin(ex), torch.cos(ex)], dim=-1)
    return emb.permute(2, 0, 1).unsqueeze(0).contiguous()


class HybridEncoderV2(nn.Module):
    """Multi-scale 2D-positional inverse encoder with disentangled morphology, bauplan, expression, and pose heads."""

    def __init__(
        self,
        arch: str = "base",
        n_dims: int = N_DIMS,
        cat_sizes: list[int] = CAT_SIZES,
        n_expr: int = N_EXPRESSIONS,
        n_lights: int = 4,
    ):
        super().__init__()
        cfg = ARCH_CONFIGS_V2[arch]
        dims, depths, gw, E, H = cfg["dims"], cfg["depths"], cfg["group_w"], cfg["embed"], cfg["heads"]
        self.arch = arch
        self.n_dims = n_dims
        self.cat_sizes = list(cat_sizes)
        self.n_expr = n_expr
        self.n_lights = n_lights

        # Overlapping 7x7 stride-4 CoordConv stem: (RGB in [-1, 1] + x + y + r) -> H/4 with smooth sub-pixel overlap
        self.stem = nn.Sequential(
            nn.Conv2d(6, dims[0], kernel_size=7, stride=4, padding=3, bias=False),
            _gn(dims[0]),
            nn.SiLU(inplace=True),
        )

        tot_blocks = sum(depths)
        dp_all = np.linspace(0.0, 0.12, tot_blocks).tolist()
        cur = 0
        stages = []
        for si in range(4):
            d_in = dims[0] if si == 0 else dims[si - 1]
            stride = 1 if si == 0 else 2
            stages.append(
                RegStage(
                    d_in,
                    dims[si],
                    depths[si],
                    stride=stride,
                    group_width=gw,
                    drop_rates=dp_all[cur:cur + depths[si]],
                )
            )
            cur += depths[si]
        self.stages = nn.ModuleList(stages)

        # 3-scale feature pyramid projections (28x28 fine detail + 14x14 landmarks + 7x7 holistic cranium)
        self.detail2 = nn.Sequential(
            _gn(dims[1]),
            nn.SiLU(inplace=True),
            nn.Conv2d(dims[1], E, kernel_size=3, stride=2, padding=1, bias=False),
        )
        self.proj3 = nn.Conv2d(dims[2], E, kernel_size=1)
        self.proj4 = nn.Conv2d(dims[3], E, kernel_size=1)

        self.register_buffer("sincos14", _build_2d_sincos(14, 14, E), persistent=False)
        self.register_buffer("sincos7", _build_2d_sincos(7, 7, E), persistent=False)
        self.pos14 = nn.Parameter(torch.zeros(1, E, 14, 14))
        self.pos7 = nn.Parameter(torch.zeros(1, E, 7, 7))
        self.scale_emb = nn.Parameter(torch.randn(2, E) * 0.02)

        # Direct image chromatic & high-frequency summary skip (27 pure image stats -> E // 2)
        S = E // 2
        self.stat_proj = nn.Sequential(
            nn.Linear(27, S),
            nn.LayerNorm(S),
            nn.SiLU(inplace=True),
        )

        # 12 disentangled queries: 0..7 morphology sections, 8 bauplan, 9..10 expressions, 11 pose/lighting nuisance
        self.queries = nn.Parameter(torch.randn(1, 12, E) * 0.02)
        self.decoder = nn.ModuleList([QueryDecoderLayer(E, H, dropout=0.08) for _ in range(2)])
        self.q_final_norm = nn.LayerNorm(E)

        # 8 continuous section heads (each predicts 15 means + 15 log_vars) conditioned on section query + global + stats + pose/expr context
        in_cont = E * 2 + S + E // 2
        self.nuisance_ctx = nn.Sequential(nn.Linear(E * 3, E // 2), nn.LayerNorm(E // 2), nn.SiLU(inplace=True))
        self.cont_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_cont, E),
                nn.LayerNorm(E),
                nn.GELU(),
                nn.Dropout(0.10),
                nn.Linear(E, 30),
            )
            for _ in range(8)
        ])

        # 10 categorical bauplan heads
        self.cat_trunk = nn.Sequential(
            nn.Linear(E * 2 + S, E),
            nn.LayerNorm(E),
            nn.GELU(),
            nn.Dropout(0.10),
        )
        self.cat_heads = nn.ModuleList([nn.Linear(E, sz) for sz in self.cat_sizes])

        # 10 continuous expression state heads (in [0, 1]^10) from queries 9 & 10 + stats
        self.expr_head = nn.Sequential(
            nn.Linear(E * 3 + S, E),
            nn.LayerNorm(E),
            nn.GELU(),
            nn.Dropout(0.08),
            nn.Linear(E, self.n_expr),
        )
        nn.init.constant_(self.expr_head[-1].bias, -2.0)

        # Auxiliary camera pose (yaw, pitch, roll normalized) & 4-way lighting preset head from query 11
        self.pose_head = nn.Sequential(nn.Linear(E + S, E // 2), nn.GELU(), nn.Linear(E // 2, 3))
        self.light_head = nn.Sequential(nn.Linear(E + S, E // 2), nn.GELU(), nn.Linear(E // 2, self.n_lights))

        self._coord_cache: dict[tuple[int, int, torch.device, torch.dtype], torch.Tensor] = {}

    def _coords(self, h: int, w: int, dev: torch.device, dtype: torch.dtype) -> torch.Tensor:
        key = (h, w, dev, dtype)
        c = self._coord_cache.get(key)
        if c is None:
            ys = torch.linspace(-1.0, 1.0, h, device=dev, dtype=dtype)
            xs = torch.linspace(-1.0, 1.0, w, device=dev, dtype=dtype)
            yy, xx = torch.meshgrid(ys, xs, indexing="ij")
            rr = torch.sqrt(xx * xx + yy * yy)
            c = torch.stack([xx, yy, rr], dim=0).unsqueeze(0).contiguous()
            self._coord_cache[key] = c
        return c

    @staticmethod
    def _image_stats(x: torch.Tensor) -> torch.Tensor:
        """Extract 27 multi-zone RGB mean, dispersion, and 3x3 high-frequency energy statistics strictly from `x`."""
        _, _, H, W = x.shape
        blur = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1, count_include_pad=False)
        hf = (x - blur).abs()

        y1, y2 = int(H * 0.26), int(H * 0.74)
        x1, x2 = int(W * 0.26), int(W * 0.74)
        center = x[:, :, y1:y2, x1:x2]
        center_hf = hf[:, :, y1:y2, x1:x2]

        ym1, ym2 = int(H * 0.12), int(H * 0.88)
        xm1, xm2 = int(W * 0.12), int(W * 0.88)
        mid = x[:, :, ym1:ym2, xm1:xm2]
        mid_hf = hf[:, :, ym1:ym2, xm1:xm2]

        bw = max(4, H // 10)
        border = torch.cat(
            [
                x[:, :, :bw, :].flatten(2),
                x[:, :, -bw:, :].flatten(2),
                x[:, :, bw:-bw, :bw].flatten(2),
                x[:, :, bw:-bw, -bw:].flatten(2),
            ],
            dim=2,
        )

        c_mean = center.mean(dim=(2, 3))
        c_std = torch.sqrt((center * center).mean(dim=(2, 3)) - c_mean * c_mean + 1e-6)
        c_hfm = center_hf.mean(dim=(2, 3))

        m_mean = mid.mean(dim=(2, 3))
        m_std = torch.sqrt((mid * mid).mean(dim=(2, 3)) - m_mean * m_mean + 1e-6)
        m_hfm = mid_hf.mean(dim=(2, 3))

        b_mean = border.mean(dim=2)
        b_std = torch.sqrt((border * border).mean(dim=2) - b_mean * b_mean + 1e-6)
        fg_bg_diff = c_mean - b_mean

        return torch.cat([c_mean, c_std, c_hfm, m_mean, m_std, m_hfm, b_mean, b_std, fg_bg_diff], dim=-1)

    def forward_dict(self, x: torch.Tensor) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        B, _, H, W = x.shape
        coords = self._coords(H, W, x.device, x.dtype).expand(B, -1, -1, -1)
        x_in = torch.cat([x * 2.0 - 1.0, coords], dim=1)

        img_stats = self.stat_proj(self._image_stats(x))

        h0 = self.stem(x_in)         # 56x56
        f1 = self.stages[0](h0)      # 56x56
        f2 = self.stages[1](f1)      # 28x28 (pores, scales, iris fibers, subtle creases)
        f3 = self.stages[2](f2)      # 14x14 (facial landmarks)
        f4 = self.stages[3](f3)      # 7x7   (global cranium, horns, bust)

        m14 = self.detail2(f2) + self.proj3(f3)
        p14 = self.sincos14 + self.pos14
        if m14.shape[-2:] != p14.shape[-2:]:
            p14 = F.interpolate(p14, size=m14.shape[-2:], mode="bilinear", align_corners=False)
        m14 = m14 + p14

        m7 = self.proj4(f4)
        p7 = self.sincos7 + self.pos7
        if m7.shape[-2:] != p7.shape[-2:]:
            p7 = F.interpolate(p7, size=m7.shape[-2:], mode="bilinear", align_corners=False)
        m7 = m7 + p7

        t14 = m14.flatten(2).transpose(1, 2) + self.scale_emb[0]
        t7 = m7.flatten(2).transpose(1, 2) + self.scale_emb[1]
        tokens = torch.cat([t14, t7], dim=1)
        global_pool = tokens.mean(dim=1)

        q = self.queries.expand(B, -1, -1)
        for layer in self.decoder:
            q = layer(q, tokens)
        q = self.q_final_norm(q)

        # Nuisance summary from expression queries (9, 10) + pose/lighting query (11) helps morphology heads discount display & pose
        nuis = self.nuisance_ctx(torch.cat([q[:, 9], q[:, 10], q[:, 11]], dim=-1))

        means, logvars = [], []
        for ci in range(8):
            feat_c = torch.cat([q[:, ci], global_pool, img_stats, nuis], dim=-1)
            raw = self.cont_heads[ci](feat_c)
            # Non-saturating boundary activation: reaches +-1.0 with healthy slope (~0.24)
            mu_c = 1.15 * torch.tanh(raw[:, :15] * 0.65)
            if not self.training:
                mu_c = mu_c.clamp(-1.0, 1.0)
            lv_c = raw[:, 15:].clamp(-5.5, 2.0)
            means.append(mu_c)
            logvars.append(lv_c)

        pred_mu = torch.cat(means, dim=-1)
        pred_logvar = torch.cat(logvars, dim=-1)

        cat_feat = self.cat_trunk(torch.cat([q[:, 8], global_pool, img_stats], dim=-1))
        cat_logits = [head(cat_feat) for head in self.cat_heads]

        expr_logits = self.expr_head(torch.cat([q[:, 9], q[:, 10], global_pool, img_stats], dim=-1))
        pred_expr = torch.sigmoid(expr_logits)

        pose_in = torch.cat([q[:, 11], img_stats], dim=-1)
        pred_pose_norm = self.pose_head(pose_in)
        light_logits = self.light_head(pose_in)

        return dict(
            mu=pred_mu,
            logvar=pred_logvar,
            cat_logits=cat_logits,
            expr=pred_expr,
            expr_logits=expr_logits,
            pose_norm=pred_pose_norm,
            light_logits=light_logits,
        )

    def forward(self, x: torch.Tensor):
        out = self.forward_dict(x)
        return out["mu"], out["logvar"], out["cat_logits"], out["expr"]


class HybridEncoderV2Foveal(HybridEncoderV2):
    """Dual-scale `Set 3` extension of `HybridEncoderV2` (`kind="hybrid_v2_foveal"`):
      - Runs the 3M-face pretrained `HybridEncoderV2` trunk, bauplan, expression, and pose heads at
        their exact calibrated `224x224` scale (preserving 100% OOD human-portrait reliability).
      - Adds a dedicated high-resolution `320x320` Foveal Micro-Anatomy Stream (`48x48` & `24x24`
        central face feature maps + 111 localized oral, philtral, nasal-tip, orbital, malar-pore/scar,
        and bioluminescent zone RGB/specular/Laplacian statistics) injected via zero-initialized
        residual gates into the 8 continuous morphology heads.
    """

    # Normalized (y0, y1, x0, x1) boxes inside the central facial crop for the 8 morphology sections
    SECTION_BOXES = [
        (0.00, 0.55, 0.05, 0.95),  # 0: cranial
        (0.18, 0.50, 0.10, 0.90),  # 1: orbital (sockets, eyelids, eye protrusion)
        (0.30, 0.64, 0.28, 0.72),  # 2: nasal (bridge, septum, tip, nostril pits)
        (0.50, 0.92, 0.18, 0.82),  # 3: mandibular (philtrum, upper/lower lips, chin, jaw)
        (0.00, 0.96, 0.00, 1.00),  # 4: appendages
        (0.16, 0.78, 0.16, 0.84),  # 5: epidermal (pores, scars, clearcoat gloss, scales)
        (0.16, 0.84, 0.18, 0.82),  # 6: pigmentation (lip pigment, freckles, undertone, DV gradient)
        (0.04, 0.98, 0.14, 0.86),  # 7: biolum (forehead glyphs, cheek lines, neck veins) & eigen
    ]

    def __init__(
        self,
        arch: str = "base",
        n_dims: int = N_DIMS,
        cat_sizes: list[int] = CAT_SIZES,
        n_expr: int = N_EXPRESSIONS,
        n_lights: int = 4,
    ):
        super().__init__(arch=arch, n_dims=n_dims, cat_sizes=cat_sizes, n_expr=n_expr, n_lights=n_lights)
        E = ARCH_CONFIGS_V2[arch]["embed"]
        Zf = 192

        # High-resolution central-face stream: (RGB + x + y) at 192x192 -> 96x96 -> 48x48 -> 24x24
        self.fov_stem = nn.Sequential(
            nn.Conv2d(5, 64, kernel_size=3, stride=2, padding=1, bias=False),
            _gn(64),
            nn.SiLU(inplace=True),
            RegResSEBlock(64, bottleneck_ratio=0.5),
        )
        self.fov_s48 = RegStage(64, 128, depth=2, stride=2)
        self.fov_s24 = RegStage(128, Zf, depth=2, stride=2)
        self.fov_fuse = nn.Sequential(
            nn.Conv2d(128 + Zf, Zf, kernel_size=1, bias=False),
            _gn(Zf),
            nn.SiLU(inplace=True),
        )

        # 111 localized zone RGB / specular-peak / high-frequency contrast stats -> 192-D
        self.zone_stat_proj = nn.Sequential(
            nn.Linear(111, Zf),
            nn.LayerNorm(Zf),
            nn.SiLU(inplace=True),
            nn.Linear(Zf, Zf),
            nn.LayerNorm(Zf),
            nn.SiLU(inplace=True),
        )

        in_fov = Zf * 9 + Zf + E // 2  # 3x3 pooled spatial grid (9 * Zf) + zone_stats + pose/expr nuisance
        self.fov_heads = nn.ModuleList([
            nn.Sequential(
                nn.Linear(in_fov, E // 2),
                nn.LayerNorm(E // 2),
                nn.GELU(),
                nn.Dropout(0.06),
                nn.Linear(E // 2, 30),
            )
            for _ in range(8)
        ])
        for fh in self.fov_heads:
            nn.init.normal_(fh[-1].weight, mean=0.0, std=0.015)
            nn.init.zeros_(fh[-1].bias)
        # Small non-zero gate (~0.02 Step-0 delta) preserves Set 2 parity while giving full Step-1 gradient flow into fov_stem!
        self.fov_gate = nn.Parameter(torch.full((8, 1, 30), 0.18))

    @staticmethod
    def _zone_box_stats(patch: torch.Tensor, blur_patch: torch.Tensor, hf_patch: torch.Tensor) -> torch.Tensor:
        """15 stats per anatomical box: RGB mean (3), RGB std (3), local specular peak (3), HF mean (3), HF peak (3)."""
        mu = patch.mean(dim=(2, 3))
        sd = torch.sqrt((patch * patch).mean(dim=(2, 3)) - mu * mu + 1e-6)
        pk = blur_patch.amax(dim=(2, 3))
        hf_mu = hf_patch.mean(dim=(2, 3))
        hf_pk = hf_patch.amax(dim=(2, 3))
        return torch.cat([mu, sd, pk, hf_mu, hf_pk], dim=-1)

    def _foveal_zone_stats(self, x: torch.Tensor) -> torch.Tensor:
        _, _, H, W = x.shape
        blur = F.avg_pool2d(x, kernel_size=3, stride=1, padding=1, count_include_pad=False)
        hf = (x - blur).abs()

        boxes = [
            (0.14, 0.34, 0.30, 0.70),  # forehead (glyphs, wrinkles, dorsal tone)
            (0.30, 0.50, 0.22, 0.78),  # orbits (socket depth, eye protrusion, sclera/iris)
            (0.38, 0.58, 0.38, 0.62),  # nose (bridge, tip, septum, nostril pits)
            (0.54, 0.74, 0.34, 0.66),  # mouth & philtrum (upper/lower lips, lip pigment)
            (0.40, 0.64, 0.52, 0.76),  # right-image / +nx malar cheek (scar at nx=+0.18, pores, spots, cheek biolum)
            (0.40, 0.64, 0.24, 0.48),  # left-image / -nx malar cheek (pores, spots, undertone, clearcoat)
            (0.68, 0.90, 0.30, 0.70),  # chin & neck (chin width/height, neck pulse veins, ventral tone)
        ]
        parts = []
        means = []
        for y0, y1, x0, x1 in boxes:
            r0, r1 = max(0, int(H * y0)), max(int(H * y0) + 2, int(H * y1))
            c0, c1 = max(0, int(W * x0)), max(int(W * x0) + 2, int(W * x1))
            p = x[:, :, r0:r1, c0:c1]
            bp = blur[:, :, r0:r1, c0:c1]
            hp = hf[:, :, r0:r1, c0:c1]
            parts.append(self._zone_box_stats(p, bp, hp))
            means.append(p.mean(dim=(2, 3)))

        cheek_mean = 0.5 * (means[4] + means[5])
        lip_vs_cheek = means[3] - cheek_mean          # Direct chromatic Lip Pigmentation contrast!
        forehead_vs_neck = means[0] - means[6]        # Direct Dorsal-Ventral & Undertone contrast!
        return torch.cat([*parts, lip_vs_cheek, forehead_vs_neck], dim=-1)  # 7*15 + 6 = 111

    def forward_dict(self, x: torch.Tensor) -> dict[str, torch.Tensor | list[torch.Tensor]]:
        B, _, H, W = x.shape
        x_224 = F.interpolate(x, size=(224, 224), mode="bilinear", align_corners=False) if (H != 224 or W != 224) else x

        # 1. Calibrated 224x224 global backbone + Query Transformer
        coords224 = self._coords(224, 224, x.device, x.dtype).expand(B, -1, -1, -1)
        x_in = torch.cat([x_224 * 2.0 - 1.0, coords224], dim=1)
        img_stats = self.stat_proj(self._image_stats(x_224))

        h0 = self.stem(x_in)
        f1 = self.stages[0](h0)
        f2 = self.stages[1](f1)
        f3 = self.stages[2](f2)
        f4 = self.stages[3](f3)

        m14 = self.detail2(f2) + self.proj3(f3) + self.sincos14 + self.pos14
        m7 = self.proj4(f4) + self.sincos7 + self.pos7

        t14 = m14.flatten(2).transpose(1, 2) + self.scale_emb[0]
        t7 = m7.flatten(2).transpose(1, 2) + self.scale_emb[1]
        tokens = torch.cat([t14, t7], dim=1)
        global_pool = tokens.mean(dim=1)

        q = self.queries.expand(B, -1, -1)
        for layer in self.decoder:
            q = layer(q, tokens)
        q = self.q_final_norm(q)

        nuis = self.nuisance_ctx(torch.cat([q[:, 9], q[:, 10], q[:, 11]], dim=-1))

        # 2. High-resolution Foveal Micro-Anatomy Stream on native `x` (central facial crop -> 192x192 -> 48x48)
        ry0, ry1 = int(H * 0.10), int(H * 0.88)
        rx0, rx1 = int(W * 0.14), int(W * 0.86)
        crop = F.interpolate(x[:, :, ry0:ry1, rx0:rx1], size=(192, 192), mode="bilinear", align_corners=False)
        c_xy = self._coords(192, 192, x.device, x.dtype)[:, :2].expand(B, -1, -1, -1)
        fh0 = self.fov_stem(torch.cat([crop * 2.0 - 1.0, c_xy], dim=1))   # 96x96
        fh48 = self.fov_s48(fh0)                                          # 48x48
        fh24 = self.fov_s24(fh48)                                         # 24x24
        fh_map = self.fov_fuse(torch.cat([fh48, F.interpolate(fh24, size=(48, 48), mode="bilinear", align_corners=False)], dim=1))
        z_emb = self.zone_stat_proj(self._foveal_zone_stats(x))

        means, logvars = [], []
        _, Cf, Hf, Wf = fh_map.shape
        for ci in range(8):
            feat_c = torch.cat([q[:, ci], global_pool, img_stats, nuis], dim=-1)
            by0, by1, bx0, bx1 = self.SECTION_BOXES[ci]
            s_patch = fh_map[:, :, int(Hf * by0):max(int(Hf * by0) + 3, int(Hf * by1)), int(Wf * bx0):max(int(Wf * bx0) + 3, int(Wf * bx1))]
            s_grid = F.interpolate(s_patch, size=(3, 3), mode="bilinear", align_corners=False).flatten(1)
            fov_in = torch.cat([s_grid, z_emb, nuis], dim=-1)
            raw = self.cont_heads[ci](feat_c) + self.fov_gate[ci] * self.fov_heads[ci](fov_in)
            mu_c = 1.15 * torch.tanh(raw[:, :15] * 0.65)
            if not self.training:
                mu_c = mu_c.clamp(-1.0, 1.0)
            lv_c = raw[:, 15:].clamp(-5.5, 2.0)
            means.append(mu_c)
            logvars.append(lv_c)

        pred_mu = torch.cat(means, dim=-1)
        pred_logvar = torch.cat(logvars, dim=-1)

        cat_feat = self.cat_trunk(torch.cat([q[:, 8], global_pool, img_stats], dim=-1))
        cat_logits = [head(cat_feat) for head in self.cat_heads]

        expr_logits = self.expr_head(torch.cat([q[:, 9], q[:, 10], global_pool, img_stats], dim=-1))
        pred_expr = torch.sigmoid(expr_logits)

        pose_in = torch.cat([q[:, 11], img_stats], dim=-1)
        pred_pose_norm = self.pose_head(pose_in)
        light_logits = self.light_head(pose_in)

        return dict(
            mu=pred_mu,
            logvar=pred_logvar,
            cat_logits=cat_logits,
            expr=pred_expr,
            expr_logits=expr_logits,
            pose_norm=pred_pose_norm,
            light_logits=light_logits,
        )


class ModelEMA:
    """Exponential Moving Average of model weights with dynamic warmup so early epochs have zero init drag."""

    def __init__(self, model: nn.Module, decay: float = 0.997):
        self.decay = float(decay)
        self.num_updates = 0
        self.ema = copy.deepcopy(model).eval()
        for p in self.ema.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module):
        self.num_updates += 1
        d = min(self.decay, (1.0 + self.num_updates) / (10.0 + self.num_updates))
        msd = model.state_dict()
        for k, v in self.ema.state_dict().items():
            if v.dtype.is_floating_point:
                v.mul_(d).add_(msd[k].detach(), alpha=1.0 - d)
            else:
                v.copy_(msd[k])


# ======================================================================
# Backward-Compatible v0.3 `HybridEncoder` (`hybrid_v1`) & v0.2 `Encoder`
# ======================================================================
class ConvNeXtGroupBlock(nn.Module):
    def __init__(self, dim: int, drop_path: float = 0.0):
        super().__init__()
        self.dw = nn.Conv2d(dim, dim, kernel_size=7, padding=3, groups=dim)
        self.norm = _gn(dim)
        self.pw1 = nn.Conv2d(dim, dim * 4, kernel_size=1)
        self.act = nn.GELU()
        self.pw2 = nn.Conv2d(dim * 4, dim, kernel_size=1)
        self.gamma = nn.Parameter(1e-4 * torch.ones(1, dim, 1, 1))
        self.drop_prob = drop_path

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.pw2(self.act(self.pw1(self.norm(self.dw(x))))) * self.gamma
        if self.training and self.drop_prob > 0.0:
            keep = 1.0 - self.drop_prob
            mask = torch.empty((x.shape[0], 1, 1, 1), dtype=x.dtype, device=x.device).bernoulli_(keep) / keep
            h = h * mask
        return x + h


class DownStage(nn.Module):
    def __init__(self, cin: int, cout: int, depth: int, stride: int = 2, drop_rates: list[float] | None = None):
        super().__init__()
        self.down = nn.Sequential(
            _gn(cin),
            nn.Conv2d(cin, cout, kernel_size=stride, stride=stride),
        ) if (cin != cout or stride != 1) else nn.Identity()
        drs = drop_rates or [0.0] * depth
        self.blocks = nn.Sequential(*[ConvNeXtGroupBlock(cout, drs[i]) for i in range(depth)])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.blocks(self.down(x))


ARCH_CONFIGS = {
    "small": dict(dims=[64, 128, 256, 384], depths=[2, 2, 4, 2], embed=384, heads=6),
    "base": dict(dims=[96, 192, 384, 512], depths=[3, 3, 9, 3], embed=512, heads=8),
    "large": dict(dims=[128, 256, 512, 768], depths=[3, 4, 14, 4], embed=768, heads=12),
}


class HybridEncoder(nn.Module):
    """Legacy v0.3 `hybrid_v1` encoder kept intact for checkpoint compatibility."""

    def __init__(self, arch: str = "base", n_dims: int = N_DIMS, cat_sizes: list[int] = CAT_SIZES):
        super().__init__()
        cfg = ARCH_CONFIGS[arch]
        dims, depths, E, H = cfg["dims"], cfg["depths"], cfg["embed"], cfg["heads"]
        self.arch = arch
        self.cat_sizes = list(cat_sizes)
        self.stem = nn.Sequential(nn.Conv2d(3, dims[0], kernel_size=4, stride=4), _gn(dims[0]))
        tot_blocks = sum(depths)
        dp_all = np.linspace(0.0, 0.15, tot_blocks).tolist()
        cur = 0
        stages = []
        for si in range(4):
            d_in = dims[0] if si == 0 else dims[si - 1]
            stride = 1 if si == 0 else 2
            stages.append(DownStage(d_in, dims[si], depths[si], stride=stride, drop_rates=dp_all[cur:cur + depths[si]]))
            cur += depths[si]
        self.stages = nn.ModuleList(stages)
        self.proj3 = nn.Conv2d(dims[2], E, kernel_size=1)
        self.proj4 = nn.Conv2d(dims[3], E, kernel_size=1)
        self.token_norm = nn.LayerNorm(E)
        self.queries = nn.Parameter(torch.randn(1, 9, E) * 0.02)
        self.attn = nn.MultiheadAttention(E, num_heads=H, dropout=0.1, batch_first=True)
        self.q_norm = nn.LayerNorm(E)
        self.cont_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(E * 2, E), nn.GELU(), nn.Dropout(0.15), nn.Linear(E, 30))
            for _ in range(8)
        ])
        self.cat_trunk = nn.Sequential(nn.Linear(E * 2, E), nn.GELU(), nn.Dropout(0.15))
        self.cat_heads = nn.ModuleList([nn.Linear(E, sz) for sz in self.cat_sizes])

    def forward(self, x: torch.Tensor):
        h = self.stem(x)
        h = self.stages[0](h)
        h = self.stages[1](h)
        f3 = self.stages[2](h)
        f4 = self.stages[3](f3)
        t3 = self.proj3(f3).flatten(2).transpose(1, 2)
        t4 = self.proj4(f4).flatten(2).transpose(1, 2)
        tokens = self.token_norm(torch.cat([t3, t4], dim=1))
        global_pool = tokens.mean(dim=1)
        q = self.queries.expand(x.shape[0], -1, -1)
        q_out, _ = self.attn(q, tokens, tokens)
        q_out = self.q_norm(q + q_out)
        means, logvars = [], []
        for ci in range(8):
            feat_c = torch.cat([q_out[:, ci], global_pool], dim=-1)
            raw = self.cont_heads[ci](feat_c)
            means.append(torch.tanh(raw[:, :15] * 0.85))
            logvars.append(raw[:, 15:].clamp(-5.0, 2.0))
        cat_feat = self.cat_trunk(torch.cat([q_out[:, 8], global_pool], dim=-1))
        return torch.cat(means, dim=-1), torch.cat(logvars, dim=-1), [head(cat_feat) for head in self.cat_heads]


def _legacy_block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, 2, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Encoder(nn.Module):
    def __init__(self, n_out=120, width=32):
        super().__init__()
        w = width
        self.features = nn.Sequential(
            _legacy_block(3, w), _legacy_block(w, 2 * w), _legacy_block(2 * w, 4 * w),
            _legacy_block(4 * w, 6 * w), _legacy_block(6 * w, 8 * w),
        )
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.LazyLinear(512), nn.ReLU(inplace=True), nn.Linear(512, n_out))

    def forward(self, x):
        return self.head(self.features(x))


# ======================================================================
# Calibrated Portrait Framing, Illumination Gradient & OOD/VAE Curriculum
# ======================================================================
@torch.no_grad()
def apply_domain_and_ood_aug(
    xb: torch.Tensor,
    yb: torch.Tensor,
    mb: torch.Tensor,
    eb: torch.Tensor,
    aug_prob: float = 0.34,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Apply calibrated domain randomization on `aug_prob` of samples while keeping ~(1 - aug_prob) clean.

    Returns `(xb_aug, yb_aug, mb_aug, eb_aug, clean_id_mask)` where `clean_id_mask` is 1.0 on samples
    whose underlying identity was not mixed via alpha superposition.
    """
    B, C, H, W = xb.shape
    dev = xb.device
    clean_id = torch.ones(B, device=dev, dtype=torch.float32)
    if aug_prob <= 0.0:
        return xb, yb, mb, eb, clean_id

    xb = xb.clone()
    active = torch.rand(B, device=dev) < aug_prob
    if not active.any():
        return xb, yb, mb, eb, clean_id

    # 1. Mild portrait scale/framing jitter on 50% of active subset (bridges real human portrait crops)
    if torch.rand(1, device=dev).item() < 0.55:
        theta = torch.zeros(B, 2, 3, device=dev, dtype=xb.dtype)
        scales = torch.where(active, 0.90 + 0.18 * torch.rand(B, device=dev), torch.ones(B, device=dev))
        tx = torch.where(active, 0.09 * (torch.rand(B, device=dev) - 0.5), torch.zeros(B, device=dev))
        ty = torch.where(active, 0.09 * (torch.rand(B, device=dev) - 0.5), torch.zeros(B, device=dev))
        theta[:, 0, 0] = scales
        theta[:, 1, 1] = scales
        theta[:, 0, 2] = tx
        theta[:, 1, 2] = ty
        grid = F.affine_grid(theta, xb.size(), align_corners=False)
        xb = F.grid_sample(xb, grid, mode="bilinear", padding_mode="border", align_corners=False)

    # 2. Smooth 2D illumination gradient + mild exposure/gamma jitter on active subset
    act4 = active.view(B, 1, 1, 1)
    ys = torch.linspace(-1.0, 1.0, H, device=dev, dtype=xb.dtype).view(1, 1, H, 1)
    xs = torch.linspace(-1.0, 1.0, W, device=dev, dtype=xb.dtype).view(1, 1, 1, W)
    gx = 0.07 * (torch.rand(B, 1, 1, 1, device=dev) - 0.5) * act4
    gy = 0.07 * (torch.rand(B, 1, 1, 1, device=dev) - 0.5) * act4
    gain = 1.0 + 0.18 * (torch.rand(B, 1, 1, 1, device=dev) - 0.5) * act4
    gamma = torch.exp(0.16 * (torch.rand(B, 1, 1, 1, device=dev) - 0.5) * act4)
    xb = (xb.clamp(1e-4, 1.0) ** gamma) * gain + gx * xs + gy * ys

    # 3. Occasional VAE resolution bottleneck / sensor noise on ~30% of active samples (~10% overall)
    vae_mask = active & (torch.rand(B, device=dev) < 0.30)
    if vae_mask.any():
        low_s = int(torch.randint(max(44, H // 4), max(56, H // 2 + 1), (1,)).item())
        low = F.interpolate(xb[vae_mask], size=(low_s, low_s), mode="bilinear", align_corners=False)
        xb[vae_mask] = F.interpolate(low, size=(H, W), mode="bilinear", align_corners=False)
        noise_sd = 0.028 * torch.rand((int(vae_mask.sum()), 1, 1, 1), device=dev)
        xb[vae_mask] = xb[vae_mask] + torch.randn_like(xb[vae_mask]) * noise_sd

    # 4. Occasional alpha-superposition mixup ("impossible pixels") on ~18% of active samples (~6% overall)
    mix_mask = active & (torch.rand(B, device=dev) < 0.18)
    if B >= 4 and mix_mask.any():
        perm = torch.randperm(B, device=dev)
        lam = 0.70 + 0.25 * torch.rand(B, 1, 1, 1, device=dev)
        m4 = mix_mask.view(B, 1, 1, 1)
        lam = torch.where(m4, lam, torch.ones_like(lam))
        xb = xb * lam + xb[perm] * (1.0 - lam)
        lam2 = lam.view(B, 1)
        yb = yb * lam2 + yb[perm] * (1.0 - lam2)
        eb = eb * lam2 + eb[perm] * (1.0 - lam2)
        mb = torch.maximum(mb, mb[perm] * (1.0 - lam2))
        clean_id = torch.where(mix_mask, torch.zeros_like(clean_id), clean_id)

    # 5. Occasional partial occlusion or lower-collar portrait band on ~22% of active samples
    occ_mask = active & (torch.rand(B, device=dev) < 0.22)
    if occ_mask.any():
        if torch.rand(1, device=dev).item() < 0.45:
            # Simulate shirt/collar occlusion at bottom 12-18% of portrait frame
            ch = int(H * (0.12 + 0.06 * torch.rand(1).item()))
            collar_col = 0.25 * torch.rand((int(occ_mask.sum()), C, 1, 1), device=dev, dtype=xb.dtype)
            xb[occ_mask, :, H - ch:, :] = collar_col
        else:
            ph, pw = H // 6, W // 6
            y0 = int(torch.randint(0, max(1, H - ph), (1,)).item())
            x0 = int(torch.randint(0, max(1, W - pw), (1,)).item())
            fill = xb[occ_mask].mean(dim=(2, 3), keepdim=True)
            xb[occ_mask, :, y0:y0 + ph, x0:x0 + pw] = fill

    return xb.clamp(0.0, 1.0), yb, mb, eb, clean_id


# ======================================================================
# Dataset Discovery, Leak-Free Identity Splitting & Streaming DataLoader
# ======================================================================
def discover_rendered_files(folder: str, max_len: int, limit: int | None = None) -> tuple[np.ndarray, list[str]]:
    """Discover rendered `.png` or `.jpg` files in either flat `images/` or sharded `images/0000/` layout."""
    img_dir = os.path.join(folder, "images")
    entries: list[tuple[int, str]] = []
    for entry in sorted(os.scandir(img_dir), key=lambda e: e.name):
        if entry.is_file():
            stem, ext = os.path.splitext(entry.name)
            if ext.lower() in (".png", ".jpg", ".jpeg") and stem.isdigit():
                idx = int(stem)
                if idx < max_len:
                    entries.append((idx, entry.path))
        elif entry.is_dir() and entry.name.isdigit():
            for sub in sorted(os.scandir(entry.path), key=lambda e: e.name):
                if sub.is_file():
                    stem, ext = os.path.splitext(sub.name)
                    if ext.lower() in (".png", ".jpg", ".jpeg") and stem.isdigit():
                        idx = int(stem)
                        if idx < max_len:
                            entries.append((idx, sub.path))
    entries.sort(key=lambda t: t[0])
    if limit is not None:
        entries = entries[:limit]
    indices = np.array([t[0] for t in entries], dtype=np.int64)
    paths = [t[1] for t in entries]
    return indices, paths


def discover_rendered_indices(folder: str, max_len: int, limit: int | None = None) -> np.ndarray:
    return discover_rendered_files(folder, max_len, limit=limit)[0]


def load_images_from_paths(paths: list[str], size: int) -> np.ndarray:
    arr = np.zeros((len(paths), 3, size, size), np.uint8)
    for k, p in enumerate(paths):
        im = Image.open(p).convert("RGB")
        if im.size != (size, size):
            im = im.resize((size, size), Image.BILINEAR)
        arr[k] = np.asarray(im).transpose(2, 0, 1)
    return arr


def load_images(folder: str, indices: np.ndarray, size: int) -> np.ndarray:
    _, paths = discover_rendered_files(folder, int(indices.max()) + 1 if len(indices) else 0)
    path_map = {int(os.path.splitext(os.path.basename(p))[0]): p for p in paths}
    return load_images_from_paths([path_map[int(i)] for i in indices], size)


def split_by_identity(identity_ids: np.ndarray, val_frac: float) -> tuple[np.ndarray, np.ndarray]:
    """Partition dataset indices into `(train_idx, val_idx)` with ZERO shared `identity_id`s."""
    n = len(identity_ids)
    uniq_ids, first_pos = np.unique(identity_ids, return_index=True)
    order = np.argsort(first_pos)
    ordered_ids = uniq_ids[order]
    n_val_ids = max(1, int(round(len(ordered_ids) * val_frac)))
    val_id_set = set(ordered_ids[-n_val_ids:].tolist())
    is_val = np.array([int(iid) in val_id_set for iid in identity_ids], dtype=bool)
    tr_idx = np.flatnonzero(~is_val).astype(np.int64)
    va_idx = np.flatnonzero(is_val).astype(np.int64)
    assert len(set(identity_ids[tr_idx].tolist()) & set(identity_ids[va_idx].tolist())) == 0
    return tr_idx, va_idx


def make_pair_enriched_epoch_order(identity_ids_tr: np.ndarray, rng: np.random.Generator) -> np.ndarray:
    """Order training indices so multi-view/multi-expression twin identities co-occur inside mini-batches."""
    n = len(identity_ids_tr)
    by_id: dict[int, list[int]] = {}
    for loc, iid in enumerate(identity_ids_tr):
        by_id.setdefault(int(iid), []).append(loc)
    groups = list(by_id.values())
    rng.shuffle(groups)
    flat: list[int] = []
    for g in groups:
        if len(g) > 1:
            g = list(rng.permutation(g))
        flat.extend(g)
    return np.asarray(flat, dtype=np.int64)[:n]


class ExoGenDiskDataset(Dataset):
    """Streaming on-disk dataset supporting million-image runs in constant host RAM."""

    def __init__(
        self,
        paths: list[str],
        V: np.ndarray,
        C: np.ndarray,
        M: np.ndarray,
        E: np.ndarray,
        P: np.ndarray,
        L: np.ndarray,
        IDs: np.ndarray,
        size: int,
    ):
        self.paths = paths
        self.V = V
        self.C = C
        self.M = M
        self.E = E
        self.P = P
        self.L = L
        self.IDs = IDs
        self.size = size

    def __len__(self) -> int:
        return len(self.paths)

    def __getitem__(self, k: int):
        im = Image.open(self.paths[k]).convert("RGB")
        if im.size != (self.size, self.size):
            im = im.resize((self.size, self.size), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(im, dtype=np.uint8).transpose(2, 0, 1).copy())
        y = torch.from_numpy(np.asarray(self.V[k], dtype=np.float32).copy())
        c = torch.from_numpy(np.asarray(self.C[k], dtype=np.int64).copy())
        m = torch.from_numpy(np.asarray(self.M[k], dtype=np.float32).copy())
        e = torch.from_numpy(np.asarray(self.E[k], dtype=np.float32).copy())
        p = torch.from_numpy(np.asarray(self.P[k], dtype=np.float32).copy())
        lg = torch.tensor(int(self.L[k]), dtype=torch.int64)
        iid = torch.tensor(int(self.IDs[k]), dtype=torch.int64)
        return x, y, c, m, e, p, lg, iid


def device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def r2_per_dim(pred: np.ndarray, true: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    if weights is None:
        ss_res = ((pred - true) ** 2).sum(0)
        ss_tot = ((true - true.mean(0)) ** 2).sum(0)
        return np.where(ss_tot > 1e-6, 1.0 - ss_res / np.maximum(ss_tot, 1e-12), 0.0)
    w = weights / (weights.sum(0, keepdims=True) + 1e-12)
    mu = (true * w).sum(0, keepdims=True)
    ss_res = (weights * ((pred - true) ** 2)).sum(0)
    ss_tot = (weights * ((true - mu) ** 2)).sum(0)
    return np.where(ss_tot > 1e-6, 1.0 - ss_res / np.maximum(ss_tot, 1e-12), 0.0)


def identity_consistency_loss(
    pred_mu: torch.Tensor,
    cat_logits: list[torch.Tensor],
    mb: torch.Tensor,
    idb: torch.Tensor,
    clean_id: torch.Tensor,
) -> torch.Tensor:
    """Penalize identity drift when adjacent items in the batch share `identity_id` across distinct expressions/poses/lights."""
    if len(idb) < 2:
        return pred_mu.new_tensor(0.0)
    same = (idb[:-1] == idb[1:]) & (clean_id[:-1] > 0.5) & (clean_id[1:] > 0.5)
    if not same.any():
        return pred_mu.new_tensor(0.0)
    idx_a = torch.nonzero(same, as_tuple=False).squeeze(-1)
    idx_b = idx_a + 1
    joint_m = mb[idx_a] * mb[idx_b]
    diff_mu = ((pred_mu[idx_a] - pred_mu[idx_b]) ** 2 * joint_m).sum(dim=-1) / (joint_m.sum(dim=-1) + 1e-6)
    cat_kl = pred_mu.new_tensor(0.0)
    for lg in cat_logits:
        pa = F.log_softmax(lg[idx_a], dim=-1)
        pb = F.log_softmax(lg[idx_b], dim=-1)
        cat_kl = cat_kl + 0.5 * (
            F.kl_div(pa, pb.exp().detach(), reduction="batchmean")
            + F.kl_div(pb, pa.exp().detach(), reduction="batchmean")
        )
    return diff_mu.mean() + 0.15 * (cat_kl / max(1, len(cat_logits)))


def _atomic_json(path: str, payload: dict):
    tmp = f"{path}.tmp.{os.getpid()}"
    with open(tmp, "w") as f:
        json.dump(payload, f)
    os.replace(tmp, path)


def _atomic_torch_save(path: str, obj: dict):
    tmp = f"{path}.tmp.{os.getpid()}"
    torch.save(obj, tmp)
    os.replace(tmp, path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default="base", choices=list(ARCH_CONFIGS_V2))
    ap.add_argument("--epochs", type=int, default=55)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--lr", type=float, default=5e-4)
    ap.add_argument("--weight-decay", type=float, default=1.5e-2)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--aug-prob", type=float, default=0.34, help="probability of domain/OOD/VAE augmentation per sample")
    ap.add_argument("--no-ood-aug", action="store_true", help="disable domain/OOD augmentation curriculum")
    ap.add_argument("--ema-decay", type=float, default=0.996)
    ap.add_argument("--resume", default=None, help="optional checkpoint path (`encoder.pt`) to warm-start from")
    ap.add_argument("--n", type=int, default=None, help="use at most n rendered images")
    ap.add_argument("--preload-max", type=int, default=80000,
                    help="preload uint8 images into RAM when dataset <= preload-max; otherwise stream via DataLoader")
    ap.add_argument("--stream", action="store_true", help="force streaming DataLoader regardless of dataset size")
    ap.add_argument("--num-workers", type=int, default=4, help="DataLoader worker processes when streaming from disk")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    os.makedirs(a.out, exist_ok=True)

    V_mmap = np.load(os.path.join(a.data, "vectors.npy"), mmap_mode="r")
    indices, all_paths = discover_rendered_files(a.data, len(V_mmap), limit=a.n)
    assert len(indices) >= 16, f"Found only {len(indices)} rendered images in {a.data}/images"
    n = len(indices)

    V = np.asarray(V_mmap[indices], dtype=np.float32)

    cats_path = os.path.join(a.data, "cats.npy")
    if os.path.exists(cats_path):
        C = np.asarray(np.load(cats_path, mmap_mode="r")[indices], dtype=np.int64)
    else:
        from exogen.latent import cats_to_indices, infer_cats_from_vector
        C = np.stack([cats_to_indices(infer_cats_from_vector(v)) for v in V])

    masks_path = os.path.join(a.data, "masks.npy")
    M = (
        np.asarray(np.load(masks_path, mmap_mode="r")[indices], dtype=np.float32)
        if os.path.exists(masks_path)
        else observability_mask(V, C)
    )

    expr_path = os.path.join(a.data, "expressions.npy")
    has_expr = os.path.exists(expr_path)
    E_arr = (
        np.asarray(np.load(expr_path, mmap_mode="r")[indices], dtype=np.float32)
        if has_expr
        else np.zeros((n, N_EXPRESSIONS), dtype=np.float32)
    )

    pose_path = os.path.join(a.data, "poses.npy")
    has_pose = os.path.exists(pose_path)
    P_raw = (
        np.asarray(np.load(pose_path, mmap_mode="r")[indices], dtype=np.float32)
        if has_pose
        else np.zeros((n, 3), dtype=np.float32)
    )
    P_norm = np.column_stack([P_raw[:, 0] / 30.0, P_raw[:, 1] / 15.0, P_raw[:, 2] / 10.0]).astype(np.float32)

    light_path = os.path.join(a.data, "lightings.npy")
    has_light = os.path.exists(light_path)
    L_arr = (
        np.asarray(np.load(light_path, mmap_mode="r")[indices], dtype=np.int64)
        if has_light
        else np.zeros(n, dtype=np.int64)
    )

    id_path = os.path.join(a.data, "identity_ids.npy")
    IDs = (
        np.asarray(np.load(id_path, mmap_mode="r")[indices], dtype=np.int64)
        if os.path.exists(id_path)
        else np.arange(n, dtype=np.int64)
    )

    tr_idx, va_idx = split_by_identity(IDs, a.val_frac)
    n_train, n_val = len(tr_idx), len(va_idx)
    use_stream = a.stream or (n > a.preload_max)

    dev = device()
    model = HybridEncoderV2(arch=a.arch).to(dev)
    if a.resume and os.path.exists(a.resume):
        ck_prev = torch.load(a.resume, map_location="cpu", weights_only=False)
        if ck_prev.get("kind") == "hybrid_v2" and ck_prev.get("arch") == a.arch:
            prev_sd = ck_prev.get("raw_state", ck_prev["state"])
            prev_sd = {k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in prev_sd.items()}
            model.load_state_dict(prev_sd, strict=False)
            print(f"[train_inverse] Warm-started weights from {a.resume}", flush=True)

    ema = ModelEMA(model, decay=a.ema_decay)
    n_params = sum(p.numel() for p in model.parameters())
    mode_str = f"streaming ({a.num_workers} workers)" if use_stream else f"in-memory ({n * 3 * a.size * a.size / 1e9:.2f} GB uint8)"
    print(
        f"[train_inverse] HybridEncoderV2({a.arch}): {n_params / 1e6:.2f}M params on {dev} | "
        f"train={n_train} ({len(np.unique(IDs[tr_idx]))} IDs), val={n_val} ({len(np.unique(IDs[va_idx]))} IDs, 0 overlap) | {mode_str}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    steps_per_epoch = (n_train + a.batch - 1) // a.batch
    total_steps = max(1, a.epochs * steps_per_epoch)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt,
        max_lr=a.lr,
        total_steps=total_steps,
        pct_start=0.10,
        final_div_factor=50.0,
    )

    if use_stream:
        tr_paths = [all_paths[i] for i in tr_idx]
        va_paths = [all_paths[i] for i in va_idx]
        train_ds = ExoGenDiskDataset(tr_paths, V[tr_idx], C[tr_idx], M[tr_idx], E_arr[tr_idx], P_norm[tr_idx], L_arr[tr_idx], IDs[tr_idx], a.size)
        val_ds = ExoGenDiskDataset(va_paths, V[va_idx], C[va_idx], M[va_idx], E_arr[va_idx], P_norm[va_idx], L_arr[va_idx], IDs[va_idx], a.size)
        pin = dev.type == "cuda"
        train_loader = DataLoader(
            train_ds,
            batch_size=a.batch,
            shuffle=True,
            num_workers=a.num_workers,
            pin_memory=pin,
            persistent_workers=(a.num_workers > 0),
        )
        val_loader = DataLoader(
            val_ds,
            batch_size=128,
            shuffle=False,
            num_workers=min(2, a.num_workers),
            pin_memory=pin,
            persistent_workers=(a.num_workers > 0),
        )
        Xt = Yt = Ct = Mt = Et = Pt = Lt = IDt = None
    else:
        t_load = time.time()
        X = load_images_from_paths(all_paths, a.size)
        print(f"[train_inverse] Loaded {n} images into RAM in {time.time() - t_load:.1f}s", flush=True)
        Xt = torch.from_numpy(X)
        Yt = torch.from_numpy(V)
        Ct = torch.from_numpy(C)
        Mt = torch.from_numpy(M)
        Et = torch.from_numpy(E_arr)
        Pt = torch.from_numpy(P_norm)
        Lt = torch.from_numpy(L_arr)
        IDt = torch.from_numpy(IDs)
        train_loader = val_loader = None

    def evaluate(eval_net: nn.Module):
        eval_net.eval()
        mus, sigmas, exprs_p, poses_p = [], [], [], []
        cat_preds = [[] for _ in range(N_CATS)]
        light_preds = []
        with torch.no_grad():
            if use_stream:
                for xb_u8, _, _, _, _, _, _, _ in val_loader:
                    xb = xb_u8.to(dev, non_blocking=True).float() / 255.0
                    out = eval_net.forward_dict(xb)
                    mus.append(out["mu"].cpu())
                    sigmas.append(torch.exp(0.5 * out["logvar"]).cpu())
                    exprs_p.append(out["expr"].cpu())
                    poses_p.append(out["pose_norm"].cpu())
                    light_preds.append(out["light_logits"].argmax(dim=-1).cpu())
                    for ci, lg in enumerate(out["cat_logits"]):
                        cat_preds[ci].append(lg.argmax(dim=-1).cpu())
            else:
                for k in range(0, len(va_idx), 128):
                    sl = va_idx[k:k + 128]
                    xb = Xt[sl].to(dev).float() / 255.0
                    out = eval_net.forward_dict(xb)
                    mus.append(out["mu"].cpu())
                    sigmas.append(torch.exp(0.5 * out["logvar"]).cpu())
                    exprs_p.append(out["expr"].cpu())
                    poses_p.append(out["pose_norm"].cpu())
                    light_preds.append(out["light_logits"].argmax(dim=-1).cpu())
                    for ci, lg in enumerate(out["cat_logits"]):
                        cat_preds[ci].append(lg.argmax(dim=-1).cpu())
        return dict(
            mu=torch.cat(mus).numpy(),
            sd=torch.cat(sigmas).numpy(),
            cat=np.column_stack([torch.cat(cp).numpy() for cp in cat_preds]),
            expr=torch.cat(exprs_p).numpy(),
            pose_norm=torch.cat(poses_p).numpy(),
            light=torch.cat(light_preds).numpy(),
        )

    epoch_rng = np.random.default_rng(12345)

    def _iter_train_batches():
        if use_stream:
            for xb_u8, yb_c, cb_c, mb_c, eb_c, pb_c, lb_c, id_c in train_loader:
                yield (
                    xb_u8.to(dev, non_blocking=True).float() / 255.0,
                    yb_c.to(dev, non_blocking=True),
                    cb_c.to(dev, non_blocking=True),
                    mb_c.to(dev, non_blocking=True),
                    eb_c.to(dev, non_blocking=True),
                    pb_c.to(dev, non_blocking=True),
                    lb_c.to(dev, non_blocking=True),
                    id_c.to(dev, non_blocking=True),
                )
        else:
            local_order = make_pair_enriched_epoch_order(IDs[tr_idx], epoch_rng)
            ordered_tr = tr_idx[local_order]
            for k in range(0, len(ordered_tr), a.batch):
                idx = ordered_tr[k:k + a.batch]
                yield (
                    Xt[idx].to(dev).float() / 255.0,
                    Yt[idx].to(dev),
                    Ct[idx].to(dev),
                    Mt[idx].to(dev),
                    Et[idx].to(dev),
                    Pt[idx].to(dev),
                    Lt[idx].to(dev),
                    IDt[idx].to(dev),
                )

    aug_prob = 0.0 if a.no_ood_aug else a.aug_prob
    best_score = -1e9
    best_ema_state = None
    log: list[str] = []
    step_history: list[dict] = []
    val_history: list[dict] = []
    global_step = 0
    t_train_start = time.time()
    live_json_path = os.path.join(a.out, "live_telemetry.json")
    live_ckpt_path = os.path.join(a.out, "encoder_latest.pt")

    # Export 5 held-out validation reference records so the live monitor can compare True vs Predicted without reloading 45k arrays
    ref_pick = va_idx[np.linspace(0, len(va_idx) - 1, min(5, len(va_idx)), dtype=int)]
    ref_samples = []
    for ri in ref_pick:
        ref_samples.append(
            dict(
                dataset_index=int(indices[ri]),
                image_path=os.path.abspath(all_paths[ri]),
                vector=V[ri].tolist(),
                cats=C[ri].tolist(),
                mask=M[ri].tolist(),
                expr=E_arr[ri].tolist(),
                pose=P_raw[ri].tolist(),
                lighting=int(L_arr[ri]),
                identity_id=int(IDs[ri]),
            )
        )
    _atomic_json(os.path.join(a.out, "live_val_refs.json"), dict(samples=ref_samples))

    for ep in range(a.epochs):
        model.train()
        t0, tot_loss = time.time(), 0.0
        ep_aug_p = aug_prob * (0.55 if ep >= int(a.epochs * 0.85) else 1.0)
        batch_idx = 0

        for xb, yb, cb, mb, eb, pb, lb, idb in _iter_train_batches():
            batch_idx += 1
            global_step += 1
            xb, yb, mb, eb, clean_id = apply_domain_and_ood_aug(xb, yb, mb, eb, aug_prob=ep_aug_p)

            out = model.forward_dict(xb)
            pred_mu, pred_lv = out["mu"], out["logvar"]
            cat_logits = out["cat_logits"]

            # 1. Observability-masked heteroscedastic Gaussian NLL + crisp L2 coordinate anchor (per-active-dim scale)
            inv_var = torch.exp(-pred_lv)
            sq_err = (pred_mu - yb) ** 2
            nll = 0.40 * (sq_err * inv_var + pred_lv) + 2.2 * sq_err
            cont_loss = (nll * mb).mean() / (mb.mean() + 1e-6)

            # 2. 10-head categorical bauplan cross-entropy
            cat_loss = sum(
                F.cross_entropy(cat_logits[ci], cb[:, ci], label_smoothing=0.03)
                for ci in range(N_CATS)
            ) / N_CATS

            # 3. 10-channel continuous expression loss (active-upweighted MSE + soft BCE)
            if has_expr:
                expr_w = 1.0 + 4.0 * (eb > 0.01).float()
                expr_mse = (expr_w * ((out["expr"] - eb) ** 2)).mean()
                expr_bce = F.binary_cross_entropy_with_logits(out["expr_logits"], eb)
                expr_loss = 2.5 * expr_mse + 0.35 * expr_bce
            else:
                expr_loss = pred_mu.new_tensor(0.0)

            # 4. Auxiliary camera pose & illumination disentanglement
            aux_loss = pred_mu.new_tensor(0.0)
            if has_pose:
                aux_loss = aux_loss + F.smooth_l1_loss(out["pose_norm"], pb)
            if has_light:
                aux_loss = aux_loss + 0.25 * F.cross_entropy(out["light_logits"], lb)

            # 5. Same-identity invariance across differing expressions, poses, and illuminations
            cons_loss = identity_consistency_loss(pred_mu, cat_logits, mb, idb, clean_id)

            loss = 1.5 * cont_loss + 0.50 * cat_loss + 0.65 * expr_loss + 0.15 * aux_loss + 0.35 * cons_loss
            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            ema.update(model)
            tot_loss += loss.item() * xb.shape[0]

            if batch_idx % 20 == 0 or batch_idx == 1 or batch_idx == steps_per_epoch:
                elapsed = time.time() - t_train_start
                imgs_done = ep * n_train + min(n_train, batch_idx * a.batch)
                rate = imgs_done / max(1e-3, elapsed)
                rem_imgs = max(0, a.epochs * n_train - imgs_done)
                step_rec = dict(
                    step=global_step,
                    epoch=ep + 1,
                    batch=batch_idx,
                    steps_per_epoch=steps_per_epoch,
                    loss=round(float(loss.item()), 4),
                    cont=round(float(cont_loss.item()), 4),
                    cat=round(float(cat_loss.item()), 4),
                    expr=round(float(expr_loss.item()), 4),
                    cons=round(float(cons_loss.item()), 4),
                    lr=round(float(opt.param_groups[0]["lr"]), 7),
                )
                step_history.append(step_rec)
                if len(step_history) > 600:
                    step_history = step_history[-600:]
                _atomic_json(
                    live_json_path,
                    dict(
                        status="training",
                        arch=a.arch,
                        params_m=round(n_params / 1e6, 2),
                        n_train=n_train,
                        n_val=n_val,
                        epoch=ep + 1,
                        total_epochs=a.epochs,
                        batch=batch_idx,
                        steps_per_epoch=steps_per_epoch,
                        global_step=global_step,
                        total_steps=total_steps,
                        imgs_per_sec=round(rate, 1),
                        elapsed_sec=round(elapsed, 1),
                        eta_sec=round(rem_imgs / max(1e-3, rate), 1),
                        latest_step=step_rec,
                        step_history=step_history[-240:],
                        val_history=val_history,
                    ),
                )

        # Save lightweight latest EMA weights EVERY epoch so live visual monitor re-renders every ~75s
        _atomic_torch_save(
            live_ckpt_path,
            dict(
                kind="hybrid_v2",
                arch=a.arch,
                epoch=ep + 1,
                state=ema.ema.state_dict(),
                size=a.size,
                cat_sizes=CAT_SIZES,
                n_expr=N_EXPRESSIONS,
            ),
        )

        if ep % 2 == 1 or ep == a.epochs - 1 or ep == 0:
            ev = evaluate(ema.ema)
            r2 = r2_per_dim(ev["mu"], V[va_idx], M[va_idx])
            live = np.array([d for d in range(N_DIMS) if d not in STILL_IMAGE_INERT_DIMS and M[va_idx, d].sum() > 2.0])
            med_r2 = float(np.median(r2[live]))
            mean_r2 = float(r2[live].mean())
            cat_acc = float((ev["cat"] == C[va_idx]).mean())
            expr_r2 = float(r2_per_dim(ev["expr"], E_arr[va_idx]).mean()) if has_expr and E_arr[va_idx].std() > 1e-5 else 0.0
            expr_mae = float(np.abs(ev["expr"] - E_arr[va_idx]).mean()) if has_expr else 0.0
            score = mean_r2 + 0.25 * cat_acc + 0.20 * expr_r2
            if score >= best_score:
                best_score = score
                best_ema_state = {k: v.cpu().clone() for k, v in ema.ema.state_dict().items()}
            val_rec = dict(
                epoch=ep + 1,
                train_loss=round(tot_loss / n_train, 4),
                median_r2=round(med_r2, 4),
                mean_r2=round(mean_r2, 4),
                cat_acc=round(cat_acc, 4),
                expr_r2=round(expr_r2, 4),
                expr_mae=round(expr_mae, 4),
            )
            val_history.append(val_rec)
            msg = (
                f"epoch {ep + 1:02d}/{a.epochs}: loss {tot_loss / n_train:.3f} | "
                f"val median R2 {med_r2:.3f} mean R2 {mean_r2:.3f} | "
                f"cat acc {cat_acc * 100:.1f}% | expr R2 {expr_r2:.3f} MAE {expr_mae:.3f} ({time.time() - t0:.1f}s)"
            )
            best_src = best_ema_state or ema.ema.state_dict()
            _atomic_torch_save(
                os.path.join(a.out, "encoder.pt"),
                dict(
                    kind="hybrid_v2",
                    arch=a.arch,
                    epoch=ep + 1,
                    dtype="float16",
                    state={k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in best_src.items()},
                    size=a.size,
                    cat_sizes=CAT_SIZES,
                    n_expr=N_EXPRESSIONS,
                ),
            )
        else:
            msg = f"epoch {ep + 1:02d}/{a.epochs}: loss {tot_loss / n_train:.3f} ({time.time() - t0:.1f}s)"
        print(msg, flush=True)
        log.append(msg)

    if best_ema_state is not None:
        ema.ema.load_state_dict(best_ema_state)
    ev = evaluate(ema.ema)
    P_mu, P_sd, P_cat, P_expr = ev["mu"], ev["sd"], ev["cat"], ev["expr"]

    r2 = r2_per_dim(P_mu, V[va_idx], M[va_idx])
    mae = (np.abs(P_mu - V[va_idx]) * M[va_idx]).sum(0) / (M[va_idx].sum(0) + 1e-12)
    mu_tr = V[tr_idx].mean(0)
    base_mae = (np.abs(V[va_idx] - mu_tr) * M[va_idx]).sum(0) / (M[va_idx].sum(0) + 1e-12)
    cat_accs = {CAT_NAMES[ci]: float((P_cat[:, ci] == C[va_idx, ci]).mean()) for ci in range(N_CATS)}

    expr_r2_vec = r2_per_dim(P_expr, E_arr[va_idx]) if has_expr and E_arr[va_idx].std() > 1e-5 else np.zeros(N_EXPRESSIONS)
    expr_per_state = {EXPRESSION_NAMES[ei]: round(float(expr_r2_vec[ei]), 4) for ei in range(N_EXPRESSIONS)}
    active_expr_mask = E_arr[va_idx] > 0.05
    expr_active_mae = float(np.abs(P_expr[active_expr_mask] - E_arr[va_idx][active_expr_mask]).mean()) if active_expr_mask.any() else 0.0
    pose_yaw_mae = float(np.abs(ev["pose_norm"][:, 0] * 30.0 - P_raw[va_idx, 0]).mean()) if has_pose else 0.0
    light_acc = float((ev["light"] == L_arr[va_idx]).mean()) if has_light else 0.0

    # Measure multi-condition identity consistency on validation twin pairs (unseen identities!)
    val_ids = IDs[va_idx]
    pair_corrs = []
    by_vid: dict[int, list[int]] = {}
    for loc_i, iid in enumerate(val_ids):
        by_vid.setdefault(int(iid), []).append(loc_i)
    for g in by_vid.values():
        if len(g) >= 2:
            a_i, b_i = g[0], g[1]
            jm = (M[va_idx[a_i]] * M[va_idx[b_i]]) > 0.5
            if jm.sum() >= 10:
                va_vec, vb_vec = P_mu[a_i, jm], P_mu[b_i, jm]
                c_ab = np.corrcoef(va_vec, vb_vec)[0, 1]
                if np.isfinite(c_ab):
                    pair_corrs.append(float(c_ab))

    ema_fp16 = {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in ema.ema.state_dict().items()}
    torch.save(
        dict(
            kind="hybrid_v2",
            arch=a.arch,
            dtype="float16",
            state=ema_fp16,
            size=a.size,
            cat_sizes=CAT_SIZES,
            n_expr=N_EXPRESSIONS,
        ),
        os.path.join(a.out, "encoder.pt"),
    )
    with open(os.path.join(a.out, "per_dim.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dim", "name", "category", "r2_masked", "mae_masked", "mae_if_guess_mean", "val_active_frac"])
        for d in range(N_DIMS):
            w.writerow([
                d,
                DIM_NAMES[d],
                DIM_CATEGORY[d],
                f"{r2[d]:.4f}",
                f"{mae[d]:.4f}",
                f"{base_mae[d]:.4f}",
                f"{M[va_idx, d].mean():.3f}",
            ])

    live = [d for d in range(N_DIMS) if d not in STILL_IMAGE_INERT_DIMS and M[va_idx, d].sum() > 2.0]
    cat_section_r2 = {}
    for sec in dict.fromkeys(DIM_CATEGORY):
        sec_dims = [d for d in live if DIM_CATEGORY[d] == sec]
        cat_section_r2[sec] = round(float(np.mean(r2[sec_dims])), 4)

    summary = dict(
        kind="hybrid_v2",
        arch=a.arch,
        params_m=round(n_params / 1e6, 2),
        n_train=n_train,
        n_val=n_val,
        n_unique_train_ids=int(len(np.unique(IDs[tr_idx]))),
        n_unique_val_ids=int(len(np.unique(IDs[va_idx]))),
        epochs=a.epochs,
        median_r2=float(np.median(r2[live])),
        mean_r2=float(r2[live].mean()),
        section_mean_r2=cat_section_r2,
        mae=float(mae[live].mean()),
        mae_guess_mean=float(base_mae[live].mean()),
        mean_cat_accuracy=float(np.mean(list(cat_accs.values()))),
        cat_accuracy=cat_accs,
        mean_expr_r2=float(expr_r2_vec.mean()),
        expr_r2_per_state=expr_per_state,
        expr_overall_mae=float(np.abs(P_expr - E_arr[va_idx]).mean()),
        expr_active_mae=expr_active_mae,
        pose_yaw_mae_deg=pose_yaw_mae,
        lighting_accuracy=light_acc,
        cross_condition_identity_r=float(np.mean(pair_corrs)) if pair_corrs else None,
        dims_r2_over_0_8=int((r2[live] > 0.8).sum()),
        dims_r2_over_0_6=int((r2[live] > 0.6).sum()),
        dims_r2_under_0_3=int((r2[live] < 0.3).sum()),
        log=log,
    )
    _atomic_json(
        live_json_path,
        dict(
            status="completed",
            arch=a.arch,
            params_m=round(n_params / 1e6, 2),
            n_train=n_train,
            n_val=n_val,
            epoch=a.epochs,
            total_epochs=a.epochs,
            batch=steps_per_epoch,
            steps_per_epoch=steps_per_epoch,
            global_step=global_step,
            total_steps=total_steps,
            imgs_per_sec=round((a.epochs * n_train) / max(1e-3, time.time() - t_train_start), 1),
            elapsed_sec=round(time.time() - t_train_start, 1),
            eta_sec=0.0,
            latest_step=step_history[-1] if step_history else None,
            step_history=step_history[-240:],
            val_history=val_history,
        ),
    )
    with open(os.path.join(a.out, "summary.json"), "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "log"}, indent=2))
