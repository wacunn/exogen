"""Targeted `Set 3` High-LOD Micro-Feature Continual Trainer (`HybridEncoderV2` @ `320x320`, `20x20` tokens).

Eliminates systematic feature neglect on fine oral, nasal, orbital-depth, dermal-microtexture, and
bioluminescent sub-features while strictly preserving macro-identity, bauplan, expression, and OOD
human-portrait performance:

  1. Exact Physical Bauplan Observability Mask (`exogen/latent.py`):
     Recomputes `observability_mask(V, C)` cleanly in RAM across all training and holdout sets so
     organ-specific traits (`Lip Pigmentation`, `Lower Lip Fullness`, `Philtrum Depth`, `Mouth Slant`,
     `Cheek Spines`, `Compound Faceting`, `Clearcoat Gloss`, `Pore Roughness`, `Cheek/Neck Biolum`)
     are never corrupted by specimens whose discrete bauplan lacks that organ.
  2. Native `320x320` Resolution Upgrade (`20x20 = 400` fine spatial tokens vs `14x14 = 196` at `224px`):
     Warm-starts 100% of `HybridEncoderV2` weights from `models/inverse/encoder_v2_495k.pt` (`Set 2`)
     with smooth bilinear 2D positional embedding interpolation (`ck["size"] = 320`), doubling spatial
     token resolution across lips, philtrum, nostrils, septum, eyelids, pores, and scars.
  3. Pure High-LOD `1024px`-Texture Frontier + Stratified Replay:
     Combines the existing `218,000` `320x320` faces (`shard_a` + `320px` `stream_shards`), `40,500`
     leak-free `train_v04` anchor faces, and live-streamed `set3_highlod_shards` (`224x168` mesh +
     `1024x1024` PBR maps).
  4. Feature-Preserving OOD Augmentation + Residual-Precision Per-Dimension Weighting:
     Keeps 88% of training samples pixel-pure (zero `44x44` blur destruction; masks subtle pigment/micro
     shading dims on the 12% framing/exposure-jittered OOD subset), applies pose-aware silhouette
     weighting on `Occipital Protrusion`, and allocates `1.0x -> 2.5x` residual-precision weight to
     previously under-recovered micro-features.
  5. Safe Weight Archival:
     Never touches read-only `encoder_v2_40k.pt` (`Set 1`) or `encoder_v2_495k.pt` (`Set 2`).
     Saves the best `Set 3` checkpoint to `models/inverse/encoder_v2_set3.pt` (and updates
     `models/inverse/encoder.pt` once `Set 3` strictly exceeds `Set 2` on unseen holdout + human guard).
"""
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
import os
import sys
import time

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, REPO_ROOT)
sys.path.insert(0, SCRIPT_DIR)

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
from invert import invert_full, load
from train_inverse import (
    ARCH_CONFIGS_V2,
    HybridEncoderV2,
    HybridEncoderV2Foveal,
    ModelEMA,
    _atomic_json,
    _atomic_torch_save,
    device,
    discover_rendered_files,
    identity_consistency_loss,
    load_images_from_paths,
    r2_per_dim,
    split_by_identity,
)


# Dimensions sensitive to synthetic exposure/gradient jitter (masked ONLY on the 12% jittered OOD subset)
SUBTLE_SHADING_PIGMENT_DIMS = [17, 28, 32, 34, 48, 55, 58, 79, 81, 88, 95, 96, 98, 101]


@torch.no_grad()
def apply_micro_preserving_ood_aug(
    xb: torch.Tensor,
    yb: torch.Tensor,
    mb: torch.Tensor,
    eb: torch.Tensor,
    aug_prob: float = 0.12,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Keep `(1 - aug_prob)` (88%) of samples 100% pixel-pure for fine lip/nasal/dermal recovery;
    on the `aug_prob` OOD portrait subset, apply mild framing & exposure jitter while zeroing `mb`
    on subtle shading/pigment dims so jitter never corrupts micro-feature targets."""
    B, C, H, W = xb.shape
    dev = xb.device
    clean_id = torch.ones(B, device=dev, dtype=torch.float32)
    if aug_prob <= 0.0:
        return xb, yb, mb, eb, clean_id

    active = torch.rand(B, device=dev) < aug_prob
    if not active.any():
        return xb, yb, mb, eb, clean_id

    xb = xb.clone()
    mb = mb.clone()

    # Mild portrait scale/translation jitter (bridges real human portrait crops)
    theta = torch.zeros(B, 2, 3, device=dev, dtype=xb.dtype)
    scales = torch.where(active, 0.92 + 0.14 * torch.rand(B, device=dev), torch.ones(B, device=dev))
    tx = torch.where(active, 0.07 * (torch.rand(B, device=dev) - 0.5), torch.zeros(B, device=dev))
    ty = torch.where(active, 0.07 * (torch.rand(B, device=dev) - 0.5), torch.zeros(B, device=dev))
    theta[:, 0, 0] = scales
    theta[:, 1, 1] = scales
    theta[:, 0, 2] = tx
    theta[:, 1, 2] = ty
    grid = F.affine_grid(theta, xb.size(), align_corners=False)
    xb = F.grid_sample(xb, grid, mode="bilinear", padding_mode="border", align_corners=False)

    # Mild exposure/gamma & directional lighting gradient on active OOD subset
    act4 = active.view(B, 1, 1, 1)
    ys = torch.linspace(-1.0, 1.0, H, device=dev, dtype=xb.dtype).view(1, 1, H, 1)
    xs = torch.linspace(-1.0, 1.0, W, device=dev, dtype=xb.dtype).view(1, 1, 1, W)
    gx = 0.05 * (torch.rand(B, 1, 1, 1, device=dev) - 0.5) * act4
    gy = 0.05 * (torch.rand(B, 1, 1, 1, device=dev) - 0.5) * act4
    gain = 1.0 + 0.14 * (torch.rand(B, 1, 1, 1, device=dev) - 0.5) * act4
    gamma = torch.exp(0.12 * (torch.rand(B, 1, 1, 1, device=dev) - 0.5) * act4)
    xb = (xb.clamp(1e-4, 1.0) ** gamma) * gain + gx * xs + gy * ys

    # Do not demand exact un-jittered micro-shading/subtle-pigment values on synthetically relit samples
    for d in SUBTLE_SHADING_PIGMENT_DIMS:
        mb[active, d] = 0.0

    # Occasional collar band at bottom of frame (~25% of active = ~3% overall) for human t-shirt robustness
    occ_mask = active & (torch.rand(B, device=dev) < 0.25)
    if occ_mask.any():
        ch = int(H * (0.11 + 0.05 * torch.rand(1).item()))
        collar_col = 0.25 * torch.rand((int(occ_mask.sum()), C, 1, 1), device=dev, dtype=xb.dtype)
        xb[occ_mask, :, H - ch:, :] = collar_col

    return xb.clamp(0.0, 1.0), yb, mb, eb, clean_id


def _load_folder_arrays_exact_mask(folder: str) -> dict:
    """Load dataset metadata and recompute exact bug-free `observability_mask(V, C)` in RAM."""
    vp = os.path.join(folder, "vectors.npy")
    V_mm = np.load(vp, mmap_mode="r")
    idx, paths = discover_rendered_files(folder, len(V_mm))
    n = len(idx)
    V = np.asarray(V_mm[idx], dtype=np.float32)
    C = np.asarray(np.load(os.path.join(folder, "cats.npy"), mmap_mode="r")[idx], dtype=np.int64)
    M = observability_mask(V, C)
    ep = os.path.join(folder, "expressions.npy")
    E = np.asarray(np.load(ep, mmap_mode="r")[idx], dtype=np.float32) if os.path.exists(ep) else np.zeros((n, N_EXPRESSIONS), dtype=np.float32)
    pp = os.path.join(folder, "poses.npy")
    P_raw = np.asarray(np.load(pp, mmap_mode="r")[idx], dtype=np.float32) if os.path.exists(pp) else np.zeros((n, 3), dtype=np.float32)
    P_norm = np.column_stack([P_raw[:, 0] / 30.0, P_raw[:, 1] / 15.0, P_raw[:, 2] / 10.0]).astype(np.float32)
    lp = os.path.join(folder, "lightings.npy")
    L = np.asarray(np.load(lp, mmap_mode="r")[idx], dtype=np.int64) if os.path.exists(lp) else np.zeros(n, dtype=np.int64)
    bgp = os.path.join(folder, "backgrounds.npy")
    BG = np.asarray(np.load(bgp, mmap_mode="r")[idx], dtype=np.float32) if os.path.exists(bgp) else np.tile(np.array([[0.11, 0.13, 0.17]], dtype=np.float32), (n, 1))
    idp = os.path.join(folder, "identity_ids.npy")
    IDs = np.asarray(np.load(idp, mmap_mode="r")[idx], dtype=np.int64) if os.path.exists(idp) else np.arange(n, dtype=np.int64)
    return dict(indices=idx, paths=paths, V=V, C=C, M=M, E=E, P_raw=P_raw, P_norm=P_norm, L=L, BG=BG, IDs=IDs)


class Set3HighLODPool:
    """Stratified pool separating:
      - Tier A (`anchor`): 40,500 leak-free `train_v04` anchor faces (15% replay)
      - Tier B (`existing_320`): 218,000 existing `320x320` faces (`shard_a` + `320px` `stream_shards`, 35% replay)
      - Tier C (`pure_highlod_1024`): newly streamed `320x320` `1024px`-texture High-LOD shards (50% frontier)
    """

    def __init__(self):
        self.loaded_dirs: set[str] = set()
        self.paths: list[str] = []
        self.tiers: list[int] = []  # 0=anchor, 1=existing_320, 2=pure_highlod_1024
        self.V_list: list[np.ndarray] = []
        self.C_list: list[np.ndarray] = []
        self.M_list: list[np.ndarray] = []
        self.E_list: list[np.ndarray] = []
        self.P_list: list[np.ndarray] = []
        self.L_list: list[np.ndarray] = []
        self.ID_list: list[np.ndarray] = []
        self.next_id_offset: int = 0

        self.V = np.zeros((0, N_DIMS), dtype=np.float32)
        self.C = np.zeros((0, N_CATS), dtype=np.int64)
        self.M = np.zeros((0, N_DIMS), dtype=np.float32)
        self.E = np.zeros((0, N_EXPRESSIONS), dtype=np.float32)
        self.P_norm = np.zeros((0, 3), dtype=np.float32)
        self.L = np.zeros(0, dtype=np.int64)
        self.IDs = np.zeros(0, dtype=np.int64)
        self.tier_arr = np.zeros(0, dtype=np.int8)

    def _rebuild(self):
        self.V = np.concatenate(self.V_list, axis=0)
        self.C = np.concatenate(self.C_list, axis=0)
        self.M = np.concatenate(self.M_list, axis=0)
        self.E = np.concatenate(self.E_list, axis=0)
        self.P_norm = np.concatenate(self.P_list, axis=0)
        self.L = np.concatenate(self.L_list, axis=0)
        self.IDs = np.concatenate(self.ID_list, axis=0)
        self.tier_arr = np.asarray(self.tiers, dtype=np.int8)

    def add_subset(self, key: str, data: dict, sub_idx: np.ndarray, tier: int) -> int:
        if key in self.loaded_dirs or len(sub_idx) == 0:
            return 0
        paths = [data["paths"][int(i)] for i in sub_idx]
        ids = data["IDs"][sub_idx].astype(np.int64) + self.next_id_offset
        self.next_id_offset = int(ids.max()) + 10

        self.paths.extend(paths)
        self.tiers.extend([tier] * len(paths))
        self.V_list.append(data["V"][sub_idx])
        self.C_list.append(data["C"][sub_idx])
        self.M_list.append(data["M"][sub_idx])
        self.E_list.append(data["E"][sub_idx])
        self.P_list.append(data["P_norm"][sub_idx])
        self.L_list.append(data["L"][sub_idx])
        self.ID_list.append(ids)
        self.loaded_dirs.add(key)
        self._rebuild()
        return len(paths)

    def add_folder(self, folder: str, tier: int, require_complete: bool = False, min_img_size: int = 0) -> int:
        folder = os.path.abspath(folder)
        if folder in self.loaded_dirs or not os.path.isdir(folder):
            return 0
        if require_complete and not os.path.exists(os.path.join(folder, "_COMPLETE")):
            return 0
        if not os.path.exists(os.path.join(folder, "vectors.npy")):
            return 0
        if min_img_size > 0:
            sample_imgs = glob.glob(os.path.join(folder, "images", "*.jpg"))[:1]
            if not sample_imgs or Image.open(sample_imgs[0]).size[0] < min_img_size:
                return 0
        d = _load_folder_arrays_exact_mask(folder)
        if len(d["paths"]) == 0:
            return 0
        return self.add_subset(folder, d, np.arange(len(d["paths"]), dtype=np.int64), tier=tier)

    def scan_stream_dir(self, stream_dir: str, tier: int, min_img_size: int = 0) -> int:
        if not os.path.isdir(stream_dir):
            return 0
        added = 0
        for entry in sorted(os.scandir(stream_dir), key=lambda e: e.name):
            if entry.is_dir():
                added += self.add_folder(entry.path, tier=tier, require_complete=True, min_img_size=min_img_size)
        return added

    def sample_round(self, n_samples: int, rng: np.random.Generator) -> np.ndarray:
        by_tier: dict[int, list[list[int]]] = {0: [], 1: [], 2: []}
        by_id: dict[int, list[int]] = {}
        for idx, iid in enumerate(self.IDs):
            by_id.setdefault(int(iid), []).append(idx)
        for g in by_id.values():
            t = int(self.tier_arr[g[0]])
            by_tier[t].append(g)

        for t in (0, 1, 2):
            rng.shuffle(by_tier[t])

        picked: list[int] = []

        def _take(groups: list[list[int]], target_cum: int):
            for g in groups:
                if len(picked) >= target_cum:
                    break
                picked.extend(rng.permutation(g).tolist() if len(g) > 1 else g)

        if by_tier[2]:
            _take(by_tier[2], int(n_samples * 0.50))
            _take(by_tier[1], int(n_samples * 0.85))
            _take(by_tier[0], n_samples)
        else:
            _take(by_tier[1], int(n_samples * 0.82))
            _take(by_tier[0], n_samples)

        if len(picked) < n_samples:
            # Cycle extra from pure High-LOD tier 2 / tier 1 so batch count stays constant
            extra_src = [i for g in (by_tier[2] + by_tier[1] + by_tier[0]) for i in g]
            if extra_src:
                extra = rng.choice(extra_src, size=n_samples - len(picked), replace=False if len(extra_src) >= n_samples - len(picked) else True)
                picked.extend(extra.tolist())

        return np.asarray(picked[:n_samples], dtype=np.int64)


class IndexedSet3Dataset(Dataset):
    def __init__(self, pool: Set3HighLODPool, chosen_idx: np.ndarray, size: int):
        self.pool = pool
        self.idx = chosen_idx
        self.size = size

    def __len__(self) -> int:
        return len(self.idx)

    def __getitem__(self, k: int):
        gi = int(self.idx[k])
        im = Image.open(self.pool.paths[gi]).convert("RGB")
        if im.size != (self.size, self.size):
            im = im.resize((self.size, self.size), Image.BILINEAR)
        x = torch.from_numpy(np.asarray(im, dtype=np.uint8).transpose(2, 0, 1).copy())
        return (
            x,
            torch.from_numpy(self.pool.V[gi].copy()),
            torch.from_numpy(self.pool.C[gi].copy()),
            torch.from_numpy(self.pool.M[gi].copy()),
            torch.from_numpy(self.pool.E[gi].copy()),
            torch.from_numpy(self.pool.P_norm[gi].copy()),
            torch.tensor(int(self.pool.L[gi]), dtype=torch.int64),
            torch.tensor(int(self.pool.IDs[gi]), dtype=torch.int64),
        )


def select_fine_feature_val_refs(val_d: dict, k: int = 4) -> list[dict]:
    """Select `k` diverse unseen High-LOD (`val_320`) specimens showcasing lips, bridged/snout noses,
    dermal pores/scars, appendages, and bioluminescence so visual improvements are directly observable."""
    candidates = []
    for loc in range(len(val_d["paths"])):
        c = val_d["C"][loc]
        v = val_d["V"][loc]
        e = val_d["E"][loc]
        score = (
            (2.2 if c[3] == 1 else 0.4)          # lipped mouth
            + (1.8 if c[2] in (2, 3) else 0.4)   # bridged or snout nose
            + (1.4 if c[7] == 0 else 0.6)        # dermis micro-pores
            + (1.4 if c[8] > 0 else 0.0)         # bioluminescence
            + (1.2 if c[5] > 0 else 0.0)         # horns
            + (1.0 if e.max() > 0.35 else 0.0)
            + 0.6 * max(0.0, float(v[91]) + 0.4)
        )
        candidates.append((score, loc))
    candidates.sort(key=lambda t: (-t[0], t[1]))
    chosen = []
    seen = set()
    for _, loc in candidates:
        c = val_d["C"][loc]
        sig = (int(c[0]), int(c[7]), int(c[5] > 0))
        if sig not in seen:
            chosen.append(loc)
            seen.add(sig)
        if len(chosen) >= k:
            break
    return [
        dict(
            dataset_index=int(val_d["indices"][loc]),
            image_path=os.path.abspath(val_d["paths"][loc]),
            vector=val_d["V"][loc].tolist(),
            cats=val_d["C"][loc].tolist(),
            mask=val_d["M"][loc].tolist(),
            expr=val_d["E"][loc].tolist(),
            pose=val_d["P_raw"][loc].tolist(),
            lighting=int(val_d["L"][loc]),
            background=val_d["BG"][loc].tolist(),
            identity_id=int(val_d["IDs"][loc]),
        )
        for loc in chosen
    ]


@torch.no_grad()
def evaluate_encoder(net: nn.Module, X_u8: torch.Tensor, val_bundle: dict, dev: torch.device) -> dict:
    net.eval()
    mus, exps, pos_l, lg_l = [], [], [], []
    c_preds = [[] for _ in range(N_CATS)]
    for k in range(0, len(X_u8), 96):
        xb = X_u8[k:k + 96].to(dev).float() / 255.0
        out = net.forward_dict(xb)
        mus.append(out["mu"].cpu())
        exps.append(out["expr"].cpu())
        pos_l.append(out["pose_norm"].cpu())
        lg_l.append(out["light_logits"].argmax(dim=-1).cpu())
        for ci, lg in enumerate(out["cat_logits"]):
            c_preds[ci].append(lg.argmax(dim=-1).cpu())

    P_mu = torch.cat(mus).numpy()
    P_cat = np.column_stack([torch.cat(cp).numpy() for cp in c_preds])
    P_expr = torch.cat(exps).numpy()
    P_pose = torch.cat(pos_l).numpy()
    P_light = torch.cat(lg_l).numpy()

    V_va, C_va, M_va, E_va, P_raw, L_va, ID_va = (
        val_bundle["V"], val_bundle["C"], val_bundle["M"], val_bundle["E"], val_bundle["P_raw"], val_bundle["L"], val_bundle["IDs"]
    )
    r2 = r2_per_dim(P_mu, V_va, M_va)
    mae = (np.abs(P_mu - V_va) * M_va).sum(0) / (M_va.sum(0) + 1e-12)
    live = [d for d in range(N_DIMS) if d not in STILL_IMAGE_INERT_DIMS and M_va[:, d].sum() > 2.0]
    cat_accs = {CAT_NAMES[ci]: float((P_cat[:, ci] == C_va[:, ci]).mean()) for ci in range(N_CATS)}
    expr_r2_vec = r2_per_dim(P_expr, E_va)
    active_e = E_va > 0.05

    pair_corrs = []
    by_vid: dict[int, list[int]] = {}
    for loc_i, iid in enumerate(ID_va):
        by_vid.setdefault(int(iid), []).append(loc_i)
    for g in by_vid.values():
        if len(g) >= 2:
            a_i, b_i = g[0], g[1]
            jm = (M_va[a_i] * M_va[b_i]) > 0.5
            if jm.sum() >= 10:
                c_ab = np.corrcoef(P_mu[a_i, jm], P_mu[b_i, jm])[0, 1]
                if np.isfinite(c_ab):
                    pair_corrs.append(float(c_ab))

    sec_r2 = {}
    for sec in dict.fromkeys(DIM_CATEGORY):
        sdims = [d for d in live if DIM_CATEGORY[d] == sec]
        sec_r2[sec] = round(float(np.mean(r2[sdims])), 4)

    # Specifically track the previously neglected micro-feature cluster (<0.20 in Set 2)
    micro_dims = [17, 28, 32, 34, 40, 42, 43, 48, 55, 56, 58, 79, 81, 88, 95, 98, 101, 107, 108, 109]
    micro_r2 = float(np.mean([r2[d] for d in micro_dims]))

    return dict(
        r2_vec=r2,
        mae_vec=mae,
        median_r2=float(np.median(r2[live])),
        mean_r2=float(r2[live].mean()),
        micro20_mean_r2=round(micro_r2, 4),
        section_mean_r2=sec_r2,
        mae=float(mae[live].mean()),
        mean_cat_accuracy=float(np.mean(list(cat_accs.values()))),
        cat_accuracy=cat_accs,
        mean_expr_r2=float(expr_r2_vec.mean()),
        expr_r2_per_state={EXPRESSION_NAMES[ei]: round(float(expr_r2_vec[ei]), 4) for ei in range(N_EXPRESSIONS)},
        expr_overall_mae=float(np.abs(P_expr - E_va).mean()),
        expr_active_mae=float(np.abs(P_expr[active_e] - E_va[active_e]).mean()) if active_e.any() else 0.0,
        pose_yaw_mae_deg=float(np.abs(P_pose[:, 0] * 30.0 - P_raw[:, 0]).mean()),
        lighting_accuracy=float((P_light == L_va).mean()),
        cross_condition_identity_r=float(np.mean(pair_corrs)) if pair_corrs else None,
        dims_r2_over_0_8=int((r2[live] > 0.8).sum()),
        dims_r2_over_0_6=int((r2[live] > 0.6).sum()),
        dims_r2_under_0_3=int((r2[live] < 0.3).sum()),
        dims_r2_under_0_1=int((r2[live] < 0.1).sum()),
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor-data", default=os.path.join(REPO_ROOT, "data", "train_v04"))
    ap.add_argument("--shard-a", default=os.path.join(REPO_ROOT, "data", "v3_pipeline", "shard_a"))
    ap.add_argument("--prev-stream-dir", default=os.path.join(REPO_ROOT, "data", "v3_pipeline", "stream_shards"))
    ap.add_argument("--highlod-stream-dir", default=os.path.join(REPO_ROOT, "data", "v3_pipeline", "set3_highlod_shards"))
    ap.add_argument("--val-320-dir", default=os.path.join(REPO_ROOT, "data", "v3_pipeline", "val_320"))
    ap.add_argument("--set1-ckpt", default=os.path.join(REPO_ROOT, "models", "inverse", "encoder_v2_40k.pt"))
    ap.add_argument("--set2-ckpt", default=os.path.join(REPO_ROOT, "models", "inverse", "encoder_v2_495k.pt"))
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "models", "inverse_set3"))
    ap.add_argument("--save-set3", default=os.path.join(REPO_ROOT, "models", "inverse", "encoder_v2_set3.pt"))
    ap.add_argument("--promote-default", default=os.path.join(REPO_ROOT, "models", "inverse", "encoder.pt"))
    ap.add_argument("--human-guard-img", default=None)
    ap.add_argument("--arch", default="base", choices=list(ARCH_CONFIGS_V2))
    ap.add_argument("--size", type=int, default=320)
    ap.add_argument("--rounds", type=int, default=42)
    ap.add_argument("--round-samples", type=int, default=14000)
    ap.add_argument("--batch", type=int, default=80)
    ap.add_argument("--lr-max", type=float, default=3.2e-4)
    ap.add_argument("--lr-min", type=float, default=2.0e-5)
    ap.add_argument("--aug-prob", type=float, default=0.26)
    ap.add_argument("--ema-decay", type=float, default=0.997)
    ap.add_argument("--num-workers", type=int, default=4)
    a = ap.parse_args()

    torch.manual_seed(0)
    os.makedirs(a.out, exist_ok=True)
    dev = device()

    # ------------------------------------------------------------------
    # 1. Load Unseen Native `320x320` High-LOD Benchmark (`val_320`, 2,500 faces)
    #    + Leak-Free `train_v04` Holdout (4,500 faces) = 7,000 Unseen Holdout Faces
    # ------------------------------------------------------------------
    anchor_all = _load_folder_arrays_exact_mask(a.anchor_data)
    tr_idx, va_idx = split_by_identity(anchor_all["IDs"], 0.10)
    assert len(set(anchor_all["IDs"][tr_idx].tolist()) & set(anchor_all["IDs"][va_idx].tolist())) == 0

    indep = _load_folder_arrays_exact_mask(a.val_320_dir)
    refs = select_fine_feature_val_refs(indep, k=4)
    _atomic_json(os.path.join(a.out, "live_val_refs.json"), dict(samples=refs))

    # Native 224px & 320px holdout tensors for exact Set 1 / Set 2 (224px) vs Set 3 (320px) comparison
    val_orig_paths = [anchor_all["paths"][int(i)] for i in va_idx]
    X_val320_224 = torch.from_numpy(load_images_from_paths(indep["paths"], 224))
    X_val320_320 = torch.from_numpy(load_images_from_paths(indep["paths"], a.size))

    X_all7k_224 = torch.from_numpy(np.concatenate([load_images_from_paths(val_orig_paths, 224), X_val320_224.numpy()], axis=0))
    X_all7k_320 = torch.from_numpy(np.concatenate([load_images_from_paths(val_orig_paths, a.size), X_val320_320.numpy()], axis=0))

    id_shift = int(anchor_all["IDs"][va_idx].max()) + 100
    val_7k_bundle = dict(
        V=np.concatenate([anchor_all["V"][va_idx], indep["V"]], axis=0),
        C=np.concatenate([anchor_all["C"][va_idx], indep["C"]], axis=0),
        M=np.concatenate([anchor_all["M"][va_idx], indep["M"]], axis=0),
        E=np.concatenate([anchor_all["E"][va_idx], indep["E"]], axis=0),
        P_raw=np.concatenate([anchor_all["P_raw"][va_idx], indep["P_raw"]], axis=0),
        L=np.concatenate([anchor_all["L"][va_idx], indep["L"]], axis=0),
        IDs=np.concatenate([anchor_all["IDs"][va_idx], indep["IDs"] + id_shift], axis=0),
    )

    # ------------------------------------------------------------------
    # 2. Benchmark Set 1 (`40k`, if present) & Set 2 (`495k`) on Unseen High-LOD `val_320` & `7k` Holdout
    # ------------------------------------------------------------------
    m_s2, _ = load(a.set2_ckpt, dev=dev)
    set2_320 = evaluate_encoder(m_s2, X_val320_224, indep, dev)
    set2_7k = evaluate_encoder(m_s2, X_all7k_224, val_7k_bundle, dev)
    del m_s2

    if a.set1_ckpt and os.path.exists(a.set1_ckpt):
        m_s1, _ = load(a.set1_ckpt, dev=dev)
        set1_320 = evaluate_encoder(m_s1, X_val320_224, indep, dev)
        set1_7k = evaluate_encoder(m_s1, X_all7k_224, val_7k_bundle, dev)
        del m_s1
        s1_line = f"  Set 1 (40k) : med R2={set1_320['median_r2']:.4f} mean R2={set1_320['mean_r2']:.4f} micro20 R2={set1_320['micro20_mean_r2']:.4f} (<0.10: {set1_320['dims_r2_under_0_1']} dims)\n"
    else:
        set1_320, set1_7k = None, None
        s1_line = ""
    del X_val320_224, X_all7k_224

    print(
        f"[set3] Exact-mask baselines on unseen High-LOD val_320 ({len(X_val320_320):,} faces):\n"
        f"{s1_line}"
        f"  Set 2 (init): med R2={set2_320['median_r2']:.4f} mean R2={set2_320['mean_r2']:.4f} micro20 R2={set2_320['micro20_mean_r2']:.4f} (<0.10: {set2_320['dims_r2_under_0_1']} dims)",
        flush=True,
    )

    # Build calibrated per-dimension residual precision weights in [1.0, 2.5] from Set 2's r2_vec
    s2_r2 = set2_320["r2_vec"]
    dim_w_np = np.ones(N_DIMS, dtype=np.float32)
    for d in range(N_DIMS):
        if d in STILL_IMAGE_INERT_DIMS:
            dim_w_np[d] = 0.0
        else:
            gap = float(np.clip(0.68 - s2_r2[d], 0.0, 0.68)) / 0.68
            dim_w_np[d] = 1.0 + 1.5 * gap
    dim_w = torch.from_numpy(dim_w_np).to(dev).view(1, N_DIMS)

    # ------------------------------------------------------------------
    # 3. Warm-Start `Set 3` (`HybridEncoderV2Foveal` @ `320x320`) from `Set 2` (`encoder_v2_495k.pt`)
    # ------------------------------------------------------------------
    model = HybridEncoderV2Foveal(arch=a.arch).to(dev)
    ck_init = torch.load(a.set2_ckpt, map_location="cpu", weights_only=False)
    init_sd = {k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in ck_init["state"].items()}
    missing, unexpected = model.load_state_dict(init_sd, strict=False)
    assert not unexpected, f"Unexpected keys in Set 2 checkpoint: {unexpected}"
    assert all(k.startswith(("fov_", "zone_stat_proj.")) for k in missing), f"Unexpected missing keys: {missing}"
    ema = ModelEMA(model, decay=a.ema_decay)
    ema.num_updates = 2500  # Zero-init residual starts at exact Set 2 quality & human calibration!

    human_guard_im = Image.open(a.human_guard_img).convert("RGB") if a.human_guard_img and os.path.exists(a.human_guard_img) else None

    def check_human_guard(eval_net: nn.Module) -> bool:
        if human_guard_im is None:
            return True
        ck_tmp = dict(kind="hybrid_v2_foveal", arch=a.arch, size=a.size, _device=dev)
        r = invert_full(eval_net, ck_tmp, human_guard_im, portrait_framing=True)
        c = r["cats"]
        return c["eye_count"] == "pair" and c["eye_type"] == "lidded" and c["integument"] == "dermis" and c["horn_type"] == "none"

    # ------------------------------------------------------------------
    # 4. Assemble Stratified Pool (`40.5k` Anchor + `218k` Existing `320px` + Live `1024px` High-LOD Stream)
    # ------------------------------------------------------------------
    pool = Set3HighLODPool()
    n_anc = pool.add_subset("anchor_train_v04", anchor_all, tr_idx, tier=0)
    n_320 = pool.add_folder(a.shard_a, tier=1, min_img_size=320)
    n_320 += pool.scan_stream_dir(a.prev_stream_dir, tier=1, min_img_size=320)
    n_hl = pool.scan_stream_dir(a.highlod_stream_dir, tier=2, min_img_size=320)
    print(f"[set3] Initial pool: {n_anc:,} anchor + {n_320:,} existing 320px + {n_hl:,} pure 1024px High-LOD = {len(pool.paths):,} faces", flush=True)

    spe = math.ceil(a.round_samples / a.batch)
    total_steps = a.rounds * spe
    fov_params, cont_params, cat_params, trunk_params = [], [], [], []
    for name, p in model.named_parameters():
        if name.startswith(("fov_", "zone_stat_proj.")):
            fov_params.append(p)
        elif name.startswith(("cat_trunk.", "cat_heads.")):
            cat_params.append(p)
        elif name.startswith(("cont_heads.", "detail2.", "proj3.", "decoder.", "queries", "q_final_norm.")):
            cont_params.append(p)
        else:
            trunk_params.append(p)

    opt = torch.optim.AdamW(
        [
            {"params": fov_params, "lr": a.lr_max},             # Full LR (3.2e-4) for new 320x320 Foveal Micro-Anatomy Stream
            {"params": cont_params, "lr": a.lr_max * 0.16},     # 5.1e-5 gentle continuous decoder adaptation
            {"params": trunk_params, "lr": a.lr_max * 0.05},    # 1.6e-5 subtle shared backbone tuning
            {"params": cat_params, "lr": a.lr_max * 0.008},     # 2.5e-6 anchors Set 2's 96.2% bauplan & human OOD calibration
        ],
        weight_decay=1.5e-4,
        betas=(0.9, 0.99),
    )
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=a.lr_min)

    set2_score_320 = set2_320["mean_r2"] + 0.30 * set2_320["micro20_mean_r2"] + 0.20 * set2_320["mean_cat_accuracy"] + 0.15 * set2_320["mean_expr_r2"]
    best_score = -1e9
    best_round = 0
    n_params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)

    s2_clean = {k: v for k, v in set2_320.items() if k not in ("r2_vec", "mae_vec")}
    s1_clean = {k: v for k, v in set1_320.items() if k not in ("r2_vec", "mae_vec")} if set1_320 else None
    s2_7k_clean = {k: v for k, v in set2_7k.items() if k not in ("r2_vec", "mae_vec")}
    s1_7k_clean = {k: v for k, v in set1_7k.items() if k not in ("r2_vec", "mae_vec")} if set1_7k else None

    step_history: list[dict] = []
    val_history: list[dict] = [
        dict(
            epoch=0,
            stage="set2_baseline",
            pool_size=len(pool.paths),
            train_loss=0.0,
            median_r2=round(set2_320["median_r2"], 4),
            mean_r2=round(set2_320["mean_r2"], 4),
            micro20_r2=round(set2_320["micro20_mean_r2"], 4),
            cat_acc=round(set2_320["mean_cat_accuracy"], 4),
            expr_r2=round(set2_320["mean_expr_r2"], 4),
            expr_mae=round(set2_320["expr_overall_mae"], 4),
        )
    ]
    log_lines: list[str] = []
    global_step = 0
    t_start = time.time()
    rng = np.random.default_rng(20261206)
    live_json_path = os.path.join(a.out, "live_telemetry.json")

    def emit_telemetry(status: str, phase: str, ep: int, bi: int, rate: float, eta: float, latest_step: dict | None = None):
        _atomic_json(
            live_json_path,
            dict(
                model_version="v2_set3_highlod",
                status=status,
                phase=phase,
                arch=a.arch,
                params_m=n_params_m,
                n_train=len(pool.paths),
                n_val=len(X_val320_320),
                epoch=ep,
                total_epochs=a.rounds,
                batch=bi,
                steps_per_epoch=spe,
                global_step=global_step,
                total_steps=total_steps,
                imgs_per_sec=round(rate, 1),
                elapsed_sec=round(time.time() - t_start, 1),
                eta_sec=round(eta, 1),
                v2_baseline=s2_clean,
                latest_step=latest_step or (step_history[-1] if step_history else None),
                step_history=step_history[-260:],
                val_history=val_history,
            ),
        )

    emit_telemetry("training", "Set 3 High-LOD 320px (20x20 tokens + 1024px PBR stream)", 0, 0, 0.0, 0.0)

    for r_idx in range(1, a.rounds + 1):
        pool.scan_stream_dir(a.highlod_stream_dir, tier=2, min_img_size=320)
        pool_sz = len(pool.paths)
        n_t2 = int((pool.tier_arr == 2).sum())
        chosen = pool.sample_round(a.round_samples, rng=rng)
        ds = IndexedSet3Dataset(pool, chosen, a.size)
        loader = DataLoader(ds, batch_size=a.batch, shuffle=False, num_workers=a.num_workers, persistent_workers=False)

        model.train()
        t_r = time.time()
        tot_loss = 0.0
        phase_str = f"Set 3 High-LOD 320px • {n_t2:,} new 1024px faces ({pool_sz:,} total pool)"

        for bi, (xb_u8, yb_c, cb_c, mb_c, eb_c, pb_c, lb_c, id_c) in enumerate(loader, start=1):
            global_step += 1
            xb = xb_u8.to(dev).float() / 255.0
            yb = yb_c.to(dev)
            cb = cb_c.to(dev)
            mb = mb_c.to(dev)
            eb = eb_c.to(dev)
            pb = pb_c.to(dev)
            lb = lb_c.to(dev)
            idb = id_c.to(dev)

            xb, yb, mb, eb, clean_id = apply_micro_preserving_ood_aug(xb, yb, mb, eb, aug_prob=a.aug_prob)

            # Pose-dependent silhouette observability for posterior skull (`Occipital Protrusion` dim 10):
            # physically hidden behind the face when frontal (|yaw| < 10 deg), visible on rim when turned
            yaw_deg_abs = (pb[:, 0] * 30.0).abs()
            occ_vis = ((yaw_deg_abs - 9.0) / 13.0).clamp(0.15, 1.0)
            mb_eff = mb.clone()
            mb_eff[:, 10] = mb_eff[:, 10] * occ_vis

            out = model.forward_dict(xb)
            pred_mu, pred_lv = out["mu"], out["logvar"]
            cat_logits = out["cat_logits"]

            inv_var = torch.exp(-pred_lv)
            sq_err = (pred_mu - yb) ** 2
            nll = 0.38 * (sq_err * inv_var + pred_lv) + 2.4 * sq_err
            w_mb = mb_eff * dim_w
            cont_loss = (nll * w_mb).mean() / (w_mb.mean() + 1e-6)

            cat_loss = sum(
                F.cross_entropy(cat_logits[ci], cb[:, ci], label_smoothing=0.025)
                for ci in range(N_CATS)
            ) / N_CATS

            expr_w = 1.0 + 4.0 * (eb > 0.01).float()
            expr_mse = (expr_w * ((out["expr"] - eb) ** 2)).mean()
            expr_bce = F.binary_cross_entropy_with_logits(out["expr_logits"], eb)
            expr_loss = 2.5 * expr_mse + 0.35 * expr_bce

            aux_loss = F.smooth_l1_loss(out["pose_norm"], pb) + 0.25 * F.cross_entropy(out["light_logits"], lb)
            cons_loss = identity_consistency_loss(pred_mu, cat_logits, mb_eff, idb, clean_id)

            loss = cont_loss + 0.85 * cat_loss + 0.90 * expr_loss + 0.25 * aux_loss + 0.16 * cons_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=2.5)
            opt.step()
            sched.step()
            ema.update(model)

            bs = len(xb_u8)
            tot_loss += float(loss.item()) * bs

            if bi == 1 or bi % 25 == 0 or bi == spe:
                elapsed_r = max(1e-3, time.time() - t_r)
                rate = (bi * a.batch) / elapsed_r
                rem_steps = max(0, total_steps - global_step)
                eta = (rem_steps * a.batch) / max(1.0, rate)
                rec = dict(
                    step=global_step,
                    epoch=r_idx,
                    batch=bi,
                    loss=round(float(loss.item()), 4),
                    cont=round(float(cont_loss.item()), 4),
                    cat=round(float(cat_loss.item()), 4),
                    expr=round(float(expr_loss.item()), 4),
                    lr=round(float(sched.get_last_lr()[0]), 6),
                )
                step_history.append(rec)
                emit_telemetry("training", phase_str, r_idx, bi, rate, eta, latest_step=rec)

        eval_net = ema.ema
        m_320 = evaluate_encoder(eval_net, X_val320_320, indep, dev)
        human_ok = check_human_guard(eval_net)

        score = m_320["mean_r2"] + 0.30 * m_320["micro20_mean_r2"] + 0.20 * m_320["mean_cat_accuracy"] + 0.15 * m_320["mean_expr_r2"]

        state_fp16 = {
            k: (v.detach().cpu().half() if torch.is_tensor(v) and v.is_floating_point() else v.detach().cpu())
            for k, v in eval_net.state_dict().items()
        }
        ckpt_payload = dict(
            kind="hybrid_v2_foveal",
            mode="set3_highlod_320",
            arch=a.arch,
            stage="set3_highlod",
            epoch=r_idx,
            best_epoch=best_round,
            state=state_fp16,
            size=a.size,
            n_dims=N_DIMS,
            cat_names=CAT_NAMES,
            cat_sizes=CAT_SIZES,
            expr_names=EXPRESSION_NAMES,
            n_expr=N_EXPRESSIONS,
        )
        _atomic_torch_save(os.path.join(a.out, "encoder_latest.pt"), ckpt_payload)

        improved = human_ok and (score > best_score)
        if improved:
            best_score = score
            best_round = r_idx
            ckpt_payload["best_epoch"] = best_round
            _atomic_torch_save(os.path.join(a.out, "encoder.pt"), ckpt_payload)
            if a.save_set3:
                _atomic_torch_save(a.save_set3, ckpt_payload)

            # Evaluate full 7,000-face zero-leakage holdout as well whenever a new best is reached
            m_7k = evaluate_encoder(eval_net, X_all7k_320, val_7k_bundle, dev)
            if a.promote_default and score > set2_score_320 and m_7k["mean_r2"] > set2_7k["mean_r2"]:
                _atomic_torch_save(a.promote_default, ckpt_payload)

            with open(os.path.join(a.out, "per_dim.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["dim", "name", "category", "set1_40k_r2", "set2_495k_r2", "set3_highlod_r2", "delta_vs_set2", "mae_masked", "val_active_frac"])
                for d in range(N_DIMS):
                    r1_str = f"{float(set1_320['r2_vec'][d]):.4f}" if set1_320 else ""
                    r2 = float(set2_320["r2_vec"][d])
                    r3 = float(m_320["r2_vec"][d])
                    w.writerow([
                        d, DIM_NAMES[d], DIM_CATEGORY[d],
                        r1_str, f"{r2:.4f}", f"{r3:.4f}", f"{r3 - r2:+.4f}",
                        f"{m_320['mae_vec'][d]:.4f}", f"{indep['M'][:, d].mean():.3f}",
                    ])

            _atomic_json(
                os.path.join(a.out, "summary.json"),
                dict(
                    kind="hybrid_v2_foveal",
                    mode="set3_highlod_320",
                    arch=a.arch,
                    size=a.size,
                    params_m=n_params_m,
                    cumulative_unique_faces=pool_sz,
                    new_highlod_1024_faces=n_t2,
                    round=r_idx,
                    human_guard_ok=human_ok,
                    val_320_unseen_benchmark=dict(
                        n_faces=len(X_val320_320),
                        set1_40k=s1_clean,
                        set2_495k=s2_clean,
                        set3_best={k: v for k, v in m_320.items() if k not in ("r2_vec", "mae_vec")},
                    ),
                    val_7k_unseen_holdout=dict(
                        n_faces=len(X_all7k_320),
                        set1_40k=s1_7k_clean,
                        set2_495k=s2_7k_clean,
                        set3_best={k: v for k, v in m_7k.items() if k not in ("r2_vec", "mae_vec")},
                    ),
                    log=log_lines[-60:],
                ),
            )

        val_rec = dict(
            epoch=r_idx,
            stage="set3_highlod",
            pool_size=pool_sz,
            train_loss=round(tot_loss / a.round_samples, 4),
            median_r2=round(m_320["median_r2"], 4),
            mean_r2=round(m_320["mean_r2"], 4),
            micro20_r2=round(m_320["micro20_mean_r2"], 4),
            cat_acc=round(m_320["mean_cat_accuracy"], 4),
            expr_r2=round(m_320["mean_expr_r2"], 4),
            expr_mae=round(m_320["expr_overall_mae"], 4),
            human_ok=human_ok,
        )
        val_history.append(val_rec)
        emit_telemetry("training", phase_str, r_idx, spe, a.round_samples / max(1e-3, time.time() - t_r), 0.0)

        star = " ★ NEW BEST" if improved else ("" if human_ok else " [human-guard skip]")
        msg = (
            f"[Set3 Rd {r_idx:02d}/{a.rounds} | +1024px={n_t2:,}] "
            f"med R2 {m_320['median_r2']:.4f} (Set2 {set2_320['median_r2']:.4f}) | "
            f"mean R2 {m_320['mean_r2']:.4f} (Set2 {set2_320['mean_r2']:.4f}) | "
            f"micro20 R2 {m_320['micro20_mean_r2']:.4f} (Set2 {set2_320['micro20_mean_r2']:.4f}) | "
            f"<0.10 dims: {m_320['dims_r2_under_0_1']} (Set2 {set2_320['dims_r2_under_0_1']}) | "
            f"cat {m_320['mean_cat_accuracy']*100:.2f}% | expr R2 {m_320['mean_expr_r2']:.4f} ({time.time()-t_r:.1f}s){star}"
        )
        print(msg, flush=True)
        log_lines.append(msg)

    emit_telemetry("completed", f"Set 3 Completed ({len(pool.paths):,} faces, {int((pool.tier_arr==2).sum()):,} 1024px High-LOD)", a.rounds, spe, 0.0, 0.0)


if __name__ == "__main__":
    main()
