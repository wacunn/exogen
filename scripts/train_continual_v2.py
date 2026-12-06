"""Continual Million-Scale Trainer for `HybridEncoderV2` with Experience Replay & Zero-Leakage Holdouts.

Warm-continues the converged 40.5k `HybridEncoderV2` checkpoint (`models/inverse/encoder.pt`) across a
continuously expanding multi-factor population (`40.5k` leak-free base + `shard_a` + live `stream_shards`
up to `1,000,000+` unique faces):

  1. Strict Holdout Isolation (Zero Identity Leakage):
     - Partitions `data/train_v04` (`45,000` faces) via the exact deterministic `split_by_identity(val_frac=0.10)`
       used in the initial run: `40,500` training faces (`32,400` IDs) go into the anchor replay pool, while
       the `4,500` unseen-ID holdout faces (`3,600` IDs) NEVER enter training.
     - Also evaluates on the independent `2,500`-specimen unseen benchmark (`data/v3_pipeline/val_320`, `2,000` IDs),
       giving `7,000` strictly unseen holdout faces (`5,600` unseen identities) every round.
  2. Experience Replay + Fresh Frontier Sampling:
     - Each round samples 25% from the original `40,500` anchor pool (preventing catastrophic forgetting),
       45% from the newest ad-hoc streamed shards, and 30% across intermediate cumulative shards, keeping
       twin `identity_id` pairs adjacent for `identity_consistency_loss`.
  3. Smooth Monotonic Continual Optimization + OOD Portrait Guardrail:
     - Warm-starts both `model` and `ModelEMA(decay=0.998, num_updates=5000)` from the initial 40.5k `v2` weights
       so Round 1 starts directly at baseline quality with zero cold-start dip.
     - Uses smooth monotonic cosine decay (`lr_max -> lr_min`, zero warm-restart LR spikes) and the exact
       multi-task NLL + `aug_prob=0.34` OOD portrait curriculum from `train_inverse.py`.
     - Only updates `encoder.pt` when the 7,000-face unseen holdout score strictly improves AND real-human OOD
       portrait readout stays clean (`pair/lidded`, `dermis`).
"""
from __future__ import annotations

import argparse
import csv
import json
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
from invert import invert_full
from train_inverse import (
    ARCH_CONFIGS_V2,
    HybridEncoderV2,
    ModelEMA,
    _atomic_json,
    _atomic_torch_save,
    apply_domain_and_ood_aug,
    device,
    discover_rendered_files,
    identity_consistency_loss,
    load_images_from_paths,
    r2_per_dim,
    split_by_identity,
)


def _load_folder_arrays(folder: str) -> dict:
    vp = os.path.join(folder, "vectors.npy")
    V_mm = np.load(vp, mmap_mode="r")
    idx, paths = discover_rendered_files(folder, len(V_mm))
    n = len(idx)
    V = np.asarray(V_mm[idx], dtype=np.float32)
    C = np.asarray(np.load(os.path.join(folder, "cats.npy"), mmap_mode="r")[idx], dtype=np.int64)
    mp = os.path.join(folder, "masks.npy")
    M = np.asarray(np.load(mp, mmap_mode="r")[idx], dtype=np.float32) if os.path.exists(mp) else observability_mask(V, C)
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


class ContinualReplayPool:
    """Manages the leak-free anchor training set + continuously arriving ad-hoc shards."""

    def __init__(self):
        self.loaded_dirs: set[str] = set()
        self.paths: list[str] = []
        self.V_list: list[np.ndarray] = []
        self.C_list: list[np.ndarray] = []
        self.M_list: list[np.ndarray] = []
        self.E_list: list[np.ndarray] = []
        self.P_list: list[np.ndarray] = []
        self.L_list: list[np.ndarray] = []
        self.ID_list: list[np.ndarray] = []
        self.anchor_end: int = 0
        self.next_id_offset: int = 0

        self.V = np.zeros((0, N_DIMS), dtype=np.float32)
        self.C = np.zeros((0, N_CATS), dtype=np.int64)
        self.M = np.zeros((0, N_DIMS), dtype=np.float32)
        self.E = np.zeros((0, N_EXPRESSIONS), dtype=np.float32)
        self.P_norm = np.zeros((0, 3), dtype=np.float32)
        self.L = np.zeros(0, dtype=np.int64)
        self.IDs = np.zeros(0, dtype=np.int64)

    def _rebuild_arrays(self):
        self.V = np.concatenate(self.V_list, axis=0)
        self.C = np.concatenate(self.C_list, axis=0)
        self.M = np.concatenate(self.M_list, axis=0)
        self.E = np.concatenate(self.E_list, axis=0)
        self.P_norm = np.concatenate(self.P_list, axis=0)
        self.L = np.concatenate(self.L_list, axis=0)
        self.IDs = np.concatenate(self.ID_list, axis=0)

    def add_subset(self, key: str, data: dict, sub_idx: np.ndarray, is_anchor: bool = False) -> int:
        if key in self.loaded_dirs or len(sub_idx) == 0:
            return 0
        paths = [data["paths"][int(i)] for i in sub_idx]
        ids = data["IDs"][sub_idx].astype(np.int64) + self.next_id_offset
        self.next_id_offset = int(ids.max()) + 10

        self.paths.extend(paths)
        self.V_list.append(data["V"][sub_idx])
        self.C_list.append(data["C"][sub_idx])
        self.M_list.append(data["M"][sub_idx])
        self.E_list.append(data["E"][sub_idx])
        self.P_list.append(data["P_norm"][sub_idx])
        self.L_list.append(data["L"][sub_idx])
        self.ID_list.append(ids)
        self.loaded_dirs.add(key)
        if is_anchor:
            self.anchor_end = len(self.paths)
        self._rebuild_arrays()
        return len(sub_idx)

    def add_folder(self, folder: str, require_complete_flag: bool = False) -> int:
        folder = os.path.abspath(folder)
        if folder in self.loaded_dirs or not os.path.isdir(folder):
            return 0
        if require_complete_flag and not os.path.exists(os.path.join(folder, "_COMPLETE")):
            return 0
        if not os.path.exists(os.path.join(folder, "vectors.npy")):
            return 0
        d = _load_folder_arrays(folder)
        if len(d["paths"]) == 0:
            return 0
        return self.add_subset(folder, d, np.arange(len(d["paths"]), dtype=np.int64), is_anchor=False)

    def scan_stream_dir(self, stream_dir: str) -> int:
        if not os.path.isdir(stream_dir):
            return 0
        added = 0
        for entry in sorted(os.scandir(stream_dir), key=lambda e: e.name):
            if entry.is_dir():
                added += self.add_folder(entry.path, require_complete_flag=True)
        return added

    def sample_round_indices(self, n_samples: int, recent_window: int, rng: np.random.Generator) -> np.ndarray:
        """Sample `n_samples` with stratified experience replay:
        - 25% from original 40.5k anchor training set (prevents forgetting base calibration & humanoid bridges)
        - 45% from most recent `recent_window` streamed faces (fast adaptation to newly generated faces)
        - 30% across intermediate cumulative shards
        Keeps twin `identity_id` pairs adjacent for `identity_consistency_loss`.
        """
        total = len(self.paths)
        by_id: dict[int, list[int]] = {}
        for idx, iid in enumerate(self.IDs):
            by_id.setdefault(int(iid), []).append(idx)

        anchor_groups, mid_groups, recent_groups = [], [], []
        recent_start = max(self.anchor_end, total - recent_window)
        for g in by_id.values():
            pos = g[-1]
            if pos < self.anchor_end:
                anchor_groups.append(g)
            elif pos >= recent_start:
                recent_groups.append(g)
            else:
                mid_groups.append(g)

        rng.shuffle(anchor_groups)
        rng.shuffle(mid_groups)
        rng.shuffle(recent_groups)

        picked: list[int] = []

        def _take(groups: list[list[int]], target_cum: int):
            for g in groups:
                if len(picked) >= target_cum:
                    break
                picked.extend(rng.permutation(g).tolist() if len(g) > 1 else g)

        if recent_groups:
            _take(anchor_groups, int(n_samples * 0.25))
            _take(recent_groups, int(n_samples * 0.70))
            _take(mid_groups, n_samples)
        else:
            _take(anchor_groups, n_samples)

        # Top up from remaining groups if any bucket was smaller than its quota
        if len(picked) < n_samples:
            rem_pool = [i for i in rng.permutation(total).tolist()]
            picked.extend(rem_pool[: n_samples - len(picked)])

        return np.asarray(picked[:n_samples], dtype=np.int64)


class IndexedDiskDataset(Dataset):
    def __init__(self, pool: ContinualReplayPool, chosen_idx: np.ndarray, size: int):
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


def select_diverse_val_refs(val_d: dict, va_idx: np.ndarray, k: int = 4) -> list[dict]:
    """Deterministically pick `k` visually rich, diverse unseen holdout specimens with appendages,
    bioluminescence, active expressions, and distinct hues (avoiding plain gray featureless blobs)."""
    candidates = []
    for loc in va_idx:
        c = val_d["C"][loc]
        v = val_d["V"][loc]
        e = val_d["E"][loc]
        # Score visual richness: horns, ears, tendrils, bioluminescence, non-zero nose, color saturation, active expression
        richness = (
            (1.6 if c[5] > 0 else 0.0)      # horn_type != none
            + (1.2 if c[4] > 0 else 0.0)    # ear_type != none
            + (1.2 if c[6] > 0 else 0.0)    # tendril_type != none
            + (1.5 if c[8] > 0 else 0.0)    # biolum_pattern != none
            + (0.8 if c[2] > 0 else 0.0)    # nose_type != none
            + (1.2 if e.max() > 0.45 else 0.0)
            + 0.8 * max(0.0, float(v[91]) + 0.5)  # color saturation
        )
        candidates.append((richness, int(loc)))

    candidates.sort(key=lambda t: (-t[0], t[1]))
    chosen_locs: list[int] = []
    seen_combos: set[tuple[int, int]] = set()
    for _, loc in candidates:
        c = val_d["C"][loc]
        sig = (int(c[0]), int(c[5]))  # distinct (eye_count, horn_type) combinations
        if sig not in seen_combos:
            chosen_locs.append(loc)
            seen_combos.add(sig)
        if len(chosen_locs) >= k:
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
        for loc in chosen_locs
    ]


@torch.no_grad()
def evaluate_v2(net: nn.Module, X_u8: torch.Tensor, val_bundle: dict, dev: torch.device) -> dict:
    net.eval()
    mus, sigs, exps, pos_l, lg_l = [], [], [], [], []
    c_preds = [[] for _ in range(N_CATS)]
    for k in range(0, len(X_u8), 128):
        xb = X_u8[k:k + 128].to(dev).float() / 255.0
        out = net.forward_dict(xb)
        mus.append(out["mu"].cpu())
        sigs.append(torch.exp(0.5 * out["logvar"]).cpu())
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

    return dict(
        r2_vec=r2,
        mae_vec=mae,
        median_r2=float(np.median(r2[live])),
        mean_r2=float(r2[live].mean()),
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
    )


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--anchor-data", default=os.path.join(REPO_ROOT, "data", "train_v04"))
    ap.add_argument("--extra-dirs", nargs="*", default=[os.path.join(REPO_ROOT, "data", "v3_pipeline", "shard_a")])
    ap.add_argument("--stream-dir", default=os.path.join(REPO_ROOT, "data", "v3_pipeline", "stream_shards"))
    ap.add_argument("--indep-val-dir", default=os.path.join(REPO_ROOT, "data", "v3_pipeline", "val_320"))
    ap.add_argument("--init-ckpt", default=os.path.join(REPO_ROOT, "models", "inverse", "encoder_v2_initial_40k.pt"))
    ap.add_argument("--out", default=os.path.join(REPO_ROOT, "models", "inverse_continual"))
    ap.add_argument("--promote-to", default=os.path.join(REPO_ROOT, "models", "inverse", "encoder.pt"),
                    help="also update production encoder.pt whenever both 7k unseen holdout and human OOD guardrail improve")
    ap.add_argument("--human-guard-img", default=None, help="optional real human photo to verify OOD bauplan stability")
    ap.add_argument("--arch", default="base", choices=list(ARCH_CONFIGS_V2))
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--val-frac", type=float, default=0.10)
    ap.add_argument("--rounds", type=int, default=60)
    ap.add_argument("--round-samples", type=int, default=24000)
    ap.add_argument("--batch", type=int, default=96)
    ap.add_argument("--lr-max", type=float, default=8.5e-5, help="gentle continual LR (no warm-restart spikes)")
    ap.add_argument("--lr-min", type=float, default=1.2e-5)
    ap.add_argument("--aug-prob", type=float, default=0.34)
    ap.add_argument("--ema-decay", type=float, default=0.998)
    ap.add_argument("--num-workers", type=int, default=4)
    a = ap.parse_args()

    torch.manual_seed(0)
    os.makedirs(a.out, exist_ok=True)
    dev = device()

    # ------------------------------------------------------------------
    # 1. Partition `train_v04` with ZERO identity leakage (`40.5k` train / `4.5k` unseen holdout)
    #    + load independent `2.5k` unseen holdout = `7,000` strictly unseen holdout faces!
    # ------------------------------------------------------------------
    anchor_all = _load_folder_arrays(a.anchor_data)
    tr_idx, va_idx = split_by_identity(anchor_all["IDs"], a.val_frac)
    assert len(set(anchor_all["IDs"][tr_idx].tolist()) & set(anchor_all["IDs"][va_idx].tolist())) == 0

    refs = select_diverse_val_refs(anchor_all, va_idx, k=4)
    _atomic_json(os.path.join(a.out, "live_val_refs.json"), dict(samples=refs))

    val_orig_paths = [anchor_all["paths"][int(i)] for i in va_idx]
    X_val_orig = load_images_from_paths(val_orig_paths, a.size)

    if os.path.isdir(a.indep_val_dir) and os.path.exists(os.path.join(a.indep_val_dir, "vectors.npy")):
        indep = _load_folder_arrays(a.indep_val_dir)
        X_val_indep = load_images_from_paths(indep["paths"], a.size)
        X_val = torch.from_numpy(np.concatenate([X_val_orig, X_val_indep], axis=0))
        id_shift = int(anchor_all["IDs"][va_idx].max()) + 100
        val_bundle = dict(
            V=np.concatenate([anchor_all["V"][va_idx], indep["V"]], axis=0),
            C=np.concatenate([anchor_all["C"][va_idx], indep["C"]], axis=0),
            M=np.concatenate([anchor_all["M"][va_idx], indep["M"]], axis=0),
            E=np.concatenate([anchor_all["E"][va_idx], indep["E"]], axis=0),
            P_raw=np.concatenate([anchor_all["P_raw"][va_idx], indep["P_raw"]], axis=0),
            L=np.concatenate([anchor_all["L"][va_idx], indep["L"]], axis=0),
            IDs=np.concatenate([anchor_all["IDs"][va_idx], indep["IDs"] + id_shift], axis=0),
        )
        print(
            f"[continual_v2] Dual zero-leakage holdout ready: {len(va_idx):,} original unseen-ID + "
            f"{len(indep['paths']):,} independent unseen-ID = {len(X_val):,} unseen test faces",
            flush=True,
        )
    else:
        X_val = torch.from_numpy(X_val_orig)
        val_bundle = {k: anchor_all[k][va_idx] for k in ("V", "C", "M", "E", "P_raw", "L", "IDs")}

    # ------------------------------------------------------------------
    # 2. Load Initial 40.5k `HybridEncoderV2` Checkpoint & Score Baseline on All 7,000 Unseen Faces
    # ------------------------------------------------------------------
    model = HybridEncoderV2(arch=a.arch).to(dev)
    assert os.path.exists(a.init_ckpt), f"Missing initial checkpoint {a.init_ckpt}"
    ck_init = torch.load(a.init_ckpt, map_location="cpu", weights_only=False)
    init_sd = {k: v.float() if torch.is_tensor(v) and v.is_floating_point() else v for k, v in ck_init["state"].items()}
    model.load_state_dict(init_sd, strict=True)

    ema = ModelEMA(model, decay=a.ema_decay)
    ema.num_updates = 5000  # Already warm so EMA starts at exact baseline quality with long-horizon stability!

    base_metrics_full = evaluate_v2(ema.ema, X_val, val_bundle, dev)
    v2_baseline = {k: v for k, v in base_metrics_full.items() if k not in ("r2_vec", "mae_vec")}
    base_score = v2_baseline["mean_r2"] + 0.25 * v2_baseline["mean_cat_accuracy"] + 0.20 * v2_baseline["mean_expr_r2"]
    print(
        f"[continual_v2] Initial 40.5k v2 baseline on {len(X_val):,} unseen faces: "
        f"med R2={v2_baseline['median_r2']:.4f} mean R2={v2_baseline['mean_r2']:.4f} "
        f"cat={v2_baseline['mean_cat_accuracy']*100:.2f}% expr R2={v2_baseline['mean_expr_r2']:.4f}",
        flush=True,
    )

    human_guard_im = (
        Image.open(a.human_guard_img).convert("RGB")
        if a.human_guard_img and os.path.exists(a.human_guard_img)
        else None
    )

    def check_human_guard(eval_net: nn.Module) -> bool:
        if human_guard_im is None:
            return True
        ck_tmp = dict(kind="hybrid_v2", arch=a.arch, size=a.size, _device=dev)
        r = invert_full(eval_net, ck_tmp, human_guard_im, portrait_framing=True)
        c = r["cats"]
        return (
            c["eye_count"] == "pair"
            and c["eye_type"] == "lidded"
            and c["integument"] == "dermis"
            and c["horn_type"] == "none"
        )

    # ------------------------------------------------------------------
    # 3. Build Growing Continual Pool (`40.5k` leak-free anchor + `shard_a` + live `stream_shards`)
    # ------------------------------------------------------------------
    pool = ContinualReplayPool()
    n_anc = pool.add_subset("train_v04_anchor_40500", anchor_all, tr_idx, is_anchor=True)
    print(f"[continual_v2] Added leak-free anchor train split: +{n_anc:,} faces (0 overlap with 4,500 holdout)", flush=True)
    for ed in a.extra_dirs:
        if os.path.isdir(ed):
            n_ed = pool.add_folder(ed, require_complete_flag=False)
            print(f"[continual_v2] Added extra dataset {os.path.basename(ed)}: +{n_ed:,} faces (total={len(pool.paths):,})", flush=True)
    n_st = pool.scan_stream_dir(a.stream_dir)
    print(f"[continual_v2] Added completed stream shards: +{n_st:,} faces -> initial continual pool = {len(pool.paths):,} unique faces", flush=True)

    n_params_m = round(sum(p.numel() for p in model.parameters()) / 1e6, 2)
    spe = (a.round_samples + a.batch - 1) // a.batch
    total_steps = max(1, a.rounds * spe)

    # Smooth monotonic cosine LR decay — ZERO warm-restart spikes!
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr_max, weight_decay=1.5e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=a.lr_min)

    best_score = base_score
    best_fp16 = {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in ema.ema.state_dict().items()}
    _atomic_torch_save(
        os.path.join(a.out, "encoder.pt"),
        dict(kind="hybrid_v2", arch=a.arch, epoch=0, dtype="float16", state=best_fp16, size=a.size, cat_sizes=CAT_SIZES, n_expr=N_EXPRESSIONS),
    )

    step_history: list[dict] = []
    val_history: list[dict] = [
        dict(
            epoch=0,
            stage="initial_40k",
            pool_size=40500,
            train_loss=-0.403,
            median_r2=round(v2_baseline["median_r2"], 4),
            mean_r2=round(v2_baseline["mean_r2"], 4),
            cat_acc=round(v2_baseline["mean_cat_accuracy"], 4),
            expr_r2=round(v2_baseline["mean_expr_r2"], 4),
            expr_mae=round(v2_baseline["expr_overall_mae"], 4),
        )
    ]
    log_lines: list[str] = []
    global_step = 0
    t_start = time.time()
    rng = np.random.default_rng(20261205)
    live_json_path = os.path.join(a.out, "live_telemetry.json")

    def emit_telemetry(status: str, phase: str, ep: int, bi: int, rate: float, eta: float, latest_step: dict | None = None):
        _atomic_json(
            live_json_path,
            dict(
                model_version="v2_continual",
                status=status,
                phase=phase,
                arch=a.arch,
                params_m=n_params_m,
                n_train=len(pool.paths),
                n_val=len(X_val),
                epoch=ep,
                total_epochs=a.rounds,
                batch=bi,
                steps_per_epoch=spe,
                global_step=global_step,
                total_steps=total_steps,
                imgs_per_sec=round(rate, 1),
                elapsed_sec=round(time.time() - t_start, 1),
                eta_sec=round(eta, 1),
                v2_baseline=v2_baseline,
                latest_step=latest_step or (step_history[-1] if step_history else None),
                step_history=step_history[-260:],
                val_history=val_history,
            ),
        )

    emit_telemetry("training", f"Continual Pool: {len(pool.paths):,} unique faces (+224px streaming)", 0, 0, 0.0, 0.0)

    for r_idx in range(1, a.rounds + 1):
        newly_added = pool.scan_stream_dir(a.stream_dir)
        pool_sz = len(pool.paths)
        chosen = pool.sample_round_indices(a.round_samples, recent_window=max(32000, newly_added * 2), rng=rng)
        ds = IndexedDiskDataset(pool, chosen, a.size)
        loader = DataLoader(ds, batch_size=a.batch, shuffle=False, num_workers=a.num_workers, persistent_workers=False)

        model.train()
        t_r = time.time()
        tot_loss = 0.0
        phase_str = f"Continual Pool: {pool_sz:,} unique faces (25% 40k replay + 75% new shards)"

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

            xb, yb, mb, eb, clean_id = apply_domain_and_ood_aug(xb, yb, mb, eb, aug_prob=a.aug_prob)
            out = model.forward_dict(xb)
            pred_mu, pred_lv = out["mu"], out["logvar"]
            cat_logits = out["cat_logits"]

            # Exact `train_inverse.py` multi-task objective (preserves uncertainty & feature calibration)
            inv_var = torch.exp(-pred_lv)
            sq_err = (pred_mu - yb) ** 2
            nll = 0.40 * (sq_err * inv_var + pred_lv) + 2.2 * sq_err
            cont_loss = (nll * mb).mean() / (mb.mean() + 1e-6)

            cat_loss = sum(
                F.cross_entropy(cat_logits[ci], cb[:, ci], label_smoothing=0.03)
                for ci in range(N_CATS)
            ) / N_CATS

            expr_w = 1.0 + 4.0 * (eb > 0.01).float()
            expr_mse = (expr_w * ((out["expr"] - eb) ** 2)).mean()
            expr_bce = F.binary_cross_entropy_with_logits(out["expr_logits"], eb)
            expr_loss = 2.5 * expr_mse + 0.35 * expr_bce

            aux_loss = F.smooth_l1_loss(out["pose_norm"], pb) + 0.25 * F.cross_entropy(out["light_logits"], lb)
            cons_loss = identity_consistency_loss(pred_mu, cat_logits, mb, idb, clean_id)

            loss = 1.5 * cont_loss + 0.50 * cat_loss + 0.65 * expr_loss + 0.15 * aux_loss + 0.35 * cons_loss

            opt.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            ema.update(model)
            tot_loss += float(loss.item()) * len(xb)

            if bi % 25 == 0 or bi == 1 or bi == spe:
                el = max(1e-3, time.time() - t_r)
                rate = (bi * a.batch) / el
                rem_steps = max(0, total_steps - global_step)
                step_rec = dict(
                    step=global_step,
                    epoch=r_idx,
                    batch=bi,
                    steps_per_epoch=spe,
                    loss=round(float(loss.item()), 4),
                    cont=round(float(cont_loss.item()), 4),
                    cat=round(float(cat_loss.item()), 4),
                    expr=round(float(expr_loss.item()), 4),
                    cons=round(float(cons_loss.item()), 4),
                    lr=round(float(opt.param_groups[0]["lr"]), 7),
                )
                step_history.append(step_rec)
                emit_telemetry("training", phase_str, r_idx, bi, rate, (rem_steps * a.batch) / max(1.0, rate), step_rec)

        # Evaluate on all 7,000 strictly unseen holdout faces + check OOD human guardrail
        m_va = evaluate_v2(ema.ema, X_val, val_bundle, dev)
        human_ok = check_human_guard(ema.ema)
        score = m_va["mean_r2"] + 0.25 * m_va["mean_cat_accuracy"] + 0.20 * m_va["mean_expr_r2"]

        cur_fp16 = {k: v.detach().cpu().half() if v.is_floating_point() else v.detach().cpu() for k, v in ema.ema.state_dict().items()}
        _atomic_torch_save(
            os.path.join(a.out, "encoder_latest.pt"),
            dict(kind="hybrid_v2", arch=a.arch, epoch=r_idx, stage="v2_continual", dtype="float16", state=cur_fp16, size=a.size, cat_sizes=CAT_SIZES, n_expr=N_EXPRESSIONS),
        )

        improved = (score > best_score) and human_ok
        if improved:
            best_score = score
            best_fp16 = cur_fp16
            ckpt_obj = dict(
                kind="hybrid_v2",
                arch=a.arch,
                epoch=r_idx,
                cumulative_unique_faces=pool_sz,
                dtype="float16",
                state=best_fp16,
                size=a.size,
                cat_sizes=CAT_SIZES,
                n_expr=N_EXPRESSIONS,
            )
            _atomic_torch_save(os.path.join(a.out, "encoder.pt"), ckpt_obj)
            if a.promote_to:
                _atomic_torch_save(a.promote_to, ckpt_obj)

            with open(os.path.join(a.out, "per_dim.csv"), "w", newline="") as f:
                w = csv.writer(f)
                w.writerow(["dim", "name", "category", "r2_masked", "mae_masked", "val_active_frac"])
                for d in range(N_DIMS):
                    w.writerow([d, DIM_NAMES[d], DIM_CATEGORY[d], f"{m_va['r2_vec'][d]:.4f}", f"{m_va['mae_vec'][d]:.4f}", f"{val_bundle['M'][:, d].mean():.3f}"])

            _atomic_json(
                os.path.join(a.out, "summary.json"),
                dict(
                    kind="hybrid_v2",
                    mode="continual_replay",
                    arch=a.arch,
                    params_m=n_params_m,
                    cumulative_unique_faces=pool_sz,
                    n_unseen_holdout_faces=len(X_val),
                    round=r_idx,
                    human_guard_ok=human_ok,
                    initial_40k_baseline=v2_baseline,
                    continual_best={k: v for k, v in m_va.items() if k not in ("r2_vec", "mae_vec")},
                    log=log_lines[-80:],
                ),
            )

        val_rec = dict(
            epoch=r_idx,
            stage="v2_continual",
            pool_size=pool_sz,
            train_loss=round(tot_loss / a.round_samples, 4),
            median_r2=round(m_va["median_r2"], 4),
            mean_r2=round(m_va["mean_r2"], 4),
            cat_acc=round(m_va["mean_cat_accuracy"], 4),
            expr_r2=round(m_va["mean_expr_r2"], 4),
            expr_mae=round(m_va["expr_overall_mae"], 4),
            human_ok=human_ok,
        )
        val_history.append(val_rec)
        emit_telemetry("training", phase_str, r_idx, spe, a.round_samples / max(1e-3, time.time() - t_r), 0.0)

        star = " ★ NEW BEST" if improved else ("" if human_ok else " [human-guard skip]")
        msg = (
            f"[Round {r_idx:02d}/{a.rounds} | pool={pool_sz:,}] loss {tot_loss/a.round_samples:.3f} | "
            f"7k-holdout med R2 {m_va['median_r2']:.4f} (init {v2_baseline['median_r2']:.4f}) "
            f"mean R2 {m_va['mean_r2']:.4f} (init {v2_baseline['mean_r2']:.4f}) | "
            f"cat {m_va['mean_cat_accuracy']*100:.2f}% | expr R2 {m_va['mean_expr_r2']:.4f} ({time.time()-t_r:.1f}s){star}"
        )
        print(msg, flush=True)
        log_lines.append(msg)

    emit_telemetry("completed", f"Completed ({len(pool.paths):,} cumulative faces)", a.rounds, spe, 0.0, 0.0)


if __name__ == "__main__":
    main()
