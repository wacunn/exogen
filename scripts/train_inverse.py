"""Train a deep OOD/VAE-resilient hybrid inverse network:
Image -> (10 categorical bauplan posteriors + 120 continuous means & epistemic/aleatoric uncertainties).

Designed for psychological & neural-decoding studies where inputs may come from VAEs, brain/model
reconstructions, or off-manifold "impossible pixel" superpositions:
  1. GroupNorm ConvNeXt-style residual backbone (no BatchNorm statistic collapse on blurry OOD images).
  2. Learned anatomical category cross-attention queries + global context pooling.
  3. Gate-masked heteroscedastic Gaussian NLL (`observability_mask`) + categorical cross-entropy.
  4. On-the-fly VAE/off-manifold corruption pipeline: Gaussian blur, resolution bottlenecks,
     alpha-superposition mixup ("impossible pixels"), photometric shift, affine jitter, and cutout.

  python scripts/train_inverse.py --data data/train --out models/inverse --epochs 60 --arch base
"""
from __future__ import annotations

import argparse, csv, json, math, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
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
    groups = 32 if ch % 32 == 0 else (16 if ch % 16 == 0 else 8)
    return nn.GroupNorm(min(groups, ch), ch)


class ConvNeXtGroupBlock(nn.Module):
    """Depthwise 7x7 spatial mixing + inverted bottleneck MLP with GroupNorm (batch-size & OOD invariant)."""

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
    """Deep multi-scale spatial-query encoder predicting 10 categorical heads + 120 (mean, log_var) heads."""

    def __init__(self, arch: str = "base", n_dims: int = N_DIMS, cat_sizes: list[int] = CAT_SIZES):
        super().__init__()
        cfg = ARCH_CONFIGS[arch]
        dims, depths, E, H = cfg["dims"], cfg["depths"], cfg["embed"], cfg["heads"]
        self.arch = arch
        self.cat_sizes = list(cat_sizes)

        self.stem = nn.Sequential(
            nn.Conv2d(3, dims[0], kernel_size=4, stride=4),
            _gn(dims[0]),
        )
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

        # Project penultimate (fine facial landmarks) and final (global head shape) feature maps into shared token space
        self.proj3 = nn.Conv2d(dims[2], E, kernel_size=1)
        self.proj4 = nn.Conv2d(dims[3], E, kernel_size=1)
        self.token_norm = nn.LayerNorm(E)

        # 9 learned anatomical region queries: 8 continuous categories + 1 global bauplan query
        self.queries = nn.Parameter(torch.randn(1, 9, E) * 0.02)
        self.attn = nn.MultiheadAttention(E, num_heads=H, dropout=0.1, batch_first=True)
        self.q_norm = nn.LayerNorm(E)

        # Per-category continuous heads (each of the 8 EXO-GEN categories predicts 15 dims: mean in [-1,1] + log_var)
        self.cont_heads = nn.ModuleList([
            nn.Sequential(nn.Linear(E * 2, E), nn.GELU(), nn.Dropout(0.15), nn.Linear(E, 30))
            for _ in range(8)
        ])

        # 10 Categorical bauplan classification heads from global + pooled representation
        self.cat_trunk = nn.Sequential(nn.Linear(E * 2, E), nn.GELU(), nn.Dropout(0.15))
        self.cat_heads = nn.ModuleList([nn.Linear(E, sz) for sz in self.cat_sizes])

    def forward(self, x: torch.Tensor):
        h = self.stem(x)
        h = self.stages[0](h)
        h = self.stages[1](h)
        f3 = self.stages[2](h)   # e.g. 14x14 at 224px (eyes, nostrils, lips)
        f4 = self.stages[3](f3)  # e.g. 7x7 at 224px (cranium, horns, bust)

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
            mu_c = torch.tanh(raw[:, :15] * 0.85)  # smooth bounded output in (-1, 1)
            lv_c = raw[:, 15:].clamp(-5.0, 2.0)
            means.append(mu_c)
            logvars.append(lv_c)

        pred_mu = torch.cat(means, dim=-1)
        pred_logvar = torch.cat(logvars, dim=-1)

        cat_feat = self.cat_trunk(torch.cat([q_out[:, 8], global_pool], dim=-1))
        cat_logits = [head(cat_feat) for head in self.cat_heads]
        return pred_mu, pred_logvar, cat_logits


# Legacy v0.2 Encoder kept importable for backward compatibility with older checkpoints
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


# ---------------------------------------------------------------- OOD / VAE Corruption Curriculum
def apply_ood_vae_corruptions(xb: torch.Tensor, yb: torch.Tensor, mb: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Simulate VAE reconstructions, blurry decoders, lighting drift, occlusions, and 'impossible pixel' superpositions."""
    B, C, H, W = xb.shape
    dev = xb.device

    # 1. Alpha-superposition mixup on 25% of batch ("impossible pixels": ghosted horns/eyes/colors)
    if B >= 4 and torch.rand(1, device=dev).item() < 0.50:
        perm = torch.randperm(B, device=dev)
        mix_active = (torch.rand(B, 1, 1, 1, device=dev) < 0.30).float()
        lam = 0.65 + 0.30 * torch.rand(B, 1, 1, 1, device=dev)
        lam = torch.where(mix_active > 0, lam, torch.ones_like(lam))
        xb = xb * lam + xb[perm] * (1.0 - lam)
        lam2 = lam.view(B, 1)
        yb = yb * lam2 + yb[perm] * (1.0 - lam2)
        mb = torch.maximum(mb, mb[perm] * (1.0 - lam2))

    # 2. Low-resolution bottleneck downsample->upsample (simulates VAE latent spatial compression)
    if torch.rand(1, device=dev).item() < 0.45:
        low_s = int(torch.randint(max(36, H // 5), max(48, H // 2 + 1), (1,)).item())
        low = F.interpolate(xb, size=(low_s, low_s), mode="bilinear", align_corners=False)
        xb = F.interpolate(low, size=(H, W), mode="bilinear", align_corners=False)

    # 3. Variable Gaussian blur (simulates L2/MSE decoder blurriness)
    if torch.rand(1, device=dev).item() < 0.40:
        sigma = 0.6 + 1.8 * torch.rand(1).item()
        ks = 5
        coords = torch.arange(ks, device=dev, dtype=torch.float32) - (ks - 1) / 2.0
        g1 = torch.exp(-0.5 * (coords / sigma) ** 2)
        g1 = g1 / g1.sum()
        k2d = (g1[:, None] * g1[None, :]).view(1, 1, ks, ks).expand(C, 1, ks, ks)
        xb = F.conv2d(F.pad(xb, (2, 2, 2, 2), mode="reflect"), k2d, groups=C)

    # 4. Photometric exposure, contrast, gamma, background lift & correlated sensor noise
    gain = 1.0 + 0.24 * (torch.rand(B, 1, 1, 1, device=dev) - 0.5)
    bias = 0.06 * (torch.rand(B, 1, 1, 1, device=dev) - 0.5)
    gamma = torch.exp(0.22 * (torch.rand(B, 1, 1, 1, device=dev) - 0.5))
    xb = (xb.clamp(1e-4, 1.0) ** gamma) * gain + bias
    if torch.rand(1, device=dev).item() < 0.50:
        noise_sd = 0.045 * torch.rand(B, 1, 1, 1, device=dev)
        xb = xb + torch.randn_like(xb) * noise_sd

    # 5. Random patch cutout / occlusion (forces holistic integration when regions are corrupted)
    if torch.rand(1, device=dev).item() < 0.30:
        ph, pw = H // 5, W // 5
        y0 = int(torch.randint(0, max(1, H - ph), (1,)).item())
        x0 = int(torch.randint(0, max(1, W - pw), (1,)).item())
        fill = xb.mean(dim=(2, 3), keepdim=True)
        xb[:, :, y0:y0 + ph, x0:x0 + pw] = fill

    return xb.clamp(0.0, 1.0), yb, mb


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


class ExoGenDiskDataset(Dataset):
    """Streaming on-disk dataset supporting million-image runs in constant host RAM."""

    def __init__(self, paths: list[str], V: np.ndarray, C: np.ndarray, M: np.ndarray, size: int):
        self.paths = paths
        self.V = V
        self.C = C
        self.M = M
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
        return x, y, c, m


def device() -> torch.device:
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def r2_per_dim(pred: np.ndarray, true: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
    if weights is None:
        ss_res = ((pred - true) ** 2).sum(0)
        ss_tot = ((true - true.mean(0)) ** 2).sum(0) + 1e-12
        return 1.0 - ss_res / ss_tot
    w = weights / (weights.sum(0, keepdims=True) + 1e-12)
    mu = (true * w).sum(0, keepdims=True)
    ss_res = (weights * ((pred - true) ** 2)).sum(0)
    ss_tot = (weights * ((true - mu) ** 2)).sum(0) + 1e-12
    return 1.0 - ss_res / ss_tot


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--arch", default="base", choices=list(ARCH_CONFIGS))
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=48)
    ap.add_argument("--lr", type=float, default=4e-4)
    ap.add_argument("--size", type=int, default=224)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--no-ood-aug", action="store_true", help="disable VAE/off-manifold corruption curriculum")
    ap.add_argument("--n", type=int, default=None, help="use at most n rendered images")
    ap.add_argument("--preload-max", type=int, default=25000,
                    help="preload images into RAM when dataset <= preload-max; otherwise stream via DataLoader")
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

    V = np.asarray(V_mmap[indices], dtype=np.float32)

    cats_path = os.path.join(a.data, "cats.npy")
    has_cats = os.path.exists(cats_path)
    if has_cats:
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

    n = len(indices)
    n_val = max(4, int(n * a.val_frac))
    n_train = n - n_val
    tr, va = slice(0, n_train), slice(n_train, n)
    use_stream = a.stream or (n > a.preload_max)

    dev = device()
    model = HybridEncoder(arch=a.arch).to(dev)
    n_params = sum(p.numel() for p in model.parameters())
    mode_str = f"streaming ({a.num_workers} workers)" if use_stream else "in-memory"
    print(f"[train_inverse] HybridEncoder({a.arch}): {n_params / 1e6:.2f}M params on {dev} | "
          f"train={n_train}, val={n_val} | {mode_str}", flush=True)

    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=2e-2)
    steps_per_epoch = (n_train + a.batch - 1) // a.batch
    steps = a.epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=max(1, steps), pct_start=0.12)

    if use_stream:
        train_ds = ExoGenDiskDataset(all_paths[:n_train], V[tr], C[tr], M[tr], a.size)
        val_ds = ExoGenDiskDataset(all_paths[n_train:], V[va], C[va], M[va], a.size)
        pin = (dev.type == "cuda")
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
        Xt = Yt = Ct = Mt = None
    else:
        X = load_images_from_paths(all_paths, a.size)
        Xt = torch.from_numpy(X)
        Yt = torch.from_numpy(V)
        Ct = torch.from_numpy(C)
        Mt = torch.from_numpy(M)
        train_loader = val_loader = None

    def evaluate(idx_slice):
        model.eval()
        mus, sigmas = [], []
        cat_preds = [[] for _ in range(N_CATS)]
        with torch.no_grad():
            if use_stream:
                for xb_u8, _, _, _ in val_loader:
                    xb = xb_u8.to(dev, non_blocking=True).float() / 255.0
                    mu, lv, clogits = model(xb)
                    mus.append(mu.cpu())
                    sigmas.append(torch.exp(0.5 * lv).cpu())
                    for ci, lg in enumerate(clogits):
                        cat_preds[ci].append(lg.argmax(dim=-1).cpu())
            else:
                for i in range(idx_slice.start, idx_slice.stop, 128):
                    xb = Xt[i:min(i + 128, idx_slice.stop)].to(dev).float() / 255.0
                    mu, lv, clogits = model(xb)
                    mus.append(mu.cpu())
                    sigmas.append(torch.exp(0.5 * lv).cpu())
                    for ci, lg in enumerate(clogits):
                        cat_preds[ci].append(lg.argmax(dim=-1).cpu())
        P_mu = torch.cat(mus).numpy()
        P_sd = torch.cat(sigmas).numpy()
        P_cat = np.column_stack([torch.cat(cp).numpy() for cp in cat_preds])
        return P_mu, P_sd, P_cat

    def _iter_train_batches():
        if use_stream:
            for xb_u8, yb_c, cb_c, mb_c in train_loader:
                yield (
                    xb_u8.to(dev, non_blocking=True).float() / 255.0,
                    yb_c.to(dev, non_blocking=True),
                    cb_c.to(dev, non_blocking=True),
                    mb_c.to(dev, non_blocking=True),
                )
        else:
            perm = torch.randperm(n_train)
            for k in range(0, len(perm), a.batch):
                idx = perm[k:k + a.batch]
                yield (
                    Xt[idx].to(dev).float() / 255.0,
                    Yt[idx].to(dev),
                    Ct[idx].to(dev),
                    Mt[idx].to(dev),
                )

    log = []
    for ep in range(a.epochs):
        model.train()
        t0, tot_loss = time.time(), 0.0
        for xb, yb, cb, mb in _iter_train_batches():
            if not a.no_ood_aug:
                xb, yb, mb = apply_ood_vae_corruptions(xb, yb, mb)

            pred_mu, pred_lv, cat_logits = model(xb)
            # Gate-masked heteroscedastic Gaussian NLL + direct MSE anchor for crisp coordinate recovery
            inv_var = torch.exp(-pred_lv)
            sq_err = (pred_mu - yb) ** 2
            nll = 0.5 * (sq_err * inv_var + pred_lv) + 1.5 * sq_err
            cont_loss = (nll * mb).sum(dim=1).mean() / (mb.mean() + 1e-6)

            cat_loss = sum(
                F.cross_entropy(cat_logits[ci], cb[:, ci], label_smoothing=0.05)
                for ci in range(N_CATS)
            ) / N_CATS

            loss = cont_loss + 0.35 * cat_loss
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            tot_loss += loss.item() * xb.shape[0]

        if ep % 5 == 4 or ep == a.epochs - 1:
            P_mu, _, P_cat = evaluate(va)
            r2 = r2_per_dim(P_mu, V[va], M[va])
            live = np.array([d for d in range(N_DIMS) if d not in STILL_IMAGE_INERT_DIMS and M[va, d].sum() > 2.0])
            cat_acc = float((P_cat == C[va]).mean())
            msg = (f"epoch {ep + 1}: loss {tot_loss / n_train:.3f} | "
                   f"val masked median R2 {np.median(r2[live]):.3f} mean R2 {r2[live].mean():.3f} | "
                   f"cat acc {cat_acc * 100:.1f}% ({time.time() - t0:.1f}s)")
        else:
            msg = f"epoch {ep + 1}: loss {tot_loss / n_train:.3f} ({time.time() - t0:.1f}s)"
        print(msg, flush=True)
        log.append(msg)

    P_mu, P_sd, P_cat = evaluate(va)
    r2 = r2_per_dim(P_mu, V[va], M[va])
    mae = (np.abs(P_mu - V[va]) * M[va]).sum(0) / (M[va].sum(0) + 1e-12)
    mu_tr = V[tr].mean(0)
    base_mae = (np.abs(V[va] - mu_tr) * M[va]).sum(0) / (M[va].sum(0) + 1e-12)
    cat_accs = {CAT_NAMES[ci]: float((P_cat[:, ci] == C[va, ci]).mean()) for ci in range(N_CATS)}

    torch.save(
        dict(
            kind="hybrid_v1",
            arch=a.arch,
            state=model.state_dict(),
            size=a.size,
            cat_sizes=CAT_SIZES,
        ),
        os.path.join(a.out, "encoder.pt"),
    )
    with open(os.path.join(a.out, "per_dim.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dim", "name", "category", "r2_masked", "mae_masked", "mae_if_guess_mean", "val_active_frac"])
        for d in range(N_DIMS):
            w.writerow([
                d, DIM_NAMES[d], DIM_CATEGORY[d],
                f"{r2[d]:.3f}", f"{mae[d]:.3f}", f"{base_mae[d]:.3f}", f"{M[va, d].mean():.3f}",
            ])

    live = [d for d in range(N_DIMS) if d not in STILL_IMAGE_INERT_DIMS and M[va, d].sum() > 2.0]
    summary = dict(
        arch=a.arch,
        params_m=round(n_params / 1e6, 2),
        n_train=n - n_val,
        n_val=n_val,
        epochs=a.epochs,
        median_r2=float(np.median(r2[live])),
        mean_r2=float(r2[live].mean()),
        mae=float(mae[live].mean()),
        mae_guess_mean=float(base_mae[live].mean()),
        mean_cat_accuracy=float(np.mean(list(cat_accs.values()))),
        cat_accuracy=cat_accs,
        dims_r2_over_0_8=int((r2[live] > 0.8).sum()),
        dims_r2_under_0_3=int((r2[live] < 0.3).sum()),
        log=log,
    )
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=2)
    print(json.dumps({k: v for k, v in summary.items() if k != "log"}, indent=2))
