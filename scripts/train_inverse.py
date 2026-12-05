"""Train an image -> 120-D vector encoder on rendered (image, vector) pairs and report per-dimension recoverability.

  python scripts/train_inverse.py --data data/train --out models/inverse --epochs 40
Uses Apple-silicon MPS or CUDA when available.
"""
import argparse, csv, json, os, sys, time
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
import torch.nn as nn
from PIL import Image
from exogen.latent import DIM_NAMES, DIM_CATEGORY, STILL_IMAGE_INERT_DIMS


def block(cin, cout):
    return nn.Sequential(
        nn.Conv2d(cin, cout, 3, 2, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True),
        nn.Conv2d(cout, cout, 3, 1, 1, bias=False), nn.BatchNorm2d(cout), nn.ReLU(inplace=True))


class Encoder(nn.Module):
    def __init__(self, n_out=120, width=32):
        super().__init__()
        w = width
        self.features = nn.Sequential(block(3, w), block(w, 2 * w), block(2 * w, 4 * w), block(4 * w, 6 * w), block(6 * w, 8 * w))
        self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.2), nn.LazyLinear(512), nn.ReLU(inplace=True), nn.Linear(512, n_out))

    def forward(self, x):
        # keep the spatial map (4x4 at 128px): feature position matters for faces
        return self.head(self.features(x))


def load_images(folder, n, size):
    arr = np.zeros((n, 3, size, size), np.uint8)
    for i in range(n):
        im = Image.open(os.path.join(folder, "images", f"{i:06d}.png")).convert("RGB")
        if im.size != (size, size):
            im = im.resize((size, size), Image.BILINEAR)
        arr[i] = np.asarray(im).transpose(2, 0, 1)
    return arr


def device():
    if torch.backends.mps.is_available():
        return torch.device("mps")
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def r2_per_dim(pred, true):
    ss_res = ((pred - true) ** 2).sum(0)
    ss_tot = ((true - true.mean(0)) ** 2).sum(0) + 1e-12
    return 1 - ss_res / ss_tot


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--size", type=int, default=128)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--n", type=int, default=None, help="use the first n images (default: all rendered)")
    ap.add_argument("--threads", type=int, default=0)
    a = ap.parse_args()
    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(0)
    os.makedirs(a.out, exist_ok=True)

    V = np.load(os.path.join(a.data, "vectors.npy")).astype(np.float32)
    n_avail = len([f for f in os.listdir(os.path.join(a.data, "images")) if f.endswith(".png")])
    n = min(a.n or n_avail, n_avail, len(V))
    X = load_images(a.data, n, a.size)
    V = V[:n]
    n_val = int(n * a.val_frac)
    tr, va = slice(0, n - n_val), slice(n - n_val, n)
    mu, sd = V[tr].mean(0), np.maximum(V[tr].std(0), 0.05)
    mask = np.ones(120, np.float32)
    mask[list(STILL_IMAGE_INERT_DIMS)] = 0.0

    dev = device()
    model = Encoder().to(dev)
    model(torch.zeros(1, 3, a.size, a.size, device=dev))  # materialise lazy layer
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=1e-3)
    steps = a.epochs * ((n - n_val + a.batch - 1) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, a.lr, total_steps=steps, pct_start=0.15)
    Xt = torch.from_numpy(X)
    Yt = torch.from_numpy((V - mu) / sd)
    Mt = torch.from_numpy(mask).to(dev)

    def predict(idx_slice):
        model.eval()
        out = []
        with torch.no_grad():
            for i in range(idx_slice.start, idx_slice.stop, 256):
                xb = Xt[i:min(i + 256, idx_slice.stop)].to(dev).float() / 255.0
                out.append(model(xb).cpu())
        return torch.cat(out).numpy() * sd + mu

    log = []
    for ep in range(a.epochs):
        model.train()
        perm = torch.randperm(n - n_val)
        t0, tot = time.time(), 0.0
        for k in range(0, len(perm), a.batch):
            idx = perm[k:k + a.batch]
            xb = Xt[idx].to(dev).float() / 255.0
            # mild photometric jitter so the encoder doesn't key on exact exposure
            xb = (xb * (1 + 0.08 * (torch.rand(len(idx), 1, 1, 1, device=dev) - 0.5))).clamp(0, 1)
            yb = Yt[idx].to(dev)
            loss = (((model(xb) - yb) ** 2) * Mt).sum(1).mean() / Mt.sum()
            opt.zero_grad(); loss.backward(); opt.step(); sched.step()
            tot += loss.item() * len(idx)
        if ep % 5 == 4 or ep == a.epochs - 1:
            P = predict(va)
            r2 = r2_per_dim(P, V[va])
            live = np.array([d for d in range(120) if mask[d]])
            msg = f"epoch {ep + 1}: train {tot / len(perm):.3f}  val median R2 {np.median(r2[live]):.3f}  mean R2 {r2[live].mean():.3f}  ({time.time() - t0:.0f}s/epoch)"
        else:
            msg = f"epoch {ep + 1}: train {tot / len(perm):.3f} ({time.time() - t0:.0f}s/epoch)"
        print(msg, flush=True)
        log.append(msg)

    P = predict(va)
    r2 = r2_per_dim(P, V[va])
    mae = np.abs(P - V[va]).mean(0)
    base_mae = np.abs(V[va] - mu).mean(0)
    torch.save(dict(state=model.state_dict(), mu=mu, sd=sd, size=a.size), os.path.join(a.out, "encoder.pt"))
    with open(os.path.join(a.out, "per_dim.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["dim", "name", "category", "r2", "mae", "mae_if_guess_mean"])
        for d in range(120):
            w.writerow([d, DIM_NAMES[d], DIM_CATEGORY[d], f"{r2[d]:.3f}", f"{mae[d]:.3f}", f"{base_mae[d]:.3f}"])
    live = [d for d in range(120) if mask[d]]
    summary = dict(n_train=n - n_val, n_val=n_val, epochs=a.epochs, median_r2=float(np.median(r2[live])),
                   mean_r2=float(r2[live].mean()), mae=float(mae[live].mean()), mae_guess_mean=float(base_mae[live].mean()),
                   dims_r2_over_0_8=int((r2[live] > 0.8).sum()), dims_r2_under_0_3=int((r2[live] < 0.3).sum()), log=log)
    json.dump(summary, open(os.path.join(a.out, "summary.json"), "w"), indent=1)
    print(json.dumps({k: v for k, v in summary.items() if k != "log"}, indent=1))
