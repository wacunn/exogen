"""Invert any image -> EXO-GEN genome (10 categorical posteriors + 120 continuous values & uncertainties).

Supports both the deep `HybridEncoder` (with OOD/VAE uncertainty & categorical posteriors)
and legacy v0.2 `Encoder` checkpoints seamlessly.

  python scripts/invert.py --model models/inverse/encoder.pt --images some.png --rerender --out inv/
"""
from __future__ import annotations

import argparse, json, os, sys
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, SCRIPT_DIR)

import numpy as np
import torch
from PIL import Image
from exogen.latent import CAT_NAMES, CAT_OPTIONS, infer_cats_from_vector
from train_inverse import Encoder, HybridEncoder, device


def load(model_path: str, dev: torch.device | None = None):
    dev = dev or device()
    ck = torch.load(model_path, map_location="cpu", weights_only=False)
    if ck.get("kind") == "hybrid_v1":
        m = HybridEncoder(arch=ck.get("arch", "base"), cat_sizes=ck["cat_sizes"])
        m.load_state_dict(ck["state"])
    else:
        m = Encoder()
        m(torch.zeros(1, 3, ck["size"], ck["size"]))
        m.load_state_dict(ck["state"])
    m.to(dev).eval()
    ck["_device"] = dev
    return m, ck


def invert_full(model, ck, img: Image.Image) -> dict:
    dev = ck.get("_device", torch.device("cpu"))
    im = img.convert("RGB").resize((ck["size"], ck["size"]), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(im).transpose(2, 0, 1).copy()).float()[None].to(dev) / 255.0
    with torch.no_grad():
        if ck.get("kind") == "hybrid_v1":
            mu, lv, cat_logits = model(x)
            vec = np.clip(mu[0].cpu().numpy(), -1.0, 1.0).astype(np.float32)
            sigma = torch.exp(0.5 * lv[0]).cpu().numpy().astype(np.float32)
            cats = {}
            cat_probs = {}
            for ci, cid in enumerate(CAT_NAMES):
                probs = torch.softmax(cat_logits[ci][0], dim=-1).cpu().numpy()
                opts = CAT_OPTIONS[cid]
                best = int(probs.argmax())
                cats[cid] = opts[best]
                cat_probs[cid] = {opts[j]: round(float(probs[j]), 4) for j in range(len(opts))}
            return dict(vector=vec, uncertainty=sigma, cats=cats, cat_probs=cat_probs)
        else:
            y = model(x)[0].cpu().numpy()
            vec = np.clip(y * ck["sd"] + ck["mu"], -1.0, 1.0).astype(np.float32)
            return dict(vector=vec, uncertainty=None, cats=infer_cats_from_vector(vec), cat_probs=None)


def invert(model, ck, img: Image.Image) -> np.ndarray:
    """Backward-compatible helper returning the 120-D numpy vector."""
    return invert_full(model, ck, img)["vector"]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--out", default="inversions")
    ap.add_argument("--rerender", action="store_true")
    ap.add_argument("--render-size", type=int, default=384)
    ap.add_argument("--samples", type=int, default=32)
    ap.add_argument("--device", default="AUTO")
    a = ap.parse_args()

    os.makedirs(a.out, exist_ok=True)
    model, ck = load(a.model)
    r = None
    if a.rerender:
        from exogen.render import AlienRenderer, RenderSettings
        r = AlienRenderer(RenderSettings(size=a.render_size, samples=a.samples, device=a.device))

    for p in a.images:
        res = invert_full(model, ck, Image.open(p))
        v, cats = res["vector"], res["cats"]
        stem = os.path.splitext(os.path.basename(p))[0]
        np.save(os.path.join(a.out, f"{stem}.npy"), v)
        payload = dict(
            cats=cats,
            vector=[round(float(x), 4) for x in v],
            uncertainty=([round(float(s), 4) for s in res["uncertainty"]] if res["uncertainty"] is not None else None),
            cat_probs=res["cat_probs"],
        )
        with open(os.path.join(a.out, f"{stem}.json"), "w") as f:
            json.dump(payload, f, indent=2)
        if r:
            rp = os.path.join(a.out, f"{stem}_rerender.png")
            r.render(v, rp, cats=cats)
            src = Image.open(p).convert("RGB").resize((a.render_size, a.render_size), Image.LANCZOS)
            pair = Image.new("RGB", (a.render_size * 2, a.render_size))
            pair.paste(src, (0, 0))
            pair.paste(Image.open(rp).convert("RGB"), (a.render_size, 0))
            pair.save(os.path.join(a.out, f"{stem}_pair.png"))
        print(stem, "cats=", cats)
