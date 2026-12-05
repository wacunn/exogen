"""Image -> 120-D vector with the trained encoder; optionally re-render the estimate next to the input.

  python scripts/invert.py --model models/inverse/encoder.pt --images some.png other.png --rerender --out inv/
The encoder only knows images made by this renderer (same camera, lighting, background). Photos or
paintings of other aliens are out of distribution and will get a nearest-looking guess at best.
"""
import argparse, json, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
import numpy as np
import torch
from PIL import Image
from train_inverse import Encoder, device


def load(model_path):
    ck = torch.load(model_path, map_location="cpu", weights_only=False)
    m = Encoder()
    m(torch.zeros(1, 3, ck["size"], ck["size"]))
    m.load_state_dict(ck["state"])
    m.eval()
    return m, ck


def invert(model, ck, img: Image.Image):
    im = img.convert("RGB").resize((ck["size"], ck["size"]), Image.BILINEAR)
    x = torch.from_numpy(np.asarray(im).transpose(2, 0, 1).copy()).float()[None] / 255.0
    with torch.no_grad():
        y = model(x)[0].numpy()
    return np.clip(y * ck["sd"] + ck["mu"], -1, 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--images", nargs="+", required=True)
    ap.add_argument("--out", default="inversions")
    ap.add_argument("--rerender", action="store_true")
    ap.add_argument("--render-size", type=int, default=256)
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
        v = invert(model, ck, Image.open(p))
        stem = os.path.splitext(os.path.basename(p))[0]
        np.save(os.path.join(a.out, f"{stem}.npy"), v)
        if r:
            rp = os.path.join(a.out, f"{stem}_rerender.png")
            r.render(v, rp)
            src = Image.open(p).convert("RGB").resize((a.render_size, a.render_size))
            pair = Image.new("RGB", (a.render_size * 2, a.render_size))
            pair.paste(src, (0, 0)); pair.paste(Image.open(rp).convert("RGB"), (a.render_size, 0))
            pair.save(os.path.join(a.out, f"{stem}_pair.png"))
        print(stem, json.dumps([round(float(x), 3) for x in v]))
