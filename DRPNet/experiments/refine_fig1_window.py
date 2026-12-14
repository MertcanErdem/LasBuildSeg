# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
refine_fig1_window.py
=====================
Refines the window found by locate_fig1_window.py: the panel aspect ratio is
taken from the original panel, and position and size are searched locally at
a finer comparison resolution. Updates the window JSON in place.

USAGE
-----
python refine_fig1_window.py --fig1-png fig1_600dpi.png --ndhm ndhm.tif --window window.json
"""
import argparse, json
import numpy as np
import rasterio
from PIL import Image

N = 192


def norm(a):
    return (a - a.mean()) / (a.std() + 1e-9)


def resize(a, w, h):
    return np.asarray(Image.fromarray((a * 255).astype(np.uint8)).resize((w, h), Image.BILINEAR)) / 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig1-png", required=True)
    ap.add_argument("--ndhm", required=True)
    ap.add_argument("--window", required=True)
    a = ap.parse_args()
    w = json.load(open(a.window))
    x0, y0, x1, y1 = w["panel_box_px"]
    im = np.asarray(Image.open(a.fig1_png).convert("RGB")).astype(float)[y0:y1 + 1, x0:x1 + 1]
    aspect = im.shape[1] / im.shape[0]                  # width / height of the panel
    tw, th = N, int(round(N / aspect))
    t = norm(resize((im.max(axis=2) > 60).astype(float), tw, th))

    with rasterio.open(a.ndhm) as r:
        h = r.read(1); tr = r.transform
    h = h[::-1] if tr.e > 0 else h
    mask = (h > 2.0).astype(float)
    S = mask.shape[0]
    bx, by, bs = w["pixel_window"]
    best = (-1, None)
    for wd in range(bs - 40, bs + 41, 2):
        ht = int(round(wd / aspect))
        for y in range(by - 40, by + 41, 2):
            for x in range(bx - 40, bx + 41, 2):
                if x < 0 or y < 0 or x + wd > S or y + ht > S:
                    continue
                c = norm(resize(mask[y:y + ht, x:x + wd], tw, th))
                s = float((c * t).mean())
                if s > best[0]:
                    best = (s, (x, y, wd, ht))
    s, (x, y, wd, ht) = best
    res = abs(tr.a)
    xmin = tr.c + x * res
    ytop = (tr.f + S * res - y * res) if tr.e > 0 else (tr.f - y * res)
    w.update(xmin=xmin, xmax=xmin + wd * res, ymax=ytop, ymin=ytop - ht * res,
             pixel_window=[x, y, wd, ht], correlation=round(s, 3), aspect=round(aspect, 4))
    json.dump(w, open(a.window, "w"), indent=1)
    print(json.dumps(w))


if __name__ == "__main__":
    main()
