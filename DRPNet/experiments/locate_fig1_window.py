# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
locate_fig1_window.py
=====================
Finds the ground window shown in the panels of the original fig1.pdf, so that
the regularisation row can show exactly the same area. Panel (e) (nDHM) of the
original figure is cut out of a high-resolution rendering and matched against
the Hicks Dome nDHM raster (north-up) by a brute-force search over square crops
(position and size), using the correlation of above-ground masks.

USAGE
-----
python locate_fig1_window.py --fig1-png fig1_600dpi.png --ndhm ndhm.tif --out window.json
"""
import argparse, json
import numpy as np
import rasterio
from PIL import Image

LEFT, PANEL_W, STEP = 0.0156, 0.186, 0.196      # panel geometry, share of width
N = 96                                          # comparison resolution


def panel_e(png):
    im = np.asarray(Image.open(png).convert("RGB")).astype(float)
    H, W, _ = im.shape
    x0, x1 = int((LEFT + 4 * STEP) * W), int((LEFT + 4 * STEP + PANEL_W) * W)
    col = im[:, x0:x1]
    nonwhite = (col.sum(axis=2) < 700).mean(axis=1) > 0.9     # rows inside the panel
    rows = np.where(nonwhite)[0]
    y0 = rows[0]
    y1 = y0
    while y1 + 1 < H and nonwhite[y1 + 1]:
        y1 += 1
    p = col[y0:y1 + 1]
    # orange buildings / vegetation on black: brightness marks above-ground cells
    bright = p.max(axis=2) > 60
    return bright, (x0, y0, x1, y1)


def resize(mask, n=N):
    return np.asarray(Image.fromarray((mask * 255).astype(np.uint8)).resize((n, n), Image.BILINEAR)) / 255.0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig1-png", required=True)
    ap.add_argument("--ndhm", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    target, box = panel_e(a.fig1_png)
    t = resize(target)
    t = (t - t.mean()) / (t.std() + 1e-9)

    with rasterio.open(a.ndhm) as r:
        h = r.read(1)
        tr = r.transform
        crs = r.crs.to_string()
    flipped = tr.e > 0                     # rows run south to north
    if flipped:
        h = h[::-1]
    mask = (h > 2.0).astype(float)
    S = mask.shape[0]

    best = (-1, None)
    for size in range(300, S + 1, 25):
        step = max(10, size // 20)
        for y in range(0, S - size + 1, step):
            for x in range(0, S - size + 1, step):
                c = resize(mask[y:y + size, x:x + size])
                c = (c - c.mean()) / (c.std() + 1e-9)
                score = float((c * t).mean())
                if score > best[0]:
                    best = (score, (x, y, size))
    # refine around the best window
    score, (bx, by, bs) = best
    for size in range(max(200, bs - 30), min(S, bs + 31), 3):
        for y in range(max(0, by - 15), min(S - size, by + 15) + 1, 3):
            for x in range(max(0, bx - 15), min(S - size, bx + 15) + 1, 3):
                c = resize(mask[y:y + size, x:x + size])
                c = (c - c.mean()) / (c.std() + 1e-9)
                s = float((c * t).mean())
                if s > score:
                    score, (bx, by, bs) = s, (x, y, size)

    # pixel window (north-up rows) -> ground coordinates in the raster CRS
    res = abs(tr.a)
    xmin = tr.c + bx * res
    xmax = xmin + bs * res
    if flipped:
        ytop = tr.f + S * res - by * res       # north edge
    else:
        ytop = tr.f - by * res
    ybot = ytop - bs * res
    out = {"crs": crs, "xmin": xmin, "xmax": xmax, "ymin": ybot, "ymax": ytop,
           "pixel_window": [bx, by, bs], "correlation": round(score, 3),
           "panel_box_px": [int(v) for v in box]}
    with open(a.out, "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out))


if __name__ == "__main__":
    main()
