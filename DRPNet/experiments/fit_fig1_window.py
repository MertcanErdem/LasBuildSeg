# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
fit_fig1_window.py
==================
Exact ground window of the panels of the original fig1.pdf. Building blobs in
panel (i) ("after TRI filtering", white buildings on black) are paired with the
centroids of the extracted Hicks Dome buildings, starting from the approximate
window found by locate_fig1_window.py, and the pixel-to-ground mapping
(separate scale and offset for x and y) is fitted by least squares, iterating
the pairing. The window is where the corners of the panel map to.

USAGE
-----
python fit_fig1_window.py --fig1-png fig1_600dpi.png --polygons polygons.gpkg --window window.json
"""
import argparse, json
import numpy as np
import geopandas as gpd
from PIL import Image
from scipy import ndimage

LEFT, PANEL_W, STEP = 0.0156, 0.186, 0.196


def panel_box(im, col_index, row_index, height):
    """Box of one panel. Rows are found as runs of mostly non-white rows (a
    panel with white buildings still has a dark background over most of each
    row); the panel height is fixed to that of the verified first-row panel."""
    H, W, _ = im.shape
    x0 = int((LEFT + col_index * STEP) * W) + 5
    x1 = int((LEFT + col_index * STEP + PANEL_W) * W) - 5
    dark = (im[:, x0:x1].sum(axis=2) < 700).mean(axis=1) > 0.5
    runs, start = [], None
    for y, d in enumerate(dark):
        if d and start is None:
            start = y
        if not d and start is not None:
            runs.append((start, y - 1)); start = None
    runs = [r for r in runs if r[1] - r[0] > 0.8 * height]
    y0 = runs[row_index][0]
    y1 = y0 + height - 1
    # exact left/right edges of the dark panel on its middle row
    mid = im[(y0 + y1) // 2]
    dk = mid.sum(axis=1) < 700
    xs = np.where(dk[x0 - 40:x1 + 40])[0] + x0 - 40
    return xs[0], y0, xs[-1], y1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig1-png", required=True)
    ap.add_argument("--polygons", required=True)
    ap.add_argument("--window", required=True)
    a = ap.parse_args()
    w = json.load(open(a.window))
    im = np.asarray(Image.open(a.fig1_png).convert("RGB")).astype(float)
    hb = w["panel_box_px"]                          # verified panel (e) box
    x0, y0, x1, y1 = panel_box(im, 3, 1, hb[3] - hb[1] + 1)   # panel (i): column 4, row 2
    print("panel (i) box", x0, y0, x1, y1)
    p = im[y0:y1 + 1, x0:x1 + 1]
    Hp, Wp = p.shape[:2]
    white = p.min(axis=2) > 150
    lab, n = ndimage.label(white)
    sizes = ndimage.sum(white, lab, range(1, n + 1))
    keep = [i + 1 for i, s in enumerate(sizes) if s > 400]
    cpx = np.array(ndimage.center_of_mass(white, lab, keep))[:, ::-1]   # (u, v)

    raw = gpd.read_file(a.polygons, layer="Raw_input").to_crs(w["crs"])
    cg = np.array([[c.x, c.y] for c in raw.geometry.centroid])

    ax_ = (w["xmax"] - w["xmin"]) / Wp; bx_ = w["xmin"]
    ay_ = -(w["ymax"] - w["ymin"]) / Hp; by_ = w["ymax"]
    for it in range(6):
        X = ax_ * cpx[:, 0] + bx_
        Y = ay_ * cpx[:, 1] + by_
        d = np.hypot(X[:, None] - cg[None, :, 0], Y[:, None] - cg[None, :, 1])
        j = d.argmin(axis=1)
        ok = d[np.arange(len(j)), j] < (40 if it < 2 else 15)
        u, v = cpx[ok, 0], cpx[ok, 1]
        gx, gy = cg[j[ok], 0], cg[j[ok], 1]
        ax_, bx_ = np.polyfit(u, gx, 1)
        ay_, by_ = np.polyfit(v, gy, 1)
    resid = np.hypot(ax_ * u + bx_ - gx, ay_ * v + by_ - gy)
    w.update(xmin=float(bx_), xmax=float(ax_ * Wp + bx_),
             ymax=float(by_), ymin=float(ay_ * Hp + by_),
             panel_px=[int(Wp), int(Hp)], n_pairs=int(ok.sum()),
             residual_ft_median=round(float(np.median(resid)), 2),
             scale_x_ft_per_px=round(float(ax_), 4), scale_y_ft_per_px=round(float(-ay_), 4),
             method="building centroids, panel (i)")
    json.dump(w, open(a.window, "w"), indent=1)
    print(json.dumps(w))


if __name__ == "__main__":
    main()
