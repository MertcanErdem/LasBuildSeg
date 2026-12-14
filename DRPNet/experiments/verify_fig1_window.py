# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
verify_fig1_window.py
=====================
Finalises the Fig. 1 ground window from the fitted pixel-to-ground mapping
(fit_fig1_window.py) and the measured panel edges, and checks it by drawing
the extracted Hicks Dome polygons over panel (j) of the original figure.

USAGE
-----
python verify_fig1_window.py --fig1-png fig1_600dpi.png --polygons polygons.gpkg \
    --window window.json --out check.png
"""
import argparse, json
import numpy as np
import geopandas as gpd
from PIL import Image
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# measured on the 600 dpi rendering: panel (i) and panel (j) boxes (x0, y0, x1, y1)
PANEL_I = (2556, 1413, 3353, 2169)
PANEL_J = (3389, 1413, 4185, 2169)
CROP_I_X0 = 2526          # left edge of the crop used by fit_fig1_window.py


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--fig1-png", required=True)
    ap.add_argument("--polygons", required=True)
    ap.add_argument("--window", required=True)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    w = json.load(open(a.window))
    sx, sy = w["scale_x_ft_per_px"], w["scale_y_ft_per_px"]
    bx, by = w["xmin"], w["ymax"]               # mapping origin of the crop
    u0 = PANEL_I[0] - CROP_I_X0
    u1 = PANEL_I[2] + 1 - CROP_I_X0
    v1 = PANEL_I[3] + 1 - PANEL_I[1]
    win = {"crs": w["crs"], "xmin": bx + sx * u0, "xmax": bx + sx * u1,
           "ymax": by, "ymin": by - sy * v1,
           "panel_px": [PANEL_I[2] - PANEL_I[0] + 1, v1],
           "n_pairs": w["n_pairs"], "residual_ft_median": w["residual_ft_median"],
           "method": "building centroids matched in panel (i); edges measured at 600 dpi"}
    json.dump(win, open(a.window, "w"), indent=1)
    print(json.dumps(win))

    im = np.asarray(Image.open(a.fig1_png).convert("RGB"))
    x0, y0, x1, y1 = PANEL_J
    pj = im[y0:y1 + 1, x0:x1 + 1]
    raw = gpd.read_file(a.polygons, layer="Raw_input").to_crs(win["crs"])
    fig, ax = plt.subplots(figsize=(6, 6 * pj.shape[0] / pj.shape[1]))
    ax.imshow(pj, extent=(win["xmin"], win["xmax"], win["ymin"], win["ymax"]))
    raw.boundary.plot(ax=ax, color="magenta", lw=0.6)
    ax.set_xlim(win["xmin"], win["xmax"]); ax.set_ylim(win["ymin"], win["ymax"])
    ax.set_title("original panel (j) with our extracted polygons (magenta)", fontsize=8)
    ax.axis("off")
    fig.savefig(a.out, dpi=110, bbox_inches="tight")


if __name__ == "__main__":
    main()
