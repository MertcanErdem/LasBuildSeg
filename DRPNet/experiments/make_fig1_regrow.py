# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
make_fig1_regrow.py
===================
Draws the "Regularisation" row that is set below Fig. 1 (fig1.pdf) in the
manuscript. Every panel shows exactly the ground window of panels (a)-(j) of
the original figure, found by locate/fit/verify_fig1_window.py
(results/fig1_window.json, EPSG:6457, north up), with the same panel size,
position and label style as the rows above.

Panels: (k) footprints of stage two; (l) DRP-Net footprints; (m) both
overlaid; (n) GIS Cup reference footprints; (o) DRP-Net over the reference.

USAGE
-----
python make_fig1_regrow.py --results ../results --window ../results/fig1_window.json \
    --out ../fig1_regrow.pdf
"""
import argparse, json, os
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

BG, RAW, DRP, REF = "white", "#3d3d3d", "#1f5fbf", "#c8c8c8"
plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 6.3, "pdf.fonttype": 42, "savefig.pad_inches": 0.0})
FIG_W = 509.0                      # width of fig1.pdf, pt
# panel geometry of the fig1.pdf rows, measured on the rendered page (share of width)
LEFT, PANEL_W, STEP = 0.0156, 0.186, 0.196

# framed, numbered stages (same look in fig1.pdf and fig1_regrow.pdf)
from matplotlib.patches import FancyBboxPatch
HEAD, PADT, LAB, GAP = 12.0, 3.0, 11.0, 11.0      # pt: header strip, pad, label room, gap with arrow
STAGE_C = [("#4d4d4d", "#f7f7f7")] * 3          # neutral frames; the panels carry the colour


def stage_frame(fig, fig_h, top, row_h, k, title):
    """Thin grey frame of stage k (0, 1, 2) from figure-fraction `top` down by row_h pt, with a
    dark number badge and the stage name."""
    edge, fill = STAGE_C[k]
    y0 = top - row_h / fig_h
    fig.patches.append(FancyBboxPatch((0.004, y0), 0.992, row_h / fig_h,
                                      boxstyle="round,pad=0,rounding_size=0.004",
                                      transform=fig.transFigure, fc=fill, ec="#b5b5b5", lw=0.6, zorder=-2))
    fig.text(0.016, top - HEAD / 2 / fig_h, f"{k + 1}", color="white", fontsize=6.3, fontweight="bold",
             va="center", ha="center", zorder=3,
             bbox=dict(boxstyle="circle,pad=0.22", fc=edge, ec="none"))
    fig.text(0.031, top - HEAD / 2 / fig_h, "Stage %d  |  %s" % (k + 1, title), color="#1a1a1a",
             fontsize=6.8, fontweight="bold", va="center", ha="left", zorder=3)


def stage_arrow(fig, fig_h, y_mid, k):
    fig.text(0.5, y_mid, "\u25BC", color="#8c8c8c", fontsize=7, ha="center", va="center")


def panel(ax, label, win):
    ax.set_facecolor(BG)
    ax.set_xlim(win["xmin"], win["xmax"]); ax.set_ylim(win["ymin"], win["ymax"])
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():          # same frame as panels (a)-(j)
        s.set_edgecolor("#8c8c8c"); s.set_linewidth(0.5)
    ax.text(0.5, -0.05, label, transform=ax.transAxes, ha="center", va="top",
            fontsize=6.0)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="../results")
    ap.add_argument("--window", default="../results/fig1_window.json")
    ap.add_argument("--out", default="../fig1_regrow.pdf")
    a = ap.parse_args()
    win = json.load(open(a.window))
    gp = os.path.join(a.results, "hicksdome", "polygons.gpkg")
    raw = gpd.read_file(gp, layer="Raw_input").to_crs(win["crs"])
    drp = gpd.read_file(gp, layer="DRP-Net").to_crs(win["crs"])
    ref = gpd.read_file(gp, layer="reference").to_crs(win["crs"])
    ref["geometry"] = ref.geometry.normalize().reverse()   # holes wound against exterior

    pw, ph = win["panel_px"]                       # original panel aspect
    side_w = PANEL_W * FIG_W
    side_h = side_w * ph / pw
    row_h = side_h + HEAD + PADT + LAB
    fig_h = row_h + GAP
    fig = plt.figure(figsize=(FIG_W / 72, fig_h / 72))
    fig.patch.set_facecolor("white")
    top = 1.0 - GAP / fig_h
    stage_frame(fig, fig_h, top, row_h, 2, "Regularisation with DRP-Net")
    stage_arrow(fig, fig_h, 1.0 - GAP / 2 / fig_h, 2)
    bottom, h = top - (HEAD + PADT + side_h) / fig_h, side_h / fig_h
    axs = [fig.add_axes([LEFT + i * STEP, bottom, PANEL_W, h]) for i in range(5)]

    raw.boundary.plot(ax=axs[0], color=RAW, lw=0.6)
    drp.boundary.plot(ax=axs[1], color=DRP, lw=0.8)
    raw.boundary.plot(ax=axs[2], color=RAW, lw=0.45)
    drp.boundary.plot(ax=axs[2], color=DRP, lw=0.8)
    ref.plot(ax=axs[3], fc=REF, ec="none")
    ref.plot(ax=axs[4], fc=REF, ec="none")
    drp.boundary.plot(ax=axs[4], color=DRP, lw=0.8)
    labels = ["(k) stage-two outlines", "(l) DRP-Net outlines",
              "(m) (k) and (l) overlaid", "(n) reference footprints",
              "(o) DRP-Net over reference"]
    for ax, lab in zip(axs, labels):
        panel(ax, lab, win)
    # 50 m scale bar (window units are US survey feet)
    ft = 50 / 0.3048006
    x0 = win["xmin"] + 0.05 * (win["xmax"] - win["xmin"])
    y0 = win["ymin"] + 0.05 * (win["ymax"] - win["ymin"])
    axs[0].plot([x0, x0 + ft], [y0, y0], color=RAW, lw=1.0)
    axs[0].text(x0 + ft / 2, y0 + 0.025 * (win["ymax"] - win["ymin"]), "50 m",
                color=RAW, ha="center", va="bottom", fontsize=4.5)
    fig.savefig(a.out)
    print("wrote", a.out)


if __name__ == "__main__":
    main()
