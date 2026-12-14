# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
make_fig1.py
============
Redraws rows one and two of Fig. 1 (fig1.pdf), panels (a)-(j), from the Hicks
Dome data of the distributed benchmark run, on exactly the ground window of
the regularisation row (results/fig1_window.json, EPSG:6457, north up).

Everything that is a set of cells or a polygon is drawn as vector geometry:
classification and masks are traced cell by cell into polygons, alpha shapes
and footprints are drawn from their polygons, and the point cloud is drawn as
points. Only the three height grids (DSM, DTM, nDHM) are images, embedded at
their native 1 ftUS cells, repeated 4 x 4 so that a viewer that smooths images
still shows square cells. All text is vector.

Stage-one intermediates not kept by the run are recomputed with the settings
it recorded (outputs/hicksdome/hicksdome_summary.json): CSF on the last
returns (cloth resolution 2.0, rigidness 3, class threshold 0.1), DTM by
nearest ground return, candidate mask nDHM >= h_T, opening with a 3 x 3 kernel.

USAGE
-----
python make_fig1.py --bench $LBS_BENCHMARK \
    --window ../results/fig1_window.json --out ../fig1.pdf
"""
import argparse, json, os
import numpy as np
import geopandas as gpd
import rasterio, rasterio.features
from rasterio.windows import from_bounds
from scipy.ndimage import binary_opening
from scipy.spatial import cKDTree
import shapely.geometry
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Patch
from matplotlib.path import Path
from matplotlib.patches import PathPatch

plt.rcParams.update({"font.family": "sans-serif",
                     "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 6.3, "pdf.fonttype": 42, "savefig.pad_inches": 0.0,
                     "image.interpolation": "none"})
FIG_W = 509.0                      # pt, same as fig1_regrow.pdf
LEFT, PANEL_W, STEP = 0.0156, 0.186, 0.196
REPEAT = 4                         # each height cell becomes 4 x 4 image pixels
SITE = "hicksdome"
LAZ = "raw_las/USGS_LPC_IL_HicksDome_FluorsparDistrict_2019_D19_2339_5650.laz"
PTS = "_ptscache/USGS_LPC_IL_HicksDome_FluorsparDistrict_2019_D19_2339_5650_last.npy"
GROUND, NONGROUND = "#e3dccd", "#4a7a52"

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


def grid(path, win):
    """Window of a north-up or south-up 6457 grid, returned north-up with its
    exact ground extent (cell edges) and the transform of the north-up array."""
    with rasterio.open(path) as s:
        t = s.transform
        c0 = int(np.floor((win["xmin"] - t.c) / t.a))
        c1 = int(np.ceil((win["xmax"] - t.c) / t.a))
        if t.e > 0:                             # row 0 is the south edge
            r0 = int(np.floor((win["ymin"] - t.f) / t.e))
            r1 = int(np.ceil((win["ymax"] - t.f) / t.e))
        else:
            r0 = int(np.floor((t.f - win["ymax"]) / -t.e))
            r1 = int(np.ceil((t.f - win["ymin"]) / -t.e))
        a = s.read(1, window=((r0, r1), (c0, c1)), boundless=True,
                   fill_value=s.nodata if s.nodata is not None else 0).astype(float)
        if s.nodata is not None:
            a[a == s.nodata] = np.nan
        if t.e > 0:
            a = a[::-1]
            ytop = t.f + t.e * r1
        else:
            ytop = t.f + t.e * r0
        x0 = t.c + t.a * c0
        res = abs(t.a)
    ext = (x0, x0 + res * a.shape[1], ytop - res * a.shape[0], ytop)
    tr = rasterio.Affine(res, 0, x0, 0, -res, ytop)
    return a, ext, tr


def cell_polygons(mask, tr):
    """Exact outline of the true cells of a mask, as polygons."""
    m = mask.astype(np.uint8)
    return [shapely.geometry.shape(g) for g, v in
            rasterio.features.shapes(m, mask=m.astype(bool), transform=tr) if v == 1]


def draw_polys(ax, geoms, **kw):
    gpd.GeoSeries(geoms).plot(ax=ax, **kw)


def show_grid(ax, a, ext, cmap, vmin, vmax, bad):
    cm = plt.get_cmap(cmap).copy()
    cm.set_bad(bad)
    big = np.repeat(np.repeat(a, REPEAT, axis=0), REPEAT, axis=1)
    ax.imshow(np.ma.masked_invalid(big), extent=ext, cmap=cm, vmin=vmin, vmax=vmax,
              interpolation="none", origin="upper")


def panel(ax, label, win, bg):
    ax.set_facecolor(bg)
    ax.set_xlim(win["xmin"], win["xmax"]); ax.set_ylim(win["ymin"], win["ymax"])
    ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_edgecolor("#8c8c8c"); s.set_linewidth(0.5)
    ax.text(0.5, -0.05, label, transform=ax.transAxes, ha="center", va="top",
            fontsize=6.0)


def count(ax, text, colour="#1a1a1a"):
    ax.text(0.97, 0.03, text, transform=ax.transAxes, ha="right", va="bottom",
            fontsize=4.5, color=colour,
            bbox=dict(boxstyle="square,pad=0.25", fc="white", ec="#b5b5b5", lw=0.4, alpha=0.9))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default=os.environ.get("LBS_BENCHMARK", "benchmark"))
    ap.add_argument("--window", default="../results/fig1_window.json")
    ap.add_argument("--out", default="../fig1.pdf")
    ap.add_argument("--n-points", type=int, default=40000)
    a = ap.parse_args()
    B = a.bench
    win = json.load(open(a.window))
    summ = json.load(open(os.path.join(B, "outputs", SITE, f"{SITE}_summary.json")))
    hT, kernel, csfp = summ["height_threshold"], summ["kernel_size"], summ["csf"]
    m = 60.0                                     # ft of margin around the window
    bx = (win["xmin"] - m, win["xmax"] + m, win["ymin"] - m, win["ymax"] + m)

    def inwin(x, y, mm=0.0):
        return ((x >= win["xmin"] - mm) & (x <= win["xmax"] + mm) &
                (y >= win["ymin"] - mm) & (y <= win["ymax"] + mm))

    # (a) raw point cloud: all returns of the LAZ inside the window, random subset
    import laspy
    las = laspy.read(os.path.join(B, LAZ))
    x, y, z = np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)
    del las
    k = inwin(x, y)
    rng = np.random.default_rng(0)
    pick = rng.choice(np.flatnonzero(k), size=min(a.n_points, int(k.sum())), replace=False)
    ax_, ay_, az_ = x[pick], y[pick], z[pick]
    del x, y, z

    # (b) CSF on the last returns of the whole tile, settings of the run
    import CSF
    pts = np.ascontiguousarray(np.load(os.path.join(B, PTS)))
    csf = CSF.CSF()
    csf.params.bSloopSmooth = csfp["bSloopSmooth"]
    csf.params.cloth_resolution = csfp["cloth_resolution"]
    csf.params.rigidness = csfp["rigidness"]
    csf.params.class_threshold = csfp["class_threshold"]
    csf.setPointCloud(pts)
    gi, ni = CSF.VecInt(), CSF.VecInt()
    csf.do_filtering(gi, ni)
    is_ground = np.zeros(len(pts), bool)
    is_ground[np.fromiter(gi, dtype=np.int64, count=len(gi))] = True
    del csf, gi, ni
    near = inwin(pts[:, 0], pts[:, 1], m)
    P, G = pts[near], is_ground[near]
    del pts, is_ground

    # grids on the DSM cells
    dsm, ext, tr = grid(os.path.join(B, "outputs", SITE, "rasters", "dsm.tif"), win)
    ndhm, ext_n, tr_n = grid(os.path.join(B, "outputs", SITE, "rasters", "ndhm.tif"), win)
    H, W = dsm.shape
    cx = tr.c + tr.a * (np.arange(W) + 0.5)
    cy = tr.f + tr.e * (np.arange(H) + 0.5)
    # class of a cell: non-ground when the last return nearest its centre is non-ground
    tree = cKDTree(P[:, :2])
    qx, qy = np.meshgrid(cx, cy)
    d, idx = tree.query(np.column_stack((qx.ravel(), qy.ravel())), k=1)
    nongr = (~G[idx]).reshape(H, W) & np.isfinite(dsm)
    # DTM: nearest ground return, as build_ndhm does
    gt_ = cKDTree(P[G, :2])
    _, gidx = gt_.query(np.column_stack((qx.ravel(), qy.ravel())), k=1)
    dtm = P[G, 2][gidx].reshape(H, W)
    dtm[~np.isfinite(dsm)] = np.nan

    # (f) candidate mask and (g) opening, as extract_footprints does
    cand = np.nan_to_num(ndhm, nan=-1) >= hT
    opened = binary_opening(cand, structure=np.ones((kernel, kernel), bool))
    alpha = gpd.read_file(os.path.join(B, "outputs", SITE, "polygons",
                                       "raw_alpha_buildings.geojson")).to_crs(win["crs"])
    foot = gpd.read_file(os.path.join(B, "outputs", SITE, "polygons",
                                      "extracted_buildings.geojson")).to_crs(win["crs"])
    # holes wound against their exterior, so a courtyard is not filled when drawn
    alpha["geometry"] = alpha.geometry.normalize().reverse()
    foot["geometry"] = foot.geometry.normalize().reverse()

    def raster_count(gdf):
        r = rasterio.features.rasterize(((g, 1) for g in gdf.geometry), out_shape=(H, W),
                                        transform=tr, fill=0, dtype="uint8")
        return r

    inside = np.zeros((H, W), bool)                   # cells whose centre is in the window
    inside[np.ix_((cy >= win["ymin"]) & (cy <= win["ymax"]),
                  (cx >= win["xmin"]) & (cx <= win["xmax"]))] = True
    n_f = int((cand & inside).sum()); n_g = int((opened & inside).sum())
    n_h = int((raster_count(alpha).astype(bool) & inside).sum())
    n_i = int((raster_count(foot).astype(bool) & inside).sum())
    print("counts f-i:", n_f, n_g, n_h, n_i)

    # ---------------------------------------------------------------- drawing
    pw, ph = win["panel_px"]
    side_w = PANEL_W * FIG_W
    side_h = side_w * ph / pw
    row_h = side_h + HEAD + PADT + LAB                # same row height as fig1_regrow
    fig_h = 2 * row_h + GAP
    fig = plt.figure(figsize=(FIG_W / 72, fig_h / 72))
    fig.patch.set_facecolor("white")
    axs = []
    for r, head in enumerate(["Terrain normalisation", "Building outline extraction"]):
        top = 1.0 - r * (row_h + GAP) / fig_h
        stage_frame(fig, fig_h, top, row_h, r, head)
        if r == 1:
            stage_arrow(fig, fig_h, top + GAP / 2 / fig_h, 1)
        bottom = top - (HEAD + PADT + side_h) / fig_h
        row = [fig.add_axes([LEFT + i * STEP, bottom, PANEL_W, side_h / fig_h])
               for i in range(5)]
        for i in range(4):                            # arrows between panels
            xa = LEFT + i * STEP + PANEL_W
            fig.text(xa + (STEP - PANEL_W) / 2, bottom + side_h / fig_h / 2, "\u203A",
                     ha="center", va="center", fontsize=8, color="#555555")
        axs += row

    zlo, zhi = np.nanpercentile(dsm, [1, 99.5])
    # (a)
    ax = axs[0]
    o = np.argsort(az_)
    ax.scatter(ax_[o], ay_[o], c=az_[o], s=1.1, cmap="viridis", vmin=zlo, vmax=zhi,
               linewidths=0, rasterized=True)
    count(ax, f"{thousands(len(az_))} pts")
    # (b)
    ax = axs[1]
    draw_polys(ax, cell_polygons(nongr, tr), fc=NONGROUND, ec="none")
    ax.legend(handles=[Patch(fc=GROUND, ec="none", label="ground"),
                       Patch(fc=NONGROUND, ec="none", label="non-ground")],
              loc="lower right", fontsize=4.5, frameon=True, framealpha=0.85,
              handlelength=1.0, handleheight=0.8, borderpad=0.3, labelspacing=0.2)
    # (c), (d) share one height scale so the two surfaces can be compared
    show_grid(axs[2], dsm, ext, "viridis", zlo, zhi, "white")
    show_grid(axs[3], dtm, ext, "viridis", zlo, zhi, "white")
    # (e)
    # upper end at twice the median candidate height puts roofs mid-scale (orange)
    show_grid(axs[4], np.clip(ndhm, 0, None), ext_n, "viridis", 0,
              2.0 * np.nanmedian(ndhm[cand]), "white")
    # (f)-(i)
    draw_polys(axs[5], cell_polygons(cand, tr), fc="#3d3d3d", ec="none")
    draw_polys(axs[6], cell_polygons(opened, tr), fc="#3d3d3d", ec="none")
    alpha.plot(ax=axs[7], fc="#3d3d3d", ec="none")
    foot.plot(ax=axs[8], fc="#3d3d3d", ec="none")
    for ax, n in zip(axs[5:9], [n_f, n_g, n_h, n_i]):
        count(ax, f"{thousands(n)} cells")
    # (j)
    foot.boundary.plot(ax=axs[9], color="#1f5fbf", lw=0.8)

    labels = ["(a) raw point cloud", "(b) CSF cloth simulation", "(c) DSM (NN interp.)",
              "(d) DTM (CSF)", "(e) nDHM = DSM \u2212 DTM",
              "(f) adaptive threshold mask", "(g) after morph. opening",
              "(h) alpha shapes", "(i) after TRI filtering", "(j) final footprints"]
    bgs = ["white", GROUND, "white", "white", "white"] + ["white"] * 5
    for ax, lab, bg in zip(axs, labels, bgs):
        panel(ax, lab, win, bg)
    fig.savefig(a.out, dpi=600)               # the point cloud is embedded at 600 dpi
    print("wrote", a.out)


def thousands(n):
    """Journal style: a space as thousands separator from 10 000 on, none below."""
    return f"{n:,}".replace(",", " ") if n >= 10000 else str(n)


if __name__ == "__main__":
    main()
