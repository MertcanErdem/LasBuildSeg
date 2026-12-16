# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
figure_options_v3.py
====================
Five more candidate figures, all pictures rather than charts (none is in the paper):
  G01 the Hicks Dome point cloud in perspective, coloured by height
  G02 building close-ups: the same buildings regularised by ArcGIS, Building Regulariser and DRP-Net
  G03 how DRP-Net's training examples are made: an OpenStreetMap outline, perturbed copies and the
      network's correction
  G04 what the area gates and ruggedness screening remove at Purdue campus (outlines over the
      ruggedness raster)
  G05 a block model (LoD1) of DRP-Net footprints extruded to their mean height, City of London
Run from Revised/ with base Anaconda (laspy, rasterio, torch):
    python code/figure_options_v3.py <output folder> [G01 ...]
"""
import json
import os
import sys

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "drpnet"))
OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
R = "results"
# data folders: set LBS_BENCHMARK (and LBS_GEOCUP) to where the benchmark data are
BENCH = os.environ.get("LBS_BENCHMARK", "benchmark")
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
REF_FILL, RAW_C, DRP_C, ARC_C, BR_C = "#d9d8d3", "#52514e", "#2a78d6", "#b2361f", "#7a4fb5"
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7, "pdf.fonttype": 42,
    "savefig.bbox": "tight", "savefig.pad_inches": 0.03})


def save(fig, name, dpi=220):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=dpi)
    fig.savefig(os.path.join(OUT, name + ".pdf"), dpi=300)
    plt.close(fig)
    print("wrote", name)


def clean(ax, box=None):
    if box:
        ax.set_xlim(box[0], box[2]); ax.set_ylim(box[1], box[3])
    ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(GRID)


# ── G01 point cloud in perspective ────────────────────────────────────────
def g01():
    import laspy
    las = laspy.read(os.path.join(BENCH, "lidar", "USGS_LPC_IL_HicksDome_FluorsparDistrict_2019_D19_2339_5650.laz"))
    x, y, z = np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)
    cls = np.asarray(las.classification)
    keep = cls != 7                                         # no noise
    rng = np.random.default_rng(0)
    idx = rng.choice(np.where(keep)[0], size=min(350_000, keep.sum()), replace=False)
    x, y, z = x[idx], y[idx], z[idx]
    ft = 0.3048006
    x, y, z = (x - x.min()) * ft, (y - y.min()) * ft, (z - np.percentile(z, 1)) * ft
    z = np.clip(z, 0, np.percentile(z, 99.8))
    fig = plt.figure(figsize=(7.2, 4.5))
    ax = fig.add_axes([0.0, 0.0, 0.86, 1.0], projection="3d")
    o = np.argsort(y)[::-1]
    sc = ax.scatter(x[o], y[o], z[o], c=z[o], cmap="viridis", s=0.2, linewidths=0, depthshade=False)
    ax.view_init(elev=32, azim=-62)
    ax.set_box_aspect((1, 1, 0.12), zoom=1.25)
    ax.set_axis_off()
    cax = fig.add_axes([0.84, 0.36, 0.012, 0.3])
    cb = fig.colorbar(sc, cax=cax)
    cb.set_label("height above the\nlowest returns (m)", fontsize=7)
    print("G01: %d of %d returns drawn" % (len(x), len(las.x)))
    save3d(fig, "G01_point_cloud_perspective")


# ── G02 building close-ups ───────────────────────────────────────────────
def g02():
    picks = []
    for s in ("hicksdome", "england", "france", "purdue"):
        pp = pd.read_csv(os.path.join(R, s, "per_polygon.csv"))
        raw = pp[pp.method == "Raw input"].set_index("pred_idx")
        drp = pp[pp.method == "DRP-Net"].set_index("pred_idx")
        # stepped outlines of well-detected buildings (no condition on the result of any method);
        # two typical ones per site: those whose DRP-Net IoU is closest to the median of these
        ok = raw[(raw.match_iou > 0.7) & (raw.n_verts > raw.n_verts.median()) & (raw.orient_err_deg > 5)]
        med = drp.loc[ok.index, "iou"].median()
        sel = (drp.loc[ok.index, "iou"] - med).abs().sort_values().index[:2]
        picks += [(s, int(i)) for i in sel]
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import gis_style as GS
    GS.use_style()
    cols = [("Raw input", "Unregularised", RAW_C), ("ArcGIS", "ArcGIS", ARC_C),
            ("Building Regulariser", "Building Regulariser", BR_C), ("DRP-Net", "DRP-Net", DRP_C)]
    fig, axs_t = plt.subplots(4, len(picks), figsize=(7.2, 3.9))
    axs = axs_t.T                      # axs[building, method]: methods are rows, buildings columns
    for i, (s, idx) in enumerate(picks):
        allp = os.path.join(R, s, "all_methods.gpkg")
        lay = {"Raw input": gpd.read_file(allp, layer="Raw input"), "DRP-Net": gpd.read_file(allp, layer="DRP-Net"),
               "ArcGIS": gpd.read_file(os.path.join(R, "arcgis", f"{s}__RIGHT_ANGLES__k1.shp")),
               "Building Regulariser": gpd.read_file(os.path.join(R, "buildingregulariser", f"{s}__RECOMMENDED__k2p5.shp"))}
        ref = gpd.read_file(allp, layer="reference")
        crs = lay["Raw input"].crs
        g0 = lay["Raw input"][lay["Raw input"].src == idx]
        x0, y0, x1, y1 = g0.total_bounds
        w = max(x1 - x0, y1 - y0) / 2 * 1.2
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        box = (cx - w, cy - w, cx + w, cy + w)
        for j, (m, lab, c) in enumerate(cols):
            ax = axs[i, j]
            g = lay[m].to_crs(crs) if lay[m].crs != crs else lay[m]
            g = g[g.src.astype(int) == idx]
            GS.draw_hillshade(ax, s, light=0.62)
            ref.cx[box[0]:box[2], box[1]:box[3]].plot(ax=ax, fc="white", alpha=0.8, ec="#8c8c8c", lw=0.4,
                                                      ls="--", zorder=3)
            g.boundary.plot(ax=ax, color=c, lw=0.9, zorder=6)
            v = sum(len(p.exterior.coords) - 1 for p in g.geometry if p is not None and p.geom_type == "Polygon")
            ax.text(0.04, 0.04, "%d" % v, transform=ax.transAxes, fontsize=6, color=c, fontweight="bold",
                    zorder=25, bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
            clean(ax, box)
            GS.frame(ax)
            if j == len(cols) - 1:
                GS.scale_bar(ax, x0=0.55, y0=0.07, fs=5, simple=True)
            if i == 0:
                ax.set_ylabel(lab if lab != "Building Regulariser" else "Building\nRegulariser", fontsize=7)
        axs[i, 0].set_title({"hicksdome": "Hicks Dome", "england": "City of London", "france": "Bussy-S.-G.",
                             "purdue": "Purdue campus"}[s], fontsize=6.8)
    fig.tight_layout(h_pad=0.15, w_pad=0.15)
    save(fig, "G02_building_closeups")


# ── G03 training examples ────────────────────────────────────────────────
def g03():
    import torch
    from osmregulirizeai import UltimateBuildingRegularizer
    reg = UltimateBuildingRegularizer()
    reg.device = torch.device("cpu")
    reg.dlss_model.load_state_dict(torch.load(os.path.join(R, "drpnet_weights.pth"), map_location="cpu"))
    reg.dlss_model.eval()
    polys = json.load(open(os.path.join(R, "proxy_osm_lonlat.json")))
    rng = np.random.default_rng(3)
    chosen = [p for p in polys if 7 <= len(p) <= 15]
    chosen = [chosen[i] for i in (0, len(chosen) // 2, len(chosen) - 1)]
    fig, axs = plt.subplots(len(chosen), 4, figsize=(5.2, 1.35 * len(chosen)))
    for i, p in enumerate(chosen):
        p = np.asarray(p, dtype=float)[:-1]
        lon0, lat0 = p.mean(0)
        xy = np.c_[(p[:, 0] - lon0) * 111320 * np.cos(np.radians(lat0)), (p[:, 1] - lat0) * 110540]
        clean_r = reg.resample_polygon(xy, 128)
        n, c, s = reg.normalize_poly(clean_r)
        # perturbation as in training: Gaussian noise 0.03, rotation within 5 deg, scaling within 10 %
        ang = np.radians(rng.uniform(-5, 5)); sc = rng.uniform(0.9, 1.1)
        Rm = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
        noisy = (n @ Rm.T) * sc + rng.normal(0, 0.03, n.shape)
        with torch.no_grad():
            out = reg.dlss_model(torch.tensor(noisy.T, dtype=torch.float32).unsqueeze(0)).numpy()[0].T
        panels = [("OpenStreetMap outline", n, "#0b0b0b"), ("perturbed input", noisy, RAW_C),
                  ("network output", out, DRP_C), ("output over target", None, None)]
        for j, (t, q, col) in enumerate(panels):
            ax = axs[i, j]
            if q is None:
                tgt = (n @ Rm.T) * sc
                ax.fill(*np.vstack([tgt, tgt[:1]]).T, color=REF_FILL)
                ax.plot(*np.vstack([out, out[:1]]).T, color=DRP_C, lw=0.9)
            else:
                ax.plot(*np.vstack([q, q[:1]]).T, color=col, lw=0.9)
                ax.plot(q[:, 0], q[:, 1], ".", ms=1.2, color=col)
            clean(ax, (-1.25, -1.25, 1.25, 1.25))
            if i == 0:
                ax.set_title(t, fontsize=7)
    fig.tight_layout(h_pad=0.15, w_pad=0.15)
    save(fig, "G03_training_examples")


# ── G04 screening at Purdue ──────────────────────────────────────────────
def g04():
    import rasterio
    from rasterio.plot import plotting_extent
    raw = gpd.read_file(os.path.join(BENCH, "extracted", "purdue", "raw_alpha_buildings.geojson"))
    kept = gpd.read_file(os.path.join(BENCH, "extracted", "purdue", "extracted_buildings.geojson"))
    src = rasterio.open(os.path.join(BENCH, "rasters", "purdue", "tri_raster.tif"))
    raw, kept = raw.to_crs(src.crs), kept.to_crs(src.crs)
    # window: the 300 m square with most removed outlines next to kept ones
    removed = raw[~raw.geometry.centroid.within(kept.union_all() if hasattr(kept, "union_all") else kept.unary_union)]
    c = np.array([[p.x, p.y] for p in removed.geometry.centroid])
    ck = np.array([[p.x, p.y] for p in kept.geometry.centroid])
    h = 150 / 0.3048006
    best, bc = -1, c[0]
    for q in c[:: max(1, len(c) // 300)]:
        a = np.sum(np.all(np.abs(c - q) < h, axis=1)); b = np.sum(np.all(np.abs(ck - q) < h, axis=1))
        if min(a, b) > best:
            best, bc = min(a, b), q
    box = (bc[0] - h, bc[1] - h, bc[0] + h, bc[1] + h)
    win = rasterio.windows.from_bounds(*box, transform=src.transform)
    tri = src.read(1, window=win, masked=True)
    ext = plotting_extent(tri, src.window_transform(win))
    fig, axs = plt.subplots(1, 2, figsize=(7.2, 3.6))
    for ax, show_kept, t in ((axs[0], False, "(a) alpha shapes before the gates and the screening"),
                             (axs[1], True, "(b) kept footprints; removed outlines in red")):
        ax.imshow(tri, extent=ext, cmap="magma", vmin=0, vmax=np.nanpercentile(tri.filled(np.nan), 99))
        r = raw.cx[box[0]:box[2], box[1]:box[3]]
        if show_kept:
            k = kept.cx[box[0]:box[2], box[1]:box[3]]
            rr = r[~r.geometry.centroid.within(k.union_all() if hasattr(k, "union_all") else k.unary_union)] if len(k) else r
            rr.boundary.plot(ax=ax, color="#ff4d3d", lw=0.7)
            k.boundary.plot(ax=ax, color="#7de0ff", lw=0.8)
        else:
            r.boundary.plot(ax=ax, color="white", lw=0.6)
        clean(ax, box)
        ax.set_title(t, fontsize=7.5)
        ax.plot([box[0] + 0.06 * 2 * h, box[0] + 0.06 * 2 * h + 50 / 0.3048006], [box[1] + 0.06 * 2 * h] * 2, color="white", lw=1.6)
        ax.text(box[0] + 0.06 * 2 * h, box[1] + 0.09 * 2 * h, "50 m", fontsize=6.5, color="white")
    fig.text(0.5, -0.01, "Background: Terrain Ruggedness Index of the height model (dark: smooth roofs and ground; bright: tree crowns)",
             ha="center", fontsize=6.8, color=INK2)
    fig.tight_layout()
    save(fig, "G04_screening_purdue")


# ── G05 LoD1 block model ─────────────────────────────────────────────────
def save3d(fig, name):
    """3D axes keep wide white margins: render at 400 dpi, crop to the content, save PNG and PDF"""
    from PIL import Image
    p = os.path.join(OUT, name + ".png")
    fig.savefig(p, dpi=400)
    plt.close(fig)
    im = Image.open(p).convert("RGB")
    a = np.asarray(im)
    nz = np.where((a < 245).any(axis=2))
    y0, y1, x0, x1 = nz[0].min(), nz[0].max(), nz[1].min(), nz[1].max()
    im = im.crop((max(0, x0 - 20), max(0, y0 - 20), min(a.shape[1], x1 + 20), min(a.shape[0], y1 + 20)))
    im.save(p, dpi=(400, 400))
    im.save(os.path.join(OUT, name + ".pdf"), resolution=400)
    print("wrote", name, im.size)


def heights_of(drp, hgt, unit):
    """mean height of each regularised outline: that of the extracted outline it overlaps most"""
    tree = hgt.sindex
    out = []
    for g in drp.geometry:
        cand = list(tree.query(g))
        best = max(cand, key=lambda j: g.intersection(hgt.geometry.iloc[j]).area, default=None)
        out.append(float(hgt.mean_height.iloc[best]) * unit if best is not None else 6.0)
    return np.array(out)


def g05(site="purdue", h=150.0, min_good=30, name="G05_lod1_block_model", tall=False, max_verts=16, rank=1):
    from mpl_toolkits.mplot3d.art3d import Poly3DCollection
    allp = os.path.join(R, site, "all_methods.gpkg")
    drp = gpd.read_file(allp, layer="DRP-Net")
    hgt = gpd.read_file(os.path.join(BENCH, "extracted", site, "extracted_buildings_with_height.geojson")).to_crs(drp.crs)
    unit = 0.3048006 if site in ("hicksdome", "purdue") else 1.0      # heights in the native unit
    # window: many buildings that DRP-Net regularised as single buildings; outlines kept
    # unregularised by the safeguard, outlines with more than 16 vertices and polygons covering
    # several reference buildings (merged during extraction) count against a window
    raw = gpd.read_file(allp, layer="Raw input").set_index("src")
    drp = drp[drp.geometry.notna()]
    kept = np.array([s in raw.index and g.equals_exact(raw.geometry[s], 1e-6) for s, g in zip(drp.src, drp.geometry)])
    dg = pd.read_csv(os.path.join(R, site, "diagnosis.csv")).set_index("pred_idx")
    merged = np.array([dg.n_ref_inside.get(int(s), 1) > 1 for s in drp.src])
    stepped = np.array([g.geom_type == "Polygon" and len(g.exterior.coords) - 1 > max_verts for g in drp.geometry])
    bad = kept | merged | stepped
    c = np.array([[p.x, p.y] for p in drp.geometry.centroid])
    bb = np.array(drp.geometry.bounds)              # every building that touches a window is drawn
    hall = heights_of(drp, hgt, unit) if tall else None

    def touching(q):
        return (bb[:, 0] < q[0] + h) & (bb[:, 2] > q[0] - h) & (bb[:, 1] < q[1] + h) & (bb[:, 3] > q[1] - h)

    scored = []
    for cand in c[:: max(1, len(c) // 1500)]:
        inside = touching(cand)
        good = (inside & ~bad).sum()
        if good < min_good:
            continue
        if tall:      # tall buildings wanted, and no stepped, kept or merged outline at all
            score = np.sum(np.clip(hall[inside & ~bad] - 15.0, 0, None)) - 1e4 * (inside & bad).sum()
        else:
            score = good - 10 * (inside & bad).sum()
        scored.append((score, tuple(cand)))
    # rank-th best window that does not overlap a better one
    picked = []
    for score, cand in sorted(scored, reverse=True):
        if all(max(abs(cand[0] - p[0]), abs(cand[1] - p[1])) >= 2 * h for p in picked):
            picked.append(cand)
        if len(picked) == rank:
            break
    q = np.array(picked[-1])
    box = (q[0] - h, q[1] - h, q[0] + h, q[1] + h)
    inside = touching(q)
    print("G05 window: %d buildings, %d kept unregularised, %d merged, %d with more than 16 vertices" % (
        inside.sum(), (inside & kept).sum(), (inside & merged).sum(), (inside & stepped).sum()))
    d = drp.cx[box[0]:box[2], box[1]:box[3]].copy()
    if tall:                      # only buildings whose centre lies in the window (none cut off)
        cc = d.geometry.centroid
        d = d[(cc.x > box[0]) & (cc.x < box[2]) & (cc.y > box[1]) & (cc.y < box[3])].copy()
    hh = hgt.cx[box[0] - h:box[2] + h, box[1] - h:box[3] + h]
    tree = hh.sindex
    heights = []
    for g in d.geometry:
        cand = list(tree.query(g))
        best = max(cand, key=lambda j: g.intersection(hh.geometry.iloc[j]).area, default=None)
        heights.append(float(hh.mean_height.iloc[best]) * unit if best is not None else 6.0)
    d["h"] = heights
    fig = plt.figure(figsize=(7.2, 4.6))
    ax = fig.add_axes([0, 0, 1, 1], projection="3d")
    cmap = plt.get_cmap("Blues")
    hmax = np.percentile(d.h, 98)
    order = np.argsort([-(g.centroid.y) for g in d.geometry])
    for i in order:
        g, z = d.geometry.iloc[i], max(d.h.iloc[i], 3.0)
        if g is None or g.geom_type != "Polygon":
            continue
        xy = np.asarray(g.exterior.coords) - [box[0], box[1]]
        col = cmap(0.35 + 0.6 * min(z, hmax) / hmax)
        walls = [[(xy[j, 0], xy[j, 1], 0), (xy[j + 1, 0], xy[j + 1, 1], 0), (xy[j + 1, 0], xy[j + 1, 1], z), (xy[j, 0], xy[j, 1], z)]
                 for j in range(len(xy) - 1)]
        roof = [[(a, b, z) for a, b in xy]]
        ax.add_collection3d(Poly3DCollection(walls, facecolor=col, edgecolor=(0, 0, 0, 0.25), lw=0.15))
        ax.add_collection3d(Poly3DCollection(roof, facecolor=col, edgecolor=(0, 0, 0, 0.4), lw=0.2))
    ax.set_xlim(0, 2 * h); ax.set_ylim(0, 2 * h)
    zl = max(float(d.h.max()) * 1.05, 10.0)
    ax.set_zlim(0, zl)
    ax.set_box_aspect((1, 1, zl / (2 * h)), zoom=1.3)          # heights at true scale
    ax.view_init(elev=30, azim=-60)
    ax.set_axis_off()
    print("%s: %s, %d buildings, %.0f m x %.0f m, heights %.0f to %.0f m (median %.0f)" % (
        name, site, len(d), 2 * h, 2 * h, d.h.min(), d.h.max(), d.h.median()))
    save3d(fig, name)


def g05b():
    g05(site="england", h=150.0, min_good=30, name="G05b_lod1_block_model_london")


def g05c():
    g05(site="england", h=175.0, min_good=30, name="G05c_lod1_london_tall", tall=True, max_verts=12)


def g05d():
    for r in (2, 3, 4):
        g05(site="england", h=175.0, min_good=30, name="G05d_lod1_london_tall_area%d" % r, tall=True,
            max_verts=12, rank=r)


if __name__ == "__main__":
    names = sys.argv[2:] or ["g01", "g02", "g03", "g04", "g05"]
    for n in names:
        try:
            globals()[n.lower()]()
        except Exception as e:
            import traceback
            traceback.print_exc()
            print("FAILED", n, repr(e))
