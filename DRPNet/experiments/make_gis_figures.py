# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
make_gis_figures.py
===================
Redraws the map figures of the paper in one cartographic style (gis_style.py):
UTM coordinates on the frame, north arrow, segmented scale bar, framed legend,
and a grey hillshade of the site's own ALS surface model as background.

  tri        fig2.pdf      Terrain Ruggedness Index at the four sites
  agreement  fig6.pdf      agreement of the extraction with the reference
  tiles      fig13.pdf     regularised footprints, one tile per site (same tiles and
                           tile rule as make_reg_figures.py)
  urban      fig_baseline_hicks.pdf  reference, baseline and LasBuildSeg, residential part of Hicks Dome
  sites      fig_sites.pdf study-site location map with the four tiles

The data are unchanged: the benchmark rasters of each site, results/<site>/polygons.gpkg,
results/<site>/song_baseline.gpkg and the ArcGIS outputs in results/arcgis.

USAGE (from the Revised folder, lasbuildseg environment)
    python code/make_gis_figures.py [tri agreement tiles urban sites]
"""
import os
import sys

import numpy as np
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch, Rectangle
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gis_style as G

OUT = G.REVISED
UNIT = {"hicksdome": "ftUS", "england": "m", "france": "m", "purdue": "ftUS"}
TAG = dict(zip(G.SITES, "abcd"))


def layer(site, name):
    return gpd.read_file(os.path.join(G.RESULTS, site, "polygons.gpkg"), layer=name)


def save(fig, name):
    p = os.path.join(OUT, name)
    fig.savefig(p, dpi=400)
    plt.close(fig)
    print("wrote", p)


def map_axes(ax, site, bounds, ticks=True, arrow=True, bar=True, left=True, bottom=True, simple=False):
    ax.set_xlim(bounds[0], bounds[2])
    ax.set_ylim(bounds[1], bounds[3])
    G.frame(ax)
    if ticks:
        G.utm_ticks(ax, left=left, bottom=bottom)
    else:
        ax.set_xticks([]); ax.set_yticks([])
    if arrow:
        G.north_arrow(ax, size=0.1 if simple else 0.075, x=0.9 if simple else 0.93)
    if bar:
        G.scale_bar(ax, simple=simple)


# ── Terrain Ruggedness Index ──────────────────────────────────────────────
def fig_tri():
    import rasterio
    from rasterio.warp import calculate_default_transform, reproject, Resampling
    fig, axs = plt.subplots(2, 2, figsize=(7.1, 7.0))
    fig.subplots_adjust(left=0.06, right=0.93, top=0.97, bottom=0.05, wspace=0.42, hspace=0.20)
    cm = matplotlib.colormaps["magma"].resampled(64)
    cm.set_bad("white")
    for ax, s in zip(axs.ravel(), G.SITES):
        r = os.path.join(G.BENCH, "outputs", s, "rasters")
        with rasterio.open(os.path.join(r, "tri_raster.tif")) as src, \
                rasterio.open(os.path.join(r, "dsm3857.tif")) as dsm:
            tri = src.read(1).astype("float32")
            tri[(dsm.read(1) == dsm.nodata) | ~np.isfinite(tri)] = np.nan
            dst = f"EPSG:{G.utm_epsg(s)}"
            tr, w, h = calculate_default_transform(src.crs, dst, src.width, src.height, *src.bounds)
            out = np.full((h, w), np.nan, dtype="float32")
            reproject(tri, out, src_transform=src.transform, src_crs=src.crs, dst_transform=tr,
                      dst_crs=dst, resampling=Resampling.nearest, src_nodata=np.nan, dst_nodata=np.nan)
        ext = (tr.c, tr.c + tr.a * w, tr.f + tr.e * h, tr.f)
        vmax = float(np.nanpercentile(out, 99))
        im = ax.imshow(np.ma.masked_invalid(out), extent=ext, cmap=cm, vmin=0, vmax=vmax,
                       origin="upper", rasterized=True)
        b = G.tile_bounds_utm(s)
        map_axes(ax, s, b)
        ax.set_title(f"({TAG[s]}) {G.LABEL[s]}", loc="left", fontweight="bold")
        cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03, extend="max")
        cb.set_label(f"TRI ({UNIT[s]})", fontsize=6.5)
        cb.ax.tick_params(labelsize=6)
        cb.outline.set_linewidth(0.5)
    save(fig, "fig2.pdf")


# ── agreement with the reference ──────────────────────────────────────────
def fig_agreement():
    import shapely
    from shapely.geometry.polygon import orient

    def dissolve(g, crs):
        g = g[g.geometry.notnull()].to_crs(crs)
        return g.geometry.buffer(0).union_all()

    # drawn at the size it is printed (about 0.55 of the text width), so the text stays legible
    fig, axs = plt.subplots(2, 2, figsize=(4.4, 4.71))
    fig.subplots_adjust(left=0.09, right=0.98, top=0.93, bottom=0.15, wspace=0.24, hspace=0.30)
    for ax, s in zip(axs.ravel(), G.SITES):
        utm = G.utm_epsg(s)
        ext = dissolve(layer(s, "Raw_input"), utm)
        ref = dissolve(gpd.read_file(os.path.join(G.BENCH, "ground_truth", f"{s}_gt.geojson")), utm)
        classes = [(ext.intersection(ref), G.TP_C), (ext.difference(ref), G.FP_C), (ref.difference(ext), G.FN_C)]
        areas = [g.area for g, _ in classes]
        G.draw_hillshade(ax, s)
        for g, c in classes[::-1]:
            parts = [orient(p, 1.0) for p in shapely.get_parts(g)]
            gpd.GeoSeries(parts, crs=utm).plot(ax=ax, fc=c, ec="none", lw=0, zorder=5)
        map_axes(ax, s, G.tile_bounds_utm(s), simple=True)   # one-label scale bar: panels are small
        ax.set_title(f"({TAG[s]}) {G.LABEL[s]}", loc="left", fontweight="bold", fontsize=7, pad=9)
        tp, fp, fn = (100 * x / sum(areas) for x in areas)
        ax.text(0.0, 1.01, f"TP {tp:.1f} %   FP {fp:.1f} %   FN {fn:.1f} %", transform=ax.transAxes,
                ha="left", va="bottom", fontsize=6, color=G.INK2)
    G.legend_box(fig, [Patch(fc=G.TP_C, label="True positive: extracted and reference"),
                       Patch(fc=G.FP_C, label="False positive: extracted only"),
                       Patch(fc=G.FN_C, label="False negative: reference only"),
                       Patch(fc="#9c9c9c", label="Hillshade of the ALS surface model")],
                 loc="lower center", ncol=2, bbox_to_anchor=(0.5, 0.005), fontsize=6.3)
    save(fig, "fig6.pdf")


# ── regularised footprints, one tile per site ─────────────────────────────
def fig_tiles():
    import make_reg_figures as M            # same tiles and tile rule as before
    G.use_style()                           # make_reg_figures sets its own fonts on import
    rows = [("Raw_input", "Extracted (raw)"), ("Min_bounding_rect", "Minimum bounding rectangle"),
            ("ArcGIS", "ArcGIS"), ("DRP-Net", "DRP-Net")]
    col = {"Raw_input": G.RAW_C, "Min_bounding_rect": "#6b6b6b", "ArcGIS": G.ARC_C, "DRP-Net": G.DRP_C}
    fig, axs = plt.subplots(4, 4, figsize=(7.2, 7.75))
    fig.subplots_adjust(left=0.045, right=0.995, top=0.955, bottom=0.075, wspace=0.05, hspace=0.05)
    for j, s in enumerate(G.SITES):
        ref = layer(s, "reference")
        c = M.TILE_CHOSEN[s] if s in M.TILE_CHOSEN else M.pick_centre_buildings(G.RESULTS, s)
        h = M.TILE[s] / 2
        box = (c[0] - h, c[1] - h, c[0] + h, c[1] + h)
        rr = ref.cx[box[0]:box[2], box[1]:box[3]]
        for i, (m, lab) in enumerate(rows):
            ax = axs[i, j]
            if m == "ArcGIS":
                g = gpd.read_file(os.path.join(G.RESULTS, "arcgis", f"{s}__RIGHT_ANGLES__k1.shp")).to_crs(ref.crs)
            else:
                g = layer(s, m)
            g = g.cx[box[0]:box[2], box[1]:box[3]]
            G.draw_hillshade(ax, s, light=0.62)
            rr.plot(ax=ax, fc="white", ec="none", alpha=0.75, zorder=3)
            rr.boundary.plot(ax=ax, color="#8c8c8c", lw=0.5, ls="--", zorder=4)
            g.plot(ax=ax, fc=col[m], alpha=0.16, ec="none", zorder=5)
            g.boundary.plot(ax=ax, color=col[m], lw=0.8, zorder=6)
            ax.set_xlim(box[0], box[2]); ax.set_ylim(box[1], box[3])
            G.frame(ax); ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(f"({TAG[s]}) {G.LABEL[s]}", loc="left", fontweight="bold", fontsize=7.5)
                G.north_arrow(ax, x=0.9, y=0.84, size=0.09)
            if j == 0:
                ax.set_ylabel(lab, fontsize=7.5)
            if i == len(rows) - 1:
                G.scale_bar(ax, length=50 if M.TILE[s] < 300 else 100)
    G.legend_box(fig, [Patch(fc="white", ec="#8c8c8c", ls="--", lw=0.6, label="Reference footprint"),
                       Line2D([], [], color=G.RAW_C, lw=1, label="Extracted"),
                       Line2D([], [], color="#6b6b6b", lw=1, label="Minimum bounding rectangle"),
                       Line2D([], [], color=G.ARC_C, lw=1, label="ArcGIS"),
                       Line2D([], [], color=G.DRP_C, lw=1, label="DRP-Net")],
                 loc="lower center", ncol=5, bbox_to_anchor=(0.52, 0.008), fontsize=6.8)
    save(fig, "fig13.pdf")


# ── baseline against LasBuildSeg on the distributed Hicks Dome tile ───────
def fig_urban():
    s = "hicksdome"
    utm = G.utm_epsg(s)
    ref = layer(s, "reference").to_crs(utm)
    base = gpd.read_file(os.path.join(G.RESULTS, s, "song_baseline.gpkg")).to_crs(utm)
    lbs = layer(s, "Raw_input").to_crs(utm)
    # window: bounding box of the reference footprints plus 15 m (no choice by result)
    r0 = ref.total_bounds
    b = (r0[0] - 15, r0[1] - 15, r0[2] + 15, r0[3] + 15)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 5.0))
    fig.subplots_adjust(left=0.06, right=0.995, top=0.95, bottom=0.08, wspace=0.10)
    for k, (ax, g, c, t) in enumerate(zip(axs, (ref, base, lbs), ("#6b6b6b", G.BASE_C, G.LBS_C),
                                          ("(a) Reference", "(b) Baseline (Song and Jung, 2024)",
                                           "(c) LasBuildSeg"))):
        G.draw_hillshade(ax, s)
        g.plot(ax=ax, fc=c, alpha=0.30, ec="none", zorder=5)
        g.boundary.plot(ax=ax, color=c, lw=0.6, zorder=6)
        map_axes(ax, s, b, left=(k == 0), arrow=(k == 2), bar=(k == 0), simple=True)
        ax.set_title(t, loc="left", fontweight="bold")
        ax.text(0.0, -0.075, f"{len(g)} polygons", transform=ax.transAxes, ha="left", va="top",
                fontsize=6.5, color=G.INK2)
    save(fig, "fig_baseline_hicks.pdf")


# ── study sites ──────────────────────────────────────────────────────────
def fig_sites():
    import pyproj
    from matplotlib.gridspec import GridSpec
    from matplotlib.ticker import FuncFormatter, FixedLocator
    ne = os.path.join(G.CACHE, "naturalearth")       # Natural Earth 1:10m (public domain)
    world = gpd.read_file("zip://" + os.path.join(ne, "ne_10m_admin_0_countries.zip"))
    states = gpd.read_file("zip://" + os.path.join(ne, "ne_10m_admin_1_states_provinces.zip"))
    states = states[states.adm0_a3.isin(["USA", "CAN"])]
    cen = {}
    for s in G.SITES:
        b = G.tile_bounds_utm(s)
        cen[s] = pyproj.Transformer.from_crs(G.utm_epsg(s), 4326, always_xy=True).transform(
            (b[0] + b[2]) / 2, (b[1] + b[3]) / 2)
    num = {s: i + 1 for i, s in enumerate(G.SITES)}
    SITE_C, FOOT_C, LAND, SEA, BORDER = "#b2182b", "#2c5d8a", "#e4e4e4", "#f3f6f9", "#ffffff"

    fig = plt.figure(figsize=(7.2, 4.45))
    gs = GridSpec(2, 4, figure=fig, height_ratios=[1.0, 1.0], left=0.045, right=0.995, top=0.965,
                  bottom=0.06, hspace=0.26, wspace=0.10)

    def location_map(ax, ext, xt, yt, sites, off, names, title, legend=False):
        """Zoomed location map in geographic coordinates (two test sites each)."""
        x0, x1, y0, y1 = ext
        ax.set_facecolor(SEA)
        world.cx[x0 - 2:x1 + 2, y0 - 2:y1 + 2].plot(ax=ax, fc=LAND, ec=BORDER, lw=0.6, zorder=1, aspect=None)
        st = states.cx[x0 - 2:x1 + 2, y0 - 2:y1 + 2]
        if len(st):                                  # US state lines (none in the Europe map)
            st.boundary.plot(ax=ax, color=BORDER, lw=0.45, zorder=2, aspect=None)
        ax.set_xlim(x0, x1); ax.set_ylim(y0, y1)
        lat = (y0 + y1) / 2
        ax.set_aspect(1 / np.cos(np.radians(lat)))
        for v in xt:
            ax.axvline(v, color="#c9c9c9", lw=0.35, ls=(0, (1, 2)), zorder=1.5)
        for v in yt:
            ax.axhline(v, color="#c9c9c9", lw=0.35, ls=(0, (1, 2)), zorder=1.5)
        ax.xaxis.set_major_locator(FixedLocator(xt)); ax.yaxis.set_major_locator(FixedLocator(yt))
        ax.xaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{abs(v):g}°{'W' if v < 0 else 'E' if v > 0 else ''}"))
        ax.yaxis.set_major_formatter(FuncFormatter(lambda v, p: f"{v:g}°N"))
        ax.tick_params(labelsize=6, direction="out", pad=1.5, top=True, right=True, labeltop=False,
                       labelright=False, length=2.5, width=0.5)
        G.frame(ax, color="#4d4d4d", lw=0.6)
        for t, lx, ly in names:
            ax.text(lx, ly, t, fontsize=5.5, color="#8c8c8c", style="italic", ha="center", va="center", zorder=3)
        for s in sites:
            lx, ly = cen[s]
            dx, dy, ha = off[s]
            ax.plot(lx, ly, "o", ms=5, mfc=SITE_C, mec="white", mew=0.8, zorder=6)
            ax.annotate(G.LABEL[s], (lx, ly), (lx + dx, ly + dy), ha=ha, va="center", fontsize=6.5,
                        color=G.INK, zorder=7,
                        arrowprops=dict(arrowstyle="-", color="#4d4d4d", lw=0.5, shrinkA=0, shrinkB=2.5),
                        bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="none", alpha=0.85))
        ax.set_title(title, loc="left", fontweight="bold", fontsize=7)
        G.north_arrow(ax, x=0.93, y=0.80, size=0.09)
        # scale bar of 100 km, length in degrees of longitude at the map's central latitude
        km = 100.0
        L = km / (111.32 * np.cos(np.radians(lat)))
        bx, by = x0 + 0.05 * (x1 - x0), y0 + 0.07 * (y1 - y0)
        h = 0.025 * (y1 - y0)
        ax.add_patch(Rectangle((bx - 0.02 * (x1 - x0), by - 0.6 * h), L + 0.04 * (x1 - x0), 4.6 * h,
                               fc="white", ec="none", alpha=0.85, zorder=20))
        ax.add_patch(Rectangle((bx, by), L, h, fc=G.INK, ec=G.INK, lw=0.4, zorder=21))
        ax.text(bx + L / 2, by + 1.4 * h, "100 km", ha="center", va="bottom", fontsize=6, color=G.INK, zorder=22)
        if legend:
            G.legend_box(ax, [Line2D([], [], marker="o", ls="none", ms=5, mfc=SITE_C, mec="white",
                                     label="Test site (ALS tile)"),
                              Patch(fc=LAND, ec="#bdbdbd", lw=0.4, label="Land (Natural Earth 1:10m)")],
                         loc="lower right", bbox_to_anchor=(0.99, 0.02), fontsize=6, borderpad=0.4)

    location_map(fig.add_subplot(gs[0, 0:2]), (-93.0, -81.0, 35.6, 41.6), [-91, -87, -83], [37, 39, 41],
                 ["hicksdome", "purdue"],
                 {"hicksdome": (-1.0, -0.9, "right"), "purdue": (1.1, 0.5, "left")},
                 [("ILLINOIS", -89.6, 40.2), ("INDIANA", -85.9, 39.3), ("KENTUCKY", -85.3, 37.4),
                  ("MISSOURI", -92.1, 38.3)],
                 "(a) Location of US test sites", legend=True)
    location_map(fig.add_subplot(gs[0, 2:4]), (-4.6, 7.4, 47.3, 53.0), [-3, 1, 5], [48, 50, 52],
                 ["england", "france"],
                 {"england": (-1.1, -0.7, "right"), "france": (1.1, -0.6, "left")},
                 [("UNITED KINGDOM", -2.4, 52.6), ("FRANCE", 3.6, 47.8), ("BELGIUM", 4.7, 50.5),
                  ("English Channel", -1.6, 50.1)],
                 "(b) Location of European test sites")

    for j, s in enumerate(G.SITES):
        ax = fig.add_subplot(gs[1, j])
        ref = layer(s, "reference").to_crs(G.utm_epsg(s))
        G.draw_hillshade(ax, s, light=0.6)
        ref.plot(ax=ax, fc=FOOT_C, alpha=0.65, ec=FOOT_C, lw=0.25, zorder=5)
        map_axes(ax, s, G.tile_bounds_utm(s), ticks=False, arrow=True, simple=True)
        G.frame(ax, color="#4d4d4d", lw=0.6)
        ax.set_title(f"({'cdef'[j]}) {G.LABEL[s]}", loc="left", fontweight="bold", fontsize=7)
        # records in the reference file, as in Table S2 (one Purdue record has two parts)
        n = len(gpd.read_file(os.path.join(G.BENCH, "ground_truth", f"{s}_gt.geojson")))
        ax.text(0.0, -0.03, f"{n} reference footprints", transform=ax.transAxes,
                ha="left", va="top", fontsize=6, color=G.INK2)
    save(fig, "fig_sites.pdf")


def main():
    G.use_style()
    todo = sys.argv[1:] or ["tri", "agreement", "tiles", "urban", "sites"]
    funcs = {"tri": fig_tri, "agreement": fig_agreement, "tiles": fig_tiles, "urban": fig_urban,
             "sites": fig_sites}
    for t in todo:
        funcs[t]()


if __name__ == "__main__":
    main()
