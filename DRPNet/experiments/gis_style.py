# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
gis_style.py
============
Shared cartographic style for the map figures of the paper: one sans-serif
font, a grey hillshade of the site's own ALS surface model as background,
a north arrow, a segmented scale bar, UTM coordinate ticks and a framed
legend. All maps are drawn in the UTM zone of the site (WGS 84), the frame
in which every measure of the paper is computed.

The hillshade is computed from dsm.tif of the distributed benchmark run of
each site in its native CRS (horizontal and vertical units agree there),
then reprojected to UTM and cached in figs_cache/<site>_hillshade_utm.tif.

Used by make_gis_figures.py, make_fig1.py and make_fig1_regrow.py.
Run with the lasbuildseg environment (rasterio, geopandas).
"""
import json
import os

import numpy as np
import matplotlib
import matplotlib.pyplot as plt
from matplotlib.patches import Polygon as MplPolygon, Rectangle, FancyBboxPatch

# data folders: set LBS_BENCHMARK (and LBS_GEOCUP) to where the benchmark data are
BENCH = os.environ.get("LBS_BENCHMARK", "benchmark")
HERE = os.path.dirname(os.path.abspath(__file__))
REVISED = os.path.dirname(HERE)
RESULTS = os.path.join(REVISED, "results")
CACHE = os.path.join(REVISED, "figs_cache")

SITES = ["hicksdome", "england", "france", "purdue"]
LABEL = {"hicksdome": "Hicks Dome", "england": "City of London",
         "france": "Bussy-Saint-Georges", "purdue": "Purdue campus"}

INK, INK2, FRAME = "#1a1a1a", "#4d4d4d", "#7f7f7f"
# one palette for every figure
REF_FILL, REF_EDGE = "#f2f2f2", "#9a9a9a"
RAW_C, DRP_C, ARC_C, BR_C, BASE_C, LBS_C = "#3d3d3d", "#1f5fbf", "#c0392b", "#7a4fb5", "#c0392b", "#1f5fbf"
TP_C, FP_C, FN_C = "#009E73", "#E69F00", "#0072B2"   # Okabe-Ito: readable with red-green colour blindness


def use_style():
    plt.rcParams.update({
        "font.family": "sans-serif",
        "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
        "mathtext.fontset": "dejavusans",
        "font.size": 7.5, "axes.titlesize": 8, "axes.labelsize": 7.5,
        "xtick.labelsize": 6, "ytick.labelsize": 6, "legend.fontsize": 7,
        "axes.edgecolor": FRAME, "axes.linewidth": 0.6,
        "xtick.color": INK2, "ytick.color": INK2,
        "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.major.width": 0.5, "ytick.major.width": 0.5,
        "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03,
        "image.interpolation": "none"})


def utm_epsg(site):
    return json.load(open(os.path.join(RESULTS, site, "info.json")))["utm_epsg"]


def utm_name(epsg):
    zone = epsg % 100
    return f"WGS 84 / UTM zone {zone}{'N' if epsg // 100 == 326 else 'S'}"


def projection_note():
    """Caption sentence naming the projection of every site."""
    z = ", ".join(f"{LABEL[s]} {utm_epsg(s) % 100}N" for s in SITES)
    return f"Projection: WGS 84 / UTM ({z})."


# ── hillshade ──────────────────────────────────────────────────────────────
def _hillshade(z, res, az=315.0, alt=45.0):
    dy, dx = np.gradient(z, res, res)
    slope = np.pi / 2 - np.arctan(np.hypot(dx, dy))
    aspect = np.arctan2(-dx, dy)
    a, b = np.radians(az), np.radians(alt)
    hs = np.sin(b) * np.sin(slope) + np.cos(b) * np.cos(slope) * np.cos(a - aspect)
    return np.clip(hs, 0, 1)


def hillshade_utm(site):
    """(array, extent) of the grey hillshade of the site's surface model in UTM metres;
    cells without data are NaN."""
    import rasterio
    from rasterio.warp import calculate_default_transform, reproject, Resampling
    from scipy.ndimage import distance_transform_edt
    os.makedirs(CACHE, exist_ok=True)
    path = os.path.join(CACHE, f"{site}_hillshade_utm.tif")
    if not os.path.exists(path):
        with rasterio.open(os.path.join(BENCH, "outputs", site, "rasters", "dsm.tif")) as s:
            z = s.read(1).astype("float32")
            bad = (z == s.nodata) if s.nodata is not None else ~np.isfinite(z)
            bad |= ~np.isfinite(z)
            idx = distance_transform_edt(bad, return_distances=False, return_indices=True)
            zf = z[tuple(idx)]
            hs = _hillshade(zf, s.res[0]).astype("float32")
            hs[bad] = np.nan
            dst = f"EPSG:{utm_epsg(site)}"
            tr, w, h = calculate_default_transform(s.crs, dst, s.width, s.height, *s.bounds)
            out = np.full((h, w), np.nan, dtype="float32")
            reproject(hs, out, src_transform=s.transform, src_crs=s.crs, dst_transform=tr,
                      dst_crs=dst, resampling=Resampling.bilinear, src_nodata=np.nan, dst_nodata=np.nan)
            prof = dict(driver="GTiff", width=w, height=h, count=1, dtype="float32", crs=dst,
                        transform=tr, nodata=np.nan, compress="deflate")
            with rasterio.open(path, "w", **prof) as d:
                d.write(out, 1)
    with rasterio.open(path) as s:
        a = s.read(1)
        b = s.bounds
    return a, (b.left, b.right, b.bottom, b.top)


def draw_hillshade(ax, site, light=0.55):
    """Grey hillshade under the map; `light` lifts the darkest grey so that vector layers on top
    stay readable."""
    hs, ext = hillshade_utm(site)
    shown = light + (1 - light) * hs
    cm = matplotlib.colormaps["gray"].copy()
    cm.set_bad("white")
    ax.imshow(np.ma.masked_invalid(shown), extent=ext, cmap=cm, vmin=0, vmax=1,
              origin="upper", zorder=0, interpolation="bilinear", rasterized=True)


# ── map furniture ──────────────────────────────────────────────────────────
def north_arrow(ax, x=0.93, y=0.86, size=0.075, box=True):
    """North arrow in axes fraction: a split triangle with N above (UTM grid north)."""
    ax.apply_aspect()                    # final axes box, after an equal or fixed aspect
    bb = ax.get_window_extent()
    w = size * 0.32                      # half width, axes-x fraction
    hh = size * bb.width / bb.height     # height, axes-y fraction (same display length as `size`)
    tip, left, right, base = (x, y + hh / 2), (x - w, y - hh / 2), (x + w, y - hh / 2), (x, y - hh / 4)
    if box:
        ax.add_patch(FancyBboxPatch((x - w * 1.9, y - hh * 0.72), w * 3.8, hh * 1.72,
                                    boxstyle="round,pad=0,rounding_size=0.01", transform=ax.transAxes,
                                    fc="white", ec="none", alpha=0.85, zorder=20))
    ax.add_patch(MplPolygon([tip, left, base], closed=True, transform=ax.transAxes,
                            fc=INK, ec=INK, lw=0.5, zorder=21))
    ax.add_patch(MplPolygon([tip, right, base], closed=True, transform=ax.transAxes,
                            fc="white", ec=INK, lw=0.5, zorder=21))
    ax.text(x, y + hh / 2 + hh * 0.05, "N", transform=ax.transAxes, ha="center", va="bottom",
            fontsize=6.5, fontweight="bold", color=INK, zorder=22)


def _nice(span):
    """Scale-bar length: 1, 2 or 5 x 10^k close to a quarter of the map width (metres)."""
    t = span / 4.0
    k = 10 ** np.floor(np.log10(t))
    for m in (5, 2, 1):
        if m * k <= t:
            return m * k
    return k


def scale_bar(ax, x0=0.05, y0=0.06, length=None, box=True, fs=6, simple=False):
    """Segmented black-and-white scale bar; axes are in metres. simple=True draws one black bar
    with a single label (for small panels)."""
    xl, yl = ax.get_xlim(), ax.get_ylim()
    span = xl[1] - xl[0]
    L = length or _nice(span)
    km = L >= 1000
    X = xl[0] + x0 * span
    Y = yl[0] + y0 * (yl[1] - yl[0])
    hgt = 0.018 * (yl[1] - yl[0])
    if simple:
        hgt = min(0.03 * (yl[1] - yl[0]), 0.035 * span)
        if box:
            ax.add_patch(FancyBboxPatch((X - 0.03 * span, Y - 0.6 * hgt), L + 0.06 * span, 4.4 * hgt,
                                        boxstyle="round,pad=0,rounding_size=%g" % (0.015 * span),
                                        fc="white", ec="none", alpha=0.85, zorder=20))
        ax.add_patch(Rectangle((X, Y), L, hgt, fc=INK, ec=INK, lw=0.4, zorder=21))
        ax.text(X + L / 2, Y + 1.4 * hgt, f"{L / 1000:g} km" if km else f"{L:g} m", ha="center",
                va="bottom", fontsize=fs, color=INK, zorder=22)
        return
    if box:
        ax.add_patch(FancyBboxPatch((X - 0.02 * span, Y - 1.2 * hgt), L + 0.07 * span + 0.02 * span,
                                    5.2 * hgt, boxstyle="round,pad=0,rounding_size=%g" % (0.01 * span),
                                    fc="white", ec="none", alpha=0.85, zorder=20))
    for i in range(4):
        ax.add_patch(Rectangle((X + i * L / 4, Y), L / 4, hgt, fc=INK if i % 2 == 0 else "white",
                               ec=INK, lw=0.4, zorder=21))
    lab = lambda v: (f"{v / 1000:g}" if km else f"{v:g}")
    for v in (0, L / 2, L):
        ax.text(X + v, Y + 1.5 * hgt, lab(v), ha="center", va="bottom", fontsize=fs, color=INK, zorder=22)
    ax.text(X + L + 0.012 * span, Y + 0.5 * hgt, "km" if km else "m", ha="left", va="center",
            fontsize=fs, color=INK, zorder=22)


def utm_ticks(ax, n=3, left=True, bottom=True, fs=5.5):
    """Easting/northing ticks in metres on the frame, a few per side, labels without the
    leading digits repeated (thin space as thousands separator)."""
    from matplotlib.ticker import MaxNLocator, FuncFormatter
    fmt = FuncFormatter(lambda v, p: f"{v:,.0f}".replace(",", "\u2009"))
    for axis in (ax.xaxis, ax.yaxis):
        axis.set_major_locator(MaxNLocator(n, prune="both"))
        axis.set_major_formatter(fmt)
    ax.tick_params(axis="both", which="major", labelsize=fs, direction="out", pad=1.5,
                   top=False, right=False, labelleft=left, labelbottom=bottom)
    for lab in ax.get_yticklabels():
        lab.set_rotation(90)
        lab.set_va("center")


def frame(ax, color=FRAME, lw=0.6):
    ax.set_aspect("equal")
    for sp in ax.spines.values():
        sp.set_edgecolor(color)
        sp.set_linewidth(lw)


def legend_box(ax_or_fig, handles, **kw):
    kw.setdefault("frameon", True)
    kw.setdefault("fancybox", False)
    kw.setdefault("edgecolor", FRAME)
    kw.setdefault("framealpha", 0.92)
    kw.setdefault("borderpad", 0.5)
    kw.setdefault("handlelength", 1.4)
    leg = ax_or_fig.legend(handles=handles, **kw)
    leg.get_frame().set_linewidth(0.5)
    return leg


def tile_bounds_utm(site):
    """Bounds of the ALS tile in UTM metres (from the benchmark raster grid)."""
    import rasterio
    import geopandas as gpd
    from shapely.geometry import box
    with rasterio.open(os.path.join(BENCH, "outputs", site, "rasters", "dsm.tif")) as s:
        return gpd.GeoSeries([box(*s.bounds)], crs=s.crs).to_crs(utm_epsg(site)).total_bounds
