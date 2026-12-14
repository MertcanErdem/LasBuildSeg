# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
make_alpha_figure.py
====================
Fig. (alpha effect): footprints over one residential block of the Hicks Dome tile at alpha = 0.05
and alpha = 0.20 (K = 3, one alpha shape per connected patch, as the released software), with the
reference footprints dashed. The extraction is the one of activeparams_adaptiveparams.py
(adaptive height and ruggedness thresholds, extract_footprints), run on the height rasters of the
benchmark run (benchmark_sites/rasters/hicksdome), so no raster has to be rebuilt.

    python make_alpha_figure.py <benchmark_sites folder> <work folder> <output.pdf>
(base Anaconda environment: rasterio, laspy, CSF)
"""
import importlib.util
import json
import os
import sys

BENCH, WD, OUT = sys.argv[1], sys.argv[2], sys.argv[3]
spec = importlib.util.spec_from_file_location("ap", os.path.join(BENCH, "scripts", "activeparams_adaptiveparams.py"))
ap = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ap)

LAZ = os.path.join(BENCH, "lidar", "USGS_LPC_IL_HicksDome_FluorsparDistrict_2019_D19_2339_5650.laz")
GT = os.path.join(BENCH, "reference", "hicksdome_gt.geojson")
RAS = os.path.join(BENCH, "rasters", "hicksdome")
EPSG, RES, K = 6457, 1.0, 3


def extract(alpha, per_component=True):
    wd = os.path.join(WD, "a%g%s" % (alpha, "" if per_component else "_whole"))
    os.makedirs(wd, exist_ok=True)
    cfg = ap.pre_analysis(LAZ, EPSG, RES)
    a_used, _ = ap.resolve_alpha(alpha, cfg)
    nd = os.path.join(RAS, "ndhm.tif")
    hT, tau = ap.adaptive_thresholds(nd, cfg["metres_per_unit"])
    gj, info = ap.extract_footprints(nd, os.path.join(RAS, "dsm3857.tif"), cfg, a_used, K, hT, tau, wd, EPSG,
                                     per_component=per_component)
    m = ap.score(GT, gj) if gj else {}
    json.dump(dict(alpha=a_used, hT=float(hT), tau=float(tau), metrics=m, info=info),
              open(os.path.join(wd, "summary.json"), "w"), indent=1, default=float)
    print("alpha %g: %s" % (a_used, {k: round(v, 3) if isinstance(v, float) else v for k, v in m.items()}))
    return gj


def figure(gjw, gj05, gj20):
    import geopandas as gpd
    import matplotlib
    import numpy as np
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    from matplotlib.patches import Patch
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import gis_style as G
    G.use_style()
    gt = gpd.read_file(GT)
    w, a, b = gpd.read_file(gjw), gpd.read_file(gj05), gpd.read_file(gj20)
    crs = f"EPSG:{G.utm_epsg('hicksdome')}"     # UTM zone of the site, as every map of the paper
    gt, w, a, b = gt.to_crs(crs), w.to_crs(crs), a.to_crs(crs), b.to_crs(crs)
    # window: the 160 m square with the most reference buildings
    c = np.array([[p.x, p.y] for p in gt.geometry.centroid])
    h = 80.0
    k = int(np.argmax([np.sum(np.all(np.abs(c - q) < h * 0.8, axis=1)) for q in c]))
    x, y = c[k]
    box = (x - h, y - h, x + h, y + h)
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.95))
    fig.subplots_adjust(left=0.06, right=0.995, top=0.90, bottom=0.17, wspace=0.08)
    for k, (ax, g, t) in enumerate(((axs[0], w, "(a) $\\alpha = 0.05$, whole tile at once"),
                                    (axs[1], a, "(b) $\\alpha = 0.05$, one shape per patch"),
                                    (axs[2], b, "(c) $\\alpha = 0.20$, one shape per patch"))):
        G.draw_hillshade(ax, "hicksdome")
        g.cx[box[0]:box[2], box[1]:box[3]].plot(ax=ax, fc="#2e8b3d", alpha=0.45, ec="#1d5e28", lw=0.6,
                                                zorder=5)
        gt.cx[box[0]:box[2], box[1]:box[3]].boundary.plot(ax=ax, color=G.INK, lw=0.6, ls="--", zorder=6)
        ax.set_xlim(box[0], box[2]); ax.set_ylim(box[1], box[3])
        G.frame(ax)
        G.utm_ticks(ax, left=(k == 0))
        ax.set_title(t, loc="left", fontweight="bold")
        if k == 0:
            G.scale_bar(ax, length=50)
        if k == 2:
            G.north_arrow(ax)
    h_ = [Patch(fc="#2e8b3d", alpha=0.45, ec="#1d5e28", label="Extracted footprint"),
          Line2D([], [], color=G.INK, lw=0.6, ls="--", label="Reference footprint"),
          Patch(fc="#9c9c9c", label="Hillshade of the ALS surface model")]
    G.legend_box(fig, h_, loc="lower center", ncol=3, bbox_to_anchor=(0.5, 0.0), fontsize=6.8)
    fig.savefig(OUT)
    fig.savefig(OUT.replace(".pdf", ".png"), dpi=220)
    print("wrote", OUT)


if __name__ == "__main__":
    if os.path.exists(os.path.join(WD, "a0.2", "extracted_buildings.geojson")) and "--rerun" not in sys.argv:
        # reuse the extraction of an earlier run; --rerun repeats it
        figure(*[os.path.join(WD, d, "extracted_buildings.geojson") for d in ("a0.05_whole", "a0.05", "a0.2")])
    else:
        figure(extract(0.05, per_component=False), extract(0.05), extract(0.20))
