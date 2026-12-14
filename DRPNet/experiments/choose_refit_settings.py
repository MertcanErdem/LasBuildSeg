# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
choose_refit_settings.py
========================
Writes DRP-Net outlines, unchanged and after the wall re-fit (drpnet_refit.py), as shapefiles
named <site>__<variant>__k0.shp, so that score_arcgis.py scores them exactly like the ArcGIS
outputs (same reference, matching and measures).

  tune   python choose_refit_settings.py tune  --results ../results_tuning --site holdout_8county --grid 0.3048006 --out <folder>
         every combination of d_max (cells), iterations and statistic, on the held-out tile only
  apply  python choose_refit_settings.py apply --results ../results --out <folder> --d_max D --iters I --stat S
         the one chosen setting on the four test sites
"""
import argparse
import itertools
import os
import sys

import geopandas as gpd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drpnet_refit import refit_polygon

GRID_M = {"hicksdome": 0.3048006, "england": 2.0, "france": 1.0, "purdue": 0.9144018,
          "holdout_8county": 0.3048006}


def write(site, results, out, variants):
    allp = os.path.join(results, site, "all_methods.gpkg")
    raw = gpd.read_file(allp, layer="Raw input").set_index("src")
    drp = gpd.read_file(allp, layer="DRP-Net").set_index("src")
    g = GRID_M[site]
    os.makedirs(out, exist_ok=True)
    drp.reset_index().to_file(os.path.join(out, "%s__DRPNET__k0.shp" % site))
    for name, kw in variants:
        geoms = [refit_polygon(q, raw.geometry.get(s), g, **kw) for s, q in drp.geometry.items()]
        gpd.GeoDataFrame({"src": drp.index.values}, geometry=geoms, crs=drp.crs).to_file(
            os.path.join(out, "%s__%s__k0.shp" % (site, name)))
        print(site, name, "written")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["tune", "apply"])
    ap.add_argument("--results", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--site", nargs="*", default=None)
    ap.add_argument("--d_max", type=float, default=2.0)
    ap.add_argument("--iters", type=int, default=3)
    ap.add_argument("--stat", default="mean")
    a = ap.parse_args()
    if a.mode == "tune":
        variants = [("REFIT-d%s-i%d-%s" % (("%g" % d).replace(".", "p"), i, s), dict(d_max=d, iters=i, stat=s))
                    for d, i, s in itertools.product((1.0, 1.5, 2.0, 3.0), (1, 2, 3), ("mean", "median"))]
        sites = a.site or ["holdout_8county"]
    else:
        variants = [("REFIT", dict(d_max=a.d_max, iters=a.iters, stat=a.stat))]
        sites = a.site or ["hicksdome", "england", "france", "purdue"]
    for s in sites:
        write(s, a.results, a.out, variants)


if __name__ == "__main__":
    main()
