# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
apply_refit.py
==============
Applies the wall re-fit (drpnet_refit.py) to an existing regularised layer and writes it as
<site>__<name>__k0.shp for score_arcgis.py.

    python apply_refit.py --results <results> --site <site> --grid <m> --src <shapefile> --name <name> [--rotate]
"""
import argparse
import os
import sys

import geopandas as gpd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from drpnet_refit import drop_collinear, refit_polygon


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--site", required=True)
    ap.add_argument("--grid", type=float, required=True)
    ap.add_argument("--src", required=True, help="regularised outlines with the field src")
    ap.add_argument("--name", required=True)
    ap.add_argument("--rotate", action="store_true")
    ap.add_argument("--clean", action="store_true", help="also drop vertices on straight walls")
    ap.add_argument("--no-refit", action="store_true", help="only the clean-up")
    ap.add_argument("--out", default=None)
    a = ap.parse_args()
    raw = gpd.read_file(os.path.join(a.results, a.site, "all_methods.gpkg"), layer="Raw input").set_index("src")
    reg = gpd.read_file(a.src)
    if reg.crs != raw.crs:
        reg = reg.to_crs(raw.crs)
    geoms = [q if a.no_refit else refit_polygon(q, raw.geometry.get(int(s)), a.grid, rotate=a.rotate)
             for s, q in zip(reg.src, reg.geometry)]
    if a.clean:
        geoms = [drop_collinear(q) for q in geoms]
    out = a.out or os.path.dirname(a.src)
    gpd.GeoDataFrame({"src": reg.src.values}, geometry=geoms, crs=raw.crs).to_file(
        os.path.join(out, "%s__%s__k0.shp" % (a.site, a.name)))
    print(a.site, a.name, "written")


if __name__ == "__main__":
    main()
