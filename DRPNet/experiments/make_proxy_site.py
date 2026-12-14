# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
make_proxy_site.py
==================
Turns the synthetic OpenStreetMap benchmark of tune_regulariser_proxy.py (300 held-out Kuala
Lumpur outlines, random rotation, rasterised at 1 m, boundary cells flipped with probability 0.3,
seed 0; exactly the "noisy proxy" of the paper) into a pseudo-site: extracted outlines and
reference outlines as GeoJSON in UTM 47N, each building moved to its own 600 m cell so that
neighbours cannot overlap. run_regularization_benchmark.py, ArcGIS and score_arcgis.py can then
treat it like a test site. Used only to choose settings, never as a result.

    python make_proxy_site.py --out ../results_tuning/proxy_input
"""
import argparse
import json
import os
import sys

import geopandas as gpd
from shapely import affinity

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from tune_regulariser_proxy import build_proxy


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--polys", default=os.path.join(os.path.dirname(__file__), "..", "results", "proxy_osm_lonlat.json"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--noise", type=float, default=0.3)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    pairs = build_proxy(json.load(open(a.polys)), seed=a.seed, noise=a.noise)
    raws, refs = [], []
    for i, (raw, ref) in enumerate(pairs):
        dx, dy = 500000 + (i % 20) * 600.0, 300000 + (i // 20) * 600.0
        raws.append(affinity.translate(raw, dx, dy))
        refs.append(affinity.translate(ref, dx, dy))
    os.makedirs(a.out, exist_ok=True)
    gpd.GeoDataFrame({"id": range(len(raws))}, geometry=raws, crs=32647).to_file(os.path.join(a.out, "pred.geojson"))
    gpd.GeoDataFrame({"id": range(len(refs))}, geometry=refs, crs=32647).to_file(os.path.join(a.out, "gt.geojson"))
    print(len(pairs), "pairs written to", a.out)


if __name__ == "__main__":
    main()
