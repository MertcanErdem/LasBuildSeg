# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
run_buildingregulariser.py
==========================
Runs the open-source Building Regulariser (package "buildingregulariser", MIT licence,
https://github.com/DPIRD-DMA/Building-Regulariser), which its authors describe as an open
alternative to the ArcGIS tool "Regularize Building Footprint", on the raw extracted outlines
of the four test sites, so that it can be compared with DRP-Net.

    pip install buildingregulariser==0.3.0
    python run_buildingregulariser.py --results ../results --out ../results/buildingregulariser
    python score_arcgis.py --arcgis ../results/buildingregulariser --results ../results \
        --stem buildingregulariser --label "Building Regulariser" --primary RECOMMENDED:2.5

Settings, fixed before any result was seen. The documentation of the package gives one piece
of advice: the simplification tolerance "should be 2-3 x the raster pixel size". The row for
the table therefore uses a tolerance of 2.5 grid cells of the extraction and leaves every
other parameter at its default (RECOMMENDED, k = 2.5). The other runs show how much the
result depends on the settings:

  RECOMMENDED   tolerance of k = 2, 2.5 and 3 cells, other parameters at their defaults
  ALLDEFAULT    every parameter at its default (tolerance 0.5 m whatever the grid)
  RIGHTANGLES   tolerance of 2.5 cells, without 45-degree edges and without circles, which
                is the assumption that DRP-Net makes

Each output outline keeps the field "src" of its input outline. One core is used, and the
run time of each run is written to buildingregulariser_run_log.csv (read by score_arcgis.py
when it is copied to arcgis_run_log.csv, which this script also writes).
"""
import argparse
import csv
import os
import time
import warnings

GRID_M = {"hicksdome": 0.3048006, "england": 2.0, "france": 1.0, "purdue": 0.9144018}
RUNS = [("RECOMMENDED", 2.0, {}), ("RECOMMENDED", 2.5, {}), ("RECOMMENDED", 3.0, {}),
        ("ALLDEFAULT", None, {}),
        ("RIGHTANGLES", 2.5, dict(allow_45_degree=False, allow_circles=False))]


def main():
    import geopandas as gpd
    import buildingregulariser
    from buildingregulariser import regularize_geodataframe
    from importlib.metadata import version, PackageNotFoundError

    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="../results")
    ap.add_argument("--out", default="../results/buildingregulariser")
    ap.add_argument("--sites", nargs="*", default=list(GRID_M))
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    try:
        ver = version("buildingregulariser")
    except PackageNotFoundError:
        ver = getattr(buildingregulariser, "__version__", "0.3.0")
    warnings.filterwarnings("ignore")
    rows = []
    for site in a.sites:
        raw = gpd.read_file(os.path.join(a.results, site, "all_methods.gpkg"), layer="Raw input")[["src", "geometry"]]
        raw["src"] = raw["src"].astype("int32")
        g = GRID_M[site]
        for tag, k, extra in RUNS:
            kw = dict(num_cores=1, **extra)
            if k is not None:
                kw["simplify_tolerance"] = k * g
            tol = kw.get("simplify_tolerance", 0.5)
            kk = k if k is not None else round(0.5 / g, 4)
            name = "%s__%s__k%s.shp" % (site, tag, ("%g" % kk).replace(".", "p"))
            t0 = time.perf_counter()
            out = regularize_geodataframe(raw, **kw)
            dt = time.perf_counter() - t0
            out = out[out.geometry.notna() & ~out.geometry.is_empty]
            out[["src", "geometry"]].to_file(os.path.join(a.out, name))
            rows.append(dict(site=site, method=tag, k_cells=kk, tolerance_m=round(tol, 4), seconds=round(dt, 2),
                             n_input=len(raw), n_output=int(out["src"].nunique()), status="ok", file=name,
                             arcgis="buildingregulariser " + ver))
            print("%-10s %-12s tolerance %.3f m (%.3g cells)  %6.1f s  %5d of %5d outlines"
                  % (site, tag, tol, kk, dt, out["src"].nunique(), len(raw)), flush=True)
            for f in ("buildingregulariser_run_log.csv", "arcgis_run_log.csv"):
                with open(os.path.join(a.out, f), "w", newline="") as fh:
                    w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)


if __name__ == "__main__":
    main()
