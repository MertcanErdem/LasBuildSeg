# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
arcgis_holdout.py
=================
Runs ArcGIS Pro "Regularize Building Footprint" on the raw outlines of the held-out Illinois
8County tile, with exactly the call and settings of run_arcgis_regularize.py (three methods,
tolerance 1, 1.5, 2, 3 and 4 grid cells), so that changes to DRP-Net can be compared with ArcGIS
without looking at the four test sites. Run with the Python of ArcGIS Pro:

    "C:/Program Files/ArcGIS/Pro/bin/Python/envs/arcgispro-py3/python.exe" arcgis_holdout.py <input.shp> <output folder>
"""
import csv
import os
import sys
import time

import arcpy

SITE, G = "holdout_8county", 0.3048006
K = (1.0, 1.5, 2.0, 3.0, 4.0)
METHODS = ("RIGHT_ANGLES", "RIGHT_ANGLES_AND_DIAGONALS", "ANY_ANGLE")


def main():
    global SITE, G
    src, out_dir = sys.argv[1], sys.argv[2]
    if len(sys.argv) > 4:                      # another tuning set: <site> <grid in metres>
        SITE, G = sys.argv[3], float(sys.argv[4])
    arcpy.CheckOutExtension("3D")
    arcpy.env.overwriteOutput = True
    os.makedirs(out_dir, exist_ok=True)
    info = arcpy.GetInstallInfo()
    version = "%s %s (%s)" % (info.get("ProductName", "ArcGIS"), info.get("Version", "?"), arcpy.ProductInfo())
    n_in = int(arcpy.management.GetCount(src)[0])
    rows = []
    for method in METHODS:
        for k in K:
            tol = round(k * G, 4)
            name = "%s__%s__k%s.shp" % (SITE, method, ("%g" % k).replace(".", "p"))
            t0 = time.time()
            try:
                arcpy.ddd.RegularizeBuildingFootprint(src, os.path.join(out_dir, name), method, tol)
                n_out, msg = int(arcpy.management.GetCount(os.path.join(out_dir, name))[0]), "ok"
            except arcpy.ExecuteError:
                n_out, msg = 0, arcpy.GetMessages(2).replace("\n", " | ")
            rows.append(dict(site=SITE, method=method, k_cells=k, tolerance_m=tol, seconds=round(time.time() - t0, 2),
                             n_input=n_in, n_output=n_out, status=msg, file=name, arcgis=version))
            print(name, msg, n_out, "of", n_in)
    log = os.path.join(out_dir, "arcgis_run_log.csv")
    old = list(csv.DictReader(open(log))) if os.path.exists(log) else []
    rows = [r for r in old if r["site"] != SITE] + rows
    with open(log, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    arcpy.CheckInExtension("3D")


if __name__ == "__main__":
    main()
