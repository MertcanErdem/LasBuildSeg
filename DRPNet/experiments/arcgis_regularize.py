# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
arcgis_regularize.py
====================
Runs the ArcGIS Pro tool "Regularize Building Footprint" (3D Analyst) on the raw extracted
outlines of the four test sites, so that it can be compared with DRP-Net. It needs ArcGIS Pro
with the 3D Analyst extension; nothing else. Run it with the Python of ArcGIS Pro:

    Start menu > ArcGIS > Python Command Prompt, then
    python arcgis_regularize.py

Inputs   input/<site>_raw.shp     the raw outlines, in UTM metres, with the field "src"
Outputs  output/<site>__<method>__k<k>.shp   one file per site, method and tolerance
         output/arcgis_run_log.csv           settings, run time and ArcGIS version of each run

Settings. The tool has one required number, the tolerance: the largest distance that the
regularised outline may lie from the input outline. It is set to k grid cells of the
extraction, for k = 1, 1.5, 2, 3 and 4, because the staircase of a raw outline is about one
cell deep. k = 1 is the same limit that the safeguard of DRP-Net uses and is the setting
compared in the table; the others show how much the result depends on it. Densification,
precision and the diagonal penalty are left at the defaults of the tool. Three methods of the
tool are run: RIGHT_ANGLES (the one for ordinary buildings), RIGHT_ANGLES_AND_DIAGONALS and
ANY_ANGLE. The CIRCLE method is not run.

The results are scored with score_arcgis.py on the computer that holds the benchmark.
"""
import csv
import os
import time

import arcpy

HERE = os.path.dirname(os.path.abspath(__file__))
GRID_M = {"hicksdome": 0.3048006, "france": 1.0, "purdue": 0.9144018, "england": 2.0}   # cell of the extraction (m)
K = (1.0, 1.5, 2.0, 3.0, 4.0)                                                            # tolerance in cells
METHODS = ("RIGHT_ANGLES", "RIGHT_ANGLES_AND_DIAGONALS", "ANY_ANGLE")


def main():
    if arcpy.CheckExtension("3D") != "Available":
        raise SystemExit("The 3D Analyst extension is not available on this computer (licence: %s)."
                         % arcpy.CheckExtension("3D"))
    arcpy.CheckOutExtension("3D")
    arcpy.env.overwriteOutput = True
    out_dir = os.path.join(HERE, "output")
    os.makedirs(out_dir, exist_ok=True)
    info = arcpy.GetInstallInfo()
    version = "%s %s (%s)" % (info.get("ProductName", "ArcGIS"), info.get("Version", "?"), arcpy.ProductInfo())
    print(version)
    rows = []
    for site, g in GRID_M.items():
        src = os.path.join(HERE, "input", site + "_raw.shp")
        if not os.path.exists(src):
            print("missing", src)
            continue
        n_in = int(arcpy.management.GetCount(src)[0])
        for method in METHODS:
            for k in K:
                tol = round(k * g, 4)
                name = "%s__%s__k%s.shp" % (site, method, ("%g" % k).replace(".", "p"))
                out = os.path.join(out_dir, name)
                t0 = time.time()
                try:
                    arcpy.ddd.RegularizeBuildingFootprint(src, out, method, tol)
                    n_out = int(arcpy.management.GetCount(out)[0])
                    msg = "ok"
                except arcpy.ExecuteError:
                    n_out, msg = 0, arcpy.GetMessages(2).replace("\n", " | ")
                dt = time.time() - t0
                rows.append(dict(site=site, method=method, k_cells=k, tolerance_m=tol, seconds=round(dt, 2),
                                 n_input=n_in, n_output=n_out, status=msg, file=name, arcgis=version))
                print("%-10s %-27s k = %-3g tolerance %6.3f m  %6.1f s  %5d of %5d outlines  %s"
                      % (site, method, k, tol, dt, n_out, n_in, msg))
                with open(os.path.join(out_dir, "arcgis_run_log.csv"), "w", newline="") as f:
                    w = csv.DictWriter(f, fieldnames=list(rows[0]))
                    w.writeheader()
                    w.writerows(rows)
    arcpy.CheckInExtension("3D")
    print("\nFinished. Copy the whole 'output' folder back, with arcgis_run_log.csv in it.")


if __name__ == "__main__":
    main()
