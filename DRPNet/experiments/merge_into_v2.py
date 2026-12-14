# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
merge_into_v2.py
================
After run_regularization_benchmark.py has written the new DRP-Net results to results_v2/, this
copies over from results/ everything the benchmark does not produce and that the change of
DRP-Net does not affect: the EVO-build outlines and scores (appended to per_polygon.csv,
scene.csv and all_methods.gpkg, as run_evo_sites.py does), the files of the baseline of Song and
Jung, the ArcGIS and Building Regulariser outputs, the trained weights and the other top-level
files. Files that are recomputed later (regularisation_summary.csv, the ArcGIS and Building
Regulariser score tables, network ablation, diagnosis, mesh) are copied too and then overwritten.

    python merge_into_v2.py --old ../results --new ../results_v2
"""
import argparse
import os
import shutil

import geopandas as gpd
import pandas as pd

SITES = ["hicksdome", "england", "france", "purdue"]
EVO = "EVO-build (Song and Han)"
SKIP_DIRS = ("flood",)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", default="../results")
    ap.add_argument("--new", default="../results_v2")
    a = ap.parse_args()
    for f in os.listdir(a.old):                                  # top level
        src, dst = os.path.join(a.old, f), os.path.join(a.new, f)
        if f in SITES or os.path.exists(dst):
            continue
        if os.path.isdir(src):
            shutil.copytree(src, dst)
        else:
            shutil.copy2(src, dst)
    for s in SITES:
        o, n = os.path.join(a.old, s), os.path.join(a.new, s)
        for f in os.listdir(o):
            src, dst = os.path.join(o, f), os.path.join(n, f)
            if os.path.exists(dst) or (os.path.isdir(src) and f.startswith(SKIP_DIRS)):
                continue
            (shutil.copytree if os.path.isdir(src) else shutil.copy2)(src, dst)
        pp_o = pd.read_csv(os.path.join(o, "per_polygon.csv"))
        pp_n = pd.read_csv(os.path.join(n, "per_polygon.csv"))
        if EVO not in set(pp_n.method):
            pd.concat([pp_n, pp_o[pp_o.method == EVO]], ignore_index=True).to_csv(
                os.path.join(n, "per_polygon.csv"), index=False)
        sc_o = pd.read_csv(os.path.join(o, "scene.csv"))
        sc_n = pd.read_csv(os.path.join(n, "scene.csv"))
        if EVO not in set(sc_n.method):
            pd.concat([sc_n, sc_o[sc_o.method == EVO]], ignore_index=True).to_csv(
                os.path.join(n, "scene.csv"), index=False)
        g = gpd.read_file(os.path.join(o, "all_methods.gpkg"), layer=EVO)
        g.to_file(os.path.join(n, "all_methods.gpkg"), layer=EVO, driver="GPKG")
        m_o = pd.read_csv(os.path.join(o, "matches.csv"))
        m_n = pd.read_csv(os.path.join(n, "matches.csv"))
        same = m_o.equals(m_n)
        print("%-10s EVO-build merged; matching identical to the old run: %s" % (s, same))


if __name__ == "__main__":
    main()
