# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
count_failure_modes.py
======================
Counts two DRP-Net failure modes seen in the worst-case plots:

1. Shrinkage: the output keeps only part of the building (area < 50 % of the
   extracted outline). Checks whether the raw regulariser output was
   self-intersecting, in which case the safeguard judged a different polygon
   from the one finally kept (largest valid part).
2. Grid-locked orientation: the output is aligned with the raster axes while
   the reference is oblique. The dominant direction is estimated from the
   staircase edges, which always run along the grid.

USAGE
-----
python count_failure_modes.py --site england --results ../results \
    --weights ../results/drpnet_weights.pth --rules ../results/drpnet_training.json
"""
import argparse, os, sys
import numpy as np
import pandas as pd
import geopandas as gpd
from shapely.geometry import Polygon

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_regularization_benchmark import DRPNet, dominant_angle


def fold(a):
    """Angle in degrees folded into [0, 45]."""
    a = np.degrees(a) % 90.0
    return min(a, 90.0 - a)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--results", default="../results")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--rules", required=True)
    a = ap.parse_args()
    d = os.path.join(a.results, a.site)
    t = pd.read_csv(os.path.join(d, "diagnosis.csv"), index_col="pred_idx")
    gp = os.path.join(d, "polygons.gpkg")
    raw = gpd.read_file(gp, layer="Raw_input").set_index("src")
    drp = gpd.read_file(gp, layer="DRP-Net").set_index("src")
    ref = gpd.read_file(gp, layer="reference")
    pp = pd.read_csv(os.path.join(d, "per_polygon.csv"))
    gt_idx = pp[pp.method == "Raw input"].set_index("pred_idx").gt_idx
    reg = DRPNet(a.weights, a.rules).reg

    rows = []
    for i in t.index:
        p, q = raw.geometry.loc[i], drp.geometry.loc[i]
        g = ref.geometry.iloc[int(gt_idx.loc[i])]
        pts = np.asarray(p.exterior.coords)[:-1]
        o = pts.mean(0)
        out = np.asarray(reg.regularize_and_snap(reg.apply_dlss(pts - o)), float)
        selfx = len(out) >= 3 and not Polygon(out).is_valid
        grid_dir = fold(dominant_angle(pts))                       # raw staircase edges
        ref_dir = fold(dominant_angle(np.asarray(g.exterior.coords)[:-1]))
        mrr = np.asarray(p.minimum_rotated_rectangle.exterior.coords)[:-1]
        mrr_dir = fold(dominant_angle(mrr))                         # rectangle axis
        out_dir = fold(dominant_angle(np.asarray(q.exterior.coords)[:-1]))
        rows.append(dict(pred_idx=i, area_ratio=q.area / p.area, self_intersecting=selfx,
                         ref_oblique=ref_dir > 10, out_on_grid=out_dir < 3,
                         staircase_dir=grid_dir, mrr_dir=mrr_dir, ref_dir=ref_dir,
                         out_dir=out_dir, passed_step=t.loc[i, "passed_step"],
                         d_polis=t.loc[i, "polis_m_drp"] - t.loc[i, "polis_m_raw"]))
    f = pd.DataFrame(rows).set_index("pred_idx")
    f.to_csv(os.path.join(d, "failure_modes.csv"))
    reg_ok = f.passed_step >= 0
    shrunk = f.area_ratio < 0.5
    gridlock = f.ref_oblique & f.out_on_grid & reg_ok
    loss = f.d_polis.clip(lower=0)
    print(f"===== {a.site}: {len(f)} matched polygons, {reg_ok.sum()} regularised =====")
    print(f"shrunk to <50% of area : {shrunk.sum():4d}  "
          f"(self-intersecting raw output: {(shrunk & f.self_intersecting).sum()})  "
          f"share of PoLiS increase {loss[shrunk].sum() / loss.sum():.0%}")
    print(f"self-intersecting raw output overall: {f.self_intersecting.sum()}")
    print(f"grid-locked (oblique reference, output on grid axes): {gridlock.sum():4d} "
          f"of {(f.ref_oblique & reg_ok).sum()} oblique-reference polygons  "
          f"share of PoLiS increase {loss[gridlock].sum() / loss.sum():.0%}")
    ob = f[f.ref_oblique]
    print("oblique references: median |direction error| staircase-edge estimate "
          f"{np.median(np.abs(ob.staircase_dir - ob.ref_dir)):.1f} deg, "
          f"minimum-rectangle estimate {np.median(np.abs(ob.mrr_dir - ob.ref_dir)):.1f} deg")


if __name__ == "__main__":
    main()
