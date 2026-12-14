# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
diagnose_sites.py
=================
Read-only diagnosis of where DRP-Net loses accuracy at a test site. No method
setting is changed. For every matched extracted polygon it records:

  * size and complexity: area, raw vertex count, reference vertex count;
  * merging: how many reference buildings the extracted polygon covers
    (reference polygons with at least 50 % of their area inside it);
  * the safeguard outcome: mean boundary displacement of each attempt and the
    attempt that passed (-1 = kept the extracted outline);
  * PoLiS / IoU / vertices for raw, Visvalingam-Whyatt (a pure simplifier with
    similar vertex reduction), DRP-Net without network, DRP-Net without
    safeguard and DRP-Net.

USAGE
-----
python diagnose_sites.py --site england --grid 2.0 --results ../results \
    --weights ../results/drpnet_weights.pth --rules ../results/drpnet_training.json
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
import geopandas as gpd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_regularization_benchmark import DRPNet

METHODS = {"Raw input": "raw", "Visvalingam-Whyatt": "vw",
           "DRP-Net: optimisation only": "nonet", "DRP-Net: no safeguard": "nosafe",
           "DRP-Net": "drp"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--grid", type=float, required=True)
    ap.add_argument("--results", default="../results")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--rules", required=True)
    a = ap.parse_args()
    d = os.path.join(a.results, a.site)

    pp = pd.read_csv(os.path.join(d, "per_polygon.csv"))
    pp = pp[pp.method.isin(METHODS)]
    wide = pp.pivot_table(index="pred_idx", columns="method",
                          values=["polis_m", "iou", "n_verts", "hd_m", "orient_err_deg"])
    wide.columns = [f"{m}_{METHODS[k]}" for m, k in wide.columns]
    gt_idx = pp[pp.method == "Raw input"].set_index("pred_idx").gt_idx

    gp = os.path.join(d, "polygons.gpkg")
    raw = gpd.read_file(gp, layer="Raw_input").set_index("src")
    ref = gpd.read_file(gp, layer="reference")
    sidx = ref.sindex

    drp = DRPNet(a.weights, a.rules)
    reg = drp.reg
    rows = []
    for i in wide.index:
        p = raw.geometry.loc[i]
        cand = ref.iloc[list(sidx.intersection(p.bounds))]
        inside = [r for r in cand.geometry
                  if r.area > 0 and r.intersection(p).area / r.area >= 0.5]
        g = ref.geometry.iloc[int(gt_idx.loc[i])]
        # safeguard attempts, exactly as regularize_with_fidelity runs them
        pts = np.asarray(p.exterior.coords)[:-1]
        o = pts.mean(0); q = pts - o
        dnet = reg.apply_dlss(q)
        eps0, m0 = reg.learned_eps, reg.merge_frac
        disp, passed = [], -1
        for k, (es, m) in enumerate(reg.relax_steps):
            reg.learned_eps, reg.merge_frac = eps0 * es, m
            dd = np.inf
            orient0 = reg.orientation
            for orient in (["edges", "rectangle"] if orient0 == "both" else [orient0]):
                reg.orientation = orient
                try:
                    out = np.asarray(reg.regularize_and_snap(dnet), float)
                    if reg.judge_kept_part and len(out) >= 4:
                        out = reg.kept_part(out)
                    if out is not None and len(out) >= 4:
                        dd = min(dd, reg.mean_displacement(out, q))
                except Exception:
                    pass
            reg.orientation = orient0
            disp.append(dd)
            if passed < 0 and dd <= reg.fidelity_cells * a.grid:
                passed = k
        reg.learned_eps, reg.merge_frac = eps0, m0
        rows.append(dict(pred_idx=i, area=p.area, perimeter=p.length,
                         raw_verts=len(pts), ref_verts=len(g.exterior.coords) - 1,
                         n_ref_inside=len(inside), passed_step=passed,
                         disp0_cells=disp[0] / a.grid, disp1_cells=disp[1] / a.grid,
                         disp2_cells=disp[2] / a.grid))
    t = pd.DataFrame(rows).set_index("pred_idx").join(wide)
    t.to_csv(os.path.join(d, "diagnosis.csv"))
    print(f"[{a.site}] wrote {len(t)} rows to diagnosis.csv")


if __name__ == "__main__":
    main()
