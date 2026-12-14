# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
vaihingen_score.py
==================
Scores the outlines of Vaihingen Areas 1 to 3 (vaihingen_extract.py, then
run_regularization_benchmark.py for each area) with the measures that Liu et al. (2025) report
for the same areas, and puts them beside the published values.

    python vaihingen_score.py --bench ../results_vaihingen/bench --out ../results_vaihingen

Measures, per area, over the extracted outlines matched one-to-one to a reference building
(matching of run_regularization_benchmark.py: largest overlap, IoU of at least 0.1):
  PoLiS       mean over the matched buildings (m), as in Liu et al.; the median is also given
  RMSE        corner accuracy: every vertex of an outline is paired with the nearest vertex of
              its reference building; pairs closer than 3 m enter the root mean square (m),
              following the 3 m radius of Liu et al.; the share of vertices within 3 m is given
  scene IoU, building IoU (median), orientation error (median, degrees), N-ratio (median)
The RCC measure of Liu et al. is not computed, because its definition depends on a corner
correspondence that the article does not specify.

Published values of Liu et al. (2025), Remote Sensing 17, 3498, Table 3 (proposed method) and
Table 4 (their averages for Vaihingen):
"""
import argparse
import os

import numpy as np

LIU = {  # area: (RMSE, PoLiS, RCC) of the proposed method, Table 3
    1: (0.87, 0.84, 0.69), 2: (0.68, 0.60, 0.57), 3: (0.90, 0.68, 0.65)}
LIU_AVG = {  # method: (RMSE, PoLiS, RCC), Vaihingen average, Table 4
    "Liu et al. (2025)": (0.81, 0.71, 0.64), "global optimisation (Liu et al. 2024)": (0.82, 0.70, 0.63),
    "dominant direction (Zhao et al. 2016)": (1.17, 0.87, 0.92), "Douglas-Peucker": (0.89, 0.78, 0.73),
    "sleeve fitting": (1.13, 0.85, 0.86)}
METHODS = ["Raw input", "Douglas-Peucker", "Min. bounding rect.", "Right-angle ortho.", "Edge collapse", "DRP-Net"]


def corner_pairs(q, g, radius=3.0):
    pv = np.asarray(q.exterior.coords)[:-1]
    gv = np.asarray(g.exterior.coords)[:-1]
    d = np.sqrt(((pv[:, None, :] - gv[None, :, :]) ** 2).sum(-1)).min(1)
    return d[d <= radius], len(d)


def main():
    import geopandas as gpd
    import pandas as pd
    from shapely.ops import unary_union
    import evaluate_regularization as ev
    from run_regularization_benchmark import orientation_error_deg, scene_scores

    ap = argparse.ArgumentParser()
    ap.add_argument("--bench", default="../results_vaihingen/bench")
    ap.add_argument("--out", default="../results_vaihingen")
    a = ap.parse_args()
    rows, per = [], []
    for k in (1, 2, 3):
        d = os.path.join(a.bench, "vaihingen_area%d" % k)
        allp = os.path.join(d, "all_methods.gpkg")
        gt = gpd.read_file(allp, layer="reference")
        m = pd.read_csv(os.path.join(d, "matches.csv"))
        match = dict(zip(m.pred_idx.astype(int), m.gt_idx.astype(int)))
        gtu = unary_union(list(gt.geometry))
        for meth in METHODS:
            lay = gpd.read_file(allp, layer=meth).set_index("src")
            geoms = {int(s): g for s, g in lay.geometry.items()}
            sq, nv, rec = [], 0, []
            for s, gi in match.items():
                q, g = geoms.get(s), gt.geometry.iloc[gi]
                if q is None or q.is_empty:
                    continue
                q = max(getattr(q, "geoms", [q]), key=lambda p: p.area)
                e = ev.compute_all_metrics(q, g)
                c, n = corner_pairs(q, g)
                sq.extend((c ** 2).tolist())
                nv += n
                n_gt = len(np.asarray(g.exterior.coords)) - 1
                rec.append(dict(area=k, method=meth, src=s, polis=e["polis_m"], iou=e["iou"],
                                orient=orientation_error_deg(q, g), n_ratio=e["n_verts"] / n_gt))
            t = pd.DataFrame(rec)
            per.append(t)
            rows.append(dict(area=k, method=meth, n_reference=len(gt), n_extracted=len(geoms), n_matched=len(t),
                             scene_iou=scene_scores(list(geoms.values()), gtu)["iou"],
                             polis_mean=t.polis.mean(), polis_median=t.polis.median(),
                             rmse_corners=float(np.sqrt(np.mean(sq))) if sq else np.nan,
                             share_corners_within_3m=len(sq) / max(nv, 1),
                             building_iou=t.iou.median(), orient=t.orient.median(), n_ratio=t.n_ratio.median()))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "vaihingen_scores.csv"), index=False)
    pd.concat(per).to_csv(os.path.join(a.out, "vaihingen_per_polygon.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30)
    print(df.round(3).to_string(index=False))
    print("\nPoLiS (mean, m) and corner RMSE (m) per area; Liu et al. (2025) published values in brackets")
    for meth in ("Raw input", "Douglas-Peucker", "DRP-Net"):
        r = df[df.method == meth].set_index("area")
        print("  %-16s " % meth + "   ".join("A%d PoLiS %.2f (%.2f)  RMSE %.2f (%.2f)" % (
            k, r.loc[k, "polis_mean"], LIU[k][1], r.loc[k, "rmse_corners"], LIU[k][0]) for k in (1, 2, 3))
              + "   mean PoLiS %.2f (0.71)" % r.polis_mean.mean())


if __name__ == "__main__":
    main()
