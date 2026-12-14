# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
score_arcgis.py
===============
Scores the outlines that the ArcGIS Pro tool "Regularize Building Footprint" returned
(arcgis_regularize.py) with the measures of the regularisation table: scene IoU, and medians
over the matched polygons of the building IoU, PoLiS, the orientation error and the N-ratio.
The polygons, the reference and the matching are those of run_regularization_benchmark.py
(<results>/<site>/all_methods.gpkg and matches.csv), so the rows are comparable with the
other methods. DRP-Net is compared with every ArcGIS setting building by building (paired
differences, Wilcoxon signed-rank test).

    python score_arcgis.py --arcgis <folder with the output shapefiles> --results ../results

An output outline is linked to its input by the field "src". If the tool did not keep that
field, the outline is linked to the input outline that it overlaps most. An input outline with
no output counts as missing (no area in the scene IoU, no value in the medians).

Writes <results>/arcgis_regularize.csv (one row per site, method and tolerance),
<results>/arcgis_regularize_paired.csv and <results>/<site>/arcgis_per_polygon.csv.
"""
import argparse
import glob
import os
import re

import numpy as np

SITES = ("hicksdome", "england", "france", "purdue")
PRIMARY = ("RIGHT_ANGLES", 1.0)          # the setting compared in the table


def link_to_input(out, raw):
    """{src: geometry} for the output outlines."""
    import shapely
    from shapely.ops import unary_union
    cols = {c.lower(): c for c in out.columns}
    if "src" in cols:
        key = out[cols["src"]].astype(int).values
        how = "field src"
    else:
        tree = shapely.STRtree(raw.geometry.values)
        key = np.full(len(out), -1)
        for i, g in enumerate(out.geometry.values):
            cand = tree.query(g)
            if len(cand):
                a = [g.intersection(raw.geometry.values[j]).area for j in cand]
                key[i] = int(raw.index[cand[int(np.argmax(a))]])
        how = "largest overlap"
    parts = {}
    for k, g in zip(key, out.geometry.values):
        if k >= 0 and g is not None and not g.is_empty:
            parts.setdefault(int(k), []).append(g)
    return {k: (v[0] if len(v) == 1 else unary_union(v)) for k, v in parts.items()}, how


def main():
    import geopandas as gpd
    import pandas as pd
    from scipy.stats import wilcoxon
    from shapely import force_2d
    from shapely.ops import unary_union
    import evaluate_regularization as ev
    from run_regularization_benchmark import orientation_error_deg, scene_scores

    ap = argparse.ArgumentParser()
    ap.add_argument("--arcgis", required=True, help="folder with <site>__<method>__k<k>.shp")
    ap.add_argument("--results", default="../results")
    ap.add_argument("--label", default="ArcGIS", help="name of the method in the output tables")
    ap.add_argument("--out", default=None, help="folder for the tables (default: the results folder)")
    ap.add_argument("--stem", default="arcgis_regularize", help="name of the output tables, without .csv")
    ap.add_argument("--primary", default="%s:%g" % PRIMARY, help="METHOD:K of the setting compared in the table")
    ap.add_argument("--sites", nargs="*", default=list(SITES), help="sites to score (default: the four test sites)")
    a = ap.parse_args()
    a.out = a.out or a.results
    PRIMARY_ = (a.primary.split(":")[0], float(a.primary.split(":")[1]))
    log = {}
    lp = os.path.join(a.arcgis, "arcgis_run_log.csv")
    if os.path.exists(lp):
        for _, r in pd.read_csv(lp).iterrows():
            log[r["file"]] = r
    rows, paired = [], []
    for site in a.sites:
        files = sorted(glob.glob(os.path.join(a.arcgis, site + "__*.shp")))
        if not files:
            continue
        d = os.path.join(a.results, site)
        allp = os.path.join(d, "all_methods.gpkg")
        raw = gpd.read_file(allp, layer="Raw input").set_index("src").sort_index()
        gt = gpd.read_file(allp, layer="reference")
        m = pd.read_csv(os.path.join(d, "matches.csv"))
        match = dict(zip(m.pred_idx.astype(int), m.gt_idx.astype(int)))
        gtu = unary_union(list(gt.geometry))
        pp = pd.read_csv(os.path.join(d, "per_polygon.csv"))
        drp = pp[pp.method == "DRP-Net"].set_index("pred_idx")
        per = []
        for f in files:
            mm = re.match(r"(.+?)__(.+)__k(.+)\.shp$", os.path.basename(f))
            method, k = mm.group(2), float(mm.group(3).replace("p", "."))
            out = gpd.read_file(f)
            if out.crs is not None and out.crs != raw.crs:
                out = out.to_crs(raw.crs)
            out["geometry"] = force_2d(out.geometry.values)
            geoms, how = link_to_input(out, raw)
            geoms = {s: ev.ensure_valid(g) for s, g in geoms.items()}
            geoms = {s: g for s, g in geoms.items() if g is not None}
            status = out[[c for c in out.columns if c.upper() == "STATUS"][0]] if any(c.upper() == "STATUS" for c in out.columns) else None
            rec = []
            for s, gi in match.items():
                q = geoms.get(s)
                g = gt.geometry.iloc[gi]
                if q is None:
                    rec.append(dict(src=s, iou=np.nan, polis=np.nan, orient=np.nan, n_verts=np.nan, n_ratio=np.nan))
                    continue
                e = ev.compute_all_metrics(q, g)
                n_gt = len(np.asarray(g.exterior.coords)) - 1
                rec.append(dict(src=s, iou=e["iou"], polis=e["polis_m"], orient=orientation_error_deg(q, g),
                                n_verts=e["n_verts"], n_ratio=e["n_verts"] / n_gt if n_gt else np.nan))
            t = pd.DataFrame(rec).set_index("src")
            lg = log.get(os.path.basename(f))
            rows.append(dict(site=site, method=a.label, arcgis_method=method, k_cells=k,
                             tolerance_m=float(lg["tolerance_m"]) if lg is not None else np.nan,
                             n_input=len(raw), n_output=len(geoms), n_matched=int(t.iou.notna().sum()), linked_by=how,
                             share_not_regularised=float((status.astype(int) == 1).mean()) if status is not None else np.nan,
                             scene_iou=scene_scores(list(geoms.values()), gtu)["iou"],
                             building_iou=t.iou.median(), polis=t.polis.median(), orient=t.orient.median(),
                             n_ratio=t.n_ratio.median(), median_verts=t.n_verts.median(),
                             seconds=float(lg["seconds"]) if lg is not None else np.nan,
                             arcgis=str(lg["arcgis"]) if lg is not None else ""))
            t2 = t.assign(site=site, arcgis_method=method, k_cells=k).reset_index()
            per.append(t2)
            # DRP-Net against this setting, building by building
            for col, dcol, better in (("iou", "iou", "higher"), ("polis", "polis_m", "lower"), ("orient", "orient_err_deg", "lower")):
                x, y = drp[dcol].reindex(t.index), t[col]
                ok = x.notna() & y.notna()
                dlt = (x - y)[ok]
                try:
                    p = wilcoxon(dlt[dlt != 0]).pvalue if (dlt != 0).sum() > 5 else np.nan
                except ValueError:
                    p = np.nan
                good = (dlt > 0) if better == "higher" else (dlt < 0)
                paired.append(dict(site=site, arcgis_method=method, k_cells=k, metric=col, n=int(ok.sum()),
                                   median_difference=float(dlt.median()) if len(dlt) else np.nan,
                                   share_drpnet_better=float(good.mean()) if len(dlt) else np.nan,
                                   share_equal=float((dlt == 0).mean()) if len(dlt) else np.nan, wilcoxon_p=p))
        os.makedirs(os.path.join(a.out, site), exist_ok=True)
        pd.concat(per).to_csv(os.path.join(a.out, site, a.stem + "_per_polygon.csv"), index=False)
    if not rows:
        raise SystemExit("no output shapefiles found in " + a.arcgis)
    df = pd.DataFrame(rows)
    df["table_row"] = (df.arcgis_method == PRIMARY_[0]) & (df.k_cells == PRIMARY_[1])
    df.to_csv(os.path.join(a.out, a.stem + ".csv"), index=False)
    pd.DataFrame(paired).to_csv(os.path.join(a.out, a.stem + "_paired.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_columns", 30, "display.max_rows", 200)
    show = ["site", "arcgis_method", "k_cells", "tolerance_m", "n_output", "share_not_regularised", "scene_iou",
            "building_iou", "polis", "orient", "n_ratio", "median_verts", "seconds"]
    print(df[show].round(3).to_string(index=False))
    prim = df[df.table_row]
    if len(prim):
        print("\nRow for the table (%s, tolerance of %g cells): scene IoU, PoLiS, orientation error, N-ratio" % PRIMARY_)
        for s in a.sites:
            r = prim[prim.site == s]
            if len(r):
                r = r.iloc[0]
                print("  %-10s %.3f  %.2f  %.1f  %.2f" % (s, r.scene_iou, r.polis, r.orient, r.n_ratio))
    print("\nwrote", os.path.join(a.out, a.stem + ".csv"))


if __name__ == "__main__":
    main()
