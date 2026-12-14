# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
network_ablation.py
===================
What the trained network adds to DRP-Net.

The complete method (network, simplification, corner consolidation, optimisation,
snapping and the fidelity safeguard) is run on the extracted outlines of a site in
three ways that differ only in the first step:

  trained        the trained 418-weight network (the method of the paper)
  identity       the network replaced by the identity: the outline is resampled to
                 128 vertices and no correction is added, which is what an untrained
                 DRP-Net returns
  no_resampling  the first step removed altogether: the extracted vertices go
                 straight to the simplification

All later steps and the safeguard are the same, so a difference between "trained"
and "identity" is the effect of the learned weights alone.

Reported per site and variant: scene IoU; medians over matched polygons of the
building IoU, PoLiS, orientation error and N-ratio; the share of outlines that the
safeguard accepts at the first attempt, after relaxing the tolerances, or keeps as
extracted; and, for "trained" against each other variant, paired per-building
differences with a two-sided Wilcoxon signed-rank test.

Inputs: <results>/<site>/all_methods.gpkg and matches.csv, written by
run_regularization_benchmark.py.

USAGE
    python network_ablation.py --results ../results --weights ../results/drpnet_weights.pth \
        --rules ../results/drpnet_training.json --sites hicksdome france --workers 2
"""
import argparse
import os
import time
import warnings
from multiprocessing import Pool

import numpy as np

warnings.filterwarnings("ignore")
VARIANTS = ("trained", "identity", "no_resampling")
GRID_M = {"hicksdome": 0.3048006, "england": 2.0, "france": 1.0, "purdue": 0.9144018}
MIN_FREE_GB = 0.6           # a worker waits while less physical memory than this is free
DRP = None
TRAINED = None


def _wait_for_memory():
    try:
        import psutil
    except ImportError:
        return
    while psutil.virtual_memory().available < MIN_FREE_GB * 2 ** 30:
        time.sleep(5)


def _init(weights, rules, grid):
    global DRP, TRAINED
    import torch
    torch.set_num_threads(1)
    from run_regularization_benchmark import DRPNet
    DRP = DRPNet(weights, rules)
    DRP.grid = grid
    TRAINED = DRP.reg.apply_dlss


def _one(item):
    from shapely import wkb as _wkb
    src, blob = item
    _wait_for_memory()
    poly = _wkb.loads(blob)
    reg = DRP.reg
    out = {}
    for v in VARIANTS:
        if v == "trained":
            reg.apply_dlss = TRAINED
        elif v == "identity":
            reg.apply_dlss = lambda pts: reg.resample_polygon(np.asarray(pts, dtype=float), reg.dlss_points)
        else:
            reg.apply_dlss = lambda pts: np.asarray(pts, dtype=float)
        DRP.steps = {}
        t = time.perf_counter()
        q = DRP.run(poly, "full")
        dt = time.perf_counter() - t
        steps = DRP.steps.get("full", {})
        step = next(iter(steps)) if steps else None        # None: outline of three vertices or fewer
        out[v] = (q.wkb if q is not None else None, step, dt)
    reg.apply_dlss = TRAINED
    return src, out


def run_site(site, a):
    import geopandas as gpd
    import pandas as pd
    from scipy.stats import wilcoxon
    from shapely import wkb as _wkb
    from shapely.ops import unary_union
    import evaluate_regularization as ev
    from run_regularization_benchmark import orientation_error_deg, scene_scores

    d = os.path.join(a.results, site)
    allp = os.path.join(d, "all_methods.gpkg")
    raw = gpd.read_file(allp, layer="Raw input").set_index("src").sort_index()
    gt = gpd.read_file(allp, layer="reference")
    stored = gpd.read_file(allp, layer="DRP-Net").set_index("src").geometry
    matches = pd.read_csv(os.path.join(d, "matches.csv"))
    match = dict(zip(matches.pred_idx.astype(int), matches.gt_idx.astype(int)))
    gtu = unary_union(list(gt.geometry))
    if a.limit:
        raw = raw.iloc[:a.limit]
    todo = [(int(s), g.wkb) for s, g in raw.geometry.items()]
    print(f"[{site}] {len(todo)} outlines, {len(match)} matched, grid {GRID_M[site]} m", flush=True)

    res, t0 = {}, time.perf_counter()
    with Pool(a.workers, initializer=_init, initargs=(a.weights, a.rules, GRID_M[site])) as pool:
        for k, (src, out) in enumerate(pool.imap_unordered(_one, todo, chunksize=4), 1):
            res[src] = out
            if k % 200 == 0 or k == len(todo):
                print(f"[{site}] {k}/{len(todo)}  elapsed {(time.perf_counter() - t0) / 60:.1f} min", flush=True)

    rows, per = [], []
    for v in VARIANTS:
        geoms = {s: (_wkb.loads(o[v][0]) if o[v][0] is not None else None) for s, o in res.items()}
        steps = np.array([o[v][1] if o[v][1] is not None else 0 for o in res.values()])
        for s, q in geoms.items():
            if s not in match:
                continue
            g = gt.geometry.iloc[match[s]]
            m = ev.compute_all_metrics(q, g)
            n_gt = len(np.asarray(g.exterior.coords)) - 1
            per.append(dict(site=site, variant=v, src=s, iou=m["iou"], polis=m["polis_m"],
                            orient=orientation_error_deg(q, g), n_verts=m["n_verts"],
                            n_ratio=m["n_verts"] / n_gt if n_gt else np.nan, step=res[s][v][1]))
        t = pd.DataFrame([p for p in per if p["variant"] == v])
        rows.append(dict(site=site, variant=v, n_outlines=len(geoms), n_matched=len(t),
                         scene_iou=np.nan if a.limit else scene_scores(list(geoms.values()), gtu)["iou"],
                         building_iou=t.iou.median(), polis=t.polis.median(), orient=t.orient.median(),
                         n_ratio=t.n_ratio.median(), median_verts=t.n_verts.median(),
                         share_first_attempt=float((steps == 0).mean()),
                         share_relaxed=float((steps > 0).mean()),
                         share_kept_as_extracted=float((steps == -1).mean()),
                         ms_per_outline=1000 * float(np.mean([o[v][2] for o in res.values()]))))
    if not a.limit:
        # the recomputed full method must be the stored DRP-Net layer of the paper
        ious = []
        for s, o in res.items():
            q = _wkb.loads(o["trained"][0]) if o["trained"][0] is not None else None
            if q is not None and s in stored.index:
                ious.append(q.intersection(stored[s]).area / max(q.union(stored[s]).area, 1e-12))
        print(f"[{site}] recomputed 'trained' against the stored DRP-Net layer: median IoU "
              f"{np.median(ious):.4f}, minimum {np.min(ious):.4f} over {len(ious)} outlines", flush=True)

    P = pd.DataFrame(per)
    paired = []
    w = P.pivot(index="src", columns="variant")
    for other in VARIANTS[1:]:
        for col, better in (("iou", "higher"), ("polis", "lower"), ("orient", "lower")):
            x, y = w[col]["trained"], w[col][other]
            ok = x.notna() & y.notna()
            dlt = (x - y)[ok]
            try:
                p = wilcoxon(dlt[dlt != 0]).pvalue if (dlt != 0).sum() > 5 else np.nan
            except ValueError:
                p = np.nan
            good = (dlt > 0) if better == "higher" else (dlt < 0)
            bad = (dlt < 0) if better == "higher" else (dlt > 0)
            paired.append(dict(site=site, trained_against=other, metric=col, n=int(ok.sum()),
                               mean_difference=float(dlt.mean()), median_difference=float(dlt.median()),
                               share_trained_better=float(good.mean()), share_trained_worse=float(bad.mean()),
                               share_equal=float((dlt == 0).mean()), wilcoxon_p=p))
    P.to_csv(os.path.join(d, "network_ablation_per_polygon.csv"), index=False)
    return pd.DataFrame(rows), pd.DataFrame(paired)


def main():
    import pandas as pd
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="../results")
    ap.add_argument("--weights", default="../results/drpnet_weights.pth")
    ap.add_argument("--rules", default="../results/drpnet_training.json")
    ap.add_argument("--sites", nargs="*", default=list(GRID_M))
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="first N outlines only (test run)")
    ap.add_argument("--tag", default="", help="suffix of the output files")
    a = ap.parse_args()
    pd.set_option("display.width", 250)
    S, Q = [], []
    for site in a.sites:
        s, q = run_site(site, a)
        S.append(s)
        Q.append(q)
        print(s.round(3).to_string(index=False), flush=True)
        print(q.round(4).to_string(index=False), flush=True)
        if not a.limit:
            s.to_csv(os.path.join(a.results, site, "network_ablation.csv"), index=False)
            q.to_csv(os.path.join(a.results, site, "network_ablation_paired.csv"), index=False)
    if not a.limit and len(a.sites) == len(GRID_M):
        pd.concat(S).to_csv(os.path.join(a.results, "network_ablation" + a.tag + ".csv"), index=False)
        pd.concat(Q).to_csv(os.path.join(a.results, "network_ablation_paired" + a.tag + ".csv"), index=False)


if __name__ == "__main__":
    main()
