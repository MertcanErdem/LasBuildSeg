# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
bench_parallel.py
=================
run_regularization_benchmark.py with the outlines of a site split over several processes.
Same methods, same metrics, same output files; only the loop over outlines runs in a pool
(each worker regularises and scores its outlines on one thread).

USAGE (as run_regularization_benchmark.py, plus --workers):
python bench_parallel.py --site england --grid 2.0 --pred ... --gt ... --weights ... --rules ... --out ../results --workers 4
"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings("ignore")
from multiprocessing import Pool
import numpy as np, pandas as pd, geopandas as gpd
from shapely import force_2d, wkb
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import run_regularization_benchmark as rb
import evaluate_regularization as ev
from rescore_mta import Reference, mta as max_tangent_angle_error

G = {}


def load(a):
    pred = rb.explode(gpd.read_file(a.pred)); gt = rb.explode(gpd.read_file(a.gt))
    utm = pred.estimate_utm_crs(); pred, gt = pred.to_crs(utm), gt.to_crs(utm)
    pred["geometry"] = force_2d(pred.geometry.values); gt["geometry"] = force_2d(gt.geometry.values)
    gt["geometry"] = [ev.ensure_valid(g) for g in gt.geometry]; gt = gt[gt.geometry.notna()].reset_index(drop=True)
    pred["geometry"] = [rb.clean_raw(g) for g in pred.geometry]; pred = pred[pred.geometry.notna()].reset_index(drop=True)
    return pred, gt, utm


def init(a):
    import torch; torch.set_num_threads(1)
    pred, gt, utm = load(a)
    drp = rb.DRPNet(a.weights, a.rules); drp.grid = a.grid
    G.update(pred=pred, gt=gt, drp=drp, methods=rb.build_methods(drp),
             match={pi: (gi, m) for pi, gi, m in ev.match_polygons(pred, gt)},
             mta_ref=Reference(gt.geometry), mta_step=0.1 * (a.grid if a.grid else 1.0))


def work(job):
    k, i = job
    name, fn = G["methods"][k]; p = G["pred"].geometry.iloc[i]
    t0 = time.perf_counter()
    try:
        q = fn(p)
    except Exception:
        q = p
    q = ev.ensure_valid(q) if q is not None else None
    dt = (time.perf_counter() - t0) * 1000
    rec = None
    if i in G["match"]:
        gi, mi = G["match"][i]; g = G["gt"].geometry.iloc[gi]
        m = ev.compute_all_metrics(q, g)
        n_gt = len(np.asarray(g.exterior.coords)) - 1
        n_pr = m["n_verts"] if q is not None else 0
        rd = abs(n_pr - n_gt) / (n_pr + n_gt) if n_pr + n_gt else 1.0
        m.update(method=name, pred_idx=i, gt_idx=gi, match_iou=mi, time_ms=dt,
                 orient_err_deg=rb.orientation_error_deg(q, g), gt_verts=n_gt, ciou=m["iou"] * (1 - rd),
                 n_ratio=n_pr / n_gt if n_gt else np.nan,
                 mta_deg=max_tangent_angle_error(q, G["mta_ref"], G["mta_step"]))
        rec = m
    steps = {m: dict(c) for m, c in G["drp"].steps.items()}
    return (wkb.dumps(q) if q is not None else None), dt, rec, steps, dict(G["drp"].failures)


def main():
    ap = argparse.ArgumentParser()
    for k in ("site", "pred", "gt", "weights", "rules"):
        ap.add_argument("--" + k, required=True)
    ap.add_argument("--out", default="results"); ap.add_argument("--grid", type=float, default=None)
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    out = os.path.join(a.out, a.site); os.makedirs(out, exist_ok=True)
    pred, gt, utm = load(a)
    pairs = ev.match_polygons(pred, gt); gt_union = unary_union(list(gt.geometry))
    names = [n for n, _ in rb.build_methods(rb.DRPNet(a.weights, a.rules))]
    print(f"[{a.site}] {len(pred)} extracted, {len(gt)} reference, {len(names)} methods, {a.workers} workers", flush=True)
    records, scene, outputs, steps_by_worker, fails = [], [], {}, {}, {}
    with Pool(a.workers, initializer=init, initargs=(a,)) as pool:
        for k, name in enumerate(names):
            t0 = time.time()
            res = pool.map(work, [(k, i) for i in range(len(pred))], chunksize=8)
            geoms = [wkb.loads(r[0]) if r[0] is not None else None for r in res]
            records += [r[2] for r in res if r[2] is not None]
            for r in res:                    # the counters of each worker only grow: keep the last
                fails = r[4]
            s = rb.scene_scores(geoms, gt_union)
            s.update(method=name, n_polygons=sum(g is not None for g in geoms),
                     total_time_s=sum(r[1] for r in res) / 1000)
            scene.append(s); outputs[name] = geoms
            print(f"  {name:28s} scene IoU {s['iou']:.4f}  ({time.time()-t0:.0f}s wall)", flush=True)
        # safeguard step counts, summed over the workers
        tot = pool.map(_steps, range(a.workers * 4))
    agg = {}
    seen = set()
    for pid, st in tot:
        if pid in seen:
            continue
        seen.add(pid)
        for m, c in st.items():
            for kk, v in c.items():
                agg.setdefault(m, {}); agg[m][str(kk)] = agg[m].get(str(kk), 0) + v
    df = pd.DataFrame(records); df.insert(0, "site", a.site)
    df.to_csv(os.path.join(out, "per_polygon.csv"), index=False)
    sc = pd.DataFrame(scene); sc.insert(0, "site", a.site); sc.to_csv(os.path.join(out, "scene.csv"), index=False)
    for name in ["Raw input", "Douglas-Peucker", "Min. bounding rect.", "Right-angle ortho.", "DRP-Net"]:
        g = gpd.GeoDataFrame({"src": range(len(pred))}, geometry=outputs[name], crs=utm); g = g[g.geometry.notna()]
        g.to_file(os.path.join(out, "polygons.gpkg"), layer=name.replace(" ", "_").replace(".", ""), driver="GPKG")
    gt.to_file(os.path.join(out, "polygons.gpkg"), layer="reference", driver="GPKG")
    allp = os.path.join(out, "all_methods.gpkg")
    if os.path.exists(allp):
        os.remove(allp)
    for name, res in outputs.items():
        g = gpd.GeoDataFrame({"src": range(len(pred))}, geometry=res, crs=utm); g = g[g.geometry.notna()]
        g.to_file(allp, layer=name, driver="GPKG")
    gt.to_file(allp, layer="reference", driver="GPKG")
    pd.DataFrame(pairs, columns=["pred_idx", "gt_idx", "match_iou"]).to_csv(os.path.join(out, "matches.csv"), index=False)
    info = {"site": a.site, "n_extracted": len(pred), "n_reference": len(gt), "n_matched": len(pairs),
            "utm_epsg": utm.to_epsg(), "workers": a.workers, "safeguard_steps": agg}
    json.dump(info, open(os.path.join(out, "info.json"), "w"), indent=1)
    print(json.dumps(info), flush=True)


def _steps(_):
    time.sleep(0.2)
    return os.getpid(), {m: dict(c) for m, c in G["drp"].steps.items()}


if __name__ == "__main__":
    main()
