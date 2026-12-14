# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
run_evo_sites.py
================
Applies the EVO-build re-implementation (evo_build.py; Song and Han, 2026) to
the same extracted outlines as every other regulariser of the benchmark (layer
"Raw input" of all_methods.gpkg written by run_regularization_benchmark.py)
and scores it in the same way, appending the method to per_polygon.csv,
scene.csv and all_methods.gpkg of the site.

USAGE
    python run_evo_sites.py --site hicksdome --grid 0.3048 --config ../results/evo_proxy_tuning.json
"""
import argparse, json, os, sys, time
from multiprocessing import Pool
import numpy as np
import pandas as pd
import geopandas as gpd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
NAME = "EVO-build (Song and Han)"
CFG = None


def _init(cfg, grid):
    global CFG
    import torch
    torch.set_num_threads(1)
    CFG = (cfg, grid)


def _one(item):
    from evo_build import EvoBuild
    import evaluate_regularization as ev
    src, geom = item
    cfg, grid = CFG
    t = time.perf_counter()
    try:
        q = EvoBuild(grid=grid, **cfg).run(geom)
        q = ev.ensure_valid(q) if q is not None else None
    except Exception:
        q = geom
    return src, q, (time.perf_counter() - t) * 1000


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--grid", type=float, required=True)
    ap.add_argument("--config", required=True, help="evo_proxy_tuning.json (best first)")
    ap.add_argument("--results", default="../results")
    ap.add_argument("--workers", type=int, default=8)
    a = ap.parse_args()
    import evaluate_regularization as ev
    from run_regularization_benchmark import orientation_error_deg, scene_scores
    from rescore_mta import Reference, mta
    from shapely.ops import unary_union

    best = json.load(open(a.config))[0]
    cfg = {k: best[k] for k in ("init", "norm", "gamma", "px") if best.get(k) is not None}
    d = os.path.join(a.results, a.site)
    allp = os.path.join(d, "all_methods.gpkg")
    raw = gpd.read_file(allp, layer="Raw input").set_index("src").sort_index()
    gt = gpd.read_file(allp, layer="reference")
    matches = pd.read_csv(os.path.join(d, "matches.csv"))
    # optional random sample of the site's polygons (evo_sample.json: {"seed", "src": [...]}),
    # used at the City of London, where the full run would need about 2 CPU-days
    sp = os.path.join(d, "evo_sample.json")
    sample = json.load(open(sp)) if os.path.exists(sp) else None
    if sample:
        raw = raw.loc[sorted(sample["src"])]
        matches = matches[matches.iloc[:, 0].isin(raw.index)]
        print(f"[{a.site}] random sample of {len(raw)} polygons (seed {sample['seed']})", flush=True)

    # checkpoint: one JSON line per finished polygon, so an interrupted run resumes
    from shapely import wkt
    ck = os.path.join(d, "evo_build_checkpoint.jsonl")
    res, ms = {}, {}
    if os.path.exists(ck):
        for line in open(ck):
            r = json.loads(line)
            res[r["src"]] = wkt.loads(r["wkt"]) if r["wkt"] else None
            ms[r["src"]] = r["ms"]
    todo = [(s, g) for s, g in zip(raw.index, raw.geometry) if int(s) not in res]
    print(f"[{a.site}] {len(res)} cached, {len(todo)} to do", flush=True)
    t0 = time.time()
    with Pool(a.workers, initializer=_init, initargs=(cfg, a.grid), maxtasksperchild=50) as pool, \
            open(ck, "a") as f:
        for k, (s, q, t) in enumerate(pool.imap_unordered(_one, todo), 1):
            res[int(s)], ms[int(s)] = q, t
            f.write(json.dumps(dict(src=int(s), wkt=q.wkt if q is not None else None, ms=t)) + "\n")
            f.flush()
            if k % 10 == 0 or k == len(todo):
                el = time.time() - t0
                print(f"[{a.site}] {k}/{len(todo)}  {el:.0f}s elapsed, "
                      f"~{el / k * (len(todo) - k) / 60:.0f} min left", flush=True)
    res = {s: res[int(s)] for s in raw.index}
    ms = {s: ms[int(s)] for s in raw.index}
    print(f"[{a.site}] {len(res)} polygons in {time.time() - t0:.0f}s with {a.workers} workers; "
          f"median {np.median(list(ms.values())):.0f} ms per polygon on one core")

    ref = Reference(gt.geometry)
    rows = []
    for pi, gi, mi in matches.itertuples(index=False):
        q, g = res.get(pi), gt.geometry.iloc[gi]
        m = ev.compute_all_metrics(q, g)
        n_gt = len(np.asarray(g.exterior.coords)) - 1
        n_pr = m["n_verts"] if q is not None else 0
        rd = abs(n_pr - n_gt) / (n_pr + n_gt) if n_pr + n_gt else 1.0
        m.update(method=NAME, pred_idx=pi, gt_idx=gi, match_iou=mi, time_ms=ms.get(pi),
                 orient_err_deg=orientation_error_deg(q, g), gt_verts=n_gt,
                 ciou=m["iou"] * (1 - rd), n_ratio=n_pr / n_gt if n_gt else np.nan,
                 mta_deg=mta(q, ref, 0.1 * a.grid))
        rows.append(m)
    pp = pd.read_csv(os.path.join(d, "per_polygon.csv"))
    pp = pp[pp.method != NAME]
    new = pd.DataFrame(rows); new.insert(0, "site", a.site)
    pd.concat([pp, new], ignore_index=True).to_csv(os.path.join(d, "per_polygon.csv"), index=False)

    s = scene_scores(list(res.values()), unary_union(list(gt.geometry)))
    if sample:      # a sample covers part of the scene only: no scene scores
        s = {k: np.nan for k in s}
    s.update(method=NAME, sampled=len(res) if sample else np.nan, n_polygons=sum(v is not None for v in res.values()),
             total_time_s=sum(ms.values()) / 1000)
    sc = pd.read_csv(os.path.join(d, "scene.csv"))
    sc = sc[sc.method != NAME]
    s = pd.DataFrame([s]); s.insert(0, "site", a.site)
    pd.concat([sc, s], ignore_index=True).to_csv(os.path.join(d, "scene.csv"), index=False)

    g = gpd.GeoDataFrame({"src": list(res.keys())}, geometry=list(res.values()), crs=raw.crs)
    g[g.geometry.notna()].to_file(allp, layer=NAME, driver="GPKG")
    json.dump(dict(config=cfg, grid=a.grid, seconds=time.time() - t0, workers=a.workers,
                   sample=sample,
                   median_ms_per_polygon=float(np.median(list(ms.values())))),
              open(os.path.join(d, "evo_build_run.json"), "w"), indent=1)
    print(new[["iou", "polis_m", "orient_err_deg", "n_ratio"]].median().round(3).to_dict(),
          "scene IoU", round(float(s["iou"].iloc[0]), 3))


if __name__ == "__main__":
    main()
