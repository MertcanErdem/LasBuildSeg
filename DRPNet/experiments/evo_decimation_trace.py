# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
evo_decimation_trace.py
=======================
Sensitivity of the EVO-build re-implementation (evo_build.py) to the one setting of
its vertex decimation that Song and Han (2026) do not specify: how the energy change
dE_i of a vertex removal is normalised before it is compared with the threshold 1.5
("relative to the normalized total energy").

The decimation is greedy: the vertex with the smallest dE_i is removed, then the next,
until the normalised dE_i exceeds the threshold. The order of the removals does not
depend on the normalisation or on the threshold; only the stopping point does. This
script therefore runs the removal sequence of every polygon once, down to the floor of
`min_vertices`, and stores it ("trace"). Any stopping rule is then scored from the
stored sequence without repeating the optimisation ("score"): the polygon at the
stopping point is re-optimised and scored exactly as in run_evo_sites.py.

Stopping rules (dE / scale > threshold stops the removal):
    perimeter   scale = perimeter of the input outline in pixels (setting of the paper runs)
    mean        scale = current energy per vertex, E / n
    total       scale = current total energy E
    absolute    scale = 1
    count       stop at a fixed number of vertices (not a rule of the paper; shows the
                whole trade-off)

The distance from the sample points to the input boundary is computed here in blocks
(nearest segment found without a computation graph, distance to that segment with one),
which gives the same energy and gradient as evo_build.py but keeps the memory of a
worker small for outlines with thousands of vertices.

USAGE
    python evo_decimation_trace.py trace --site hicksdome --grid 0.3048 --workers 2
    python evo_decimation_trace.py score --site hicksdome --grid 0.3048 --workers 2
    # a random sample of a large site, and the short list of stopping rules
    python evo_decimation_trace.py trace --site purdue --grid 0.9144 --sample 100 --max-stored-s 3600
    python evo_decimation_trace.py score --site purdue --grid 0.9144 --rules reduced
"""
import argparse
import json
import os
import pickle


class _CompatUnpickler(pickle.Unpickler):
    """reads traces pickled under NumPy 2 (module numpy._core) also under NumPy 1"""
    def find_class(self, module, name):
        if module.startswith("numpy._core"):
            try:
                return super().find_class(module, name)
            except ModuleNotFoundError:
                module = module.replace("numpy._core", "numpy.core")
        return super().find_class(module, name)


def _load(path):
    with open(path, "rb") as f:
        return _CompatUnpickler(f).load()
import sys
import time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
NAME = "EVO-build (Song and Han)"
NORMS = ("perimeter", "mean", "total", "absolute")
THRESHOLDS = sorted(set([1.5] + [float(f"{v:.3g}") for v in np.logspace(-5, 3, 33)]))
COUNTS = (4, 5, 6, 7, 8, 10, 12, 16, 20, 30, 50)
# short list: the four readings at the published threshold, and fixed vertex counts from
# the floor to no decimation at all
COUNTS_REDUCED = COUNTS + (75, 100, 150, 200, 10 ** 9)
MIN_FREE_GB = 0.6           # a worker waits while less physical memory than this is free
CHUNK = 1_500_000           # sample-segment pairs per block of the distance computation


def _evo(grid, cfg):
    """EvoBuild with the block-wise distance (same values, bounded memory)."""
    import torch
    from evo_build import EvoBuild

    class MemSafeEvo(EvoBuild):
        def _dist(self, s):
            with torch.no_grad():
                idx = torch.empty(len(s), dtype=torch.long)
                step = max(1, CHUNK // max(1, len(self.sa)))
                for a in range(0, len(s), step):
                    c = s[a:a + step]
                    t = (((c[:, None, :] - self.sa[None]) * self.sd[None]).sum(2) / self.sl2[None]).clamp(0, 1)
                    q = self.sa[None] + t[..., None] * self.sd[None]
                    idx[a:a + step] = ((c[:, None, :] - q) ** 2).sum(2).argmin(1)
            sa, sd, sl2 = self.sa[idx], self.sd[idx], self.sl2[idx]
            t = (((s - sa) * sd).sum(1) / sl2).clamp(0, 1)
            q = sa + t[:, None] * sd
            return ((s - q) ** 2).sum(1).clamp_min(1e-18).sqrt()

    return MemSafeEvo(grid=grid, **cfg)


def _free_gb():
    try:
        import psutil
        return psutil.virtual_memory().available / 2 ** 30
    except Exception:
        return 99.0


def _wait_for_memory(limit=MIN_FREE_GB, patience=900):
    """Do not start a polygon while the machine is short of memory."""
    t = time.time()
    while _free_gb() < limit and time.time() - t < patience:
        time.sleep(5)


def _config(results):
    best = json.load(open(os.path.join(results, "evo_proxy_tuning.json")))[0]
    return {k: best[k] for k in ("init", "norm", "gamma", "px") if best.get(k) is not None}


def _prepare(e, geom):
    """Input polygon and initial vertices (pixel units), exactly as EvoBuild.run."""
    from shapely.geometry.polygon import orient
    poly = geom
    if poly.geom_type != "Polygon":
        poly = max(poly.geoms, key=lambda g: g.area)
    if e.init == "ms":
        q = e._ms_contour(poly)
        poly = q if q is not None else poly
    return poly, e._setup(orient(poly, 1.0).exterior)


# ----------------------------------------------------------------------- trace
def _trace_one(item):
    import torch
    torch.set_num_threads(1)
    src, wkb, cfg, grid, out = item
    path = os.path.join(out, f"{src}.pkl")
    if os.path.exists(path):
        return src, 0.0, 0
    _wait_for_memory()
    from shapely import wkb as _wkb
    e = _evo(grid, cfg)
    t = time.perf_counter()
    poly, p = _prepare(e, _wkb.loads(wkb))
    rec = dict(src=int(src), perim=float(e.perim), steps=[], states=[], n0=len(p))
    if len(p) >= e.min_vertices:
        x0 = p.copy()
        p, E = e._optimise(p, x0)                                   # optimise
        cost = [e._removal_cost(p, x0, i, E) for i in range(len(p))]
        while len(p) > e.min_vertices:                              # prune to the floor
            i = int(np.argmin([c[0] for c in cost]))
            rec["steps"].append((len(p), float(cost[i][0]), float(E)))
            rec["states"].append(p.copy())
            dE, q = e._removal_cost(p, x0, i, E)
            p, x0 = q, np.delete(x0, i, 0)
            E = e._E(p)
            del cost[i]
            n = len(p)
            for j in {(i - 1) % n, i % n}:
                cost[j] = e._removal_cost(p, x0, j, E)
        rec["steps"].append((len(p), float("inf"), float(E)))       # floor: always stop
        rec["states"].append(p.copy())
    rec["seconds"] = time.perf_counter() - t
    with open(path + ".tmp", "wb") as f:
        pickle.dump(rec, f)
    os.replace(path + ".tmp", path)
    return src, rec["seconds"], rec["n0"]


def trace(a):
    import geopandas as gpd
    d = os.path.join(a.results, a.site)
    out = os.path.join(d, "evo_trace")
    os.makedirs(out, exist_ok=True)
    cfg = _config(a.results)
    raw = gpd.read_file(os.path.join(d, "all_methods.gpkg"), layer="Raw input").set_index("src").sort_index()
    if a.limit:
        raw = raw.iloc[np.argsort([len(g.exterior.coords) for g in raw.geometry])[:a.limit]]
    sp = os.path.join(out, "sample.json")
    if os.path.exists(sp):                      # a sample drawn earlier is kept
        raw = raw.loc[json.load(open(sp))["src"]]
    elif a.sample:
        cand = list(raw.index)
        es = os.path.join(d, "evo_sample.json")  # sites already run on a sample: stay inside it
        if os.path.exists(es):
            keep = set(json.load(open(es))["src"])
            cand = [s for s in cand if s in keep]
        n_all, dropped = len(cand), 0
        ck = os.path.join(d, "evo_build_checkpoint.jsonl")
        if a.max_stored_s and os.path.exists(ck):
            ms = {}
            for line in open(ck):
                if line.strip():
                    r = json.loads(line)
                    ms[r["src"]] = r["ms"]
            slow = {s for s in cand if ms.get(int(s), 0) > a.max_stored_s * 1000}
            cand, dropped = [s for s in cand if s not in slow], len(slow)
        rng = np.random.default_rng(a.seed)
        pick = sorted(int(cand[i]) for i in rng.permutation(len(cand))[:a.sample])
        json.dump(dict(seed=a.seed, n_candidates=n_all, excluded_slower_than_s=a.max_stored_s,
                       n_excluded=dropped, src=pick), open(sp, "w"))
        raw = raw.loc[pick]
        print(f"[{a.site}] random sample of {len(pick)} of {n_all} polygons (seed {a.seed}); "
              f"{dropped} excluded because their stored run took more than {a.max_stored_s} s", flush=True)
    todo = [(int(s), g.wkb, cfg, a.grid, out) for s, g in zip(raw.index, raw.geometry)
            if not os.path.exists(os.path.join(out, f"{int(s)}.pkl"))]
    # largest outlines first, so that the remaining time only falls
    todo.sort(key=lambda it: -len(it[1]))
    if a.reverse:               # a second instance can work from the small end
        todo.reverse()
    print(f"[{a.site}] config {cfg}; {len(raw) - len(todo)} cached, {len(todo)} to do, "
          f"{a.workers} workers, {_free_gb():.1f} GB free", flush=True)
    t0 = time.time()
    with Pool(a.workers, maxtasksperchild=20) as pool:
        for k, (s, sec, n0) in enumerate(pool.imap_unordered(_trace_one, todo), 1):
            el = time.time() - t0
            print(f"[{a.site}] {k}/{len(todo)}  src {s}  {n0} vertices  {sec:.0f} s  "
                  f"elapsed {el / 60:.1f} min  free {_free_gb():.1f} GB", flush=True)
    print(f"[{a.site}] done in {(time.time() - t0) / 60:.1f} min", flush=True)


# ----------------------------------------------------------------------- score
def stop_index(steps, perim, norm, t):
    for k, (n, dE, E) in enumerate(steps):
        if norm == "count":
            if n <= t:
                return k
            continue
        sc = {"perimeter": perim, "mean": max(E / n, 1e-9), "total": max(E, 1e-9), "absolute": 1.0}[norm]
        if dE / sc > t:
            return k
    return len(steps) - 1


def _final_one(item):
    """Re-optimised output polygons of one building at the requested stopping points."""
    import torch
    torch.set_num_threads(1)
    from shapely import wkb as _wkb
    from shapely.geometry import Polygon
    import evaluate_regularization as ev
    src, wkb, cfg, grid, path, ks = item
    _wait_for_memory()
    geom = _wkb.loads(wkb)
    rec = _load(path)
    e = _evo(grid, cfg)
    poly, p0 = _prepare(e, geom)
    out = {}
    for k in ks:
        try:
            if not rec["states"]:
                q = poly
            else:
                p = rec["states"][k]
                p, _ = e._optimise(p, p.copy())                     # re-optimise
                q = Polygon(p * e.px + e.c0)
                if not q.is_valid:
                    q = q.buffer(0)
                    if q.geom_type != "Polygon":
                        q = max(q.geoms, key=lambda g: g.area) if not q.is_empty else poly
            q = ev.ensure_valid(q)
        except Exception:
            q = geom
        out[k] = q.wkb if q is not None else None
    return src, out


def dominant_angle(coords):
    e = np.roll(coords, -1, 0) - coords
    L = np.linalg.norm(e, axis=1)
    ok = L > 1e-9
    if not ok.any():
        return 0.0
    a = np.arctan2(e[ok, 1], e[ok, 0])
    return np.arctan2(np.sum(L[ok] * np.sin(4 * a)), np.sum(L[ok] * np.cos(4 * a))) / 4.0


def orientation_error_deg(pred, gt):
    """As in run_regularization_benchmark.py."""
    if pred is None or gt is None:
        return np.nan
    g = np.asarray(gt.exterior.coords)[:-1]
    p = np.asarray(pred.exterior.coords)[:-1]
    if len(p) < 3 or len(g) < 3:
        return np.nan
    th = dominant_angle(g)
    e = np.roll(p, -1, 0) - p
    L = np.linalg.norm(e, axis=1)
    ok = L > 1e-9
    d = np.degrees(np.arctan2(e[ok, 1], e[ok, 0]) - th) % 90.0
    d = np.minimum(d, 90.0 - d)
    return float(np.sum(L[ok] * d) / np.sum(L[ok]))


def scene_iou(polys, gt_union):
    from shapely.ops import unary_union
    polys = [p for p in polys if p is not None and not p.is_empty]
    if not polys:
        return 0.0
    A = unary_union(polys)
    return A.intersection(gt_union).area / A.union(gt_union).area


def score(a):
    import geopandas as gpd
    import pandas as pd
    from shapely import wkb as _wkb
    from shapely.ops import unary_union
    import evaluate_regularization as ev

    d = os.path.join(a.results, a.site)
    out = os.path.join(d, "evo_trace")
    cfg = _config(a.results)
    allp = os.path.join(d, "all_methods.gpkg")
    raw = gpd.read_file(allp, layer="Raw input").set_index("src").sort_index()
    gt = gpd.read_file(allp, layer="reference")
    stored = gpd.read_file(allp, layer=NAME).set_index("src").geometry
    matches = pd.read_csv(os.path.join(d, "matches.csv"))
    gtu = unary_union(list(gt.geometry))
    recs = {}
    for s in raw.index:
        p = os.path.join(out, f"{int(s)}.pkl")
        if os.path.exists(p):
            recs[int(s)] = _load(p)
    missing = [int(s) for s in raw.index if int(s) not in recs]
    if missing:
        print(f"[{a.site}] {len(missing)} polygons have no trace yet: {missing[:10]} ...")
        raw = raw.loc[sorted(recs)]
        matches = matches[matches.iloc[:, 0].isin(raw.index)]
    print(f"[{a.site}] {len(recs)} traces; removal sequences took "
          f"{sum(r['seconds'] for r in recs.values()) / 3600:.2f} CPU-h", flush=True)

    if a.rules == "full":
        rules = [(n, t) for n in NORMS for t in THRESHOLDS] + [("count", c) for c in COUNTS]
    else:
        rules = [(n, 1.5) for n in NORMS] + [("count", c) for c in COUNTS_REDUCED]
    sampled = len(missing) > 0          # part of the scene only: no scene IoU
    ks = {s: {} for s in recs}
    for s, r in recs.items():
        for rule in rules:
            ks[s][rule] = stop_index(r["steps"], r["perim"], *rule) if r["steps"] else 0
    todo = [(s, raw.geometry[s].wkb, cfg, a.grid, os.path.join(out, f"{s}.pkl"), sorted(set(ks[s].values())))
            for s in recs]
    print(f"[{a.site}] re-optimising {sum(len(t[5]) for t in todo)} stopping points", flush=True)
    fin = {}
    with Pool(a.workers, maxtasksperchild=20) as pool:
        for s, o in pool.imap_unordered(_final_one, todo):
            fin[s] = {k: (_wkb.loads(w) if w is not None else None) for k, w in o.items()}

    def metrics(res):
        rows = []
        for pi, gi, mi in matches.itertuples(index=False):
            q, g = res.get(pi), gt.geometry.iloc[gi]
            if q is None:
                continue
            m = ev.compute_all_metrics(q, g)
            n_gt = len(np.asarray(g.exterior.coords)) - 1
            rows.append(dict(iou=m["iou"], polis=m["polis_m"], orient=orientation_error_deg(q, g),
                             n_ratio=m["n_verts"] / n_gt, nv=m["n_verts"]))
        t = pd.DataFrame(rows)
        return dict(scene_iou=np.nan if sampled else scene_iou(list(res.values()), gtu), polis=t.polis.median(),
                    orient=t.orient.median(), n_ratio=t.n_ratio.median(), poly_iou=t.iou.median(),
                    mean_verts=t.nv.mean(), median_verts=t.nv.median(),
                    share_at_floor=float((t.nv <= 4).mean()), n=len(t),
                    empty=sum(v is None for v in res.values()))

    table = []
    for rule in rules:
        res = {s: fin[s][ks[s][rule]] for s in recs}
        table.append(dict(norm=rule[0], threshold=rule[1], **metrics(res)))
    # upper bound: for each building the stopping point with the highest IoU with its reference
    best = {}
    gi_of = dict(zip(matches.iloc[:, 0], matches.iloc[:, 1]))
    for s in recs:
        if s in gi_of:
            g = gt.geometry.iloc[gi_of[s]]
            best[s] = max((q for q in fin[s].values() if q is not None),
                          key=lambda q: ev.iou(q, g), default=None)
        else:
            best[s] = fin[s][ks[s][("perimeter", 1.5)]]
    table.append(dict(norm="oracle (best stop per building)", threshold=np.nan, **metrics(best)))
    # reference rows scored by the same code
    for lay in ("Raw input", "DRP-Net", NAME):
        g = gpd.read_file(allp, layer=lay).set_index("src").geometry
        table.append(dict(norm=f"stored: {lay}", threshold=np.nan,
                          **metrics({s: (g[s] if s in g.index else None) for s in recs})))
    df = pd.DataFrame(table)
    df.insert(0, "site", a.site)
    path = os.path.join(d, "evo_decimation_sensitivity.csv")
    df.to_csv(path, index=False)
    pd.set_option("display.width", 220)
    show = ["norm", "threshold", "scene_iou", "poly_iou", "polis", "orient", "n_ratio", "mean_verts",
            "median_verts", "share_at_floor", "n", "empty"]
    print(df[df.threshold.eq(1.5) | df.threshold.isna() | df.norm.eq("count")][show].round(3).to_string(index=False))
    # agreement of the recomputed paper setting with the stored outputs
    same = [ev.iou(fin[s][ks[s][("perimeter", 1.5)]], stored[s]) for s in recs
            if s in stored.index and fin[s][ks[s][("perimeter", 1.5)]] is not None]
    print(f"recomputed paper setting against the stored outputs: median IoU {np.median(same):.4f}, "
          f"minimum {np.min(same):.4f} over {len(same)} polygons")
    print("wrote", path)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["trace", "score"])
    ap.add_argument("--site", required=True)
    ap.add_argument("--grid", type=float, required=True)
    ap.add_argument("--results", default="../results")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--limit", type=int, default=0, help="trace only the N smallest outlines (test)")
    ap.add_argument("--reverse", action="store_true", help="trace the smallest outlines first")
    ap.add_argument("--sample", type=int, default=0, help="trace a random sample of N outlines")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--max-stored-s", type=float, default=0,
                    help="leave out outlines whose stored EVO-build run took longer than this")
    ap.add_argument("--rules", choices=["full", "reduced"], default="full")
    a = ap.parse_args()
    trace(a) if a.mode == "trace" else score(a)
