# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
tune_regulariser_proxy.py
=========================
Selects the optimisation and snapping settings of DRP-Net on an
OpenStreetMap-only proxy task, so that no LiDAR test site is used for tuning.

Proxy: the 300 OSM validation polygons of train_drpnet.py (cache indices
1500-1799, Kuala Lumpur) are projected to local metres, rotated by a random
angle so that walls are oblique to the grid, rasterised at 1 m and traced
back to polygons with rasterio, exactly as LasBuildSeg traces its masks. The
task is to recover the original OSM outline from the staircase.

USAGE
-----
# 1. (environment with NumPy 2, which can read the cache)
python tune_regulariser_proxy.py export --cache osm_data_cache.pkl --out ../results
# 2. (environment with geopandas / rasterio / torch)
python tune_regulariser_proxy.py tune --out ../results \
       --weights ../results/drpnet_weights.pth --rules ../results/drpnet_training.json
"""
import argparse, itertools, json, os, sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FIRST, COUNT, GRID, MIN_AREA = 1500, 300, 1.0, 50.0

GRID_SEARCH = {
    "fid_scale":      [1.0, 4.0, 16.0, 64.0],
    "opt_iterations": [50, 150],
    "axis_weight":    [0.0, 25.0],
    "merge_frac":     [0.15, 0.05],
}


def export(a):
    import pickle
    with open(a.cache, "rb") as f:
        c = pickle.load(f)
    polys = [np.asarray(p, dtype=float).tolist() for p in c[FIRST:FIRST + COUNT]]
    with open(os.path.join(a.out, "proxy_osm_lonlat.json"), "w") as f:
        json.dump(polys, f)
    print(f"exported {len(polys)} polygons")


def add_edge_noise(m, rng, p=0.3):
    """LiDAR-like boundary noise: flip each cell of the one-cell band on either
    side of the outline with probability p, then keep the largest patch."""
    from scipy import ndimage
    band = ndimage.binary_dilation(m) ^ ndimage.binary_erosion(m)
    flip = band & (rng.random(m.shape) < p)
    m = (m.astype(bool) ^ flip)
    lab, k = ndimage.label(m)
    if k > 1:
        m = lab == (1 + np.argmax(ndimage.sum(m, lab, range(1, k + 1))))
    return m.astype("uint8")


def build_proxy(polys, seed=0, noise=0.0):
    from shapely.geometry import Polygon, shape
    from shapely import affinity
    import rasterio.features
    from rasterio.transform import from_origin
    import evaluate_regularization as ev
    rng = np.random.default_rng(seed)
    pairs = []
    for p in polys:
        p = np.asarray(p)
        lon0, lat0 = p.mean(0)
        xy = np.c_[(p[:, 0] - lon0) * 111320.0 * np.cos(np.radians(lat0)),
                   (p[:, 1] - lat0) * 110540.0]
        ref = ev.ensure_valid(Polygon(xy))
        if ref is None or ref.area < MIN_AREA:
            continue
        ref = affinity.rotate(ref, rng.uniform(0, 90), origin="centroid")
        ref = affinity.translate(ref, *rng.uniform(0, GRID, 2))
        x0, y0, x1, y1 = ref.bounds
        W, H = int(np.ceil((x1 - x0) / GRID)) + 4, int(np.ceil((y1 - y0) / GRID)) + 4
        tr = from_origin(np.floor(x0) - 2, np.ceil(y1) + 2, GRID, GRID)
        m = rasterio.features.rasterize([(ref, 1)], out_shape=(H, W), transform=tr,
                                        fill=0, dtype="uint8")
        if noise > 0:
            m = add_edge_noise(m, rng, noise)
        shp = [shape(s) for s, v in rasterio.features.shapes(m, transform=tr) if v == 1]
        if not shp:
            continue
        raw = ev.ensure_valid(max(shp, key=lambda s: s.area).simplify(1e-6))
        if raw is not None and raw.area >= MIN_AREA:
            pairs.append((raw, ref))
    return pairs


def score(pairs, fn):
    import evaluate_regularization as ev
    from run_regularization_benchmark import orientation_error_deg
    rows = []
    for raw, ref in pairs:
        q = fn(raw)
        m = ev.compute_all_metrics(q, ref)
        m["orient"] = orientation_error_deg(q, ref)
        rows.append(m)
    keys = ["iou", "polis_m", "hd_m", "orient", "n_verts"]
    return {k: float(np.nanmedian([r[k] for r in rows])) for k in keys}


def _run_cfg(args):
    cfg, weights, rules, pairs = args
    import torch
    torch.set_num_threads(1)
    from run_regularization_benchmark import DRPNet
    drp = DRPNet(weights, rules)
    for k, v in cfg.items():
        setattr(drp.reg, k, v)
    out = score(pairs, lambda p: drp.run(p, "full"))
    out.update(cfg)
    out["fallbacks"] = drp.failures["full"]
    return out


def tune(a):
    from multiprocessing import Pool
    with open(os.path.join(a.out, "proxy_osm_lonlat.json")) as f:
        polys = json.load(f)
    pairs = build_proxy(polys)
    print(f"proxy pairs: {len(pairs)}")
    raw = score(pairs, lambda p: p)
    raw["config"] = "raw staircase"
    cfgs = [dict(zip(GRID_SEARCH, v)) for v in itertools.product(*GRID_SEARCH.values())]
    with Pool(a.workers) as pool:
        res = pool.map(_run_cfg, [(c, a.weights, a.rules, pairs) for c in cfgs])
    # selection rule: smallest median PoLiS (boundary distance to the true outline)
    res.sort(key=lambda r: r["polis_m"])
    original = next(r for r in res if r["fid_scale"] == 1.0 and r["opt_iterations"] == 150
                    and r["axis_weight"] == 25.0 and r["merge_frac"] == 0.15)
    out = {"n_pairs": len(pairs), "raw": raw, "original_settings": original,
           "selected": res[0], "all": res}
    with open(os.path.join(a.out, "proxy_tuning.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("raw     ", {k: round(v, 3) for k, v in raw.items() if k != "config"})
    print("original", {k: round(v, 3) for k, v in original.items()})
    for r in res[:8]:
        print("        ", {k: round(v, 3) for k, v in r.items()})


VARIANTS = {
    "original settings": {"consolidate_corners": False, "fidelity_cells": None,
                          "orientation": "edges", "judge_kept_part": False},
    "corner consolidation": {"fidelity_cells": None, "orientation": "edges",
                             "judge_kept_part": False},
    "safeguard, before fixes": {"orientation": "edges", "judge_kept_part": False},
    "safeguard, with fixes": {},
}


def compare(a):
    """Original settings vs. corner consolidation on clean and noisy proxies."""
    from multiprocessing import Pool
    with open(os.path.join(a.out, "proxy_osm_lonlat.json")) as f:
        polys = json.load(f)
    out = {}
    for noise in (0.0, 0.3):
        pairs = build_proxy(polys, noise=noise)
        key = f"noise_{noise}"
        out[key] = {"n_pairs": len(pairs), "raw": score(pairs, lambda p: p)}
        with Pool(min(a.workers, len(VARIANTS))) as pool:
            res = pool.map(_run_cfg, [(c, a.weights, a.rules, pairs)
                                      for c in VARIANTS.values()])
        for name, r in zip(VARIANTS, res):
            out[key][name] = r
        for k, v in out[key].items():
            print(key, k, v if k == "n_pairs" else
                  {m: round(x, 3) for m, x in v.items()
                   if isinstance(x, (int, float)) and not isinstance(x, bool)})
    with open(os.path.join(a.out, "proxy_compare.json"), "w") as f:
        json.dump(out, f, indent=1)


GRID_SEARCH_NOISY = {
    "learned_eps":    [0.005, 0.01, 0.02, 0.03, 0.04],
    "merge_frac":     [0.02, 0.05, 0.15],
    "fid_scale":      [1.0, 4.0],
    "axis_weight":    [0.0, 25.0],
}


def tune_noisy(a):
    """Second search, on the noisy proxy, with corner consolidation enabled.
    Selection rule fixed in advance: smallest median PoLiS."""
    from multiprocessing import Pool
    with open(os.path.join(a.out, "proxy_osm_lonlat.json")) as f:
        polys = json.load(f)
    pairs = build_proxy(polys, noise=0.3)
    raw = score(pairs, lambda p: p)
    cfgs = [dict(zip(GRID_SEARCH_NOISY, v), consolidate_corners=True)
            for v in itertools.product(*GRID_SEARCH_NOISY.values())]
    with Pool(a.workers) as pool:
        res = pool.map(_run_cfg, [(c, a.weights, a.rules, pairs) for c in cfgs])
    res.sort(key=lambda r: r["polis_m"])
    current = next(r for r in res if r["learned_eps"] == 0.01 and r["merge_frac"] == 0.15
                   and r["fid_scale"] == 1.0 and r["axis_weight"] == 25.0)
    out = {"n_pairs": len(pairs), "raw": raw, "current_settings": current,
           "selected": res[0], "all": res}
    with open(os.path.join(a.out, "proxy_tuning_noisy.json"), "w") as f:
        json.dump(out, f, indent=1)
    print("raw     ", {k: round(v, 3) for k, v in raw.items()})
    print("current ", {k: round(v, 3) for k, v in current.items() if not isinstance(v, bool)})
    for r in res[:8]:
        print("        ", {k: round(v, 3) for k, v in r.items() if not isinstance(v, bool)})


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["export", "tune", "compare", "tune_noisy"])
    ap.add_argument("--cache")
    ap.add_argument("--out", default="../results")
    ap.add_argument("--weights")
    ap.add_argument("--rules")
    ap.add_argument("--workers", type=int, default=6)
    a = ap.parse_args()
    {"export": export, "tune": tune, "compare": compare,
     "tune_noisy": tune_noisy}[a.mode](a)
