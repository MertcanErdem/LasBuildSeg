# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
tune_evo_proxy.py
=================
Fixes the settings of the EVO-build re-implementation (evo_build.py) that
Song and Han (2026) do not report, on the OpenStreetMap proxy task used for
DRP-Net (tune_regulariser_proxy.py, noisy variant), never on the test sites:
the initialisation (polygon traced from the mask, as GDAL, or marching-squares
contour, MS), the normalisation of the vertex-removal threshold, and the
curvature sensitivity gamma. The criterion is the median IoU with the true
outline, as for DRP-Net.

USAGE
    python tune_evo_proxy.py --out ../results --n 40 --workers 8
"""
import argparse, itertools, json, os, sys, time
from multiprocessing import Pool
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

GRID = {"init": ["gdal", "ms"], "norm": ["perimeter", "mean"], "gamma": [1.0, 3.0]}
# second stage: the paper's pixel values read as ground lengths of its 0.3 m imagery
# (tau_b = 0.75 m, delta = 0.9 m) instead of as site grid cells; gamma = 3 was better
# for both initialisations in the first stage
GRID_PX = {"init": ["gdal", "ms"], "norm": ["perimeter", "mean"], "gamma": [3.0], "px": [0.3]}


def _run(args):
    cfg, n = args
    import torch
    torch.set_num_threads(1)
    from tune_regulariser_proxy import build_proxy, score
    from evo_build import EvoBuild
    polys = json.load(open(os.path.join(OUT, "proxy_osm_lonlat.json")))
    pairs = build_proxy(polys, seed=0, noise=0.3)[:n]
    e = EvoBuild(grid=1.0, **cfg)
    t = time.time()
    res = score(pairs, e.run)
    res.update(cfg, s_per_poly=(time.time() - t) / len(pairs), n=len(pairs))
    print(json.dumps(res), flush=True)
    return res


def main():
    global OUT
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../results")
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--stage", type=int, default=1)
    a = ap.parse_args()
    OUT = a.out
    G = GRID if a.stage == 1 else GRID_PX
    cfgs = [dict(zip(G, v)) for v in itertools.product(*G.values())]
    with Pool(a.workers, initializer=_init, initargs=(a.out,)) as pool:
        res = pool.map(_run, [(c, a.n) for c in cfgs])
    path = os.path.join(a.out, "evo_proxy_tuning.json")
    if a.stage > 1 and os.path.exists(path):
        res = json.load(open(path)) + res
    res.sort(key=lambda r: -r["iou"])
    json.dump(res, open(path, "w"), indent=1)
    print("best:", json.dumps(res[0]))


def _init(out):
    global OUT
    OUT = out


if __name__ == "__main__":
    main()
