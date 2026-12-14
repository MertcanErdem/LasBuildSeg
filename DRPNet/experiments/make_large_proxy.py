# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
make_large_proxy.py
===================
A second synthetic tuning set with LARGE buildings (warehouse-sized), because the paper's
synthetic benchmark and the held-out Illinois tile hold mostly small ones. Outlines come from the
OpenStreetMap corpus of DRP-Net (osm_data_cache.pkl), from indices 1800 onwards, i.e. never used
for training (0-1499) or validation (1500-1799). Selection: plan area at least --min-area m^2 and
4 to 60 vertices; --n of them drawn at random (seed 1). They are then rotated, rasterised at
--grid m, given boundary noise and traced back exactly as the paper's benchmark
(tune_regulariser_proxy.build_proxy), and laid out as a pseudo-site like make_proxy_site.py.

The 454 MB pickle is streamed: a custom unpickler replaces every NumPy array by a shared
placeholder and keeps only the selected outlines, so memory stays small (the computer has little
free memory). Works with NumPy 1 or 2.

    python make_large_proxy.py --cache <osm_data_cache.pkl> --out ../results_tuning/large_input
"""
import argparse
import json
import os
import pickle
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

FIRST_UNUSED = 1800


class _Collector:
    """stand-in for every array of the pickle; keeps the large unused outlines"""
    idx = -1
    kept = []
    min_area = 2500.0

    def __setstate__(self, state):
        _Collector.idx += 1
        i = _Collector.idx
        if i < FIRST_UNUSED:
            return
        shape, dtype, raw = state[1], state[2], state[4]
        if len(shape) != 2 or shape[1] != 2 or not (5 <= shape[0] <= 61):
            return
        a = np.frombuffer(raw, dtype=dtype).reshape(shape).astype(float)
        lat = np.radians(a[:, 1].mean())
        x = a[:, 0] * 111320.0 * np.cos(lat)
        y = a[:, 1] * 110540.0
        area = 0.5 * abs(np.dot(x, np.roll(y, 1)) - np.dot(y, np.roll(x, 1)))
        if area >= _Collector.min_area:
            _Collector.kept.append((i, a.tolist()))


_ONE = _Collector()


def _reconstruct(*args, **kw):
    return _ONE


def _frombuffer(buf, dtype, shape, order="C"):
    """NumPy 2 pickles (protocol 5) store each array as _frombuffer(bytes, dtype, shape, order)"""
    _ONE.__setstate__((1, shape, dtype, False, bytes(buf)))
    return _ONE


class _SlimMemo(dict):
    """The unpickler keeps every object it has read in its memo, which would hold the raw bytes of
    all 2.84 million outlines. Byte blocks, and tuples holding them, are not kept: every array's
    data is read once and never referred to again."""

    def __setitem__(self, k, v):
        if isinstance(v, (bytes, bytearray)) and len(v) > 64:
            v = None
        elif isinstance(v, tuple) and any(isinstance(x, (bytes, bytearray)) and len(x) > 64 for x in v):
            v = None
        dict.__setitem__(self, k, v)


class _Unpickler(pickle._Unpickler):
    def __init__(self, f):
        super().__init__(f)
        self.memo = _SlimMemo()

    def find_class(self, module, name):
        if name == "_reconstruct":
            return _reconstruct
        if name == "_frombuffer":
            return _frombuffer
        if name == "dtype":
            return np.dtype
        if module.startswith("numpy"):
            mod = module.replace("numpy._core", "numpy.core")
            try:
                return super().find_class(mod, name)
            except Exception:
                return super().find_class(module, name)
        return super().find_class(module, name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--min-area", type=float, default=2500.0)
    ap.add_argument("--n", type=int, default=150)
    ap.add_argument("--grid", type=float, default=1.0)
    ap.add_argument("--noise", type=float, default=0.3)
    a = ap.parse_args()
    _Collector.min_area = a.min_area
    with open(a.cache, "rb") as f:
        _Unpickler(f).load()
    kept = _Collector.kept
    print("outlines read: %d; large and unused: %d" % (_Collector.idx + 1, len(kept)))
    rng = np.random.default_rng(1)
    pick = [kept[i] for i in sorted(rng.choice(len(kept), size=min(a.n, len(kept)), replace=False))]
    os.makedirs(a.out, exist_ok=True)
    json.dump([p for _, p in pick], open(os.path.join(a.out, "large_osm_lonlat.json"), "w"))
    json.dump([i for i, _ in pick], open(os.path.join(a.out, "large_osm_indices.json"), "w"))

    import geopandas as gpd
    from shapely import affinity
    import tune_regulariser_proxy as trp
    trp.GRID = a.grid
    pairs = trp.build_proxy([p for _, p in pick], seed=0, noise=a.noise)
    raws, refs = [], []
    for i, (raw, ref) in enumerate(pairs):
        dx, dy = 500000 + (i % 15) * 1000.0, 300000 + (i // 15) * 1000.0
        raws.append(affinity.translate(raw, dx, dy))
        refs.append(affinity.translate(ref, dx, dy))
    gpd.GeoDataFrame({"id": range(len(raws))}, geometry=raws, crs=32647).to_file(os.path.join(a.out, "pred.geojson"))
    gpd.GeoDataFrame({"id": range(len(refs))}, geometry=refs, crs=32647).to_file(os.path.join(a.out, "gt.geojson"))
    areas = [r.area for r in refs]
    print("%d pairs; reference area median %.0f m2, range %.0f to %.0f" % (len(pairs), np.median(areas), min(areas), max(areas)))


if __name__ == "__main__":
    main()
