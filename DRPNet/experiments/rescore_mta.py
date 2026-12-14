# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
rescore_mta.py
==============
Computes the max tangent angle error (MTA) of Girard et al. (2021) for every
method of one site from the outputs saved by run_regularization_benchmark.py
(all_methods.gpkg, matches.csv), and writes it into per_polygon.csv
(column mta_deg), without running the regularisers again.

Definition (Girard et al., 2021, Sec. 4.4 and supplement): points P_i are
sampled every 0.1 cell along the predicted outline; Q_i is the closest point
of the ground-truth annotation, that is of any reference outline, not only the
matched one; the angle between the tangents at P_i and Q_i is taken; tangents
whose projection stretches the sampling step by more than a factor of 2 are
discarded (around reference corners, and where Q_i jumps to another outline);
the error of a polygon is the maximum over its remaining points, and the
site value is the mean over matched polygons. Tangents are treated as
undirected, so angles lie in [0, 90] degrees: a wall is equally well aligned
whichever way round the outline runs.

USAGE
-----
python rescore_mta.py --site france --grid 1.0 --results ../results
"""
import argparse, os
import numpy as np
import pandas as pd
import geopandas as gpd
import shapely
from shapely.geometry.polygon import orient


def tangents(ring, dist):
    c = np.asarray(ring.coords)
    seg = np.diff(c, axis=0)
    L = np.linalg.norm(seg, axis=1)
    cum = np.concatenate(([0.0], np.cumsum(L)))
    k = np.clip(np.searchsorted(cum, dist, side="right") - 1, 0, len(seg) - 1)
    k = np.where(L[k] > 1e-12, k, np.argmax(L))
    return seg[k] / L[k][:, None]


class Reference:
    """All reference outlines, with a spatial index for closest-point queries."""

    def __init__(self, polys):
        rings = []
        for p in polys:
            for q in shapely.get_parts(p):
                if q.geom_type == "Polygon" and not q.is_empty:
                    q = orient(q, 1.0)
                    rings.append(q.exterior)
                    rings.extend(q.interiors)
        self.rings = np.array(rings, dtype=object)
        self.tree = shapely.STRtree(self.rings)

    def closest(self, P):
        """Closest point on the reference and the unit tangent there."""
        idx = self.tree.query_nearest(P, return_distance=False, all_matches=False)
        ring_of = np.empty(len(P), dtype=int)
        ring_of[idx[0]] = idx[1]
        s = shapely.line_locate_point(self.rings[ring_of], P)
        Q = shapely.get_coordinates(shapely.line_interpolate_point(self.rings[ring_of], s))
        T = np.empty((len(P), 2))
        for r in np.unique(ring_of):
            m = ring_of == r
            T[m] = tangents(self.rings[r], s[m])
        return Q, T


def mta(pred, ref, step):
    if pred is None or pred.is_empty:
        return np.nan
    if pred.geom_type != "Polygon":
        pred = max(shapely.get_parts(pred), key=lambda g: g.area)
    rp = orient(pred, 1.0).exterior
    n = max(int(np.ceil(rp.length / step)), 8)
    d = np.linspace(0.0, rp.length, n, endpoint=False)
    P = shapely.line_interpolate_point(rp, d)
    Pc = shapely.get_coordinates(P)
    Q, Tq = ref.closest(P)
    dp = np.linalg.norm(np.roll(Pc, -1, 0) - Pc, axis=1)
    dq = np.linalg.norm(np.roll(Q, -1, 0) - Q, axis=1)
    r = dq / np.maximum(dp, 1e-12)
    ok = (r >= 0.5) & (r <= 2.0)
    if not ok.any():
        return np.nan
    Tp = tangents(rp, d)
    ang = np.degrees(np.arccos(np.clip(np.abs(np.sum(Tp * Tq, axis=1)), 0.0, 1.0)))
    return float(ang[ok].max())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--grid", type=float, required=True, help="cell size, m")
    ap.add_argument("--results", default="../results")
    a = ap.parse_args()
    d = os.path.join(a.results, a.site)
    allp = os.path.join(d, "all_methods.gpkg")
    pp = pd.read_csv(os.path.join(d, "per_polygon.csv"))
    ref = Reference(gpd.read_file(allp, layer="reference").geometry)
    step = 0.1 * a.grid
    out = []
    for name, grp in pp.groupby("method", sort=False):
        g = gpd.read_file(allp, layer=name).set_index("src").geometry
        v = [mta(g.get(i), ref, step) for i in grp.pred_idx]
        out.append(pd.Series(v, index=grp.index))
        print(f"  {name:32s} MTA mean {np.nanmean(v):6.1f}  median {np.nanmedian(v):6.1f}")
    pp["mta_deg"] = pd.concat(out)
    pp.to_csv(os.path.join(d, "per_polygon.csv"), index=False)
    print("wrote", os.path.join(d, "per_polygon.csv"))


if __name__ == "__main__":
    main()
