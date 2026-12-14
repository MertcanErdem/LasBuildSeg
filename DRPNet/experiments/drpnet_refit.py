# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
drpnet_refit.py
===============
Wall re-fit, a last step after DRP-Net. DRP-Net places each wall from the network's smoothed
outline and merges walls that are close together, so a wall can sit up to a cell or more away
from where the extracted outline puts it. The re-fit keeps the number of walls, their order and
their directions, and only moves each wall along its normal onto the extracted outline:

  1. the extracted (staircase) outline is sampled every g/4;
  2. each sample is assigned to the nearest wall of the regularised outline, if it lies within
     d_max grid cells of it and projects onto its interior (not beyond its corners);
  3. the wall is moved so that its line passes through the mean of its samples (for a staircase
     this is the midline between the inner and the outer steps, i.e. the line that keeps the
     area of the extracted outline);
  4. every corner is recomputed as the intersection of its two walls.
Steps 2 to 4 are repeated `iters` times. A wall with fewer than `min_pts` samples keeps its
position. The result is used only if it is a valid polygon whose mean boundary distance to the
extracted outline is not larger than before.

No setting of this step was chosen on the four test sites: d_max, iters and the use of the mean
were fixed on the held-out Illinois 8County tile (choose_refit_settings.py).
"""
import numpy as np
import shapely
from shapely.geometry import Polygon


def _sample(ring, step):
    """points every `step` along a closed ring"""
    line = shapely.LineString(np.asarray(ring.coords))
    n = max(int(np.ceil(line.length / step)), 8)
    return np.asarray([line.interpolate(t, normalized=True).coords[0] for t in np.linspace(0, 1, n, endpoint=False)])


def _mean_disp(a, b):
    return a.symmetric_difference(b).area / b.length if b.length else np.inf


def _rotation(N, S, ok, k, n, min_pts, max_deg, step_deg):
    """Common rotation of all wall normals that minimises the squared distances of the assigned
    samples to their walls (each wall at the mean of its samples). For one wall the error is
    count * n' C n', with C the covariance of its samples, so every candidate angle is cheap."""
    covs = []
    for j in range(n):
        sel = S[ok & (k == j)]
        if len(sel) >= min_pts:
            covs.append((j, len(sel) * np.cov(sel.T, bias=True)))
    if len(covs) < 3:
        return 0.0
    best, best_e = 0.0, np.inf
    for d in np.radians(np.arange(-max_deg, max_deg + 1e-9, step_deg)):
        R = np.array([[np.cos(d), -np.sin(d)], [np.sin(d), np.cos(d)]])
        e = sum(float((R @ N[j]) @ C @ (R @ N[j])) for j, C in covs)
        if e < best_e:
            best, best_e = d, e
    return best


def refit_ring(P, S, g, d_max=2.0, iters=3, min_pts=3, stat="mean", rotate=False, max_deg=5.0, step_deg=0.05):
    """P: (n, 2) vertices of the regularised ring (not closed); S: (m, 2) samples of the
    extracted ring. Returns the re-fitted vertices. With rotate=True all walls are first turned
    together (they stay perpendicular) to the angle that fits the samples best."""
    P = np.asarray(P, dtype=float)
    n = len(P)
    if n < 4:
        return P
    for _ in range(iters):
        if rotate:
            A, B = P, np.roll(P, -1, axis=0)
            D = B - A
            L = np.linalg.norm(D, axis=1)
            if np.any(L < 1e-9):
                return P
            U = D / L[:, None]
            N = np.stack([-U[:, 1], U[:, 0]], axis=1)
            rel = S[:, None, :] - A[None, :, :]
            t = np.einsum("mnk,nk->mn", rel, U) / L[None, :]
            closest = A[None, :, :] + np.clip(t, 0, 1)[:, :, None] * D[None, :, :]
            dist = np.linalg.norm(S[:, None, :] - closest, axis=2)
            k = np.argmin(dist, axis=1)
            ok = (dist[np.arange(len(S)), k] <= d_max * g) & (t[np.arange(len(S)), k] > 0) & (t[np.arange(len(S)), k] < 1)
            d = _rotation(N, S, ok, k, n, min_pts, max_deg, step_deg)
            if d != 0.0:
                c0 = P.mean(0)
                R = np.array([[np.cos(d), -np.sin(d)], [np.sin(d), np.cos(d)]])
                P = (P - c0) @ R.T + c0

        A, B = P, np.roll(P, -1, axis=0)
        D = B - A
        L = np.linalg.norm(D, axis=1)
        if np.any(L < 1e-9):
            return P
        U = D / L[:, None]
        N = np.stack([-U[:, 1], U[:, 0]], axis=1)
        # distance of every sample to every wall segment, and projection parameter
        rel = S[:, None, :] - A[None, :, :]                       # (m, n, 2)
        t = np.einsum("mnk,nk->mn", rel, U) / L[None, :]
        tc = np.clip(t, 0, 1)
        closest = A[None, :, :] + tc[:, :, None] * D[None, :, :]
        dist = np.linalg.norm(S[:, None, :] - closest, axis=2)
        k = np.argmin(dist, axis=1)
        dk = dist[np.arange(len(S)), k]
        tk = t[np.arange(len(S)), k]
        ok = (dk <= d_max * g) & (tk > 0.0) & (tk < 1.0)
        c = np.einsum("nk,nk->n", N, A)                            # current offsets n.x = c
        for j in range(n):
            sel = S[ok & (k == j)]
            if len(sel) >= min_pts:
                v = sel @ N[j]
                c[j] = float(np.mean(v) if stat == "mean" else np.median(v))
        # corners: intersection of wall j-1 and wall j
        Q = P.copy()
        for j in range(n):
            i = j - 1
            M = np.array([N[i], N[j]])
            det = np.linalg.det(M)
            if abs(det) < 1e-6:                                    # parallel neighbours: keep
                continue
            Q[j] = np.linalg.solve(M, [c[i], c[j]])
        P = Q
    return P


def drop_collinear(poly, sin_tol=0.05):
    """Removes vertices at which the outline goes straight on (|sin| of the turn below sin_tol,
    about 3 degrees); they add corners without changing the shape."""
    if poly is None or poly.is_empty or poly.geom_type != "Polygon":
        return poly
    P = np.asarray(poly.exterior.coords)[:-1]
    changed = True
    while changed and len(P) > 4:
        changed = False
        for i in range(len(P)):
            a, b = P[i] - P[i - 1], P[(i + 1) % len(P)] - P[i]
            la, lb = np.linalg.norm(a), np.linalg.norm(b)
            if la < 1e-9 or lb < 1e-9 or abs(a[0] * b[1] - a[1] * b[0]) / (la * lb) < sin_tol and a @ b > 0:
                P = np.delete(P, i, axis=0)
                changed = True
                break
    out = Polygon(P, [r.coords for r in poly.interiors])
    return out if out.is_valid and out.area > 0.95 * poly.area else poly


def refit_polygon(reg, raw, g, **kw):
    """reg: regularised shapely Polygon; raw: extracted shapely Polygon. Returns a Polygon."""
    if reg is None or raw is None or reg.is_empty or raw.is_empty:
        return reg
    if reg.geom_type != "Polygon" or raw.geom_type != "Polygon":
        return reg
    P = np.asarray(reg.exterior.coords)[:-1]
    S = _sample(raw.exterior, g / 4.0)
    try:
        Q = refit_ring(P, S, g, **kw)
    except Exception:
        return reg
    if not np.all(np.isfinite(Q)):
        return reg
    out = Polygon(Q, [r.coords for r in reg.interiors])
    if not out.is_valid or out.area < 0.5 * reg.area:
        return reg
    if _mean_disp(out, raw) > _mean_disp(reg, raw) + 1e-9:
        return reg
    return out
