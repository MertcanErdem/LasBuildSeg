# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
evo_build.py
============
Re-implementation of EVO-build (Song and Han, 2026, KSCE Journal of Civil
Engineering 30, 100688, doi:10.1016/j.kscej.2026.100688) for comparison with
DRP-Net. No code was released with the paper; this follows its Section 2 and
the settings of Section 3.3 for segmentation-derived masks.

Energy (Eq. 1) of a closed polygon x, in pixel units (one pixel = the grid
cell g of the site):
    L(x) = l_s Q_s + l_o Q_o + l_c Q_c
    Q_s  banded distance fidelity (Eq. 2): sum_i L_i/K_i sum_j max(0, |D(s_ij)| - tau_b)^2,
         D = distance to the boundary of the input polygon (|SDF| of its mask)
    Q_o  orthogonality (Eq. 3): sum_i L_i sin^2(2 (theta_i - alpha)),
         alpha = principal eigenvector of sum_i L_i u_i u_i^T of the input polygon
    Q_c  curvature (Eq. 4): sum_i exp(-gamma |kappa_i|) ||v_i - (v_{i-1}+v_{i+1})/2||^2
Optimisation: L-BFGS-B, at most `iters` iterations, inside the trust region
||x - x0||_inf <= delta (Eq. 6). Vertex decimation (Eq. 5): the marginal energy
change dE_i of removing vertex i, after re-optimising its two neighbours, is
computed; the vertex with the smallest dE_i is removed while dE_i is below the
threshold; then the polygon is re-optimised (optimise - prune - re-optimise).

Paper settings used (segmentation-derived masks): tau_b = 2.5 px,
l_s : l_o : l_c = 1 : 0.6 : 0.3, delta = 3 px, 100 iterations, threshold 1.5.
Settings the paper does not give, fixed on the OpenStreetMap proxy task
(tune_regulariser_proxy.py) and never on the test sites: the curvature
sensitivity gamma, kappa_i = turning angle at vertex i (radians), the
sampling spacing along edges (0.5 px), the normalisation of dE_i ("relative to
the normalized total energy": divided by the input perimeter in pixels, or by
the mean energy per vertex), and the curvature weights, which are evaluated at
the current iterate and held constant within an evaluation.
"""
import numpy as np
import torch
from scipy.optimize import minimize
from shapely.geometry import Polygon
from shapely.geometry.polygon import orient

torch.set_default_dtype(torch.float64)


class EvoBuild:
    def __init__(self, grid=1.0, tau_b=2.5, lambdas=(1.0, 0.6, 0.3), delta=3.0, iters=100,
                 thresh=1.5, gamma=2.0, spacing=0.5, norm="perimeter", local_iters=10,
                 min_vertices=4, init="gdal", px=None):
        self.g, self.init = grid, init
        # length of one "pixel" of the paper's settings: the site grid (default) or a
        # fixed ground length such as the 0.3 m of the INRIA imagery
        self.px = px or grid
        self.tau, self.lam, self.delta, self.iters = tau_b, lambdas, delta, iters
        self.thresh, self.gamma, self.spacing, self.norm = thresh, gamma, spacing, norm
        self.local_iters, self.min_vertices = local_iters, min_vertices

    # ---------------------------------------------------------------- energy
    def _setup(self, ring):
        c = np.asarray(ring.coords)[:-1]
        self.c0 = c.mean(0)
        p = (c - self.c0) / self.px
        a = torch.tensor(p); b = torch.roll(a, -1, 0)
        self.sa, self.sd = a, b - a                       # input boundary segments
        self.sl2 = (self.sd ** 2).sum(1).clamp_min(1e-12)
        e = np.roll(p, -1, 0) - p
        L = np.linalg.norm(e, axis=1); u = e / np.maximum(L, 1e-12)[:, None]
        w, V = np.linalg.eigh((L[:, None, None] * u[:, :, None] * u[:, None, :]).sum(0))
        ax = V[:, np.argmax(w)]
        self.axis = torch.tensor(ax)
        self.perim = float(L.sum())
        return p

    def _dist(self, s):
        """Distance from points s (m,2) to the input boundary."""
        t = (((s[:, None, :] - self.sa[None]) * self.sd[None]).sum(2) / self.sl2[None]).clamp(0, 1)
        q = self.sa[None] + t[..., None] * self.sd[None]
        return ((s[:, None, :] - q) ** 2).sum(2).clamp_min(1e-18).sqrt().min(1).values

    def energy(self, v, closed=True):
        """v: (n,2) tensor. closed=True: ring without repeated vertex. closed=False:
        open chain, whose edges and interior vertices only are counted (used for
        the local energy change of a vertex removal)."""
        e = (torch.roll(v, -1, 0) - v) if closed else (v[1:] - v[:-1])
        L = (e ** 2).sum(1).clamp_min(1e-18).sqrt()
        K = np.maximum(1, np.ceil(L.detach().numpy() / self.spacing)).astype(int)
        idx = np.repeat(np.arange(len(e)), K)
        t = torch.tensor(np.concatenate([(np.arange(k) + 0.5) / k for k in K]))
        s = v[idx] + t[:, None] * e[idx]
        D = self._dist(s)
        pen = torch.clamp(D - self.tau, min=0) ** 2
        Qs = (L[idx] / torch.tensor(K[idx], dtype=torch.float64) * pen).sum()
        u = e / L[:, None]
        cos = u @ self.axis
        sin = u[:, 0] * self.axis[1] - u[:, 1] * self.axis[0]
        Qo = (L * (2 * sin * cos) ** 2).sum()
        if closed:
            prev, nxt, cur = torch.roll(v, 1, 0), torch.roll(v, -1, 0), v
        else:
            prev, nxt, cur = v[:-2], v[2:], v[1:-1]
        v = cur
        with torch.no_grad():
            d1, d2 = v - prev, nxt - v
            ang = torch.atan2(d1[:, 0] * d2[:, 1] - d1[:, 1] * d2[:, 0], (d1 * d2).sum(1)).abs()
            w = torch.exp(-self.gamma * ang)
        Qc = (w * ((v - (prev + nxt) / 2) ** 2).sum(1)).sum()
        return self.lam[0] * Qs + self.lam[1] * Qo + self.lam[2] * Qc

    def _optimise(self, p, x0, free=None, iters=None, closed=True):
        """L-BFGS-B on the vertices `free` (all if None) inside ||x - x0||_inf <= delta."""
        n = len(p)
        free = np.arange(n) if free is None else np.asarray(free)
        base = torch.tensor(p)

        def f(z):
            v = base.clone()
            zz = torch.tensor(z.reshape(-1, 2), requires_grad=True)
            v[free] = zz
            E = self.energy(v, closed)
            E.backward()
            return float(E), zz.grad.numpy().ravel().copy()

        z0 = p[free].ravel()
        lo, hi = (x0[free] - self.delta).ravel(), (x0[free] + self.delta).ravel()
        r = minimize(f, z0, jac=True, method="L-BFGS-B", bounds=list(zip(lo, hi)),
                     options={"maxiter": iters or self.iters})
        out = p.copy()
        out[free] = r.x.reshape(-1, 2)
        return out, float(r.fun)

    def _E(self, p):
        with torch.no_grad():
            return float(self.energy(torch.tensor(p)))

    def _removal_cost(self, p, x0, i, E):
        """Energy change of removing vertex i after re-optimising its two
        neighbours (Eq. 5). Only terms within three vertices of i change, so the
        difference is computed on that window."""
        n = len(p)
        if n < 9:
            q = np.delete(p, i, 0); q0 = np.delete(x0, i, 0)
            nb = [(i - 1) % (n - 1), i % (n - 1)]
            q, Eq = self._optimise(q, q0, free=nb, iters=self.local_iters)
            return Eq - self._E(p), q
        win = [(i + k) % n for k in range(-3, 4)]
        with torch.no_grad():
            Eb = float(self.energy(torch.tensor(p[win]), closed=False))
        w2 = [w for w in win if w != i]
        a, _ = self._optimise(p[w2], x0[w2], free=[2, 3], iters=self.local_iters, closed=False)
        with torch.no_grad():
            Ea = float(self.energy(torch.tensor(a), closed=False))
        q = p.copy()
        q[w2[2]], q[w2[3]] = a[2], a[3]
        return Ea - Eb, np.delete(q, i, 0)

    # ------------------------------------------------------------- interface
    def _ms_contour(self, poly):
        """Marching-squares contour of the polygon's mask on the site grid (the
        MS initialisation of the paper), as a polygon in map coordinates."""
        import rasterio.features
        from rasterio.transform import from_origin
        from skimage.measure import find_contours
        x0, y0, x1, y1 = poly.bounds
        W = int(np.ceil((x1 - x0) / self.g)) + 4
        H = int(np.ceil((y1 - y0) / self.g)) + 4
        ox, oy = x0 - 2 * self.g, y1 + 2 * self.g
        m = rasterio.features.rasterize([(poly, 1)], out_shape=(H, W),
                                        transform=from_origin(ox, oy, self.g, self.g),
                                        fill=0, dtype="uint8")
        cs = find_contours(m.astype(float), 0.5)
        if not cs:
            return None
        c = max(cs, key=len)
        xy = np.c_[ox + (c[:, 1] + 0.5) * self.g, oy - (c[:, 0] + 0.5) * self.g]
        q = Polygon(xy)
        return q if q.is_valid and q.area > 0 else None

    def run(self, poly):
        if poly is None or poly.is_empty:
            return poly
        if poly.geom_type != "Polygon":
            poly = max(poly.geoms, key=lambda g: g.area)
        if self.init == "ms":
            q = self._ms_contour(poly)
            poly = q if q is not None else poly
        ring = orient(poly, 1.0).exterior
        p = self._setup(ring)
        if len(p) < self.min_vertices:
            return poly
        x0 = p.copy()
        p, E = self._optimise(p, x0)                        # optimise
        scale = self.perim if self.norm == "perimeter" else None
        # prune: successive removal of the vertex with the smallest dE; removing a
        # vertex changes only its neighbours, so only their costs are recomputed
        cost = [self._removal_cost(p, x0, i, E) for i in range(len(p))]
        while len(p) > self.min_vertices:
            sc = scale if scale is not None else max(E / len(p), 1e-9)
            i = int(np.argmin([c[0] for c in cost]))
            if cost[i][0] / sc > self.thresh:
                break
            # the cached polygon of a non-neighbour may predate earlier removals
            dE, q = self._removal_cost(p, x0, i, E)
            p, x0 = q, np.delete(x0, i, 0)
            E = self._E(p)
            del cost[i]
            n = len(p)
            for j in {(i - 1) % n, i % n}:
                cost[j] = self._removal_cost(p, x0, j, E)
        p, E = self._optimise(p, p.copy())                  # re-optimise
        out = Polygon(p * self.px + self.c0)
        if not out.is_valid:
            out = out.buffer(0)
            if out.geom_type != "Polygon":
                out = max(out.geoms, key=lambda g: g.area) if not out.is_empty else poly
        return out
