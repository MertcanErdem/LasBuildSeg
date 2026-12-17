# Authors: Mertcan ERDEM, Berk ANBAROĞLU
import cv2
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import json
import os
import requests
import concurrent.futures
import pickle

# ─────────────────────────────────────────────────────────────
# 1. RESIDUAL CNN  (FIX: dilated first layer → RF 5→11, zero extra params)
# ─────────────────────────────────────────────────────────────
class PolygonDLSS(nn.Module):
    def __init__(self, num_points=128):
        super().__init__()
        self.conv = nn.Sequential(
            # FIX: dilation=4 expands receptive field from 5 → 11 vertices
            # at ZERO extra parameter cost (same weight count, just spaced reads)
            # padding = dilation × (kernel_size-1)/2 = 4×1 = 4
            nn.Conv1d(2, 32, 3, padding=4, dilation=4, padding_mode='circular'),
            nn.ReLU(),
            nn.Conv1d(32, 2, 3, padding=1, padding_mode='circular'),
        )

    def forward(self, x):
        return x + self.conv(x)   # residual: learn only the correction


# ─────────────────────────────────────────────────────────────
# 2. REGULARIZER
# ─────────────────────────────────────────────────────────────
class UltimateBuildingRegularizer:
    def __init__(self, dlss_points=128):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.num_threads = os.cpu_count() or 4
        self.cache_file  = "osm_data_cache.pkl"
        self.model_path  = "polygon_dlss.pth"

        print(f"Building Regularizer ready. Device: {self.device}")

        self.dlss_points       = dlss_points
        self.dlss_model        = PolygonDLSS(self.dlss_points).to(self.device)
        self.eps_floor         = 0.010  # lower bound on D-P tolerance
        self.learned_eps       = self.eps_floor
        # Values derived by extract_geometry_rules from the 2.84 M-polygon OSM cache
        # used in the paper; kept as defaults so results reproduce without the cache.
        self.learned_ortho_weight = 100.0
        self.learned_fid_weight   = 350.0

        # Optimisation / snapping settings (see regularize_and_snap, snap_axis)
        self.opt_iterations   = 150
        self.fid_scale        = 1.0    # multiplies learned_fid_weight
        self.axis_weight      = 25.0
        self.collapse_weight  = 50.0
        self.merge_frac       = 0.15   # Phase-2 merge tolerance, share of range
                                       # (0.02 was better on the OSM proxy but worse on
                                       #  real LiDAR outlines; see the paper's ablation)
        self.consolidate_corners = True   # merge chamfered corners before optimising
                                          # (selected on the OSM proxy, see
                                          #  tune_regulariser_proxy.py compare)

        # Fidelity safeguard (regularize_with_fidelity): on average the regularised
        # boundary may move by at most fidelity_cells raster cells from the extracted
        # one (area between the outlines / perimeter); otherwise simplification is
        # relaxed step by step and, if no step passes, the extracted outline is kept.
        # One cell = the positional resolution of the raster. None disables the check.
        self.fidelity_cells   = 1.0

        # Grid-capped tolerances: the Douglas-Peucker tolerance (learned_eps x perimeter) and
        # the wall-merge tolerance of snap_axis (merge_frac x extent) both scale with the size
        # of the building; on a large building they can remove a wing several metres deep
        # while the mean boundary movement stays below the safeguard limit. Both are capped at
        # cap_cells raster cells (the staircase of a traced outline is about one cell deep).
        # None disables the cap. Chosen on held-out data only (no test site).
        self.cap_cells        = 1.0
        # Wall re-fit and clean-up after the safeguard: every wall is moved along its normal
        # onto the extracted outline and all walls are turned together to the direction that
        # fits it best; vertices on straight walls are then removed.
        self.refit_walls      = True
        self._g               = None      # raster cell of the outline being processed
        self.relax_steps      = [(1.0, 0.15), (0.5, 0.05), (0.25, 0.02)]  # (eps scale, merge)

        # Dominant direction of an outline: "rectangle" = minimum-area bounding
        # rectangle; "edges" = length-weighted mean edge direction (original),
        # which staircase edges pull towards the raster axes; "both" = the
        # safeguard tries both and keeps the result that moved the boundary least
        # (outside the safeguard, "both" falls back to "edges").
        self.orientation      = "both"
        self.judge_kept_part  = True     # safeguard judges the largest valid part,
                                         # i.e. the polygon that is actually kept

    # ── TRAINING ─────────────────────────────────────────────

    def fetch_osm_training_data(self, bbox):
        url   = "https://overpass-api.de/api/interpreter"
        query = (f'[out:json][timeout:60];'
                 f'way["building"]({bbox[0]},{bbox[1]},{bbox[2]},{bbox[3]});'
                 f'out body;>;out skel qt;')
        try:
            r    = requests.get(url, params={'data': query}, timeout=60)
            data = r.json()
            nodes = {n['id']: [n['lon'], n['lat']]
                     for n in data.get('elements', []) if n['type'] == 'node'}
            polys = [np.array([nodes[nid] for nid in el['nodes'] if nid in nodes])
                     for el in data.get('elements', []) if el.get('type') == 'way']
            return [p for p in polys if len(p) > 4]
        except Exception:
            return []

    def extract_geometry_rules(self, polys):
        eps_vals, ortho_scores = [], []
        for poly in polys:
            cnt  = poly.reshape(-1, 1, 2).astype(np.float32)
            peri = cv2.arcLength(cnt, True)
            if peri <= 0:
                continue

            for e in np.linspace(0.005, 0.04, 10):
                approx = cv2.approxPolyDP(cnt, e * peri, True)
                if len(approx) <= max(4, len(poly) * 0.5):
                    eps_vals.append(e)
                    break

            vecs   = np.roll(poly, -1, 0) - poly
            lengths = np.linalg.norm(vecs, axis=1)
            valid  = lengths > 0
            if np.sum(valid) > 2:
                v    = vecs[valid] / lengths[valid, None]
                dots = np.sum(v * np.roll(v, -1, 0), axis=1)
                ortho_scores.append(np.mean((dots * (dots ** 2 - 1)) ** 2))

        if eps_vals:
            self.learned_eps = max(self.eps_floor, np.median(eps_vals) * 0.7)
        if ortho_scores:
            v = np.median(ortho_scores)
            self.learned_ortho_weight = max(35.0, min(100.0, 1 / (v + 1e-4)))
            self.learned_fid_weight   = self.learned_ortho_weight * 3.5

    def train_dlss(self, bboxes, epochs=40):
        clean = []
        if os.path.exists(self.cache_file):
            clean = pickle.load(open(self.cache_file, 'rb'))
        else:
            with concurrent.futures.ThreadPoolExecutor(max_workers=self.num_threads) as ex:
                for r in ex.map(self.fetch_osm_training_data, bboxes):
                    clean.extend(r)
            if clean:
                pickle.dump(clean, open(self.cache_file, 'wb'))

        if clean:
            self.extract_geometry_rules(clean)

        if os.path.exists(self.model_path):
            self.dlss_model.load_state_dict(
                torch.load(self.model_path, map_location=self.device, weights_only=True))
            self.dlss_model.eval()
            print("DLSS model loaded from disk.")
            return

        X, Y = [], []
        for p in clean[:1500]:
            r        = self.resample_polygon(p, self.dlss_points)
            n, _, _  = self.normalize_poly(r)

            for _ in range(10):
                # FIX: richer augmentation — not just Gaussian noise
                noisy = n.T + np.random.normal(0, 0.03, (2, 128))

                # Rotation jitter ±5°
                theta   = np.random.uniform(-np.pi / 36, np.pi / 36)
                cos_t, sin_t = np.cos(theta), np.sin(theta)
                R       = np.array([[cos_t, -sin_t], [sin_t, cos_t]])
                noisy   = R @ noisy

                # Scale jitter ±10%
                scale   = np.random.uniform(0.9, 1.1)
                noisy   = noisy * scale

                X.append(noisy)
                Y.append(n.T)    # target is always the clean canonical form

        loader = torch.utils.data.DataLoader(
            torch.utils.data.TensorDataset(
                torch.tensor(np.array(X), dtype=torch.float32),
                torch.tensor(np.array(Y), dtype=torch.float32),
            ),
            batch_size=64, shuffle=True,
        )

        opt = optim.Adam(self.dlss_model.parameters(), lr=0.005)
        for _ in range(epochs):
            for bx, by in loader:
                bx, by = bx.to(self.device), by.to(self.device)
                opt.zero_grad()
                nn.MSELoss()(self.dlss_model(bx), by).backward()
                opt.step()

        torch.save(self.dlss_model.state_dict(), self.model_path)
        print("DLSS model trained and saved.")

    # ── GEOMETRY ─────────────────────────────────────────────

    def resample_polygon(self, pts, n):
        cnt  = pts.reshape(-1, 1, 2).astype(np.float32)
        peri = cv2.arcLength(cnt, True)
        if peri == 0:
            return np.zeros((n, 2))

        step    = peri / n
        res, d  = [], 0
        for i in range(len(pts)):
            p1, p2 = pts[i], pts[(i + 1) % len(pts)]
            seg    = np.linalg.norm(p2 - p1)
            while d <= seg and len(res) < n:
                res.append(p1 + (d / (seg + 1e-6)) * (p2 - p1))
                d += step
            d -= seg
        while len(res) < n:
            res.append(pts[0])
        return np.array(res[:n])

    def normalize_poly(self, poly):
        c       = np.mean(poly, 0)
        centered = poly - c
        s       = np.max(np.abs(centered)) + 1e-6
        return centered / s, c, s

    def prune_spikes(self, pts):
        if len(pts) < 4:
            return pts
        out = []
        for i in range(len(pts)):
            p0, p1, p2 = pts[i - 1], pts[i], pts[(i + 1) % len(pts)]
            v1, v2     = p1 - p0, p2 - p1
            if np.linalg.norm(v1) > 0 and np.linalg.norm(v2) > 0:
                if np.dot(v1, v2) / (np.linalg.norm(v1) * np.linalg.norm(v2)) < -0.94:
                    continue
            out.append(p1)
        return np.array(out) if len(out) >= 4 else pts

    # ── ORIENTATION ──────────────────────────────────────────

    def get_dominant_angle(self, pts):
        edges   = np.roll(pts, -1, axis=0) - pts
        lengths = np.linalg.norm(edges, axis=1)
        valid   = lengths > 1e-5
        if not np.any(valid):
            return 0.0

        edges   = edges[valid]
        lengths = lengths[valid]

        angles     = np.arctan2(edges[:, 1], edges[:, 0])
        angles_mod = angles % (np.pi / 2)

        x = np.sum(lengths * np.cos(angles_mod * 4.0))
        y = np.sum(lengths * np.sin(angles_mod * 4.0))
        return np.arctan2(y, x) / 4.0

    @staticmethod
    def get_rectangle_angle(pts):
        """Direction of the minimum-area bounding rectangle, modulo 90 deg.
        Unlike the edge-based estimate, it is not pulled towards the raster
        axes by the steps of a staircase outline."""
        box = cv2.boxPoints(cv2.minAreaRect(np.asarray(pts, dtype=np.float32)))
        e = box[1] - box[0]
        return float(np.arctan2(e[1], e[0]) % (np.pi / 2))

    def dominant_direction(self, pts):
        if self.orientation == "rectangle":
            return self.get_rectangle_angle(pts)
        return self.get_dominant_angle(pts)

    def rotate_points(self, pts, ang, origin):
        c, s = np.cos(ang), np.sin(ang)
        sh   = pts - origin
        r    = np.empty_like(sh)
        r[:, 0] = sh[:, 0] * c - sh[:, 1] * s
        r[:, 1] = sh[:, 0] * s + sh[:, 1] * c
        return r + origin

    # ── SNAP AXIS (fixed) ────────────────────────────────────

    def snap_axis(self, vals, tol=0.02):
        """
        FIX 1 (ordering bug): Sort first; compare against the cluster SEED
        (first member, fixed) not the shifting mean — identical values now
        always produce identical clusters regardless of insertion order.

        FIX 2 (fixed merge tolerance): Scale the Phase-2 merge tolerance with
        the coordinate range so L-shaped / U-shaped buildings with two close
        but structurally distinct walls are not incorrectly merged.
        """
        vals = np.asarray(vals, dtype=float)

        # Phase 1 — sort → greedy grouping against fixed seeds
        order    = np.argsort(vals)
        sorted_v = vals[order]
        seeds    = []          # one fixed anchor per cluster
        assign   = np.zeros(len(vals), dtype=int)

        for j, v in enumerate(sorted_v):
            placed = False
            for ci, seed in enumerate(seeds):
                if abs(v - seed) < tol:          # compare to SEED, not mean
                    assign[order[j]] = ci
                    placed = True
                    break
            if not placed:
                assign[order[j]] = len(seeds)
                seeds.append(v)                  # first member becomes the anchor

        # Compute cluster means for Phase 2
        k             = len(seeds)
        cluster_means = np.array([
            vals[assign == ci].mean() for ci in range(k)
        ])
        cluster_sizes = np.array([np.sum(assign == ci) for ci in range(k)])

        # Phase 2 — gravity merge: larger clusters absorb nearby smaller ones
        order2 = np.argsort(cluster_sizes)[::-1]   # biggest first

        # FIX 2: adaptive tolerance scales with coordinate range
        coord_range        = vals.max() - vals.min() if len(vals) > 1 else tol
        adaptive_merge_tol = max(tol * 2.5, coord_range * self.merge_frac)

        final_means = []
        remap        = {}   # old cluster index → final mean index

        for ci in order2:
            m      = cluster_means[ci]
            merged = False
            for fi, fm in enumerate(final_means):
                if abs(m - fm) < adaptive_merge_tol:
                    remap[ci] = fi
                    merged    = True
                    break
            if not merged:
                remap[ci] = len(final_means)
                final_means.append(m)

        final_means = np.array(final_means)

        # Snap every original value to its nearest dominant anchor
        return np.array([
            min(final_means, key=lambda m: abs(v - m)) for v in vals
        ])

    # ── CORNER CONSOLIDATION ─────────────────────────────────

    def consolidate(self, pts):
        """
        Axis-aligned outline -> rectilinear outline. Each edge is labelled
        horizontal or vertical by its direction; consecutive edges with the same
        label (including the short chamfers that smoothing leaves at corners)
        are merged into one wall placed at their length-weighted mean offset,
        and each corner is the intersection of two consecutive walls.
        Returns the input unchanged if fewer than four walls remain.
        """
        n = len(pts)
        edges = np.roll(pts, -1, axis=0) - pts
        lengths = np.linalg.norm(edges, axis=1)
        horiz = np.abs(edges[:, 0]) >= np.abs(edges[:, 1])
        mids = (pts + np.roll(pts, -1, axis=0)) / 2

        # start at a label change so no run wraps around the ring
        changes = np.where(horiz != np.roll(horiz, 1))[0]
        if len(changes) < 4:
            return pts
        order = np.roll(np.arange(n), -changes[0])

        walls = []                      # (is_horizontal, offset)
        run = [order[0]]
        for i in order[1:]:
            if horiz[i] == horiz[run[-1]]:
                run.append(i)
            else:
                walls.append(self._wall(run, horiz, mids, lengths))
                run = [i]
        walls.append(self._wall(run, horiz, mids, lengths))
        if len(walls) < 4 or len(walls) % 2:
            return pts

        out = []
        for k in range(len(walls)):
            (h1, o1), (h2, o2) = walls[k - 1], walls[k]
            out.append([o2, o1] if h1 else [o1, o2])
        return np.array(out, dtype=np.float32)

    @staticmethod
    def _wall(run, horiz, mids, lengths):
        w = lengths[run] + 1e-9
        axis = 1 if horiz[run[0]] else 0
        return bool(horiz[run[0]]), float(np.sum(mids[run, axis] * w) / np.sum(w))

    # ── REGULARIZE ───────────────────────────────────────────

    def regularize_and_snap(self, pts, iterations=None):
        if iterations is None:
            iterations = self.opt_iterations
        pts = self.prune_spikes(np.array(pts, dtype=np.float32))

        cnt  = pts.reshape(-1, 1, 2)
        peri = cv2.arcLength(cnt, True)
        cap  = self.cap_cells * self._g if (self.cap_cells and self._g) else None
        eps  = self.learned_eps * peri if cap is None else min(self.learned_eps * peri, cap)
        pts  = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
        if len(pts) < 4:
            return pts

        centroid = np.mean(pts, axis=0)
        ang      = self.dominant_direction(pts)
        aligned  = self.rotate_points(pts, -ang, centroid)

        if self.consolidate_corners:
            aligned = self.consolidate(aligned)

        c2     = np.mean(aligned, axis=0)
        norm   = aligned - c2
        scale  = np.max(np.abs(norm)) + 1e-6
        norm  /= scale

        target = torch.tensor(norm, dtype=torch.float32, device=self.device)
        learn  = target.clone().detach().requires_grad_(True)
        opt    = optim.Adam([learn], lr=0.015)

        for _ in range(iterations):
            opt.zero_grad()

            loss_fid = torch.mean((learn - target) ** 2)

            vecs = torch.roll(learn, -1, 0) - learn
            v    = vecs / (torch.norm(vecs, dim=1, keepdim=True) + 1e-6)
            dots = torch.sum(v * torch.roll(v, -1, 0), dim=1)

            # FIX: dots² has ONE minimum (at 0 = perpendicular edges).
            # The original (dots*(dots²-1))² had three minima at -1, 0, +1
            # meaning the optimizer could converge on parallel edges and call it solved.
            loss_ortho = torch.mean(dots ** 2)

            # Extra: collapse guard — penalise edges that shrink toward zero length
            edge_len      = torch.norm(vecs, dim=1)
            loss_collapse = torch.mean(torch.relu(0.05 - edge_len))

            axis_loss = torch.mean(torch.min(torch.abs(v[:, 0]), torch.abs(v[:, 1])))

            loss = (
                loss_fid      * self.learned_fid_weight * self.fid_scale
                + loss_ortho  * self.learned_ortho_weight
                + axis_loss   * self.axis_weight
                + loss_collapse * self.collapse_weight
            )
            loss.backward()
            opt.step()

        res       = learn.detach().cpu().numpy()
        if cap is None:
            res[:, 0] = self.snap_axis(res[:, 0])
            res[:, 1] = self.snap_axis(res[:, 1])
        else:                                   # merge tolerance capped at cap_cells cells
            c_n, saved = cap / scale, self.merge_frac
            try:
                for ax in (0, 1):
                    rng = res[:, ax].max() - res[:, ax].min()
                    self.merge_frac = min(saved, c_n / rng) if rng > 0 else saved
                    res[:, ax] = self.snap_axis(res[:, ax], tol=min(0.02, c_n))
            finally:
                self.merge_frac = saved
        res       = res * scale + c2

        final = self.rotate_points(res, ang, centroid)
        return self.prune_spikes(final)

    # ── PIPELINE ─────────────────────────────────────────────

    def apply_dlss(self, pts):
        r       = self.resample_polygon(pts, self.dlss_points)
        n, c, s = self.normalize_poly(r)
        t       = torch.tensor(n.T, dtype=torch.float32,
                               device=self.device).unsqueeze(0)
        with torch.no_grad():
            pred = self.dlss_model(t).cpu().numpy()[0].T
        return pred * s + c

    # ── FIDELITY SAFEGUARD ───────────────────────────────────

    @staticmethod
    def estimate_grid(pts):
        """Raster cell size of a traced outline: its shortest edges are single
        steps of the staircase, so a low percentile of edge length estimates it."""
        lengths = np.linalg.norm(np.roll(pts, -1, axis=0) - pts, axis=1)
        lengths = lengths[lengths > 1e-6]
        return float(np.percentile(lengths, 10)) if len(lengths) else 1.0

    @staticmethod
    def kept_part(pts):
        """The polygon that is actually kept from an outline: the outline itself
        if it is valid, otherwise the largest part of its repaired form (a
        self-crossing outline falls apart into pieces). Returns its vertices, or
        None if nothing usable remains."""
        from shapely.geometry import Polygon, MultiPolygon
        p = Polygon(pts)
        if p.is_valid:
            return np.asarray(pts, dtype=float)
        q = p.buffer(0)
        if isinstance(q, MultiPolygon):
            q = max(q.geoms, key=lambda g: g.area)
        if q.is_empty or not isinstance(q, Polygon):
            return None
        return np.asarray(q.exterior.coords, dtype=float)[:-1]

    @staticmethod
    def mean_displacement(a, b):
        """Mean boundary displacement between two closed outlines: area of their
        symmetric difference divided by the perimeter of b."""
        from shapely.geometry import Polygon
        pa, pb = Polygon(a).buffer(0), Polygon(b).buffer(0)
        if pa.is_empty or pb.is_empty or pb.length == 0:
            return np.inf
        return pa.symmetric_difference(pb).area / pb.length

    def regularize_with_fidelity(self, pts, grid=None):
        """DRP-Net inference with a fidelity safeguard. The outline is regularised
        with the standard settings; if its boundary has moved on average by more
        than fidelity_cells * grid from the extracted outline, which happens when
        simplification or snapping has removed a real wing, the Douglas-Peucker
        tolerance and merge tolerance are relaxed step by step. If no step passes,
        the extracted outline is returned unchanged.
        Returns (outline, step) with step = index into relax_steps or -1."""
        pts = np.asarray(pts, dtype=float)
        g = grid if grid else self.estimate_grid(pts)
        self._g = g
        try:
            out, step = self._regularize_with_fidelity(pts, g)
        finally:
            self._g = None
        if self.refit_walls and step != -1:
            out = refit_walls(out, pts, g)
        return out, step

    def _regularize_with_fidelity(self, pts, g):
        d = self.apply_dlss(pts)
        if self.fidelity_cells is None:
            return self.regularize_and_snap(d), 0
        tol = self.fidelity_cells * g
        eps0, merge0, orient0 = self.learned_eps, self.merge_frac, self.orientation
        # "both": try the edge-based and the rectangle-based direction and keep
        # the result whose boundary moved least (same criterion as the test)
        orients = ["edges", "rectangle"] if orient0 == "both" else [orient0]
        try:
            for k, (eps_scale, merge) in enumerate(self.relax_steps):
                self.learned_eps, self.merge_frac = eps0 * eps_scale, merge
                best, best_d = None, np.inf
                for o in orients:
                    self.orientation = o
                    out = np.asarray(self.regularize_and_snap(d), dtype=float)
                    if len(out) < 4 or not np.all(np.isfinite(out)):
                        continue
                    if self.judge_kept_part:     # judge the polygon that will be kept
                        out = self.kept_part(out)
                        if out is None or len(out) < 4:
                            continue
                    dd = self.mean_displacement(out, pts)
                    if dd < best_d:
                        best, best_d = out, dd
                if best is not None and best_d <= tol:
                    return best, k
        finally:
            self.learned_eps, self.merge_frac, self.orientation = eps0, merge0, orient0
        return pts, -1

    def _worker(self, f):
        """
        FIX: proper error handling — any degenerate polygon (self-intersecting,
        NaN output from the optimizer, collapsed result) now leaves the original
        geometry untouched instead of corrupting the GeoJSON silently.
        """
        geom = f.get('geometry', {})
        if geom.get('type') != 'Polygon':
            return False
        try:
            pts = np.array(geom['coordinates'][0][:-1])
            if len(pts) <= 3:
                return False

            o = pts.mean(0)   # local frame: float32 keeps sub-metre detail on large coordinates
            final_pts, _ = self.regularize_with_fidelity(pts - o, getattr(self, "grid", None))
            final_pts = np.asarray(final_pts, dtype=float) + o

            # Validate: reject collapsed or non-finite outputs
            if len(final_pts) < 4:
                print(f"  Skipped: polygon collapsed to {len(final_pts)} vertices")
                return False
            if not np.all(np.isfinite(final_pts)):
                print("  Skipped: optimizer produced NaN/Inf")
                return False

            final = final_pts.tolist()
            final.append(final[0])          # close the ring
            f['geometry']['coordinates'][0] = final
            return True

        except Exception as e:
            print(f"  Worker error: {e}")
            return False                    # original geometry preserved

    def process_geojson(self, inp, out):
        with open(inp, 'r') as f:
            data = json.load(f)
        with concurrent.futures.ThreadPoolExecutor(max_workers=self.num_threads) as ex:
            results = list(ex.map(self._worker, data['features']))
        print(f"Processed {sum(results)}/{len(results)} features successfully.")
        with open(out, 'w') as f:
            json.dump(data, f)


# ─────────────────────────────────────────────────────────────
# WALL RE-FIT AND CLEAN-UP (last step)
# ─────────────────────────────────────────────────────────────
def _ring_samples(pts, step):
    """points every `step` along the closed ring pts"""
    P = np.vstack([pts, pts[:1]])
    seg = np.linalg.norm(np.diff(P, axis=0), axis=1)
    L = seg.sum()
    n = max(int(np.ceil(L / step)), 8)
    t = np.linspace(0, L, n, endpoint=False)
    cum = np.concatenate([[0], np.cumsum(seg)])
    k = np.clip(np.searchsorted(cum, t, side="right") - 1, 0, len(seg) - 1)
    f = (t - cum[k]) / np.where(seg[k] > 0, seg[k], 1)
    return P[k] + f[:, None] * (P[k + 1] - P[k])


def _walls(P):
    A, B = P, np.roll(P, -1, axis=0)
    D = B - A
    L = np.linalg.norm(D, axis=1)
    U = D / L[:, None]
    return A, D, L, U, np.stack([-U[:, 1], U[:, 0]], axis=1)


def _assign(S, A, D, L, U, g, d_max):
    t = np.einsum("mnk,nk->mn", S[:, None, :] - A[None, :, :], U) / L[None, :]
    closest = A[None, :, :] + np.clip(t, 0, 1)[:, :, None] * D[None, :, :]
    dist = np.linalg.norm(S[:, None, :] - closest, axis=2)
    k = np.argmin(dist, axis=1)
    r = np.arange(len(S))
    ok = (dist[r, k] <= d_max * g) & (t[r, k] > 0) & (t[r, k] < 1)
    return k, ok


def _refit_ring(P, S, g, d_max=2.0, iters=3, min_pts=3, max_deg=5.0, step_deg=0.05):
    """Moves every wall of the ring P along its normal to the mean of the samples S of the
    extracted outline assigned to it (within d_max cells, projecting inside the wall), after
    turning all walls together to the angle that fits the samples best; corners are the
    intersections of consecutive walls."""
    P = np.asarray(P, dtype=float)
    n = len(P)
    if n < 4:
        return P
    for _ in range(iters):
        A, D, L, U, N = _walls(P)
        if np.any(L < 1e-9):
            return P
        k, ok = _assign(S, A, D, L, U, g, d_max)
        covs = [(j, (ok & (k == j)).sum() * np.cov(S[ok & (k == j)].T, bias=True))
                for j in range(n) if (ok & (k == j)).sum() >= min_pts]
        if len(covs) >= 3:
            best, best_e = 0.0, np.inf
            for a in np.radians(np.arange(-max_deg, max_deg + 1e-9, step_deg)):
                Rm = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
                e = sum(float((Rm @ N[j]) @ C @ (Rm @ N[j])) for j, C in covs)
                if e < best_e:
                    best, best_e = a, e
            if best != 0.0:
                c0 = P.mean(0)
                Rm = np.array([[np.cos(best), -np.sin(best)], [np.sin(best), np.cos(best)]])
                P = (P - c0) @ Rm.T + c0
        A, D, L, U, N = _walls(P)
        if np.any(L < 1e-9):
            return P
        k, ok = _assign(S, A, D, L, U, g, d_max)
        c = np.einsum("nk,nk->n", N, A)
        for j in range(n):
            sel = S[ok & (k == j)]
            if len(sel) >= min_pts:
                c[j] = float(np.mean(sel @ N[j]))
        Q = P.copy()
        for j in range(n):
            M = np.array([N[j - 1], N[j]])
            if abs(np.linalg.det(M)) > 1e-6:
                Q[j] = np.linalg.solve(M, [c[j - 1], c[j]])
        P = Q
    return P


def _drop_straight(P, sin_tol=0.05):
    """removes vertices where the outline goes straight on (turn below about 3 degrees)"""
    P = np.asarray(P, dtype=float)
    changed = True
    while changed and len(P) > 4:
        changed = False
        for i in range(len(P)):
            a, b = P[i] - P[i - 1], P[(i + 1) % len(P)] - P[i]
            la, lb = np.linalg.norm(a), np.linalg.norm(b)
            if la < 1e-9 or lb < 1e-9 or (abs(a[0] * b[1] - a[1] * b[0]) / (la * lb) < sin_tol and a @ b > 0):
                P = np.delete(P, i, axis=0)
                changed = True
                break
    return P


def refit_walls(reg, raw, g):
    """Last step of DRP-Net: wall re-fit onto the extracted outline raw, then removal of
    vertices on straight walls. Each is kept only if it gives a valid outline; the re-fit only
    if it does not move the boundary further from the extracted outline."""
    from shapely.geometry import Polygon
    reg = np.asarray(reg, dtype=float)
    try:
        pr, pw = Polygon(reg), Polygon(raw)
        if not (pr.is_valid and pw.is_valid) or pw.length == 0:
            return reg
        Q = _refit_ring(reg, _ring_samples(np.asarray(raw, dtype=float), g / 4.0), g)
        pq = Polygon(Q)
        if (np.all(np.isfinite(Q)) and pq.is_valid and pq.area > 0.5 * pr.area
                and pq.symmetric_difference(pw).area <= pr.symmetric_difference(pw).area + 1e-9):
            reg, pr = Q, pq
        C = _drop_straight(reg)
        pc = Polygon(C)
        if len(C) >= 4 and pc.is_valid and pc.area > 0.95 * pr.area:
            reg = C
    except Exception:
        pass
    return reg


# ─────────────────────────────────────────────────────────────
# ENTRY POINT
# ─────────────────────────────────────────────────────────────
if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser(description="Regularise building footprints with DRP-Net.")
    ap.add_argument("input", help="GeoJSON of extracted footprints (projected CRS)")
    ap.add_argument("output", help="GeoJSON to write")
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--weights", default=os.path.join(here, "weights", "drpnet_weights.pth")
                    if os.path.isdir(os.path.join(here, "weights"))
                    else os.path.join(here, "..", "weights", "drpnet_weights.pth"),
                    help="trained weights (default: the published weights of the paper)")
    ap.add_argument("--rules", default=None,
                    help="training record with the tolerance and loss weights "
                         "(default: drpnet_training.json next to the weights)")
    ap.add_argument("--grid", type=float, default=None,
                    help="raster cell size of the extraction, in CRS units "
                         "(estimated per outline if omitted)")
    ap.add_argument("--fidelity-cells", type=float, default=1.0,
                    help="safeguard limit kappa in cells; <= 0 disables it")
    a = ap.parse_args()

    import json
    if not os.path.exists(a.weights):
        raise SystemExit(f"weights not found: {a.weights}\n"
                         "Train them with DRPNet/experiments/train_drpnet_multicity.py "
                         "(ten cities, as in the paper).")
    rules = a.rules or os.path.join(os.path.dirname(a.weights), "drpnet_training.json")
    reg = UltimateBuildingRegularizer()
    reg.dlss_model.load_state_dict(
        torch.load(a.weights, map_location=reg.device, weights_only=True))
    reg.dlss_model.eval()
    with open(rules) as f:
        r = json.load(f)
    reg.learned_eps = max(r["learned_eps"], reg.eps_floor)
    reg.learned_ortho_weight = r["learned_ortho_weight"]
    reg.learned_fid_weight = r["learned_fid_weight"]
    reg.grid = a.grid
    reg.fidelity_cells = a.fidelity_cells if a.fidelity_cells > 0 else None
    reg.process_geojson(a.input, a.output)
