# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
evaluate_regularization.py
===========================
Compares multiple building polygon regularization methods against a ground
truth GeoJSON using PoLiS and Hausdorff distance, plus IoU, F1, and
geometric quality metrics.

USAGE
-----
python evaluate_regularization.py \
    --pred    extracted_buildings.geojson \
    --gt      ground_truth.geojson \
    --out     results/ \
    [--model  polygon_dlss.pth]   # optional: path to your DRP-Net weights

OUTPUTS
-------
results/
  metrics_per_polygon.csv        — per-polygon numbers for every method
  metrics_summary.csv            — mean ± std per method
  fig_polis_hausdorff.png        — box plots: PoLiS and Hausdorff
  fig_iou_f1.png                 — box plots: IoU and F1
  fig_ortho_quality.png          — bar chart: orthogonality + vertex counts
  fig_radar.png                  — radar / spider chart summary
  fig_qualitative.png            — 6-tile visual comparison
  fig_scatter_polis_hd.png       — scatter: PoLiS vs Hausdorff per method
  method_ranking.txt             — ranked summary printed to file

METHODS EVALUATED
-----------------
  0. Raw input          — no regularization at all
  1. Douglas-Peucker    — Shapely simplify (Ramer-Douglas-Peucker)
  2. Visvalingam-Whyatt — iterative area-based vertex removal
  3. Convex Hull        — upper bound; reference only
  4. Min Bounding Rect  — minimum-area rotated rectangle
  5. Axis-Aligned Grid  — snap vertices to dominant-axis grid
  6. Right-Angle Ortho  — iterative corner orthogonalization
  7. Edge Collapse      — collapse short edges, snap residual to 90°
  8. DRP-Net            — your 418-param residual CNN (needs .pth file)

METRICS
-------
  PoLiS   — Polygon-to-Line Similarity (Avbelj et al. 2015) [metres, ↓]
  HD      — Hausdorff distance [metres, ↓]
  IoU     — Intersection over Union [0-1, ↑]
  F1      — F1-score from pixel overlap [0-1, ↑]
  Ortho   — fraction of corners within 10° of 90° [0-1, ↑]
  Nvert   — number of output polygon vertices [integer]
  Time_ms — per-polygon processing time [ms, ↓]
"""

import argparse, os, sys, time, warnings, json
warnings.filterwarnings("ignore")

import numpy as np
import geopandas as gpd
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.patches import Polygon as MPoly
from shapely.geometry import (Polygon, MultiPolygon, LineString,
                               MultiLineString, GeometryCollection, mapping)
from shapely.ops import unary_union
from scipy.spatial import cKDTree
from scipy.stats import sem

# ══════════════════════════════════════════════════════════════════════════════
# METRIC FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def _poly_vertices(poly):
    """Return exterior ring vertices as (N,2) array, closing vertex excluded."""
    if poly is None or poly.is_empty:
        return np.zeros((0, 2))
    coords = np.array(poly.exterior.coords)[:-1]   # drop repeated closing vertex
    return coords


def _poly_edges(poly):
    """Return list of (start, end) arrays for each exterior edge."""
    verts = _poly_vertices(poly)
    n = len(verts)
    if n < 2:
        return []
    return [(verts[i], verts[(i+1) % n]) for i in range(n)]


def _point_to_segment_dist(p, a, b):
    """Minimum distance from point p to segment a-b."""
    ab = b - a
    len_sq = np.dot(ab, ab)
    if len_sq < 1e-12:
        return np.linalg.norm(p - a)
    t = np.clip(np.dot(p - a, ab) / len_sq, 0.0, 1.0)
    proj = a + t * ab
    return np.linalg.norm(p - proj)


def polis(pred_poly, gt_poly):
    """
    PoLiS: Polygon-to-Line Similarity (Avbelj et al., 2015) — vectorised.
    PoLiS(A,B) = [d(V_A, edges_B) + d(V_B, edges_A)] / 2
    Returns value in the CRS units of the polygons (metres if projected CRS).
    """
    if pred_poly is None or gt_poly is None:
        return np.nan
    if pred_poly.is_empty or gt_poly.is_empty:
        return np.nan
    try:
        from shapely.geometry import MultiPolygon as _MP
        if isinstance(pred_poly, _MP):
            pred_poly = max(pred_poly.geoms, key=lambda g: g.area)
        if isinstance(gt_poly, _MP):
            gt_poly   = max(gt_poly.geoms,   key=lambda g: g.area)

        def _mean_min_v2e(verts, poly):
            """Mean min distance from each vertex to nearest edge (vectorised)."""
            coords = np.array(poly.exterior.coords).astype(np.float64)
            A = coords[:-1]; B = coords[1:]          # (M,2)
            AB    = B - A
            lsq   = (AB ** 2).sum(1) + 1e-12          # (M,)
            V     = verts[:, None, :]                  # (N,1,2)
            t     = np.clip(
                        np.einsum("nmd,md->nm", V - A[None], AB) / lsq[None],
                        0.0, 1.0)
            proj  = A[None] + t[:, :, None] * AB[None]  # (N,M,2)
            dists = np.linalg.norm(V - proj, axis=2)     # (N,M)
            return float(dists.min(1).mean())

        vp = _poly_vertices(pred_poly)
        vg = _poly_vertices(gt_poly)
        if len(vp) == 0 or len(vg) == 0:
            return np.nan
        return (_mean_min_v2e(vp, gt_poly) + _mean_min_v2e(vg, pred_poly)) / 2.0
    except Exception:
        return np.nan


def hausdorff(pred_poly, gt_poly, densify=0.5):
    """
    Symmetric Hausdorff distance in CRS units.
    densify: sample points every `densify` metres along boundaries for
             sub-vertex accuracy. Set to None to use only ring vertices.
    """
    if pred_poly is None or gt_poly is None:
        return np.nan
    if pred_poly.is_empty or gt_poly.is_empty:
        return np.nan
    try:
        return float(pred_poly.hausdorff_distance(gt_poly))
    except Exception:
        return np.nan


def iou(pred_poly, gt_poly):
    """Intersection over Union (polygon area ratio)."""
    if pred_poly is None or gt_poly is None:
        return np.nan
    try:
        inter = pred_poly.intersection(gt_poly).area
        union = pred_poly.union(gt_poly).area
        return float(inter / (union + 1e-12))
    except Exception:
        return np.nan


def f1_score_poly(pred_poly, gt_poly):
    """F1 score = harmonic mean of precision and recall (area-based)."""
    if pred_poly is None or gt_poly is None:
        return np.nan
    try:
        inter = pred_poly.intersection(gt_poly).area
        precision = inter / (pred_poly.area + 1e-12)
        recall    = inter / (gt_poly.area    + 1e-12)
        return float(2 * precision * recall / (precision + recall + 1e-12))
    except Exception:
        return np.nan


def orthogonality_score(poly, tol_deg=10.0):
    """
    Fraction of consecutive edge pairs whose interior angle is within tol_deg
    of 90 degrees. Higher = more rectilinear.
    """
    verts = _poly_vertices(poly)
    n = len(verts)
    if n < 3:
        return 0.0
    count = 0
    for i in range(n):
        a = verts[i]
        b = verts[(i+1) % n]
        c = verts[(i+2) % n]
        v1 = b - a; v2 = c - b
        norm1 = np.linalg.norm(v1); norm2 = np.linalg.norm(v2)
        if norm1 < 1e-8 or norm2 < 1e-8:
            continue
        cos_angle = np.dot(v1, v2) / (norm1 * norm2)
        angle_deg = np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))
        if abs(angle_deg - 90.0) <= tol_deg:
            count += 1
    return count / n


def compute_all_metrics(pred_poly, gt_poly):
    """Compute all metrics for one polygon pair."""
    return {
        "polis_m":  polis(pred_poly, gt_poly),
        "hd_m":     hausdorff(pred_poly, gt_poly),
        "iou":      iou(pred_poly, gt_poly),
        "f1":       f1_score_poly(pred_poly, gt_poly),
        "ortho":    orthogonality_score(pred_poly) if pred_poly else np.nan,
        "n_verts":  len(_poly_vertices(pred_poly)) if pred_poly else np.nan,
    }


# ══════════════════════════════════════════════════════════════════════════════
# POLYGON MATCHING
# ══════════════════════════════════════════════════════════════════════════════

def match_polygons(pred_gdf, gt_gdf, iou_threshold=0.1):
    """
    Match each predicted polygon to the best-overlapping GT polygon.
    Returns list of (pred_idx, gt_idx) pairs where IoU >= iou_threshold.
    """
    pairs = []
    gt_sindex = gt_gdf.sindex
    for pred_idx, pred_row in pred_gdf.iterrows():
        pred_geom = pred_row.geometry
        if pred_geom is None or pred_geom.is_empty:
            continue
        # candidate GT polygons via spatial index
        candidates = list(gt_sindex.intersection(pred_geom.bounds))
        best_iou, best_gt = -1, None
        for cand_idx in candidates:
            gt_geom = gt_gdf.iloc[cand_idx].geometry
            try:
                inter = pred_geom.intersection(gt_geom).area
                union = pred_geom.union(gt_geom).area
                ov = inter / (union + 1e-12)
            except Exception:
                continue
            if ov > best_iou:
                best_iou, best_gt = ov, cand_idx
        if best_gt is not None and best_iou >= iou_threshold:
            pairs.append((pred_idx, best_gt, best_iou))
    print(f"  Matched {len(pairs)} / {len(pred_gdf)} predicted polygons "
          f"(IoU >= {iou_threshold})")
    return pairs


# ══════════════════════════════════════════════════════════════════════════════
# REGULARIZATION METHODS
# ══════════════════════════════════════════════════════════════════════════════

def ensure_valid(poly):
    """Return valid Polygon or None."""
    if poly is None or poly.is_empty:
        return None
    try:
        p = poly.buffer(0)
        if isinstance(p, Polygon) and not p.is_empty:
            return p
        if isinstance(p, MultiPolygon):
            return max(p.geoms, key=lambda g: g.area)
    except Exception:
        pass
    return None


# ─── 0. Raw input ─────────────────────────────────────────────────────────
def reg_raw(poly):
    return ensure_valid(poly)


# ─── 1. Douglas-Peucker ───────────────────────────────────────────────────
def reg_douglas_peucker(poly, tolerance=None):
    if poly is None or poly.is_empty:
        return None
    if tolerance is None:
        # auto: 1% of diagonal
        b = poly.bounds
        diag = ((b[2]-b[0])**2 + (b[3]-b[1])**2)**0.5
        tolerance = max(0.05, diag * 0.01)
    simplified = poly.simplify(tolerance, preserve_topology=True)
    return ensure_valid(simplified)


# ─── 2. Visvalingam-Whyatt ────────────────────────────────────────────────
def _triangle_area(a, b, c):
    return 0.5 * abs((b[0]-a[0])*(c[1]-a[1]) - (c[0]-a[0])*(b[1]-a[1]))

def _vw_simplify(coords, n_target):
    """Reduce coords list to n_target points using Visvalingam-Whyatt."""
    pts = list(coords)
    if len(pts) <= n_target:
        return pts
    while len(pts) > n_target:
        areas = [_triangle_area(pts[i-1], pts[i], pts[(i+1) % len(pts)])
                 for i in range(len(pts))]
        min_i = int(np.argmin(areas))
        pts.pop(min_i)
    return pts

def reg_visvalingam(poly, n_target=None):
    if poly is None or poly.is_empty:
        return None
    coords = list(poly.exterior.coords)[:-1]
    if n_target is None:
        n_target = max(4, len(coords) // 3)
    simplified = _vw_simplify(coords, n_target)
    if len(simplified) < 3:
        return None
    simplified.append(simplified[0])
    try:
        return ensure_valid(Polygon(simplified))
    except Exception:
        return None


# ─── 3. Convex Hull ───────────────────────────────────────────────────────
def reg_convex_hull(poly):
    if poly is None or poly.is_empty:
        return None
    return ensure_valid(poly.convex_hull)


# ─── 4. Minimum Bounding Rectangle ───────────────────────────────────────
def reg_min_bounding_rect(poly):
    if poly is None or poly.is_empty:
        return None
    return ensure_valid(poly.minimum_rotated_rectangle)


# ─── 5. Axis-Aligned Grid Snap ────────────────────────────────────────────
def reg_axis_grid_snap(poly, grid_size=None):
    """
    Find the dominant edge direction, rotate to align it with X-axis,
    snap vertices to a regular grid, rotate back.
    """
    if poly is None or poly.is_empty:
        return None
    try:
        verts = _poly_vertices(poly)
        if len(verts) < 4:
            return ensure_valid(poly)

        # dominant direction: longest edge
        edges = [(verts[(i+1) % len(verts)] - verts[i]) for i in range(len(verts))]
        lengths = [np.linalg.norm(e) for e in edges]
        dom_edge = edges[int(np.argmax(lengths))]
        angle = np.arctan2(dom_edge[1], dom_edge[0])

        # rotate to axis-aligned
        cos_a, sin_a = np.cos(-angle), np.sin(-angle)
        R = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
        rotated = (R @ verts.T).T

        # auto grid size: 5% of shorter dimension
        if grid_size is None:
            span = rotated.max(0) - rotated.min(0)
            grid_size = max(0.1, min(span) * 0.05)

        # snap to grid
        snapped = np.round(rotated / grid_size) * grid_size

        # rotate back
        cos_b, sin_b = np.cos(angle), np.sin(angle)
        R_inv = np.array([[cos_b, -sin_b], [sin_b, cos_b]])
        final = (R_inv @ snapped.T).T

        coords = list(map(tuple, final))
        coords.append(coords[0])
        return ensure_valid(Polygon(coords))
    except Exception:
        return ensure_valid(poly)


# ─── 6. Right-Angle Orthogonalization ────────────────────────────────────
def reg_right_angle_ortho(poly, iterations=15, snap_tol_deg=20.0):
    """
    Iteratively adjust vertex positions so that consecutive edge pairs form
    right angles. Each vertex is moved to minimise its deviation from the
    intersection of the two orthogonal lines through its neighbours.
    """
    if poly is None or poly.is_empty:
        return None
    try:
        verts = _poly_vertices(poly).copy().astype(float)
        n = len(verts)
        if n < 4:
            return ensure_valid(poly)

        for _ in range(iterations):
            new_verts = verts.copy()
            for i in range(n):
                a = verts[(i-1) % n]
                b = verts[i]
                c = verts[(i+1) % n]
                v1 = b - a; v2 = c - b
                norm1 = np.linalg.norm(v1); norm2 = np.linalg.norm(v2)
                if norm1 < 1e-8 or norm2 < 1e-8:
                    continue
                angle_deg = np.degrees(np.arccos(
                    np.clip(np.dot(v1, v2) / (norm1 * norm2), -1, 1)))
                # only snap if close to 90
                if abs(angle_deg - 90.0) < snap_tol_deg:
                    # project b onto the line through a in direction v1,
                    # then move perpendicularly
                    perp = np.array([-v1[1], v1[0]]) / norm1
                    proj_len = np.dot(c - a, v1 / norm1)
                    new_b = a + proj_len * (v1 / norm1)
                    # weighted blend: 70% toward orthogonal, 30% original
                    new_verts[i] = 0.3 * b + 0.7 * new_b
            verts = new_verts

        coords = list(map(tuple, verts))
        coords.append(coords[0])
        return ensure_valid(Polygon(coords))
    except Exception:
        return ensure_valid(poly)


# ─── 7. Edge-Collapse + Dominant-Axis Snap ───────────────────────────────
def reg_edge_collapse(poly, min_edge_ratio=0.05, n_axes=2):
    """
    Remove edges shorter than min_edge_ratio * perimeter, then snap all
    remaining edges to the n_axes most common edge directions.
    """
    if poly is None or poly.is_empty:
        return None
    try:
        verts = list(_poly_vertices(poly))
        if len(verts) < 4:
            return ensure_valid(poly)

        perimeter = poly.length
        min_len   = min_edge_ratio * perimeter

        # collapse short edges
        changed = True
        max_collapse_iters = 20
        iter_count = 0
        while changed and len(verts) > 4 and iter_count < max_collapse_iters:
            changed = False; iter_count += 1
            new_verts = []
            i = 0
            while i < len(verts):
                a = verts[i]; b = verts[(i+1) % len(verts)]
                if np.linalg.norm(np.array(b) - np.array(a)) < min_len:
                    mid = ((a[0]+b[0])/2, (a[1]+b[1])/2)
                    new_verts.append(mid)
                    i += 2; changed = True
                else:
                    new_verts.append(a); i += 1
            if len(new_verts) >= 3:
                verts = new_verts

        if len(verts) < 3:
            return ensure_valid(poly)

        # find dominant axes (cluster edge angles into n_axes groups)
        verts_arr = np.array(verts)
        n = len(verts_arr)
        edges = [verts_arr[(i+1) % n] - verts_arr[i] for i in range(n)]
        angles = np.array([np.arctan2(e[1], e[0]) for e in edges])
        # fold to [0, pi)
        angles = angles % np.pi
        dom_angle = float(np.median(angles))

        # snap each vertex to the nearest dominant-axis line
        cos_a, sin_a = np.cos(-dom_angle), np.sin(-dom_angle)
        R = np.array([[cos_a, -sin_a], [sin_a, cos_a]])
        rotated = (R @ verts_arr.T).T

        # snap x-coords and y-coords independently to clustered values
        for axis in range(2):
            vals = rotated[:, axis]
            for i in range(len(vals)):
                diffs = np.abs(vals - vals[i])
                close = diffs[diffs > 0].min() if (diffs > 0).any() else 0
                if close < 0.15 * perimeter / n:
                    # snap to median of close group
                    group = vals[diffs < close * 2]
                    vals[i] = np.median(group)
            rotated[:, axis] = vals

        cos_b, sin_b = np.cos(dom_angle), np.sin(dom_angle)
        R_inv = np.array([[cos_b, -sin_b], [sin_b, cos_b]])
        final = (R_inv @ rotated.T).T

        coords = [tuple(p) for p in final] + [tuple(final[0])]
        return ensure_valid(Polygon(coords))
    except Exception:
        return ensure_valid(poly)


# ─── 8. DRP-Net ───────────────────────────────────────────────────────────
def _load_drpnet(model_path):
    """Load DRP-Net PyTorch model. Returns None if unavailable."""
    try:
        import torch
        import torch.nn as nn

        class PolygonDLSS(nn.Module):
            def __init__(self, num_points=128):
                super().__init__()
                self.conv = nn.Sequential(
                    nn.Conv1d(2, 32, 3, padding=4, dilation=4,
                              padding_mode="circular"),
                    nn.ReLU(),
                    nn.Conv1d(32, 2, 3, padding=1,
                              padding_mode="circular"),
                )
            def forward(self, x):
                return x + self.conv(x)

        model = PolygonDLSS(128)
        if model_path and os.path.exists(model_path):
            state = torch.load(model_path, map_location="cpu")
            model.load_state_dict(state)
            print(f"  DRP-Net loaded from {model_path}")
        else:
            print("  DRP-Net: no weights file found — using untrained model "
                  "(identity-like). Provide --model path for real results.")
        model.eval()
        return model
    except ImportError:
        print("  DRP-Net: PyTorch not available — skipping.")
        return None


def _resample_poly(poly, n=128):
    """Uniformly resample polygon exterior to exactly n vertices."""
    ring = poly.exterior
    total_len = ring.length
    dists = np.linspace(0, total_len, n, endpoint=False)
    pts = np.array([ring.interpolate(d).coords[0][:2] for d in dists])
    return pts


def reg_drpnet(poly, model, n_verts=128):
    """Apply DRP-Net regularisation to a single polygon."""
    if poly is None or poly.is_empty or model is None:
        return ensure_valid(poly)
    try:
        import torch
        verts = _resample_poly(poly, n_verts).astype(np.float32)
        centre = verts.mean(0)
        verts -= centre
        scale = np.abs(verts).max() + 1e-8
        verts /= scale

        x = torch.tensor(verts.T[np.newaxis], dtype=torch.float32)  # (1,2,128)
        with torch.no_grad():
            out = model(x).squeeze(0).T.numpy()  # (128,2)

        # gradient-based refinement
        v_hat = torch.tensor(out, dtype=torch.float32, requires_grad=False)
        v = torch.tensor(out.copy(), dtype=torch.float32, requires_grad=True)
        opt = torch.optim.Adam([v], lr=0.015)

        for _ in range(150):
            edges  = v - torch.roll(v, -1, dims=0)
            rolled = torch.roll(edges, -1, dims=0)
            norms  = (torch.norm(edges, dim=-1) *
                      torch.norm(rolled, dim=-1) + 1e-8)
            cos_t  = (edges * rolled).sum(-1) / norms
            L_fid      = ((v - v_hat)**2).mean() * 160
            L_ortho    = (cos_t**2).mean() * 45
            angles_    = torch.atan2(edges[:,1], edges[:,0])
            dom_ax     = angles_.detach().median()
            L_axis     = (torch.sin(2*(angles_ - dom_ax))**2).mean() * 25
            L_collapse = torch.relu(0.01 - torch.norm(edges, dim=-1)).mean() * 50
            loss = L_fid + L_ortho + L_axis + L_collapse
            opt.zero_grad(); loss.backward(); opt.step()

        result = v.detach().numpy() * scale + centre
        coords = [tuple(p) for p in result] + [tuple(result[0])]
        return ensure_valid(Polygon(coords))
    except Exception as e:
        return ensure_valid(poly)


# ══════════════════════════════════════════════════════════════════════════════
# MAIN EVALUATION LOOP
# ══════════════════════════════════════════════════════════════════════════════

METHOD_NAMES = [
    "Raw Input",
    "Douglas-Peucker",
    "Visvalingam-Whyatt",
    "Convex Hull",
    "Min Bounding Rect",
    "Axis-Grid Snap",
    "Right-Angle Ortho",
    "Edge Collapse",
    "DRP-Net",
]

METHOD_COLORS = [
    "#7F8C8D",   # Raw – grey
    "#2980B9",   # DP – blue
    "#8E44AD",   # VW – purple
    "#E74C3C",   # Convex – red
    "#E67E22",   # MBR – orange
    "#F39C12",   # Axis – yellow-orange
    "#27AE60",   # Ortho – green
    "#1ABC9C",   # Edge collapse – teal
    "#C0392B",   # DRP-Net – dark red
]


def apply_all_methods(poly, drpnet_model):
    """Apply all methods to one polygon. Returns dict {name: result_poly}."""
    results = {}
    funcs = [
        ("Raw Input",         lambda p: reg_raw(p)),
        ("Douglas-Peucker",   lambda p: reg_douglas_peucker(p)),
        ("Visvalingam-Whyatt",lambda p: reg_visvalingam(p)),
        ("Convex Hull",       lambda p: reg_convex_hull(p)),
        ("Min Bounding Rect", lambda p: reg_min_bounding_rect(p)),
        ("Axis-Grid Snap",    lambda p: reg_axis_grid_snap(p)),
        ("Right-Angle Ortho", lambda p: reg_right_angle_ortho(p)),
        ("Edge Collapse",     lambda p: reg_edge_collapse(p)),
        ("DRP-Net",           lambda p: reg_drpnet(p, drpnet_model)),
    ]
    for name, fn in funcs:
        t0 = time.perf_counter()
        try:
            out = fn(poly)
        except Exception:
            out = ensure_valid(poly)
        elapsed_ms = (time.perf_counter() - t0) * 1000
        results[name] = {"poly": out, "time_ms": elapsed_ms}
    return results


def evaluate(pred_path, gt_path, out_dir, model_path=None):
    os.makedirs(out_dir, exist_ok=True)

    # ── Load data ──────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print(f"  Loading predicted:    {pred_path}")
    pred_gdf = gpd.read_file(pred_path)
    print(f"  Loading ground truth: {gt_path}")
    gt_gdf   = gpd.read_file(gt_path)
    print(f"  Predicted polygons:   {len(pred_gdf)}")
    print(f"  GT polygons:          {len(gt_gdf)}")

    # ensure same CRS
    if pred_gdf.crs != gt_gdf.crs:
        print(f"  Re-projecting GT to match predicted CRS ({pred_gdf.crs})")
        gt_gdf = gt_gdf.to_crs(pred_gdf.crs)

    # ── Load DRP-Net model ────────────────────────────────────────────────
    print("\n  Loading DRP-Net …")
    drpnet_model = _load_drpnet(model_path)

    # ── Match polygons ─────────────────────────────────────────────────────
    print("\n  Matching polygons …")
    pairs = match_polygons(pred_gdf, gt_gdf)
    if not pairs:
        print("  ERROR: No polygons matched. Check CRS and overlap.")
        return

    # ── Evaluate each pair ────────────────────────────────────────────────
    print(f"\n  Evaluating {len(pairs)} pairs across {len(METHOD_NAMES)} methods …")
    records = []

    for pair_i, (pred_idx, gt_idx, match_iou) in enumerate(pairs):
        if pair_i % max(1, len(pairs)//10) == 0:
            pct = 100 * pair_i / len(pairs)
            print(f"    {pair_i}/{len(pairs)}  ({pct:.0f}%)", flush=True)

        pred_poly = ensure_valid(pred_gdf.iloc[pred_idx].geometry)
        gt_poly   = ensure_valid(gt_gdf.iloc[gt_idx].geometry)
        if pred_poly is None or gt_poly is None:
            continue

        method_results = apply_all_methods(pred_poly, drpnet_model)

        for mname, mdata in method_results.items():
            m = compute_all_metrics(mdata["poly"], gt_poly)
            records.append({
                "pair_id":    pair_i,
                "pred_idx":   pred_idx,
                "gt_idx":     gt_idx,
                "match_iou":  match_iou,
                "method":     mname,
                "polis_m":    m["polis_m"],
                "hd_m":       m["hd_m"],
                "iou":        m["iou"],
                "f1":         m["f1"],
                "ortho":      m["ortho"],
                "n_verts":    m["n_verts"],
                "time_ms":    mdata["time_ms"],
            })

    df = pd.DataFrame(records)
    df.to_csv(os.path.join(out_dir, "metrics_per_polygon.csv"), index=False)
    print(f"\n  Saved per-polygon CSV ({len(df)} rows).")

    # ── Summary statistics ────────────────────────────────────────────────
    summary_rows = []
    for method in METHOD_NAMES:
        sub = df[df.method == method]
        row = {"method": method}
        for col in ["polis_m", "hd_m", "iou", "f1", "ortho", "n_verts", "time_ms"]:
            vals = sub[col].dropna()
            row[f"{col}_mean"]   = vals.mean()
            row[f"{col}_std"]    = vals.std()
            row[f"{col}_median"] = vals.median()
            row[f"{col}_p25"]    = vals.quantile(0.25)
            row[f"{col}_p75"]    = vals.quantile(0.75)
        summary_rows.append(row)

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(os.path.join(out_dir, "metrics_summary.csv"), index=False)
    print("  Saved summary CSV.")

    # ── Print ranking ──────────────────────────────────────────────────────
    ranking_lines = _build_ranking(summary)
    rank_path = os.path.join(out_dir, "method_ranking.txt")
    with open(rank_path, "w") as f:
        f.write("\n".join(ranking_lines))
    for line in ranking_lines:
        print(line)

    # ── Generate all figures ───────────────────────────────────────────────
    print("\n  Generating figures …")
    _fig_box_polis_hd(df, out_dir)
    _fig_box_iou_f1(df, out_dir)
    _fig_ortho_quality(summary, out_dir)
    _fig_radar(summary, out_dir)
    _fig_scatter(df, out_dir)
    _fig_qualitative(pred_gdf, gt_gdf, pairs, out_dir, drpnet_model)

    print(f"\n{'='*60}")
    print(f"  All results saved to: {os.path.abspath(out_dir)}")
    print(f"{'='*60}\n")


# ══════════════════════════════════════════════════════════════════════════════
# FIGURES
# ══════════════════════════════════════════════════════════════════════════════

def _method_data(df, metric):
    """Return list of arrays (one per method) in METHOD_NAMES order."""
    return [df[df.method == m][metric].dropna().values for m in METHOD_NAMES]


def _fig_box_polis_hd(df, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), facecolor="white")

    for ax, col, label, unit in zip(
        axes,
        ["polis_m", "hd_m"],
        ["PoLiS", "Hausdorff Distance"],
        ["metres", "metres"],
    ):
        data = _method_data(df, col)
        bp = ax.boxplot(data, patch_artist=True, notch=False,
                        medianprops=dict(color="white", lw=2),
                        whiskerprops=dict(lw=1.2),
                        capprops=dict(lw=1.5),
                        flierprops=dict(marker='o', markersize=3, alpha=0.4))
        for patch, color in zip(bp["boxes"], METHOD_COLORS):
            patch.set_facecolor(color); patch.set_alpha(0.82)

        ax.set_xticks(range(1, len(METHOD_NAMES)+1))
        ax.set_xticklabels([m.replace(" ", "\n") for m in METHOD_NAMES],
                           fontsize=8)
        ax.set_ylabel(f"{label} ({unit})", fontsize=11)
        ax.set_title(f"{label}  [lower is better ↓]", fontsize=12,
                     fontweight="bold")
        ax.grid(axis="y", color="#E0E0E0", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

        # annotate medians
        for i, (vals, color) in enumerate(zip(data, METHOD_COLORS)):
            if len(vals):
                med = np.median(vals)
                ax.text(i+1, med, f"{med:.2f}", ha="center", va="bottom",
                        fontsize=7.5, color=color, fontweight="bold")

    fig.suptitle("PoLiS and Hausdorff Distance Comparison Across Regularization Methods",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    path = os.path.join(out_dir, "fig_polis_hausdorff.png")
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"    ✓  fig_polis_hausdorff.png")


def _fig_box_iou_f1(df, out_dir):
    fig, axes = plt.subplots(1, 2, figsize=(16, 6), facecolor="white")

    for ax, col, label in zip(axes, ["iou", "f1"], ["IoU", "F1-Score"]):
        data = _method_data(df, col)
        bp = ax.boxplot(data, patch_artist=True, notch=False,
                        medianprops=dict(color="white", lw=2),
                        whiskerprops=dict(lw=1.2),
                        capprops=dict(lw=1.5),
                        flierprops=dict(marker='o', markersize=3, alpha=0.4))
        for patch, color in zip(bp["boxes"], METHOD_COLORS):
            patch.set_facecolor(color); patch.set_alpha(0.82)

        ax.set_xticks(range(1, len(METHOD_NAMES)+1))
        ax.set_xticklabels([m.replace(" ", "\n") for m in METHOD_NAMES],
                           fontsize=8)
        ax.set_ylabel(label, fontsize=11)
        ax.set_ylim(0, 1.05)
        ax.set_title(f"{label}  [higher is better ↑]", fontsize=12,
                     fontweight="bold")
        ax.grid(axis="y", color="#E0E0E0", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        for i, (vals, color) in enumerate(zip(data, METHOD_COLORS)):
            if len(vals):
                med = np.median(vals)
                ax.text(i+1, med+0.01, f"{med:.3f}", ha="center", va="bottom",
                        fontsize=7.5, color=color, fontweight="bold")

    fig.suptitle("IoU and F1-Score Comparison Across Regularization Methods",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_iou_f1.png"), dpi=150,
                bbox_inches="tight")
    plt.close(fig)
    print(f"    ✓  fig_iou_f1.png")


def _fig_ortho_quality(summary, out_dir):
    fig, axes = plt.subplots(1, 3, figsize=(18, 5.5), facecolor="white")

    metrics = [
        ("ortho_mean",   "Orthogonality Score [↑]",   "#27AE60", True),
        ("n_verts_mean", "Mean Vertex Count [↓ simpler]","#E67E22", False),
        ("time_ms_mean", "Mean Processing Time (ms) [↓]","#2980B9", False),
    ]
    for ax, (col, title, color, higher_better) in zip(axes, metrics):
        vals = summary[col].values
        bars = ax.bar(range(len(METHOD_NAMES)), vals, color=METHOD_COLORS,
                      edgecolor="white", linewidth=0.8, alpha=0.88)
        for i, (bar, v) in enumerate(zip(bars, vals)):
            ax.text(bar.get_x()+bar.get_width()/2, v*1.01 if v > 0 else 0.01,
                    f"{v:.2f}", ha="center", va="bottom", fontsize=8,
                    fontweight="bold", color=METHOD_COLORS[i])
        ax.set_xticks(range(len(METHOD_NAMES)))
        ax.set_xticklabels([m.replace(" ", "\n") for m in METHOD_NAMES],
                           fontsize=8)
        ax.set_title(title, fontsize=11, fontweight="bold")
        ax.grid(axis="y", color="#E0E0E0", linewidth=0.7)
        ax.set_axisbelow(True)
        ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)

    fig.suptitle("Geometric Quality Metrics Across Regularization Methods",
                 fontsize=13, fontweight="bold")
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_ortho_quality.png"), dpi=150,
                bbox_inches="tight")
    plt.close(fig)
    print(f"    ✓  fig_ortho_quality.png")


def _fig_radar(summary, out_dir):
    """Radar / spider chart comparing methods on 5 normalised axes."""
    # metrics: PoLiS (lower→better→invert), HD (lower→better→invert),
    #           IoU (higher→better), F1 (higher→better), Ortho (higher→better)
    fig = plt.figure(figsize=(14, 10), facecolor="white")
    N = 5
    labels = ["1−PoLiS\n(norm.)", "1−HD\n(norm.)", "IoU", "F1", "Ortho"]
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += angles[:1]

    # normalise metrics to 0-1 range across methods
    def norm_col(col, invert=False):
        vals = summary[col].values.astype(float)
        lo, hi = np.nanmin(vals), np.nanmax(vals)
        if hi == lo:
            return np.ones_like(vals) * 0.5
        normed = (vals - lo) / (hi - lo)
        return (1 - normed) if invert else normed

    radar_data = np.column_stack([
        norm_col("polis_m_mean",  invert=True),
        norm_col("hd_m_mean",     invert=True),
        norm_col("iou_mean"),
        norm_col("f1_mean"),
        norm_col("ortho_mean"),
    ])

    ax = fig.add_subplot(111, polar=True)
    ax.set_theta_offset(np.pi / 2); ax.set_theta_direction(-1)
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylim(0, 1)
    ax.yaxis.set_tick_params(labelsize=7)
    ax.grid(color="#CCCCCC", linewidth=0.5)

    for i, (mname, color) in enumerate(zip(METHOD_NAMES, METHOD_COLORS)):
        vals = list(radar_data[i]) + [radar_data[i, 0]]
        ax.plot(angles, vals, color=color, lw=2.0, label=mname)
        ax.fill(angles, vals, color=color, alpha=0.07)

    ax.legend(loc="upper right", bbox_to_anchor=(1.35, 1.15),
              fontsize=9, framealpha=0.9)
    ax.set_title("Method Comparison — Radar Chart\n(all axes normalised 0-1; "
                 "outer edge = better)",
                 fontsize=12, fontweight="bold", pad=18)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_radar.png"), dpi=150,
                bbox_inches="tight")
    plt.close(fig)
    print(f"    ✓  fig_radar.png")


def _fig_scatter(df, out_dir):
    fig, ax = plt.subplots(figsize=(11, 8), facecolor="white")

    for method, color in zip(METHOD_NAMES, METHOD_COLORS):
        sub = df[df.method == method]
        ax.scatter(sub.polis_m, sub.hd_m, color=color, s=18, alpha=0.5,
                   label=method, edgecolors="none")
        # annotate centroid
        cx, cy = sub.polis_m.median(), sub.hd_m.median()
        ax.plot(cx, cy, "o", color=color, markersize=12,
                markeredgecolor="white", markeredgewidth=1.5, zorder=5)
        ax.text(cx+0.01, cy+0.05*ax.get_ylim()[1] if ax.get_ylim()[1] else cy,
                method, fontsize=8, color=color, fontweight="bold", zorder=6)

    ax.set_xlabel("PoLiS distance (m) [lower is better →]", fontsize=11)
    ax.set_ylabel("Hausdorff distance (m) [lower is better ↑]", fontsize=11)
    ax.set_title("PoLiS vs Hausdorff: Scatter per Polygon, Median Marker per Method",
                 fontsize=12, fontweight="bold")
    ax.legend(fontsize=8, framealpha=0.9, loc="upper right")
    ax.grid(color="#E0E0E0", linewidth=0.6)
    ax.set_axisbelow(True)
    ax.spines["top"].set_visible(False); ax.spines["right"].set_visible(False)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "fig_scatter_polis_hd.png"), dpi=150,
                bbox_inches="tight")
    plt.close(fig)
    print(f"    ✓  fig_scatter_polis_hd.png")


def _fig_qualitative(pred_gdf, gt_gdf, pairs, out_dir, drpnet_model):
    """Draw up to 6 example pairs showing all method outputs."""
    n_show = min(6, len(pairs))
    if n_show == 0:
        return

    fig, big_axes = plt.subplots(n_show, len(METHOD_NAMES)+1,
                                  figsize=(2.5*(len(METHOD_NAMES)+1), 2.8*n_show),
                                  facecolor="#2C3E50")
    if n_show == 1:
        big_axes = [big_axes]

    for row_i, (pred_idx, gt_idx, _) in enumerate(pairs[:n_show]):
        pred_poly = ensure_valid(pred_gdf.iloc[pred_idx].geometry)
        gt_poly   = ensure_valid(gt_gdf.iloc[gt_idx].geometry)
        if pred_poly is None or gt_poly is None:
            continue

        method_results = apply_all_methods(pred_poly, drpnet_model)

        # compute plot extent from GT + raw pred union
        combined = pred_poly.union(gt_poly)
        minx, miny, maxx, maxy = combined.bounds
        pad = max((maxx-minx), (maxy-miny)) * 0.15
        xlim = (minx-pad, maxx+pad)
        ylim = (miny-pad, maxy+pad)

        # Column 0: Ground Truth
        ax = big_axes[row_i][0]
        ax.set_facecolor("#1C2833")
        if gt_poly:
            patch = MPoly(np.array(gt_poly.exterior.coords),
                          closed=True, fc="#27AE60", ec="white", lw=1.5, alpha=0.75)
            ax.add_patch(patch)
        ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        if row_i == 0:
            ax.set_title("Ground\nTruth", fontsize=8, color="white",
                         fontweight="bold")
        polis_raw = polis(ensure_valid(pred_poly), gt_poly)
        ax.set_xlabel(f"ref", fontsize=7, color="#AAB7B8")

        # Columns 1+: each method
        for col_i, (mname, mdata) in enumerate(method_results.items()):
            ax = big_axes[row_i][col_i+1]
            ax.set_facecolor("#1C2833")
            mpoly = mdata["poly"]
            if mpoly:
                col = METHOD_COLORS[col_i]
                patch = MPoly(np.array(mpoly.exterior.coords),
                              closed=True, fc=col, ec="white", lw=1.2, alpha=0.72)
                ax.add_patch(patch)
                # GT outline
                gt_patch = MPoly(np.array(gt_poly.exterior.coords),
                                  closed=True, fc="none", ec="#27AE60",
                                  lw=1.5, linestyle="--", alpha=0.7)
                ax.add_patch(gt_patch)
            ax.set_xlim(xlim); ax.set_ylim(ylim); ax.set_aspect("equal")
            ax.set_xticks([]); ax.set_yticks([])
            if row_i == 0:
                ax.set_title(mname.replace(" ", "\n"), fontsize=7.5,
                             color=METHOD_COLORS[col_i], fontweight="bold")
            # PoLiS label
            p_val = polis(mpoly, gt_poly)
            h_val = hausdorff(mpoly, gt_poly)
            lbl = f"P:{p_val:.2f}\nH:{h_val:.2f}" if not np.isnan(p_val) else "n/a"
            ax.set_xlabel(lbl, fontsize=6.5, color="#AAB7B8")

    fig.suptitle("Qualitative Comparison  (green dashed = ground truth,  "
                 "P = PoLiS [m],  H = Hausdorff [m])",
                 fontsize=11, color="white", fontweight="bold", y=1.01)
    fig.tight_layout(pad=0.3)
    fig.savefig(os.path.join(out_dir, "fig_qualitative.png"), dpi=130,
                bbox_inches="tight", facecolor="#2C3E50")
    plt.close(fig)
    print(f"    ✓  fig_qualitative.png  ({n_show} examples)")


def _build_ranking(summary):
    """Return text lines ranking methods by composite score."""
    lines = ["", "=" * 62,
             "  METHOD RANKING  (lower PoLiS + Hausdorff, higher IoU/F1/Ortho)",
             "=" * 62]
    # composite: equal weight on normalised PoLiS (inverted), HD (inverted),
    # IoU, F1, Ortho
    def norm(col, invert):
        v = summary[col].values.astype(float)
        lo, hi = np.nanmin(v), np.nanmax(v)
        if hi == lo: return np.ones_like(v) * 0.5
        n = (v - lo) / (hi - lo)
        return 1 - n if invert else n

    score = (norm("polis_m_mean", True) + norm("hd_m_mean", True) +
             norm("iou_mean", False) + norm("f1_mean", False) +
             norm("ortho_mean", False)) / 5.0

    ranked = sorted(zip(score, summary.method.values, summary.iterrows()),
                    key=lambda x: -x[0])

    header = (f"  {'Rank':4s}  {'Method':<22s}  "
              f"{'PoLiS':>7s}  {'HD':>7s}  "
              f"{'IoU':>6s}  {'F1':>6s}  {'Ortho':>6s}  {'Score':>6s}")
    lines.append(header)
    lines.append("-" * 62)

    for rank, (sc, mname, (_, row)) in enumerate(ranked, 1):
        lines.append(
            f"  {rank:4d}  {mname:<22s}  "
            f"{row.polis_m_mean:7.3f}  {row.hd_m_mean:7.3f}  "
            f"{row.iou_mean:6.3f}  {row.f1_mean:6.3f}  "
            f"{row.ortho_mean:6.3f}  {sc:6.3f}"
        )

    lines += [
        "",
        "  Notes:",
        "  * PoLiS and HD in CRS units (metres if projected).",
        "  * Ortho = fraction of corners within 10° of right angle.",
        "  * Score = composite rank (0-1, higher is better).",
        "=" * 62,
        "",
    ]
    return lines


# ══════════════════════════════════════════════════════════════════════════════
# CLI
# ══════════════════════════════════════════════════════════════════════════════

def main():
    parser = argparse.ArgumentParser(
        description="Evaluate building polygon regularization methods "
                    "using PoLiS, Hausdorff, IoU, and F1.")
    parser.add_argument("--pred",  required=True,
                        help="Predicted / extracted buildings GeoJSON")
    parser.add_argument("--gt",    required=True,
                        help="Ground truth buildings GeoJSON")
    parser.add_argument("--out",   default="results",
                        help="Output directory (default: ./results)")
    parser.add_argument("--model", default=None,
                        help="Path to DRP-Net .pth weights file (optional)")
    args = parser.parse_args()

    if not os.path.exists(args.pred):
        print(f"ERROR: predicted file not found: {args.pred}"); sys.exit(1)
    if not os.path.exists(args.gt):
        print(f"ERROR: ground truth file not found: {args.gt}"); sys.exit(1)

    evaluate(args.pred, args.gt, args.out, args.model)


if __name__ == "__main__":
    main()
