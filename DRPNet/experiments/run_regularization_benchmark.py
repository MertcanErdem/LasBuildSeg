# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
run_regularization_benchmark.py
===============================
Applies DRP-Net (osmregulirizeai.py) and the reference regularisers of
evaluate_regularization.py to the footprints extracted by LasBuildSeg at one
test site, and scores every output against the OpenStreetMap reference.

Differences from evaluate_regularization.py
  * DRP-Net is run exactly as in osmregulirizeai.py (apply_dlss followed by
    regularize_and_snap: spike pruning, Douglas-Peucker, network, gradient
    optimisation, gravity-axis snapping) with trained weights; a polygon for
    which the regulariser fails keeps its raw geometry and is counted.
  * Two ablations: the network alone, and the optimisation + snapping
    without the network.
  * Geometry is reprojected to the local UTM zone so that distances are in
    metres (the extraction outputs are in Web Mercator).
  * Collinear raster-staircase vertices are removed from the raw input
    before any method is applied, so vertex counts are comparable.
  * Orientation error with respect to the reference outline and scene-level
    IoU / precision / recall / F1 (Eqs. 11-14 of the paper) are added.
  * Max tangent angle error (Girard et al., 2021) and the vertex-count ratio
    N-ratio (Zorzi et al., 2022) per matched polygon.
  * Every method's outputs are written to all_methods.gpkg, so new measures
    can be computed later without running the regularisers again.

USAGE
-----
python run_regularization_benchmark.py --site hicksdome \
    --pred extracted_buildings.geojson --gt hicksdome_gt.geojson \
    --weights drpnet_weights.pth --rules drpnet_training.json --out results
"""
import argparse, json, os, sys, time, warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import geopandas as gpd
import torch
from shapely.geometry import Polygon, MultiPolygon
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "drpnet"))
import evaluate_regularization as ev
from rescore_mta import Reference, mta as max_tangent_angle_error
from osmregulirizeai import UltimateBuildingRegularizer, refit_walls

torch.set_num_threads(1)


# ── helpers ──────────────────────────────────────────────────────────────
def explode(gdf):
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    gdf = gdf.explode(index_parts=False).reset_index(drop=True)
    return gdf[gdf.geom_type == "Polygon"].reset_index(drop=True)


def clean_raw(poly):
    """Valid polygon with exactly collinear (staircase) vertices removed."""
    p = ev.ensure_valid(poly)
    if p is None:
        return None
    return ev.ensure_valid(p.simplify(1e-6, preserve_topology=True))


def dominant_angle(coords):
    """Length-weighted dominant edge direction modulo 90 deg (radians)."""
    e = np.roll(coords, -1, 0) - coords
    L = np.linalg.norm(e, axis=1)
    ok = L > 1e-9
    if not ok.any():
        return 0.0
    a = np.arctan2(e[ok, 1], e[ok, 0])
    return np.arctan2(np.sum(L[ok] * np.sin(4 * a)),
                      np.sum(L[ok] * np.cos(4 * a))) / 4.0


def orientation_error_deg(pred, gt):
    """Length-weighted mean deviation (deg, 0-45) of predicted edges from
    the dominant axes of the reference outline."""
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


def scene_scores(polys, gt_union):
    polys = [p for p in polys if p is not None and not p.is_empty]
    if not polys:
        return dict(iou=0.0, precision=0.0, recall=0.0, f1=0.0)
    A = unary_union(polys)
    inter = A.intersection(gt_union).area
    P = inter / A.area
    R = inter / gt_union.area
    return dict(iou=inter / A.union(gt_union).area, precision=P, recall=R,
                f1=2 * P * R / (P + R + 1e-12))


# ── DRP-Net, as in osmregulirizeai.py ────────────────────────────────────
class DRPNet:
    def __init__(self, weights, rules):
        self.reg = UltimateBuildingRegularizer()
        self.reg.device = torch.device("cpu")
        self.reg.dlss_model = self.reg.dlss_model.to("cpu")
        self.reg.dlss_model.load_state_dict(torch.load(weights, map_location="cpu"))
        self.reg.dlss_model.eval()
        with open(rules) as f:
            r = json.load(f)
        self.orig_eps = r["learned_eps"]          # corpus rule without the floor
        self.reg.learned_eps = max(r["learned_eps"], self.reg.eps_floor)
        self.reg.learned_ortho_weight = r["learned_ortho_weight"]
        self.reg.learned_fid_weight = r["learned_fid_weight"]
        self.failures = {"full": 0, "network_only": 0, "optimisation_only": 0,
                         "original_settings": 0, "proxy_tuned": 0, "no_safeguard": 0,
                         "no_cap": 0, "no_refit": 0}
        self.steps = {}       # mode -> {relaxation step: count}; -1 = kept extracted outline
        self.grid = None      # raster cell size in metres; estimated per outline if None

    def _wrap(self, poly, pts, mode):
        if pts is None or len(pts) < 4 or not np.all(np.isfinite(pts)):
            self.failures[mode] += 1
            return poly
        out = ev.ensure_valid(Polygon(pts, [i.coords for i in poly.interiors]))
        if out is None or out.area < 0.05 * poly.area:
            self.failures[mode] += 1
            return poly
        return out

    def run(self, poly, mode="full"):
        if poly is None:
            return None
        pts = np.asarray(poly.exterior.coords)[:-1]
        if len(pts) <= 3:
            return poly
        # Work in a local frame so float32 does not lose sub-metre detail
        # on large projected coordinates.
        o = pts.mean(0)
        # Every DRP-Net variant keeps the grid-capped tolerances and the final wall re-fit
        # unless it is the variant without them ("no_cap", "no_refit"); "network_only" is the
        # bare network output. The first four ablations run without the safeguard.
        g = self.grid if self.grid else self.reg.estimate_grid(pts)
        saved_cap, saved_refit = self.reg.cap_cells, self.reg.refit_walls
        if mode == "no_cap":
            self.reg.cap_cells = None
        if mode == "no_refit":
            self.reg.refit_walls = False
        direct = mode in ("no_safeguard", "original_settings", "proxy_tuned", "optimisation_only")
        if direct:
            self.reg._g = g
        try:
            if mode in ("full", "before_fixes", "no_cap", "no_refit") or mode.startswith("safeguard_"):
                saved = (self.reg.fidelity_cells, self.reg.orientation,
                         self.reg.judge_kept_part)
                if mode.startswith("safeguard_"):
                    self.reg.fidelity_cells = float(mode.split("_")[1])
                if mode == "before_fixes":      # edge-based direction, whole-outline judgement
                    self.reg.orientation, self.reg.judge_kept_part = "edges", False
                try:
                    out, step = self.reg.regularize_with_fidelity(pts - o, g)
                finally:
                    (self.reg.fidelity_cells, self.reg.orientation,
                     self.reg.judge_kept_part) = saved
                c = self.steps.setdefault(mode, {})
                c[step] = c.get(step, 0) + 1
                self.failures.setdefault(mode, 0)
            elif mode == "no_safeguard":
                out = self.reg.regularize_and_snap(self.reg.apply_dlss(pts - o))
            elif mode == "network_only":
                out = self.reg.apply_dlss(pts - o)
            elif mode == "original_settings":   # osmregulirizeai.py as first written
                saved = (self.reg.consolidate_corners, self.reg.learned_eps,
                         self.reg.merge_frac, self.reg.orientation)
                self.reg.consolidate_corners = False
                self.reg.learned_eps, self.reg.merge_frac = self.orig_eps, 0.15
                self.reg.orientation = "edges"
                try:
                    out = self.reg.regularize_and_snap(self.reg.apply_dlss(pts - o))
                finally:
                    (self.reg.consolidate_corners, self.reg.learned_eps,
                     self.reg.merge_frac, self.reg.orientation) = saved
            elif mode == "proxy_tuned":         # tolerances selected on the OSM proxy
                saved = (self.reg.learned_eps, self.reg.merge_frac)
                self.reg.learned_eps, self.reg.merge_frac = 0.02, 0.02
                try:
                    out = self.reg.regularize_and_snap(self.reg.apply_dlss(pts - o))
                finally:
                    self.reg.learned_eps, self.reg.merge_frac = saved
            else:
                out = self.reg.regularize_and_snap(pts - o)
            if direct and self.reg.refit_walls:
                out = refit_walls(out, pts - o, g)
            out = np.asarray(out, dtype=float) + o
        except Exception:
            out = None
        finally:
            self.reg.cap_cells, self.reg.refit_walls = saved_cap, saved_refit
            self.reg._g = None
        return self._wrap(poly, out, mode)


def build_methods(drp):
    return [
        ("Raw input",          lambda p: p),
        ("Douglas-Peucker",    ev.reg_douglas_peucker),
        ("Visvalingam-Whyatt", ev.reg_visvalingam),
        ("Convex hull",        ev.reg_convex_hull),
        ("Min. bounding rect.", ev.reg_min_bounding_rect),
        ("Axis-grid snap",     ev.reg_axis_grid_snap),
        ("Right-angle ortho.", ev.reg_right_angle_ortho),
        ("Edge collapse",      ev.reg_edge_collapse),
        ("DRP-Net: network only",      lambda p: drp.run(p, "network_only")),
        ("DRP-Net: optimisation only", lambda p: drp.run(p, "optimisation_only")),
        ("DRP-Net: original settings", lambda p: drp.run(p, "original_settings")),
        ("DRP-Net: proxy-tuned tolerances", lambda p: drp.run(p, "proxy_tuned")),
        ("DRP-Net: no safeguard", lambda p: drp.run(p, "no_safeguard")),
        ("DRP-Net: no cap",       lambda p: drp.run(p, "no_cap")),
        ("DRP-Net: no re-fit",    lambda p: drp.run(p, "no_refit")),
        ("DRP-Net: safeguard 0.5 cell", lambda p: drp.run(p, "safeguard_0.5")),
        ("DRP-Net: safeguard 2 cells",  lambda p: drp.run(p, "safeguard_2")),
        ("DRP-Net",            lambda p: drp.run(p, "full")),
    ]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--pred", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--weights", required=True)
    ap.add_argument("--rules", required=True)
    ap.add_argument("--out", default="results")
    ap.add_argument("--grid", type=float, default=None,
                    help="raster cell size of the extraction run, in metres")
    a = ap.parse_args()
    out = os.path.join(a.out, a.site)
    os.makedirs(out, exist_ok=True)

    pred = explode(gpd.read_file(a.pred))
    gt = explode(gpd.read_file(a.gt))
    utm = pred.estimate_utm_crs()
    pred, gt = pred.to_crs(utm), gt.to_crs(utm)
    from shapely import force_2d          # some references carry Z coordinates
    pred["geometry"] = force_2d(pred.geometry.values)
    gt["geometry"] = force_2d(gt.geometry.values)
    gt["geometry"] = [ev.ensure_valid(g) for g in gt.geometry]
    gt = gt[gt.geometry.notna()].reset_index(drop=True)
    pred["geometry"] = [clean_raw(g) for g in pred.geometry]
    pred = pred[pred.geometry.notna()].reset_index(drop=True)
    print(f"[{a.site}] {len(pred)} extracted, {len(gt)} reference, CRS {utm.to_epsg()}")

    pairs = ev.match_polygons(pred, gt)
    mta_ref = Reference(gt.geometry)        # all reference outlines, as in Girard et al.
    match = {pi: (gi, m) for pi, gi, m in pairs}
    gt_union = unary_union(list(gt.geometry))

    drp = DRPNet(a.weights, a.rules)
    drp.grid = a.grid
    mta_step = 0.1 * (a.grid if a.grid else 1.0)   # 0.1 cell, as in Girard et al.
    methods = build_methods(drp)
    records, scene, outputs = [], [], {}
    for name, fn in methods:
        t_total, res = 0.0, []
        for i, p in enumerate(pred.geometry):
            t0 = time.perf_counter()
            try:
                q = fn(p)
            except Exception:
                q = p
            q = ev.ensure_valid(q) if q is not None else None
            dt = (time.perf_counter() - t0) * 1000
            t_total += dt
            res.append(q)
            if i in match:
                g = gt.geometry.iloc[match[i][0]]
                m = ev.compute_all_metrics(q, g)
                # complexity-aware IoU (Zorzi et al., 2022): IoU scaled down by the
                # relative difference in vertex count from the reference outline
                n_gt = len(np.asarray(g.exterior.coords)) - 1
                n_pr = m["n_verts"] if q is not None else 0
                rd = abs(n_pr - n_gt) / (n_pr + n_gt) if n_pr + n_gt else 1.0
                m.update(method=name, pred_idx=i, gt_idx=match[i][0],
                         match_iou=match[i][1], time_ms=dt,
                         orient_err_deg=orientation_error_deg(q, g),
                         gt_verts=n_gt, ciou=m["iou"] * (1 - rd),
                         n_ratio=n_pr / n_gt if n_gt else np.nan,
                         mta_deg=max_tangent_angle_error(q, mta_ref, mta_step))
                records.append(m)
        s = scene_scores(res, gt_union)
        s.update(method=name, n_polygons=sum(r is not None for r in res),
                 total_time_s=t_total / 1000)
        scene.append(s)
        outputs[name] = res
        print(f"  {name:28s} scene IoU {s['iou']:.4f}  ({t_total/1000:.1f}s)")

    df = pd.DataFrame(records)
    df.insert(0, "site", a.site)
    df.to_csv(os.path.join(out, "per_polygon.csv"), index=False)
    sc = pd.DataFrame(scene); sc.insert(0, "site", a.site)
    sc.to_csv(os.path.join(out, "scene.csv"), index=False)

    # geometries for the qualitative figures
    keep = ["Raw input", "Douglas-Peucker", "Min. bounding rect.",
            "Right-angle ortho.", "DRP-Net"]
    for name in keep:
        g = gpd.GeoDataFrame({"src": range(len(pred))},
                             geometry=outputs[name], crs=utm)
        g = g[g.geometry.notna()]
        g.to_file(os.path.join(out, "polygons.gpkg"),
                  layer=name.replace(" ", "_").replace(".", ""), driver="GPKG")
    gt.to_file(os.path.join(out, "polygons.gpkg"), layer="reference", driver="GPKG")
    # every method, for rescoring without running the regularisers again
    allp = os.path.join(out, "all_methods.gpkg")
    if os.path.exists(allp):
        os.remove(allp)
    for name, res in outputs.items():
        g = gpd.GeoDataFrame({"src": range(len(pred))}, geometry=res, crs=utm)
        g = g[g.geometry.notna()]
        g.to_file(allp, layer=name, driver="GPKG")
    gt.to_file(allp, layer="reference", driver="GPKG")
    pd.DataFrame([(pi, gi, m) for pi, gi, m in pairs],
                 columns=["pred_idx", "gt_idx", "match_iou"]).to_csv(
        os.path.join(out, "matches.csv"), index=False)

    info = {"site": a.site, "n_extracted": len(pred), "n_reference": len(gt),
            "n_matched": len(pairs), "utm_epsg": utm.to_epsg(),
            "drpnet_fallbacks": drp.failures,
            "safeguard_steps": {m: {str(k): v for k, v in c.items()}
                                for m, c in drp.steps.items()}}
    with open(os.path.join(out, "info.json"), "w") as f:
        json.dump(info, f, indent=1)
    print(json.dumps(info))


if __name__ == "__main__":
    main()
