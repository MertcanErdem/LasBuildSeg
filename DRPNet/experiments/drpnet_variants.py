# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
drpnet_variants.py
==================
Runs DRP-Net variants on the extracted outlines of one site (Raw input layer of
<results>/<site>/all_methods.gpkg) and writes <site>__<variant>__k0.shp for score_arcgis.py.

Variants (fixed before any of them was run on a test site):
  V0      DRP-Net as in the paper
  K075    safeguard limit kappa = 0.75 cells instead of 1
  CAPc    grid-capped tolerances: the Douglas-Peucker tolerance (1 % of the perimeter) and the
          wall-merge tolerance of the axis snapping (15 % of the extent) are both capped at c grid
          cells, for c = 1, 2, 3. The staircase of a traced outline is about one cell deep, so
          offsets of several cells are walls, not noise; without the cap a large building can
          lose a wing of several metres while its mean boundary movement stays below one cell.
  REFITx  the wall re-fit of drpnet_refit.py after V0 or after CAP2

    python drpnet_variants.py --results ../results_tuning --site holdout_8county --grid 0.3048006 --out <folder> [--variants V0 CAP2 ...]
"""
import argparse
import os
import sys
import time

import cv2
import geopandas as gpd
import numpy as np
import torch
import torch.optim as optim

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "drpnet"))
import evaluate_regularization as ev
from osmregulirizeai import UltimateBuildingRegularizer
from run_regularization_benchmark import DRPNet
from drpnet_refit import refit_polygon


class CappedRegularizer(UltimateBuildingRegularizer):
    """regularize_and_snap of the paper with the two size-relative tolerances capped at
    cap_cells grid cells (cap_cells = None: unchanged)."""
    cap_cells = None
    grid_m = None
    cap_dp = True            # False: only the wall-merge tolerance is capped
    angle_uncapped = False   # True: direction from the outline simplified with the uncapped tolerance
    spacing_cells = None     # resample to one point per spacing_cells grid cells (at least 128 points)

    def apply_dlss(self, pts):
        """as in the paper, but large outlines get more points: the network is fully convolutional
        (circular padding), so it accepts any number of points; 128 points on a 700 m outline
        would leave one point every 5.5 m and smooth away every shorter wall"""
        if not self.spacing_cells or not self.grid_m:
            return super().apply_dlss(pts)
        peri = cv2.arcLength(np.asarray(pts, dtype=np.float32).reshape(-1, 1, 2), True)
        n = int(min(4096, max(self.dlss_points, np.ceil(peri / (self.spacing_cells * self.grid_m)))))
        r = self.resample_polygon(np.asarray(pts, dtype=float), n)
        nn_, c, s = self.normalize_poly(r)
        t = torch.tensor(nn_.T, dtype=torch.float32, device=self.device).unsqueeze(0)
        with torch.no_grad():
            pred = self.dlss_model(t).cpu().numpy()[0].T
        return pred * s + c

    def regularize_and_snap(self, pts, iterations=None):
        if self.cap_cells is None or not self.grid_m:
            return super().regularize_and_snap(pts, iterations)
        if iterations is None:
            iterations = self.opt_iterations
        pts = self.prune_spikes(np.array(pts, dtype=np.float32))
        cnt = pts.reshape(-1, 1, 2)
        peri = cv2.arcLength(cnt, True)
        eps0 = self.learned_eps * peri
        eps = min(eps0, self.cap_cells * self.grid_m) if self.cap_dp else eps0     # capped
        pts_u = cv2.approxPolyDP(cnt, eps0, True).reshape(-1, 2)
        pts = cv2.approxPolyDP(cnt, eps, True).reshape(-1, 2)
        if len(pts) < 4:
            return pts
        centroid = np.mean(pts, axis=0)
        ang = self.dominant_direction(pts_u if self.angle_uncapped and len(pts_u) >= 4 else pts)
        aligned = self.rotate_points(pts, -ang, centroid)
        if self.consolidate_corners:
            aligned = self.consolidate(aligned)
        c2 = np.mean(aligned, axis=0)
        norm = aligned - c2
        scale = np.max(np.abs(norm)) + 1e-6
        norm /= scale
        target = torch.tensor(norm, dtype=torch.float32, device=self.device)
        learn = target.clone().detach().requires_grad_(True)
        opt = optim.Adam([learn], lr=0.015)
        for _ in range(iterations):
            opt.zero_grad()
            loss_fid = torch.mean((learn - target) ** 2)
            vecs = torch.roll(learn, -1, 0) - learn
            v = vecs / (torch.norm(vecs, dim=1, keepdim=True) + 1e-6)
            dots = torch.sum(v * torch.roll(v, -1, 0), dim=1)
            loss_ortho = torch.mean(dots ** 2)
            edge_len = torch.norm(vecs, dim=1)
            loss_collapse = torch.mean(torch.relu(0.05 - edge_len))
            axis_loss = torch.mean(torch.min(torch.abs(v[:, 0]), torch.abs(v[:, 1])))
            loss = (loss_fid * self.learned_fid_weight * self.fid_scale + loss_ortho * self.learned_ortho_weight
                    + axis_loss * self.axis_weight + loss_collapse * self.collapse_weight)
            loss.backward()
            opt.step()
        res = learn.detach().cpu().numpy()
        # merge tolerance of snap_axis, in normalised units: share of the extent, capped at cap_cells
        cap = self.cap_cells * self.grid_m / scale
        saved = self.merge_frac
        try:
            for ax in (0, 1):
                rng = res[:, ax].max() - res[:, ax].min()
                self.merge_frac = min(saved, cap / rng) if rng > 0 else saved
                res[:, ax] = self.snap_axis(res[:, ax], tol=min(0.02, cap))
        finally:
            self.merge_frac = saved
        res = res * scale + c2
        final = self.rotate_points(res, ang, centroid)
        return self.prune_spikes(final)


def make(weights, rules, grid):
    d = DRPNet(weights, rules)
    d.reg.__class__ = CappedRegularizer
    d.reg.grid_m = grid
    d.grid = grid
    return d


VARIANTS = {
    "V0": dict(), "K075": dict(kappa=0.75),
    "CAP1": dict(cap=1.0), "CAP2": dict(cap=2.0), "CAP3": dict(cap=3.0),
    "REFIT": dict(refit=True), "CAP2REFIT": dict(cap=2.0, refit=True),
    "MCAP1": dict(cap=1.0, cap_dp=False), "MCAP2": dict(cap=2.0, cap_dp=False),
    "CAP1A": dict(cap=1.0, angle_uncapped=True), "CAP2A": dict(cap=2.0, angle_uncapped=True),
    "N1": dict(spacing=1.0), "N2": dict(spacing=2.0),
    "CAP1N1": dict(cap=1.0, spacing=1.0), "CAP1N2": dict(cap=1.0, spacing=2.0),
}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", required=True)
    ap.add_argument("--site", required=True)
    ap.add_argument("--grid", type=float, required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--weights", default=os.path.join(os.path.dirname(__file__), "..", "results", "drpnet_weights.pth"))
    ap.add_argument("--rules", default=os.path.join(os.path.dirname(__file__), "..", "results", "drpnet_training.json"))
    ap.add_argument("--variants", nargs="*", default=list(VARIANTS))
    a = ap.parse_args()
    raw = gpd.read_file(os.path.join(a.results, a.site, "all_methods.gpkg"), layer="Raw input")
    os.makedirs(a.out, exist_ok=True)
    drp = make(a.weights, a.rules, a.grid)
    for name in a.variants:
        v = VARIANTS[name]
        drp.reg.cap_cells = v.get("cap")
        drp.reg.cap_dp = v.get("cap_dp", True)
        drp.reg.angle_uncapped = v.get("angle_uncapped", False)
        drp.reg.spacing_cells = v.get("spacing")
        drp.reg.fidelity_cells = v.get("kappa", 1.0)
        t0 = time.time()
        geoms = []
        for p in raw.geometry:
            try:
                q = ev.ensure_valid(drp.run(p, "full"))
            except Exception:
                q = p
            if v.get("refit") and q is not None:
                q = refit_polygon(q, p, a.grid)
            geoms.append(q)
        gpd.GeoDataFrame({"src": raw.src.values}, geometry=geoms, crs=raw.crs).to_file(
            os.path.join(a.out, "%s__%s__k0.shp" % (a.site, name)))
        print("%-16s %-10s %6.1f s" % (a.site, name, time.time() - t0), flush=True)


if __name__ == "__main__":
    main()
