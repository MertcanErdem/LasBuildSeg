# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
make_reg_figures.py
===================
Builds the regularisation figures and tables of the revised manuscript from
the outputs of train_drpnet.py and run_regularization_benchmark.py.

  fig10.pdf  DRP-Net architecture and training curve
  fig11.pdf  DRP-Net inference stages on one extracted building
  fig12.pdf  Boundary-quality metrics per method and site
  fig13.pdf  Qualitative comparison, one tile per site
  reg_tables.tex  LaTeX rows for the regularisation tables

USAGE
-----
python make_reg_figures.py --results ../results --figs .. --weights ... --rules ...
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import torch
import cv2

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "drpnet"))
from run_regularization_benchmark import DRPNet

SITES = ["hicksdome", "england", "france", "purdue"]
SITE_LABEL = {"hicksdome": "Hicks Dome", "england": "City of London",
              "france": "Bussy-Saint-Georges", "purdue": "Purdue campus"}
SITE_COLOR = {"hicksdome": "#2a78d6", "england": "#eb6834",
              "france": "#1baf7a", "purdue": "#eda100"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
REF_FILL, RAW_C, DRP_C, ARC_C = "#d9d8d3", "#52514e", "#2a78d6", "#b2361f"

METHODS = ["Raw input", "Douglas-Peucker", "Visvalingam-Whyatt",
           "Min. bounding rect.", "Axis-grid snap", "Right-angle ortho.",
           "Edge collapse", "EVO-build (Song and Han)", "DRP-Net"]
SHORT = {"Raw input": "Raw", "Douglas-Peucker": "DP",
         "Visvalingam-Whyatt": "VW", "Min. bounding rect.": "MBR",
         "Axis-grid snap": "Grid", "Right-angle ortho.": "RA",
         "Edge collapse": "EC", "DRP-Net": "DRP-Net", "EVO-build (Song and Han)": "EVO",
         "Convex hull": "CH", "DRP-Net: network only": "Net only",
         "DRP-Net: optimisation only": "Opt. only"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold", "font.size": 8, "axes.labelsize": 8,
    "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.02})


def style(ax, grid_axis="y"):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    if grid_axis:
        ax.grid(axis=grid_axis, color=GRID, lw=0.5)
        ax.set_axisbelow(True)


# ── Fig. 10: architecture + training curve ───────────────────────────────
def fig_architecture(train, out):
    fig = plt.figure(figsize=(7.2, 2.2))
    ax = fig.add_axes([0.0, 0.0, 0.62, 1.0]); ax.axis("off")
    ax.set_xlim(0, 10); ax.set_ylim(0, 4)

    def box(x, y, w, h, text, fc):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.03,rounding_size=0.12",
                                    fc=fc, ec=INK2, lw=0.6))
        ax.text(x + w / 2, y + h / 2, text, ha="center", va="center", fontsize=7, color=INK)

    def arrow(x0, y0, x1, y1, **kw):
        ax.add_patch(FancyArrowPatch((x0, y0), (x1, y1), arrowstyle="-|>",
                                     mutation_scale=7, lw=0.7, color=INK2, **kw))

    box(0.1, 1.3, 1.3, 1.1, "Input $\\mathbf{x}$\n$2\\times128$", "#f0efec")
    box(2.0, 1.3, 1.9, 1.1, "Conv1D 2$\\to$32\n$k=3$, dilation 4\ncircular pad", "#cde2fb")
    box(4.3, 1.3, 1.0, 1.1, "ReLU", "#f0efec")
    box(5.7, 1.3, 1.9, 1.1, "Conv1D 32$\\to$2\n$k=3$, dilation 1\ncircular pad", "#cde2fb")
    ax.add_patch(plt.Circle((8.2, 1.85), 0.28, fc="white", ec=INK2, lw=0.6))
    ax.text(8.2, 1.85, "+", ha="center", va="center", fontsize=10, color=INK)
    box(8.8, 1.3, 1.15, 1.1, "Output\n$\\hat{\\mathbf{x}}$", "#f0efec")
    for x0, x1 in [(1.4, 2.0), (3.9, 4.3), (5.3, 5.7), (7.6, 7.92), (8.48, 8.8)]:
        arrow(x0, 1.85, x1, 1.85)
    # identity skip: straight up from the input, across, and down into the sum
    ax.plot([0.75, 0.75, 8.2], [2.4, 2.95, 2.95], color=INK2, lw=0.7,
            solid_joinstyle="miter", solid_capstyle="butt")
    arrow(8.2, 2.95, 8.2, 2.13)
    ax.text(4.5, 3.45, "identity skip: the network learns only the correction "
            "$\\hat{\\mathbf{x}}-\\mathbf{x}$", ha="center", fontsize=7, color=INK2)
    ax.text(2.95, 0.95, "receptive field 9 vertices", ha="center", fontsize=6.5, color=INK2)
    ax.text(6.65, 0.95, "receptive field 3 vertices", ha="center", fontsize=6.5, color=INK2)
    ax.text(5.0, 0.35, f"{train['n_params']} trainable parameters in total; "
            "combined receptive field 11 vertices", ha="center", fontsize=7, color=INK)
    ax.text(0.0, 3.85, "(a)", fontsize=8, color=INK, fontweight="bold")

    ax2 = fig.add_axes([0.70, 0.2, 0.29, 0.72])
    log = pd.DataFrame(train["log"])
    ax2.plot(log.epoch, log.train_mse, color=SITE_COLOR["hicksdome"], lw=1.5, label="training")
    ax2.plot(log.epoch, log.val_mse, color=SITE_COLOR["england"], lw=1.5, label="validation")
    ax2.axhline(train["identity_val_mse"], color=INK2, lw=0.8, ls="--")
    ax2.text(log.epoch.max(), train["identity_val_mse"], "identity (no network)",
             ha="right", va="bottom", fontsize=6.5, color=INK2)
    ax2.set_xlabel("Epoch"); ax2.set_ylabel("MSE (normalised units)")
    style(ax2)
    ax2.legend(frameon=False, loc="center right")
    ax2.text(-0.32, 1.02, "(b)", transform=ax2.transAxes, fontsize=8, fontweight="bold")
    fig.savefig(os.path.join(out, "fig10.pdf")); plt.close(fig)


# ── Fig. 11: inference stages ────────────────────────────────────────────
def drp_stages(drp, pts, g):
    """Mirror of apply_dlss + regularize_and_snap + refit_walls returning every stage
    (grid-capped tolerances as in the final method; g = raster cell in metres)."""
    from osmregulirizeai import refit_walls
    reg = drp.reg
    o = pts.mean(0); p = pts - o
    st = {"(a) stage-two outline": p}
    d = reg.apply_dlss(p); st["(b) DRP-Net output"] = d
    q = reg.prune_spikes(np.array(d, dtype=np.float32))
    cnt = q.reshape(-1, 1, 2)
    cap = reg.cap_cells * g if reg.cap_cells else np.inf
    q = cv2.approxPolyDP(cnt, min(reg.learned_eps * cv2.arcLength(cnt, True), cap), True).reshape(-1, 2)
    st["(c) simplified"] = q
    # direction as the safeguard chooses it: the estimate whose regularised
    # result moved the boundary least
    c = q.mean(0)
    cands = {"edges": reg.get_dominant_angle(q), "rectangle": reg.get_rectangle_angle(q)}
    if reg.orientation in cands:
        ang = cands[reg.orientation]
    else:
        best, ang = np.inf, cands["edges"]
        for o_name, a in cands.items():
            reg.orientation = o_name
            reg._g = g
            try:
                res = reg.kept_part(np.asarray(reg.regularize_and_snap(d), float))
                dd = reg.mean_displacement(res, p) if res is not None else np.inf
            finally:
                reg.orientation = "both"
                reg._g = None
            if dd < best:
                best, ang = dd, a
    al = reg.rotate_points(q, -ang, c)
    if reg.consolidate_corners:
        al = reg.consolidate(al)
        st["(d) consolidated"] = reg.rotate_points(al, ang, c)
    c2 = al.mean(0)
    sc = np.max(np.abs(al - c2)) + 1e-6
    tgt = torch.tensor((al - c2) / sc, dtype=torch.float32)
    lr = tgt.clone().requires_grad_(True)
    opt = torch.optim.Adam([lr], lr=0.015)
    for _ in range(150):
        opt.zero_grad()
        vec = torch.roll(lr, -1, 0) - lr
        v = vec / (torch.norm(vec, dim=1, keepdim=True) + 1e-6)
        dots = torch.sum(v * torch.roll(v, -1, 0), dim=1)
        loss = (torch.mean((lr - tgt) ** 2) * reg.learned_fid_weight
                + torch.mean(dots ** 2) * reg.learned_ortho_weight
                + torch.mean(torch.min(torch.abs(v[:, 0]), torch.abs(v[:, 1]))) * 25.0
                + torch.mean(torch.relu(0.05 - torch.norm(vec, dim=1))) * 50.0)
        loss.backward(); opt.step()
    r = lr.detach().numpy()
    st["(e) optimisation"] = reg.rotate_points(r * sc + c2, ang, c)
    c_n, saved = (cap / sc, reg.merge_frac)
    for ax in (0, 1):                        # merge tolerance capped as in the final method
        rng = r[:, ax].max() - r[:, ax].min()
        if np.isfinite(c_n):
            reg.merge_frac = min(saved, c_n / rng) if rng > 0 else saved
        r[:, ax] = reg.snap_axis(r[:, ax], tol=min(0.02, c_n))
    reg.merge_frac = saved
    snapped = reg.prune_spikes(reg.rotate_points(r * sc + c2, ang, c))
    st["(f) axis snapping"] = snapped
    st["(g) wall re-fit"] = refit_walls(snapped, p, g)
    return st, o


def fig_stages(drp, results, out, site="purdue", pick=1334):
    g = gpd.read_file(os.path.join(results, site, "polygons.gpkg"), layer="Raw_input")
    ref = gpd.read_file(os.path.join(results, site, "polygons.gpkg"), layer="reference")
    pp = pd.read_csv(os.path.join(results, site, "per_polygon.csv"))
    raw = pp[pp.method == "Raw input"].set_index("pred_idx")
    # a staircased building that DRP-Net regularises without losing accuracy
    drpm = pp[pp.method == "DRP-Net"].set_index("pred_idx")
    ok = (raw.n_verts > raw.n_verts.median()) & (raw.match_iou > 0.6) &          (drpm.loc[raw.index, "iou"] >= raw.iou - 0.01)
    cand = raw[ok].sort_values("orient_err_deg", ascending=False)
    # the most oblique such building whose stages, as mirrored here (first attempt of the
    # safeguard), end exactly at what DRP-Net returns for it, so the figure shows the method
    from shapely.geometry import Polygon as _P
    grid = GRID_M[site]
    drp.grid = grid
    # pick: Purdue campus building 1334, where optimisation, axis snapping and the wall re-fit
    # each move the outline (pick_stages_building.py)
    for idx in ([pick] if pick is not None else []) + [int(i) for i in cand.index] or [int(raw.n_verts.idxmax())]:
        poly = g[g.src == idx].geometry.iloc[0]
        pts = np.asarray(poly.exterior.coords)[:-1]
        st, o = drp_stages(drp, pts, grid)
        final = drp.run(poly, "full")
        fin = np.asarray(final.exterior.coords)[:-1] - o
        dev = _P(fin).symmetric_difference(_P(st["(g) wall re-fit"])).area / _P(fin).area
        if dev < 0.005:
            break
    refp = ref.geometry.iloc[int(raw.loc[idx, "gt_idx"])]
    print("stage figure: polygon %d, last panel vs DRP-Net output, relative difference %.4f" % (idx, dev))
    rx, ry = np.asarray(refp.exterior.coords).T
    fig, axs = plt.subplots(2, 4, figsize=(3.5, 2.35))
    axs = axs.ravel()
    axs[-1].axis("off")
    for ax, (title, s) in zip(axs, st.items()):
        ax.fill(rx - o[0], ry - o[1], fc=REF_FILL, ec="none")
        s = np.vstack([s, s[:1]])
        ax.plot(s[:, 0], s[:, 1], color=DRP_C, lw=1.0)
        ax.plot(s[:-1, 0], s[:-1, 1], "o", ms=2.2 if len(s) < 60 else 1.2,
                color=DRP_C, mec="white", mew=0.3)
        ax.set_title(f"{title}\n{len(s)-1} vertices", fontsize=6.3, color=INK)
        ax.set_aspect("equal"); ax.axis("off")
    fig.tight_layout(h_pad=0.4, w_pad=0.2)
    fig.savefig(os.path.join(out, "fig11.pdf")); plt.close(fig)
    return idx


# ── Fig. 12: metrics per method and site ─────────────────────────────────
def fig_metrics(pp, out):
    panels = [("iou", "IoU per polygon"), ("polis_m", "PoLiS (m)"),
              ("orient_err_deg", "Orientation error θ (°)"), ("n_ratio", "N-ratio")]
    fig, axs = plt.subplots(2, 2, figsize=(3.5, 4.4))
    axs = axs.ravel()
    x = np.arange(len(METHODS)); w = 0.2
    for ax, (col, lab) in zip(axs, panels):
        for k, s in enumerate(SITES):
            med = [pp[(pp.site == s) & (pp.method == m)][col].median() for m in METHODS]
            q1 = [pp[(pp.site == s) & (pp.method == m)][col].quantile(.25) for m in METHODS]
            q3 = [pp[(pp.site == s) & (pp.method == m)][col].quantile(.75) for m in METHODS]
            xs = x + (k - 1.5) * w
            ax.vlines(xs, q1, q3, color=SITE_COLOR[s], lw=0.8, alpha=0.6)
            ax.plot(xs, med, "o", ms=3.4, color=SITE_COLOR[s], mec="white", mew=0.4,
                    label=SITE_LABEL[s])
        ax.set_xticks(x); ax.set_xticklabels([SHORT[m] for m in METHODS], rotation=90)
        ax.set_title(lab); style(ax)
        if col == "n_ratio":                 # 1 = as many vertices as the reference
            ax.set_yscale("log")
            ax.axhline(1.0, color=INK, lw=0.6, ls="--", zorder=0)
        ax.axvspan(len(METHODS) - 1.5, len(METHODS) - 0.5, color="#f0efec", zorder=0)
    h, l = axs[0].get_legend_handles_labels()
    fig.legend(h, l, frameon=False, loc="upper center", ncol=2, handletextpad=0.2,
               columnspacing=0.8, bbox_to_anchor=(0.5, 1.06))
    fig.tight_layout(w_pad=0.6, h_pad=0.6)
    fig.savefig(os.path.join(out, "fig12.pdf")); plt.close(fig)


# ── Fig. 13: qualitative tiles ───────────────────────────────────────────
TILE = {"hicksdome": 160, "england": 160, "france": 450, "purdue": 220}
GRID_M = {"hicksdome": 0.3048006, "england": 2.0, "france": 1.0, "purdue": 0.9144018}


MIN_BUILDINGS = 8
# City of London tile chosen by the authors among the ten best-ranked windows of the rule
# (london_tile_options.py, option 6: no missed and two merged reference buildings, four poorly fitting
# or stepped DRP-Net outlines, 11 % of DRP-Net area outside the reference, median building IoU 0.69)
TILE_CHOSEN = {"england": np.array([705271.5057055987, 5712067.264116778])}


def pick_centre(results, site, pp, layer="Raw_input"):
    """Tile centre = window, among those holding at least MIN_BUILDINGS
    extracted buildings, in which the outlines of `layer` agree best with the
    reference (local IoU). Fig. 10 uses layer="DRP-Net", i.e. the window in which
    DRP-Net agrees best with the reference; the caption says so."""
    from shapely.geometry import box as sbox
    from shapely.ops import unary_union
    gp = os.path.join(results, site, "polygons.gpkg")
    raw = gpd.read_file(gp, layer=layer)
    ref = gpd.read_file(gp, layer="reference")
    cen = np.array([[c.x, c.y] for c in raw.geometry.centroid])
    h = TILE[site] / 2
    best, bc = -1.0, cen[0]
    for c in cen[:: max(1, len(cen) // 300)]:
        if np.sum(np.all(np.abs(cen - c) < h * 0.9, axis=1)) < MIN_BUILDINGS:
            continue
        b = sbox(c[0] - h, c[1] - h, c[0] + h, c[1] + h)
        A = unary_union(list(raw.cx[b.bounds[0]:b.bounds[2], b.bounds[1]:b.bounds[3]].geometry)).intersection(b)
        B = unary_union(list(ref.cx[b.bounds[0]:b.bounds[2], b.bounds[1]:b.bounds[3]].geometry)).intersection(b)
        u = A.union(B).area
        iou = A.intersection(B).area / u if u > 0 else 0
        if iou > best:
            best, bc = iou, c
    print(f"  tile {site}: local IoU of {layer} {best:.3f}")
    return bc


def pick_centre_buildings(results, site, method="DRP-Net"):
    """Tile centre = window, among those holding at least MIN_BUILDINGS matched
    buildings, in which the outlines of `method` agree best with their reference
    buildings: highest median building IoU (per_polygon.csv). Same rule at every site."""
    gp = os.path.join(results, site, "polygons.gpkg")
    raw = gpd.read_file(gp, layer="Raw_input").set_index("src")
    pp = pd.read_csv(os.path.join(results, site, "per_polygon.csv"))
    iou = pp[pp.method == method].set_index("pred_idx").iou
    ids = [i for i in iou.index if i in raw.index]
    cen = np.array([[raw.geometry[i].centroid.x, raw.geometry[i].centroid.y] for i in ids])
    v = iou.loc[ids].values
    h = TILE[site] / 2
    # reference buildings that the extraction missed (less than 30 % of their area covered)
    ref = gpd.read_file(gp, layer="reference")
    tree = raw.sindex
    rc = np.array([[g.centroid.x, g.centroid.y] for g in ref.geometry])
    missed = np.array([sum(g.intersection(raw.geometry.iloc[k]).area for k in tree.query(g)) < 0.3 * g.area
                       for g in ref.geometry])
    bb = np.array([raw.geometry[i].bounds for i in ids])     # every building drawn in a window
    rb = np.array(ref.geometry.bounds)
    from shapely.geometry import box as sbox
    from shapely.ops import unary_union
    drp = gpd.read_file(gp, layer=method.replace(" ", "_").replace(".", ""))
    # stepped outlines: left unregularised by the safeguard (equal to the extracted outline) or with
    # more than 16 vertices
    dg = drp.set_index("src").geometry
    stepped = np.array([i in dg.index and dg[i] is not None and dg[i].geom_type == "Polygon" and
                        (len(dg[i].exterior.coords) - 1 > 16 or dg[i].equals_exact(raw.geometry[i], 1e-6))
                        for i in ids])
    # merged outlines: an extracted outline that holds half or more of two or more reference buildings
    rtree = ref.sindex
    merged_all = np.array([sum(ref.geometry.iloc[k].intersection(g).area >= 0.5 * ref.geometry.iloc[k].area
                               for k in rtree.query(g)) >= 2 for g in raw.geometry])
    ab = np.array(raw.geometry.bounds)
    best, bc = (np.inf, 0.0), cen[0]
    for c in cen[:: max(1, len(cen) // 1500)]:
        inside = np.all(np.abs(cen - c) < h * 0.9, axis=1)
        if inside.sum() < MIN_BUILDINGS:
            continue
        # missed reference buildings anywhere in the drawn window, not only near its centre
        touch = (rb[:, 0] < c[0] + h) & (rb[:, 2] > c[0] - h) & (rb[:, 1] < c[1] + h) & (rb[:, 3] > c[1] - h)
        n_missed = int(np.sum(missed & touch))
        atouch = (ab[:, 0] < c[0] + h) & (ab[:, 2] > c[0] - h) & (ab[:, 1] < c[1] + h) & (ab[:, 3] > c[1] - h)
        n_merged = int(np.sum(merged_all & atouch))
        # area agreement of the DRP-Net outlines with the reference inside the window: penalises
        # misses, outlines that spill over and courtyards that are filled
        w = sbox(c[0] - h, c[1] - h, c[0] + h, c[1] + h)
        A = unary_union(list(drp.cx[w.bounds[0]:w.bounds[2], w.bounds[1]:w.bounds[3]].geometry)).intersection(w)
        B = unary_union(list(ref.cx[w.bounds[0]:w.bounds[2], w.bounds[1]:w.bounds[3]].geometry)).intersection(w)
        spill = A.difference(B).area / B.area if B.area > 0 else 1.0
        drawn = (bb[:, 0] < c[0] + h) & (bb[:, 2] > c[0] - h) & (bb[:, 1] < c[1] + h) & (bb[:, 3] > c[1] - h)
        n_faults = int(np.sum((v[drawn] < 0.6) | stepped[drawn]))
        med = float(np.median(v[drawn]))
        # first no missed reference building, then fewest poorly fitting (IoU < 0.6) or stepped
        # outlines, then little DRP-Net area outside the reference (filled courtyards, oversized
        # outlines), then the highest median building IoU
        key = (n_missed + n_merged, n_faults, spill > 0.08, -med)
        if key < best:
            best, bc, info = key, c, (n_missed, n_merged, n_faults, spill, med)
    print(f"  tile {site}: {info[0]} missed and {info[1]} merged reference buildings, {info[2]} poorly fitting "
          f"or stepped {method} outlines, area outside the reference {100 * info[3]:.0f} %, "
          f"median building IoU {info[4]:.3f}")
    return bc


def fig_qualitative(results, pp, out):
    rows = [("Raw input", "Extracted (raw)"), ("Min. bounding rect.", "Minimum bounding rectangle"),
            ("ArcGIS", "ArcGIS"), ("DRP-Net", "DRP-Net")]
    fig, axs = plt.subplots(len(rows), 4, figsize=(7.2, 7.3))
    for j, s in enumerate(SITES):
        gp = os.path.join(results, s, "polygons.gpkg")
        ref = gpd.read_file(gp, layer="reference")
        c = TILE_CHOSEN[s] if s in TILE_CHOSEN else pick_centre_buildings(results, s); h = TILE[s] / 2
        box = (c[0] - h, c[1] - h, c[0] + h, c[1] + h)
        rr = ref.cx[box[0]:box[2], box[1]:box[3]]
        for i, (m, lab) in enumerate(rows):
            ax = axs[i, j]
            if m == "ArcGIS":                # Right Angles, tolerance one cell, as in Table 4
                g = gpd.read_file(os.path.join(results, "arcgis", f"{s}__RIGHT_ANGLES__k1.shp"))
                if g.crs != ref.crs:
                    g = g.to_crs(ref.crs)
            else:
                g = gpd.read_file(gp, layer=m.replace(" ", "_").replace(".", ""))
            g = g.cx[box[0]:box[2], box[1]:box[3]]
            rr.plot(ax=ax, fc=REF_FILL, ec="none")
            if m == "DRP-Net":
                g.plot(ax=ax, fc=DRP_C, alpha=0.18, ec="none")
            g.boundary.plot(ax=ax, color=DRP_C if m == "DRP-Net" else ARC_C if m == "ArcGIS" else RAW_C, lw=0.7)
            ax.set_xlim(box[0], box[2]); ax.set_ylim(box[1], box[3])
            ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(GRID)
            if i == 0:
                ax.set_title(SITE_LABEL[s], fontsize=8)
            if j == 0:
                ax.set_ylabel(lab, fontsize=7.5)
        axs[-1, j].plot([box[0] + 0.05 * TILE[s], box[0] + 0.05 * TILE[s] + (50 if TILE[s] < 300 else 100)],
                        [box[1] + 0.05 * TILE[s]] * 2, color=INK, lw=1.5)
        axs[-1, j].text(box[0] + 0.05 * TILE[s], box[1] + 0.08 * TILE[s],
                        "50 m" if TILE[s] < 300 else "100 m", fontsize=6.5, color=INK)
    fig.tight_layout(h_pad=0.3, w_pad=0.3)
    fig.savefig(os.path.join(out, "fig13.pdf"), dpi=300); plt.close(fig)


# ── tables ────────────────────────────────────────────────────────────────
ABLATIONS = ["DRP-Net: network only", "DRP-Net: optimisation only",
             "DRP-Net: original settings", "DRP-Net: proxy-tuned tolerances",
             "DRP-Net: no safeguard", "DRP-Net: safeguard 0.5 cell",
             "DRP-Net: safeguard 2 cells", "DRP-Net: no cap",
             "DRP-Net: no re-fit"]


def tables(pp, sc, info, results):
    allm = METHODS[:-1] + ["Convex hull"] + ABLATIONS + ["DRP-Net"]
    rows = []
    for s in SITES:
        for m in allm:
            d = pp[(pp.site == s) & (pp.method == m)]
            e = sc[(sc.site == s) & (sc.method == m)].iloc[0]
            rows.append(dict(site=s, method=m, scene_iou=e.iou, scene_f1=e.f1,
                             precision=e.precision, recall=e.recall,
                             ciou=d.ciou.mean(), polis=d.polis_m.median(),
                             mta=d.mta_deg.mean(),
                             hd=d.hd_m.median(), orient=d.orient_err_deg.median(),
                             nv=d.n_verts.median(), n_ratio=d.n_ratio.median(),
                             poly_iou=d.iou.median(), ms=d.time_ms.median(),
                             n=len(d)))
    t = pd.DataFrame(rows)
    t.to_csv(os.path.join(results, "regularisation_summary.csv"), index=False)
    write_latex_table(t, os.path.join(os.path.dirname(os.path.abspath(results)), "reg_table.tex"))
    return t


def write_latex_table(t, path):
    """Rows of the regularisation table: per site scene IoU, median PoLiS,
    median orientation error and median N-ratio. Bold = best among the nine
    compared methods (ablations excluded), for N-ratio the value closest to 1
    (smallest |ln N-ratio|); ties all bold. C-IoU, Hausdorff distance, max
    tangent angle error and vertex counts stay in regularisation_summary.csv."""
    order = ["Raw input", "Douglas-Peucker", "Visvalingam-Whyatt", "Convex hull",
             "Min. bounding rect.", "Axis-grid snap", "Right-angle ortho.",
             "Edge collapse", "EVO-build (Song and Han)", "DRP-Net"] + ABLATIONS
    label = {"Raw input": "Raw outline (no regularisation)",
             "EVO-build (Song and Han)": "EVO-build \\citep{song2026}",
             "Min. bounding rect.": "Minimum bounding rectangle",
             "Axis-grid snap": "Axis-aligned grid snap",
             "Right-angle ortho.": "Right-angle orthogonalisation",
             "DRP-Net": "\\textbf{DRP-Net (proposed)}",
             "DRP-Net: network only": "\\quad network only",
             "DRP-Net: optimisation only": "\\quad without network",
             "DRP-Net: original settings": "\\quad without corner consolidation",
             "DRP-Net: proxy-tuned tolerances": "\\quad proxy-tuned tolerances",
             "DRP-Net: no safeguard": "\\quad without fidelity safeguard",
             "DRP-Net: safeguard 0.5 cell": "\\quad safeguard $\\kappa = 0.5$ cell",
             "DRP-Net: safeguard 2 cells": "\\quad safeguard $\\kappa = 2$ cells",
             "DRP-Net: no cap": "\\quad Without tolerance cap",
             "DRP-Net: no re-fit": "\\quad Without wall re-fit"}
    near1 = lambda v: min(v, key=lambda x: abs(np.log(x)))
    cols = [("scene_iou", "{:.3f}", max), ("polis", "{:.2f}", min),
            ("orient", "{:.1f}", min), ("n_ratio", "{:.2f}", near1)]
    compared = order[:10]
    best = {}
    for s in SITES:
        d = t[(t.site == s) & t.method.isin(compared)]
        for c, fmt, f in cols:
            best[(s, c)] = fmt.format(f([v for v in d[c] if pd.notna(v)]))
    lines = []
    for m in order:
        if m == "DRP-Net: network only":
            lines.append("\\addlinespace[2pt]\n\\multicolumn{17}{@{}l}{\\textit{Ablation of DRP-Net}} \\\\")
        cells = [label.get(m, m)]
        for s in SITES:
            r = t[(t.site == s) & (t.method == m)].iloc[0]
            for c, fmt, _ in cols:
                if pd.isna(r[c]):
                    cells.append("--"); continue
                v = fmt.format(r[c])
                b = f"\\textbf{{{v}}}" if m in compared and v == best[(s, c)] else v
                # EVO-build at the City of London: random sample of 400 polygons
                cells.append(b + "$^\\dagger$" if m == "EVO-build (Song and Han)" and s == "england" else b)
        lines.append(" & ".join(cells) + " \\\\")
    sub = r"IoU & PoLiS & $\theta$ & $N$"
    head = (r"""\begin{tabular*}{\textwidth}{@{\extracolsep{\fill}}l""" + "r" * 16 + r"""@{}}
\toprule
 & \multicolumn{4}{c}{Hicks Dome} & \multicolumn{4}{c}{City of London}
 & \multicolumn{4}{c}{Bussy-Saint-Georges} & \multicolumn{4}{c}{Purdue campus} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}\cmidrule(lr){10-13}\cmidrule(l){14-17}
Method & """ + " & ".join([sub] * 4) + r""" \\
\midrule
""")
    with open(path, "w") as f:
        f.write("% generated by code/make_reg_figures.py -- do not edit by hand\n")
        f.write(head + "\n".join(lines) + "\n\\bottomrule\n\\end{tabular*}\n")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="../results")
    ap.add_argument("--figs", default="..")
    ap.add_argument("--weights", required=True)
    ap.add_argument("--rules", required=True)
    a = ap.parse_args()
    pp = pd.concat([pd.read_csv(os.path.join(a.results, s, "per_polygon.csv")) for s in SITES])
    sc = pd.concat([pd.read_csv(os.path.join(a.results, s, "scene.csv")) for s in SITES])
    info = {s: json.load(open(os.path.join(a.results, s, "info.json"))) for s in SITES}
    train = json.load(open(a.rules))
    drp = DRPNet(a.weights, a.rules)
    fig_architecture(train, a.figs)
    idx = fig_stages(drp, a.results, a.figs)
    fig_metrics(pp, a.figs)
    fig_qualitative(a.results, pp, a.figs)
    t = tables(pp, sc, info, a.results)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 20)
    print(t.round(3).to_string())
    print("stage-figure polygon:", idx)
    print(json.dumps(info, indent=1))


if __name__ == "__main__":
    main()
