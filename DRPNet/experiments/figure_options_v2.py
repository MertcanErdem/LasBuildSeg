# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
figure_options_v2.py
====================
Draft figures for the author to choose from (none is in the paper). Current results (DRP-Net with
tolerance cap and wall re-fit). Run from Revised/ with the buildingregulirize environment:
    python code/figure_options_v2.py <output folder>
Writes F03 to F10 (PNG and PDF):
  F03 study-area map            F04 workflow diagram
  F05 ArcGIS tolerance trade-off F06 typical failure cases
  F07 orientation error per building    F08 DRP-Net against ArcGIS, building by building
  F09 corner count against the reference F10 choice of the DRP-Net additions on held-out data
"""
import os
import sys

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker as mt
from matplotlib.lines import Line2D
from matplotlib.patches import FancyBboxPatch, Patch
from scipy.stats import wilcoxon

OUT = sys.argv[1]
os.makedirs(OUT, exist_ok=True)
R = "results"
SITES = ["hicksdome", "england", "france", "purdue"]
LABEL = {"hicksdome": "Hicks Dome", "england": "City of London", "france": "Bussy-Saint-Georges",
         "purdue": "Purdue campus"}
SITE_C = {"hicksdome": "#2a78d6", "england": "#eb6834", "france": "#1baf7a", "purdue": "#eda100"}
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
REF_FILL, RAW_C, DRP_C, ARC_C, BR_C = "#d9d8d3", "#52514e", "#2a78d6", "#b2361f", "#7a4fb5"
GRID_M = {"hicksdome": 0.3048006, "england": 2.0, "france": 1.0, "purdue": 0.9144018}
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "xtick.labelsize": 7, "ytick.labelsize": 7,
    "legend.fontsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.linewidth": 0.6, "pdf.fonttype": 42, "savefig.bbox": "tight",
    "savefig.pad_inches": 0.02})


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".png"), dpi=220)
    fig.savefig(os.path.join(OUT, name + ".pdf"))
    plt.close(fig)
    print("wrote", name)


def style(ax, axis="y"):
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    if axis:
        ax.grid(axis=axis, color=GRID, lw=0.5)
        ax.set_axisbelow(True)


def per_building(site):
    """building-level values of the compared methods on the same matched buildings"""
    pp = pd.read_csv(os.path.join(R, site, "per_polygon.csv"))
    out = {}
    for m, key in (("Raw input", "Unregularised"), ("DRP-Net", "DRP-Net")):
        d = pp[pp.method == m].set_index("pred_idx")
        out[key] = pd.DataFrame({"iou": d.iou, "orient": d.orient_err_deg, "n_ratio": d.n_ratio})
    a = pd.read_csv(os.path.join(R, site, "arcgis_regularize_per_polygon.csv"))
    a = a[(a.arcgis_method == "RIGHT_ANGLES") & (a.k_cells == 1.0)].set_index("src")
    out["ArcGIS"] = a[["iou", "orient", "n_ratio"]]
    b = pd.read_csv(os.path.join(R, site, "buildingregulariser_per_polygon.csv"))
    b = b[(b.arcgis_method == "RECOMMENDED") & (b.k_cells == 2.5)].set_index("src")
    out["Building Regulariser"] = b[["iou", "orient", "n_ratio"]]
    return out


METH = ["Unregularised", "ArcGIS", "Building Regulariser", "DRP-Net"]
MC = {"Unregularised": RAW_C, "ArcGIS": ARC_C, "Building Regulariser": BR_C, "DRP-Net": DRP_C}


# ── F03 study area ────────────────────────────────────────────────────────
def f03():
    import pyogrio
    ne = gpd.read_file(os.path.join(os.path.dirname(pyogrio.__file__), "tests", "fixtures",
                                    "naturalearth_lowres", "naturalearth_lowres.shp"))
    fig = plt.figure(figsize=(7.2, 4.6))
    ax = fig.add_axes([0.0, 0.42, 1.0, 0.58])
    ne.plot(ax=ax, fc="#efeee9", ec="#c9c8c2", lw=0.3)
    info = {}
    for s in SITES:
        raw = gpd.read_file(os.path.join(R, s, "all_methods.gpkg"), layer="Raw input")
        ref = gpd.read_file(os.path.join(R, s, "all_methods.gpkg"), layer="reference")
        c = raw.to_crs(4326).union_all().centroid if hasattr(raw, "union_all") else raw.to_crs(4326).unary_union.centroid
        info[s] = (raw, ref, c)
        ax.plot(c.x, c.y, "o", ms=6, color=SITE_C[s], mec="white", mew=0.8, zorder=3)
    ax.set_xlim(-110, 25); ax.set_ylim(25, 62); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for sp in ax.spines.values():
        sp.set_color(GRID)
    off = {"hicksdome": (8, -4), "england": (-26, 5), "france": (4, -6), "purdue": (6, 3)}
    for s, (raw, ref, c) in info.items():
        ax.annotate(LABEL[s], (c.x, c.y), xytext=(c.x + off[s][0], c.y + off[s][1]), fontsize=7.5,
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.5))
    for k, s in enumerate(SITES):
        raw, ref, c = info[s]
        a = fig.add_axes([0.01 + k * 0.25, 0.0, 0.235, 0.38])
        x0, y0, x1, y1 = raw.total_bounds
        ref.cx[x0:x1, y0:y1].plot(ax=a, fc=SITE_C[s], ec="none", alpha=0.85)
        a.set_xlim(x0, x1); a.set_ylim(y0, y1); a.set_aspect("equal")
        a.set_xticks([]); a.set_yticks([])
        for sp in a.spines.values():
            sp.set_color(GRID)
        w = (x1 - x0)
        L = 10 ** np.floor(np.log10(w / 3)) * (2 if w / 3 / 10 ** np.floor(np.log10(w / 3)) >= 2 else 1)
        a.plot([x0 + 0.05 * w, x0 + 0.05 * w + L], [y0 + 0.05 * (y1 - y0)] * 2, color=INK, lw=1.4)
        a.text(x0 + 0.05 * w, y0 + 0.08 * (y1 - y0), "%g %s" % ((L / 1000, "km") if L >= 1000 else (L, "m")),
               fontsize=6.5, bbox=dict(fc="white", ec="none", pad=0.6, alpha=0.85))
        a.set_title("%s (%d reference footprints)" % (LABEL[s], len(ref.cx[x0:x1, y0:y1])), fontsize=7)
    save(fig, "F03_study_area_map")


# ── F04 workflow diagram ──────────────────────────────────────────────────
def f04():
    fig, ax = plt.subplots(figsize=(7.2, 3.3))
    ax.set_xlim(0, 30); ax.set_ylim(0, 12); ax.axis("off")
    cols = [("Stage one: height model", "#e8f0fb", ["ALS point cloud (LAS/LAZ)", "Cloth simulation:\nground returns*",
                                                     "DSM and DTM on grid $g$", "Normalised height model\n(DSM − DTM)"]),
            ("Stage two: footprint extraction", "#e9f6ef", ["Height threshold*", "Opening, kernel $K$",
                                                            "Alpha shape per patch, $\\alpha$", "Area, shape gates;\nruggedness screening*"]),
            ("Stage three: DRP-Net", "#fdeee6", ["Network (418 parameters)", "Simplification and\ncorner consolidation†",
                                                 "Optimisation, snapping†", "Safeguard $\\kappa$;\nwall re-fit"])]
    for j, (title, fc, steps) in enumerate(cols):
        x = 0.5 + j * 10
        ax.text(x + 4.5, 11.5, title, ha="center", va="center", fontsize=8, style="italic", color=INK)
        for i, t in enumerate(steps):
            y = 9.4 - i * 2.6
            ax.add_patch(FancyBboxPatch((x, y - 0.95), 9, 1.9, boxstyle="round,pad=0.02,rounding_size=0.25",
                                        fc=fc, ec=INK2, lw=0.6))
            ax.text(x + 4.5, y, t, ha="center", va="center", fontsize=7.2, color=INK)
            if i < 3:
                ax.annotate("", (x + 4.5, y - 1.0 - 0.6 + 0.05), (x + 4.5, y - 0.97),
                            arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK2, mutation_scale=7))
        if j < 2:
            ax.annotate("", (x + 10.0, 9.4), (x + 9.05, 1.6),
                        arrowprops=dict(arrowstyle="-|>", lw=0.7, color=INK2, mutation_scale=7,
                                        connectionstyle="arc,angleA=0,angleB=180,armA=6,armB=6,rad=4"))
    ax.text(0.5, 0.05, "* derived from the data;  † tolerances capped at one grid cell;  user settings: $g$, $\\alpha$, $K$ "
            "(three presets);  output: GeoTIFF rasters and GeoJSON footprints", fontsize=6.8, color=INK2)
    save(fig, "F04_workflow_diagram")


# ── F05 ArcGIS tolerance trade-off ────────────────────────────────────────
def f05():
    a = pd.read_csv(os.path.join(R, "arcgis_regularize.csv"))
    b = pd.read_csv(os.path.join(R, "buildingregulariser.csv"))
    d = pd.read_csv(os.path.join(R, "regularisation_summary.csv"))
    modes = {"RIGHT_ANGLES": "o", "RIGHT_ANGLES_AND_DIAGONALS": "s", "ANY_ANGLE": "^"}
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.35))
    for ax, s in zip(axs, SITES):
        for m, mk in modes.items():
            t = a[(a.site == s) & (a.arcgis_method == m)].sort_values("k_cells")
            ax.plot(t.n_ratio, t.scene_iou, "-", marker=mk, ms=3.2, lw=0.8, color=ARC_C,
                    mfc=ARC_C if m == "RIGHT_ANGLES" else "white")
            if m == "RIGHT_ANGLES":
                for _, r in t.iterrows():
                    ax.annotate("%g" % r.k_cells, (r.n_ratio, r.scene_iou), fontsize=5.5, color=ARC_C,
                                xytext=(2, 2), textcoords="offset points")
        t = b[b.site == s]
        ax.plot(t.n_ratio, t.scene_iou, "D", ms=3, color=BR_C, mfc="white", lw=0)
        r = d[(d.site == s) & (d.method == "DRP-Net")].iloc[0]
        ax.plot(r.n_ratio, r.scene_iou, "*", ms=9, color=DRP_C, mec="white", mew=0.4, zorder=5)
        r0 = d[(d.site == s) & (d.method == "Raw input")].iloc[0]
        ax.axhline(r0.scene_iou, color=INK2, lw=0.6, ls=":")
        ax.axvline(1.0, color=INK, lw=0.6, ls="--", zorder=0)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(mt.FixedLocator([0.5, 1, 2, 5, 10]))
        ax.xaxis.set_major_formatter(mt.FormatStrFormatter("%g"))
        ax.xaxis.set_minor_locator(mt.NullLocator())
        ax.set_title(LABEL[s]); ax.set_xlabel("median N-ratio"); style(ax, "both")
    axs[0].set_ylabel("scene IoU")
    h = [Line2D([], [], color=ARC_C, marker="o", ms=3.2, lw=0.8, label="ArcGIS, right angles (tolerance in cells)"),
         Line2D([], [], color=ARC_C, marker="s", mfc="white", ms=3.2, lw=0.8, label="ArcGIS, right angles and diagonals"),
         Line2D([], [], color=ARC_C, marker="^", mfc="white", ms=3.2, lw=0.8, label="ArcGIS, any angle"),
         Line2D([], [], color=BR_C, marker="D", mfc="white", ms=3, lw=0, label="Building Regulariser settings"),
         Line2D([], [], color=DRP_C, marker="*", ms=8, lw=0, label="DRP-Net (fixed settings)"),
         Line2D([], [], color=INK2, ls=":", lw=0.6, label="unregularised")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout(w_pad=0.6)
    save(fig, "F05_arcgis_tolerance_tradeoff")


# ── F06 failure cases ─────────────────────────────────────────────────────
def f06():
    def lay(s, n):
        return gpd.read_file(os.path.join(R, s, "all_methods.gpkg"), layer=n)
    cases = []
    dg = pd.read_csv(os.path.join(R, "england", "diagnosis.csv"))
    t = dg[(dg.n_ref_inside >= 4) & (dg.area < 2500)].sort_values("n_ref_inside", ascending=False)
    cases.append(("england", int(t.iloc[0].pred_idx), "(a) Terrace merged during extraction\n(City of London)"))
    dg = pd.read_csv(os.path.join(R, "purdue", "diagnosis.csv"))
    t = dg[(dg.iou_raw > 0.6) & (dg.n_ref_inside == 1) & (dg.area < 3000)].sort_values("hd_m_raw", ascending=False)
    cases.append(("purdue", int(t.iloc[0].pred_idx), "(b) Tree crowns attached to a roof\n(Purdue campus)"))
    raw_f, drp_f = lay("france", "Raw input").set_index("src"), lay("france", "DRP-Net").set_index("src")
    kept = [s for s in drp_f.index if s in raw_f.index and drp_f.geometry[s].equals_exact(raw_f.geometry[s], 1e-6)]
    big = sorted(kept, key=lambda s: -raw_f.geometry[s].area)
    cases.append(("france", int(big[min(2, len(big) - 1)]), "(c) Outline kept by the safeguard\n(Bussy-Saint-Georges)"))
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.6))
    for ax, (s, idx, title) in zip(axs, cases):
        raw, drp, ref = lay(s, "Raw input"), lay(s, "DRP-Net"), lay(s, "reference")
        g0, g1 = raw[raw.src == idx], drp[drp.src == idx]
        x0, y0, x1, y1 = g0.total_bounds
        w = max(x1 - x0, y1 - y0) / 2 * 1.15 + 3
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        box = (cx - w, cy - w, cx + w, cy + w)
        ref.cx[box[0]:box[2], box[1]:box[3]].plot(ax=ax, fc=REF_FILL, ec="#b9b8b2", lw=0.3)
        g0.boundary.plot(ax=ax, color=RAW_C, lw=0.8)
        g1.plot(ax=ax, fc=DRP_C, alpha=0.15, ec="none")
        g1.boundary.plot(ax=ax, color=DRP_C, lw=1.0)
        ax.set_xlim(box[0], box[2]); ax.set_ylim(box[1], box[3]); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID)
        ax.set_title(title, fontsize=7.5)
        L = 10 if 2 * w < 80 else 20
        ax.plot([box[0] + 0.12 * w, box[0] + 0.12 * w + L], [box[1] + 0.12 * w] * 2, color=INK, lw=1.5)
        ax.text(box[0] + 0.12 * w, box[1] + 0.18 * w, f"{L} m", fontsize=6.5)
    h = [Patch(fc=REF_FILL, ec="#b9b8b2", label="reference"), Line2D([], [], color=RAW_C, label="unregularised"),
         Line2D([], [], color=DRP_C, label="DRP-Net")]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.06))
    fig.tight_layout()
    save(fig, "F06_failure_cases")


# ── F07 orientation error per building ───────────────────────────────────
def f07():
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.5), sharey=True)
    rng = np.random.default_rng(0)
    for ax, s in zip(axs, SITES):
        pb = per_building(s)
        for k, m in enumerate(METH):
            v = pb[m].orient.dropna().values
            if len(v) > 400:
                v = rng.choice(v, 400, replace=False)
            ax.plot(k + rng.uniform(-0.28, 0.28, len(v)), v, ".", ms=1.8, color=MC[m], alpha=0.45)
            med = np.median(pb[m].orient.dropna())
            ax.plot([k - 0.35, k + 0.35], [med, med], color=INK, lw=1.2)
        ax.set_xticks(range(4)); ax.set_xticklabels(["Unreg.", "ArcGIS", "B. Reg.", "DRP-Net"], rotation=30)
        ax.set_title(LABEL[s]); style(ax)
    axs[0].set_ylabel("Orientation error per building (°)")
    fig.text(0.5, -0.04, "dots: buildings (at most 400 drawn per method); bar: median", ha="center", fontsize=7, color=INK2)
    fig.tight_layout(w_pad=0.4)
    save(fig, "F07_orientation_error_per_building")


# ── F08 DRP-Net against ArcGIS, building by building ──────────────────────
def f08():
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.3), sharey=False)
    for ax, s in zip(axs, SITES):
        pb = per_building(s)
        x = (pb["DRP-Net"].iou - pb["ArcGIS"].iou).dropna()
        x = x.clip(-0.15, 0.15)
        bins = np.linspace(-0.15, 0.15, 31)
        ax.hist(x[x < 0], bins=bins, color=ARC_C, alpha=0.8)
        ax.hist(x[x > 0], bins=bins, color=DRP_C, alpha=0.8)
        ax.hist(x[x == 0], bins=bins, color=INK2, alpha=0.8)
        ax.axvline(0, color=INK, lw=0.6)
        try:
            p = wilcoxon(x[x != 0]).pvalue
        except ValueError:
            p = np.nan
        ax.text(0.98, 0.97, "DRP-Net higher: %.0f %%\nArcGIS higher: %.0f %%\nWilcoxon $p$ %s" % (
            100 * (x > 0).mean(), 100 * (x < 0).mean(), "< 0.001" if p < 0.001 else "= %.2f" % p),
            transform=ax.transAxes, va="top", ha="right", fontsize=6.3,
            bbox=dict(fc="white", ec=GRID, lw=0.5, pad=2))
        ax.set_ylim(0, ax.get_ylim()[1] * 1.5)
        ax.set_title(LABEL[s]); ax.set_xlabel("building IoU, DRP-Net − ArcGIS"); style(ax)
    axs[0].set_ylabel("buildings")
    fig.tight_layout(w_pad=0.5)
    save(fig, "F08_drpnet_vs_arcgis_per_building")


# ── F09 corner count against the reference ───────────────────────────────
def f09():
    fig, axs = plt.subplots(1, 4, figsize=(7.2, 2.4), sharey=True)
    cat_c = {"fewer": "#c9c8c2", "same": DRP_C, "more": "#7d7c77"}
    for ax, s in zip(axs, SITES):
        pb = per_building(s)
        for k, m in enumerate(METH):
            n = pb[m].n_ratio.dropna()
            sh = [(n < 0.999).mean(), ((n >= 0.999) & (n <= 1.001)).mean(), (n > 1.001).mean()]
            bottom = 0
            for v, c in zip(sh, ("fewer", "same", "more")):
                ax.bar(k, 100 * v, bottom=bottom, color=cat_c[c], width=0.7, ec="white", lw=0.4)
                bottom += 100 * v
        ax.set_xticks(range(4)); ax.set_xticklabels(["Unreg.", "ArcGIS", "B. Reg.", "DRP-Net"], rotation=30)
        ax.set_title(LABEL[s]); style(ax)
    axs[0].set_ylabel("share of buildings (%)")
    h = [Patch(fc=cat_c[c], label=l) for c, l in (("fewer", "fewer corners than the reference"),
                                                  ("same", "as many corners as the reference"),
                                                  ("more", "more corners than the reference"))]
    fig.legend(handles=h, loc="lower center", ncol=3, frameon=False, bbox_to_anchor=(0.5, -0.08))
    fig.tight_layout(w_pad=0.4)
    save(fig, "F09_corner_count_vs_reference")


# ── F10 choice of the additions on held-out data ─────────────────────────
def f10():
    v = pd.read_csv(os.path.join("results_tuning", "variants_all.csv"))
    ag = [pd.read_csv(os.path.join("results_tuning", f)) for f in ("arcgis_holdout.csv", "arcgis_proxy.csv", "arcgis_large.csv")]
    ag = pd.concat(ag)
    sets = [("holdout_8county", "Held-out Illinois tile\n(67 buildings, 0.3 m grid)"),
            ("osm_proxy", "Synthetic OSM outlines\n(300, 1 m grid)"),
            ("osm_large", "Large synthetic outlines\n(150, ≥ 2500 m²)")]
    show = [("V0", "earlier DRP-Net"), ("CAP1", "+ tolerance cap"), ("V0RRC", "+ wall re-fit"), ("CAP1RRC", "+ both (final)")]
    fig, axs = plt.subplots(1, 3, figsize=(7.2, 2.3))
    for ax, (s, title) in zip(axs, sets):
        t = v[v.site == s].set_index("arcgis_method")
        vals = [t.loc[k, "scene_iou"] if k in t.index else np.nan for k, _ in show]
        cols = ["#9fc1ea", "#9fc1ea", "#9fc1ea", DRP_C]
        ax.bar(range(len(show)), vals, color=cols, width=0.65)
        a = ag[ag.site == s]
        a1 = a[(a.arcgis_method == "RIGHT_ANGLES") & (a.k_cells == 1)].scene_iou.iloc[0]
        ax.axhline(a1, color=ARC_C, lw=0.9, ls="--")
        ax.axhline(a.scene_iou.max(), color=ARC_C, lw=0.9, ls=":")
        lo = min(np.nanmin(vals), a1) - 0.01
        ax.set_ylim(lo, max(np.nanmax(vals), a.scene_iou.max()) + 0.006)
        ax.set_xticks(range(len(show))); ax.set_xticklabels([l for _, l in show], rotation=30, ha="right")
        ax.set_title(title, fontsize=7.5); style(ax)
    axs[0].set_ylabel("scene IoU")
    h = [Line2D([], [], color=ARC_C, ls="--", lw=0.9, label="ArcGIS, right angles, one cell"),
         Line2D([], [], color=ARC_C, ls=":", lw=0.9, label="ArcGIS, best of 15 settings")]
    fig.legend(handles=h, loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.5, -0.12))
    fig.tight_layout(w_pad=0.5)
    save(fig, "F10_additions_chosen_on_heldout_data")


if __name__ == "__main__":
    names = sys.argv[2:] or ["f03", "f04", "f05", "f06", "f07", "f08", "f09", "f10"]
    for f in [globals()[n] for n in names]:
        try:
            f()
        except Exception as e:
            print("FAILED", f.__name__, repr(e))
