# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
make_parameter_sweep_figures.py
===============================
Figs. 9 (fig4.pdf) and 11 (fig7.pdf) and the numbers of Table 3, all from one file,
results/parameter_sweep.csv: every run of the parameter sweep at the four sites (35 of LasBuildSeg and
32 of the baseline each), with its settings and its scores against the reference footprints.
Purdue campus is scored against OpenStreetMap, like the regularisation experiments.

    python code/make_parameter_sweep_figures.py
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from scipy.stats import mannwhitneyu

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import gis_style as G  # noqa: E402

OUT = os.path.join(HERE, "..")
SITES = ["Hicks Dome", "City of London", "Bussy-Saint-Georges", "Purdue campus"]
D = pd.read_csv(os.path.join(OUT, "results", "parameter_sweep.csv"))
G.use_style()
plt.rcParams.update({"font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "xtick.labelsize": 8.5,
                     "ytick.labelsize": 8.5, "legend.fontsize": 9, "axes.linewidth": 0.8, "axes.edgecolor": "black",
                     "xtick.color": "black", "ytick.color": "black", "xtick.major.size": 3.5,
                     "ytick.major.size": 3.5, "savefig.bbox": None})


def get(site, method):
    return D[(D.site == site) & (D.method == method)]


def table3():
    rng = np.random.default_rng(0)
    for s in SITES:
        a, b = get(s, "LasBuildSeg"), get(s, "baseline")
        for n, g in (("L", a), ("B", b)):
            print(f"{s:20s} {n} n={len(g)} IoU {g.IoU.mean():.3f} +- {g.IoU.std():.3f}  F1 {g.F1.mean():.3f} +- "
                  f"{g.F1.std():.3f}  highest IoU {g.IoU.max():.3f}")
        x, y = a.IoU.values, b.IoU.values
        q = rng.choice(x, (20000, len(x))).mean(1) - rng.choice(y, (20000, len(y))).mean(1)
        print(f"{'':20s} gain {x.mean() - y.mean():.3f}, 95 % CI [{np.percentile(q, 2.5):.2f}, "
              f"{np.percentile(q, 97.5):.2f}], one-sided p = {mannwhitneyu(x, y, alternative='greater').pvalue:.2g}")


def fig_boxes():
    fig, axs = plt.subplots(2, 2, figsize=(491.632 / 72, 381.302 / 72), sharey=True)
    fig.subplots_adjust(left=0.068, right=0.995, top=0.955, bottom=0.105, wspace=0.055, hspace=0.24)
    for ax, s in zip(axs.ravel(), SITES):
        for j, m in enumerate(("IoU", "F1")):
            for meth, dx, c in (("LasBuildSeg", -0.15, "#79bd9a"), ("baseline", 0.15, "#f0a07c")):
                ax.boxplot([get(s, meth)[m]], positions=[j + dx], widths=0.25, patch_artist=True,
                           boxprops=dict(fc=c, ec="black", lw=0.9), medianprops=dict(color="black", lw=1.3),
                           whiskerprops=dict(lw=0.9), capprops=dict(lw=0.9),
                           flierprops=dict(marker="o", ms=2.8, mfc="none", mec="#444444", mew=0.7))
        ax.set_xlim(-0.57, 1.57); ax.set_ylim(0, 1)
        ax.set_xticks([0, 1]); ax.set_xticklabels(["IoU", "F1-score"]); ax.set_title(s, pad=4)
        ax.yaxis.grid(True, ls=":", color="#b5b5b5", lw=0.7); ax.set_axisbelow(True)
    for ax in axs[:, 0]:
        ax.set_ylabel("Score")
    fig.legend(handles=[Patch(fc="#79bd9a", ec="black", label="LasBuildSeg"),
                        Patch(fc="#f0a07c", ec="black", label="Baseline (Song and Jung, 2024)")],
               loc="lower center", ncol=2, frameon=False, bbox_to_anchor=(0.53, -0.005))
    fig.savefig(os.path.join(OUT, "fig4.pdf")); plt.close(fig)


def fig_alpha():
    col = {3: "#0b2f6b", 5: "#1f6fb4", 7: "#66add6", 9: "#b07d35", 11: "#8c3a2b"}
    fig, axs = plt.subplots(2, 2, figsize=(592.6 / 72, 367.03 / 72))
    fig.subplots_adjust(left=0.135, right=0.915, top=0.955, bottom=0.165, wspace=0.13, hspace=0.40)
    for i, (ax, s) in enumerate(zip(axs.ravel(), SITES)):
        g = get(s, "LasBuildSeg")
        for k in col:
            h = g[g.K == k].sort_values("alpha")
            ax.plot(h.alpha, h.IoU, "-o", color=col[k], lw=1.3, ms=3.8)
        ax.set_xscale("log"); ax.set_ylim(0, 1)
        t = sorted(g.alpha.unique()); ax.set_xticks(t); ax.set_xticklabels([f"{v:g}" for v in t]); ax.minorticks_off()
        ax.grid(True, ls=":", color="#b5b5b5", lw=0.7); ax.set_axisbelow(True)
        ax.set_title(s, pad=4); ax.set_xlabel("Alpha-shape scale $\\alpha$ (log scale)")
        if i % 2 == 0:
            ax.set_ylabel("IoU against reference")
        if s == "Purdue campus":
            ax.text(0.98, 0.95, "$\\alpha_{\\mathrm{max}}$ = 0.47 ftUS$^{-1}$", transform=ax.transAxes, ha="right",
                    va="top", fontsize=8.5)
    fig.legend(handles=[Line2D([], [], color=c, marker="o", ms=3.8, lw=1.3, label=f"Opening kernel $K$ = {k}")
                        for k, c in col.items()], loc="lower center", ncol=5, frameon=False,
               bbox_to_anchor=(0.5, -0.005), columnspacing=1.2, handlelength=1.6, fontsize=8.5)
    fig.savefig(os.path.join(OUT, "fig7.pdf")); plt.close(fig)


if __name__ == "__main__":
    table3(); fig_boxes(); fig_alpha(); print("wrote fig4.pdf and fig7.pdf")
