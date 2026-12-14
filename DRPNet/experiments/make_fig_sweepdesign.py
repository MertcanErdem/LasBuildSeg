# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
make_fig_sweepdesign.py
=======================
Supplementary Fig. S1 (fig3.pdf): design of the parameter sweep, five boxes from parameter space
to result distribution. Redrawn on 9 Dec 2026 (the earlier drawing had no script and named the
wrong table); the result is reported in Table 3 of the paper.

    python code/make_fig_sweepdesign.py [output.pdf]
"""
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import gis_style as G  # noqa: E402

OUT = sys.argv[1] if len(sys.argv) > 1 else os.path.join(os.path.dirname(__file__), "..", "fig3.pdf")
G.use_style()
INK, EDGE = "#1f2d3d", "#41607e"
HEAD = ["#dbe5ee", "#c9d8e6", "#b4c9dd", "#9fb9d3", "#86a6c8"]
BOXES = [
    ("Parameter\nspace", [("Proposed", True), (r"$\alpha$: 7 values", False), (r"$K$: 5 kernels", False),
                          ("Baseline", True), ("5 controls", False)]),
    ("Full factorial\ngrid", [("Proposed", True), (r"7 $\times$ 5 = 35 runs", False), ("per site", False),
                              ("Baseline", True), (r"2$^5$ = 32 runs", False)]),
    ("Identical\npipeline", [("CSF ground filter", False), (r"$\rightarrow$ nDHM", False),
                             (r"$\rightarrow$ $h_T$, $\tau$", False), (r"$\rightarrow$ alpha shape", False),
                             (r"$\rightarrow$ gates, TRI", False)]),
    ("Evaluation", [("IoU, precision,", False), ("recall and", False), ("F1-score, against", False),
                    ("reference", False), ("footprints", False)]),
    ("Result\ndistribution", [(r"mean $\pm$ s.d.", False), ("per site and", False), ("per method,", False),
                              ("reported in", False), ("Table 3", True)]),
]

fig = plt.figure(figsize=(6.37, 2.06))
ax = fig.add_axes([0, 0, 1, 1])
ax.set_xlim(0, 100)
ax.set_ylim(0, 32.3)
ax.axis("off")
w, gap, x0, top, bot, head = 16.0, 3.9, 2.7, 29.5, 7.5, 6.6
for i, (title, rows) in enumerate(BOXES):
    x = x0 + i * (w + gap)
    ax.add_patch(FancyBboxPatch((x, bot), w, top - bot, boxstyle="round,pad=0,rounding_size=0.8",
                                fc="#f7f9fb", ec=EDGE, lw=0.9))
    ax.add_patch(FancyBboxPatch((x + 0.25, top - head), w - 0.5, head - 0.25,
                                boxstyle="round,pad=0,rounding_size=0.6", fc=HEAD[i], ec="none"))
    ax.text(x + w / 2, top - head / 2, title, ha="center", va="center", fontsize=8,
            fontweight="bold", color=INK, linespacing=1.0)
    for k, (txt, bold) in enumerate(rows):
        ax.text(x + w / 2, top - head - 2.4 - k * 2.95, txt, ha="center", va="center", fontsize=7,
                fontweight="bold" if bold else "normal", color=INK)
    if i < len(BOXES) - 1:
        ax.add_patch(FancyArrowPatch((x + w + 0.5, (top + bot) / 2 - 2), (x + w + gap - 0.5, (top + bot) / 2 - 2),
                                     arrowstyle="-|>", mutation_scale=7, color="#4d5a66", lw=0.8))
ax.text(50, 2.6, "Each cell of either grid is one run of the same pipeline, re-executable from an input file "
        "and the parameter values of that cell alone.", ha="center", va="center", fontsize=6.6,
        style="italic", color="#333333")
fig.savefig(OUT)
print("wrote", os.path.abspath(OUT))
