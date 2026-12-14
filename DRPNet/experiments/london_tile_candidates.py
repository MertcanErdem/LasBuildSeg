# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
london_tile_candidates.py
=========================
Candidate windows for the City of London tile of Fig. 14: windows (160 m) with at least eight matched
buildings, ranked by: number of missed reference buildings touching the window; number of drawn
buildings whose DRP-Net IoU is below 0.6; DRP-Net area outside the reference above 8 %; then the
highest median DRP-Net building IoU. Draws the DRP-Net view of the best non-overlapping candidates.
    python london_tile_candidates.py <results> <out folder> [n]
"""
import os
import sys

import geopandas as gpd
import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from shapely.geometry import box as sbox
from shapely.ops import unary_union

R, OUT = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 4
gp = os.path.join(R, "england", "polygons.gpkg")
raw = gpd.read_file(gp, layer="Raw_input").set_index("src")
drp = gpd.read_file(gp, layer="DRP-Net")
ref = gpd.read_file(gp, layer="reference")
pp = pd.read_csv(os.path.join(R, "england", "per_polygon.csv"))
iou = pp[pp.method == "DRP-Net"].set_index("pred_idx").iou
ids = [i for i in iou.index if i in raw.index]
cen = np.array([[raw.geometry[i].centroid.x, raw.geometry[i].centroid.y] for i in ids])
bb = np.array([raw.geometry[i].bounds for i in ids])
v = iou.loc[ids].values
tree = raw.sindex
missed = np.array([sum(g.intersection(raw.geometry.iloc[k]).area for k in tree.query(g)) < 0.3 * g.area
                   for g in ref.geometry])
rb = np.array(ref.geometry.bounds)
h = 80.0
rows = []
for c in cen[:: max(1, len(cen) // 1200)]:
    inside = np.all(np.abs(cen - c) < h * 0.9, axis=1)
    if inside.sum() < 8:
        continue
    drawn = (bb[:, 0] < c[0] + h) & (bb[:, 2] > c[0] - h) & (bb[:, 1] < c[1] + h) & (bb[:, 3] > c[1] - h)
    touch = (rb[:, 0] < c[0] + h) & (rb[:, 2] > c[0] - h) & (rb[:, 1] < c[1] + h) & (rb[:, 3] > c[1] - h)
    n_missed = int(np.sum(missed & touch))
    n_bad = int(np.sum(v[drawn] < 0.6))
    w = sbox(c[0] - h, c[1] - h, c[0] + h, c[1] + h)
    A = unary_union(list(drp.cx[w.bounds[0]:w.bounds[2], w.bounds[1]:w.bounds[3]].geometry)).intersection(w)
    B = unary_union(list(ref.cx[w.bounds[0]:w.bounds[2], w.bounds[1]:w.bounds[3]].geometry)).intersection(w)
    spill = A.difference(B).area / B.area if B.area > 0 else 1.0
    rows.append(dict(x=c[0], y=c[1], missed=n_missed, bad=n_bad, spill=spill, median=float(np.median(v[drawn])),
                     n=int(drawn.sum())))
t = pd.DataFrame(rows)
t["spill_flag"] = t.spill > 0.08
t = t.sort_values(["missed", "bad", "spill_flag", "median"], ascending=[True, True, True, False])
picked = []
for _, r in t.iterrows():
    if all(max(abs(r.x - p.x), abs(r.y - p.y)) >= 2 * h for p in picked):
        picked.append(r)
    if len(picked) == N:
        break
print(pd.DataFrame(picked)[["missed", "bad", "spill", "median", "n", "x", "y"]].round(3).to_string())
fig, axs = plt.subplots(1, N, figsize=(3 * N, 3.2))
for ax, r, k in zip(axs, picked, range(N)):
    box = (r.x - h, r.y - h, r.x + h, r.y + h)
    ref.cx[box[0]:box[2], box[1]:box[3]].plot(ax=ax, fc="#d9d8d3", ec="none")
    g = drp.cx[box[0]:box[2], box[1]:box[3]]
    g.plot(ax=ax, fc="#2a78d6", alpha=0.18, ec="none")
    g.boundary.plot(ax=ax, color="#2a78d6", lw=0.7)
    ax.set_xlim(box[0], box[2]); ax.set_ylim(box[1], box[3]); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("candidate %d: missed %d, IoU<0.6: %d, spill %.0f %%, median %.2f" % (
        k + 1, r.missed, r.bad, 100 * r.spill, r["median"]), fontsize=7)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "london_tile_candidates.png"), dpi=130)
pd.DataFrame(picked).to_csv(os.path.join(OUT, "london_tile_candidates.csv"), index=False)
