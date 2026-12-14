# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
london_tile_options.py
======================
The ten best City of London windows for Fig. 14 under the tile rule of make_reg_figures.py
(fewest missed or merged reference buildings; fewest poorly fitting or stepped DRP-Net outlines;
DRP-Net area outside the reference above 8 % ranked lower; highest median building IoU), non-overlapping, each
drawn as in Fig. 14 (unregularised, minimum bounding rectangle, ArcGIS, DRP-Net). Writes two sheets of
five options and options.csv with the window centres, so a chosen option can be fixed in the figure.
    python london_tile_options.py <results> <out folder>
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
os.makedirs(OUT, exist_ok=True)
site, h, N = "england", 80.0, 10
INK, GRID = "#0b0b0b", "#e4e3df"
REF_FILL, RAW_C, DRP_C, ARC_C = "#d9d8d3", "#52514e", "#2a78d6", "#b2361f"
plt.rcParams.update({"font.family": "serif", "font.serif": ["Times New Roman", "DejaVu Serif"],
                     "font.size": 8, "pdf.fonttype": 42, "savefig.bbox": "tight", "savefig.pad_inches": 0.03})

gp = os.path.join(R, site, "polygons.gpkg")
raw = gpd.read_file(gp, layer="Raw_input").set_index("src")
ref = gpd.read_file(gp, layer="reference")
drp = gpd.read_file(gp, layer="DRP-Net")
mbr = gpd.read_file(gp, layer="Min_bounding_rect")
arc = gpd.read_file(os.path.join(R, "arcgis", f"{site}__RIGHT_ANGLES__k1.shp"))
if arc.crs != ref.crs:
    arc = arc.to_crs(ref.crs)
pp = pd.read_csv(os.path.join(R, site, "per_polygon.csv"))
iou = pp[pp.method == "DRP-Net"].set_index("pred_idx").iou
ids = [i for i in iou.index if i in raw.index]
cen = np.array([[raw.geometry[i].centroid.x, raw.geometry[i].centroid.y] for i in ids])
v = iou.loc[ids].values
bb = np.array([raw.geometry[i].bounds for i in ids])
rb = np.array(ref.geometry.bounds)
ab = np.array(raw.geometry.bounds)
tree, rtree = raw.sindex, ref.sindex
missed = np.array([sum(g.intersection(raw.geometry.iloc[k]).area for k in tree.query(g)) < 0.3 * g.area
                   for g in ref.geometry])
merged = np.array([sum(ref.geometry.iloc[k].intersection(g).area >= 0.5 * ref.geometry.iloc[k].area
                       for k in rtree.query(g)) >= 2 for g in raw.geometry])
dg = drp.set_index("src").geometry
stepped = np.array([i in dg.index and dg[i] is not None and dg[i].geom_type == "Polygon" and
                    (len(dg[i].exterior.coords) - 1 > 16 or dg[i].equals_exact(raw.geometry[i], 1e-6)) for i in ids])
rows = []
for c in cen[:: max(1, len(cen) // 1500)]:
    if np.all(np.abs(cen - c) < h * 0.9, axis=1).sum() < 8:
        continue
    touch = (rb[:, 0] < c[0] + h) & (rb[:, 2] > c[0] - h) & (rb[:, 1] < c[1] + h) & (rb[:, 3] > c[1] - h)
    atouch = (ab[:, 0] < c[0] + h) & (ab[:, 2] > c[0] - h) & (ab[:, 1] < c[1] + h) & (ab[:, 3] > c[1] - h)
    drawn = (bb[:, 0] < c[0] + h) & (bb[:, 2] > c[0] - h) & (bb[:, 1] < c[1] + h) & (bb[:, 3] > c[1] - h)
    w = sbox(c[0] - h, c[1] - h, c[0] + h, c[1] + h)
    A = unary_union(list(drp.cx[w.bounds[0]:w.bounds[2], w.bounds[1]:w.bounds[3]].geometry)).intersection(w)
    B = unary_union(list(ref.cx[w.bounds[0]:w.bounds[2], w.bounds[1]:w.bounds[3]].geometry)).intersection(w)
    spill = A.difference(B).area / B.area if B.area > 0 else 1.0
    rows.append(dict(x=c[0], y=c[1], missed=int(np.sum(missed & touch)), merged=int(np.sum(merged & atouch)),
                     faults=int(np.sum((v[drawn] < 0.6) | stepped[drawn])), spill=spill,
                     median=float(np.median(v[drawn])), buildings=int(drawn.sum())))
t = pd.DataFrame(rows)
t["mm"] = t.missed + t.merged
t["spill_flag"] = t.spill > 0.08
t = t.sort_values(["mm", "faults", "spill_flag", "median"], ascending=[True, True, True, False])
picked = []
for _, r in t.iterrows():
    if all(max(abs(r.x - p.x), abs(r.y - p.y)) >= 2 * h for p in picked):
        picked.append(r)
    if len(picked) == N:
        break
opt = pd.DataFrame(picked).reset_index(drop=True)
opt.index = opt.index + 1
opt.to_csv(os.path.join(OUT, "options.csv"), index_label="option")
print(opt[["missed", "merged", "faults", "spill", "median", "buildings"]].round(3).to_string())

layers = [("Extracted (raw)", raw.reset_index(), RAW_C, False), ("Minimum bounding rectangle", mbr, RAW_C, False),
          ("ArcGIS", arc, ARC_C, False), ("DRP-Net", drp, DRP_C, True)]
for sheet, chunk in enumerate((range(1, 6), range(6, 11)), 1):
    fig, axs = plt.subplots(4, 5, figsize=(9.0, 7.4))
    for j, k in enumerate(chunk):
        r = opt.loc[k]
        box = (r.x - h, r.y - h, r.x + h, r.y + h)
        rr = ref.cx[box[0]:box[2], box[1]:box[3]]
        for i, (lab, g, col, fill) in enumerate(layers):
            ax = axs[i, j]
            gg = g.cx[box[0]:box[2], box[1]:box[3]]
            rr.plot(ax=ax, fc=REF_FILL, ec="none")
            if fill:
                gg.plot(ax=ax, fc=DRP_C, alpha=0.18, ec="none")
            gg.boundary.plot(ax=ax, color=col, lw=0.7)
            ax.set_xlim(box[0], box[2]); ax.set_ylim(box[1], box[3]); ax.set_aspect("equal")
            ax.set_xticks([]); ax.set_yticks([])
            for sp in ax.spines.values():
                sp.set_color(GRID)
            if j == 0:
                ax.set_ylabel(lab if len(lab) < 20 else "Min. bounding\nrectangle", fontsize=7.5)
        axs[0, j].set_title("Option %d\nmissed %d, merged %d, faults %d\nspill %.0f %%, median IoU %.2f" % (
            k, r.missed, r.merged, r.faults, 100 * r.spill, r["median"]), fontsize=7)
    fig.tight_layout(h_pad=0.3, w_pad=0.3)
    fig.savefig(os.path.join(OUT, "london_options_%d-%d.png" % (chunk[0], chunk[-1])), dpi=150)
    plt.close(fig)
    print("wrote sheet", sheet)
