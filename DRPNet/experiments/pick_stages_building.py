# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""Candidates for the DRP-Net steps figure (Fig. 7): buildings on which optimisation (d->e), axis
snapping (e->f) and wall re-fit (f->g) each move the outline visibly (mean boundary shift in grid
cells) and the final outline is closer to the reference than the consolidated one. Only buildings
whose last panel equals DRP-Net's output are kept.
USAGE: python experiments/pick_stages_building.py   (from DRPNet/; writes results/stages_candidates.csv)"""
import os, sys
import numpy as np, pandas as pd, geopandas as gpd
from shapely.geometry import Polygon
from shapely.affinity import translate
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_reg_figures as M
R = "results"; rows = []
P = lambda q: Polygon(q).buffer(0)
shift = lambda a, b, g: P(a).symmetric_difference(P(b)).area / max(P(a).length, 1e-9) / g
def dist(q, r):
    B = r.exterior; E = P(q).exterior
    return float(np.mean([B.distance(E.interpolate(t, normalized=True)) for t in np.linspace(0, 1, 200, endpoint=False)]))
for site in ["hicksdome", "france", "purdue", "england"]:
    grid = M.GRID_M[site]
    g = gpd.read_file(os.path.join(R, site, "polygons.gpkg"), layer="Raw_input")
    ref = gpd.read_file(os.path.join(R, site, "polygons.gpkg"), layer="reference")
    pp = pd.read_csv(os.path.join(R, site, "per_polygon.csv")); raw = pp[pp.method == "Raw input"].set_index("pred_idx")
    drp = M.DRPNet(os.path.join(R, "drpnet_weights.pth"), os.path.join(R, "drpnet_training.json")); drp.grid = grid
    for idx in raw.index[raw.match_iou >= 0.6]:
        poly = g[g.src == idx].geometry.iloc[0]; pts = np.asarray(poly.exterior.coords)[:-1]
        try:
            st, o = M.drp_stages(drp, pts, grid)
            sd, se, sf, sg = (st[k] for k in ("(d) consolidated", "(e) optimisation", "(f) axis snapping", "(g) wall re-fit"))
            m_de, m_ef, m_fg = shift(sd, se, grid), shift(se, sf, grid), shift(sf, sg, grid)
            if min(m_de, m_ef, m_fg) < 0.1:
                continue
            fin = np.asarray(drp.run(poly, "full").exterior.coords)[:-1] - o
            if P(fin).symmetric_difference(P(sg)).area / P(fin).area > 0.005:
                continue
            r = translate(ref.geometry.iloc[int(raw.loc[idx, "gt_idx"])], -o[0], -o[1])
            iou = lambda q: P(q).intersection(r).area / P(q).union(r).area
            rows.append(dict(site=site, idx=int(idx), raw_v=len(pts), area=round(poly.area), nv=[len(x) for x in (sd, se, sf, sg)],
                             shift_de=round(m_de, 2), shift_ef=round(m_ef, 2), shift_fg=round(m_fg, 2),
                             dist=[round(dist(x, r) / grid, 2) for x in (sd, se, sf, sg)],
                             iou=[round(iou(x), 3) for x in (sd, se, sf, sg)]))
        except Exception:
            continue
    print(site, "done", flush=True)
d = pd.DataFrame(rows)
d["better"] = [x[3] < x[0] for x in d.dist]
d["each_better"] = [x[1] <= x[0] + 0.02 and x[2] <= x[1] + 0.02 and x[3] < x[2] for x in d.dist]
d = d.sort_values(["each_better", "better", "shift_ef"], ascending=False)
pd.set_option("display.width", 250); print(len(d), "buildings where all three steps move the outline")
print(d.head(15).to_string(index=False)); d.to_csv(os.path.join(R, "stages_candidates.csv"), index=False)
