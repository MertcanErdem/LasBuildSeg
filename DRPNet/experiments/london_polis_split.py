# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""City of London: DRP-Net PoLiS against the raw outline for polygons that cover one reference building
and for polygons that cover several (reference buildings with at least half their area inside the raw
polygon). Argument: results folder."""
import os, sys
import numpy as np, pandas as pd, geopandas as gpd
R = sys.argv[1]; s = "england"
allp = os.path.join(R, s, "all_methods.gpkg")
raw = gpd.read_file(allp, layer="Raw input").set_index("src"); ref = gpd.read_file(allp, layer="reference")
ref = ref.assign(rid=range(len(ref)), ra=ref.area)
ov = gpd.overlay(ref[["rid", "ra", "geometry"]], raw.reset_index()[["src", "geometry"]], how="intersection", keep_geom_type=True)
ov = ov[ov.area / ov.ra >= 0.5]; ncov = ov.groupby("src").rid.nunique()
pp = pd.read_csv(os.path.join(R, s, "per_polygon.csv"))
a = pp[pp.method == "Raw input"].set_index("pred_idx").polis_m; b = pp[pp.method == "DRP-Net"].set_index("pred_idx").polis_m
d = pd.DataFrame({"raw": a, "drp": b}).dropna(); d["n"] = ncov.reindex(d.index).fillna(0)
one, sev = d[d.n <= 1], d[d.n >= 2]
ex = (d.drp - d.raw); print(f"median PoLiS raw {d.raw.median():.2f} DRP {d.drp.median():.2f}")
print(f"one building: median change {(one.drp - one.raw).median():.3f} m, median raw {one.raw.median():.2f} DRP {one.drp.median():.2f}  (n={len(one)})")
print(f"several: share of polygons {100 * len(sev) / len(d):.0f} %, share of summed excess {100 * ex[d.n >= 2].sum() / ex.sum():.0f} %")
