# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
analyse_diagnosis.py
====================
Summarises diagnosis.csv (from diagnose_sites.py) and draws the polygons on
which DRP-Net loses most, against the raw outline and the reference.

USAGE
-----
python analyse_diagnosis.py --site england --results ../results --out ../diagnosis
"""
import argparse, os
import numpy as np
import pandas as pd
import geopandas as gpd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

pd.set_option("display.width", 220)
pd.set_option("display.max_columns", 30)


def med(s):
    return round(float(np.nanmedian(s)), 3)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True)
    ap.add_argument("--results", default="../results")
    ap.add_argument("--out", default="../diagnosis")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    d = os.path.join(a.results, a.site)
    t = pd.read_csv(os.path.join(d, "diagnosis.csv"), index_col="pred_idx")
    t["d_polis"] = t.polis_m_drp - t.polis_m_raw
    t["d_iou"] = t.iou_drp - t.iou_raw
    t["d_polis_vw"] = t.polis_m_vw - t.polis_m_raw
    t["merged"] = np.where(t.n_ref_inside >= 2, "covers 2+ refs", "covers 0-1 ref")
    t["size_q"] = pd.qcut(t.area, 4, labels=["Q1 small", "Q2", "Q3", "Q4 large"])
    t["outcome"] = t.passed_step.map({0: "accepted", 1: "relaxed once",
                                      2: "relaxed twice", -1: "kept raw"})
    n = len(t)
    print(f"===== {a.site}: {n} matched polygons =====")
    print("median PoLiS  raw", med(t.polis_m_raw), " VW", med(t.polis_m_vw),
          " DRP no-net", med(t.polis_m_nonet), " DRP no-safeguard", med(t.polis_m_nosafe),
          " DRP", med(t.polis_m_drp))
    print("median IoU    raw", med(t.iou_raw), " DRP", med(t.iou_drp),
          "| DRP PoLiS worse than raw for", f"{(t.d_polis > 0).mean():.0%}", "of polygons")

    def grp(col):
        g = t.groupby(col, observed=True).agg(
            n=("area", "size"), area_m2=("area", "median"), raw_v=("raw_verts", "median"),
            ref_v=("ref_verts", "median"), drp_v=("n_verts_drp", "median"),
            dPoLiS_DRP=("d_polis", "median"), dPoLiS_VW=("d_polis_vw", "median"),
            dIoU_DRP=("d_iou", "median"))
        print(g.round(3).to_string()); print()

    print("\n-- by merging (extracted polygon covering several reference buildings)"); grp("merged")
    print("-- by size quartile"); grp("size_q")
    print("-- by safeguard outcome"); grp("outcome")
    kept = t[t.passed_step == -1]
    if len(kept):
        print("-- kept-raw polygons: mean displacement of each attempt, in cells")
        print(kept[["area", "raw_verts", "n_ref_inside", "disp0_cells", "disp1_cells",
                    "disp2_cells"]].describe().loc[["count", "50%", "min", "max"]].round(2).to_string())
    both = t.dropna(subset=["polis_m_nonet", "polis_m_nosafe"])
    print("\n-- network contribution (both without safeguard): PoLiS no-net",
          med(both.polis_m_nonet), "vs with net", med(both.polis_m_nosafe),
          "; IoU no-net", med(both.iou_nonet), "vs with net", med(both.iou_nosafe))
    # how much of the total PoLiS loss sits in merged polygons
    loss = t.d_polis.clip(lower=0)
    print("-- share of total PoLiS increase in merged polygons:",
          f"{loss[t.merged == 'covers 2+ refs'].sum() / loss.sum():.0%}",
          f"(they are {(t.merged == 'covers 2+ refs').mean():.0%} of polygons)")
    t.to_csv(os.path.join(a.out, f"{a.site}_diagnosis_table.csv"))

    # worst cases
    gp = os.path.join(d, "polygons.gpkg")
    raw = gpd.read_file(gp, layer="Raw_input").set_index("src")
    drp = gpd.read_file(gp, layer="DRP-Net").set_index("src")
    ref = gpd.read_file(gp, layer="reference")
    worst = t.sort_values("d_polis", ascending=False).head(12).index
    fig, axs = plt.subplots(3, 4, figsize=(12, 9))
    for ax, i in zip(axs.ravel(), worst):
        p = raw.geometry.loc[i]
        b = p.buffer(max(5, p.length * 0.03)).bounds
        ref.cx[b[0]:b[2], b[1]:b[3]].plot(ax=ax, fc="#d9d8d3", ec="#9a9994", lw=0.5)
        gpd.GeoSeries([p]).boundary.plot(ax=ax, color="#52514e", lw=0.8)
        if i in drp.index:
            gpd.GeoSeries([drp.geometry.loc[i]]).boundary.plot(ax=ax, color="#2a78d6", lw=1.3)
        r = t.loc[i]
        ax.set_title(f"#{i} {r.outcome}, refs={int(r.n_ref_inside)}\n"
                     f"PoLiS {r.polis_m_raw:.1f}->{r.polis_m_drp:.1f} m, "
                     f"v {int(r.raw_verts)}->{int(r.n_verts_drp)}", fontsize=8)
        ax.set_xlim(b[0], b[2]); ax.set_ylim(b[1], b[3])
        ax.set_aspect("equal"); ax.set_xticks([]); ax.set_yticks([])
    fig.suptitle(f"{a.site}: 12 largest PoLiS increases (grey fill = reference, "
                 f"dark = raw, blue = DRP-Net)", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(a.out, f"{a.site}_worst_cases.png"), dpi=110)
    print("figure:", os.path.join(a.out, f"{a.site}_worst_cases.png"))


if __name__ == "__main__":
    main()
