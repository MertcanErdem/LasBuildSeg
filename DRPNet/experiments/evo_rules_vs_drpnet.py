# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""EVO-build stopping rules (results/<site>/evo_decimation_sensitivity.csv, which do not depend on DRP-Net)
against DRP-Net's medians over the same buildings (the whole site, or evo_trace/sample.json).
Argument: results folder."""
import json, os, sys
import pandas as pd
R = sys.argv[1] if len(sys.argv) > 1 else "results"
for s in ["hicksdome", "france", "purdue", "england"]:
    ev = pd.read_csv(os.path.join(R, s, "evo_decimation_sensitivity.csv"))
    ev = ev[~ev.norm.astype(str).str.startswith(("stored", "oracle"))]   # stopping rules only
    pp = pd.read_csv(os.path.join(R, s, "per_polygon.csv")); d = pp[pp.method == "DRP-Net"]
    sp = os.path.join(R, s, "evo_trace", "sample.json")
    if os.path.exists(sp):
        smp = json.load(open(sp)); ids = smp if isinstance(smp, list) else smp["src"]
        d = d[d.pred_idx.isin(ids)]
    sim = ev[(ev.n_ratio >= 0.8) & (ev.n_ratio <= 1.25)]
    print(f"{s:10s} rules {len(ev):3d}  DRP n={len(d)} orient {d.orient_err_deg.median():.1f} IoU {d.iou.median():.3f} PoLiS {d.polis_m.median():.2f} | "
          f"EVO lowest orient {ev.orient.min():.1f}; at N 0.8-1.25 ({len(sim)} rules): IoU {sim.poly_iou.min():.3f}-{sim.poly_iou.max():.3f}, PoLiS {sim.polis.min():.2f}-{sim.polis.max():.2f}"
          f" -> DRP better orient under every rule: {d.orient_err_deg.median() < ev.orient.min()}, IoU: {d.iou.median() > sim.poly_iou.max()}, PoLiS: {d.polis_m.median() < sim.polis.min()}")
