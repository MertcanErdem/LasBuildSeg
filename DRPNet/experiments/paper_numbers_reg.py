# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""Prints the DRP-Net numbers quoted in Section 4.4 from results/<site>/ (scene.csv, per_polygon.csv,
info.json). Optional argument: results folder (default results)."""
import json, os, sys
import numpy as np, pandas as pd
R = sys.argv[1] if len(sys.argv) > 1 else "results"
S = ["hicksdome", "england", "france", "purdue"]
sc = {s: pd.read_csv(os.path.join(R, s, "scene.csv")).set_index("method").iou for s in S}
pp = {s: pd.read_csv(os.path.join(R, s, "per_polygon.csv")) for s in S}
med = lambda s, m, c: pp[s][pp[s].method == m][c].median()
D = "DRP-Net"
print("scene IoU raw / DRP:", [(round(sc[s]["Raw input"], 3), round(sc[s][D], 3), round(sc[s]["Raw input"] - sc[s][D], 4)) for s in S])
print("median N-ratio DRP:", [round(med(s, D, "n_ratio"), 2) for s in S])
print("share N==1 DRP %:", [round(100 * np.isclose(pp[s][pp[s].method == D].n_ratio, 1).mean()) for s in S])
print("median vertices DRP:", [med(s, D, "n_verts") for s in S])
print("orientation raw / DRP:", [(round(med(s, "Raw input", "orient_err_deg"), 1), round(med(s, D, "orient_err_deg"), 1)) for s in S])
d = pp["france"][pp["france"].method == D].orient_err_deg
print("Bussy: below 3 deg", int((d < 3).sum()), "above 6 deg", int((d > 6).sum()), "of", len(d))
print("PoLiS DRP:", [round(med(s, D, "polis_m"), 2) for s in S], " raw:", [round(med(s, "Raw input", "polis_m"), 2) for s in S])
meths = ["Raw input", "Douglas-Peucker", "Visvalingam-Whyatt", "Convex hull", "Min. bounding rect.", "Axis-grid snap", "Right-angle ortho.", "Edge collapse", D]
for s in S:
    pol = {m: med(s, m, "polis_m") for m in meths}; ori = {m: med(s, m, "orient_err_deg") for m in meths}
    print(f"  {s}: lowest PoLiS {min(pol, key=pol.get)} ({min(pol.values()):.2f}); lowest orientation {min(ori, key=ori.get)} ({min(ori.values()):.1f})")
print("ablation scene IoU (full - variant):")
for v in ["DRP-Net: original settings", "DRP-Net: no safeguard", "DRP-Net: safeguard 0.5 cell", "DRP-Net: safeguard 2 cells", "DRP-Net: no cap", "DRP-Net: no re-fit", "DRP-Net: network only", "DRP-Net: optimisation only", "DRP-Net: proxy-tuned tolerances"]:
    print(f"  {v:34s}", [round(sc[s][D] - sc[s][v], 3) for s in S], " PoLiS diff (variant-full):", [round(med(s, v, "polis_m") - med(s, D, "polis_m"), 2) for s in S],
          " N:", [round(med(s, v, "n_ratio"), 2) for s in S], " orient:", [round(med(s, v, "orient_err_deg"), 1) for s in S])
for s in S:
    st = json.load(open(os.path.join(R, s, "info.json")))["safeguard_steps"]["full"]; n = sum(st.values())
    print(f"  safeguard kept extracted outline at {s}: {100 * st.get('-1', 0) / n:.1f} % ({st.get('-1', 0)} of {n})")
print("DRP time per polygon, median ms:", [round(med(s, D, "time_ms")) for s in S])
