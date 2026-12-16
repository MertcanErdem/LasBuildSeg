# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
make_fig_training.py
====================
Fig. 6: how DRP-Net's training examples are made. Three held-out OpenStreetMap outlines (rows):
the outline resampled to 128 vertices, a copy perturbed as in training (Gaussian noise
sigma = 0.03, rotation within +-5 deg, scaling within +-10 %) and the network's output.
Rows 1 and 3: Kuala Lumpur validation outlines (results/proxy_osm_lonlat.json, nos. 75 and 242);
row 2: a U-shaped Munich outline (results/fig6_munich_outline.json). None was used in
training.
Run from DRPNet/:
    python experiments/make_fig_training.py weights/drpnet_weights.pth fig_training.pdf
"""
import json, os, sys
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "drpnet"))
from osmregulirizeai import UltimateBuildingRegularizer

INK, RAW_C, DRP_C, GRID = "#0b0b0b", "#52514e", "#2a78d6", "#e4e3df"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
                     "font.size": 8, "axes.titlesize": 8, "pdf.fonttype": 42,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.03})
W, OUT = sys.argv[1], sys.argv[2]
reg = UltimateBuildingRegularizer()
reg.device = torch.device("cpu")
reg.dlss_model.load_state_dict(torch.load(W, map_location="cpu", weights_only=True))
reg.dlss_model.eval()
kl = json.load(open(os.path.join("results", "proxy_osm_lonlat.json")))
mu = json.load(open(os.path.join("results", "fig6_munich_outline.json")))
rows = [kl[75], mu[0], kl[242]]
rng = np.random.default_rng(3)
fig, axs = plt.subplots(3, 3, figsize=(3.9, 4.05))
for i, p in enumerate(rows):
    p = np.asarray(p, dtype=float)
    if np.allclose(p[0], p[-1]):
        p = p[:-1]
    lon0, lat0 = p.mean(0)
    xy = np.c_[(p[:, 0] - lon0) * 111320 * np.cos(np.radians(lat0)), (p[:, 1] - lat0) * 110540]
    n, _, _ = reg.normalize_poly(reg.resample_polygon(xy, 128))
    ang = np.radians(rng.uniform(-5, 5)); sc = rng.uniform(0.9, 1.1)
    Rm = np.array([[np.cos(ang), -np.sin(ang)], [np.sin(ang), np.cos(ang)]])
    noisy = (n @ Rm.T) * sc + rng.normal(0, 0.03, n.shape)
    with torch.no_grad():
        out = reg.dlss_model(torch.tensor(noisy.T, dtype=torch.float32).unsqueeze(0)).numpy()[0].T
    for j, (t, q, col) in enumerate([("OpenStreetMap outline", n, INK), ("perturbed input", noisy, RAW_C),
                                     ("network output", out, DRP_C)]):
        ax = axs[i, j]
        ax.plot(*np.vstack([q, q[:1]]).T, color=col, lw=0.9)
        ax.plot(q[:, 0], q[:, 1], ".", ms=1.2, color=col)
        ax.set_xlim(-1.25, 1.25); ax.set_ylim(-1.25, 1.25); ax.set_aspect("equal")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_color(GRID)
        if i == 0:
            ax.set_title(t, fontsize=7)
fig.tight_layout(h_pad=0.15, w_pad=0.15)
fig.savefig(OUT, dpi=300)
fig.savefig(os.path.splitext(OUT)[0] + ".png", dpi=220)
print("wrote", OUT)
