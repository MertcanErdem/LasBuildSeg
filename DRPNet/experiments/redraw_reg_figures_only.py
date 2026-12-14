# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
redraw_reg_figures_only.py
==========================
Redraws only fig10.pdf (DRP-Net architecture and training), fig11.pdf (DRP-Net steps on one
building) and fig12.pdf (boundary metrics) with make_reg_figures.py. Running make_reg_figures.py
itself would also overwrite fig13.pdf (now drawn by make_gis_figures.py) and the LaTeX tables.
Run from Revised/:
    python code/redraw_reg_figures_only.py
"""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import pandas as pd  # noqa: E402

import make_reg_figures as M  # noqa: E402

RES = os.path.join(HERE, "..", "results")
FIGS = os.path.join(HERE, "..")
pp = pd.concat([pd.read_csv(os.path.join(RES, s, "per_polygon.csv")) for s in M.SITES])
train = json.load(open(os.path.join(RES, "drpnet_training.json")))
drp = M.DRPNet(os.path.join(RES, "drpnet_weights.pth"), os.path.join(RES, "drpnet_training.json"))
M.fig_architecture(train, FIGS)
print("stage-figure polygon:", M.fig_stages(drp, RES, FIGS))
M.fig_metrics(pp, FIGS)
print("wrote fig10.pdf, fig11.pdf, fig12.pdf")
