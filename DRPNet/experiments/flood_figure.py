# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
flood_figure.py
===============
Figure of the flood simulations (flood_experiment.py): one map per site and the computing
work. Each map shows the ground of the domain (shaded relief), where the simulated water
stood deeper than 0.1 m at its maximum (three classes of depth), and the buildings as they
were meshed (DRP-Net outlines); a building is marked when water deeper than 0.1 m stood
within WALL_M of its wall.

    python flood_experiment.py figure          (writes <results>/fig14.pdf and fig14.png)
"""
import json
import os

import numpy as np

import flood_experiment as fe

DEPTHS = (0.10, 0.30, 1.00)                         # m; class limits of the maximum depth
BLUES = ("#9ec5f4", "#2a78d6", "#0d366b")           # one hue, light to dark
LAND = "#dcdbd6"
DRY, WETB = "#52514e", "#eb6834"                    # building, building with water at the wall
BAR = {"reference": "#eda100", "raw": "#6250d6", "drpnet": "#1baf7a"}   # every bar also carries its value
NAME = {"reference": "reference footprints", "raw": "raw outlines", "drpnet": "DRP-Net outlines"}
TICK = {"hicksdome": "Hicks\nDome", "france": "Bussy-Saint-\nGeorges", "purdue": "Purdue\ncampus",
        "england": "City of\nLondon"}
INK, MUTED, GRID = "#0b0b0b", "#52514e", "#e1e0d9"
# labels on the maps: text, the point it names and the place of the text (m, in the frame of the map)
LABELS = {"hicksdome": [("creek channel", (174.0, 325.0), (150.0, 428.0))]}


def site_data(results, site):
    import shapely
    from scipy import ndimage
    import mesh_experiment as me
    out = os.path.join(results, site, "flood")
    d = np.load(os.path.join(out, "dtm.npz"))
    g = np.load(os.path.join(out, "max_depth_grid.npz"))
    dom, obs, _ = fe.flow_domain(results, site, "drpnet", os.path.join(out, "dtm.npz"))
    ox, oy = dom.bounds[:2]
    depth = g["drpnet"].astype(float)
    X, Y = np.meshgrid(g["x"], g["y"])
    inside = shapely.contains_xy(dom, (X + ox).ravel(), (Y + oy).ravel()).reshape(X.shape)
    # terrain on the grid of the depths
    col = X + ox - float(d["x0"]) - 0.5
    row = Y + oy - float(d["y0"]) - 0.5
    z = ndimage.map_coordinates(d["z_raw"].astype(float), [row, col], order=1, mode="nearest")
    blds = []
    for b in me.polys(obs):
        ring = b.buffer(fe.WALL_M)
        x0, y0, x1, y1 = ring.bounds
        c0, c1 = max(int(x0 - ox), 0), min(int(np.ceil(x1 - ox)) + 1, X.shape[1])
        r0, r1 = max(int(y0 - oy), 0), min(int(np.ceil(y1 - oy)) + 1, X.shape[0])
        wet = False
        if c1 > c0 and r1 > r0:
            m = shapely.contains_xy(ring, (X[r0:r1, c0:c1] + ox).ravel(), (Y[r0:r1, c0:c1] + oy).ravel())
            v = depth[r0:r1, c0:c1].ravel()[m]
            wet = bool(np.isfinite(v).any() and np.nanmax(v) >= DEPTHS[0])
        blds.append((np.asarray(b.exterior.coords) - [ox, oy], wet))
    return dict(depth=depth, inside=inside, z=z, blds=blds, dom=np.asarray(dom.exterior.coords) - [ox, oy],
                w=dom.bounds[2] - ox, h=dom.bounds[3] - oy)


def draw(results):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from matplotlib.colors import BoundaryNorm, LightSource, ListedColormap
    from matplotlib.patches import Patch

    plt.rcParams.update({"font.size": 7, "font.family": "sans-serif", "axes.linewidth": 0.5, "pdf.fonttype": 42})
    fig = plt.figure(figsize=(7.2, 5.75))
    gs = fig.add_gridspec(2, 3, width_ratios=[1, 1, 0.80], left=0.005, right=0.995, top=0.96, bottom=0.005,
                          wspace=0.04, hspace=0.07)
    cmap, norm = ListedColormap(BLUES), BoundaryNorm(list(DEPTHS) + [99.0], 3)
    ls = LightSource(315, 45)
    stats = {}
    for k, site in enumerate(fe.SITES):
        ax = fig.add_subplot(gs[k // 2, k % 2])
        D = site_data(results, site)
        ext = [0, D["depth"].shape[1], 0, D["depth"].shape[0]]
        relief = max(D["z"][D["inside"]].max() - D["z"][D["inside"]].min(), 1.0)
        hs = ls.hillshade(D["z"], vert_exag=float(np.clip(24.0 / relief, 2.0, 10.0)), dx=1, dy=1)
        land = np.where(D["inside"], 0.74 + 0.22 * hs, np.nan)
        ax.imshow(land, origin="lower", extent=ext, cmap="gray", vmin=0, vmax=1, interpolation="bilinear", zorder=1)
        wet = np.where(D["inside"] & (D["depth"] >= DEPTHS[0]), D["depth"], np.nan)
        ax.imshow(wet, origin="lower", extent=ext, cmap=cmap, norm=norm, interpolation="nearest", zorder=2)
        for xy, w in D["blds"]:
            ax.fill(xy[:, 0], xy[:, 1], facecolor=WETB if w else DRY, edgecolor=INK, linewidth=0.25, zorder=3)
        ax.plot(D["dom"][:, 0], D["dom"][:, 1], color=MUTED, lw=0.5, zorder=4)
        for text, xy, xyt in LABELS.get(site, []):
            ax.annotate(text, xy=xy, xytext=xyt, fontsize=6.5, color=INK, ha="center", va="bottom", zorder=6,
                        arrowprops=dict(arrowstyle="-", color=INK, lw=0.5, shrinkA=1.5, shrinkB=0))
        ax.set_xlim(-4, max(D["w"], 420) + 4)
        ax.set_ylim(-30, D["h"] + 4)
        ax.set_aspect("equal")
        ax.axis("off")
        ax.set_title("(%s) %s" % ("abcd"[k], fe.LABEL[site]), fontsize=7.5, loc="left", pad=2, color=INK)
        x0, y0 = 0.0, -14.0                                   # scale bar below the map
        ax.plot([x0, x0 + 100], [y0, y0], color=INK, lw=1.3, zorder=6, solid_capstyle="butt")
        ax.text(x0 + 106, y0, "100 m", ha="left", va="center", fontsize=6.5, zorder=6, color=INK)
        stats[site] = dict(n_b=len(D["blds"]), n_wet=sum(w for _, w in D["blds"]),
                           wet_m2=float(np.isfinite(wet).sum()), deepest_m=float(np.nanmax(D["depth"])))

    # legend of the maps
    axl = fig.add_subplot(gs[0, 2])
    axl.axis("off")
    hnd = [Patch(facecolor=LAND, edgecolor=MUTED, linewidth=0.4, label="ground, not flooded\n(water below 0.1 m)"),
           Patch(facecolor=BLUES[0], label="water 0.1 to 0.3 m deep"),
           Patch(facecolor=BLUES[1], label="water 0.3 to 1 m deep"),
           Patch(facecolor=BLUES[2], label="water deeper than 1 m"),
           Patch(facecolor=DRY, edgecolor=INK, linewidth=0.3, label="building"),
           Patch(facecolor=WETB, edgecolor=INK, linewidth=0.3, label="building with water deeper\nthan 0.1 m at its wall")]
    axl.legend(handles=hnd, loc="upper left", bbox_to_anchor=(0.02, 0.98), frameon=False, fontsize=6.6,
               handlelength=1.5, handleheight=1.1, labelspacing=0.75, borderaxespad=0,
               title="Maximum water depth,\nDRP-Net outlines", title_fontsize=7.2, alignment="left")

    # computing work
    df = pd.read_csv(os.path.join(results, "flood_experiment.csv"))
    axb = fig.add_subplot(gs[1, 2])
    pos = axb.get_position()
    top = pos.y1 + 0.085
    axb.set_position([pos.x0 + 0.088, pos.y0 + 0.085, pos.width - 0.118, pos.height - 0.135])
    fig.text(pos.x0 + 0.004, top, "(e) Computing work", fontsize=7.5, color=INK, va="top", ha="left")
    sets = ["reference", "raw", "drpnet"]
    fig.legend(handles=[Patch(facecolor=BAR[s], label=NAME[s]) for s in sets], loc="upper left",
               bbox_to_anchor=(pos.x0 + 0.004, top - 0.028), ncol=1, frameon=False, fontsize=6.4, handlelength=1.2,
               handleheight=0.8, labelspacing=0.25, borderaxespad=0)
    hbar = 0.24
    for i, site in enumerate(fe.SITES):
        for j, s in enumerate(sets):
            v = 100 * df[(df["site"] == site) & (df["footprints"] == s)]["element_updates_rel_raw"].dropna().values
            if v.size == 0:
                continue
            y = i + (j - 1) * (hbar + 0.02)
            axb.barh(y, v.mean(), height=hbar, color=BAR[s], zorder=3)
            if v.size > 1 and s != "raw":
                axb.plot([v.min(), v.max()], [y, y], color=INK, lw=0.8, zorder=4, solid_capstyle="butt")
            axb.text(max(v.max(), v.mean()) + 3, y, "%.0f" % v.mean(), va="center", ha="left", fontsize=6, color=INK,
                     zorder=5, bbox=dict(facecolor="white", edgecolor="none", pad=0.4))
    axb.axvline(100, color=MUTED, lw=0.5, zorder=2)
    axb.set_yticks(range(len(fe.SITES)))
    axb.set_yticklabels([TICK[s] for s in fe.SITES], fontsize=6.5)
    axb.invert_yaxis()
    axb.set_xlabel("element updates\n(raw outlines = 100)", fontsize=6.6)
    axb.set_xlim(0, max(135, axb.get_xlim()[1] * 1.12))
    axb.set_xticks([0, 50, 100])
    axb.xaxis.grid(True, color=GRID, lw=0.5, zorder=0)
    axb.set_axisbelow(True)
    for sp in ("top", "right", "left"):
        axb.spines[sp].set_visible(False)
    axb.tick_params(axis="y", length=0)
    axb.tick_params(axis="x", width=0.4, length=2, labelsize=6.5)
    for f in ("fig14.pdf", "fig14.png"):
        fig.savefig(os.path.join(results, f), dpi=400)
    with open(os.path.join(results, "flood_figure_stats.json"), "w") as f:
        json.dump(stats, f, indent=1)
    print("wrote fig14.pdf and fig14.png in", results)
    print(json.dumps(stats))


if __name__ == "__main__":
    draw("../results")
