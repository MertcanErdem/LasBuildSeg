# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
flood_experiment.py
===================
Footprints as obstacles in a two-dimensional flood simulation, at the four test sites.

For each site a flow domain is meshed three times with buildings as holes: with the
reference footprints, with the raw extracted outlines and with the DRP-Net outlines
(the same preparation of every footprint set and the same Triangle settings as in
mesh_experiment.py). A synthetic storm is then simulated on each mesh with ANUGA
(shallow-water equations, finite volumes on triangles, explicit time stepping):

  domain      Hicks Dome: the flow domain of mesh_experiment.py (bounding box of the
              footprints extended by 20 m), clipped to the laser tile. Other sites: the
              square window of WINDOW_M metres that contains the most reference
              buildings (search step 20 m), because the whole tiles are too large to
              simulate. The rule is fixed here and uses no result of any simulation.
  terrain     bare-earth DTM gridded at 1 m from the laser returns that the data provider
              classified as ground (class 2; class 9, water, where present), linear
              interpolation where a cell has no such return (under buildings, dense
              canopy, water). It is smoothed to the scale of the mesh (Gaussian,
              SIGMA_M) and averaged over each element (three vertices, three edge
              midpoints and the centroid).
  rain        uniform, RAIN_MM_H for RAIN_MIN minutes
  buildings   holes with reflective walls; rain that falls on a building is not routed
  outer edge  open: water that reaches the edge of the domain leaves it (--outer closed
              gives a reflective edge instead)
  friction    uniform Manning coefficient
  no infiltration and no drainage network
  time step   chosen by the solver, at most MAX_DT (the dry start would otherwise take one
              step per output interval)
  invalid elements
              In the City of London mesh of the reference footprints, 31 elements (13 m2,
              0.01 % of the flow area) in 14 notches of two small round structures became
              invalid (not a number) at the second time step, whatever the largest time
              step, the element size, the outer edge or the solver variant. They adjoin
              wall elements whose own centroid and two neighbouring centroids lie exactly
              on one line, a layout that the snapping of the preparation creates only
              there and that leaves the solver's gradient undefined. A run in which any
              element becomes invalid is therefore repeated on the same mesh with every
              vertex displaced by a random distance of at most JITTER_M (1 mm), which
              removes the exact alignment; the column jitter_m of the results says which
              runs these are (the two reference runs at City of London), and the first
              attempt is kept as reference_first_try_31_invalid_elements.npz.

Two earlier runs at Hicks Dome are kept for the record and are NOT used in the manuscript:
  results/hicksdome/flood_v1_open_boundary     terrain = DSM minus the height model of the
      workflow, sampled at element centroids, open edge;
  results/hicksdome/flood_v2_closed_csf_terrain  the same terrain smoothed, closed edge.
Both used the ground surface that the workflow builds to find buildings (cloth
simulation). That surface is accurate on open ground (within 0.1 m of the provider's
ground returns) but bridges the incised, wooded creek: there it lies up to 1.5 m below the
ground returns, which created a basin that does not exist and, with the closed edge, a
lake up to 1.9 m deep. The terrain is therefore now built from the provider's ground
returns, independently of the workflow.

  prepare   chooses the domain and writes the DTM of one site to <out>/dtm.npz
  mesh      builds the three meshes and prints their size (no simulation)
  run       one simulation: --set reference | raw | drpnet; writes <out>/<set>.npz
  compare   reads the results of one site, writes <out>/flood_experiment.csv and the
            gridded maxima
  summary   collects the four sites in <results>/flood_experiment.csv
  figure    draws the flood maps of the four sites and the computing work

USAGE (from this folder)
    python flood_experiment.py prepare --site hicksdome --lidar <folder with the .laz files>
    python flood_experiment.py run --site hicksdome --set reference      (then raw, drpnet)
    python flood_experiment.py run --site hicksdome --set reference --area-scale 0.95 --tag _control
    python flood_experiment.py compare --site hicksdome
    python flood_experiment.py summary
    python flood_experiment.py figure
Needs anuga (4.2), triangle, laspy with a LAZ backend, geopandas, shapely>=2, pyproj, scipy,
matplotlib.
"""
import argparse
import json
import os
import time

import numpy as np

FT_US = 1200.0 / 3937.0
# laser file, its coordinate system and the length of its unit in metres
LIDAR = {
    "hicksdome": dict(file="USGS_LPC_IL_HicksDome_FluorsparDistrict_2019_D19_2339_5650.laz", epsg=6457, unit=FT_US,
                      window="footprints"),
    "france": dict(file="LHD_FXX_0679_6859_PTS_O_LAMB93_IGN69.laz", epsg=2154, unit=1.0, window="densest"),
    "england": dict(file="TQ3580_P_12151_20201212_20201212.laz", epsg=27700, unit=1.0, window="densest"),
    "purdue": dict(file="LAS_Purdue.copc.laz", epsg=2968, unit=FT_US, window="densest"),
}
SITES = ["hicksdome", "france", "purdue", "england"]
LABEL = {"hicksdome": "Hicks Dome", "france": "Bussy-Saint-Georges", "purdue": "Purdue campus",
         "england": "City of London"}
LAYER = {"reference": "reference", "raw": "Raw input", "drpnet": "DRP-Net"}
GROUND_CLASSES = (2, 9)     # ground; water where the provider classified it
WINDOW_M = 420.0            # side of the window at the large sites (0.176 km2, the flow area at Hicks Dome)
WINDOW_STEP = 20.0          # m; search step of the window
MARGIN_M = 40.0             # m; terrain gridded beyond the domain
RAIN_MM_H = 60.0            # rain intensity
RAIN_MIN = 60.0             # storm duration
END_MIN = 75.0              # simulated time
MANNING = 0.03
YIELD_S = 60.0
MAX_DT = 1.0                # s; the dry start would otherwise take one step per output interval
JITTER_M = 0.001            # m; vertex displacement of a run repeated because elements became invalid
SIGMA_M = 2.5               # m; half the target edge length of the mesh (5 m)
NEAR_M = 20.0               # m; "near a building" in the comparison
WALL_M = 3.0                # m; ground "at the wall" of a building
WET = (0.05, 0.10, 0.30)    # m; depth thresholds of the flooded extent


def out_dir(a):
    return a.out or os.path.join(a.results, a.site, "flood")


# ------------------------------------------------------------------ domain and DTM
def tile_polygon(header, cfg, utm, inset_m=2.0):
    """Area covered by the laser tile, in the coordinate system of the footprints."""
    from pyproj import Transformer
    from shapely.geometry import Polygon
    m = inset_m / cfg["unit"]
    xa, ya, xb, yb = header.mins[0] + m, header.mins[1] + m, header.maxs[0] - m, header.maxs[1] - m
    t = np.linspace(0, 1, 11)[:-1]
    ring = np.vstack([np.c_[xa + (xb - xa) * t, np.full(10, ya)], np.c_[np.full(10, xb), ya + (yb - ya) * t],
                      np.c_[xb - (xb - xa) * t, np.full(10, yb)], np.c_[np.full(10, xa), yb - (yb - ya) * t]])
    X, Y = Transformer.from_crs(cfg["epsg"], utm, always_xy=True).transform(ring[:, 0], ring[:, 1])
    return Polygon(np.c_[X, Y])


def densest_window(px, py, tile, side=WINDOW_M, step=WINDOW_STEP, inset=MARGIN_M):
    """Square window with the most reference buildings (representative points px, py)."""
    from shapely.geometry import box
    inner = tile.buffer(-inset)
    x0, y0, x1, y1 = inner.bounds
    xs = np.arange(np.ceil(x0 / step) * step, x1 - side + 1e-6, step)
    ys = np.arange(np.ceil(y0 / step) * step, y1 - side + 1e-6, step)
    n = int(round(side / step))
    H, _, _ = np.histogram2d(px, py, bins=[np.r_[xs, xs[-1] + step * np.arange(1, n + 1)],
                                           np.r_[ys, ys[-1] + step * np.arange(1, n + 1)]])
    C = np.zeros((H.shape[0] + 1, H.shape[1] + 1))
    C[1:, 1:] = H.cumsum(0).cumsum(1)
    cnt = C[n:, n:] - C[:-n, n:] - C[n:, :-n] + C[:-n, :-n]          # (len(xs), len(ys))
    order = np.lexsort((np.tile(ys, len(xs)), np.repeat(xs, len(ys)), -cnt.ravel()))
    for k in order:                                                    # most buildings first, then west, south
        i, j = divmod(int(k), len(ys))
        w = box(xs[i], ys[j], xs[i] + side, ys[j] + side)
        if inner.contains(w):
            return w, int(cnt[i, j])
    raise RuntimeError("no window fits in the tile")


def prepare(a):
    import geopandas as gpd
    import laspy
    import shapely
    from pyproj import Transformer
    from scipy import ndimage
    from scipy.interpolate import griddata
    from shapely.geometry import box

    cfg = LIDAR[a.site]
    gpkg = os.path.join(a.results, a.site, "all_methods.gpkg")
    ref, raw = gpd.read_file(gpkg, layer="reference"), gpd.read_file(gpkg, layer="Raw input")
    utm = ref.crs.to_epsg()
    path = os.path.join(a.lidar, cfg["file"])
    with laspy.open(path) as f:
        tile = tile_polygon(f.header, cfg, utm)
        if cfg["window"] == "footprints":
            x0, y0, x1, y1 = np.r_[ref.total_bounds[:2].clip(max=raw.total_bounds[:2]),
                                   ref.total_bounds[2:].clip(min=raw.total_bounds[2:])]
            domain = box(x0 - 20, y0 - 20, x1 + 20, y1 + 20).intersection(tile)
            n_in = int(shapely.contains(domain, ref.geometry.representative_point().values).sum())
        else:
            rp = ref.geometry.representative_point()
            domain, n_in = densest_window(rp.x.values, rp.y.values, tile)
        bx0, by0, bx1, by1 = domain.bounds
        gx0, gy0 = np.floor(bx0 - MARGIN_M), np.floor(by0 - MARGIN_M)
        nx, ny = int(np.ceil(bx1 + MARGIN_M - gx0)), int(np.ceil(by1 + MARGIN_M - gy0))
        # the same rectangle in the coordinates of the laser file
        t = np.linspace(0, 1, 21)
        edge = np.vstack([np.c_[gx0 + nx * t, np.full(21, gy0)], np.c_[gx0 + nx * t, np.full(21, gy0 + ny)],
                          np.c_[np.full(21, gx0), gy0 + ny * t], np.c_[np.full(21, gx0 + nx), gy0 + ny * t]])
        back = Transformer.from_crs(utm, cfg["epsg"], always_xy=True)
        ex, ey = back.transform(edge[:, 0], edge[:, 1])
        lx0, lx1, ly0, ly1 = min(ex), max(ex), min(ey), max(ey)
        fwd = Transformer.from_crs(cfg["epsg"], utm, always_xy=True)
        s, n = np.zeros(ny * nx), np.zeros(ny * nx, np.int64)
        n_pts = n_gr = 0
        for pts in f.chunk_iterator(2_000_000):
            x, y = np.asarray(pts.x), np.asarray(pts.y)
            k = (x >= lx0) & (x <= lx1) & (y >= ly0) & (y <= ly1)
            n_pts += int(k.sum())
            k &= np.isin(np.asarray(pts.classification), GROUND_CLASSES)
            if not k.any():
                continue
            X, Y = fwd.transform(x[k], y[k])
            z = np.asarray(pts.z)[k] * cfg["unit"]
            col, row = np.floor(np.asarray(X) - gx0).astype(np.int64), np.floor(np.asarray(Y) - gy0).astype(np.int64)
            ok = (col >= 0) & (col < nx) & (row >= 0) & (row < ny)
            idx = row[ok] * nx + col[ok]
            np.add.at(s, idx, z[ok])
            np.add.at(n, idx, 1)
            n_gr += int(ok.sum())
    has = (n > 0).reshape(ny, nx)
    zc = np.where(has, s.reshape(ny, nx) / np.maximum(n.reshape(ny, nx), 1), np.nan)
    # single cells far from their neighbours (misclassified returns) are dropped before the interpolation
    med = ndimage.generic_filter(zc, np.nanmedian, size=5, mode="nearest")
    odd = has & (np.abs(zc - med) > 3.0)
    has &= ~odd
    CX, CY = np.meshgrid(gx0 + np.arange(nx) + 0.5, gy0 + np.arange(ny) + 0.5)
    z_raw = griddata((CX[has], CY[has]), zc[has], (CX, CY), method="linear")
    hole = ~np.isfinite(z_raw)
    if hole.any():
        idx = ndimage.distance_transform_edt(hole, return_distances=False, return_indices=True)
        z_raw = z_raw[tuple(idx)]
    z = ndimage.gaussian_filter(z_raw, a.sigma_m, mode="nearest")
    inside = shapely.contains_xy(domain, CX.ravel(), CY.ravel()).reshape(ny, nx)
    out = out_dir(a)
    os.makedirs(out, exist_ok=True)
    np.savez_compressed(os.path.join(out, "dtm.npz"), z=z.astype(np.float32), z_raw=z_raw.astype(np.float32),
                        has_ground=has, x0=gx0, y0=gy0, cell=1.0, epsg=utm, sigma_m=a.sigma_m,
                        window_wkt=domain.wkt, n_reference_buildings=n_in)
    print("[%s] domain %.0f x %.0f m (%.3f km2, %s), %d reference buildings inside; lower-left corner %.0f, %.0f (EPSG:%d)"
          % (a.site, bx1 - bx0, by1 - by0, domain.area / 1e6, cfg["window"], n_in, bx0, by0, utm))
    print("[%s] %d returns in the terrain rectangle, %d ground returns (%.1f per m2); %.1f %% of the 1 m cells of the "
          "domain have one, %d odd cells dropped; DTM %.2f to %.2f m; wrote dtm.npz"
          % (a.site, n_pts, n_gr, n_gr / (nx * ny), 100 * has[inside].mean(), int(odd.sum()),
             z[inside].min(), z[inside].max()), flush=True)


def sample_dtm(path, xy):
    from scipy import ndimage
    d = np.load(path)
    col = (xy[:, 0] - float(d["x0"])) / float(d["cell"]) - 0.5
    row = (xy[:, 1] - float(d["y0"])) / float(d["cell"]) - 0.5
    z = d["z"]
    inside = (col > -0.5) & (row > -0.5) & (col < z.shape[1] - 0.5) & (row < z.shape[0] - 0.5)
    return ndimage.map_coordinates(z.astype(float), [row, col], order=1, mode="nearest"), float(inside.mean())


# ------------------------------------------------------------------ mesh
def flow_domain(results, site, which, dtm_path):
    import geopandas as gpd
    import shapely
    import mesh_experiment as me
    d = np.load(dtm_path)
    domain = shapely.from_wkt(str(d["window_wkt"]))
    g = gpd.read_file(os.path.join(results, site, "all_methods.gpkg"), layer=LAYER[which])
    g = g[g.intersects(domain.buffer(10.0))]
    obs = me.obstacles(g, domain, me.GRID_M[site])          # the 'prepared' variant of the mesh experiment
    return domain, obs, int(d["epsg"])


def build_mesh(flow, area_scale=1.0):
    import triangle
    import mesh_experiment as me
    P, T, off = [], [], 0
    for p in me.polys(flow):
        if p.area < 1.0:
            continue
        out = triangle.triangulate(me.pslg(p), "pq%da%.4fQ" % (me.MIN_ANGLE, me.MAX_AREA * area_scale))
        P.append(out["vertices"])
        T.append(out["triangles"] + off)
        off += len(out["vertices"])
    return np.vstack(P), np.vstack(T)


def boundary_tags(pts, tris, outer_ring):
    """{(triangle, edge): tag}; edge k lies opposite vertex k (the ANUGA convention)."""
    import shapely
    e = np.stack([tris[:, [1, 2]], tris[:, [2, 0]], tris[:, [0, 1]]], 1).reshape(-1, 2)
    key = np.sort(e, 1)
    _, inv, cnt = np.unique(key, axis=0, return_inverse=True, return_counts=True)
    on = np.flatnonzero(cnt[inv.ravel()] == 1)
    mid = (pts[e[on, 0]] + pts[e[on, 1]]) / 2
    d = shapely.distance(shapely.points(mid), outer_ring)
    return {(int(i // 3), int(i % 3)): ("outer" if dd < 1e-3 else "building") for i, dd in zip(on, d)}


def _inradius(pts, tris):
    a, b, c = pts[tris[:, 0]], pts[tris[:, 1]], pts[tris[:, 2]]
    la, lb, lc = np.linalg.norm(b - c, axis=1), np.linalg.norm(a - c, axis=1), np.linalg.norm(a - b, axis=1)
    s = (la + lb + lc) / 2
    return np.sqrt(np.clip(s * (s - la) * (s - lb) * (s - lc), 0, None)) / s


def mesh_only(a):
    out = out_dir(a)
    for s in LAYER:
        box_, obs, _ = flow_domain(a.results, a.site, s, os.path.join(out, "dtm.npz"))
        for scale in (1.0, 0.95):
            pts, tris = build_mesh(box_.difference(obs), scale)
            r = _inradius(pts, tris)
            print("[%s] %-9s area x %.2f: %6d elements, r_min %.3f m, 1st percentile %.3f m, %d obstacles, "
                  "blocked %.0f m2 of %.0f m2" % (a.site, s, scale, len(tris), r.min(), np.percentile(r, 1),
                                                 len(list(getattr(obs, "geoms", [obs]))), obs.area, box_.area), flush=True)


# ------------------------------------------------------------------ simulation
def run(a):
    os.environ.setdefault("OMP_NUM_THREADS", str(a.threads))
    import anuga
    from anuga.operators.collect_max_quantities_operator import Collect_max_quantities_operator
    from shapely import affinity

    out = out_dir(a)
    dtm_path = os.path.join(out, "dtm.npz")
    box_, obs, epsg = flow_domain(a.results, a.site, a.set, dtm_path)
    flow = box_.difference(obs)
    pts, tris = build_mesh(flow, a.area_scale)
    if a.jitter_m > 0:                                       # see "invalid elements" in the header
        import shapely
        free = shapely.distance(shapely.points(pts), box_.exterior) > 1e-3     # the outer edge stays where it is
        pts = pts + np.random.default_rng(0).uniform(-a.jitter_m, a.jitter_m, pts.shape) * free[:, None]
    name = a.set + a.tag                                     # output name; --tag marks a control run
    org = np.array(box_.bounds[:2])
    loc = pts - org                                          # local coordinates
    cen = loc[tris].mean(1)
    v = loc[tris]                                            # (n, 3, 2)
    seven = [v[:, 0], v[:, 1], v[:, 2], (v[:, 0] + v[:, 1]) / 2, (v[:, 1] + v[:, 2]) / 2,
             (v[:, 2] + v[:, 0]) / 2, cen]
    zs = [sample_dtm(dtm_path, q + org) for q in seven]
    z = np.mean([q[0] for q in zs], 0)                       # element-averaged terrain
    covered = zs[-1][1]
    tags = boundary_tags(loc, tris, affinity.translate(box_, -org[0], -org[1]).exterior)
    n_out = sum(v == "outer" for v in tags.values())
    print("[%s %s] %d elements, %d vertices; %d outer and %d wall edges; DTM covers %.1f %% of the elements; "
          "flow area %.0f m2, blocked %.0f m2" % (a.site, name, len(tris), len(pts), n_out, len(tags) - n_out,
                                                 100 * covered, flow.area, obs.area), flush=True)

    dom = anuga.Domain(loc.tolist(), tris.tolist(), boundary=tags)
    dom.set_name("flood_" + a.site + "_" + name)
    dom.set_datadir(out)
    dom.set_store(False)
    dom.set_flow_algorithm("DE0")
    try:
        dom.set_omp_num_threads(a.threads)
    except Exception:
        pass
    dom.set_evolve_max_timestep(a.max_dt)
    dom.set_quantity("elevation", z.astype(float), location="centroids")
    dom.set_quantity("friction", MANNING, location="centroids")
    dom.set_quantity("stage", expression="elevation")
    wall = anuga.Reflective_boundary(dom)
    if a.outer == "open":
        edge = anuga.Transmissive_n_momentum_zero_t_momentum_set_stage_boundary(dom, lambda t: -9999.0)
    else:
        edge = wall
    dom.set_boundary({"outer": edge, "building": wall})
    rate = RAIN_MM_H / 1000.0 / 3600.0
    t_rain = RAIN_MIN * 60.0
    anuga.Rate_operator(dom, rate=lambda t: rate if t < t_rain else 0.0, factor=1.0)
    cmq = Collect_max_quantities_operator(dom)

    areas = np.asarray(dom.areas)
    steps, series, t0 = 0, [], time.perf_counter()
    for t in dom.evolve(yieldstep=YIELD_S, finaltime=a.end_min * 60.0):
        steps += int(dom.number_of_steps)
        h = dom.quantities["height"].centroid_values
        series.append((float(t), float((h * areas).sum()), float(h.max()), steps, time.perf_counter() - t0))
        if int(round(t)) % 600 == 0:
            print("[%s %s] t = %4.0f min  steps %8d  stored %9.1f m3  deepest %.2f m  wall %.1f min"
                  % (a.site, name, t / 60, steps, series[-1][1], series[-1][2], series[-1][4] / 60), flush=True)
    wall_s = time.perf_counter() - t0
    hmax = np.asarray(getattr(cmq, "max_depth", None) if getattr(cmq, "max_depth", None) is not None
                      else cmq.max_depths, dtype=float)
    vmax = np.asarray(cmq.max_speed, dtype=float)
    invalid = ~np.isfinite(hmax) | ~np.isfinite(dom.quantities["stage"].centroid_values)
    if invalid.any():
        print("[%s %s] WARNING: %d elements (%.1f m2) became invalid; repeat the run with --jitter-m"
              % (a.site, name, invalid.sum(), areas[invalid].sum()), flush=True)
    rain_m3 = rate * min(t_rain, a.end_min * 60.0) * areas.sum()
    info = dict(site=a.site, set=a.set, n_elements=int(len(tris)), n_vertices=int(len(pts)), steps=int(steps),
                element_updates=int(steps) * int(len(tris)), mean_dt_s=a.end_min * 60.0 / max(steps, 1),
                wall_s=wall_s, threads=a.threads, flow_area_m2=float(areas.sum()), blocked_area_m2=float(obs.area),
                rain_m3=float(rain_m3), stored_end_m3=series[-1][1], stored_max_m3=float(max(q[1] for q in series)),
                rain_mm_h=RAIN_MM_H, rain_min=RAIN_MIN, end_min=a.end_min, manning=MANNING, anuga=anuga.__version__,
                epsg=epsg, origin=org.tolist(), outer=a.outer, sigma_m=float(np.load(dtm_path)["sigma_m"]),
                r_min_m=float(_inradius(loc, tris).min()), area_scale=a.area_scale, max_dt_s=a.max_dt,
                jitter_m=a.jitter_m, n_invalid=int(invalid.sum()))
    np.savez_compressed(os.path.join(out, name + ".npz"), pts=loc, tris=tris, max_depth=hmax.astype(np.float32),
                        max_speed=vmax.astype(np.float32), elevation=z.astype(np.float32),
                        series=np.array(series), info=json.dumps(info))
    print(json.dumps(info), flush=True)


# ------------------------------------------------------------------ comparison
def _grid(d, X, Y):
    from matplotlib.tri import Triangulation
    k = Triangulation(d["pts"][:, 0], d["pts"][:, 1], d["tris"]).get_trifinder()(X, Y)
    return np.where(k >= 0, d["max_depth"].astype(float)[np.clip(k, 0, None)], np.nan)


def compare(a):
    import geopandas as gpd
    import pandas as pd
    import shapely
    from scipy import ndimage
    out = out_dir(a)
    R = {}
    for s in LAYER:
        d = np.load(os.path.join(out, s + ".npz"))
        R[s] = dict(d=d, info=json.loads(str(d["info"])))
    ox, oy = R["reference"]["info"]["origin"]
    dom = shapely.from_wkt(str(np.load(os.path.join(out, "dtm.npz"))["window_wkt"]))
    bx0, by0, bx1, by1 = dom.bounds
    xs = np.arange(a.cell / 2, bx1 - bx0, a.cell)
    ys = np.arange(a.cell / 2, by1 - by0, a.cell)
    X, Y = np.meshgrid(xs, ys)
    G = {s: _grid(r["d"], X, Y) for s, r in R.items()}
    common = np.all([np.isfinite(g) for g in G.values()], 0)       # open ground in all three
    gpkg = os.path.join(a.results, a.site, "all_methods.gpkg")
    layers = {}
    for s, v in LAYER.items():
        g = gpd.read_file(gpkg, layer=v)
        layers[s] = g[g.intersects(dom)].geometry.values
    allb = shapely.union_all(np.concatenate(list(layers.values())))
    near = shapely.contains_xy(allb.buffer(NEAR_M), (X + ox).ravel(), (Y + oy).ravel()).reshape(X.shape) & common
    # reference buildings with water at the wall: the same unit for every run
    refb = [b for b in layers["reference"] if dom.contains(b.representative_point())]
    lab = np.full(X.shape, -1, np.int32)
    for i, b in enumerate(refb):
        x0, y0, x1, y1 = b.buffer(WALL_M).bounds
        c0, c1 = max(int(x0 - ox), 0), min(int(np.ceil(x1 - ox)) + 1, X.shape[1])
        r0, r1 = max(int(y0 - oy), 0), min(int(np.ceil(y1 - oy)) + 1, X.shape[0])
        if c1 <= c0 or r1 <= r0:
            continue
        m = shapely.contains_xy(b.buffer(WALL_M), (X[r0:r1, c0:c1] + ox).ravel(), (Y[r0:r1, c0:c1] + oy).ravel())
        sub = lab[r0:r1, c0:c1]
        sub[m.reshape(sub.shape) & (sub < 0)] = i
    idx = np.arange(len(refb))

    def wet_buildings(g):
        v = np.where(np.isfinite(g) & (lab >= 0), g, 0.0)
        mx = ndimage.maximum(v, labels=lab, index=idx) if len(refb) else np.array([])
        return np.asarray(mx) >= 0.10

    WB = {s: wet_buildings(g) for s, g in G.items()}
    rows = []
    for s, r in R.items():
        i = r["info"]
        row = dict(site=a.site, footprints=s, mesh="first", n_elements=i["n_elements"], steps=i["steps"],
                   mean_dt_s=i["mean_dt_s"], element_updates=i["element_updates"], wall_s=i["wall_s"],
                   flow_area_m2=i["flow_area_m2"], blocked_area_m2=i["blocked_area_m2"], rain_m3=i["rain_m3"],
                   stored_end_m3=i["stored_end_m3"], stored_max_m3=i.get("stored_max_m3", np.nan),
                   mean_max_depth_m=float(np.nanmean(G[s][common])), deepest_m=float(r["d"]["max_depth"].max()),
                   r_min_m=i.get("r_min_m", np.nan), n_reference_buildings=len(refb),
                   n_buildings_wet=int(WB[s].sum()), jitter_m=i.get("jitter_m", 0.0),
                   n_invalid=int((~np.isfinite(r["d"]["max_depth"])).sum()))
        for w in WET:
            row["wet_m2_%.2f" % w] = float((G[s][common] >= w).sum() * a.cell ** 2)
        row["mean_max_depth_near_m"] = float(np.nanmean(G[s][near])) if near.any() else np.nan
        for other in ("reference", "raw"):
            if other == s or (other == "raw" and s == "reference"):
                continue
            row["buildings_same_state_vs_" + other] = float((WB[s] == WB[other]).mean()) if len(refb) else np.nan
            for tag, msk in (("", common), ("near_", near)):
                dlt = (G[s] - G[other])[msk]
                if dlt.size == 0:
                    continue
                row[tag + "rmse_m_vs_" + other] = float(np.sqrt((dlt ** 2).mean()))
                row[tag + "mae_m_vs_" + other] = float(np.abs(dlt).mean())
                row[tag + "bias_m_vs_" + other] = float(dlt.mean())
                row[tag + "p95_abs_m_vs_" + other] = float(np.percentile(np.abs(dlt), 95))
                row[tag + "share_within_2cm_vs_" + other] = float((np.abs(dlt) <= 0.02).mean())
                for w in WET:
                    A, B = G[s][msk] >= w, G[other][msk] >= w
                    row[tag + "csi_%.2f_vs_%s" % (w, other)] = float((A & B).sum() / max((A | B).sum(), 1))
        rows.append(row)
    # control runs: the same footprints on another mesh (maximum element area scaled), which
    # shows how much two simulations differ when only the triangulation changes
    for s in LAYER:
        f = os.path.join(out, s + "_control.npz")
        if not os.path.exists(f):
            continue
        d = np.load(f)
        i = json.loads(str(d["info"]))
        gc = _grid(d, X, Y)
        wb = wet_buildings(gc)
        row = dict(site=a.site, footprints=s, mesh="second (area x %.2f)" % i.get("area_scale", np.nan),
                   n_elements=i["n_elements"], steps=i["steps"], mean_dt_s=i["mean_dt_s"],
                   element_updates=i["element_updates"], wall_s=i["wall_s"], r_min_m=i.get("r_min_m", np.nan),
                   stored_end_m3=i["stored_end_m3"], stored_max_m3=i.get("stored_max_m3", np.nan),
                   n_reference_buildings=len(refb), n_buildings_wet=int(wb.sum()),
                   jitter_m=i.get("jitter_m", 0.0), n_invalid=int((~np.isfinite(d["max_depth"])).sum()),
                   buildings_same_state_vs_same_footprints=float((wb == WB[s]).mean()) if len(refb) else np.nan)
        for w in WET:
            row["wet_m2_%.2f" % w] = float((gc[common & np.isfinite(gc)] >= w).sum() * a.cell ** 2)
        for tag, msk in (("", common & np.isfinite(gc)), ("near_", near & np.isfinite(gc))):
            dlt = (gc - G[s])[msk]
            if dlt.size == 0:
                continue
            row[tag + "rmse_m_vs_same_footprints"] = float(np.sqrt((dlt ** 2).mean()))
            row[tag + "mae_m_vs_same_footprints"] = float(np.abs(dlt).mean())
            row[tag + "share_within_2cm_vs_same_footprints"] = float((np.abs(dlt) <= 0.02).mean())
            for w in WET:
                A, B = gc[msk] >= w, G[s][msk] >= w
                row[tag + "csi_%.2f_vs_same_footprints" % w] = float((A & B).sum() / max((A | B).sum(), 1))
        rows.append(row)
    df = pd.DataFrame(rows)
    for m in df["mesh"].unique():                 # relative to the raw outlines on the same kind of mesh
        k = df["mesh"] == m
        base = df[k & (df["footprints"] == "raw")]
        if len(base):
            for c in ("n_elements", "steps", "element_updates", "wall_s"):
                df.loc[k, c + "_rel_raw"] = df.loc[k, c] / float(base[c].iloc[0])
    df.to_csv(os.path.join(out, "flood_experiment.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_columns", 60)
    print("[%s] common open ground: %.0f m2 of %.0f m2; within %.0f m of a building: %.0f m2; %d reference buildings"
          % (a.site, common.sum() * a.cell ** 2, dom.area, NEAR_M, near.sum() * a.cell ** 2, len(refb)))
    print(df.T.to_string())
    np.savez_compressed(os.path.join(out, "max_depth_grid.npz"), x=xs, y=ys, cell=a.cell, origin=np.array([ox, oy]),
                        **{s: g.astype(np.float32) for s, g in G.items()})


def summary(a):
    import pandas as pd
    D = [pd.read_csv(os.path.join(a.results, s, "flood", "flood_experiment.csv")) for s in SITES
         if os.path.exists(os.path.join(a.results, s, "flood", "flood_experiment.csv"))]
    df = pd.concat(D, ignore_index=True)
    df.to_csv(os.path.join(a.results, "flood_experiment.csv"), index=False)
    pd.set_option("display.width", 250, "display.max_columns", 60, "display.max_rows", 200)
    cols = ["site", "footprints", "mesh", "n_elements", "steps", "element_updates", "element_updates_rel_raw",
            "n_elements_rel_raw", "steps_rel_raw", "wet_m2_0.10", "n_buildings_wet", "n_reference_buildings",
            "mae_m_vs_raw", "mae_m_vs_reference", "mae_m_vs_same_footprints", "deepest_m"]
    print(df[[c for c in cols if c in df.columns]].to_string())
    print("wrote", os.path.join(a.results, "flood_experiment.csv"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=["prepare", "mesh", "run", "compare", "summary", "figure"])
    ap.add_argument("--site", choices=SITES, default="hicksdome")
    ap.add_argument("--results", default="../results")
    ap.add_argument("--out", default=None, help="default: <results>/<site>/flood")
    ap.add_argument("--lidar", default="../lidar", help="folder with the laser files of the sites")
    ap.add_argument("--set", choices=list(LAYER), default="reference")
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--end-min", type=float, default=END_MIN)
    ap.add_argument("--cell", type=float, default=1.0, help="comparison grid (m)")
    ap.add_argument("--sigma-m", type=float, default=SIGMA_M, help="Gaussian smoothing of the DTM (m)")
    ap.add_argument("--outer", choices=["closed", "open"], default="open", help="outer edge of the domain")
    ap.add_argument("--area-scale", type=float, default=1.0,
                    help="factor on the maximum element area; a control run with the same footprints on another mesh")
    ap.add_argument("--tag", default="", help="suffix of the output file of a control run")
    ap.add_argument("--max-dt", type=float, default=MAX_DT, help="largest time step (s)")
    ap.add_argument("--jitter-m", type=float, default=0.0,
                    help="displace the mesh vertices by up to this distance (m); JITTER_M for a run with invalid elements")
    a = ap.parse_args()
    if a.mode == "figure":
        import flood_figure
        flood_figure.draw(a.results)
        return
    {"prepare": prepare, "mesh": mesh_only, "run": run, "compare": compare, "summary": summary}[a.mode](a)


if __name__ == "__main__":
    main()
