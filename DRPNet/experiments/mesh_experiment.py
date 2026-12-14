# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
mesh_experiment.py
==================
Footprints as obstacles in a 2D shallow-water mesh.

For each site and footprint set (reference, raw extraction, Douglas-Peucker,
minimum bounding rectangle, edge collapse, DRP-Net) this script builds the flow
domain used by unstructured 2D flood models (tile box minus the buildings, which
become holes), meshes it with Shewchuk's Triangle under one quality and size
setting, and reports what the footprints do to the mesh and to the blocked area:

  n_tri          number of triangles
  tri_ratio      n_tri / n_tri of the reference-footprint mesh
  gap_at_min_m   distance between the two nearest obstacles at the smallest triangle
  r_min_m        smallest inscribed-circle radius (sets the explicit time step)
  r_p01_m        1st percentile of the inscribed radius
  n_small        triangles with inscribed radius < 0.1 m
  dt_min_s       CFL time step r_min / sqrt(g h) for h = 1 m (Courant number 1)
  blocked_bias   (blocked area - reference blocked area) / reference blocked area
  false_blocked  area blocked here but open in the reference, / reference area
  false_open     area open here but blocked in the reference, / reference area
  n_obstacles    separate obstacles after union (merged buildings close streets)
  mesh_s         Triangle run time

Inputs: <results>/<site>/all_methods.gpkg (one layer per method, UTM metres),
written by run_regularization_benchmark.py --out <results>.

USAGE
    python mesh_experiment.py --results ../results --out ../results/mesh_experiment.csv
Needs geopandas, shapely>=2, numpy and the `triangle` package (pip install triangle).
The City of London tile needs about 3.6 million elements per footprint set; allow
roughly 20 minutes and 4 GB of memory for all four sites.
"""
import argparse
import time

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import triangle
from shapely.geometry import Polygon, MultiPolygon, box

SITES = ["hicksdome", "england", "france", "purdue"]
METHODS = ["reference", "Raw input", "Douglas-Peucker", "Min. bounding rect.",
           "Edge collapse", "DRP-Net"]
TARGET_EDGE = 5.0                                  # m, typical urban flood mesh
MAX_AREA = np.sqrt(3) / 4 * TARGET_EDGE ** 2      # equilateral triangle area
MIN_ANGLE = 25                                     # Triangle quality bound (deg)
PRECISION = 0.01                                   # m, removes sub-cm noise only
G, DEPTH = 9.81, 1.0
# Grid resolution g (m) of the extraction run passed to the regularisers. Gaps
# narrower than one cell cannot have been resolved by the extraction, so the
# "prepared" variant, a standard mesh-preparation step applied to every footprint
# set alike (including the reference), merges obstacles closer than g (closing with
# mitred joins) and snaps vertices to a grid of g/4, which removes near-contacts and
# micro-edges that would otherwise force sliver elements.
GRID_M = {"hicksdome": 0.3048006, "england": 2.0, "france": 1.0, "purdue": 0.9144018,
          "holdout_8county": 0.3048006}


def polys(geom):
    out = []
    for g in shapely.get_parts(geom):
        if isinstance(g, Polygon) and not g.is_empty:
            out.append(g)
        elif isinstance(g, MultiPolygon) or hasattr(g, "geoms"):
            out.extend(polys(g))
    return out


def obstacles(gdf, domain, close_d=0.0):
    """Union of footprints, courtyards filled, clipped to the domain interior.
    close_d > 0 merges obstacles separated by less than close_d and snaps vertices
    to a grid of close_d / 4 (the 'prepared' variant)."""
    geoms = shapely.make_valid(gdf.geometry.values)
    u = shapely.union_all(geoms)
    if close_d > 0:
        u = u.buffer(close_d / 2, join_style="mitre").buffer(-close_d / 2, join_style="mitre")
        u = shapely.set_precision(u, close_d / 4)
    u = shapely.set_precision(u, PRECISION)
    filled = [Polygon(p.exterior) for p in polys(u) if p.area > 1.0]
    u = shapely.union_all(filled).intersection(domain.buffer(-1.0))
    return u


def pslg(poly):
    """Planar straight-line graph of one polygon with holes, for Triangle."""
    # Rings of a valid polygon may touch at single points; such shared vertices
    # are merged so that Triangle never receives duplicate input vertices.
    verts, segs, holes, index = [], set(), [], {}

    def vid(xy):
        key = (round(xy[0], 4), round(xy[1], 4))
        if key not in index:
            index[key] = len(verts)
            verts.append(xy)
        return index[key]

    def add_ring(ring):
        ids = [vid(xy) for xy in np.asarray(ring.coords)[:-1].tolist()]
        for a, b in zip(ids, ids[1:] + ids[:1]):
            if a != b:
                segs.add((min(a, b), max(a, b)))

    add_ring(poly.exterior)
    for r in poly.interiors:
        add_ring(r)
        holes.append(Polygon(r).representative_point().coords[0])
    d = {"vertices": np.asarray(verts), "segments": np.asarray(sorted(segs))}
    if holes:
        d["holes"] = np.asarray(holes)
    return d


def mesh(flow):
    tris, verts = [], []
    t0 = time.perf_counter()
    for p in polys(flow):
        if p.area < 1.0:
            continue
        out = triangle.triangulate(pslg(p), "pq%da%.4fQ" % (MIN_ANGLE, MAX_AREA))
        v, t = out["vertices"], out["triangles"]
        tris.append(v[t])
        verts.append(len(v))
    dt = time.perf_counter() - t0
    T = np.concatenate(tris)                      # (n, 3, 2)
    a = np.linalg.norm(T[:, 1] - T[:, 2], axis=1)
    b = np.linalg.norm(T[:, 0] - T[:, 2], axis=1)
    c = np.linalg.norm(T[:, 0] - T[:, 1], axis=1)
    s = (a + b + c) / 2
    area = np.sqrt(np.clip(s * (s - a) * (s - b) * (s - c), 0, None))
    r_in = area / s
    k = int(r_in.argmin())
    return dict(n_tri=len(T), n_vert=int(sum(verts)), xy_min=T[k].mean(0),
                edge_min_m=float(min(a.min(), b.min(), c.min())),
                r_min_m=float(r_in.min()), r_p01_m=float(np.percentile(r_in, 1)),
                n_small=int((r_in < 0.1).sum()), mesh_s=dt)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", default="../results",
                    help="folder that holds <site>/all_methods.gpkg")
    ap.add_argument("--out", required=True)
    ap.add_argument("--sites", nargs="*", default=SITES)
    args = ap.parse_args()
    rows = []
    for site in args.sites:
        gpkg = f"{args.results}/{site}/all_methods.gpkg"
        layers = {m: gpd.read_file(gpkg, layer=m) for m in METHODS}
        ref, raw = layers["reference"], layers["Raw input"]
        x0, y0, x1, y1 = np.r_[ref.total_bounds[:2].clip(max=raw.total_bounds[:2]),
                               ref.total_bounds[2:].clip(min=raw.total_bounds[2:])]
        domain = box(x0 - 20, y0 - 20, x1 + 20, y1 + 20)
        for variant, close_d in (("as extracted", 0.0), ("prepared", GRID_M[site])):
            obs = {m: obstacles(g, domain, close_d) for m, g in layers.items()}
            A_ref = obs["reference"].area
            n_ref = None
            for m in METHODS:
                o = obs[m]
                r = mesh(domain.difference(o))
                n_ref = n_ref or r["n_tri"]
                pt = shapely.Point(r.pop("xy_min"))
                parts = sorted(polys(o), key=lambda p: p.distance(pt))[:2]
                gap = parts[0].distance(parts[1]) if len(parts) > 1 else np.nan
                r.update(site=site, method=m, variant=variant, close_m=close_d,
                         tri_ratio=r["n_tri"] / n_ref, gap_at_min_m=gap,
                         dist_min_to_obstacle_m=parts[0].distance(pt) if parts else np.nan,
                         dt_min_s=r["r_min_m"] / np.sqrt(G * DEPTH),
                         blocked_bias=(o.area - A_ref) / A_ref,
                         false_blocked=o.difference(obs["reference"]).area / A_ref,
                         false_open=obs["reference"].difference(o).area / A_ref,
                         n_obstacles=len(polys(o)),
                         n_input_vertices=int(shapely.get_num_coordinates(o)),
                         domain_km2=domain.area / 1e6)
                rows.append(r)
                print(f"{site:10s} {variant[:6]} {m:22s} tri={r['n_tri']:>9,d} ratio={r['tri_ratio']:.2f} gap={r['gap_at_min_m']:.2f} "
                      f"rmin={r['r_min_m']:.4f} p01={r['r_p01_m']:.3f} small={r['n_small']:>6d} "
                      f"bias={r['blocked_bias']:+.3f} obs={r['n_obstacles']} t={r['mesh_s']:.1f}s",
                      flush=True)
    cols = ["site", "variant", "close_m", "method", "domain_km2", "n_obstacles", "n_input_vertices", "n_tri",
            "tri_ratio", "n_vert", "edge_min_m", "r_min_m", "gap_at_min_m", "r_p01_m", "n_small",
            "dt_min_s", "blocked_bias", "false_blocked", "false_open", "mesh_s"]
    pd.DataFrame(rows)[cols].to_csv(args.out, index=False)
    print("wrote", args.out)


if __name__ == "__main__":
    main()
