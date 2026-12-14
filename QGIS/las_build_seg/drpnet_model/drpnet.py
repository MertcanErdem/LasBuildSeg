# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
drpnet.py
=========
DRP-Net (Dilated Residual Polygon Network): learned regularisation of building
footprints. Optional last stage of the LasBuildSeg workflow.

Outlines traced from a height model record oblique walls as staircases. DRP-Net
replaces them by a few straight, mostly perpendicular walls and limits how far the
boundary may move (fidelity safeguard): if the mean displacement of the boundary
exceeds kappa grid cells, finer tolerances are tried, and if none passes, the
extracted outline is kept. No reference data are needed.

This module is a thin interface to osmregulirizeai.py, the regulariser used in the
experiments of the paper, with the trained weights shipped in weights/. It runs the
method with exactly the settings of the paper (network, simplification, two direction
estimates, corner consolidation, optimisation, snapping, safeguard).

PYTHON
    from LasBuildSeg.drpnet import regularize_footprints
    regularize_footprints("buildings.geojson", "buildings_drpnet.geojson", grid=1.0)

COMMAND LINE
    python -m LasBuildSeg.drpnet buildings.geojson buildings_drpnet.geojson --grid 1.0

    --grid    cell size, in METRES, of the height model the outlines were traced from
              (the safeguard limit is kappa * grid; estimated per outline if omitted)
    --kappa   safeguard limit in cells (default 1; 0.5 keeps more area, 2 gives more
              regular outlines, 0 disables the safeguard)

Any polygon file that GeoPandas can read is accepted (GeoJSON, GeoPackage, Shapefile).
The data are reprojected to the local UTM zone for the computation, so that the grid
size is in metres, and written back in the input CRS with one added column,
'drpnet_kept_raw' (True where the safeguard kept the extracted outline).

Functions
    regularize_footprints     file in, file out (GeoPandas)
    regularize_geodataframe   GeoDataFrame in, GeoDataFrame out
    regularize_geojson        GeoJSON in, GeoJSON out without GeoPandas (QGIS plugin)
    regularize_polygons       list of shapely polygons in metres
    DRPNet                    the model; regularise_polygon() for one polygon

Requires: numpy, shapely, pyproj, torch (CPU build is enough), opencv-python, requests;
GeoPandas for the first two functions.  pip install "LasBuildSeg[drpnet]"
"""
import json
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DEFAULT_WEIGHTS = os.path.join(HERE, "weights", "drpnet_weights.pth")
DEFAULT_RULES = os.path.join(HERE, "weights", "drpnet_training.json")


def _regulariser_class():
    """The regulariser of the paper, imported from the file next to this module
    (works both inside the LasBuildSeg package and as a plain folder, as in the
    QGIS plugin)."""
    try:
        from .osmregulirizeai import UltimateBuildingRegularizer
    except ImportError:
        if HERE not in sys.path:
            sys.path.insert(0, HERE)
        from osmregulirizeai import UltimateBuildingRegularizer
    return UltimateBuildingRegularizer


def _ensure_valid(poly):
    """Valid Polygon (largest part of a MultiPolygon) or None."""
    from shapely.geometry import MultiPolygon, Polygon
    if poly is None or poly.is_empty:
        return None
    try:
        p = poly.buffer(0)
        if isinstance(p, Polygon) and not p.is_empty:
            return p
        if isinstance(p, MultiPolygon):
            return max(p.geoms, key=lambda g: g.area)
    except Exception:
        return None
    return None


def _clean_raw(poly):
    """Valid polygon with exactly collinear (staircase) vertices removed."""
    p = _ensure_valid(poly)
    if p is None:
        return None
    return _ensure_valid(p.simplify(1e-6, preserve_topology=True))


def _drop_z(poly):
    """Polygon without Z coordinates (some sources carry them)."""
    from shapely.geometry import Polygon
    if not poly.has_z:
        return poly
    return Polygon([c[:2] for c in poly.exterior.coords],
                   [[c[:2] for c in r.coords] for r in poly.interiors])


class DRPNet:
    """DRP-Net with trained weights. One instance can regularise many polygons.

    weights, rules : files written by the training script (defaults: shipped files)
    kappa          : safeguard limit in grid cells; None or 0 disables the safeguard
    """

    def __init__(self, weights=None, rules=None, kappa=1.0, quiet=True):
        import contextlib
        import io
        import torch
        torch.set_num_threads(1)
        cls = _regulariser_class()
        with contextlib.redirect_stdout(io.StringIO() if quiet else sys.stdout):
            self.reg = cls()
        self.reg.device = torch.device("cpu")
        self.reg.dlss_model = self.reg.dlss_model.to("cpu")
        self.reg.dlss_model.load_state_dict(
            torch.load(weights or DEFAULT_WEIGHTS, map_location="cpu", weights_only=True))
        self.reg.dlss_model.eval()
        with open(rules or DEFAULT_RULES) as f:
            r = json.load(f)
        self.reg.learned_eps = max(r["learned_eps"], self.reg.eps_floor)
        self.reg.learned_ortho_weight = r["learned_ortho_weight"]
        self.reg.learned_fid_weight = r["learned_fid_weight"]
        self.reg.fidelity_cells = float(kappa) if kappa and kappa > 0 else None

    def regularise_polygon(self, poly, grid=None):
        """Regularise one shapely Polygon whose coordinates are in metres.

        grid : cell size (m) of the height model the outline was traced from;
               estimated from the outline if None.
        Returns (polygon, kept_raw). kept_raw is True where the extracted outline is
        returned unchanged (safeguard, or the regulariser failed)."""
        from shapely.geometry import Polygon
        if poly is None:
            return None, True
        pts = np.asarray(poly.exterior.coords)[:-1]
        if len(pts) <= 3:
            return poly, True
        # local frame, so that float32 keeps sub-metre detail on large coordinates
        o = pts.mean(0)
        try:
            out, step = self.reg.regularize_with_fidelity(pts - o, grid)
            out = np.asarray(out, dtype=float) + o
        except Exception:
            return poly, True
        if out is None or len(out) < 4 or not np.all(np.isfinite(out)):
            return poly, True
        q = _ensure_valid(Polygon(out, [i.coords for i in poly.interiors]))
        if q is None or q.area < 0.05 * poly.area:
            return poly, True
        return q, step == -1

    # American spelling, for users of the rest of the library
    regularize_polygon = regularise_polygon


def regularize_polygons(polygons, grid=None, kappa=1.0, weights=None, rules=None,
                        progress=None):
    """Regularise shapely Polygons whose coordinates are in METRES.

    progress : optional callable(done, total), called after every polygon
    Returns (polygons, kept_raw): two lists as long as the input; a polygon that is
    not valid is returned as None."""
    net = DRPNet(weights, rules, kappa)
    out, kept = [], []
    n = len(polygons)
    for k, p in enumerate(polygons, 1):
        p = _clean_raw(_drop_z(p)) if p is not None else None
        if p is None:
            out.append(None)
            kept.append(True)
        else:
            q, raw = net.regularise_polygon(p, grid)
            out.append(q)
            kept.append(bool(raw))
        if progress is not None:
            progress(k, n)
    return out, kept


def regularize_geodataframe(gdf, grid=None, kappa=1.0, weights=None, rules=None,
                            progress=None):
    """Regularise the polygons of a GeoDataFrame (any projected or geographic CRS).

    grid     : cell size in METRES of the height model the outlines were traced from
    progress : optional callable(done, total), called after every polygon
    Returns a new GeoDataFrame in the input CRS with the column 'drpnet_kept_raw'."""
    if gdf.crs is None:
        raise ValueError("The footprints have no CRS; assign one before regularising.")
    src_crs = gdf.crs
    gdf = gdf[gdf.geometry.notna() & ~gdf.geometry.is_empty]
    gdf = gdf.explode(index_parts=False).reset_index(drop=True)
    gdf = gdf[gdf.geom_type == "Polygon"].reset_index(drop=True)
    if len(gdf) == 0:
        gdf = gdf.copy()
        gdf["drpnet_kept_raw"] = []
        return gdf
    gdf = gdf.to_crs(gdf.estimate_utm_crs())           # metres
    out, kept = regularize_polygons(list(gdf.geometry), grid, kappa, weights, rules, progress)
    gdf = gdf.copy()
    gdf["geometry"] = out
    gdf["drpnet_kept_raw"] = kept
    return gdf[gdf.geometry.notna()].to_crs(src_crs)


def regularize_footprints(input_path, output_path, grid=None, kappa=1.0, layer=None,
                          weights=None, rules=None, progress=None):
    """Read a polygon file, regularise it with DRP-Net and write the result.
    The output format follows the extension of output_path. Returns the GeoDataFrame."""
    import geopandas as gpd
    gdf = gpd.read_file(input_path, layer=layer) if layer else gpd.read_file(input_path)
    out = regularize_geodataframe(gdf, grid, kappa, weights, rules, progress)
    out.to_file(output_path)
    return out


def _utm_crs(lon, lat):
    """EPSG code of the UTM zone that contains (lon, lat)."""
    zone = int((lon + 180.0) // 6) % 60 + 1
    return "EPSG:%d" % ((32600 if lat >= 0 else 32700) + zone)


def regularize_geojson(input_path, output_path, grid=None, kappa=1.0, crs=None,
                       weights=None, rules=None, progress=None):
    """GeoJSON in, GeoJSON out, with json, shapely and pyproj only (no GeoPandas).
    Used by the QGIS plugin, whose Python environment has no GeoPandas.

    crs  : CRS of the coordinates, e.g. "EPSG:3857". None = read the 'crs' member of
           the file, or WGS 84 if there is none (the GeoJSON default). An empty string
           means unknown: the coordinates are then taken to be in metres already and
           are not reprojected.
    grid : cell size in METRES of the height model the outlines were traced from.
    Feature properties are kept and 'drpnet_kept_raw' (0/1) is added.
    Returns (number of footprints written, number that kept the extracted outline)."""
    from shapely.geometry import mapping, shape
    from shapely.ops import transform as shp_transform
    with open(input_path, encoding="utf-8") as f:
        data = json.load(f)
    if crs is None:
        crs = (data.get("crs") or {}).get("properties", {}).get("name") or "EPSG:4326"

    feats, polys = [], []
    for ft in data.get("features", []):
        if not ft.get("geometry"):
            continue
        g = shape(ft["geometry"])
        for part in (g.geoms if g.geom_type == "MultiPolygon" else [g]):
            if part.geom_type == "Polygon" and not part.is_empty:
                feats.append(ft)
                polys.append(part)

    fwd = inv = None
    if crs and polys:
        from pyproj import CRS, Transformer
        src = CRS.from_user_input(crs)
        to_ll = Transformer.from_crs(src, "EPSG:4326", always_xy=True)
        c = polys[len(polys) // 2].centroid
        lon, lat = to_ll.transform(c.x, c.y)
        utm = _utm_crs(lon, lat)
        fwd = Transformer.from_crs(src, utm, always_xy=True).transform
        inv = Transformer.from_crs(utm, src, always_xy=True).transform
        polys = [shp_transform(fwd, _drop_z(p)) for p in polys]

    out, kept = regularize_polygons(polys, grid, kappa, weights, rules, progress)

    features = []
    for ft, q, raw in zip(feats, out, kept):
        if q is None:
            continue
        if inv is not None:
            q = shp_transform(inv, q)
        props = dict(ft.get("properties") or {})
        props["drpnet_kept_raw"] = int(raw)
        features.append({"type": "Feature", "properties": props, "geometry": mapping(q)})
    result = {"type": "FeatureCollection", "name": "buildings_drpnet", "features": features}
    if data.get("crs"):
        result["crs"] = data["crs"]
    with open(output_path, "w", encoding="utf-8") as f:
        json.dump(result, f)
    return len(features), int(sum(k for q, k in zip(out, kept) if q is not None))


# British spelling, as in the paper
regularise_polygons = regularize_polygons
regularise_geodataframe = regularize_geodataframe
regularise_footprints = regularize_footprints
regularise_geojson = regularize_geojson


def main(argv=None):
    import argparse
    ap = argparse.ArgumentParser(description="Regularise building footprints with DRP-Net.")
    ap.add_argument("input", help="polygon file (GeoJSON, GeoPackage, Shapefile)")
    ap.add_argument("output", help="output file; format chosen from the extension")
    ap.add_argument("--grid", type=float, default=None,
                    help="cell size in metres of the height model the outlines were traced from")
    ap.add_argument("--kappa", type=float, default=1.0,
                    help="fidelity safeguard limit in cells (0 disables it)")
    ap.add_argument("--layer", default=None, help="layer name for multi-layer inputs")
    ap.add_argument("--weights", default=None, help="trained network (default: shipped weights)")
    ap.add_argument("--rules", default=None, help="corpus rules JSON (default: shipped file)")
    a = ap.parse_args(argv)
    t0 = time.perf_counter()
    out = regularize_footprints(a.input, a.output, a.grid, a.kappa, a.layer, a.weights, a.rules)
    dt = time.perf_counter() - t0
    n = len(out)
    print(f"Regularised {n} footprints in {dt:.1f} s ({1000 * dt / max(n, 1):.0f} ms each); "
          f"{int(out['drpnet_kept_raw'].sum())} kept their extracted outline (safeguard). "
          f"Wrote {a.output}")


if __name__ == "__main__":
    main()
