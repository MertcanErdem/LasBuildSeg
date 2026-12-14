# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
vaihingen_building_points.py
============================
Regularisation alone on Vaihingen, from the same kind of input that Liu et al. (2025) start from:
the laser points of each building. Their method begins with the points of a building already
separated from the rest; it does not detect buildings. To compare the regularisers and not the
building detection, every reference building is given its own points here:

  points   all returns of the area (vaihingen_extract.py) more than 2 m above the ground model of
           the workflow, inside the reference outline extended by 0.5 m
  outline  the points are gridded at GRID_M (0.5 m, about two points per cell at this density),
           one closing with a 3 x 3 window fills empty cells, holes are filled, the largest
           connected part is kept and traced cell by cell, which gives the staircase outline
           that the regularisers receive
Rules fixed before any result. The outlines are written to <out>/area<k>/building_points_outlines.geojson
(field "ref" = index of the reference building) and then regularised with
run_regularization_benchmark.py (--grid 0.5) and scored with vaihingen_score.py.

    python vaihingen_building_points.py --out ../results_vaihingen
"""
import argparse
import os

GRID_M = 0.5
HEIGHT_M = 2.0
BUFFER_M = 0.5


def main():
    import geopandas as gpd
    import laspy
    import numpy as np
    import rasterio
    import rasterio.features
    from rasterio.transform import from_origin
    from scipy import ndimage
    from shapely.geometry import shape
    import shapely

    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="../results_vaihingen")
    a = ap.parse_args()
    for k in (1, 2, 3):
        d = os.path.join(a.out, "area%d" % k)
        las = laspy.read(os.path.join(d, "area%d_points.las" % k))
        x, y, z = np.asarray(las.x), np.asarray(las.y), np.asarray(las.z)
        with rasterio.open(os.path.join(d, "rasters", "aligned_dtm.tif")) as s:
            dtm, tr = s.read(1), s.transform
        col, row = ~tr * (x, y)
        col = np.clip(np.floor(col).astype(int), 0, dtm.shape[1] - 1)
        row = np.clip(np.floor(row).astype(int), 0, dtm.shape[0] - 1)
        h = z - dtm[row, col]
        ref = gpd.read_file(os.path.join(d, "reference_buildings.geojson"))
        hi = h > HEIGHT_M
        px, py = x[hi], y[hi]
        outs = []
        for i, g in enumerate(ref.geometry):
            zone = g.buffer(BUFFER_M)
            x0, y0, x1, y1 = zone.bounds
            m = (px >= x0) & (px <= x1) & (py >= y0) & (py <= y1)
            m[m] = shapely.contains_xy(zone, px[m], py[m])
            if m.sum() < 10:
                continue
            ox, oy = np.floor(x0) - 2, np.ceil(y1) + 2
            W, H = int(np.ceil((x1 - ox) / GRID_M)) + 4, int(np.ceil((oy - y0) / GRID_M)) + 4
            grid = np.zeros((H, W), bool)
            c = ((px[m] - ox) / GRID_M).astype(int)
            r = ((oy - py[m]) / GRID_M).astype(int)
            grid[r, c] = True
            grid = ndimage.binary_closing(grid, np.ones((3, 3), bool))
            grid = ndimage.binary_fill_holes(grid)
            lab, n = ndimage.label(grid)
            if n == 0:
                continue
            grid = lab == (np.argmax(np.bincount(lab.ravel())[1:]) + 1)
            polys = [shape(geom) for geom, v in rasterio.features.shapes(grid.astype(np.uint8), mask=grid,
                                                                       transform=from_origin(ox, oy, GRID_M, GRID_M)) if v == 1]
            if not polys:
                continue
            p = max(polys, key=lambda q: q.area)
            outs.append(dict(ref=i, n_points=int(m.sum()), geometry=shapely.Polygon(p.exterior)))
        g = gpd.GeoDataFrame(outs, crs=ref.crs)
        g.to_file(os.path.join(d, "building_points_outlines.geojson"), driver="GeoJSON")
        print("area %d: %d of %d reference buildings have an outline from their points (median %d points)"
              % (k, len(g), len(ref), int(g.n_points.median())))


if __name__ == "__main__":
    main()
