# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
vaihingen_extract.py
====================
Runs the extraction workflow of the paper (the functions of sweet_benchmark_runner.py, unchanged)
on Areas 1, 2 and 3 of the ISPRS benchmark Vaihingen, so that the outlines can be compared with
published results of other methods on the same areas.

    python vaihingen_extract.py --data <folder that holds the unpacked "Vaihingen" folder> \
        --runner <path of sweet_benchmark_runner.py> --out ../results_vaihingen

Data (ISPRS Test Project on Urban Classification and 3D Building Reconstruction; Cramer 2010):
the five airborne laser scanner strips (Leica ALS50, about 4 points per m2 in one strip) and, for
each area, the reference building outlines and the border of the test area.

Each area is cut out of all strips together (the border of the area extended by MARGIN_M, so
that the ground filter sees terrain around the buildings) and processed with the settings
below, fixed before any result was seen:
  grid g = 1 m                       the same as at Bussy-Saint-Georges (UTM metres)
  alpha = 0.20, opening kernel K = 3  the best combination of the reproduction on the distributed
                                      tile (Section 4.3 of the paper)
  every other setting                 derived from the data, exactly as at the four other sites
                                      (cloth resolution and rigidness from density and slope,
                                      height and ruggedness thresholds from the height model)
Outlines are kept when their representative point lies inside the border of the area.

Writes <out>/area<k>/extracted_buildings.geojson, reference_buildings.geojson, border.geojson,
summary.json, and the rasters in <out>/area<k>/rasters.
"""
import argparse
import json
import os
import sys
import time

MARGIN_M = 40.0
ALPHA, KERNEL, GRID = 0.20, 3, 1.0
EPSG = 32632                     # WGS 84 / UTM zone 32N, the system of the reference outlines
FILTER = dict(min_size=35, max_size=50000, squareness_threshold=0.3, width_threshold=3)


def load_runner(path):
    """The functions of the benchmark script, without running its main part."""
    src = open(path, encoding="utf-8").read()
    cut = src.index("# MAIN BENCHMARK EXECUTION")
    cut = src.rfind("\n# ---", 0, cut)
    ns = {"__name__": "runner_functions"}
    exec(compile(src[:cut], path, "exec"), ns)
    return ns


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True)
    ap.add_argument("--runner", required=True)
    ap.add_argument("--out", default="../results_vaihingen")
    ap.add_argument("--areas", nargs="*", type=int, default=[1, 2, 3])
    a = ap.parse_args()
    R = load_runner(a.runner)
    np, gpd, laspy, rasterio = R["np"], R["gpd"], R["laspy"], R["rasterio"]
    from shapely.geometry import Polygon
    import shapely
    V = os.path.join(a.data, "Vaihingen")
    strips = sorted(os.path.join(V, "ALS", f) for f in os.listdir(os.path.join(V, "ALS")) if f.upper().endswith(".LAS"))
    for k in a.areas:
        t0 = time.time()
        out = os.path.join(a.out, "area%d" % k)
        os.makedirs(os.path.join(out, "rasters"), exist_ok=True)
        line = gpd.read_file(os.path.join(V, "Reference_object_detection", "Reference_Area", "borderline_area_%d.DXF" % k))
        border = Polygon(list(line.geometry.iloc[0].coords))
        border = shapely.make_valid(border)
        gpd.GeoDataFrame(geometry=[border], crs=EPSG).to_file(os.path.join(out, "border.geojson"), driver="GeoJSON")
        ref = gpd.read_file(os.path.join(V, "Reference_object_detection", "Reference_Buildings", "building_outline_area_%d.shp" % k))
        ref = ref.set_crs(EPSG, allow_override=True)
        ref["geometry"] = shapely.force_2d(ref.geometry.values)
        ref[["geometry"]].to_file(os.path.join(out, "reference_buildings.geojson"), driver="GeoJSON")
        # points of all strips inside the extended border
        x0, y0, x1, y1 = border.buffer(MARGIN_M).bounds
        # each strip has its own coordinate offset, so the points are merged by their real coordinates
        cols = {n: [] for n in ("x", "y", "z", "intensity", "return_number", "number_of_returns")}
        n_strips = 0
        for f in strips:
            las = laspy.read(f)
            m = np.asarray((las.x >= x0) & (las.x <= x1) & (las.y >= y0) & (las.y <= y1))
            if m.any():
                n_strips += 1
                for n in cols:
                    cols[n].append(np.asarray(getattr(las, n))[m])
        header = laspy.LasHeader(point_format=1, version="1.2")
        header.scales = np.array([0.001, 0.001, 0.001])
        header.offsets = np.array([np.floor(x0), np.floor(y0), 0.0])
        merged = laspy.LasData(header)
        for n in ("x", "y", "z"):
            setattr(merged, n, np.concatenate(cols[n]))
        for n in ("intensity", "return_number", "number_of_returns"):
            setattr(merged, n, np.concatenate(cols[n]))
        merged.update_header()
        parts = range(n_strips)
        area_las = os.path.join(out, "area%d_points.las" % k)
        merged.write(area_las)
        n_pts = len(merged.points)
        dens = n_pts / ((x1 - x0) * (y1 - y0))
        print("[area %d] %d points from %d strips, %.1f points/m2, %d reference buildings"
              % (k, n_pts, len(parts), dens, len(ref)), flush=True)
        # the workflow of the paper
        rd = os.path.join(out, "rasters")
        dsm, dtm, adtm, ndhm, dsm3857 = (os.path.join(rd, n) for n in
                                         ("dsm.tif", "dtm_csf.tif", "aligned_dtm.tif", "ndhm.tif", "dsm3857.tif"))
        pre = R["laz_pre_analysis"](area_las, EPSG)
        R["generate_dsm_last_returns"](area_las, EPSG, dsm, resolution=GRID)
        R["generate_dtm_with_csf_last_returns"](area_las, EPSG, dsm, dtm, pre)
        R["align_rasters"](dtm, dsm, adtm)
        R["generate_ndhm"](adtm, dsm, ndhm)
        R["dsm_to_epsg3857"](dsm, dsm3857)
        R["compute_and_save_tri"](dsm3857, os.path.join(rd, "tri_raster.tif"), os.path.join(rd, "tri.png"), "Vaihingen area %d" % k)
        thr = R["analyze_low_res_ndhm"](ndhm)
        shape = R["extract_alpha_shape_footprints"](ndhm, ALPHA, thr["height_threshold"], EPSG, kernel_size=KERNEL)
        g = gpd.GeoDataFrame(geometry=[shape], crs=EPSG).to_crs(3857)
        R["rasterize_geometry"](g, dsm3857, os.path.join(rd, "alpha_shape_buildings.tif"))
        with rasterio.open(os.path.join(rd, "alpha_shape_buildings.tif")) as s:
            amask, prof = s.read(1), s.profile
        with rasterio.open(dsm3857) as s:
            dem = s.read(1)
        final = R["fast_filter_contours"](amask, dem, prof, height_threshold=thr["height_threshold"] * 0.8,
                                         tri_threshold=thr["tri_threshold"], **FILTER)
        prof.update(dtype="uint8", count=1)
        fm = os.path.join(rd, "building_mask_final.tif")
        with rasterio.open(fm, "w", **prof) as d:
            d.write(final, 1)
        allp = os.path.join(out, "extracted_all.geojson")
        R["Lasb"].building_footprints_to_geojson(fm, allp)
        ext = gpd.read_file(allp).to_crs(EPSG)
        ext = ext[ext.geometry.notna() & ~ext.geometry.is_empty]
        ext = ext[shapely.contains(border, ext.geometry.representative_point().values)].reset_index(drop=True)
        ext[["geometry"]].to_file(os.path.join(out, "extracted_buildings.geojson"), driver="GeoJSON")
        refu = shapely.union_all(ref.geometry.values)
        exu = shapely.union_all(ext.geometry.values) if len(ext) else Polygon()
        inter = exu.intersection(refu).area
        s = dict(area=k, points=n_pts, density_m2=dens, csf=dict(cloth_resolution=pre["cloth_resolution"],
                 rigidness=pre["rigidness"], class_threshold=pre["class_threshold"]),
                 height_threshold=thr["height_threshold"], tri_threshold=thr["tri_threshold"],
                 alpha=ALPHA, kernel=KERNEL, grid_m=GRID, n_extracted=len(ext), n_reference=len(ref),
                 iou=inter / exu.union(refu).area, precision=inter / max(exu.area, 1e-9), recall=inter / refu.area,
                 seconds=time.time() - t0)
        json.dump(s, open(os.path.join(out, "summary.json"), "w"), indent=1)
        print("[area %d] %d outlines extracted; IoU %.3f, precision %.3f, recall %.3f; thresholds height %.2f m, "
              "ruggedness %.2f; cloth %.1f m; %.0f s" % (k, len(ext), s["iou"], s["precision"], s["recall"],
                                                         s["height_threshold"], s["tri_threshold"],
                                                         pre["cloth_resolution"], s["seconds"]), flush=True)


if __name__ == "__main__":
    main()
