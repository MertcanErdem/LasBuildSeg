# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
song_regularity.py
==================
Outline quality of the baseline of Song and Jung (2024) with the measures of
Table 4, so that its footprints can be compared with the regularisers.

The baseline is run with its published default parameters (HT = 1.5 m, K1 = 7,
K2 = 5, RT = 4, DT = 0.1, K3 = 5) through the functions of its implementation
used for the parameter sweep (geocupdata/script2_slope.py): DSM from the lowest
return per 1 m cell (2 m at City of London, as in the sweep), DTM by its
slope-breakline rule, water masking, opening, planarity filter and the final
dilation ("boundary refining"), after which polygons are traced from the
raster. The DSM loop of the original is vectorised; the result is identical.
Polygons are then scored exactly as the regularisers in
run_regularization_benchmark.py (UTM, collinear staircase vertices removed,
matching at IoU >= 0.1).

USAGE
    python song_regularity.py --site hicksdome --out ../results
"""
import argparse, json, os, sys
import numpy as np
import pandas as pd
import geopandas as gpd
import laspy, rasterio
from rasterio.transform import from_origin
from rasterio.features import shapes
from scipy import ndimage
from scipy.ndimage import median_filter, minimum_filter
import cv2
import shapely.geometry

sys.path.insert(0, os.environ.get("LBS_GEOCUP", "geocupdata"))
import script2_slope as s2                       # Song baseline as used in the sweep
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import evaluate_regularization as ev
from run_regularization_benchmark import (explode, clean_raw, orientation_error_deg,
                                          scene_scores)
from shapely.ops import unary_union

# data folders: set LBS_BENCHMARK (and LBS_GEOCUP) to where the benchmark data are
B = os.environ.get("LBS_BENCHMARK", "benchmark")
SITES = {   # LAZ, EPSG, unit ("meter" = native units, "feet" = converted to metres), cell size (as in the sweep)
    "hicksdome": (os.path.join(B, "raw_las", "USGS_LPC_IL_HicksDome_FluorsparDistrict_2019_D19_2339_5650.laz"), 6457, "meter", 1),   # native ftUS: 1 ftUS cells, HT in ftUS, as LasBuildSeg
    "england": (os.path.join(B, "raw_las", "TQ3580_P_12151_20201212_20201212.laz"), 27700, "meter", 2),
    "france": (os.path.join(B, "raw_las", "LHD_FXX_0679_6859_PTS_O_LAMB93_IGN69.laz"), 2154, "meter", 1),
    "purdue": (os.path.join(os.environ.get("LBS_GEOCUP", "geocupdata"), "LAS_Purdue.las"), 2968, "feet", 1),
}
DEFAULTS = dict(HT=1.5, K1=7, K2=5, RT=4, DT=0.1, K3=5)


def base_rasters(laz, epsg, unit, target_res):
    """DSM (lowest return per cell, gaps nearest-filled) and DTM, as
    script2_slope.ensure_base_rasters, with the per-point loop vectorised."""
    res = target_res if unit == "meter" else target_res / 0.3048
    zfac = 0.3048 if unit == "feet" else 1.0
    las = laspy.read(laz)
    x, y, z = np.asarray(las.x), np.asarray(las.y), np.asarray(las.z) * zfac
    xmin, ymax = las.header.mins[0], las.header.maxs[1]
    ncol = round((las.header.maxs[0] - xmin) / res)
    nrow = round((ymax - las.header.mins[1]) / res)
    del las
    col = ((x - xmin) / res).astype(np.int64)
    row = ((ymax - y) / res).astype(np.int64)
    ok = (col >= 0) & (col < ncol) & (row >= 0) & (row < nrow)
    last = np.full(nrow * ncol, np.inf, dtype=np.float64)
    np.minimum.at(last, row[ok] * ncol + col[ok], z[ok])
    del x, y, z, col, row, ok
    last = last.reshape(nrow, ncol).astype(np.float32)
    last[~np.isfinite(last)] = np.nan
    dsm = s2.interpolation(last, method="nearest").astype("float32")
    # DTM, Rule A, verbatim from script2_slope
    d = median_filter(median_filter(minimum_filter(dsm, 3), 5), 5)
    slope = np.arctan(s2.sobel_filter(d) / (4 * target_res)) * (180 / np.pi)
    temp = np.uint8(1 - (slope >= s2.SLOPE_THRESHOLD))
    temp[:, 0] = 0; temp[0, :] = 0; temp[-1, :] = 0; temp[:, -1] = 0
    _, lab, stats, _ = cv2.connectedComponentsWithStats(temp, connectivity=4)
    ground = (lab == np.argmax(stats[1:, 4]) + 1)
    tmp = d.copy(); tmp[~ground] = np.nan
    dtm = s2.interpolation(tmp, method="linear")
    if np.isnan(dtm).any():
        dtm = s2.interpolation(dtm, method="nearest")
    m = (dtm > dsm) | (np.abs(dtm - dsm) < 0.1)
    dtm[m] = dsm[m]
    return dsm, dtm, last, from_origin(xmin, ymax, res, res)


def song_polygons(dsm, dtm, last, transform, HT, K1, K2, RT, DT, K3):
    """Steps of script2_slope.run_pipeline."""
    ndhm = dsm - dtm
    cand = (ndhm > HT) & ~s2._classify_water(last)
    cand = ndimage.binary_dilation(ndimage.binary_erosion(cand, np.ones((K1, K1))), np.ones((K1, K1)))
    planar = s2._roughness(ndhm, K2) < RT
    _, labels, stats, _ = cv2.connectedComponentsWithStats(cand.astype(np.uint8))
    sp = np.bincount(labels.ravel(), weights=planar.ravel())
    with np.errstate(divide="ignore", invalid="ignore"):
        ratio = np.where(stats[:, cv2.CC_STAT_AREA] != 0, sp / stats[:, cv2.CC_STAT_AREA], 0)
    cand = cand * np.isin(labels, np.where(ratio >= DT)[0])
    b2d = cv2.dilate(cand.astype(np.uint8), np.ones((K3, K3)))
    return [shapely.geometry.shape(g) for g, v in shapes(b2d, mask=b2d == 1, transform=transform)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--site", required=True, choices=sorted(SITES))
    ap.add_argument("--out", default="../results")
    a = ap.parse_args()
    laz, epsg, unit, tres = SITES[a.site]
    s2.TARGET_RES = tres                          # water-mask sizes are in cells of this size
    dsm, dtm, last, tr = base_rasters(laz, epsg, unit, tres)
    polys = song_polygons(dsm, dtm, last, tr, **DEFAULTS)
    del dsm, dtm, last
    pred = gpd.GeoDataFrame(geometry=polys, crs=f"EPSG:{epsg}")
    out = os.path.join(a.out, a.site)
    pred.to_file(os.path.join(out, "song_baseline.gpkg"), layer="song_default", driver="GPKG")

    # scoring exactly as run_regularization_benchmark.py
    gt = gpd.read_file(os.path.join(out, "all_methods.gpkg"), layer="reference")
    pred = explode(pred)
    utm = gt.crs
    pred = pred.to_crs(utm)
    pred["geometry"] = [clean_raw(g) for g in pred.geometry]
    pred = pred[pred.geometry.notna()].reset_index(drop=True)
    pairs = ev.match_polygons(pred, gt)
    rec = []
    for pi, gi, mi in pairs:
        q, g = pred.geometry.iloc[pi], gt.geometry.iloc[gi]
        m = ev.compute_all_metrics(q, g)
        n_gt = len(np.asarray(g.exterior.coords)) - 1
        m.update(pred_idx=pi, gt_idx=gi, orient_err_deg=orientation_error_deg(q, g),
                 n_ratio=m["n_verts"] / n_gt if n_gt else np.nan)
        rec.append(m)
    pp = pd.DataFrame(rec)
    sc = scene_scores(list(pred.geometry), unary_union(list(gt.geometry)))
    summary = dict(site=a.site, n_polygons=len(pred), n_matched=len(pp), scene_iou=sc["iou"],
                   polis=pp.polis_m.median(), orient=pp.orient_err_deg.median(),
                   n_ratio=pp.n_ratio.median(), nv=pp.n_verts.median(), params=DEFAULTS)
    pp.to_csv(os.path.join(out, "song_baseline_per_polygon.csv"), index=False)
    json.dump(summary, open(os.path.join(out, "song_baseline.json"), "w"), indent=1, default=float)
    print(json.dumps(summary, default=float))


if __name__ == "__main__":
    main()
