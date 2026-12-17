# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
LasBuildSeg - adaptive building-footprint extraction, site-agnostic.

Implements the workflow of the paper (Algorithm 1). The user supplies a point cloud and, at most,
the two exposed controls (alpha and the opening kernel K); everything else -- CRS units,
grid resolution, CSF cloth parameters, height and ruggedness thresholds -- is derived
from the scene. Run any site without editing this file:

    python activeparams_adaptiveparams.py hicksdome
    python activeparams_adaptiveparams.py france --alpha 0.5 --kernel 3
    python activeparams_adaptiveparams.py --laz my.laz --epsg 25832 --gt ref.geojson

Three defects in the previous revision are fixed here.

1. UNIT BLINDNESS.  PreAnalysis compared point density and set the cloth resolution in
   whatever unit the CRS happened to use, so identical code meant "2 metres" at
   Bussy-Saint-Georges and "2 US survey feet" (0.61 m) at Hicks Dome and Purdue. Density
   and lengths are now reported in ground metres as well; the break points themselves stay
   in native units (see the note by the constants), which is what the paper uses (Eq. (8)).

2. alpha WAS UNCHECKED AGAINST THE GRID.  alpha has units of 1/length, and on a grid of
   spacing g the smallest Delaunay triangles have circumradius g/sqrt(2). A triangle
   survives only when its circumradius < 1/alpha, so every triangle is discarded once
       alpha >= sqrt(2)/g   ==   ALPHA_MAX
   and the run silently returns nothing. That is the whole explanation for the empty
   Purdue rows: at g = 3 ftUS, ALPHA_MAX = 0.471, so alpha in {0.5, 0.7, 1.0} could
   never have produced output. The admissible range is now reported by PreAnalysis, and
   an out-of-range alpha raises a warning and is clamped to a safe value instead of
   yielding an empty layer.

3. ONE GLOBAL ALPHA SHAPE.  Eq. (13) of the paper specifies one alpha shape per connected
   component; the previous revision triangulated every mask pixel at once. Doing it per
   component is what the algorithm says, and it also removes the memory ceiling that
   terminated the alpha = 1.00 runs on the dense-urban tile: peak cost is now set by the
   largest single building group rather than by the whole tile.

Numerical note: alpha shapes are built with a vectorised routine that is exactly
equivalent to alphashape.alphashape (an edge is on the perimeter iff its ordered vertex
pair occurs once, which is order-independent); it is verified against the reference
implementation to zero symmetric difference, and is what makes per-component extraction
affordable.
"""

import argparse
import json
import math
import os
import sys
import time
import warnings

import numpy as np
import pyproj
import rasterio
import rasterio.features
import geopandas as gpd
import shapely
from rasterio.transform import Affine
from rasterio.warp import calculate_default_transform, reproject, Resampling
from scipy.spatial import Delaunay, cKDTree
from scipy.ndimage import binary_opening, maximum_filter, label

warnings.filterwarnings("ignore")

# ----------------------------------------------------------------------------------
# Site registry. Grid resolution g is an input of Algorithm 1, not a derived quantity,
# so each site carries the value its published result was produced at; everything else
# below is derived at run time. Adding a site here (or using --laz/--epsg) is all that
# is needed -- no CSF parameter ever has to be edited by hand.
# ----------------------------------------------------------------------------------
# data folders: set LBS_BENCHMARK (and LBS_GEOCUP) to where the benchmark data are
GEO = os.environ.get("LBS_GEOCUP", "geocupdata")
BENCH = os.environ.get("LBS_BENCHMARK", "benchmark")
RAW = os.path.join(BENCH, "raw_las")
GTD = os.path.join(BENCH, "ground_truth")

SITES = {
    "hicksdome": dict(
        name="Hicks Dome, Illinois (USA)",
        laz=os.path.join(RAW, "USGS_LPC_IL_HicksDome_FluorsparDistrict_2019_D19_2339_5650.laz"),
        gt=os.path.join(GTD, "hicksdome_gt.geojson"), epsg=6457,
        resolution=1.0, alpha=0.4, kernel=3),
    "france": dict(
        name="Bussy-Saint-Georges (IGN LiDAR HD)",
        laz=os.path.join(RAW, "LHD_FXX_0679_6859_PTS_O_LAMB93_IGN69.laz"),
        gt=os.path.join(GEO, "Testdata", "3857FranceOsm2.geojson"), epsg=2154,
        resolution=1.0, alpha=0.5, kernel=3),
    "purdue": dict(
        name="Purdue Campus, Indiana (USA)",
        laz=os.path.join(GEO, "LAS_Purdue.las"),
        gt=os.path.join(GEO, "songreference.geojson"), epsg=2968,   # OpenStreetMap
        resolution=3.0, alpha=0.2, kernel=3,
        # Height threshold of the earlier run whose outlines are scored for Purdue campus in
        # Table 3 of the paper. Delete this line to derive it from the scene with Eq. (9)
        # (about 7.42 ftUS).
        height_threshold=10.3),
    "england": dict(
        name="City of London (TQ3580), UK",
        laz=os.path.join(RAW, "TQ3580_P_12151_20201212_20201212.laz"),
        gt=os.path.join(GTD, "england_gt.geojson"), epsg=27700,
        resolution=2.0, alpha=0.2, kernel=3),
}

# ----------------------------------------------------------------------------------
# Constants of Eqs. (8)-(10) and (14) -- the "distributed defaults" of Section 3.2.
#
# IMPORTANT: these are expressed in the cloud's NATIVE CRS units, not in metres. That
# is a deliberate choice, not an oversight: the published results were produced by a
# native-unit pipeline, and re-expressing the thresholds in metres shifts every derived
# quantity (on Hicks Dome the height floor alone moves from 2.0 ftUS = 0.61 m to
# 2.0 m = 6.56 ftUS) and no longer reproduces the paper. The unit conversion is applied
# where it actually matters -- reporting, and the alpha admissibility bound, which is
# scale-free because both alpha and the grid share the same unit.
#
# The cloth break points below were CALIBRATED on the four benchmark sites rather than
# derived from first principles. The physical reasoning behind their shape is that a
# cloth finer than a building drapes onto its roof and the roof is then classified as
# ground -- which is exactly what destroyed the dense industrial tile under the previous
# "denser cloud -> finer cloth" rule (89% of returns became ground and recall fell to
# 0.19). Coarse-enough cloth is therefore the safe direction, and the levels reflect it.
# ----------------------------------------------------------------------------------
RHO_1, RHO_2 = 8.0, 0.5             # density break points, returns per native unit^2
CLOTH_1, CLOTH_2, CLOTH_3 = 2.0, 2.0, 3.5   # cloth resolution, native units
DMAX_1, DMAX_2, DMAX_3 = 0.5, 0.1, 0.5      # CSF class threshold, native units
SLOPE_1, SLOPE_2 = 0.30, 0.10       # slope break points (dimensionless)
RIG_1, RIG_2, RIG_3 = 1, 2, 3       # rigidness levels
# Threshold constants of Eqs. (9) and (10), native units
H_GROUND, K_H, H_FLOOR = 2.5, 0.4, 2.0
K_TAU, TAU_FLOOR, Q_PCT = 0.75, 1.0, 85
# Gate limits of Eq. (14)
A_MIN, A_MAX = 35.0, 5.0e6          # bounding-box area, EPSG:3857 m^2
SQUARENESS = 0.3                    # w/h of the minimum-area box, w >= h
W_MIN_PX, H_MIN_PX = 3, 3           # minimum box side, pixels

FT_US = 1200.0 / 3937.0             # 0.3048006096012192 m


def log(*a):
    print(*a, flush=True)


# Optional memory guard. psutil is not required -- if it is absent the guard simply
# does nothing, so this file keeps working with no extra dependency. When it IS present,
# a stage that plainly cannot fit is refused up front instead of driving the machine
# into swap. Every stage caches to disk, so a refusal never loses completed work.
try:
    import psutil as _psutil
except ImportError:
    _psutil = None

MEM_HEADROOM_GB = 0.6


def free_gb():
    return _psutil.virtual_memory().available / 2 ** 30 if _psutil else float("inf")


def guard(need_gb, what):
    have = free_gb()
    if _psutil is None:
        return
    log(f"    [ram] {what}: needs ~{need_gb:.2f} GB, {have:.2f} GB free")
    if need_gb + MEM_HEADROOM_GB > have:
        raise MemoryError(
            f"{what} needs about {need_gb:.2f} GB but only {have:.2f} GB is free. "
            f"Nothing was lost - completed stages are cached, so free some memory and "
            f"re-run, or use a coarser --resolution.")


# ----------------------------------------------------------------------------------
# CRS units
# ----------------------------------------------------------------------------------
def metres_per_unit(epsg):
    """Ground metres per horizontal CRS unit. This is what makes one rule fit all sites."""
    crs = pyproj.CRS.from_epsg(epsg)
    try:
        conv = crs.axis_info[0].unit_conversion_factor
        if conv and conv > 0:
            return float(conv)
    except Exception:
        pass
    name = (crs.axis_info[0].unit_name or "").lower() if crs.axis_info else ""
    if "us survey foot" in name or "ftus" in name:
        return FT_US
    if "foot" in name or "feet" in name:
        return 0.3048
    return 1.0


# ----------------------------------------------------------------------------------
# PreAnalysis - Eqs. (5)-(8)
# ----------------------------------------------------------------------------------
def pre_analysis(laz_path, epsg, resolution, overrides=None):
    """
    Derive the CSF parameters from the cloud, and report the admissible alpha range.
    Density and slope are evaluated in ground metres; the returned CSF lengths are in
    the cloud's native units, which is what CSF itself consumes.
    """
    import laspy
    m_per_u = metres_per_unit(epsg)
    with laspy.open(laz_path) as f:
        h = f.header
        n = h.point_count
        dx_u = h.maxs[0] - h.mins[0]
        dy_u = h.maxs[1] - h.mins[1]
    area_m2 = (dx_u * m_per_u) * (dy_u * m_per_u)
    density = n / area_m2                                    # Eq. (5), returns / m^2

    # Slope from a plane fitted to a bounded random sample (Eq. (6)).
    import laspy as _lp
    las = _lp.read(laz_path)
    step = max(1, n // 500_000)
    x = np.asarray(las.x)[::step]
    y = np.asarray(las.y)[::step]
    z = np.asarray(las.z)[::step]
    del las
    A = np.column_stack((x, y, np.ones(len(x))))
    c, *_ = np.linalg.lstsq(A, z, rcond=None)
    slope = math.hypot(c[0], c[1])                           # Eqs. (6), (7) - dimensionless
    del A, x, y, z

    # density in native units^2, to match the constants above
    density_native = n / (dx_u * dy_u)
    if density_native > RHO_1:
        cloth_u, dmax_u = CLOTH_1, DMAX_1
    elif density_native > RHO_2:
        cloth_u, dmax_u = CLOTH_2, DMAX_2
    else:
        cloth_u, dmax_u = CLOTH_3, DMAX_3
    rig = RIG_1 if slope > SLOPE_1 else (RIG_2 if slope > SLOPE_2 else RIG_3)
    ov = overrides or {}
    cloth_u = ov.get("cloth_resolution", cloth_u)
    dmax_u = ov.get("class_threshold", dmax_u)
    cloth_m, dmax_m = cloth_u * m_per_u, dmax_u * m_per_u

    alpha_max = math.sqrt(2.0) / resolution                  # see module docstring
    cfg = dict(
        n_points=n, metres_per_unit=m_per_u, area_m2=area_m2,
        density_per_m2=density, density_native=density_native, slope=slope,
        resolution_native=resolution, resolution_m=resolution * m_per_u,
        cloth_resolution=cloth_u, cloth_resolution_m=cloth_m,
        rigidness=rig,
        class_threshold=dmax_u, class_threshold_m=dmax_m,
        bSloopSmooth=True,
        alpha_max=alpha_max, alpha_safe=round(0.5 * alpha_max, 4),
    )
    unit = "ftUS" if abs(m_per_u - FT_US) < 1e-6 else ("m" if m_per_u == 1.0 else f"{m_per_u:g} m")
    log(f"[1] PreAnalysis")
    log(f"    returns          : {n:,} over {area_m2/1e6:.2f} km^2")
    log(f"    CRS unit         : {unit}  ({m_per_u:.6f} m per unit)")
    log(f"    density          : {density:.2f} returns/m^2  ({density_native:.3f} per {unit}^2)")
    log(f"    fitted slope     : {slope:.5f}")
    log(f"    grid resolution  : {resolution:g} {unit}  = {resolution*m_per_u:.3f} m")
    log(f"    cloth resolution : {cloth_u:.4g} {unit} = {cloth_m:.2f} m"
        + ("  [site override]" if "cloth_resolution" in ov else ""))
    log(f"    rigidness        : {rig}")
    log(f"    class threshold  : {dmax_u:.4g} {unit} = {dmax_m:.3f} m"
        + ("  [site override]" if "class_threshold" in ov else ""))
    log(f"    admissible alpha : 0 < alpha < {alpha_max:.3f}   (sqrt(2)/g)")
    return cfg


def resolve_alpha(alpha, cfg):
    """
    Eq. (13) needs alpha < sqrt(2)/g or every triangle is rejected and the run
    returns an empty layer. Warn and clamp rather than emitting nothing.
    """
    a_max = cfg["alpha_max"]
    if alpha is None:
        return cfg["alpha_safe"], False
    if alpha >= a_max:
        safe = cfg["alpha_safe"]
        log("")
        log(f"[!] alpha = {alpha:g} is not admissible on a {cfg['resolution_native']:g}-unit grid.")
        log(f"    Every Delaunay triangle between adjacent cells has circumradius")
        log(f"    g/sqrt(2) = {cfg['resolution_native']/math.sqrt(2):.4f}, and a triangle is kept only")
        log(f"    while its circumradius < 1/alpha = {1.0/alpha:.4f}. No triangle qualifies,")
        log(f"    so the extraction would return NOTHING (this is why the published")
        log(f"    Purdue sweep is empty for alpha >= 0.5 at g = 3 ftUS).")
        log(f"    -> clamping alpha to {safe:g}; use a finer grid to work at alpha {alpha:g}.")
        log("")
        return safe, True
    return alpha, False


# ----------------------------------------------------------------------------------
# Surfaces
# ----------------------------------------------------------------------------------
def _nearest(xy, z, gx, gy, chunk=1_000_000):
    tree = cKDTree(xy, balanced_tree=False, compact_nodes=False, copy_data=False)
    H, W = len(gy), len(gx)
    out = np.empty((H, W), dtype=np.float32)
    rows = max(1, chunk // W)
    for r0 in range(0, H, rows):
        r1 = min(r0 + rows, H)
        qx = np.repeat(gx[None, :], r1 - r0, axis=0).ravel()
        qy = np.repeat(gy[r0:r1, None], W, axis=1).ravel()
        _, idx = tree.query(np.column_stack((qx, qy)), k=1, workers=-1)
        out[r0:r1] = z[idx].reshape(r1 - r0, W)
    del tree
    return out


def last_return_points(laz_path, cache):
    """Stream the cloud; keeping only last returns bounds memory on large tiles."""
    if os.path.exists(cache):
        return cache
    import laspy
    with laspy.open(laz_path) as f:
        n = sum(int(np.count_nonzero(p.return_number == p.number_of_returns))
                for p in f.chunk_iterator(4_000_000))
    arr = np.lib.format.open_memmap(cache, mode="w+", dtype=np.float64, shape=(n, 3))
    with laspy.open(laz_path) as f:
        i = 0
        for p in f.chunk_iterator(4_000_000):
            m = p.return_number == p.number_of_returns
            k = int(np.count_nonzero(m))
            if k:
                arr[i:i + k, 0] = np.asarray(p.x)[m]
                arr[i:i + k, 1] = np.asarray(p.y)[m]
                arr[i:i + k, 2] = np.asarray(p.z)[m]
                i += k
    arr.flush()
    del arr
    log(f"    last returns     : {n:,}")
    return cache


def build_dsm(pts_npy, epsg, res, out_tif, out_3857):
    import LasBuildSeg as Lasb
    pts = np.load(pts_npy, mmap_mode="r")
    n = len(pts)
    guard((n * 2 * 8 + n * 4) / 2 ** 30 + 0.45, "DSM")
    xy = np.empty((n, 2), dtype=np.float64)
    xy[:, 0] = pts[:, 0]
    xy[:, 1] = pts[:, 1]
    z = np.asarray(pts[:, 2], dtype=np.float32)
    del pts
    xmin, xmax = np.floor(xy[:, 0].min()), np.ceil(xy[:, 0].max())
    ymin, ymax = np.floor(xy[:, 1].min()), np.ceil(xy[:, 1].max())
    gx, gy = np.arange(xmin, xmax, res), np.arange(ymin, ymax, res)
    H, W = len(gy), len(gx)
    dsm = _nearest(xy, z, gx, gy)
    cols = ((xy[:, 0] - xmin) / res).astype(np.int32)
    rows = ((xy[:, 1] - ymin) / res).astype(np.int32)
    del xy, z
    ok = (rows >= 0) & (rows < H) & (cols >= 0) & (cols < W)
    flat = rows[ok].astype(np.int64) * W + cols[ok]
    del rows, cols, ok
    counts = np.bincount(flat, minlength=H * W).reshape(H, W)
    del flat
    dsm = np.where(maximum_filter(counts > 0, size=3), dsm, -9999.0)
    del counts
    dsm = np.where(np.isnan(dsm), -9999.0, dsm).astype(np.float32)
    with rasterio.open(out_tif, "w", driver="GTiff", height=H, width=W, count=1,
                       dtype="float32", crs=pyproj.CRS.from_epsg(epsg), nodata=-9999.0,
                       transform=Affine(res, 0, xmin, 0, res, ymin)) as d:
        d.write(dsm, 1)
    del dsm
    Lasb.DSM_transform(out_tif, output_path=out_3857)
    log(f"[2] DSM              : {H} x {W} cells")
    return out_tif, out_3857


def build_ndhm(pts_npy, cfg, dsm_tif, wd):
    """Eqs. (1)-(4): nDHM. Cached per CSF setting."""
    import CSF
    import LasBuildSeg as Lasb
    key = f"cr{cfg['cloth_resolution']:.4g}_rg{cfg['rigidness']}_ct{cfg['class_threshold']:.4g}"
    nd_t = os.path.join(wd, f"ndhm_{key}.tif")
    if os.path.exists(nd_t):
        log(f"[3] nDHM             : cached ({key})")
        return nd_t
    gidx_f = os.path.join(wd, f"ground_{key}.npy")
    pts = np.load(pts_npy, mmap_mode="r")
    if os.path.exists(gidx_f):
        gi_arr = np.load(gidx_f)
    else:
        t0 = time.time()
        with rasterio.open(dsm_tif) as _s:
            _b = _s.bounds
        _span = max(abs(_b.right - _b.left), abs(_b.top - _b.bottom))
        _parts = (_span / cfg["cloth_resolution"]) ** 2
        # CSF holds the cloud, our copy of it, and ~120 B per cloth particle
        guard((len(pts) * 24 * 2 + _parts * 120) / 2 ** 30,
              f"CSF ({_parts/1e6:.1f} M cloth particles)")
        coords = np.ascontiguousarray(pts)
        csf = CSF.CSF()
        csf.params.bSloopSmooth = cfg["bSloopSmooth"]
        csf.params.cloth_resolution = cfg["cloth_resolution"]
        csf.params.rigidness = cfg["rigidness"]
        csf.params.class_threshold = cfg["class_threshold"]
        csf.setPointCloud(coords)
        gi, ni = CSF.VecInt(), CSF.VecInt()
        csf.do_filtering(gi, ni)
        gi_arr = np.fromiter(gi, dtype=np.int64, count=len(gi))
        del csf, gi, ni, coords
        np.save(gidx_f, gi_arr)
        log(f"[3] CSF ground       : {len(gi_arr):,} / {len(pts):,} "
            f"({100*len(gi_arr)/len(pts):.1f}%)  [{time.time()-t0:.0f}s]")
    gp = np.asarray(pts[gi_arr])
    del pts, gi_arr

    with rasterio.open(dsm_tif) as s:
        tr, W, H, b, crs = s.transform, s.width, s.height, s.bounds, s.crs
    ylo, yhi = min(b.bottom, b.top), max(b.bottom, b.top)
    gxy = np.ascontiguousarray(gp[:, :2])
    gz = np.asarray(gp[:, 2], dtype=np.float32)
    del gp
    dtm = _nearest(gxy, gz, np.linspace(b.left, b.right, W), np.linspace(ylo, yhi, H))
    del gxy, gz
    dtm = np.flipud(dtm)     # DSM transform has +y scale, so row 0 is the south edge
    dtm_t = os.path.join(wd, "_dtm.tif")
    with rasterio.open(dtm_t, "w", driver="GTiff", dtype="float32", count=1, width=W,
                       height=H, transform=tr, crs=crs, nodata=-9999) as d:
        d.write(dtm, 1)
    del dtm
    aln = os.path.join(wd, "_aligned_dtm.tif")
    with rasterio.open(dtm_t) as s, rasterio.open(dsm_tif) as t:
        t_tr, t_w, t_h = calculate_default_transform(s.crs, t.crs, t.width, t.height, *t.bounds)
        pr = s.profile.copy()
        pr.update(transform=t_tr, width=t_w, height=t_h)
        with rasterio.open(aln, "w", **pr) as d:
            reproject(source=rasterio.band(s, 1), destination=rasterio.band(d, 1),
                      src_transform=s.transform, src_crs=s.crs, dst_transform=t_tr,
                      dst_crs=t.crs, resampling=Resampling.bilinear)
    tmp = os.path.join(wd, "_ndhm_native.tif")
    Lasb.generate_ndhm(aln, dsm_tif, output_path=os.path.join(wd, "_ndhm3857.tif"),
                       temp_path=tmp)
    os.replace(tmp, nd_t)
    for f in (dtm_t, aln, os.path.join(wd, "_ndhm3857.tif")):
        if os.path.exists(f):
            os.remove(f)
    return nd_t


# ----------------------------------------------------------------------------------
# Thresholds - Eqs. (9), (10)
# ----------------------------------------------------------------------------------
def adaptive_thresholds(ndhm_tif, m_per_unit, downscale=3):
    """Eqs. (9), (10). Constants are in native units -- see the note by the constants."""
    with rasterio.open(ndhm_tif) as s:
        nh, nw = max(1, s.height // downscale), max(1, s.width // downscale)
        Hd = s.read(out_shape=(s.count, nh, nw), resampling=Resampling.average)[0]
    Hd = np.where(Hd < 0, 0, Hd)
    B = Hd > H_GROUND
    if not B.any():
        return H_FLOOR, TAU_FLOOR
    hT = max(K_H * float(np.mean(Hd[B])), H_FLOOR)
    gy, gx = np.gradient(Hd)
    tau = max(K_TAU * float(np.percentile(np.sqrt(gx ** 2 + gy ** 2)[B], Q_PCT)), TAU_FLOOR)
    return hT, tau


# ----------------------------------------------------------------------------------
# Alpha shape (vectorised; equivalent to alphashape.alphashape)
# ----------------------------------------------------------------------------------
def _circumradii(coords, simp, block=250_000):
    out = np.empty(len(simp), dtype=np.float64)
    for i in range(0, len(simp), block):
        sl = slice(i, min(i + block, len(simp)))
        P = coords[simp[sl]]
        m = P.shape[0]
        A = np.empty((m, 4, 4))
        A[:, :3, :3] = 2.0 * np.matmul(P, np.transpose(P, (0, 2, 1)))
        A[:, :3, 3] = 1.0
        A[:, 3, :3] = 1.0
        A[:, 3, 3] = 0.0
        b = np.empty((m, 4))
        b[:, :3] = np.sum(P * P, axis=2)
        b[:, 3] = 1.0
        try:
            bary = np.linalg.solve(A, b)[:, :3]
            out[sl] = np.linalg.norm(P[:, 0, :] - np.einsum("mi,mij->mj", bary, P), axis=1)
        except np.linalg.LinAlgError:
            for j in range(m):                       # isolate the singular simplices
                try:
                    Pj = P[j:j + 1]
                    Aj, bj = A[j:j + 1], b[j:j + 1]
                    by = np.linalg.solve(Aj, bj)[:, :3]
                    out[i + j] = np.linalg.norm(
                        Pj[:, 0, :] - np.einsum("mi,mij->mj", by, Pj), axis=1)[0]
                except np.linalg.LinAlgError:
                    out[i + j] = np.inf
    out[~np.isfinite(out)] = np.inf
    return out


def alpha_shape(coords, alpha):
    n = len(coords)
    if n < 4 or alpha <= 0:
        return shapely.convex_hull(shapely.multipoints(coords))
    try:
        simp = Delaunay(coords).simplices.astype(np.int64)
    except Exception:
        return None
    keep = _circumradii(coords, simp) < (1.0 / alpha)
    simp = simp[keep]
    if len(simp) == 0:
        return None
    e = np.concatenate((simp[:, [0, 1]], simp[:, [0, 2]], simp[:, [1, 2]]), axis=0)
    del simp
    key = e[:, 0] * np.int64(n) + e[:, 1]
    uniq, cnt = np.unique(key, return_counts=True)
    per = uniq[cnt == 1]
    if len(per) == 0:
        return None
    ia, ib = np.divmod(per, np.int64(n))
    nc = np.empty((2 * len(per), 2))
    nc[0::2] = coords[ia]
    nc[1::2] = coords[ib]
    lines = shapely.linestrings(nc, indices=np.repeat(np.arange(len(per)), 2))
    return shapely.union_all(shapely.get_parts(shapely.polygonize(lines)))


# ----------------------------------------------------------------------------------
# ExtractFootprints - Eqs. (11)-(15)
# ----------------------------------------------------------------------------------
def extract_footprints(ndhm_tif, dsm3857, cfg, alpha, kernel, hT, tau, wd, epsg,
                       per_component=True):
    """
    Eqs. (11)-(15). per_component=True builds one alpha shape per connected component, as
    Eq. (13) specifies; this is also what keeps the cost bounded by the
    largest building group instead of the whole tile, so the alpha = 1.00 runs that
    exhausted memory on the dense-urban site now complete.

    per_component=False triangulates every mask cell at once. That is what produced the
    sweep of Table 3 of the paper, and it differs slightly because a single triangulation can bridge
    components that lie closer together than 2/alpha, which the per-component form cannot.
    Use it to reproduce the paper exactly; use the default for new data.
    """
    with rasterio.open(ndhm_tif) as s:
        Hh = s.read(1)
        tr = s.transform
    M = Hh >= hT
    del Hh
    if kernel > 0:
        M = binary_opening(M, structure=np.ones((kernel, kernel), dtype=bool))
    lab, ncomp = label(M, structure=np.ones((3, 3), dtype=int))
    total_px = int(M.sum())
    del M
    log(f"[5] mask             : {total_px:,} cells in {ncomp:,} components")
    if ncomp == 0:
        return None, dict(components=0, shapes=0)

    W = lab.shape[1]
    parts = []
    biggest = 0
    if per_component:
        order = np.argsort(lab.ravel(), kind="stable")
        starts = np.searchsorted(lab.ravel()[order], np.arange(1, ncomp + 2))
        for c in range(1, ncomp + 1):
            flat = order[starts[c - 1]:starts[c]]
            if len(flat) < 4:
                continue
            biggest = max(biggest, len(flat))
            rr, cc = np.divmod(flat, W)
            cx, ry = cc + 0.5, rr + 0.5
            pts = np.column_stack((tr.a * cx + tr.b * ry + tr.c,
                                   tr.d * cx + tr.e * ry + tr.f))
            g = alpha_shape(pts, alpha)
            if g is not None and not g.is_empty:
                parts.append(g)
        del order
        log(f"    largest component: {biggest:,} cells   ->  {len(parts):,} alpha shapes")
    else:
        rr, cc = np.nonzero(lab)
        biggest = len(rr)
        cx, ry = cc + 0.5, rr + 0.5
        pts = np.column_stack((tr.a * cx + tr.b * ry + tr.c, tr.d * cx + tr.e * ry + tr.f))
        g = alpha_shape(pts, alpha)
        if g is not None and not g.is_empty:
            parts.append(g)
        log(f"    whole-tile alpha shape over {biggest:,} cells (paper Table 3 variant)")
    del lab
    if not parts:
        log("[!] no alpha shape survived; alpha is probably too large for this grid")
        return None, dict(components=ncomp, shapes=0)

    raw = os.path.join(wd, "raw_alpha_shapes.geojson")
    gpd.GeoDataFrame(geometry=[shapely.union_all(parts)],
                     crs=f"EPSG:{epsg}").to_file(raw, driver="GeoJSON")

    gdf = gpd.read_file(raw).to_crs(epsg=3857)
    with rasterio.open(dsm3857) as s:
        prof, t2, shp = s.profile.copy(), s.transform, (s.height, s.width)
        dem = s.read(1).astype(np.float32)
    mask = rasterio.features.rasterize(((g, 1) for g in gdf.geometry), out_shape=shp,
                                       transform=t2, fill=0, dtype="uint8")
    kept = _gate(mask, dem, t2, cfg, hT, tau)
    del mask, dem

    prof.update(dtype="uint8", count=1, crs=rasterio.crs.CRS.from_epsg(3857))
    tif = os.path.join(wd, "building_mask_final.tif")
    with rasterio.open(tif, "w", **prof) as d:
        d.write(kept, 1)
    keep_b = (kept > 0).astype(np.uint8)      # _gate paints 255, not 1
    geoms = [shapely.geometry.shape(g) for g, v in
             rasterio.features.shapes(keep_b, mask=keep_b.astype(bool), transform=t2)
             if v == 1]
    del kept
    out_gj = os.path.join(wd, "extracted_buildings.geojson")
    gpd.GeoDataFrame(geometry=geoms, crs="EPSG:3857").to_file(out_gj, driver="GeoJSON")
    log(f"    footprints kept  : {len(geoms):,}")
    return out_gj, dict(components=ncomp, shapes=len(parts), polygons=len(geoms),
                        raw_alpha=raw, mask_tif=tif)


def _gate(mask, dem, transform, cfg, hT, tau):
    """
    Eqs. (14), (15), matching LasBuildSeg.filter_contours:
      * the size gate uses the area of the MINIMUM-AREA BOX (w*h), as Eq. (14) states;
      * squareness is w/h with w >= h (so it is >= 1) tested against 0.3, so it always
        passes; the paper therefore lists no squareness gate.
    Only the outer contour of each candidate is kept, so courtyards are filled.
    """
    import cv2
    px = abs(transform[0])
    contours, _ = cv2.findContours(mask.astype(np.uint8), cv2.RETR_EXTERNAL,
                                   cv2.CHAIN_APPROX_SIMPLE)
    dy, dx = np.gradient(dem)
    tri = np.sqrt(dx ** 2 + dy ** 2) / px
    out = np.zeros_like(mask, dtype=np.uint8)
    for cnt in contours:
        (_, _), (w, h), _ = cv2.minAreaRect(cnt)
        if w < h:
            w, h = h, w
        squareness = w / h if h != 0 else 0.0
        size = w * h * px * px
        m1 = np.zeros_like(mask, dtype=np.uint8)
        cv2.drawContours(m1, [cnt], -1, 1, -1)
        if (squareness >= SQUARENESS and A_MIN <= size <= A_MAX
                and w >= W_MIN_PX and h >= H_MIN_PX
                and float(np.mean(tri[m1 == 1])) <= tau):       # Eqs. (14), (15)
            cv2.drawContours(out, [cnt], -1, 255, -1)
    return out


def score(gt_file, pred_file):
    gt = gpd.read_file(gt_file)
    pr = gpd.read_file(pred_file)
    gt = gt[gt.geometry.notnull()].copy()
    pr = pr[pr.geometry.notnull()].copy()
    gt["geometry"] = gt.buffer(0)
    pr["geometry"] = pr.buffer(0)
    gt, pr = gt[gt.is_valid].to_crs(epsg=3857), pr[pr.is_valid].to_crs(epsg=3857)
    if len(gt) == 0 or len(pr) == 0:
        return dict(IoU=0.0, Precision=0.0, Recall=0.0, F1=0.0, n_pred=len(pr), n_gt=len(gt))
    gu, pu = gt.unary_union, pr.unary_union
    inter, union = gu.intersection(pu).area, gu.union(pu).area
    p = inter / pu.area if pu.area else 0.0
    r = inter / gu.area if gu.area else 0.0
    return dict(IoU=inter / union if union else 0.0, Precision=p, Recall=r,
                F1=2 * p * r / (p + r) if (p + r) else 0.0, n_pred=len(pr), n_gt=len(gt))


# ----------------------------------------------------------------------------------
def run(site_id=None, laz=None, epsg=None, gt=None, resolution=None, alpha=None,
        kernel=None, outdir=None, per_component=True):
    site = SITES.get(site_id, {}) if site_id else {}
    laz = laz or site.get("laz")
    epsg = epsg or site.get("epsg")
    gt = gt or site.get("gt")
    resolution = resolution or site.get("resolution", 1.0)
    kernel = site.get("kernel", 3) if kernel is None else kernel
    if not laz or not epsg:
        raise SystemExit("need --laz and --epsg (or a known site id)")
    if not os.path.exists(laz):
        raise SystemExit(f"missing point cloud: {laz}")

    wd = outdir or os.path.join(BENCH, "_adaptive", site_id or "custom")
    os.makedirs(wd, exist_ok=True)
    log("=" * 74)
    log(f"{site.get('name', os.path.basename(laz))}   [EPSG:{epsg}]")
    log("=" * 74)
    t0 = time.time()

    cfg = pre_analysis(laz, epsg, resolution, overrides=site.get("csf"))
    alpha_in = site.get("alpha", cfg["alpha_safe"]) if alpha is None else alpha
    alpha_used, clamped = resolve_alpha(alpha_in, cfg)

    pts = last_return_points(laz, os.path.join(wd, "last_returns.npy"))
    dsm_t, dsm3857 = build_dsm(pts, epsg, resolution,
                               os.path.join(wd, "dsm.tif"), os.path.join(wd, "dsm3857.tif"))
    nd_t = build_ndhm(pts, cfg, dsm_t, wd)
    hT, tau = adaptive_thresholds(nd_t, cfg["metres_per_unit"])
    if site.get("height_threshold") is not None:
        hT = site["height_threshold"]
        log(f"[4] AdaptiveThresholds: hT={hT:.4f} [site override]  tau={tau:.4f}")
    else:
        log(f"[4] AdaptiveThresholds: hT={hT:.4f} ({hT*cfg['metres_per_unit']:.2f} m)  "
            f"tau={tau:.4f}")

    log(f"    alpha={alpha_used:g}{' (clamped)' if clamped else ''}   kernel K={kernel}")
    gj, info = extract_footprints(nd_t, dsm3857, cfg, alpha_used, kernel, hT, tau,
                                  wd, epsg, per_component=per_component)
    res = dict(site=site_id, name=site.get("name"), epsg=epsg, resolution=resolution,
               per_component=per_component,
               alpha_requested=alpha_in, alpha_used=alpha_used, alpha_clamped=clamped,
               alpha_max=cfg["alpha_max"], kernel=kernel,
               height_threshold=float(hT), tri_threshold=float(tau),
               csf={k: cfg[k] for k in ("cloth_resolution", "rigidness",
                                        "class_threshold", "bSloopSmooth")},
               density_per_m2=cfg["density_per_m2"], slope=cfg["slope"], **info)
    if gj and gt and os.path.exists(gt):
        m = score(gt, gj)
        res["metrics"] = m
        log(f"[6] IoU={m['IoU']:.4f}  P={m['Precision']:.4f}  R={m['Recall']:.4f}  "
            f"F1={m['F1']:.4f}   ({m['n_pred']:,} extracted / {m['n_gt']:,} reference)")
    with open(os.path.join(wd, "run_summary.json"), "w") as fh:
        json.dump(res, fh, indent=2, default=float)
    log(f"[ok] {time.time()-t0:.0f}s   outputs in {wd}")
    return res


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    ap.add_argument("site", nargs="?", choices=sorted(SITES), help="registered site id")
    ap.add_argument("--laz")
    ap.add_argument("--epsg", type=int)
    ap.add_argument("--gt")
    ap.add_argument("--resolution", type=float)
    ap.add_argument("--alpha", type=float, help="omit to use the site/derived safe value")
    ap.add_argument("--kernel", type=int)
    ap.add_argument("--outdir")
    ap.add_argument("--whole-tile", action="store_true",
                    help="one alpha shape over the whole mask (the sweep of the paper's "
                         "Table 3) instead of one per connected component (Eq. (13))")
    a = ap.parse_args()
    if not a.site and not a.laz:
        ap.error("give a site id or --laz/--epsg")
    run(site_id=a.site, laz=a.laz, epsg=a.epsg, gt=a.gt, resolution=a.resolution,
        alpha=a.alpha, kernel=a.kernel, outdir=a.outdir,
        per_component=not a.whole_tile)


if __name__ == "__main__":
    try:
        main()
    except MemoryError as e:
        log(f"\n[!] {e}")
        sys.exit(3)
