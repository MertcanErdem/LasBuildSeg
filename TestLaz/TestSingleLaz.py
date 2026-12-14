"""
TestSingleLaz.py — reproduction of the distributed-tile result (paper Section 4.4)
on the USGS 3DEP Hicks Dome tile shipped with this repository.

Changes from the previous revision, all of which are needed for the printed numbers to
be reproducible by a third party:

  1. GRID RESOLUTION IS NOW EXPLICIT.  `generate_dsm_last_returns` defaults to
     resolution=1, and this tile is in EPSG:6457 (US survey FEET), so the grid is 1 ftUS
     = 0.305 m. It was previously implicit, which made the run impossible to reproduce
     without reading the library source. It is also required by item 2.

  2. alpha IS VALIDATED AGAINST THE GRID.  alpha has units of 1/length. On a grid of
     spacing g the smallest Delaunay triangles have circumradius g/sqrt(2), and a
     triangle survives only while its circumradius < 1/alpha, so EVERY triangle is
     discarded once alpha >= sqrt(2)/g and the run writes an empty layer while appearing
     to succeed. `Lasb.admissible_alpha` reports the limit and falls back to a safe
     value. At g = 1 the limit is 1.414, so the alpha = 0.4 used here is comfortable;
     on a 3-unit grid the limit would be 0.471.

  3. THE SCORE IS NOW THE IoU THE PAPER DEFINES.  The previous `calc_metrics` multiplied
     IoU by len(ground_truth)/len(prediction) whenever the prediction had more polygons.
     That is not Equation 12 and it silently penalises a correct-but-fragmented result.
     Precision, recall and F1 (Equations 13-15) are now reported as well, so every
     number quoted in Section 4.4 can be checked from one run.
"""

import os

import geopandas as gpd
import rasterio

import LasBuildSeg as Lasb

# ---------------------------------------------------------------- INPUT
input_laz = 'USGS_LPC_IL_HicksDome_FluorsparDistrict_2019_D19_2339_5650.laz'
GroundTruth = 'USGS_LPC_IL_HicksDome_FluorsparDistrict_2019_D19_2339_5650_gt_buildings.geojson'
epsg_code = 6457                 # NAD83(2011) / Illinois East (ftUS)
intermethod = 'nearest'

# ---------------------------------------------------------------- USER PARAMETERS
# The two controls the workflow exposes; everything else is derived from the scene.
resolution = 1                   # grid spacing, in the cloud's CRS units (ftUS here)
alpha = 0.4
kernel_size = 3

# Gate limits
min_size = 50
max_size = 5000000
squareness_threshold = 0.3
width_threshold = 3
CloseKernel_size = 15
output_number = 11

APPLY_MORPH_OPEN_AFTER_ALPHA = True
APPLY_MORPH_CLOSE_S3 = False

output_base_dir = 'output'
os.makedirs(output_base_dir, exist_ok=True)


# ---------------------------------------------------------------- METRICS
def calc_metrics(groundtruth_file, predict_file):
    """
    IoU, precision, recall and F1 exactly as defined in Equations 12-15: areal measures
    over the union of each polygon set, with no polygon-count weighting.
    """
    empty = {'IoU': 0.0, 'Precision': 0.0, 'Recall': 0.0, 'F1': 0.0,
             'n_pred': 0, 'n_gt': 0}
    if not os.path.exists(predict_file) or os.path.getsize(predict_file) == 0:
        print(f"Warning: {predict_file} missing or empty; scores set to 0.")
        return empty
    try:
        pred = gpd.read_file(predict_file)
    except Exception as e:
        print(f"Error reading {predict_file}: {e}; scores set to 0.")
        return empty
    gt = gpd.read_file(groundtruth_file)
    if pred.empty or gt.empty:
        print(f"Warning: {predict_file} has no geometries; scores set to 0.")
        return empty

    # Repair self-intersections, then compare in one common projected CRS.
    gt = gt[gt.geometry.notnull()].copy()
    pred = pred[pred.geometry.notnull()].copy()
    gt['geometry'] = gt.buffer(0)
    pred['geometry'] = pred.buffer(0)
    gt = gt[gt.is_valid].to_crs(epsg=3857)
    pred = pred[pred.is_valid].to_crs(epsg=3857)
    if gt.empty or pred.empty:
        return empty

    a = pred.unary_union          # A: extracted
    b = gt.unary_union            # B: reference
    inter = a.intersection(b).area
    union = a.union(b).area
    precision = inter / a.area if a.area else 0.0      # Eq. 13
    recall = inter / b.area if b.area else 0.0         # Eq. 14
    return {
        'IoU': inter / union if union else 0.0,        # Eq. 12
        'Precision': precision,
        'Recall': recall,
        'F1': (2 * precision * recall / (precision + recall)
               if (precision + recall) else 0.0),      # Eq. 15
        'n_pred': len(pred),
        'n_gt': len(gt),
    }


def read_raster(file_path):
    with rasterio.open(file_path) as src:
        return src.read(1)


def write_output(filename, data, profile, folder_name, dem_data, dem_profile):
    output_folder = os.path.join(output_base_dir, folder_name)
    os.makedirs(output_folder, exist_ok=True)
    file_path = os.path.join(output_folder, filename)

    Lasb.write_geotiff(file_path, data, profile)
    geojson_path = file_path.replace('.tif', '.geojson')
    Lasb.building_footprints_to_geojson(file_path, geojson_path)

    if os.path.exists(geojson_path) and os.path.getsize(geojson_path) > 0:
        gdf_height = Lasb.calculate_average_height(geojson_path, dem_data, dem_profile)
        if not gdf_height.empty:
            gdf_height.to_file(geojson_path.replace('.geojson', '_with_height.geojson'),
                               driver='GeoJSON')


# ---------------------------------------------------------------- PIPELINE
print("--- STARTING ADAPTIVE PIPELINE ---")

# alpha is only meaningful relative to the grid — check before spending any time.
alpha, alpha_max, alpha_clamped = Lasb.admissible_alpha(alpha, resolution)
print(f"[i] Grid {resolution} CRS-unit(s); admissible alpha < {alpha_max:.3f}; "
      f"using alpha={alpha}" + ("  (CLAMPED)" if alpha_clamped else ""))

csf_params = Lasb.laz_pre_analysis(input_laz)

print("Generating last-return DSM...")
Lasb.generate_dsm_last_returns(input_laz, epsg_code, intermethod, resolution=resolution)

print("Generating DTM with adaptive CSF (last-return input)...")
Lasb.generate_dtm_with_csf_last_returns(input_laz, epsg_code, 'dsm.tif',
                                        csf_params, intermethod)

print("Aligning DTM to DSM grid...")
Lasb.align_rasters('dtm_csf.tif', 'dsm.tif', 'aligned_dtm.tif')

Lasb.generate_ndhm('aligned_dtm.tif', 'dsm.tif')
Lasb.DSM_transform('dsm.tif')
print("--- Base rasters generated ---")

adaptive_params = Lasb.analyze_low_res_ndhm('ndhmtemp.tif')
tri_threshold = adaptive_params['tri_threshold']
alphashape_height_threshold = adaptive_params['height_threshold']
filter_height_threshold = alphashape_height_threshold * 0.8

print("\n[i] --- ADAPTIVE PARAMETERS (derived from the scene) ---")
print(f"[i] CSF cloth={csf_params['cloth_resolution']}, "
      f"rigidness={csf_params['rigidness']}, "
      f"class_threshold={csf_params['class_threshold']}")
print(f"[i] AlphaShape height threshold: {alphashape_height_threshold:.2f}")
print(f"[i] Filter height threshold:     {filter_height_threshold:.2f}")
print(f"[i] TRI threshold:               {tri_threshold:.2f}")
print("[i] --- USER PARAMETERS ---")
print(f"[i] resolution={resolution}, alpha={alpha}, kernel={kernel_size}, "
      f"squareness={squareness_threshold}")
print("-------------------------------------\n")

Lasb.extract_building_footprints_with_alphashape(
    raster_path='ndhmtemp.tif',
    alpha=alpha,
    adaptive_height_threshold=alphashape_height_threshold,
    epsg_code=epsg_code,
    kernel_size=kernel_size,
    output_path='alpha_shape_buildings.geojson',
    show_plot=False
)

Lasb.rasterize_geojson('alpha_shape_buildings.geojson', 'dsm3857.tif',
                       'alpha_shape_buildings.tif')

if APPLY_MORPH_OPEN_AFTER_ALPHA:
    print(f"[i] Applying post-alpha morphological opening (kernel {kernel_size})...")
    img_open, profile_open = Lasb.read_geotiff('alpha_shape_buildings.tif')
    Lasb.write_geotiff('alpha_shape_buildings.tif',
                       Lasb.morph_open(img_open, kernel_size), profile_open)

img, profile = Lasb.read_geotiff('alpha_shape_buildings.tif')
dem, _ = Lasb.read_geotiff('dsm3857.tif')
with rasterio.open('dsm3857.tif') as src:
    dem_data = src.read(1)
    dem_profile = src.profile
alpha_shape_mask = read_raster('alpha_shape_buildings.tif')

print("[i] Running final filtering steps...")

building_mask = Lasb.filter_contoursntri(
    alpha_shape_mask, profile, min_size, max_size,
    squareness_threshold, width_threshold, filter_height_threshold)
write_output(f'S1_Contour_{output_number}.tif', building_mask, profile,
             'S1_Contour', dem_data, dem_profile)

building_mask_with_tri = Lasb.filter_contours(
    alpha_shape_mask, dem, profile, min_size, max_size,
    squareness_threshold, width_threshold, filter_height_threshold, tri_threshold)
write_output(f'S2_TRI_Refined_{output_number}.tif', building_mask_with_tri, profile,
             'S2_TRI_Refined', dem_data, dem_profile)

tri_threshold_high = tri_threshold * 1.5
print(f"[i] Using high TRI threshold: {tri_threshold_high:.2f}")
building_mask_with_tri_high = Lasb.filter_contours(
    alpha_shape_mask, dem, profile, min_size, max_size,
    squareness_threshold, width_threshold, filter_height_threshold, tri_threshold_high)
write_output(f'S2_TRI_High_Refined_{output_number}.tif', building_mask_with_tri_high,
             profile, 'S2_TRI_High_Refined', dem_data, dem_profile)

if APPLY_MORPH_CLOSE_S3:
    print("[i] Running S3: Morphological Close...")
    write_output(f'S3_MorphClose_{output_number}.tif',
                 Lasb.close(building_mask_with_tri, CloseKernel_size), profile,
                 'S3_MorphClose', dem_data, dem_profile)
else:
    print("[i] Skipping S3: Morphological Close step.")

# ---------------------------------------------------------------- SCORES
print("[i] Calculating final scores...")
stages = [('S1 contour (no TRI)', 'S1_Contour'),
          ('S2 TRI refined', 'S2_TRI_Refined'),
          ('S2 high-TRI refined', 'S2_TRI_High_Refined')]
if APPLY_MORPH_CLOSE_S3:
    stages.append(('S3 morphological close', 'S3_MorphClose'))

print("\n--- FINAL RESULTS ---")
print(f"[i] Derived: height={filter_height_threshold:.2f}, TRI={tri_threshold:.2f}, "
      f"CSF cloth={csf_params['cloth_resolution']}")
print(f"[i] User:    resolution={resolution}, alpha={alpha}, kernel={kernel_size}, "
      f"squareness={squareness_threshold}\n")
print(f"{'stage':24s}{'IoU':>9}{'Prec':>9}{'Recall':>9}{'F1':>9}{'polys':>8}")
for label, folder in stages:
    m = calc_metrics(GroundTruth,
                     os.path.join(output_base_dir, folder,
                                  f'{folder}_{output_number}.geojson'))
    print(f"{label:24s}{m['IoU']:9.4f}{m['Precision']:9.4f}{m['Recall']:9.4f}"
          f"{m['F1']:9.4f}{m['n_pred']:8d}")
print(f"\nReference footprints: {calc_metrics(GroundTruth, GroundTruth)['n_gt']}")
