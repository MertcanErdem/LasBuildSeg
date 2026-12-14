# Authors: Mertcan ERDEM, Berk ANBAROĞLU
import geopandas as gpd
import LasBuildSeg as Lasb
import numpy as np
import matplotlib.pyplot as plt
import laspy
from rasterio.transform import from_origin
from scipy.interpolate import griddata
import rasterio
from rasterio.warp import calculate_default_transform, reproject, Resampling
import os
import alphashape
from shapely.geometry import Polygon, MultiPolygon, Point, MultiPoint
import rasterio.features
import CSF
import math
from scipy.ndimage import binary_opening  # <--- Added for morphological operations
import pyproj
# Define input parameters
# Example: the Hicks Dome tile distributed with LasBuildSeg (set your own paths)
input_laz = r"USGS_LPC_IL_HicksDome_FluorsparDistrict_2019_D19_2339_5650.laz"
GroundTruth = r"USGS_LPC_IL_HicksDome_FluorsparDistrict_2019_D19_2339_5650_gt_buildings.geojson"  # Path to Your Ground Truth
# epsg_code = 6457 # EPSG code of the input laz data
# epsg_code = 27700 # EPSG code of the input laz data
epsg_code = 6457 # EPSG code of the input laz data
intermethod = 'nearest'  # Interpolation method ('cubic', 'nearest', or 'linear')

# --- USER-DEFINED PARAMETERS ---
kernel_size = 3 # Used for the Pre-Alpha Morphological Open
output_number = 100000000
alpha = 0.4 # Higher means more detail
min_size = 50
max_size = 5000000
squareness_threshold = 0.3
width_threshold = 3
CloseKernel_size = 15 # Used for the S3 Morphological Close
def generate_dsm_last_returns(las_file_path: str, input_epsg: int, interpolation_method: str):
    """
    Generate a DSM from a LAS file using ONLY Last Returns.
    Voids (e.g. water bodies) are masked to NoData instead of being interpolated across.
    """
    from scipy.ndimage import maximum_filter

    print(f"[i] Generating DSM using Last Returns from: {las_file_path}")

    las_file = laspy.read(las_file_path)
    resolution = 1
    input_crs = pyproj.CRS.from_epsg(input_epsg)

    last_return_mask = las_file.return_number == las_file.number_of_returns
    x = np.array(las_file.x)[last_return_mask]
    y = np.array(las_file.y)[last_return_mask]
    z = np.array(las_file.z)[last_return_mask]

    print(f"    - Total Points: {len(las_file.x)}")
    print(f"    - Last Return Points Used: {len(x)}")

    if len(x) == 0:
        print("[!] Error: No last return points found.")
        return

    x_min = np.floor(x.min())
    x_max = np.ceil(x.max())
    y_min = np.floor(y.min())
    y_max = np.ceil(y.max())

    grid_x, grid_y = np.meshgrid(
        np.arange(x_min, x_max, resolution),
        np.arange(y_min, y_max, resolution)
    )

    # Fast nearest-neighbor interpolation
    dsm = griddata((x, y), z, (grid_x, grid_y), method=interpolation_method)

    # --- VOID MASKING: flag cells with no nearby LiDAR returns (water/shadows) ---
    cols = ((x - x_min) / resolution).astype(int)
    rows = ((y - y_min) / resolution).astype(int)
    valid = (rows >= 0) & (rows < grid_x.shape[0]) & (cols >= 0) & (cols < grid_x.shape[1])
    rows, cols = rows[valid], cols[valid]

    counts = np.zeros(grid_x.shape, dtype=np.int32)
    np.add.at(counts, (rows, cols), 1)

    # Tolerance dilation: a cell is "covered" if any neighbor within `size` has points.
    # Increase `size` if your point density is low; decrease for dense clouds.
    has_data = maximum_filter(counts > 0, size=3)

    nodata_value = -9999.0
    dsm = np.where(has_data, dsm, nodata_value)
    dsm = np.where(np.isnan(dsm), nodata_value, dsm).astype(np.float32)

    print(f"    - Void cells masked: {(~has_data).sum()} of {has_data.size}")

    with rasterio.open(
        "dsm.tif", 'w', driver='GTiff',
        height=dsm.shape[0], width=dsm.shape[1], count=1,
        dtype='float32', crs=input_crs, nodata=nodata_value,
        transform=rasterio.transform.Affine(resolution, 0, x_min, 0, resolution, y_min)
    ) as dst:
        dst.write(dsm, 1)

    print('[✓] Success in Creating Last-Return DSM (with void masking)')
# --- NEW: Morphological Operation Controls ---
APPLY_MORPH_OPEN_AFTER_ALPHA = True  # Set to False (Optimization: We are now doing this BEFORE the alpha shape)
APPLY_MORPH_CLOSE_S3 = False        # Set to True to run the S3 Morphological Close step
# ---------------------------------------------
def fxaa_like_smoothing(mask, blend_strength=0.8):
    """
    Apply a FXAA-style edge-preserving smoothing to a binary mask.
    blend_strength: 0-1, higher = more smoothing along edges
    """
    import cv2
    import numpy as np

    # Convert mask to float32
    img = mask.astype(np.float32)

    # Compute gradients (edges)
    grad_x = cv2.Sobel(img, cv2.CV_32F, 1, 0, ksize=3)
    grad_y = cv2.Sobel(img, cv2.CV_32F, 0, 1, ksize=3)
    edge_strength = np.sqrt(grad_x**2 + grad_y**2)

    # Normalize edge strength
    edge_strength = edge_strength / (edge_strength.max() + 1e-6)

    # Apply small Gaussian blur
    blurred = cv2.GaussianBlur(img, (3,3), 0)

    # Blend based on edge strength
    result = img * (1 - blend_strength * edge_strength) + blurred * (blend_strength * edge_strength)

    # Return binary mask (threshold back to 0/1)
    return (result > 0.5).astype(np.uint8)

# ----------------------------------------------------------------------
# --- NEW: PHASE 1 - Raw .laz Pre-Analysis ---
# ----------------------------------------------------------------------
def laz_pre_analysis(laz_path):
    """
    Scans the raw .laz file to determine key characteristics like
    point density and overall terrain topography.
    """
    print(f"[i] Phase 1: Analyzing raw .laz file: {laz_path}")
    
    las = laspy.read(laz_path)
    
    # 1. Calculate Point Density
    area = (las.header.maxs[0] - las.header.mins[0]) * (las.header.maxs[1] - las.header.mins[1])
    point_count = las.header.point_count
    point_density = point_count / area
    print(f"[✓] Point Density: {point_density:.2f} points/m²")

    # 2. Calculate Global Topography (Steepness)
    coords = np.vstack((las.x, las.y, np.ones(point_count))).T
    z = las.z
    plane_coeffs, _, _, _ = np.linalg.lstsq(coords, z, rcond=None)
    global_slope = math.sqrt(plane_coeffs[0]**2 + plane_coeffs[1]**2)
    print(f"[✓] Global Terrain Slope: {global_slope:.3f}")

    # --- Set CSF Parameters ---
#     # cloth_resolution (slightly coarse)
#     if point_density > 15:
#         cloth_res = 2
#     elif point_density > 5:
#         cloth_res = 3
#     else:
#         cloth_res = 4
    
#     # rigidness (balanced)
#     if global_slope > 0.3:
#         rigidness = 0.5
#     elif global_slope > 0.1:
#         rigidness = 1
#     else:
#         rigidness = 1

# # class_threshold (moderate)
#     class_thresh = 0.3
    # cloth_resolution:
    if point_density > 15:
        cloth_res = 0.5
    elif point_density > 5:
        cloth_res = 1.0
    else:
        cloth_res = 2.0
        
    # rigidness:
    if global_slope > 0.3: # Very steep
        rigidness = 1
    elif global_slope > 0.1: # Moderately steep
        rigidness = 2
    else: # Flat
        rigidness = 3
        
    # class_threshold:
    class_thresh = 0.1

    print(f"[i] CSF Params Set: Res={cloth_res}, Rigidness={rigidness}, Thresh={class_thresh}")

    return {
        'cloth_resolution': cloth_res,
        'rigidness': rigidness,
        'class_threshold': class_thresh,
    }

# ----------------------------------------------------------------------
# --- MODIFIED: `generate_dtm_with_csf` (Now accepts csf_params) ---
# ----------------------------------------------------------------------
def generate_dtm_with_csf_last_returns(input_laz, epsg_code, reference_dsm, csf_params, intermethod='nearest'):
    print("[i] Generating DTM with CSF (Using Last Returns input)...")
    
    with rasterio.open(reference_dsm) as src:
        transform = src.transform
        width = src.width
        height = src.height
        bounds = src.bounds
        crs = src.crs
    
    las = laspy.read(input_laz)
    
    # --- FILTER FOR LAST RETURNS BEFORE CSF ---
    mask = las.return_number == las.number_of_returns
    
    # --- FIX: Explicit numpy conversion here too ---
    x_filtered = np.array(las.x)[mask]
    y_filtered = np.array(las.y)[mask]
    z_filtered = np.array(las.z)[mask]
    
    coords = np.vstack((x_filtered, y_filtered, z_filtered)).T

    csf = CSF.CSF()
    csf.params.bSloopSmooth = True
    csf.params.cloth_resolution = csf_params['cloth_resolution']
    csf.params.rigidness = csf_params['rigidness']
    csf.params.class_threshold = csf_params['class_threshold']
    csf.setPointCloud(coords)

    ground_indices = CSF.VecInt()
    non_ground_indices = CSF.VecInt()
    csf.do_filtering(ground_indices, non_ground_indices)
    
    ground_points = coords[list(ground_indices)]

    x = np.linspace(bounds.left, bounds.right, width)
    y = np.linspace(bounds.bottom, bounds.top, height)
    xx, yy = np.meshgrid(x, y)

    dtm_grid = griddata(
        (ground_points[:, 0], ground_points[:, 1]),
        ground_points[:, 2],
        (xx, yy),
        method=intermethod
    )

    profile = {'driver': 'GTiff', 'dtype': dtm_grid.dtype, 'count': 1, 'width': width, 'height': height, 
               'transform': transform, 'crs': crs, 'nodata': -9999}

    with rasterio.open('dtm_csf.tif', 'w', **profile) as dst:
        dst.write(dtm_grid.astype(np.float32), 1)
    
    print("[✓] DTM Generated using Last Returns + CSF.")

# --- UNCHANGED `align_rasters` function ---
def align_rasters(src_path, target_path, output_path):
    with rasterio.open(src_path) as src:
        with rasterio.open(target_path) as target:
            transform, width, height = calculate_default_transform(
                src.crs, target.crs, target.width, target.height, *target.bounds
            )
            profile = src.profile
            profile.update(transform=transform, width=width, height=height)

            with rasterio.open(output_path, 'w', **profile) as dst:
                reproject(
                    source=rasterio.band(src, 1),
                    destination=rasterio.band(dst, 1),
                    src_transform=src.transform,
                    src_crs=src.crs,
                    dst_transform=transform,
                    dst_crs=target.crs,
                    resampling=Resampling.bilinear
                )

# --- UNCHANGED `analyze_low_res_ndhm` ---
def analyze_low_res_ndhm(ndhm_path, downscale_factor=3):
    """
    Analyzes a low-resolution version of the nDSM to find adaptive thresholds
    for average height and slope (roughness).
    """
    print(f"[i] Analyzing coarse-scale nDSM (downscale 1/{downscale_factor})...")
    
    with rasterio.open(ndhm_path) as src:
        # Calculate new shape
        new_height = src.height // downscale_factor
        new_width = src.width // downscale_factor
        
        # Read and resample data using 'average' to mimic a pyramid level
        low_res_data = src.read(
            out_shape=(src.count, new_height, new_width),
            resampling=Resampling.average
        )[0] # Get first band

        # 1. Calculate Average Height
        potential_buildings = low_res_data[low_res_data > 2.5]
        
        if potential_buildings.size > 0:
            avg_height = np.mean(potential_buildings)
        else:
            avg_height = 5.0 # Set a safe default if no buildings are found
            
        # 2. Calculate Average Slope (as a proxy for TRI)
        gy, gx = np.gradient(low_res_data)
        slope = np.sqrt(gx**2 + gy**2)
        
        potential_slopes = slope[low_res_data > 2.5]
        
        if potential_slopes.size > 0:
            avg_slope = np.percentile(potential_slopes, 85) 
        else:
            avg_slope = 1.0 # Safe default
            
        print(f"[✓] Coarse analysis complete: AvgHeight={avg_height:.2f}, AvgSlope={avg_slope:.2f}")
        
        # --- Define adaptive thresholds based on analysis ---
        
        adaptive_height_thresh = avg_height * 0.4
        adaptive_tri_thresh = avg_slope * 0.75
        
        # Ensure thresholds are within reasonable bounds
        if adaptive_height_thresh < 2.0:
            adaptive_height_thresh = 2.0 # Minimum 2m threshold
        if adaptive_tri_thresh < 1.0:
            adaptive_tri_thresh = 1.0 # Minimum 3.0 TRI
            
        return {
            'height_threshold': adaptive_height_thresh,
            'tri_threshold': adaptive_tri_thresh
        }

def extract_building_footprints_with_alphashape(raster_path, alpha, adaptive_height_threshold, epsg_code, kernel_size=0):
    with rasterio.open(raster_path) as src:
        ndhm = src.read(1)
        transform = src.transform

        print(f"[✓] Using adaptive height threshold: {adaptive_height_threshold:.2f}m")
        
        # 1. Create the initial boolean mask (The "Before" state)
        mask_raw = ndhm > adaptive_height_threshold
        mask = mask_raw.copy() # Make a copy to modify

        # --- NEW: Morphological Opening BEFORE Alpha Shape ---
        # --- NEW: Morphological Opening BEFORE Alpha Shape ---
        if kernel_size > 0:
            print(f"[i] Applying Pre-Alpha Morphological Opening (Kernel: {kernel_size})...")
        
            structure = np.ones((kernel_size, kernel_size)).astype(bool)
            mask_cleaned = binary_opening(mask_raw, structure=structure)
        
            # Update the main mask variable
            mask = mask_cleaned
        
            # --- FXAA-style smoothing ---
            mask = fxaa_like_smoothing(mask)
            print("[i] Applied FXAA-style edge smoothing to the mask")
        
            # --- VISUALIZATION: Plot Before vs After ---
            plt.figure(figsize=(15, 8))
            plt.subplot(1, 2, 1)
            plt.title("BEFORE: Raw Height Threshold\n(Notice small noise dots)", fontsize=10)
            plt.imshow(mask_raw, cmap='gray', interpolation='none')
            plt.axis('off')
        
            plt.subplot(1, 2, 2)
            plt.title(f"AFTER: Morph + FXAA Smoothing", fontsize=10)
            plt.imshow(mask, cmap='gray', interpolation='none')
            plt.axis('off')
            plt.tight_layout()
            plt.show()

            # -------------------------------------------
        
        else:
            print("[i] Kernel size is 0, skipping morphological open.")
        # -----------------------------------------------------

        rows, cols = np.where(mask)
        coords = np.array([transform * (col + 0.5, row + 0.5)
                           for row, col in zip(rows, cols)])

    if len(coords) < 4:
        print("Not enough points for alpha shape.")
        return

    # 2. Generate alpha shape polygon
    print(f"[i] Generating alpha shape with manual alpha: {alpha}")
    shape = alphashape.alphashape(coords, alpha)

    if shape is None or shape.is_empty:
        print("No polygon could be formed.")
        return
    plt.close() 

    # 4. Save to GeoJSON
    gdf = gpd.GeoDataFrame(geometry=[shape], crs=f"EPSG:{epsg_code}")
    geojson_path = r"alpha_shape_buildings.geojson"
    gdf.to_file(geojson_path, driver='GeoJSON')
    print(f"[✓] Alpha shape saved to {geojson_path}")


# ----------------------------------------------------------------------
# --- MAIN EXECUTION BLOCK ---
# ----------------------------------------------------------------------
print("--- STARTING HYBRID PIPELINE ---")

# --- PHASE 1 - Call LAZ analysis ---
csf_params = laz_pre_analysis(input_laz)

# --- Generate Base Rasters (Uncomment if needed) ---
print("Generating DSM...")
generate_dsm_last_returns(input_laz, epsg_code, intermethod)
print("Generating DTM with adaptive CSF (Last Return Input)...")
generate_dtm_with_csf_last_returns(input_laz, epsg_code, 'dsm.tif', csf_params, intermethod)
print("Aligning rasters...")
align_rasters('dtm_csf.tif', 'dsm.tif', 'aligned_dtm.tif')
Lasb.generate_ndhm('aligned_dtm.tif', 'dsm.tif')
Lasb.DSM_transform('dsm.tif')
print("--- Base Rasters Generated ---")


# --- Call the nDHM analysis ---
adaptive_params = analyze_low_res_ndhm('ndhmtemp.tif')

# Set the parameters to be used in the high-resolution steps
tri_threshold = adaptive_params['tri_threshold']
alphashape_height_threshold = adaptive_params['height_threshold']
filter_height_threshold = adaptive_params['height_threshold'] * 0.8 

print(f"\n[i] --- ADAPTIVE PARAMETERS SET ---")
print(f"[i] AlphaShape Height Threshold: {alphashape_height_threshold:.2f}m")
print(f"[i] Filter Height Threshold: {filter_height_threshold:.2f}m")
print(f"[i] TRI Threshold: {tri_threshold:.2f}")
print(f"[i] --- MANUAL PARAMETERS SET ---")
print(f"[i] Alpha: {alpha}")
print(f"[i] Squareness Threshold: {squareness_threshold}")
print(f"[i] Morph Open Kernel (Pre-Alpha): {kernel_size}")
print(f"[i] Morph Close Kernel: {CloseKernel_size}")
print(f"-------------------------------------\n")

# --- MODIFIED: Call extraction (Passes kernel_size) ---
extract_building_footprints_with_alphashape(
    raster_path='ndhmtemp.tif',
    alpha=alpha,
    adaptive_height_threshold=alphashape_height_threshold,
    epsg_code=epsg_code,
    kernel_size=kernel_size  # <--- Pass the kernel size here
)

def rasterize_geojson(geojson_file, reference_raster, output_tiff):
    """
    Rasterize a GeoJSON file using a reference raster's transform, resolution, and extent.
    The GeoJSON will be reprojected to EPSG:3857 before rasterization.
    """
    gdf = gpd.read_file(geojson_file)
    gdf = gdf.to_crs(epsg=3857)
    
    with rasterio.open(reference_raster) as src:
        profile = src.profile.copy()
        transform = src.transform
        out_shape = (src.height, src.width)
    
    shapes = ((geom, 1) for geom in gdf.geometry)
    
    rasterized = rasterio.features.rasterize(
        shapes=shapes,
        out_shape=out_shape,
        transform=transform,
        fill=0,
        dtype='uint8'
    )
    
    profile.update(dtype='uint8', count=1)
    with rasterio.open(output_tiff, 'w', **profile) as dst:
        dst.write(rasterized, 1)
    
    print("Rasterized GeoJSON saved to:", output_tiff)

# --- Rasterize GeoJSON ---
rasterize_geojson('alpha_shape_buildings.geojson', 'dsm3857.tif', 'alpha_shape_buildings.tif')

# --- Apply Morphological Opening (POST-Process - Optional) ---
# Note: Since we did opening BEFORE alpha shape, this step might be redundant.
if APPLY_MORPH_OPEN_AFTER_ALPHA:
    print(f"[i] Applying Morphological Opening (Post-Alpha) with kernel size: {kernel_size}")
    img_open, profile_open = Lasb.read_geotiff('alpha_shape_buildings.tif')
    img_opened = Lasb.morph_open(img_open, kernel_size)
    Lasb.write_geotiff('alpha_shape_buildings.tif', img_opened, profile_open)
    print("[✓] Post-Alpha Morphological Opening complete. File overwritten.")
else:
    print("[i] Skipping Post-Alpha Morphological Opening (Pre-Alpha opening was likely used).")

# ----------------------------------------------------------------------
# --- Continue with the rest of the pipeline ---
with rasterio.open('dsm3857.tif') as src:
    dem_data = src.read(1)
    dem_profile = src.profile
    dem_transform = src.transform

# --- Helper Functions ---
def calc_iou(gdf_groundtruth, gdf_predict):
    intersect = gdf_groundtruth.dissolve().intersection(gdf_predict.dissolve()).area
    union = gdf_groundtruth.dissolve().union(gdf_predict.dissolve()).area
    iou = intersect / union
    return iou[0]

def calc_metrics(groundtruth_file, predict_file):
    if not os.path.exists(predict_file) or os.path.getsize(predict_file) == 0:
        print(f"Warning: Prediction file {predict_file} is missing or empty. IoU set to 0.")
        return 0.0
    gdf_groundtruth = gpd.read_file(groundtruth_file)
    try:
        gdf_predict = gpd.read_file(predict_file)
        if gdf_predict.empty:
            print(f"Warning: Prediction file {predict_file} is empty. IoU set to 0.")
            return 0.0
    except Exception as e:
        print(f"Error reading {predict_file}: {e}. IoU set to 0.")
        return 0.0
    assert gdf_predict.crs == 3857, 'All geometries must be in EPSG:3857.'
    assert gdf_groundtruth.crs == 3857, 'All geometries must be in EPSG:3857.'
    assert "geometry" in gdf_predict.columns, 'Missing geometry column.'
    assert "geometry" in gdf_groundtruth.columns, 'Missing geometry column.'
    iou = calc_iou(gdf_groundtruth, gdf_predict)
    if len(gdf_groundtruth) < len(gdf_predict):
        iou = iou * (len(gdf_groundtruth) / len(gdf_predict))
    return iou

def calculate_average_height(geojson_path, dsm_data, dsm_profile):
    try:
        gdf = gpd.read_file(geojson_path)
        if gdf.empty:
            print(f"Warning: {geojson_path} is empty. No heights to calculate.")
            return gdf
    except Exception as e:
        print(f"Error reading {geojson_path} for height calculation: {e}")
        return gpd.GeoDataFrame()
    if gdf.crs != dsm_profile['crs']:
        gdf = gdf.to_crs(dsm_profile['crs'])
    nodata_value = dsm_profile.get('nodata', None)
    avg_heights = []
    for geom in gdf.geometry:
        mask = rasterio.features.geometry_mask(
            [geom], out_shape=(dsm_profile['height'], dsm_profile['width']),
            transform=dsm_profile['transform'], invert=True, all_touched=True
        )
        heights = dsm_data[mask]
        if nodata_value is not None:
            heights = heights[heights != nodata_value]
        valid_heights = heights[heights > 0]
        avg_height = np.mean(valid_heights) if valid_heights.size > 0 else 0.0
        avg_heights.append(avg_height)
    gdf['avg_height'] = avg_heights
    return gdf

def write_output(filename, data, profile, folder_name):
    output_folder = os.path.join(output_base_dir, folder_name)
    os.makedirs(output_folder, exist_ok=True)
    file_path = os.path.join(output_folder, filename)
    Lasb.write_geotiff(file_path, data, profile)
    geojson_path = file_path.replace('.tif', '.geojson')
    Lasb.building_footprints_to_geojson(file_path, geojson_path)
    if os.path.exists(geojson_path) and os.path.getsize(geojson_path) > 0:
        gdf_height = calculate_average_height(geojson_path, dem_data, dem_profile)
        if not gdf_height.empty:
            height_geojson_path = geojson_path.replace('.geojson', '_with_height.geojson')
            gdf_height.to_file(height_geojson_path, driver='GeoJSON')

def read_raster(file_path):
    with rasterio.open(file_path) as src:
        return src.read(1)

# --- Read necessary rasters ---
img, profile = Lasb.read_geotiff("alpha_shape_buildings.tif") 
dem, _ = Lasb.read_geotiff('dsm3857.tif')
output_base_dir = 'output'       
os.makedirs(output_base_dir, exist_ok=True)
alpha_shape_mask = read_raster('alpha_shape_buildings.tif') 

# --- FINAL FILTERING ---
print("[i] Running final filtering steps...")

# S1: Filter using adaptive height and manual squareness_threshold
building_mask = Lasb.filter_contoursntri(alpha_shape_mask, profile, min_size, max_size, squareness_threshold, width_threshold, filter_height_threshold)
write_output('S1_Contour_' + str(output_number) + '.tif', building_mask, profile, 'S1_Contour')

# S2: Filter using adaptive TRI/height and manual squareness_threshold
building_mask_with_tri = Lasb.filter_contours(alpha_shape_mask, dem, profile, min_size, max_size, squareness_threshold, width_threshold, filter_height_threshold, tri_threshold)
write_output('S2_TRI_Refined_' + str(output_number) + '.tif', building_mask_with_tri, profile, 'S2_TRI_Refined')

# S2 High TRI:
tri_threshold_high = tri_threshold * 1.5
print(f"[i] Using high TRI threshold: {tri_threshold_high:.2f}")
building_mask_with_tri_high = Lasb.filter_contours(alpha_shape_mask, dem, profile, min_size, max_size, squareness_threshold, width_threshold, filter_height_threshold, tri_threshold_high)
write_output('S2_TRI_High_Refined_' + str(output_number) + '.tif', building_mask_with_tri_high, profile, 'S2_TRI_High_Refined')

# --- S3: Morphological Close (Optional) ---
if APPLY_MORPH_CLOSE_S3:
    print("[i] Running S3: Morphological Close...")
    building_mask_closed = Lasb.close(building_mask_with_tri, CloseKernel_size)
    write_output('S3_MorphClose_' + str(output_number) + '.tif', building_mask_closed, profile, 'S3_MorphClose')
else:
    print("[i] Skipping S3: Morphological Close step.")


# --- EVALUATION ---
print("[i] Calculating final scores...")
notri_IOU = calc_metrics(GroundTruth, os.path.join(output_base_dir, 'S1_Contour', 'S1_Contour_' + str(output_number) + '.geojson'))
tri_IOU = calc_metrics(GroundTruth, os.path.join(output_base_dir, 'S2_TRI_Refined', 'S2_TRI_Refined_' + str(output_number) + '.geojson'))
high_tri_IOU = calc_metrics(GroundTruth, os.path.join(output_base_dir, 'S2_TRI_High_Refined', 'S2_TRI_High_Refined_' + str(output_number) + '.geojson'))

final_IOU = 0.0 
if APPLY_MORPH_CLOSE_S3:
    final_IOU_path = os.path.join(output_base_dir, 'S3_MorphClose', 'S3_MorphClose_' + str(output_number) + '.geojson')
    if os.path.exists(final_IOU_path):
        final_IOU = calc_metrics(GroundTruth, final_IOU_path)
    else:
        print("[i] S3 GeoJSON file not found, skipping its IoU calculation.")
else:
    print("[i] S3 was skipped, no IoU to calculate.")

# Print out IoU scores
print("\n--- FINAL RESULTS ---")
print(f"[i] Adaptive Params Used: Height={filter_height_threshold:.2f}m, TRI={tri_threshold:.2f}")
print(f"[i] Manual Params Used: Alpha={alpha}, Squareness={squareness_threshold}")
print(f"[i] Morph Open Ran (Pre-Alpha): {kernel_size > 0}, Morph Close Ran: {APPLY_MORPH_CLOSE_S3}")
print("S1 Contour Detection IoU is", round(notri_IOU, 2))
print("S2 Contour Detection with TRI IoU is", round(tri_IOU, 2))
print("S2 Contour Detection with High TRI IoU is", round(high_tri_IOU, 2))

if APPLY_MORPH_CLOSE_S3:
    print("S3 Morphological Close IoU is", round(final_IOU, 2))
else:
    print("S3 Morphological Close IoU is [SKIPPED]")