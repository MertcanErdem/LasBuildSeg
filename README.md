# LasBuildSeg: Building Footprint Extraction from LiDAR

LasBuildSeg is a Python package and a QGIS plugin that extracts building footprints from airborne
LiDAR point clouds (LAS or LAZ). The extraction needs no training data and no GPU; the
ground-filter settings and the height and ruggedness thresholds are derived from the point cloud.
An optional last step, **DRP-Net**, turns the traced outlines into a few straight walls.

<img src="https://raw.githubusercontent.com/MertcanErdem/LasBuildSeg/main/docs/images/extraction_stages.png" alt="Height model, candidate outlines, footprints after the checks, and footprints regularised by DRP-Net" width="100%">

*Part of the example tile in `TestLaz/`, processed by the QGIS plugin with its default settings. The numbers count
the outlines of the whole tile.*

**Contents:** [Quick start](#quick-start) · [How it works](#how-it-works) · [DRP-Net](#drp-net-a-learned-building-regulariser) ·
[QGIS plugin](#qgis-plugin) · [Results](#results) · [Repository layout](#repository-layout) · [Data](#data) ·
[Requirements](#requirements) · [Full example](#full-example)

> ✅ **If you use this package for scientific research, please cite the paper**
> [Reproducible Extraction of Building Footprints from Airborne LiDAR Data](https://dl.acm.org/doi/10.1145/3589132.3625574).

## Quick start

**In QGIS:** install *LasBuildSeg* from the plugin manager, choose a LAS or LAZ file and an output folder, and click
*Run LasBuildSeg* ([details](#qgis-plugin)).

**In Python:**

```bash
pip install LasBuildSeg                  # extraction
pip install "LasBuildSeg[drpnet]"        # extraction and DRP-Net
```

Python 3.9, 3.10 or 3.11 is needed.

The [full example](#full-example) goes from a point cloud to scored footprints; the script
`TestLaz/TestSingleLaz.py` runs it on the tile in this repository.

## How it works

<img src="https://raw.githubusercontent.com/MertcanErdem/LasBuildSeg/main/docs/images/pipeline.png" alt="Workflow of LasBuildSeg from point cloud to regularised footprints" width="80%">

*Workflow with the functions of the library. The two boxes on the right derive the settings from the data.*

1. **Height model.** A surface model is made from the last returns and a terrain model from the ground points found by
   the cloth simulation filter (CSF). Their difference is the height above ground (nDHM).
2. **Candidate outlines.** Cells above the height threshold are cleaned by a morphological opening and smoothing, and an
   alpha shape is drawn around each patch.
3. **Checks.** Candidates that are too small, too narrow, too irregular or, like tree crowns, too rugged are removed.
   S1 is the result without the ruggedness (TRI) check, S2 the result with it.
4. **Regularisation (optional).** DRP-Net straightens the walls.

### How the settings adapt

<img src="https://raw.githubusercontent.com/MertcanErdem/LasBuildSeg/main/docs/images/adaptive_parameters.png" alt="Ground-filter settings derived from point density and terrain slope" width="100%">

*Ground-filter settings chosen from the point density and the terrain slope. CRS units are the length units of the
point cloud (metres or feet).*

The cloth stays coarse on purpose, also for dense point clouds: a cloth finer than a building would lie on the roof,
and the roof would be classified as ground. The other two thresholds come from a height model at a third of the resolution:

| Threshold | Rule |
|---|---|
| Height | 0.4 × mean height of the cells higher than 2.5, at least 2.0 (CRS units) |
| Ruggedness (TRI) | 0.75 × 85th percentile of the height gradient of those cells, at least 1.0 |

## DRP-Net, a learned building regulariser

Outlines traced from a height model record every oblique wall as a staircase. **DRP-Net**
(Dilated Residual Polygon Network), new in v0.3.0, is an optional last stage that turns them into a few
straight, mostly perpendicular walls:

- it is trained only on OpenStreetMap footprints from ten cities, so it needs no labelled LiDAR data;
- it has 418 parameters and runs on a CPU (about 0.2-0.5 s per building);
- a fidelity safeguard keeps each outline within one grid cell of the extracted boundary on
  average, and keeps the extracted outline where that is not possible.

```bash
python -m LasBuildSeg.drpnet buildings.geojson buildings_drpnet.geojson --grid 1.0
```

```python
from LasBuildSeg.drpnet import regularize_footprints
regularize_footprints("buildings.geojson", "buildings_drpnet.geojson", grid=1.0)
```

`--grid` is the cell size, in metres, of the height model the outlines were traced from.
Any polygon file that GeoPandas reads is accepted. The output keeps the input attributes
and adds `drpnet_kept_raw`. See [`DRPNet/docs/TUTORIAL.md`](DRPNet/docs/TUTORIAL.md) for a
walk-through from a LAZ file to regularised footprints.

## QGIS plugin

Open *Plugins > Manage and Install Plugins*, tick *Show also experimental plugins* under *Settings*, and install
*LasBuildSeg*. You can also copy the folder [`QGIS/las_build_seg`](QGIS/las_build_seg) into `python/plugins` of your QGIS
profile (*Settings > User Profiles > Open Active Profile Folder*). On first use the plugin installs its Python packages
into its own environment (*Plugins > LasBuildSeg > Install Dependencies*).

> **Update if you use an earlier version.** Plugin versions before 0.4.0 overwrite and delete the input
> point cloud when its extension is in capitals (`TILE.LAZ`, `TILE.LAS`).

<img src="https://raw.githubusercontent.com/MertcanErdem/LasBuildSeg/main/docs/images/qgis_plugin.png" alt="Window of the QGIS plugin" width="80%">

**Input:** one LAS or LAZ file. **Output folder:**

| File | Contents |
|---|---|
| `dsm.tif`, `dtm.tif`, `ndhm.tif` | surface, terrain and normalised height model, in the coordinates of the point cloud |
| `buildings_filtered.geojson` | footprints (EPSG:3857) with area, squareness, width, ruggedness and height spread |
| `buildings_drpnet.geojson` | footprints regularised by DRP-Net, if ticked; `drpnet_kept_raw` = 1 where the safeguard kept the extracted outline |
| with *Show intermediate steps*: | |
| `step1_mask_raw.tif`, `step2_mask_morph_open.tif` | cells above the height threshold, before and after opening and smoothing |
| `buildings_filtered_debug_candidates.geojson` | all candidates before the area, shape and ruggedness checks |
| `buildings_S1_contour.geojson` | S1: all checks except the ruggedness (TRI) check |
| `buildings_S2_tri_high.geojson` | S2 with a ruggedness threshold 1.5 times as high |

**Options:**

| Option | Default | Effect |
|---|---|---|
| Coordinate system (EPSG) | from the point cloud | type the code only if the file has none; without one the layers have no coordinate system and cannot be placed on the map |
| Grid resolution g | 1.0 CRS unit | cell size of the rasters; finer is slower and keeps more detail |
| Reuse DSM, DTM and nDHM | off | skips the rasters of an earlier run in the same output folder |
| Preset | Mild | sets α, K, footprint area, squareness and width; Conservative gives fewer false positives, Aggressive fewer missed buildings (the other way round before version 0.4.0) |
| Alpha-shape scale α | 0.20 | how closely each outline follows its cells: larger values keep corners, notches and courtyards, smaller values give smoother outlines; one alpha shape is drawn per patch, so α does not join separate buildings; must stay below √2/g, otherwise the plugin lowers it |
| Opening kernel K | 3 cells | removes patches narrower than K cells |
| Regularise the footprints with DRP-Net | off | straight, mostly perpendicular walls; asks to install PyTorch (CPU build) and OpenCV on first use |
| Safeguard limit κ | 1.0 cell | largest mean movement of an outline; 0 switches the safeguard off |
| Footprint area | 100 to 50 000 m² | measured in EPSG:3857, which enlarges areas away from the equator |
| Min. squareness | 0.30 | area divided by the area of the bounding box |
| Min. width | 3 m | removes thin slivers |
| TRI aggressiveness | × 1.00 | strictness of the ruggedness check; 2 halves the threshold (fewer false positives), 0.5 doubles it (fewer missed buildings) |
| Show intermediate steps | off | also writes and loads the intermediate results listed above |

The ground-filter settings and the height and ruggedness thresholds are derived from the point cloud.
Expected result for the tile in `TestLaz/` with the defaults: 54 buildings in about 80 s.

## Results

IoU between the extracted and the reference footprints at four test sites. LasBuildSeg was run with 35 settings per
site (seven values of α and five of K):

<img src="https://raw.githubusercontent.com/MertcanErdem/LasBuildSeg/main/docs/images/results_iou.png" alt="IoU of 35 parameter settings at each of four test sites" width="85%">

| Site | Mean IoU ± SD | Best IoU | Precision | Recall | F1 |
|---|---|---|---|---|---|
| Hicks Dome tile, USA | 0.756 ± 0.110 | 0.841 | 0.983 | 0.853 | 0.914 |
| City of London, UK | 0.518 ± 0.117 | 0.645 | 0.844 | 0.732 | 0.784 |
| Bussy-Saint-Georges, France | 0.884 ± 0.032 | 0.910 | 0.962 | 0.944 | 0.953 |
| Purdue campus, USA | 0.636 ± 0.041 | 0.671 | 0.845 | 0.765 | 0.803 |

Precision, recall and F1 belong to the setting with the best IoU. Every run is in
[`DRPNet/results/parameter_sweep.csv`](DRPNet/results/parameter_sweep.csv); the scores of DRP-Net are in
[`DRPNet/README.md`](DRPNet/README.md). The Hicks Dome tile is named after its USGS survey; it lies near Red Bud, Illinois.

## Repository layout

| Folder | Contents |
|---|---|
| `LasBuildSeg/` | The Python library: extraction (`LasBuildSeg.py`) and DRP-Net (`drpnet.py`, `osmregulirizeai.py`, `weights/`) |
| `QGIS/las_build_seg/` | The QGIS plugin, with DRP-Net in `drpnet_model/` |
| `TestLaz/` | Example tile (Hicks Dome), its reference footprints and a test script |
| `docs/images/` | Pictures of this page |
| `examples/` | Scene-adaptive extraction script and a plugin parity test |
| `DRPNet/` | Everything behind the experiments of the paper: scripts, results, example footprints of the four test sites, tutorial. Start with [`DRPNet/README.md`](DRPNet/README.md) |

## Data
This example includes a point cloud dataset provided by GISCUP 2022. If you don't have your own data to test, you can use this [dataset](https://sigspatial2022.sigspatial.org/giscup/download.html). The script also utilizes some functions from GISCUP 2022's [eval.py](https://sigspatial2022.sigspatial.org/giscup/submit.html).


| ID| EPSG Code | Point density(pts/m²) | Number of buildings | Min Area(m²) | Max Area(m²) |
|---------|---------|---------|---------|---------|---------|
| 0 | 6345| 5.69| 83| 6.61| 347.91 |
| 4 | 6434| 5.38 | 55 | 8.58 | 340.69|
| 6 | 6447| 3.88| 70| 4.61| 1259.51 |
| 7  | 6350| 5.52 |87 | 16.58 | 621.83|
| 8| 6344 | 4.09| 40|13.45 | 476.00 |
| 9 | 6455 | 6.67 | 89 | 2.83 | 1289.86 |
| 10| 6457 | 3.12 |78| 9.83| 403.00 |
| 11 | 6457 | 7.43 | 92 | 6.76 | 485.00 |
| 13| 6350 | 11.58| 105| 10.96 | 742.00 |
| 14| 6499| 3.88 | 30 | 7.03 | 442.57 |
| 15 | 6499 | 3.44 | 42| 9.46 | 1517.18 |
| 16 |6494| 6.57| 36 | 21.96| 302.01 |
| 17 | 6499| 4.41 | 52 | 17.43 | 473.43 |
| 18| 6495 | 4.54| 52| 12.12| 326.00 |
| 19 | 6495| 5.14 | 70 | 10.20 | 617.73 |

## Requirements

The install commands of the [quick start](#quick-start) install everything below, including the packages used
by the adaptive pipeline.

| Library  | Version |
| ------------- | ------------- |
| pyproj  | 3.5.0  |
| NumPy  | 1.23.5  |
| SciPy  | 1.10.1 |
| Rasterio  | 1.3.4  |
| OpenCV-python  | 4.7.0.72  |
| laspy  | 2.0.0  |
| lazrs  | 0.5.0 |
| PROJ  | 0.2.0 |
| Shapely  | >= 1.8.4 |
| GeoPandas  | >= 0.13.2 |
| cloth-simulation-filter (`CSF`)  | >= 1.1.0 |
| alphashape  | >= 1.3.1 |
| matplotlib  | >= 3.5.0 |

Optional, for DRP-Net (`pip install "LasBuildSeg[drpnet]"`): PyTorch >= 2.0 (the CPU build is
enough) and requests.

## Full example

In our `TestLaz` folder we use the .laz file with the ID of 11 which is located in the USA.

You should have GeoPandas installed. If your `PROJ_LIB` environment variable points to an older version of PROJ, unset it. You can override its location by setting `PROJ_LIB` to the directory containing `proj.db`; find the directory you are using with `pyproj.datadir.get_data_dir()` and then point `PROJ_LIB` at e.g. `C:\Users\<Yourusername>\anaconda3\lib\site-packages\pyproj\proj_dir\share\proj`. You can also fix it temporarily by adding `pyproj.datadir.set_data_dir(...)` in the script. If you don't want to do any of that, just run the script in a fresh environment.

1. Install the LasBuildSeg library as shown in the [quick start](#quick-start) (this pulls all dependencies).

2. Clone the `TestLaz` folder or copy the code below into your own script, with your `.laz` and ground-truth `.geojson` in the same folder.
```python
import os
import geopandas as gpd
import numpy as np
import rasterio
import LasBuildSeg as Lasb

# Define input parameters
input_laz = 'USGS_LPC_IL_HicksDome_FluorsparDistrict_2019_D19_2339_5650.laz'      # input point cloud
GroundTruth = "USGS_LPC_IL_HicksDome_FluorsparDistrict_2019_D19_2339_5650_gt_buildings.geojson"  # ground truth
epsg_code = 6457          # EPSG code of the input laz data
intermethod = 'nearest'   # Interpolation method ('cubic', 'nearest', or 'linear')

# Manual params (you can change these to see how they affect the building maps)
kernel_size = 3
output_number = 11
alpha = 0.4
min_size = 50
max_size = 5000000
squareness_threshold = 0.3
width_threshold = 3

output_base_dir = 'output'
os.makedirs(output_base_dir, exist_ok=True)


def calc_iou(gdf_groundtruth, gdf_predict):
    """Intersection-over-Union between two polygon GeoDataFrames."""
    intersect = gdf_groundtruth.dissolve().intersection(gdf_predict.dissolve()).area
    union = gdf_groundtruth.dissolve().union(gdf_predict.dissolve()).area
    return (intersect / union)[0]


def calc_metrics(groundtruth_file, predict_file):
    """Read GeoJSONs and compute IoU, robust to missing/empty predictions."""
    if not os.path.exists(predict_file) or os.path.getsize(predict_file) == 0:
        return 0.0
    gdf_groundtruth = gpd.read_file(groundtruth_file)
    try:
        gdf_predict = gpd.read_file(predict_file)
        if gdf_predict.empty:
            return 0.0
    except Exception:
        return 0.0
    assert gdf_predict.crs == 3857, 'All geometries must be in EPSG:3857.'
    assert gdf_groundtruth.crs == 3857, 'All geometries must be in EPSG:3857.'
    iou = calc_iou(gdf_groundtruth, gdf_predict)
    if len(gdf_groundtruth) < len(gdf_predict):
        iou = iou * (len(gdf_groundtruth) / len(gdf_predict))
    return iou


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
            gdf_height.to_file(geojson_path.replace('.geojson', '_with_height.geojson'), driver='GeoJSON')


# --- PHASE 1: adaptive CSF params from the raw cloud ---
csf_params = Lasb.laz_pre_analysis(input_laz)

# --- Base rasters (last-return DSM + CSF DTM, aligned) ---
Lasb.generate_dsm_last_returns(input_laz, epsg_code, intermethod)
Lasb.generate_dtm_with_csf_last_returns(input_laz, epsg_code, 'dsm.tif', csf_params, intermethod)
Lasb.align_rasters('dtm_csf.tif', 'dsm.tif', 'aligned_dtm.tif')
Lasb.generate_ndhm('aligned_dtm.tif', 'dsm.tif')   # -> ndhmtemp.tif (+ ndhm.tif)
Lasb.DSM_transform('dsm.tif')                       # -> dsm3857.tif

# --- PHASE 2: adaptive thresholds from the coarse nDHM ---
adaptive_params = Lasb.analyze_low_res_ndhm('ndhmtemp.tif')
tri_threshold = adaptive_params['tri_threshold']
alphashape_height_threshold = adaptive_params['height_threshold']
filter_height_threshold = adaptive_params['height_threshold'] * 0.8

# --- PHASE 3: alpha-shape footprints, then rasterize onto the 3857 grid ---
Lasb.extract_building_footprints_with_alphashape(
    'ndhmtemp.tif', alpha, alphashape_height_threshold, epsg_code, kernel_size)
Lasb.rasterize_geojson('alpha_shape_buildings.geojson', 'dsm3857.tif', 'alpha_shape_buildings.tif')

# Optional: re-open the rasterized mask
img_open, profile_open = Lasb.read_geotiff('alpha_shape_buildings.tif')
Lasb.write_geotiff('alpha_shape_buildings.tif', Lasb.morph_open(img_open, kernel_size), profile_open)

# --- Read mask + DEM ---
img, profile = Lasb.read_geotiff('alpha_shape_buildings.tif')
dem, _ = Lasb.read_geotiff('dsm3857.tif')
with rasterio.open('dsm3857.tif') as src:
    dem_data, dem_profile = src.read(1), src.profile
with rasterio.open('alpha_shape_buildings.tif') as src:
    alpha_shape_mask = src.read(1)

# --- FINAL FILTERING ---
# S1: contour filter without TRI
building_mask = Lasb.filter_contoursntri(alpha_shape_mask, profile, min_size, max_size,
                                         squareness_threshold, width_threshold, filter_height_threshold)
write_output('S1_Contour_' + str(output_number) + '.tif', building_mask, profile, 'S1_Contour', dem_data, dem_profile)

# S2: contour filter with adaptive TRI
building_mask_tri = Lasb.filter_contours(alpha_shape_mask, dem, profile, min_size, max_size,
                                         squareness_threshold, width_threshold, filter_height_threshold, tri_threshold)
write_output('S2_TRI_Refined_' + str(output_number) + '.tif', building_mask_tri, profile, 'S2_TRI_Refined', dem_data, dem_profile)

# --- EVALUATION ---
notri_IOU = calc_metrics(GroundTruth, os.path.join(output_base_dir, 'S1_Contour', 'S1_Contour_' + str(output_number) + '.geojson'))
tri_IOU = calc_metrics(GroundTruth, os.path.join(output_base_dir, 'S2_TRI_Refined', 'S2_TRI_Refined_' + str(output_number) + '.geojson'))

print("S1 Contour Detection IoU is ", round(notri_IOU, 2))
print("S2 Contour Detection with TRI IoU is ", round(tri_IOU, 2))
```

3. Run the `TestSingleLaz.py` script and read your results. The IoU is computed as the intersection over the union of the predicted and ground-truth footprints:

<img width="1035" height="647" alt="iou_explainer" src="https://github.com/user-attachments/assets/acd257e7-09c3-445f-a970-c0b958b2a014" />

## Authors

Mertcan ERDEM and Berk ANBAROĞLU

## Third-party code

The dependency installer of the QGIS plugin (`QGIS/las_build_seg/core/`) is adapted from the plugin
[AI Segmentation](https://github.com/TerraLabAI/QGIS_AI-Segmentation) by TerraLab (GNU General Public
License v2). Some files in `QGIS/las_build_seg/test/` and `help/` come from the QGIS Plugin Builder
template and name their own authors.
