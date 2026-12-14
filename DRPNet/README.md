# DRP-Net: learned regularisation of LiDAR building footprints

**Authors:** Mertcan ERDEM, Berk ANBAROĞLU

DRP-Net (Dilated Residual Polygon Network) regularises building outlines traced from airborne
LiDAR rasters, for example by [LasBuildSeg](https://github.com/MertcanErdem/LasBuildSeg). It
turns staircase outlines into a few straight, perpendicular walls and limits how far the
boundary may move. This repository contains the regulariser, the trained weights, and the
scripts and results behind the regularisation experiments of the accompanying Computers &
Geosciences manuscript (Erdem and Anbaroğlu, submitted).

## Method in brief

1. **Network.** Each outline is resampled to 128 vertices. A 418-parameter residual 1-D CNN
   (two circular convolutions, dilation 4 then 1) predicts a correction for each vertex. It
   was trained only on OpenStreetMap footprints (Kuala Lumpur), perturbed with noise,
   rotation and scaling.
2. **Simplification.** Spikes are pruned and Douglas–Peucker simplification is applied
   (tolerance ε = 1 % of the perimeter, but at most one raster cell g).
3. **Alignment.** The outline is rotated to its dominant direction. Two estimates are
   tried: the mean edge direction and the minimum-area rectangle. Step 7 keeps the result
   that moved the boundary least; staircase edges pull the edge-based estimate towards
   the raster axes.
4. **Corner consolidation.** Chamfered corners left by smoothing are merged into single
   corners.
5. **Optimisation.** 150 Adam iterations on fidelity + orthogonality + axis-alignment +
   anti-collapse losses.
6. **Snapping.** Each axis is snapped so that vertices on one wall share a coordinate
   (walls closer than 15 % of the extent, but at most g, are merged).
7. **Fidelity safeguard.** If the boundary moved on average (area between outlines /
   perimeter) by more than κ = 1 raster cell, steps 2–6 are retried with finer tolerances.
   The test is applied to the polygon actually kept (the largest piece if the outline
   crosses itself).
   If no retry passes, the extracted outline is kept. No reference data are needed.
8. **Wall re-fit.** All walls are turned together (up to 5°) to the direction that fits the
   extracted outline best, each wall is moved along its normal to the mean of the outline points
   within 2g of it, corners are recomputed and vertices on straight walls removed; the result is
   kept only if it moved closer to the extracted outline.

The cap on the two tolerances and step 8 were chosen on data not used for testing (a held-out
GIS Cup tile in Illinois and two synthetic sets of held-out OpenStreetMap outlines) and then
evaluated once at the test sites; see `experiments/drpnet_variants.py`, `drpnet_refit.py` and
`results/tuning/README.md`.

## Results (four test sites; full table in `results/regularisation_summary.csv`)

| Site | Scene IoU raw → DRP-Net | C-IoU | Median vertices | Orientation error |
|---|---|---|---|---|
| Hicks Dome, USA | 0.841 → 0.840 | 0.76 | 65 → 6 | 7.8° → 0.6° |
| City of London, UK | 0.603 → 0.594 | 0.47 | 40 → 6 | 17.9° → 2.4° |
| Bussy-Saint-Georges, FR | 0.910 → 0.910 | 0.43 | 138 → 8 | 32.4° → 6.5°* |
| Purdue campus, USA | 0.650 → 0.650 | 0.53 | 30 → 6 | 1.2° → 2.0° |

\* At Bussy-Saint-Georges the 45 orientation errors fall into two groups (22 below 3°, 23 above
6°, among them the outlines kept by the safeguard); the median lies between them and is unstable.

Against EVO-build (Song and Han, 2026; re-implemented here, no code was released), medians
over matched polygons, DRP-Net vs EVO-build:

| Site | Scene IoU | PoLiS (m) | Orientation error | N-ratio |
|---|---|---|---|---|
| Hicks Dome | 0.840 vs 0.692 | 0.39 vs 0.94 | 0.6° vs 4.3° | 1.00 vs 0.58 |
| City of London* | – | 3.22 vs 3.54 | 2.5° vs 8.0° | 1.00 vs 1.00 |
| Bussy-Saint-Georges | 0.910 vs 0.906 | 1.57 vs 1.55 | 6.5° vs 4.6° | 1.00 vs 0.67 |
| Purdue campus | 0.650 vs 0.639 | 1.38 vs 1.54 | 2.0° vs 7.3° | 1.00 vs 0.75 |

\* random sample of 400 of 3934 polygons (`results/england/evo_sample.json`, seed 0), both
methods scored on the same polygons.

Two cautions about this comparison:

- **The decimation threshold.** EVO-build removes vertices while the energy change of a removal
  stays below 1.5 "relative to the normalized total energy"; the paper does not give the
  normalisation. The table uses the reading selected on the OSM proxy task (division by the
  perimeter), which reduces every Hicks Dome outline to four vertices.
  `experiments/evo_decimation_trace.py` scores other stopping rules from the recorded removal
  sequences: 147 at Hicks Dome, and 20 at Bussy-Saint-Georges (all polygons), Purdue campus and
  City of London (random samples of 100 polygons, `results/<site>/evo_trace/sample.json`;
  matched-building medians only). The tables are `results/<site>/evo_decimation_sensitivity.csv`.
  - At Hicks Dome the four readings tested at the threshold 1.5 keep 4, 6, 16 or 209 vertices
    per building (scene IoU 0.685 to 0.835); at the other sites the reading matters less (Bussy
    scene IoU 0.884 to 0.910).
  - Under every rule the median orientation error of EVO-build stays above DRP-Net's at Hicks
    Dome and on the Purdue and London samples: at least 2.2°, 4.9° and 6.0° against 0.6°, 1.8°
    and 4.5°. At Bussy it stays below DRP-Net's unstable median (at least 4.0° against 6.5°).
  - No rule that leaves a similar number of vertices (median N-ratio 0.8 to 1.25) gives
    EVO-build a better median building IoU or PoLiS than DRP-Net at any site.
  - When EVO-build keeps many vertices (median N-ratio of 2 or more) it stays close to the raw
    outline; its PoLiS is then lower than DRP-Net's on the London sample.
- **Run time.** Our Python implementation is much slower than DRP-Net. Song and Han report no
  run times, so this says nothing about an optimised implementation of their method.

## Install

```bash
pip install -r requirements.txt
```

## Regularise your footprints

DRP-Net is part of the LasBuildSeg library (`LasBuildSeg/drpnet.py` in the repository root)
and an optional last step of the QGIS plugin. From the repository root:

```bash
python -m LasBuildSeg.drpnet footprints.geojson footprints_regularised.geojson --grid 1.0
```

- The input can be any polygon file that GeoPandas reads, in any CRS. It is reprojected to
  the local UTM zone for the computation and written back in its own CRS.
- `--grid` is the cell size of the extraction **in metres**; it is estimated per outline if
  omitted.
- `--kappa` sets the safeguard limit κ (default 1; 0.5 keeps more area, 2 gives more regular
  outlines; 0 disables the safeguard).
- The output gains a column `drpnet_kept_raw`, true where the safeguard kept the extracted
  outline.

Try it on the example data:

```bash
python -m LasBuildSeg.drpnet DRPNet/example_data/hicksdome/extracted_buildings.geojson hicks_drpnet.geojson --grid 0.3048
```

This gives 59 footprints, 3 of which keep their extracted outline, as in the paper. A
walk-through from a LAZ file to a flood-model mesh is in [`docs/TUTORIAL.md`](docs/TUTORIAL.md).

`drpnet/osmregulirizeai.py` is the regulariser itself, the file used by the experiment
scripts. `LasBuildSeg/osmregulirizeai.py` and `QGIS/las_build_seg/drpnet_model/` hold
identical copies, so that the library and the plugin are self-contained.

## Reproduce the experiments

```bash
cd experiments
python train_drpnet.py --cache osm_data_cache.pkl --out ../results
python tune_regulariser_proxy.py export --cache osm_data_cache.pkl --out ../results
python tune_regulariser_proxy.py compare --out ../results --weights ../weights/drpnet_weights.pth --rules ../weights/drpnet_training.json
python run_regularization_benchmark.py --site hicksdome --grid 0.3048 --pred extracted_buildings.geojson --gt hicksdome_gt.geojson --weights ../weights/drpnet_weights.pth --rules ../weights/drpnet_training.json --out ../results
python make_reg_figures.py --results ../results --figs . --weights ../weights/drpnet_weights.pth --rules ../weights/drpnet_training.json
python make_parameter_sweep_figures.py                   # Table 3 and the two sweep figures
python mesh_experiment.py --results ../results --out ../results/mesh_experiment.csv
python network_ablation.py --results ../results --weights ../weights/drpnet_weights.pth --rules ../weights/drpnet_training.json
python flood_run_all.py --jobs 3                         # 24 runs: 4 sites x 3 footprint sets x 2 meshes
python flood_experiment.py compare --site hicksdome      # then france, purdue, england
python flood_experiment.py summary
python flood_experiment.py figure
```

For the benchmark, `--pred` and `--gt` are the files in `example_data/<site>/`
(`extracted_buildings.geojson` and `reference_buildings.geojson`).

**Data folders.** The regularisation experiments run from `example_data/` alone. The scripts that
also need the ALS tiles, the height rasters or the parameter-sweep outputs (`gis_style.py` and the
map figures, `song_regularity.py`,
`figure_options_v3.py`, and `examples/`) read their folder from the environment variable
`LBS_BENCHMARK` (default: `./benchmark`); the source data of the GIS Cup, Purdue and France tiles
are read from `LBS_GEOCUP` (default: `./geocupdata`). The ALS tiles are public (see *Data* below).

**Mesh and flood tests.** `mesh_experiment.py` and the `flood_*.py` scripts are additional experiments that the
manuscript does not report.

**Parameter sweep.** `results/parameter_sweep.csv` holds every run behind Table 3 of the manuscript
(35 of LasBuildSeg and 32 of the baseline per site) with its settings, IoU, precision, recall and
F1-score. `make_parameter_sweep_figures.py` prints the table, the confidence intervals and the tests,
and draws the two sweep figures; it needs no other data.

- `train_drpnet.py`: seeded training with a held-out validation set. It reads the 454 MB OSM
  cache, which is not included; NumPy ≥ 2 is required to unpickle it.
- `tune_regulariser_proxy.py`: the OSM-only proxy task used to choose settings without
  test data.
- `run_regularization_benchmark.py`: DRP-Net, seven of the eight reference regularisers (from
  `evaluate_regularization.py`) and ablations, scored by IoU, C-IoU, PoLiS, Hausdorff
  distance, orientation error and vertex count.
- `evo_build.py`: re-implementation of EVO-build (Song and Han, 2026) with the paper's
  settings for segmentation masks; `tune_evo_proxy.py` fixes the settings the paper leaves
  open on the OSM proxy task (`results/evo_proxy_tuning.json`); `run_evo_sites.py --site
  hicksdome --grid 0.3048 --config ../results/evo_proxy_tuning.json --workers 4` applies it to
  the benchmark polygons, with a resumable checkpoint and an optional random sample
  (`evo_sample.json` in the site folder). Each worker needs about 1.7 GB of memory.
- `evo_decimation_trace.py`: records the whole vertex-removal sequence of the EVO-build
  re-implementation for every polygon of a site (`trace`) and scores any stopping rule from it
  (`score`), to show how the result depends on the normalisation of the decimation threshold,
  which the paper leaves open. It reads `all_methods.gpkg` of the site and needs rasterio and
  scikit-image. `--sample N` records a random sample of a large site and `--rules reduced`
  scores the short list of 20 rules; the distance to the input boundary is computed in blocks,
  so a worker stays below about 0.5 GB.
- `mesh_experiment.py`: the footprints as holes in the triangular mesh of a flood model
  (Triangle, minimum angle 25°, maximum element area 10.8 m²): number of elements, smallest
  inscribed radius and blocked area for the reference, raw, Douglas-Peucker, bounding
  rectangle, edge collapse and DRP-Net outlines (`results/mesh_experiment.csv`).
  It reads `all_methods.gpkg` of each site, which `run_regularization_benchmark.py` writes;
  these files are not stored here because of their size.
- `network_ablation.py`: what the trained network adds. The complete method, safeguard
  included, is run with the trained weights and with the network replaced by the identity
  (the outline is only resampled to 128 vertices). Without the trained weights the typical
  outline keeps 8 to 10 vertices instead of 6 at three sites, and the building IoU is lower
  for 60 to 66 % of the buildings at three sites; at Bussy-Saint-Georges there is no
  difference, and the orientation error moves in both directions
  (`results/network_ablation.csv`, `results/network_ablation_paired.csv`). It reads
  `all_methods.gpkg` and `matches.csv` of each site.
- `flood_experiment.py`, `flood_run_all.py`, `flood_figure.py`: a storm simulated with ANUGA
  (shallow-water equations, finite volumes) at the four sites on the meshes of the reference,
  raw and DRP-Net footprints: uniform rain of 60 mm/h for 60 min, buildings as holes with
  reflective walls, open outer edge, Manning n = 0.03, no infiltration or drainage. The domain
  is the flow domain of the mesh experiment at Hicks Dome and, at the three larger sites, the
  420 m square that contains the most reference buildings. The terrain is gridded at 1 m from
  the laser returns that the data providers classified as ground (`prepare`, which needs the
  LAZ files of the sites and `laspy`); the resulting `results/<site>/flood/dtm.npz` are stored
  here, so `run` needs only them and `all_methods.gpkg` of the site. On two meshes of each
  footprint set, the DRP-Net outlines needed 44 to 58 % fewer element updates than the raw
  outlines at three sites and 10 % fewer at City of London; against the reference footprints
  they needed 1.1 to 2.0 times as many at Hicks Dome and Bussy-Saint-Georges and fewer at the
  other two sites, where the extraction leaves out buildings. Maximum depths with the DRP-Net
  and raw outlines differed by 0.003 to 0.008 m on average, against 0.002 to 0.007 m between
  two meshes of the same footprints (`results/flood_experiment.csv`).
  The two reference runs at City of London were repeated with the mesh vertices displaced by
  at most 1 mm, because 31 elements became invalid on the undisplaced mesh (explained in the
  header of the script; the first attempts are kept next to the results). Two earlier runs at
  Hicks Dome are kept in `results/hicksdome/flood_v1_open_boundary/` and
  `results/hicksdome/flood_v2_closed_csf_terrain/` and are not used: their terrain was the
  ground surface of the extraction workflow, which lies up to 1.5 m below the provider's
  ground returns along the wooded creek, and the closed outer edge of the second one turned
  that into a lake. Needs `anuga` (4.2), `triangle` and `psutil`.
- `run_buildingregulariser.py`, `score_arcgis.py`: the comparison with
  Building Regulariser 0.3.0 (`pip install buildingregulariser==0.3.0`), an open-source alternative
  to the ArcGIS tool "Regularize Building Footprint", run on the raw outlines of the four sites with
  the tolerance its documentation recommends (2.5 grid cells) and its defaults, plus four other
  settings (`results/buildingregulariser.csv`, `results/buildingregulariser_paired.csv`).
  `arcgis_regularize.py` runs the ArcGIS tool itself where ArcGIS Pro with 3D Analyst is installed;
  its output is scored with the same `score_arcgis.py`.
- `vaihingen_extract.py`, `vaihingen_sweep.py`, `vaihingen_building_points.py`, `vaihingen_score.py`:
  a comparison on Areas 1 to 3 of the ISPRS Vaihingen benchmark with the published values of
  Liu et al. (2025); the data must be obtained from ISPRS. Only the score
  tables are in `results/vaihingen/`; the polygons are not redistributed.
- Figures: `make_reg_figures.py` (DRP-Net and regularisation metrics), `make_gis_figures.py` (site, ruggedness,
  agreement and footprint maps), `make_parameter_sweep_figures.py` (parameter sweep), `make_fig1.py` and
  `make_fig1_regrow.py` (workflow), `make_alpha_figure.py` (alpha-shape scale), `figure_options_v2.py` and
  `figure_options_v3.py` (orientation error, ArcGIS settings, close-ups, training examples, point cloud, block model).
  They write the plots from the results; the manuscript itself is not part of this repository.
- `diagnose_sites.py`, `analyse_diagnosis.py`, `count_failure_modes.py`: per-building
  diagnosis of where DRP-Net loses accuracy (merged buildings, safeguard outcome,
  orientation, shrinkage), with worst-case plots.

Grid sizes used in the paper: Hicks Dome 0.3048 m, City of London 2.0 m,
Bussy-Saint-Georges 1.0 m, Purdue 0.9144 m.

`extraction/activeparams_adaptiveparams.py` is the LasBuildSeg extraction run with
scene-adaptive CSF, height and TRI thresholds. Set the input paths at the top of the file.

## Data

- **Weights:** `weights/drpnet_weights.pth`. Training metadata and loss curve:
  `weights/drpnet_training.json`.
- **Proxy polygons:** `results/proxy_osm_lonlat.json` holds the 300 OSM validation polygons
  used for the proxy task (© OpenStreetMap contributors, ODbL).
- **Benchmark inputs:** `example_data/<site>/` holds the extracted footprints
  (`extracted_buildings.geojson`, EPSG:3857) and the reference footprints
  (`reference_buildings.geojson`) of the four sites (`hicksdome`, `england`, `france`,
  `purdue`). The reference footprints come from the ACM SIGSPATIAL GIS Cup 2022 (Hicks
  Dome), Ordnance Survey OS OpenMap Local (City of London; contains OS data © Crown
  copyright and database right, Open Government Licence) and OpenStreetMap
  (Bussy-Saint-Georges and Purdue campus; © OpenStreetMap contributors, ODbL). At
  Bussy-Saint-Georges 24 of the 57 outlines were edited by hand: eleven were cut at the tile edge,
  eight adjusted slightly and five added; these have no OSM id in the original file.
- **LiDAR tiles** are not redistributed, except the Hicks Dome tile in `TestLaz/`:
  `USGS_LPC_IL_HicksDome_FluorsparDistrict_2019_D19_2339_5650` (USGS 3DEP),
  `TQ3580_P_12151_20201212_20201212` (Environment Agency, DEFRA Data Services Platform),
  `LHD_FXX_0679_6859_PTS_O_LAMB93_IGN69` (IGN LiDAR HD) and `LAS_Purdue.copc.laz`
  (Digital Forestry Lab).

## License

GNU General Public License v2.0, as for LasBuildSeg.
