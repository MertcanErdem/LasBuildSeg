# Tutorial: from a LAZ file to regularised footprints and a flood-model mesh

**Authors:** Mertcan ERDEM, Berk ANBAROĞLU

This tutorial takes one USGS 3DEP tile through the whole chain of the paper:

1. extract building footprints with LasBuildSeg;
2. regularise them with DRP-Net;
3. mesh the flow domain around them, as a 2D flood model would.

It takes about ten minutes on a laptop. No GPU is needed.

## 1. Get a tile

The Hicks Dome tile `USGS_LPC_IL_HicksDome_FluorsparDistrict_2019_D19_2339_5650.laz` is in
the `TestLaz` folder of this repository, with its reference footprints. Its CRS is EPSG:6457
(US survey feet).

## 2. Extract footprints

**Option A: QGIS plugin.**

1. Copy `QGIS/las_build_seg` into your QGIS plugin folder and enable *LasBuildSeg* in the
   plugin manager. On first use the plugin offers to install its Python libraries.
2. Open *LasBuildSeg* and choose the LAZ file.
3. Leave the coordinate system on *from the point cloud* (the tile is in EPSG:6457) and the grid
   resolution on 1 (1 ft cells), and keep the **Mild**
   preset (α = 0.20, K = 3).
4. Run. The output folder receives `dsm.tif`, `dtm.tif`, `ndhm.tif` and
   `buildings_filtered.geojson` (EPSG:3857).

**Option B: Python.** Run `TestLaz/TestSingleLaz.py`, or the scene-adaptive script
`examples/activeparams_adaptiveparams.py`.

The ground-filter settings and the height and ruggedness thresholds are derived from the tile.
Only the grid size g, α and K are user choices.

## 3. Regularise with DRP-Net

**In the plugin:** tick *Regularise the footprints with DRP-Net* before running. The plugin then
also writes `buildings_drpnet.geojson`. The first time, it asks to install PyTorch (CPU
build, about 200 MB) and OpenCV into its own Python environment.

**In Python:**

```python
from LasBuildSeg.drpnet import regularize_footprints
regularize_footprints("buildings_filtered.geojson", "buildings_drpnet.geojson", grid=0.3048)
```

**On the command line:**

```bash
python -m LasBuildSeg.drpnet buildings_filtered.geojson buildings_drpnet.geojson --grid 0.3048
```

- `--grid` is the cell size of the height model **in metres**. One US survey foot is
  0.3048 m. The plugin converts the grid resolution for you.
- An outline whose regularised form would move the boundary by more than one cell on average
  keeps its extracted shape. It is flagged in the `drpnet_kept_raw` column.
- Use `--kappa 0.5` if area fidelity matters most, or `--kappa 2` for more regular outlines.

You can try this step without running the extraction:

```bash
python -m LasBuildSeg.drpnet DRPNet/example_data/hicksdome/extracted_buildings.geojson hicks_drpnet.geojson --grid 0.3048
```

Expected: 59 footprints, 3 of which keep their extracted outline.

## 4. Mesh the flow domain

`DRPNet/experiments/mesh_experiment.py` builds the mesh used in the paper:

1. Fill courtyards.
2. Merge footprints closer than one grid cell.
3. Snap vertices to a quarter cell.
4. Pass the domain minus the footprints to Triangle (minimum angle 25°, maximum element area
   10.8 m²).

To mesh your own result, adapt its `obstacles()` and `mesh()` functions. They take a
GeoDataFrame and a domain polygon in metres and return the element statistics. The mesh can
be passed to any unstructured shallow-water solver that accepts buildings as holes.

## 5. What to check

- **Merged buildings.** In the plugin, which draws one alpha shape per patch, buildings merge only
  where their cells touch in the height mask; a larger opening kernel K or a finer grid separates
  them. The library draws one alpha shape for all cells, so there neighbours also merge across gaps
  narrower than about 2/α (the diameter of the probing disk); a higher α separates them.
- **Tree crowns touching roofs.** These may survive ruggedness screening, which works per
  outline.
- **Nearly touching buildings after regularisation.** Merge them (step 4.2) before meshing,
  or the mesh will contain sliver elements.
- **Curved or oblique walls.** DRP-Net assumes right angles. Such buildings usually keep
  their extracted outline (`drpnet_kept_raw` = true).
