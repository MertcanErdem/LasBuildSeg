# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""Baseline of Song and Jung (2024) (geocupdata/script2_slope.py, unmodified) at Hicks Dome, all 32
settings. UNIT='meter' runs it in the native US survey feet of the tile (1 ftUS cells, thresholds in
ftUS), as LasBuildSeg; these runs are the Hicks Dome baseline rows of results/parameter_sweep.csv
(results/hicksdome_baseline_native_ftUS.csv). UNIT='feet' converts to metres (1 m cells).
USAGE: python rerun_baseline_hicksdome.py meter   (LBS_GEOCUP, LBS_BENCHMARK: data folders)"""
import os, sys, itertools, json, warnings
warnings.filterwarnings("ignore")
G = os.environ.get("LBS_GEOCUP", "geocupdata"); sys.path.insert(0, G); sys.dont_write_bytecode = True
import geopandas as gpd, shapely, pandas as pd
import script2_slope as s2
HERE = os.path.dirname(os.path.abspath(__file__))
REF = os.path.join(HERE, "..", "example_data", "hicksdome", "reference_buildings.geojson")
TAB = pd.read_csv(os.path.join(HERE, "..", "results", "parameter_sweep.csv"))
TAB = TAB[(TAB.site == "Hicks Dome") & (TAB.method == "baseline")]
def U(f):
    g = gpd.read_file(f); g = g[g.geometry.notnull()].to_crs(3857); return shapely.union_all(shapely.buffer(g.geometry.values, 0))
ref = U(REF)
def iou(f):
    p = U(f); i = p.intersection(ref).area; return i / (p.area + ref.area - i)
unit = sys.argv[1]; wd = os.path.join(os.getcwd(), "baseline_hicksdome_" + unit); os.makedirs(wd, exist_ok=True); os.chdir(wd)
s2.LINPUT_LAZ = os.path.join(os.environ.get("LBS_BENCHMARK", "benchmark"), "raw_las",
                             "USGS_LPC_IL_HicksDome_FluorsparDistrict_2019_D19_2339_5650.laz")
s2.EPSG_CODE, s2.UNIT = 6457, unit
s2.DSM_TIF, s2.DTM_TIF, s2._LAST_CACHE = "DSM.tif", "DTM.tif", "DSM_LAST.npy"
combos = list(itertools.product([2, 0], [5, 7], [3, 5], [3, 4], [0.1, 0.3], [5]))
if len(sys.argv) > 2: combos = combos[:int(sys.argv[2])]
rows = []
for n, c in enumerate(combos):
    f = s2.run_pipeline(*c, run_id="r%02d" % n)
    t = TAB[(TAB.HT == c[0]) & (TAB.K1 == c[1]) & (TAB.K2 == c[2]) & (TAB.RT == c[3]) & (TAB.DT == c[4])].IoU.iloc[0]
    rows.append(dict(zip(("HT", "K1", "K2", "RT", "DT", "K3"), c), run="r%02d" % n, table_iou=t, rerun_iou=iou(f) if f else 0))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv("runs.csv", index=False)
