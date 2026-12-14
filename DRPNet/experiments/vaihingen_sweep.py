# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
vaihingen_sweep.py
==================
The parameter sweep of the paper (7 values of alpha crossed with 5 opening kernels, the grid used
at the four other sites) on Vaihingen Areas 1 to 3, reusing the rasters that vaihingen_extract.py
wrote (DSM, ground model, height model, ruggedness; all thresholds derived from the data).

    python vaihingen_sweep.py --runner <sweet_benchmark_runner.py> --out ../results_vaihingen

Why: the setting fixed before the first run (alpha = 0.20, K = 3) joins buildings and the trees
that touch them into a few shapes covering 57 to 77 % of each area, which the size filter then
removes. The paper evaluates every site over this sweep, so Vaihingen is treated the same way.
One setting is chosen for all three areas, the one with the highest mean IoU over the areas (as
the setting of each other site was chosen over its tile); its outlines are written to
<out>/area<k>/extracted_buildings.geojson for the regularisation, and the whole sweep to
<out>/vaihingen_sweep.csv.
"""
import argparse
import json
import os

ALPHAS = (0.05, 0.1, 0.2, 0.4, 0.5, 0.7, 1.0)
KERNELS = (3, 5, 7, 9, 11)


def main():
    import vaihingen_extract as vx
    ap = argparse.ArgumentParser()
    ap.add_argument("--runner", required=True)
    ap.add_argument("--out", default="../results_vaihingen")
    a = ap.parse_args()
    R = vx.load_runner(a.runner)
    np, gpd, rasterio = R["np"], R["gpd"], R["rasterio"]
    import shapely
    import pandas as pd
    from shapely.geometry import Polygon
    rows, keep = [], {}
    for k in (1, 2, 3):
        d = os.path.join(a.out, "area%d" % k)
        rd = os.path.join(d, "rasters")
        border = gpd.read_file(os.path.join(d, "border.geojson")).geometry.iloc[0]
        ref = gpd.read_file(os.path.join(d, "reference_buildings.geojson"))
        refu = shapely.union_all(ref.geometry.values)
        thr = R["analyze_low_res_ndhm"](os.path.join(rd, "ndhm.tif"))
        with rasterio.open(os.path.join(rd, "dsm3857.tif")) as s:
            dem = s.read(1)
        for al in ALPHAS:
            for K in KERNELS:
                shape = R["extract_alpha_shape_footprints"](os.path.join(rd, "ndhm.tif"), al, thr["height_threshold"],
                                                            vx.EPSG, kernel_size=K)
                if shape is None:
                    rows.append(dict(area=k, alpha=al, kernel=K, iou=0.0, n=0))
                    continue
                g = gpd.GeoDataFrame(geometry=[shape], crs=vx.EPSG).to_crs(3857)
                tmp = os.path.join(rd, "sweep_alpha.tif")
                R["rasterize_geometry"](g, os.path.join(rd, "dsm3857.tif"), tmp)
                with rasterio.open(tmp) as s:
                    amask, prof = s.read(1), s.profile
                final = R["fast_filter_contours"](amask, dem, prof, height_threshold=thr["height_threshold"] * 0.8,
                                                 tri_threshold=thr["tri_threshold"], **vx.FILTER)
                prof.update(dtype="uint8", count=1)
                fm = os.path.join(rd, "sweep_mask.tif")
                with rasterio.open(fm, "w", **prof) as dst:
                    dst.write(final, 1)
                gj = os.path.join(rd, "sweep.geojson")
                if os.path.exists(gj):
                    os.remove(gj)
                R["Lasb"].building_footprints_to_geojson(fm, gj)
                ext = gpd.read_file(gj)
                ext = ext.to_crs(vx.EPSG) if len(ext) else ext
                if len(ext):
                    ext = ext[ext.geometry.notna() & ~ext.geometry.is_empty]
                    ext = ext[shapely.contains(border, ext.geometry.representative_point().values)].reset_index(drop=True)
                exu = shapely.union_all(ext.geometry.values) if len(ext) else Polygon()
                inter = exu.intersection(refu).area
                iou = inter / exu.union(refu).area
                rows.append(dict(area=k, alpha=al, kernel=K, iou=iou, precision=inter / max(exu.area, 1e-9),
                                 recall=inter / refu.area, n=len(ext)))
                keep[(k, al, K)] = ext
                print("area %d alpha %.2f K %2d: %3d outlines, IoU %.3f" % (k, al, K, len(ext), iou), flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(a.out, "vaihingen_sweep.csv"), index=False)
    m = df.groupby(["alpha", "kernel"]).iou.mean()
    al, K = m.idxmax()
    print("\nmean IoU over the three areas and the whole sweep: %.3f +- %.3f; best setting alpha %.2f, K %d (mean IoU %.3f)"
          % (df.iou.mean(), df.groupby(["alpha", "kernel"]).iou.mean().std(), al, K, m.max()))
    for k in (1, 2, 3):
        d = os.path.join(a.out, "area%d" % k)
        ext = keep[(k, al, K)]
        ext[["geometry"]].to_file(os.path.join(d, "extracted_buildings.geojson"), driver="GeoJSON")
        r = df[(df.area == k) & (df.alpha == al) & (df.kernel == K)].iloc[0]
        s = json.load(open(os.path.join(d, "summary.json")))
        s.update(alpha=al, kernel=int(K), n_extracted=int(r.n), iou=r.iou, precision=r.precision, recall=r.recall,
                 setting="best mean IoU over the three areas in the sweep",
                 sweep_mean_iou=float(df[df.area == k].iou.mean()), sweep_max_iou=float(df[df.area == k].iou.max()))
        json.dump(s, open(os.path.join(d, "summary.json"), "w"), indent=1)
        print("area %d: %d outlines, IoU %.3f, precision %.3f, recall %.3f (sweep mean %.3f, best of area %.3f)"
              % (k, r.n, r.iou, r.precision, r.recall, s["sweep_mean_iou"], s["sweep_max_iou"]))


if __name__ == "__main__":
    main()
