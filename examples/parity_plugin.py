# Authors: Mertcan ERDEM, Berk ANBAROĞLU
"""
Plugin side of the parity check. Runs under the OSGeo4W / QGIS Python so that `osgeo`
is the REAL GDAL the plugin uses at runtime -- nothing about GDAL is stubbed here.

Only the `qgis.*` GUI modules are faked, because we are not inside a running QGIS
application; every numeric path (numpy, scipy, osgeo, alphashape) is the genuine one.

Writes its results to JSON for comparison against the library.
"""
import json
import os
import sys
import types

# data folders: set LBS_BENCHMARK (and LBS_GEOCUP) to where the benchmark data are
BENCH = os.environ.get("LBS_BENCHMARK", "benchmark")
PLUGIN = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "QGIS", "las_build_seg")
NDHM = os.path.join(BENCH, "outputs", "hicksdome", "rasters", "ndhm.tif")
OUT = os.path.join(BENCH, "_adaptive", "parity_plugin.json")


class _Bar:
    def pushMessage(self, *a, **k):
        pass


class _Iface:
    def messageBar(self):
        return _Bar()


class _Auto(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        v = type(name, (), {"translate": staticmethod(lambda *a, **k: "")})
        setattr(self, name, v)
        return v


def main():
    for n in ["qgis", "qgis.core", "qgis.gui", "qgis.utils", "qgis.PyQt",
              "qgis.PyQt.QtWidgets", "qgis.PyQt.QtCore", "qgis.PyQt.QtGui"]:
        sys.modules[n] = _Auto(n)
    sys.modules["qgis"].core = sys.modules["qgis.core"]
    sys.modules["qgis"].gui = sys.modules["qgis.gui"]
    sys.modules["qgis"].PyQt = sys.modules["qgis.PyQt"]
    sys.modules["qgis.PyQt"].QtWidgets = sys.modules["qgis.PyQt.QtWidgets"]
    sys.modules["qgis.PyQt"].QtCore = sys.modules["qgis.PyQt.QtCore"]
    sys.modules["qgis.PyQt"].QtGui = sys.modules["qgis.PyQt.QtGui"]
    sys.modules["qgis.core"].Qgis = types.SimpleNamespace(
        Info=0, Warning=1, Critical=2, Success=3)
    sys.modules["qgis.PyQt.QtCore"].Qt = types.SimpleNamespace(WindowModal=0)
    sys.modules["LasBuildSeg_dialog"] = types.SimpleNamespace(LasBuildSegDialog=object)

    from osgeo import gdal                                  # REAL GDAL
    print("[env] GDAL", gdal.__version__)

    sys.path.insert(0, PLUGIN)
    src = open(os.path.join(PLUGIN, "las_build_seg.py"), encoding="utf-8").read()
    mod = types.ModuleType("plugin_under_test")
    mod.__dict__["__file__"] = os.path.join(PLUGIN, "las_build_seg.py")
    exec(compile(src, "las_build_seg.py", "exec"), mod.__dict__)
    cls = next(v for k, v in mod.__dict__.items()
               if isinstance(v, type) and hasattr(v, "laz_pre_analysis"))
    p = cls.__new__(cls)
    p.iface = _Iface()
    print("[env] plugin class:", cls.__name__)

    res = {"gdal": gdal.__version__}
    h, f, t = p.analyze_low_res_ndhm(None, ndhm_path=NDHM)
    res["thresholds"] = dict(alphashape_height=float(h), filter_height=float(f),
                             tri=float(t))
    res["alpha"] = {}
    for g, a in ((3.0, 0.5), (3.0, 0.2), (1.0, 1.0), (1.0, 2.0)):
        u, mx, c = p.admissible_alpha(a, g)
        res["alpha"][f"g{g}_a{a}"] = [float(u), float(mx), bool(c)]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w") as fh:
        json.dump(res, fh, indent=2)
    print("[ok] wrote", OUT)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
