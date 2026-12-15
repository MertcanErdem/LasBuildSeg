"""
LasBuildSeg dialog: input and output, preset, footprint extraction and optional
regularisation with DRP-Net.
"""

import os
from qgis.PyQt.QtWidgets import (
    QDialog, QVBoxLayout, QHBoxLayout, QLabel, QLineEdit,
    QPushButton, QFileDialog, QGroupBox, QDoubleSpinBox,
    QSpinBox, QCheckBox, QComboBox, QFormLayout,
    QScrollArea, QWidget
)
from qgis.gui import QgsFileWidget


# ---------------------------------------------------------------------------
# Preset definitions
# ---------------------------------------------------------------------------
# ---------------------------------------------------------------------------
# Presets calibrated from the S1_alpha parameter sweeps over four test sites
# (Purdue, Hicks Dome, England, France). For each (alpha, kernel_size) cell the
# metrics were averaged across all four sites and the best cell chosen per goal:
#
#   Preset        alpha  kernel   mean P   mean R   mean F1  mean IoU
#   ------------  -----  ------   ------   ------   -------  --------
#   Aggressive     0.10     3      0.859    0.826    0.842    0.731   (with smaller minimum area and width)
#   Mild           0.20     3      0.902    0.826    0.862    0.764   (best F1 & IoU)
#   Conservative   0.40     7      0.936    0.768    0.841    0.735   (higher precision)
#
# CALIBRATED from the sweep:  alpha, kernel_size.
# VALIDATED but constant:     squareness = 0.30  (the only value tested in the
#                             sweep — every row used 0.3, so it stays fixed).
# NOT in the sweep (heuristic gradient, NOT data-derived): min_size, max_size,
#                             width. Tune later if you sweep them.
#
# The extra false-positive filters of the processing code (height variance,
# convex-hull ratio, elongation) are not used by the method of the paper and are
# not offered in the dialog: get_param returns values that switch them off. One
# alpha shape is always computed per connected patch.
#
# Interpretation: Aggressive = aggressive DETECTION (loose, max recall);
# Conservative = cautious (strict, max precision); Mild = best-balanced default.
# ---------------------------------------------------------------------------
PRESETS = {
    "Mild": {
        "alpha":               0.20,   # data-derived (best F1 & IoU across sites)
        "min_size":            100,    # heuristic (not swept)
        "max_size":            50000,  # heuristic (not swept)
        "squareness":          0.30,   # only value tested in sweep
        "width":               3.0,    # heuristic (not swept)
        "kernel_size":         3,      # data-derived
    },
    "Conservative": {
        "alpha":               0.40,   # higher precision (0.94 mean)
        "min_size":            150,    # heuristic (not swept)
        "max_size":            50000,  # heuristic (not swept)
        "squareness":          0.30,   # only value tested in sweep
        "width":               4.0,    # heuristic (not swept)
        "kernel_size":         7,      # data-derived
    },
    "Aggressive": {
        "alpha":               0.10,   # small alpha, few buildings missed (recall 0.83 mean)
        "min_size":            50,     # heuristic (not swept)
        "max_size":            100000, # heuristic (not swept)
        "squareness":          0.30,   # only value tested in sweep
        "width":               2.0,    # heuristic (not swept)
        "kernel_size":         3,      # data-derived
    },
}

# Short description shown next to each preset name in the dialog
PRESET_NOTES = {
    "Mild": "balanced (default)",
    "Conservative": "fewer false positives",
    "Aggressive": "fewer missed buildings",
}


class LasBuildSegDialog(QDialog):
    """
    Full-featured dialog for LasBuildSeg with:
      - Footprint extraction parameters
      - Optional last step: outline regularisation with DRP-Net
      - Quick presets: Mild / Conservative / Aggressive
      - Tooltips on every parameter
    """

    def __init__(self, parent=None):
        super().__init__(parent)
        self.setWindowTitle("LasBuildSeg — building footprints from ALS point clouds")
        self.setMinimumWidth(900)
        self.setMinimumHeight(600)

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        inner = QWidget()
        scroll.setWidget(inner)
        self._inner = inner                      # used to render the dialog as a figure

        outer_layout = QVBoxLayout(self)
        outer_layout.addWidget(scroll)

        main_layout = QVBoxLayout(inner)
        main_layout.setSpacing(8)
        # two columns: data and extraction on the left; preset, optional steps and outputs
        # on the right; the run button below both
        columns = QHBoxLayout()
        columns.setSpacing(10)
        left_col, right_col = QVBoxLayout(), QVBoxLayout()
        left_col.setSpacing(8)
        right_col.setSpacing(8)
        columns.addLayout(left_col, 1)
        columns.addLayout(right_col, 1)
        main_layout.addLayout(columns)

        # ── 1. INPUT AND OUTPUT ───────────────────────────────────────
        io_group = QGroupBox("Input and output")
        io_form = QFormLayout(io_group)

        self.mQgsFileWidget_laz = QgsFileWidget()
        self.mQgsFileWidget_laz.setFilter("LAS/LAZ files (*.las *.laz)")
        self.mQgsFileWidget_laz.setStorageMode(QgsFileWidget.GetFile)
        self.mQgsFileWidget_laz.fileChanged.connect(self._on_input_changed)
        io_form.addRow("Point cloud (LAS/LAZ):", self.mQgsFileWidget_laz)

        self.spin_epsg = QSpinBox()
        self.spin_epsg.setRange(0, 999999)
        self.spin_epsg.setSpecialValueText("from the point cloud")
        self.spin_epsg.setValue(0)
        self.spin_epsg.setToolTip(
            "EPSG code of the coordinate reference system of the point cloud.\n"
            "Leave at 0 to read it from the file; set it only if the file has none.\n"
            "6457 = NAD83(2011) Illinois West (US survey feet)\n"
            "32614 = WGS 84 / UTM 14N (metres)   27700 = British National Grid"
        )
        io_form.addRow("Coordinate system (EPSG):", self.spin_epsg)

        self.spin_resolution = QDoubleSpinBox()
        self.spin_resolution.setRange(0.1, 100.0)
        self.spin_resolution.setValue(1.0)
        self.spin_resolution.setSingleStep(0.5)
        self.spin_resolution.setDecimals(2)
        self.spin_resolution.setSuffix("  (CRS units)")
        self.spin_resolution.setToolTip(
            "Grid resolution g of the DSM, DTM and nDHM, in the units of the input CRS\n"
            "(1.0 = 1 ft cells for EPSG:6457, 1 m cells for UTM).\n"
            "It also bounds the alpha-shape scale: no triangle is kept for alpha >= sqrt(2)/g.\n"
            "Finer grids keep more detail but take longer."
        )
        io_form.addRow("Grid resolution g:", self.spin_resolution)

        out_row = QHBoxLayout()
        self.lineEdit_Output = QLineEdit()
        self.lineEdit_Output.setPlaceholderText("Same folder as the point cloud")
        out_row.addWidget(self.lineEdit_Output)
        btn_browse = QPushButton("Browse…")
        btn_browse.setFixedWidth(80)
        btn_browse.clicked.connect(self._browse_output)
        out_row.addWidget(btn_browse)
        io_form.addRow("Output folder:", out_row)

        self.chk_skip_rasters = QCheckBox(
            "Reuse DSM, DTM and nDHM of an earlier run"
        )
        self.chk_skip_rasters.setChecked(False)
        self.chk_skip_rasters.setToolTip(
            "Tick on later runs to reuse dsm.tif, dtm.tif and ndhm.tif from the output\n"
            "folder; only the footprint extraction and regularisation are repeated.\n"
            "Leave unticked on the first run or after changing the point cloud."
        )
        io_form.addRow("", self.chk_skip_rasters)
        self._reuse_label = QLabel("")
        self._reuse_label.setStyleSheet("color: #1565c0; font-size: 9pt;")
        io_form.addRow("", self._reuse_label)
        self._reuse_label.hide()
        self.chk_skip_rasters.toggled.connect(self._update_reuse_label)

        left_col.addWidget(io_group)

        # ── 2. PRESET ─────────────────────────────────────────────────
        preset_group = QGroupBox("Preset")
        preset_lay = QHBoxLayout(preset_group)
        self.combo_preset = QComboBox()
        for name in PRESETS:
            self.combo_preset.addItem("%s — %s" % (name, PRESET_NOTES.get(name, "")), name)
        self.combo_preset.setToolTip(
            "Sets the alpha-shape scale, opening kernel and gates. The values were chosen\n"
            "from parameter sweeps over four test sites in three countries."
        )
        preset_lay.addWidget(self.combo_preset, stretch=1)
        btn_apply = QPushButton("Apply")
        btn_apply.setFixedWidth(60)
        btn_apply.clicked.connect(self._apply_preset)
        preset_lay.addWidget(btn_apply)
        right_col.addWidget(preset_group)

        # ── 3. FOOTPRINT EXTRACTION ───────────────────────────────────
        core_group = QGroupBox("Footprint extraction")
        core_form = QFormLayout(core_group)

        self.spin_alpha = QDoubleSpinBox()
        self.spin_alpha.setRange(0.01, 5.0)
        self.spin_alpha.setSingleStep(0.05)
        self.spin_alpha.setValue(0.20)
        self.spin_alpha.setDecimals(2)
        self.spin_alpha.setToolTip(
            "Alpha-shape scale (1 / radius of the probing disk, in inverse CRS units).\n"
            "Larger values follow the cells more tightly (corners, notches, courtyards);\n"
            "smaller values give smoother outlines. One alpha shape is drawn per patch,\n"
            "so alpha does not join separate buildings. No triangle is kept above\n"
            "sqrt(2)/g. Presets: 0.10 to 0.40."
        )
        core_form.addRow("Alpha-shape scale α:", self.spin_alpha)

        self.spin_kernel = QSpinBox()
        self.spin_kernel.setRange(0, 25)
        self.spin_kernel.setSingleStep(2)
        self.spin_kernel.setValue(3)
        self.spin_kernel.setSuffix("  cells")
        self.spin_kernel.setToolTip(
            "Morphological opening applied to the candidate cells before the alpha\n"
            "shapes; removes patches narrower than K cells. 0 disables it.\n"
            "Use odd values: 3, 5, 7, 9. The smallest kernel was best at every test site."
        )
        core_form.addRow("Opening kernel K:", self.spin_kernel)

        area_row = QHBoxLayout()
        self.spin_min_size = QSpinBox()
        self.spin_min_size.setRange(1, 100000)
        self.spin_min_size.setSingleStep(10)
        self.spin_min_size.setValue(100)
        self.spin_min_size.setSuffix(" m²")
        self.spin_min_size.setToolTip("Smallest footprint area kept.")
        self.spin_max_size = QSpinBox()
        self.spin_max_size.setRange(100, 1000000)
        self.spin_max_size.setSingleStep(1000)
        self.spin_max_size.setValue(50000)
        self.spin_max_size.setSuffix(" m²")
        self.spin_max_size.setToolTip("Largest footprint area kept.")
        area_row.addWidget(self.spin_min_size, stretch=1)
        area_row.addWidget(QLabel("to"))
        area_row.addWidget(self.spin_max_size, stretch=1)

        shape_row = QHBoxLayout()
        self.spin_squareness = QDoubleSpinBox()
        self.spin_squareness.setRange(0.0, 1.0)
        self.spin_squareness.setSingleStep(0.05)
        self.spin_squareness.setValue(0.30)
        self.spin_squareness.setDecimals(2)
        self.spin_squareness.setToolTip(
            "Squareness = footprint area / area of its oriented bounding box (1 = rectangle).\n"
            "Footprints below this value are removed."
        )
        self.spin_width = QDoubleSpinBox()
        self.spin_width.setRange(0.0, 100.0)
        self.spin_width.setSingleStep(0.5)
        self.spin_width.setValue(3.0)
        self.spin_width.setSuffix(" m")
        self.spin_width.setToolTip(
            "Smallest width and height of the oriented bounding box; removes thin\n"
            "slivers such as walls and road edges."
        )
        shape_row.addWidget(self.spin_squareness, stretch=1)
        shape_row.addWidget(QLabel("Min. width:"))
        shape_row.addWidget(self.spin_width, stretch=1)

        auto_label = QLabel(
            "The ground-filter settings and the height and ruggedness thresholds "
            "are derived from the point cloud."
        )
        auto_label.setStyleSheet("color: #555555; font-style: italic;")
        auto_label.setWordWrap(True)
        core_form.addRow("", auto_label)

        left_col.addWidget(core_group)
        left_col.addStretch()

        # ── 4. REGULARISATION WITH DRP-NET ────────────────────────────
        drp_group = QGroupBox("Regularisation with DRP-Net (optional last step)")
        drp_form = QFormLayout(drp_group)

        self.chk_drpnet = QCheckBox("Regularise the footprints with DRP-Net")
        self.chk_drpnet.setChecked(False)  # off by default: the presets were measured without it
        self.chk_drpnet.setToolTip(
            "DRP-Net, a learned building regulariser trained on OpenStreetMap footprints,\n"
            "replaces the raster staircase of each outline by a few straight, mostly\n"
            "perpendicular walls. Writes buildings_drpnet.geojson next to\n"
            "buildings_filtered.geojson. Runs on the CPU (about 0.2 s per building);\n"
            "PyTorch is installed on first use if it is missing."
        )
        self.chk_drpnet.toggled.connect(self._update_filter_states)
        drp_form.addRow("", self.chk_drpnet)

        self.spin_kappa = QDoubleSpinBox()
        self.spin_kappa.setRange(0.0, 5.0)
        self.spin_kappa.setSingleStep(0.5)
        self.spin_kappa.setDecimals(1)
        self.spin_kappa.setValue(1.0)
        self.spin_kappa.setSuffix("  cells")
        self.spin_kappa.setToolTip(
            "Fidelity safeguard: the boundary of a building may move on average by at\n"
            "most this many grid cells. Outlines that cannot be regularised within the\n"
            "limit keep their extracted shape. 1 = default; 0.5 keeps more area;\n"
            "2 gives more regular outlines; 0 disables the safeguard."
        )
        drp_form.addRow("Safeguard limit κ:", self.spin_kappa)
        self.spin_kappa.setEnabled(False)   # enabled when the box above is ticked

        drp_note = QLabel("Runs on the CPU; PyTorch is installed on first use.")
        drp_note.setStyleSheet("color: #555555; font-style: italic;")
        drp_note.setWordWrap(True)
        drp_form.addRow("", drp_note)

        right_col.addWidget(drp_group)

        # ── 5. EXTRA OPTIONS ──────────────────────────────────────────
        extra_group = QGroupBox("Extra options")
        extra_form = QFormLayout(extra_group)
        extra_form.addRow("Footprint area:", area_row)
        extra_form.addRow("Min. squareness:", shape_row)
        self.spin_tri_aggr = QDoubleSpinBox()
        self.spin_tri_aggr.setRange(0.25, 5.0)
        self.spin_tri_aggr.setSingleStep(0.25)
        self.spin_tri_aggr.setDecimals(2)
        self.spin_tri_aggr.setValue(1.0)
        self.spin_tri_aggr.setPrefix("× ")
        self.spin_tri_aggr.setToolTip(
            "Strictness of the ruggedness (TRI) check that removes tree crowns. The threshold\n"
            "derived from the point cloud is divided by this value:\n"
            "1 = threshold unchanged (default); 2 = twice as strict, fewer false positives;\n"
            "0.5 = half as strict, fewer missed buildings."
        )
        extra_form.addRow("TRI aggressiveness:", self.spin_tri_aggr)
        self.chk_show_steps = QCheckBox("Show intermediate steps")
        self.chk_show_steps.setChecked(False)
        self.chk_show_steps.setToolTip(
            "Also writes and loads the intermediate results:\n"
            "  step1_mask_raw.tif   cells above the height threshold\n"
            "  step2_mask_morph_open.tif   after opening and smoothing\n"
            "  buildings_filtered_debug_candidates.geojson   outlines before the checks\n"
            "  buildings_S1_contour.geojson   all checks except the ruggedness check\n"
            "  buildings_S2_tri_high.geojson   ruggedness threshold 1.5 times as high"
        )
        extra_form.addRow("", self.chk_show_steps)
        right_col.addWidget(extra_group)

        # ── 6. OUTPUTS AND RUN ────────────────────────────────────────
        info_label = QLabel(
            "Written to the output folder: dsm.tif, dtm.tif, ndhm.tif, "
            "buildings_filtered.geojson and, with DRP-Net, buildings_drpnet.geojson."
        )
        info_label.setStyleSheet("color: gray; font-size: 9pt;")
        info_label.setWordWrap(True)
        right_col.addStretch()
        right_col.addWidget(info_label)

        self.pushButton_Run = QPushButton("Run LasBuildSeg")
        self.pushButton_Run.setStyleSheet(
            "QPushButton { font-weight: bold; font-size: 11pt; padding: 10px; "
            "background-color: #2e7d32; color: white; border-radius: 4px; }"
            "QPushButton:hover { background-color: #388e3c; }"
            "QPushButton:pressed { background-color: #1b5e20; }"
        )
        main_layout.addWidget(self.pushButton_Run)

        self._apply_preset_by_name("Mild")

    # ── Public API ────────────────────────────────────────────────────
    def get_param(self, name, default=None):
        """Return current value of a named parameter. Called by run_logic."""
        mapping = {
            'epsg_code':             self.spin_epsg,
            'resolution':            self.spin_resolution,
            'alpha':                 self.spin_alpha,
            'min_size':              self.spin_min_size,
            'max_size':              self.spin_max_size,
            'squareness':            self.spin_squareness,
            'width':                 self.spin_width,
            'kernel_size':           self.spin_kernel,
            'skip_rasters':          self.chk_skip_rasters,
            'use_drpnet':            self.chk_drpnet,
            'drpnet_kappa':          self.spin_kappa,
            'show_steps':            self.chk_show_steps,
            'tri_aggressiveness':    self.spin_tri_aggr,
        }
        # options of the processing code that the method does not use: fixed values
        fixed = {
            'height_var_thresh':     0.0,     # height-variance filter off
            'convex_hull_ratio_min': 0.0,     # convex-hull filter off
            'max_elongation':        999.0,   # elongation filter off
            'use_per_component':     True,    # one alpha shape per connected patch
        }
        if name in fixed:
            return fixed[name]
        widget = mapping.get(name)
        if widget is None:
            return default
        if isinstance(widget, QCheckBox):
            return widget.isChecked()
        
        return widget.value()

    # ── Internal helpers ──────────────────────────────────────────────
    def _apply_preset(self):
        self._apply_preset_by_name(self.combo_preset.currentData() or self.combo_preset.currentText())

    def _apply_preset_by_name(self, name):
        p = PRESETS.get(name)
        if not p:
            return
        self.spin_alpha.setValue(p['alpha'])
        self.spin_min_size.setValue(int(p['min_size']))
        self.spin_max_size.setValue(int(p['max_size']))
        self.spin_squareness.setValue(p['squareness'])
        self.spin_width.setValue(p['width'])
        self.spin_kernel.setValue(int(p['kernel_size']))
        

    def _update_filter_states(self):
        """Enable the safeguard limit only when DRP-Net is ticked."""
        self.spin_kappa.setEnabled(self.chk_drpnet.isChecked())

    def _update_reuse_label(self, checked):
        """Show which files will be reused, and warn if any are missing."""
        self._reuse_label.setVisible(bool(checked))
        if not checked:
            self._reuse_label.setText("")
            return

        out_dir = self.lineEdit_Output.text()
        if not out_dir:
            fp = self.mQgsFileWidget_laz.filePath()
            if fp and os.path.exists(fp):
                out_dir = os.path.dirname(os.path.abspath(fp))

        if not out_dir:
            self._reuse_label.setText("  Set output folder to check existing files.")
            return

        files = {"dsm.tif": False, "dtm.tif": False, "ndhm.tif": False}
        for fname in files:
            files[fname] = os.path.exists(os.path.join(out_dir, fname))

        missing = [f for f, found in files.items() if not found]
        if missing:
            self._reuse_label.setText(
                f"  WARNING: missing in output folder: {', '.join(missing)}\n"
                f"  Uncheck this option for first run."
            )
            self._reuse_label.setStyleSheet("color: #b71c1c; font-size: 9pt;")
        else:
            self._reuse_label.setText(
                "  Found: dsm.tif, dtm.tif, ndhm.tif — will be reused."
            )
            self._reuse_label.setStyleSheet("color: #1b5e20; font-size: 9pt;")

    def _on_input_changed(self, filepath):
        if filepath and os.path.exists(filepath) and not self.lineEdit_Output.text():
            self.lineEdit_Output.setText(os.path.dirname(os.path.abspath(filepath)))
        if self.chk_skip_rasters.isChecked():
            self._update_reuse_label(True)

    def _browse_output(self):
        start = self.lineEdit_Output.text()
        if not start:
            fp = self.mQgsFileWidget_laz.filePath()
            start = os.path.dirname(fp) if fp and os.path.exists(fp) else os.path.expanduser("~")
        folder = QFileDialog.getExistingDirectory(
            self, "Select Output Directory", start,
            QFileDialog.ShowDirsOnly | QFileDialog.DontResolveSymlinks
        )
        if folder:
            self.lineEdit_Output.setText(folder)
