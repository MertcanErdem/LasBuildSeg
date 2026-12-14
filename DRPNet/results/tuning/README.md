# Attempt to close the gap to ArcGIS (4 December 2026)

**Authors:** Mertcan ERDEM, Berk ANBAROĞLU

Nothing here is in the paper. Protocol: every change to DRP-Net was chosen on two tuning sets
that the paper does not test on, then evaluated once on the four test sites.

Tuning sets
- `holdout_8county`: held-out Illinois 8County tile (GIS Cup 2022, 67 extracted, 89 reference,
  1 ftUS grid), DRP-Net and ArcGIS (15 settings, `code/arcgis_holdout.py`) run on it.
- `osm_proxy`: the paper's noisy synthetic OpenStreetMap benchmark (300 held-out Kuala Lumpur
  outlines, 1 m, flip probability 0.3, seed 0) as a pseudo-site (`code/make_proxy_site.py`),
  DRP-Net and ArcGIS run on it.

Variants (`code/drpnet_variants.py`, `code/drpnet_refit.py`, `code/apply_refit.py`):
V0 = paper; K075 = safeguard 0.75 cells; CAPc = Douglas-Peucker and wall-merge tolerances capped
at c grid cells; REFIT = walls moved onto the extracted outline; REFITROT = same with a common
rotation; CLEAN = vertices on straight walls removed.

Declared candidate before any test site was scored: CAP1 + REFITROT + CLEAN ("CANDIDATE"),
best mean IoU gain over both tuning sets. Second declared variant: V0CLEAN (clean-up only).

Test sites, scored once (`test_once.csv`; ArcGIS from `../results/arcgis_regularize.csv`):

| Site | Method | scene IoU | PoLiS (m) | orient. (deg) | N-ratio |
|---|---|---|---|---|---|
| Hicks Dome | DRP-Net paper | 0.832 | 0.43 | 0.6 | 1.00 |
| | CANDIDATE | 0.840 | 0.40 | 0.6 | 1.00 |
| | ArcGIS 1 cell / 1.5 cells | 0.844 / 0.843 | 0.42 / 0.37 | 0.8 / 0.6 | 2.00 / 1.00 |
| City of London | DRP-Net paper | 0.579 | 3.16 | 2.7 | 1.00 |
| | CANDIDATE | 0.594 | 2.88 | 2.4 | 1.00 |
| | ArcGIS 1 / 1.5 | 0.603 / 0.600 | 2.73 / 2.77 | 2.3 / 2.1 | 1.56 / 1.00 |
| Bussy-Saint-Georges | DRP-Net paper | 0.904 | 1.69 | 3.1 | 1.00 |
| | CANDIDATE | 0.910 | 1.57 | 6.5 | 1.00 |
| | ArcGIS 1 / 1.5 | 0.911 / 0.911 | 1.56 / 1.48 | 2.5 / 1.3 | 4.44 / 1.67 |
| Purdue campus | DRP-Net paper | 0.647 | 1.42 | 2.0 | 1.00 |
| | CANDIDATE | 0.650 | 1.38 | 2.0 | 1.00 |
| | ArcGIS 1 / 1.5 | 0.650 / 0.650 | 1.40 / 1.40 | 2.3 / 2.2 | 1.50 / 1.00 |

V0CLEAN gave the same numbers as the paper's DRP-Net on the test sites (no straight-wall vertices
changed the medians). CAP1 alone was also scored as an intermediate step; it is not a declared
variant, so its test-site numbers must not be used to pick it.

## Second round: "fix Bussy" (4-5 December 2026)

A third tuning set with large buildings was added: `osm_large`, 150 OpenStreetMap outlines of at
least 2,500 m^2 (median 3,910 m^2) from corpus indices >= 1800 (never used for training),
rasterised at 1 m with the same noise (`code/make_large_proxy.py`; the 454 MB corpus is streamed
so memory stays low). ArcGIS (15 settings) and DRP-Net were run on it.

New variants: MCAPc (cap only the wall merge), CAPcA (direction from the uncapped outline), Nk
(resample large outlines to one point per k cells instead of 128 points), each also with re-fit
and clean-up (suffix RRC). Selection rule fixed before scoring: highest mean scene-IoU gain over
the paper's DRP-Net across the three tuning sets, with the median orientation error not worse by
more than 0.3 deg on any of them.

Result: CAP1ARRC +0.0086 and CAP1RRC (= the first CANDIDATE) +0.0085, both without orientation
loss; the rest lower. Denser resampling (Nk) made large buildings worse, so the fixed 128 points
are not the cause. On `osm_large` DRP-Net stays well behind a well-set ArcGIS (scene IoU 0.950
against 0.981 for right angles at 2 cells; PoLiS 0.78 against 0.35 m).

Bussy diagnosis (test data, diagnosis only, nothing selected from it): the per-building
orientation errors are bimodal (about 22 buildings below 3 deg, about 22 at 6 to 39 deg, mostly
outlines kept by the safeguard). The median of the 45 buildings falls on the jump between the two
groups: 3.1 deg for the paper's DRP-Net and 6.5 deg for CANDIDATE are neighbouring values of the
same distribution. Per building, 35 of 45 change by less than 1 deg, 5 get worse and 5 better
by more than 1 deg. The "doubling" is therefore an artefact of the median, not a regression.
