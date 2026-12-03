# Test data: sources and credits

Most test data of earthkit-meteo is created by ECMWF. Binary test files are not stored in this
repository. The tests download them from
<https://sites.ecmwf.int/repository/earthkit-meteo/test-data/> and cache them in
`tests/data/test-data/` (see `src/earthkit/meteo/utils/testing.py`).

This file lists the test files that contain data from other organisations, with their licence
and the changes made. A copy of this file is stored next to the data on the server as
`test-data/README.md`.

## Deutscher Wetterdienst (DWD): ICON-EU

Files:

- `parametric_icon_t_gvl.grib2`: temperature `t` on ICON model layers 72, 73 and 74
  (GRIB2 `typeOfLevel=generalVerticalLayer`).
- `parametric_icon_hhl.grib2`: height of the layer interfaces `HHL` at levels 72 to 75
  (GRIB2 `typeOfLevel=generalVertical`).

Credit: Source: Deutscher Wetterdienst (DWD), ICON-EU model, run 2026-12-03 00 UTC, step 0.

- Original data: <https://opendata.dwd.de/weather/nwp/icon-eu/grib/00/>, downloaded on
  2026-12-03.
- Licence: Creative Commons Attribution 4.0 International (CC BY 4.0),
  <https://creativecommons.org/licenses/by/4.0/>.
- Changes: only the levels listed above are kept, and the regular latitude-longitude grid is
  cropped to 44°N to 54°N and 2°E to 18°E. The data values are not changed.
- Script: `tests/data/scripts/make_parametric_grib.py`.

## UK Met Office: Unified Model COLPEX case study

Files:

- `parametric_hybrid_height.nc`
- `parametric_hybrid_height_lenient.nc`

Credit: Contains data derived from the Met Office Unified Model COLPEX case study (Unified
Model 7.04). British Crown Copyright, licensed under the Open Government Licence v3.0.

- Original data: `test_data/NetCDF/testing/small_theta_colpex.nc` in
  <https://github.com/SciTools/iris-test-data> (SHA256
  `80e995049bd89c3037ac56cd22b2717773932dc8a7cea438669cc76f8ce6c0cb`).
- Licence: Open Government Licence v3.0 (OGL-UK-3.0),
  <https://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/>.
- Changes: subset of 1 time step, all 10 levels and 24 x 24 of the original 83 x 83 grid
  points. The horizontal cell-boundary variables are removed. CF `formula_terms` is added to the
  bounds of the vertical coordinate (the `_lenient` file does not have it). The data values are
  not changed.
- Script: `tests/data/scripts/make_parametric_nc.py`. The licence and credit are also stored in
  the `license` and `attribution` global attributes of both files.

## NOAA NCEP: GFS

File: `parametric_sigma_gfs.grib2`: temperature at sigma level 0.995 and surface pressure.

- Original data: NOAA NCEP GFS 0.25° analysis, cycle 2026-12-03 00 UTC, from the NOMADS GRIB
  filter <https://nomads.ncep.noaa.gov/>, downloaded on 2026-12-03.
- Licence: public domain (work of the U.S. Government). No credit is required; it is given here
  for information.
- Changes: cropped to 40°N to 52°N and 5°E to 20°E. The data values are not changed.
- Script: `tests/data/scripts/make_parametric_grib.py`.

## ECMWF data

All other `parametric_*` files are made by ECMWF, from ECMWF model data or as synthetic data,
by the scripts in `tests/data/scripts/`. They are licensed under the Apache Licence
Version 2.0, like this repository.
