# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

r"""Create the CF parametric vertical coordinate netCDF test files (plan task T1).

Usage::

    python tests/data/scripts/make_parametric_nc.py

The files are written to ``tests/data/test-data/`` with the prefix ``parametric_``. That
folder is the git-ignored cache used by :func:`earthkit.meteo.utils.testing.get_test_data`;
the files are not committed, they are uploaded to
``https://sites.ecmwf.int/repository/earthkit-meteo/test-data/`` at the end of the plan.
The list of files with their sizes, sources and licences is in
``.ecmwf-multi-agents/notes/parametric-data-nc.md``.

Every value comes from a fixed seed and the script overwrites its outputs, so re-running
it reproduces the files. No network access is needed unless the cached input of the real
Met Office COLPEX subset is missing: it is then downloaded once into
``tests/data/test-data/_sources/`` and checked against a pinned SHA256; without network
access the script stops with an explicit message instead of building that file.

CF Appendix D (atmosphere coordinates) and Section 7.1.4 (bounds):

===================================================  =========================================
standard_name                                        formula
===================================================  =========================================
``atmosphere_ln_pressure_coordinate``                ``p = p0 * exp(-lev)``
``atmosphere_sigma_coordinate``                      ``p = ptop + sigma * (ps - ptop)``
``atmosphere_hybrid_sigma_pressure_coordinate``      ``p = a * p0 + b * ps`` or ``p = ap + b * ps``
``atmosphere_hybrid_sigma_ln_pressure_coordinate``   ``p = p0 * eta * (ps / p0) ** b``
``atmosphere_hybrid_height_coordinate``              ``z = a + b * orog``
``atmosphere_sleve_coordinate``                      ``z = a * ztop + b1 * zsurf1 + b2 * zsurf2``
===================================================  =========================================

Two ways of attaching bounds to a parametric coordinate are covered. The CF 1.7+ way
("strict") puts a ``formula_terms`` attribute on the boundary variable. The older way that
real Met Office UM (COLPEX) files use ("lenient") leaves the boundary variable without
``formula_terms`` and puts a ``bounds`` attribute on each level-dependent formula term
variable instead: ``parametric_hybrid_ap_137_lenient.nc`` and
``parametric_hybrid_height_lenient.nc``.

The script also checks the files it has written (structure, sizes, formula values); it
exits with status 1 and a list of problems if a check fails.
"""

from __future__ import annotations

import hashlib
import json
import re
import sys
import urllib.error
import urllib.request
from pathlib import Path

import numpy as np
import xarray as xr

# --------------------------------------------------------------------------------------
# paths, constants and licences
# --------------------------------------------------------------------------------------

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = SCRIPT_DIR.parents[2]
OUT_DIR = REPO_ROOT / "tests" / "data" / "test-data"
SOURCE_DIR = OUT_DIR / "_sources"

# local, git-ignored input of parametric_hybrid_ap_137.nc; never modified by this script
DEV_ML137 = REPO_ROOT / "_dev" / "t_137ml.nc"

# IFS half-level A [Pa] / B [-] coefficients shipped with the package
IFS_LEVELS_JSON = REPO_ROOT / "src" / "earthkit" / "meteo" / "conf" / "ifs_levels_conf.json"

MAX_BYTES = 1_000_000  # every output file stays below 1 MB
SEED = 20261203

G = 9.80665  # m/s2 (earthkit.meteo.constants.g)
RD = 287.0597  # J/kg/K, dry air (earthkit.meteo.constants.Rd)
EARTH_RADIUS = 6371229.0  # m (earthkit.meteo.constants.R_earth)
EPSILON = 0.621981  # Rd/Rv (earthkit.meteo.constants.epsilon)

CF_VERSION = "CF-1.8"

#: unit -> factor to reach the SI unit; the non-SI entries are used on purpose so that
#: readers have to convert every dimensional formula term into SI.
UNITS = {"Pa": 1.0, "hPa": 100.0, "m": 1.0, "km": 1000.0, "1": 1.0}

PRESSURE_COORDINATES = {
    "atmosphere_ln_pressure_coordinate",
    "atmosphere_sigma_coordinate",
    "atmosphere_hybrid_sigma_pressure_coordinate",
    "atmosphere_hybrid_sigma_ln_pressure_coordinate",
}
HEIGHT_COORDINATES = {"atmosphere_hybrid_height_coordinate", "atmosphere_sleve_coordinate"}
VERTICAL_STANDARD_NAMES = PRESSURE_COORDINATES | HEIGHT_COORDINATES

#: CF term keywords whose value is a pressure (or a height): used to pick a default unit
#: when a term has no units attribute (CF allows that, e.g. p0 in t_137ml.nc).
PRESSURE_TERMS = {"ps", "ptop", "p0", "ap"}
HEIGHT_TERMS = {"orog", "ztop", "zsurf1", "zsurf2"}

COLPEX_NAME = "small_theta_colpex.nc"
COLPEX_URL = (
    "https://raw.githubusercontent.com/SciTools/iris-test-data/master/test_data/NetCDF/testing/small_theta_colpex.nc"
)
# SHA256 of the file as fetched on 2026-12-03, pinning the content of the subset
COLPEX_SHA256 = "80e995049bd89c3037ac56cd22b2717773932dc8a7cea438669cc76f8ce6c0cb"
COLPEX_LICENSE = (
    "Open Government Licence v3.0 (OGL-UK-3.0): contains data derived from the Met Office "
    "Unified Model 7.04 COLPEX case study, British Crown Copyright. Source: "
    "https://github.com/SciTools/iris-test-data "
    "test_data/NetCDF/testing/small_theta_colpex.nc (attribute values unchanged, subset in "
    "space and time). Licence text: "
    "http://www.nationalarchives.gov.uk/doc/open-government-licence/version/3/"
)
ECMWF_LICENSE = (
    "Apache Licence Version 2.0 (ECMWF). Synthetic test data created by "
    "tests/data/scripts/make_parametric_nc.py for the earthkit-meteo test suite."
)

# horizontal grid of the synthetic files (at least 2 x 3 points)
LAT = np.array([60.0, 30.0, 0.0, -30.0])
LON = np.array([0.0, 60.0, 120.0, 180.0, 240.0, 300.0])


# --------------------------------------------------------------------------------------
# deterministic helper fields
# --------------------------------------------------------------------------------------


def _smooth(lat: np.ndarray, lon: np.ndarray, *, seed: int, waves: int = 5) -> np.ndarray:
    """Deterministic smooth field normalised to [0, 1] on the ``lat`` x ``lon`` grid."""
    rng = np.random.default_rng(SEED + seed)
    lons, lats = np.meshgrid(np.asarray(lon, dtype=float), np.asarray(lat, dtype=float))
    field = np.zeros(lons.shape, dtype=float)
    for _ in range(waves):
        m = int(rng.integers(1, 7))  # zonal wavenumber
        n = int(rng.integers(0, 4))  # meridional wavenumber
        phase = float(rng.uniform(0.0, 2.0 * np.pi))
        amp = float(rng.uniform(0.4, 1.0))
        field += amp * np.cos(m * np.radians(lons) + phase) * np.cos(n * np.radians(lats))
    span = float(field.max() - field.min())
    if span <= 0.0:  # pragma: no cover - single point grids
        return np.zeros(field.shape, dtype=float)
    return (field - field.min()) / span


def _geopotential_height_from_geometric_height(h: np.ndarray) -> np.ndarray:
    """Geopotential height [m] from geometric height [m] (as earthkit.meteo does)."""
    return h * EARTH_RADIUS / (EARTH_RADIUS + h)


def _geometric_height_from_geopotential(z: np.ndarray) -> np.ndarray:
    """Geometric height [m] from geopotential [m2/s2]."""
    gh = z / G
    return _geopotential_height_from_geometric_height(gh)


def _orography_ps_zs(
    lat: np.ndarray,
    lon: np.ndarray,
    *,
    seed: int,
    max_orography: float,
    ps_min: float,
    ps_max: float,
    surface_temperature: np.ndarray | float = 288.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Plausible orography [m], surface pressure [Pa] and surface geopotential [m2/s2].

    ``ps`` is the sea-level pressure reduced to the top of the orography with the dry
    hydrostatic equation, ``ps = ps_msl * exp(-zs / (Rd * Ts))``, where ``zs`` is the
    surface geopotential and ``Ts`` the temperature near the surface, so that ``ps`` and
    ``zs`` are consistent for a hydrostatic column.
    """
    orog = max_orography * _smooth(lat, lon, seed=seed) ** 2
    zs = G * _geopotential_height_from_geometric_height(orog)
    ps_msl = ps_min + (ps_max - ps_min) * _smooth(lat, lon, seed=seed + 101)
    ps = ps_msl * np.exp(-zs / (RD * np.asarray(surface_temperature, dtype=float)))
    return orog, ps, zs


def _temperature(p: np.ndarray) -> np.ndarray:
    """Toy temperature [K] profile that increases monotonically with pressure."""
    return 200.0 + 88.0 * np.clip(np.asarray(p, dtype=float), 0.0, None) ** 0.28


def _specific_humidity(t: np.ndarray, p: np.ndarray) -> np.ndarray:
    """Plausible specific humidity [kg/kg]: near saturation at the bottom, dry at the top.

    ``t`` and ``p`` are (level, ...) arrays ordered top -> bottom; the last level is taken
    as the surface value and ``q`` is reduced towards the top as ``(p / p_bottom) ** 2.2``.
    """
    t_bottom = np.asarray(t[..., -1, :, :], dtype=float) if t.ndim >= 3 else np.asarray(t, dtype=float)
    p_bottom = np.asarray(p[..., -1, :, :], dtype=float) if p.ndim >= 3 else np.asarray(p, dtype=float)
    e_sat = 611.2 * np.exp(17.67 * (t_bottom - 273.15) / (t_bottom - 29.65))
    q_bottom = 0.8 * EPSILON * e_sat / (p_bottom - (1.0 - EPSILON) * e_sat)
    ratio = np.clip(np.asarray(p, dtype=float) / p_bottom, 0.0, 1.0)
    return np.clip(np.maximum(q_bottom * ratio**2.2, 1.0e-7), 0.0, 0.025)


def _midpoints(half: np.ndarray) -> np.ndarray:
    """Full-level values as the mean of the adjacent half-level values."""
    return 0.5 * (np.asarray(half, dtype=float)[:-1] + np.asarray(half, dtype=float)[1:])


def _as_bounds(half: np.ndarray) -> np.ndarray:
    """(nlev, 2) bounds from nlev+1 contiguous half-level values: [:, 0] faces the first level."""
    half = np.asarray(half, dtype=float)
    return np.stack([half[:-1], half[1:]], axis=1)


# --------------------------------------------------------------------------------------
# netCDF building blocks
# --------------------------------------------------------------------------------------


def _attrs(**kwargs) -> dict:
    return {key: value for key, value in kwargs.items() if value is not None}


def _level_index(nlev: int) -> xr.DataArray:
    return xr.DataArray(
        np.arange(1, nlev + 1, dtype="int32"),
        dims=["level"],
        name="level",
        attrs={"standard_name": "model_level_number", "long_name": "model level number", "units": "1"},
    )


def _vertical_coordinate(
    name: str,
    values: np.ndarray,
    *,
    standard_name: str,
    positive: str,
    formula_terms: str,
    bounds: str,
    units: str = "1",
    long_name: str | None = None,
    computed_standard_name: str | None = None,
) -> xr.DataArray:
    """The parametric vertical coordinate variable, with its CF attributes."""
    return xr.DataArray(
        np.asarray(values, dtype=float),
        dims=["level"],
        name=name,
        attrs=_attrs(
            standard_name=standard_name,
            long_name=long_name or f"{name} at full levels",
            units=units,
            positive=positive,
            axis="Z",
            computed_standard_name=computed_standard_name,
            formula_terms=formula_terms,
            bounds=bounds,
        ),
    )


def _bounds_variable(
    name: str,
    values: np.ndarray,
    *,
    units: str,
    formula_terms: str | None,
    long_name: str | None = None,
) -> xr.DataArray:
    """Boundary variable of the vertical coordinate, dimensioned (level, bnds).

    ``formula_terms`` is the boundary attribute CF 7.1.4 makes mandatory; it is left out of
    the "lenient" files, which put a ``bounds`` attribute on each term variable instead.
    """
    return xr.DataArray(
        np.asarray(values, dtype=float),
        dims=["level", "bnds"],
        name=name,
        attrs=_attrs(
            long_name=long_name or f"{name.replace('_bnds', '')} at half levels",
            units=units,
            formula_terms=formula_terms,
        ),
    )


def _term(
    name: str,
    values: np.ndarray,
    *,
    units: str,
    dims: tuple[str, ...] = ("level",),
    standard_name: str | None = None,
    long_name: str | None = None,
    bounds: str | None = None,
) -> xr.DataArray:
    """A formula-term variable: full levels, half levels, a surface field or a scalar."""
    if dims == ():
        return xr.DataArray(
            float(np.asarray(values, dtype=float).item()),
            dims=[],
            name=name,
            attrs=_attrs(standard_name=standard_name, long_name=long_name or name, units=units, bounds=bounds),
        )
    return xr.DataArray(
        np.asarray(values, dtype=float),
        dims=list(dims),
        name=name,
        attrs=_attrs(standard_name=standard_name, long_name=long_name or name, units=units, bounds=bounds),
    )


def _surface_pressure(ps: np.ndarray) -> xr.DataArray:
    return _term(
        "ps",
        ps,
        dims=("latitude", "longitude"),
        units="Pa",
        standard_name="surface_air_pressure",
        long_name="surface air pressure",
    )


def _data_variable(
    name: str,
    values: np.ndarray,
    standard_name: str,
    units: str,
    coordinate: str,
    *,
    long_name: str | None = None,
) -> xr.DataArray:
    """The atmospheric data variable (``t`` or ``q``) living on the levels."""
    return xr.DataArray(
        np.asarray(values, dtype=float),
        dims=["level", "latitude", "longitude"],
        name=name,
        attrs=_attrs(
            standard_name=standard_name,
            long_name=long_name or standard_name.replace("_", " "),
            units=units,
            coordinates=coordinate,
        ),
    )


def _global_attrs(*, title: str, source: str, note: str, license: str = ECMWF_LICENSE) -> dict:
    return {
        "Conventions": CF_VERSION,
        "title": title,
        "institution": "ECMWF",
        "source": source,
        "license": license,
        "note": note,
        "history": f"created by tests/data/scripts/{Path(__file__).name} with fixed seed {SEED}",
    }


def _dataset(variables: list[xr.DataArray], attrs: dict) -> xr.Dataset:
    """Assemble a Dataset; the vertical coordinate is an auxiliary coordinate of ``level``."""
    ds = xr.Dataset(attrs=attrs)
    for var in variables:
        if var.name in ds.variables:
            raise AssertionError(f"duplicate variable {var.name} in the builder")
        ds[var.name] = var
    ds = ds.assign_coords(
        level=_level_index(ds.sizes["level"]),
        latitude=(["latitude"], LAT, {"standard_name": "latitude", "units": "degrees_north"}),
        longitude=(["longitude"], LON, {"standard_name": "longitude", "units": "degrees_east"}),
    )
    return ds


# --------------------------------------------------------------------------------------
# the IFS 137-level hybrid (ap + b*ps) files
# --------------------------------------------------------------------------------------


def _read_ml137() -> xr.Dataset:
    if not DEV_ML137.exists():
        raise SystemExit(
            f"Missing input file: {DEV_ML137}\n"
            "parametric_hybrid_ap_137.nc is built from the git-ignored local file "
            "_dev/t_137ml.nc (ECMWF IFS 137-level export with ps all NaN). Restore it and run "
            "this script again; the script only reads it, it never modifies it."
        )
    # decode_times=False keeps the raw integer time variables and their attributes intact
    return xr.open_dataset(DEV_ML137, decode_times=False)


def _build_hybrid_ap_137(lenient: bool) -> xr.Dataset:
    """Copy of _dev/t_137ml.nc with a plausible ps, plus q and zs consistent with it."""
    with _read_ml137() as src:
        lat = np.asarray(src["latitude"], dtype=float)
        lon = np.asarray(src["longitude"], dtype=float)
        t = np.asarray(src["t"], dtype=float)[0, 0]  # (level, lat, lon), level 1 = model top
        ap = np.asarray(src["ap"], dtype=float)
        b = np.asarray(src["b"], dtype=float)
        t_dims = list(src["t"].dims)
        out = src.load().copy()

    orog, ps, zs = _orography_ps_zs(
        lat,
        lon,
        seed=11,
        max_orography=3800.0,
        ps_min=100500.0,
        ps_max=102500.0,
        surface_temperature=t[-1],
    )
    if not (50000.0 <= float(ps.min()) and float(ps.max()) <= 103000.0):  # pragma: no cover
        raise SystemExit(f"generated ps outside 50000-103000 Pa: {ps.min()} .. {ps.max()}")

    p = ap[:, None, None] + b[:, None, None] * ps[None, :]
    q = _specific_humidity(t, p)

    out["ps"] = _surface_pressure(ps)
    out["q"] = xr.DataArray(
        q[np.newaxis, np.newaxis, ...],
        dims=t_dims,
        name="q",
        attrs={
            "standard_name": "specific_humidity",
            "long_name": "Specific Humidity",
            "units": "kg kg-1",
            "coordinates": "hybrid",
        },
    )
    out["zs"] = xr.DataArray(
        zs,
        dims=["latitude", "longitude"],
        name="zs",
        attrs={"standard_name": "surface_geopotential", "long_name": "Surface geopotential", "units": "m2 s-2"},
    )

    note = (
        "Derived from the git-ignored local file _dev/t_137ml.nc (ECMWF IFS 137-level forecast "
        "export, whose ps was all NaN): all 137 levels and all original attributes are kept, and "
        "ps, q and zs are synthetic. zs is the surface geopotential (m2/s2) of a smooth analytic "
        "orography of 0-3800 m; ps is that orography reduced from a 100500-102500 Pa sea-level "
        "pressure with the dry hydrostatic equation using the lowest-level temperature, so ps and "
        "zs are consistent for a hydrostatic column (ps stays within 50000-103000 Pa); q follows "
        "the temperature and pressure of the column. hybrid = ap/p0 + b, ap/b = means of ap_bnds/"
        "b_bnds, so full levels are the midpoints of the interfaces. "
    )
    if lenient:
        note += (
            "LENIENT BOUNDS FORM (pre CF-1.7, as real Met Office UM files use): hybrid_bnds has no "
            "formula_terms attribute; instead each level-dependent formula term has its own bounds "
            "attribute (ap -> ap_bnds, b -> b_bnds) and ps and p0 have none. Everything else is "
            "identical to parametric_hybrid_ap_137.nc, so the two files must give the same result."
        )
        out["hybrid_bnds"].attrs.pop("formula_terms", None)
        out["ap"].attrs["bounds"] = "ap_bnds"
        out["b"].attrs["bounds"] = "b_bnds"
    else:
        note += (
            "STRICT BOUNDS FORM (CF 7.1.4): hybrid_bnds carries its own formula_terms attribute "
            "(ap: ap_bnds b: b_bnds ps: ps p0: p0). p0 and hybrid_bnds have no units attribute, "
            "which is CF-valid: a pressure term without units is to be read as Pa."
        )
    out.attrs = _global_attrs(
        title="CF atmosphere_hybrid_sigma_pressure_coordinate (ap + b*ps form), IFS 137 levels",
        source="ECMWF IFS 137-level forecast export (_dev/t_137ml.nc) with synthetic ps, q and zs",
        note=note,
    )
    return out


def build_hybrid_ap_137() -> xr.Dataset:
    return _build_hybrid_ap_137(lenient=False)


def build_hybrid_ap_137_lenient() -> xr.Dataset:
    return _build_hybrid_ap_137(lenient=True)


# --------------------------------------------------------------------------------------
# the a * p0 + b * ps hybrid file (IFS 91 levels)
# --------------------------------------------------------------------------------------


def _ifs_levels(nlev: str) -> tuple[np.ndarray, np.ndarray]:
    """IFS half-level A [Pa] and B [-] coefficients, ordered model top -> surface."""
    if not IFS_LEVELS_JSON.exists():  # pragma: no cover
        raise SystemExit(f"missing IFS level coefficient file: {IFS_LEVELS_JSON}")
    with open(IFS_LEVELS_JSON, encoding="utf-8") as f:
        data = json.load(f)
    A = np.array(data[nlev]["A"], dtype=float)
    B = np.array(data[nlev]["B"], dtype=float)
    assert len(A) == len(B) == int(nlev) + 1
    return A, B


def build_hybrid_a_p0() -> xr.Dataset:
    """atmosphere_hybrid_sigma_pressure_coordinate as a*p0 + b*ps, with p0 in hPa."""
    A_half, B_half = _ifs_levels("91")
    p0_si = 100000.0
    a_half = A_half / p0_si  # dimensionless
    a = _midpoints(a_half)
    b = _midpoints(B_half)

    _, ps, _ = _orography_ps_zs(LAT, LON, seed=17, max_orography=1800.0, ps_min=98000.0, ps_max=102500.0)
    p = a[:, None, None] * p0_si + b[:, None, None] * ps[None, :]
    t = _temperature(p)
    q = _specific_humidity(t, p)

    coord_terms = "a: a b: b ps: ps p0: p0"
    bounds_terms = "a: a_bnds b: b_bnds ps: ps p0: p0"
    return _dataset(
        [
            _data_variable("t", t, "air_temperature", "K", "lev"),
            _data_variable("q", q, "specific_humidity", "kg kg-1", "lev"),
            _vertical_coordinate(
                "lev",
                a + b,
                standard_name="atmosphere_hybrid_sigma_pressure_coordinate",
                positive="down",
                formula_terms=coord_terms,
                bounds="lev_bnds",
                long_name="hybrid sigma pressure coordinate a+b",
                computed_standard_name="air_pressure",
            ),
            _bounds_variable("lev_bnds", _as_bounds(a_half + B_half), units="1", formula_terms=bounds_terms),
            _term("a", a, units="1", long_name="'a' coefficient at full levels"),
            _term("b", b, units="1", long_name="'b' coefficient at full levels"),
            _term(
                "a_bnds",
                _as_bounds(a_half),
                dims=("level", "bnds"),
                units="1",
                long_name="'a' coefficient at half levels",
            ),
            _term(
                "b_bnds",
                _as_bounds(B_half),
                dims=("level", "bnds"),
                units="1",
                long_name="'b' coefficient at half levels",
            ),
            _surface_pressure(ps),
            _term(
                "p0",
                p0_si / UNITS["hPa"],
                dims=(),
                units="hPa",
                standard_name="reference_air_pressure_for_atmosphere_vertical_coordinate",
                long_name="reference pressure (NON-SI UNIT: hPa)",
            ),
        ],
        _global_attrs(
            title="CF atmosphere_hybrid_sigma_pressure_coordinate (a*p0 + b*ps form), IFS 91 levels",
            source="synthetic, IFS 91-level half-level A/B coefficients from earthkit-meteo conf",
            note=(
                "p = a*p0 + b*ps. a = A/p0 is dimensionless, so this form needs p0, which is written "
                "as 1000 hPa (non-SI unit) while ps is in Pa: readers must convert every dimensional "
                "term into SI before applying the formula. The full levels are the midpoints of the "
                "half-level bounds, so the file is also a valid hybrid (A/B) input. Levels are ordered "
                "model top -> surface, ps is orography-free-ish 98000-102500 Pa. A and B are the "
                "IFS 91-level coefficients shipped in earthkit/meteo/conf/ifs_levels_conf.json."
            ),
        ),
    )


# --------------------------------------------------------------------------------------
# the sigma files
# --------------------------------------------------------------------------------------


def _build_sigma(
    *,
    nlev: int,
    stretch: float = 1.0,
    ptop_hpa: float | None = 1.0,
    full: np.ndarray | None = None,
    half: np.ndarray | None = None,
    ps_value: float | None = None,
    seed: int = 23,
    title: str,
    note_extra: str = "",
) -> xr.Dataset:
    """atmosphere_sigma_coordinate: p = ptop + sigma * (ps - ptop)."""
    if half is None:
        half = (np.arange(nlev + 1, dtype=float) / nlev) ** stretch  # 0 at the top, 1 at the surface
        full = _midpoints(half)
    else:
        nlev = len(full)
    if ps_value is None:
        _, ps, _ = _orography_ps_zs(LAT, LON, seed=seed, max_orography=900.0, ps_min=99000.0, ps_max=102000.0)
    else:
        ps = np.full((len(LAT), len(LON)), float(ps_value), dtype=float)
    ptop_si = 0.0 if ptop_hpa is None else ptop_hpa * UNITS["hPa"]
    p = ptop_si + full[:, None, None] * (ps[None, :] - ptop_si)
    t = _temperature(p)

    ptop_part = "" if ptop_hpa is None else " ptop: ptop"
    variables: list[xr.DataArray] = [
        _data_variable("t", t, "air_temperature", "K", "sigma"),
        _vertical_coordinate(
            "sigma",
            full,
            standard_name="atmosphere_sigma_coordinate",
            positive="down",
            formula_terms=f"sigma: sigma ps: ps{ptop_part}",
            bounds="sigma_bnds",
            long_name="sigma coordinate",
            computed_standard_name="air_pressure",
        ),
        _bounds_variable(
            "sigma_bnds",
            _as_bounds(half),
            units="1",
            formula_terms=f"sigma: sigma_bnds ps: ps{ptop_part}",
            long_name="sigma at half levels",
        ),
        _surface_pressure(ps),
    ]
    # NOTE: sigma is both the vertical coordinate and its term, so it is not added twice.
    if ptop_hpa is not None:
        variables.append(
            _term(
                "ptop",
                ptop_hpa,
                dims=(),
                units="hPa",
                standard_name="air_pressure_at_top_of_atmosphere_model",
                long_name="pressure at the top of the model (NON-SI UNIT: hPa)",
            )
        )
    note = "p = ptop + sigma*(ps - ptop); the interfaces are the sigma_bnds variable. " + note_extra
    return _dataset(variables, _global_attrs(title=title, source="synthetic", note=note))


def build_sigma() -> xr.Dataset:
    """Sigma coordinate with ptop, written in hPa (non-SI unit)."""
    return _build_sigma(
        nlev=10,
        stretch=1.25,
        ptop_hpa=1.0,
        title="CF atmosphere_sigma_coordinate with ptop",
        note_extra=(
            "The full levels are the midpoints of the bounds, so this coordinate can also be read as "
            "hybrid A/B coefficients (A = ptop*(1-sigma), B = sigma). ptop is 1.0 hPa = 100 Pa and is "
            "written in hPa on purpose, ps is in Pa. Levels are ordered model top -> surface."
        ),
    )


def build_sigma_noptop() -> xr.Dataset:
    """Sigma coordinate whose formula_terms omit ptop (a term omitted from formula_terms is zero)."""
    return _build_sigma(
        nlev=6,
        stretch=1.0,
        ptop_hpa=None,
        title="CF atmosphere_sigma_coordinate without ptop",
        note_extra=(
            "There is no ptop variable in the file and formula_terms lists only sigma and ps, so the "
            "omitted term is zero: p = sigma * ps and the top interface has zero pressure. No p0 is "
            "needed either: a whole additive contribution that is absent needs none of its factors."
        ),
    )


def build_sigma_nonmid() -> xr.Dataset:
    """Sigma coordinate where the full levels are NOT the midpoints of the bounds."""
    return _build_sigma(
        nlev=2,
        full=np.array([0.2, 0.7]),
        half=np.array([0.0, 0.5, 1.0]),
        ps_value=100000.0,
        ptop_hpa=0.0,
        title="CF atmosphere_sigma_coordinate, full levels not the midpoints of the bounds",
        note_extra=(
            "sigma = [0.2, 0.7] with bounds [[0, 0.5], [0.5, 1]] and a uniform ps of 100000 Pa: the "
            "CF formula gives p = [20000, 70000] Pa at full levels, while the mean of the interface "
            "pressures [0, 50000, 100000] Pa would be [25000, 75000] Pa. A hybrid A/B reader that "
            "assumes midpoints would place the levels wrongly, so this file must be read with the CF "
            "formula; hybrid functions are expected to reject it. ptop is 0 Pa and is still listed."
        ),
    )


# --------------------------------------------------------------------------------------
# ln pressure and hybrid sigma ln pressure
# --------------------------------------------------------------------------------------


def build_ln_pressure() -> xr.Dataset:
    """atmosphere_ln_pressure_coordinate: p = p0 * exp(-lev), with no surface pressure term."""
    nlev = 8
    half = 10.0 * (1.0 - np.arange(nlev + 1, dtype=float) / nlev)  # model top (lev=10) -> surface (lev=0)
    full = _midpoints(half)
    p0_si = 100000.0
    p = np.broadcast_to(p0_si * np.exp(-full)[:, None, None], (nlev, len(LAT), len(LON)))
    t = _temperature(p)

    coord_terms = "p0: p0 lev: lev"
    # CF 7.1.4: the boundary variable names the half-level values, so lev: lev_bnds here
    bounds_terms = "p0: p0 lev: lev_bnds"
    return _dataset(
        [
            _data_variable("t", t, "air_temperature", "K", "lev"),
            _vertical_coordinate(
                "lev",
                full,
                standard_name="atmosphere_ln_pressure_coordinate",
                positive="up",
                formula_terms=coord_terms,
                bounds="lev_bnds",
                long_name="natural log of reference pressure over pressure",
                computed_standard_name="air_pressure",
            ),
            _bounds_variable(
                "lev_bnds", _as_bounds(half), units="1", formula_terms=bounds_terms, long_name="lev at half levels"
            ),
            _term(
                "p0",
                p0_si,
                dims=(),
                units="Pa",
                standard_name="reference_air_pressure_for_atmosphere_vertical_coordinate",
                long_name="reference pressure",
            ),
        ],
        _global_attrs(
            title="CF atmosphere_ln_pressure_coordinate",
            source="synthetic",
            note=(
                "p = p0*exp(-lev) with p0 = 100000 Pa and lev from 10 (model top, about 4.5 Pa) down to "
                "0 (surface, 100000 Pa). lev is the coordinate and its own term (lev: lev), so the "
                "coordinate variable carries the units and the bounds variable carries the half-level "
                "values, which its own formula_terms attribute names with lev: lev_bnds (CF 7.1.4). "
                "There is no ps term and no ps variable: the surface pressure is fixed by the "
                "coordinate. lev increases upward (positive = up) while the levels are ordered model "
                "top -> surface. Only p0 and lev are needed."
            ),
        ),
    )


def build_hybrid_sigma_ln_pressure() -> xr.Dataset:
    """atmosphere_hybrid_sigma_ln_pressure_coordinate: p = p0 * eta * (ps/p0)**b."""
    nlev = 12
    eta_min, rmin, rmax = 1.0e-3, 0.6, 1.5
    eta_half = np.exp(np.linspace(np.log(eta_min), 0.0, nlev + 1))  # top (eta_min) -> surface (1)
    eta = _midpoints(eta_half)

    def _b(eta_values: np.ndarray) -> np.ndarray:
        lam = np.log(eta_values / eta_min) / np.log(1.0 / eta_min)
        return lam ** (rmax - (rmax - rmin) * lam)

    b = _b(eta)
    b_half = _b(eta_half)

    p0_si = 100000.0
    _, ps, _ = _orography_ps_zs(LAT, LON, seed=31, max_orography=1500.0, ps_min=99000.0, ps_max=102000.0)
    p = p0_si * eta[:, None, None] * (ps[None, :] / p0_si) ** b[:, None, None]
    t = _temperature(p)
    q = _specific_humidity(t, p)

    coord_terms = "eta: eta b: b ps: ps p0: p0"
    bounds_terms = "eta: eta_bnds b: b_bnds ps: ps p0: p0"
    return _dataset(
        [
            _data_variable("t", t, "air_temperature", "K", "eta"),
            _data_variable("q", q, "specific_humidity", "kg kg-1", "eta"),
            _vertical_coordinate(
                "eta",
                eta,
                standard_name="atmosphere_hybrid_sigma_ln_pressure_coordinate",
                positive="down",
                formula_terms=coord_terms,
                bounds="eta_bnds",
                long_name="hybrid sigma log-pressure coordinate",
                computed_standard_name="air_pressure",
            ),
            _bounds_variable(
                "eta_bnds",
                _as_bounds(eta_half),
                units="1",
                formula_terms=bounds_terms,
                long_name="eta at half levels",
            ),
            _term("b", b, units="1", long_name="'b' coefficient at full levels"),
            _term(
                "b_bnds",
                _as_bounds(b_half),
                dims=("level", "bnds"),
                units="1",
                long_name="'b' coefficient at half levels",
            ),
            _surface_pressure(ps),
            _term(
                "p0",
                p0_si,
                dims=(),
                units="Pa",
                standard_name="reference_air_pressure_for_atmosphere_vertical_coordinate",
                long_name="reference pressure",
            ),
        ],
        _global_attrs(
            title="CF atmosphere_hybrid_sigma_ln_pressure_coordinate",
            source="synthetic",
            note=(
                "p = p0*eta*(ps/p0)**b with eta from 1e-3 (model top, about 100 Pa) to 1 (surface, where "
                "b = 1 and p = ps exactly). b follows the CF text: lambda = ln(eta/eta_min)/ln(1/eta_min), "
                "r = rmax - (rmax - rmin)*lambda, b = lambda**r, with rmin=0.6 and rmax=1.5 (Girard et al. "
                "2014, doi:10.1175/MWR-D-13-00255.1). eta is the coordinate and its own term. The formula "
                "is not linear in the terms, so the full-level pressures are NOT the means of the "
                "interface pressures even though the full-level terms are the midpoints of the half-level "
                "terms: this coordinate always needs the CF formula. q is included for hydrostatic height "
                "integration. Levels are ordered model top -> surface."
            ),
        ),
    )


# --------------------------------------------------------------------------------------
# height-based coordinates
# --------------------------------------------------------------------------------------


def build_sleve() -> xr.Dataset:
    """atmosphere_sleve_coordinate: z = a*ztop + b1*zsurf1 + b2*zsurf2."""
    nlev = 8
    s_half = 1.0 - (np.arange(nlev + 1, dtype=float) / nlev) ** 1.1  # surface (s=1) -> top (s=0)

    def _coeffs(s: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return 1.0 - s, s, s**3

    a_half, b1_half, b2_half = _coeffs(s_half)
    a, b1, b2 = _coeffs(_midpoints(s_half))

    ztop_km = 60.0
    ztop = ztop_km * UNITS["km"]
    zsurf1 = 2600.0 * _smooth(LAT, LON, seed=41)
    zsurf2 = 350.0 * _smooth(LAT, LON, seed=43)
    # this file is ordered SURFACE -> top
    z = a[:, None, None] * ztop + b1[:, None, None] * zsurf1[None, :] + b2[:, None, None] * zsurf2[None, :]
    t = np.clip(288.0 - 0.0065 * z, 215.0, 300.0)

    coord_terms = "a: a b1: b1 b2: b2 ztop: ztop zsurf1: zsurf1 zsurf2: zsurf2"
    bounds_terms = "a: a_bnds b1: b1_bnds b2: b2_bnds ztop: ztop zsurf1: zsurf1 zsurf2: zsurf2"
    return _dataset(
        [
            _data_variable("t", t, "air_temperature", "K", "a"),
            _vertical_coordinate(
                "a",
                a,
                standard_name="atmosphere_sleve_coordinate",
                positive="up",
                formula_terms=coord_terms,
                bounds="a_bnds",
                units="1",
                long_name="SLEVE coordinate a",
                computed_standard_name="altitude",
            ),
            _bounds_variable(
                "a_bnds", _as_bounds(a_half), units="1", formula_terms=bounds_terms, long_name="a at half levels"
            ),
            _term("b1", b1, units="1", long_name="SLEVE coefficient b1 at full levels"),
            _term(
                "b1_bnds",
                _as_bounds(b1_half),
                dims=("level", "bnds"),
                units="1",
                long_name="SLEVE coefficient b1 at half levels",
            ),
            _term("b2", b2, units="1", long_name="SLEVE coefficient b2 at full levels"),
            _term(
                "b2_bnds",
                _as_bounds(b2_half),
                dims=("level", "bnds"),
                units="1",
                long_name="SLEVE coefficient b2 at half levels",
            ),
            _term(
                "ztop",
                ztop_km,
                dims=(),
                units="km",
                standard_name="altitude_at_top_of_atmosphere_model",
                long_name="height of the top of the model (NON-SI UNIT: km)",
            ),
            _term(
                "zsurf1",
                zsurf1,
                dims=("latitude", "longitude"),
                units="m",
                long_name="large-scale component of the surface altitude",
            ),
            _term(
                "zsurf2",
                zsurf2,
                dims=("latitude", "longitude"),
                units="m",
                long_name="small-scale component of the surface altitude",
            ),
        ],
        _global_attrs(
            title="CF atmosphere_sleve_coordinate",
            source="synthetic",
            note=(
                "z = a*ztop + b1*zsurf1 + b2*zsurf2 with s = 1-a: at the surface a=0 and b1=b2=1, so z is "
                "the sum of the two topography components; at the top a=1 and b1=b2=0, so z=ztop. b2 "
                "decreases as s**3, damping the small-scale topography faster, as SLEVE does. a is the "
                "coordinate and its own term (a: a), like the hybrid height coordinate of the UM files. "
                "Levels are ordered SURFACE -> top and positive = up, so this file also tests the reverse "
                "level order. ztop is 60 km written in km (non-SI unit); zsurf1 (0-2600 m) and zsurf2 "
                "(0-350 m) have no CF standard name and are in metres. There is no pressure term: the "
                "coordinate gives height only. There is no ps variable."
            ),
        ),
    )


def _colpex_source() -> Path:
    """Cached copy of the iris-test-data COLPEX file, downloaded only when it is missing."""
    SOURCE_DIR.mkdir(parents=True, exist_ok=True)
    cached = SOURCE_DIR / COLPEX_NAME
    if not cached.exists():
        print(f"cached input missing: downloading {COLPEX_URL}")
        try:
            with urllib.request.urlopen(COLPEX_URL, timeout=120) as response:  # fixed https URL
                payload = response.read()
        except (urllib.error.URLError, OSError) as e:
            raise SystemExit(
                f"Cannot build the hybrid height files: {cached} is missing and downloading\n"
                f"  {COLPEX_URL}\nfailed ({e}).\n"
                f"Fetch that file manually and save it as {cached} (expected SHA256 "
                f"{COLPEX_SHA256}), then run this script again."
            ) from e
        digest = hashlib.sha256(payload).hexdigest()
        if digest != COLPEX_SHA256:
            raise SystemExit(
                f"downloaded {COLPEX_NAME} has SHA256 {digest}, expected {COLPEX_SHA256}. The upstream "
                "file changed: check its content and licence before updating the pinned value in "
                "this script"
            )
        cached.write_bytes(payload)
    digest = hashlib.sha256(cached.read_bytes()).hexdigest()
    if digest != COLPEX_SHA256:
        raise SystemExit(f"cached {cached} has SHA256 {digest}, expected {COLPEX_SHA256}; delete it to re-download")
    return cached


def _colpex_subset() -> xr.Dataset:
    """Subset of the real Met Office UM (COLPEX) file: 1 time, all 10 levels, 24 x 24 points."""
    lat_slice, lon_slice, size = 10, 30, 24
    with xr.open_dataset(_colpex_source(), decode_times=False) as src:
        sub = src.isel(
            time=slice(0, 1),
            model_level_number=slice(None),
            grid_latitude=slice(lat_slice, lat_slice + size),
            grid_longitude=slice(lon_slice, lon_slice + size),
        ).load()
    # the source cell-boundary variables of the horizontal grid are dropped to keep the file small
    sub = sub.drop_vars(["grid_latitude_bnds", "grid_longitude_bnds"])
    # ... and with them the attributes pointing at them, which would otherwise dangle
    for name in ("grid_latitude", "grid_longitude"):
        sub[name].attrs.pop("bounds", None)
    out = sub.copy()
    out.attrs["Conventions"] = CF_VERSION
    out.attrs["license"] = COLPEX_LICENSE
    out.attrs["attribution"] = (
        "Contains data derived from the Met Office Unified Model COLPEX case study "
        "(Unified Model 7.04); British Crown Copyright, made available under the Open "
        "Government Licence v3.0."
    )
    out.attrs["source"] = (
        f"Subset (1 time step, all 10 levels, grid_latitude {lat_slice}:{lat_slice + size} x "
        f"grid_longitude {lon_slice}:{lon_slice + size} of the original 83 x 83) of "
        f"https://github.com/SciTools/iris-test-data test_data/NetCDF/testing/{COLPEX_NAME}"
    )
    out.attrs["history"] = (
        f"subset of {COLPEX_NAME} (SHA256 {COLPEX_SHA256}) by tests/data/scripts/{Path(__file__).name}"
    )
    out.attrs["title"] = "CF atmosphere_hybrid_height_coordinate (Met Office UM COLPEX subset)"
    out.attrs["note"] = (
        "Real model data: coordinate values, coefficients, theta and the attributes of the source "
        "file are unchanged, except that the horizontal cell-boundary variables "
        "grid_latitude_bnds/grid_longitude_bnds and the bounds attributes pointing at them were "
        "dropped to keep the file small and Conventions "
        "was updated. The grid is a rotated pole (grid_mapping rotated_latitude_longitude) and "
        "surface_altitude is dimensioned (grid_longitude, grid_latitude), transposed with respect to "
        "theta, as in the source. Model levels are ordered surface -> top (positive = up). "
    )
    return out


def build_hybrid_height() -> xr.Dataset:
    """Real UM hybrid height data (COLPEX subset), completed with the CF 7.1.4 bounds terms."""
    out = _colpex_subset()
    out["level_height_bnds"].attrs["formula_terms"] = "a: level_height_bnds b: sigma_bnds orog: surface_altitude"
    out.attrs["note"] += (
        "STRICT BOUNDS FORM (CF 7.1.4): formula_terms was ADDED to the boundary variable "
        "level_height_bnds, which the source file does not have. Note the UM convention that the 'a' "
        "term is the vertical coordinate variable itself (a: level_height, units m), so at half "
        "levels a is level_height_bnds, and the 'b' term is the dimensionless sigma with its own "
        "sigma_bnds. The full levels are NOT the midpoints of the bounds (real data): level 1 has "
        "a = 5 m between the interfaces 0 and 13.33 m."
    )
    return out


def build_hybrid_height_lenient() -> xr.Dataset:
    """Real UM hybrid height data (COLPEX subset) in the source file's lenient bounds form."""
    out = _colpex_subset()
    out.attrs["Conventions"] = "CF-1.5"  # as in the source file
    out.attrs["title"] = "CF atmosphere_hybrid_height_coordinate (COLPEX, lenient bounds form)"
    out.attrs["note"] += (
        "LENIENT BOUNDS FORM, exactly as the source file: level_height_bnds has no formula_terms "
        "attribute, and each level-dependent term carries its own bounds attribute instead "
        "(level_height -> level_height_bnds, sigma -> sigma_bnds); orog (surface_altitude) has none. "
        "Conventions is left at the CF version of the source file."
    )
    return out


# --------------------------------------------------------------------------------------
# registry: file name -> builder and the checks to run on it
# --------------------------------------------------------------------------------------

FILES: dict[str, dict] = {
    "parametric_hybrid_ap_137.nc": dict(
        builder=build_hybrid_ap_137,
        standard_name="atmosphere_hybrid_sigma_pressure_coordinate",
        lenient=False,
        kind="pressure",
        expected=None,
    ),
    "parametric_hybrid_ap_137_lenient.nc": dict(
        builder=build_hybrid_ap_137_lenient,
        standard_name="atmosphere_hybrid_sigma_pressure_coordinate",
        lenient=True,
        kind="pressure",
        expected=None,
    ),
    "parametric_hybrid_a_p0.nc": dict(
        builder=build_hybrid_a_p0,
        standard_name="atmosphere_hybrid_sigma_pressure_coordinate",
        lenient=False,
        kind="pressure",
        expected=None,
    ),
    "parametric_sigma.nc": dict(
        builder=build_sigma,
        standard_name="atmosphere_sigma_coordinate",
        lenient=False,
        kind="pressure",
        expected=None,
    ),
    "parametric_sigma_noptop.nc": dict(
        builder=build_sigma_noptop,
        standard_name="atmosphere_sigma_coordinate",
        lenient=False,
        kind="pressure",
        expected=None,
    ),
    "parametric_sigma_nonmid.nc": dict(
        builder=build_sigma_nonmid,
        standard_name="atmosphere_sigma_coordinate",
        lenient=False,
        kind="pressure",
        # the plan's regression numbers: ps = 100000 Pa, ptop = 0, sigma = [0.2, 0.7]
        expected=[20000.0, 70000.0],
        expected_interfaces=[0.0, 50000.0, 100000.0],
    ),
    "parametric_ln_pressure.nc": dict(
        builder=build_ln_pressure,
        standard_name="atmosphere_ln_pressure_coordinate",
        lenient=False,
        kind="pressure",
        expected=None,
    ),
    "parametric_hybrid_sigma_ln_pressure.nc": dict(
        builder=build_hybrid_sigma_ln_pressure,
        standard_name="atmosphere_hybrid_sigma_ln_pressure_coordinate",
        lenient=False,
        kind="pressure",
        expected=None,
    ),
    "parametric_sleve.nc": dict(
        builder=build_sleve,
        standard_name="atmosphere_sleve_coordinate",
        lenient=False,
        kind="height",
        expected=None,
    ),
    "parametric_hybrid_height.nc": dict(
        builder=build_hybrid_height,
        standard_name="atmosphere_hybrid_height_coordinate",
        lenient=False,
        kind="height",
        expected=None,
    ),
    "parametric_hybrid_height_lenient.nc": dict(
        builder=build_hybrid_height_lenient,
        standard_name="atmosphere_hybrid_height_coordinate",
        lenient=True,
        kind="height",
        expected=None,
    ),
}


# --------------------------------------------------------------------------------------
# self checks on the written files
# --------------------------------------------------------------------------------------


#: one "keyword: variable" pair of a CF formula_terms string, in either spelling
_FORMULA_TERM = re.compile(r"([A-Za-z_][A-Za-z0-9_.]*)\s*:\s*([A-Za-z_][A-Za-z0-9_.]*)")


def _parse_formula_terms(text: str) -> dict[str, str]:
    """Split a CF ``formula_terms`` string into ``{keyword: variable name}``.

    Both the usual spelling, "ap: ap_bnds b: b_bnds", and the compact "ap:ap_bnds" are read.
    The two names around each colon are matched as a pair, which is what keeps the keyword of
    a term and its variable name from being taken for two separate terms. Text that is not a
    pair becomes a term with an empty variable name, so that the caller reports it as missing.
    """
    terms: dict[str, str] = {}
    pos = 0
    for match in _FORMULA_TERM.finditer(text):
        if leftover := text[pos : match.start()].strip():
            terms[leftover] = ""
        key, var = match.groups()
        terms[key] = var
        pos = match.end()
    if leftover := text[pos:].strip():
        terms[leftover] = ""
    return terms


#: CF term keywords classified by quantity, per coordinate (the same classification the
#: implementation uses to convert every dimensional term into SI).
TERM_KIND = {
    "atmosphere_ln_pressure_coordinate": {"p0": "pressure", "lev": "dimensionless"},
    "atmosphere_sigma_coordinate": {"sigma": "dimensionless", "ps": "pressure", "ptop": "pressure"},
    "atmosphere_hybrid_sigma_pressure_coordinate": {
        "a": "dimensionless",
        "ap": "pressure",
        "b": "dimensionless",
        "ps": "pressure",
        "p0": "pressure",
    },
    "atmosphere_hybrid_sigma_ln_pressure_coordinate": {
        "eta": "dimensionless",
        "b": "dimensionless",
        "ps": "pressure",
        "p0": "pressure",
    },
    "atmosphere_hybrid_height_coordinate": {"a": "height", "b": "dimensionless", "orog": "height"},
    "atmosphere_sleve_coordinate": {
        "a": "dimensionless",
        "b1": "dimensionless",
        "b2": "dimensionless",
        "ztop": "height",
        "zsurf1": "height",
        "zsurf2": "height",
    },
}
#: unit -> the quantity it measures, for the units that appear in these files
UNIT_KIND = {"Pa": "pressure", "hPa": "pressure", "m": "height", "km": "height", "1": "dimensionless"}
#: unit to assume when a term has no units attribute (CF allows it; xarray also drops the
#: units of a variable that is referenced by a "bounds" attribute)
DEFAULT_UNIT = {"pressure": "Pa", "height": "m", "dimensionless": "1"}


def _term_values(ds: xr.Dataset, name: str, key: str, level_dim: str, standard_name: str) -> np.ndarray | None:
    """SI values of a term variable, reduced to one grid column.

    Scalars stay scalars, level-dependent terms stay (nlev,) or (nlev, 2), and a surface
    term is replaced by the first value of its column so that everything broadcasts.
    """
    if name not in ds.variables:
        return None
    var = ds[name]
    kind = TERM_KIND[standard_name].get(key, "dimensionless")
    units = var.attrs.get("units")
    if units is None:
        units = DEFAULT_UNIT[kind]
    values = np.asarray(var, dtype=float) * UNITS[units]
    if set(var.dims) <= {level_dim, "bnds"}:
        return values
    return values.reshape(-1)[0]


def _half_terms(ds: xr.Dataset, terms: dict[str, str], bounds_terms: dict[str, str] | None) -> dict[str, str]:
    """The term variable names that hold half-level values.

    With the strict form these are the variables named in the ``formula_terms`` attribute of
    the boundary variable; with the lenient form they are the variables named in the
    ``bounds`` attribute of each term, falling back to the term itself for the surface and
    scalar terms (ps, p0, orog ...), which have no half-level values.
    """
    if bounds_terms is not None:
        return bounds_terms
    half = {}
    for key, var in terms.items():
        if var in ds.variables:
            var = ds[var].attrs.get("bounds", var)
        half[key] = var
    return half


def _interface_profile(values: np.ndarray) -> np.ndarray:
    """Flatten (nlev, 2) contiguous interface values into a 1-D profile of nlev+1 values."""
    values = np.asarray(values, dtype=float)
    if values.ndim == 2 and values.shape[1] == 2:
        return np.concatenate([values[:, 0], [values[-1, 1]]])
    return values.ravel()


def _formula(ds: xr.Dataset, standard_name: str, terms: dict[str, str], level_dim: str) -> np.ndarray | None:
    """Evaluate a CF Appendix D formula from the term variables of ``ds``, or None."""
    values = {}
    for key, var in terms.items():
        value = _term_values(ds, var, key, level_dim, standard_name)
        if value is None:
            return None
        values[key] = value
    return _cf_formula(standard_name, values)


def _cf_formula(standard_name: str, terms: dict[str, np.ndarray]) -> np.ndarray:
    if standard_name == "atmosphere_ln_pressure_coordinate":
        return terms["p0"] * np.exp(-terms["lev"])
    if standard_name == "atmosphere_sigma_coordinate":
        ptop = terms.get("ptop", np.zeros(()))
        return ptop + terms["sigma"] * (terms["ps"] - ptop)
    if standard_name == "atmosphere_hybrid_sigma_pressure_coordinate":
        b = terms.get("b", np.zeros(()))
        ps = terms.get("ps", np.zeros(()))
        if "ap" in terms:
            return terms["ap"] + b * ps
        return terms.get("a", np.zeros(())) * terms.get("p0", np.zeros(())) + b * ps
    if standard_name == "atmosphere_hybrid_sigma_ln_pressure_coordinate":
        return terms["p0"] * terms["eta"] * (terms["ps"] / terms["p0"]) ** terms["b"]
    if standard_name == "atmosphere_hybrid_height_coordinate":
        return terms.get("a", np.zeros(())) + terms.get("b", np.zeros(())) * terms.get("orog", np.zeros(()))
    if standard_name == "atmosphere_sleve_coordinate":
        return (
            terms.get("a", np.zeros(())) * terms["ztop"]
            + terms.get("b1", np.zeros(())) * terms["zsurf1"]
            + terms.get("b2", np.zeros(())) * terms["zsurf2"]
        )
    raise AssertionError(f"unhandled standard_name {standard_name}")


def _check_file(name: str, spec: dict) -> list[str]:
    """Reopen a written file and check its CF structure and the values of its formula.

    The structure is read from the raw file (``decode_cf=False``), because xarray consumes
    the ``formula_terms`` attributes while decoding. A second pass with
    ``decode_coords="all"`` checks that the terms are attached to the data variable.
    """
    problems: list[str] = []
    path = OUT_DIR / name
    size = path.stat().st_size
    if size >= MAX_BYTES:
        problems.append(f"size {size} bytes is not below {MAX_BYTES}")

    with xr.open_dataset(path, decode_cf=False) as ds:
        vertical = [
            var
            for var in ds.variables
            if ds[var].attrs.get("standard_name") in VERTICAL_STANDARD_NAMES and "formula_terms" in ds[var].attrs
        ]
        if len(vertical) != 1:
            return problems + [f"expected exactly 1 parametric vertical coordinate, found {vertical}"]
        coord_name = vertical[0]
        coord = ds[coord_name]
        standard_name = coord.attrs["standard_name"]
        if standard_name != spec["standard_name"]:
            problems.append(f"standard_name {standard_name} != {spec['standard_name']}")
        level_dim = coord.dims[0]
        nlev = coord.sizes[level_dim]

        data_vars = [
            var
            for var in ds.data_vars
            if ds[var].attrs.get("standard_name") in ("air_temperature", "air_potential_temperature")
            and level_dim in ds[var].dims
        ]
        if not data_vars:
            return problems + ["no temperature data variable on the vertical dimension"]
        data = ds[data_vars[0]]
        grid = sorted(
            (
                ds.sizes[dim]
                for dim in data.dims
                if dim not in (level_dim, "bnds") and dim in ds.variables and ds[dim].ndim == 1
            ),
            reverse=True,
        )
        grid = [n for n in grid if n > 1]
        if len(grid) < 2 or grid[-1] < 2 or grid[0] < 3:
            problems.append(f"horizontal grid {grid} is smaller than 2 x 3")

        terms = _parse_formula_terms(coord.attrs["formula_terms"])
        for key, var in terms.items():
            if var not in ds.variables:
                problems.append(f"formula term {key}: {var} is missing")
                continue
            kind = TERM_KIND[standard_name].get(key)
            declared = ds[var].attrs.get("units")
            if kind is None:
                problems.append(f"formula term {key} is not expected for {standard_name}")
            elif declared is not None and UNIT_KIND.get(declared) not in (None, kind):
                problems.append(f"formula term {key}: {var} has units {declared}, expected a {kind}")
            surface_term = bool(set(ds[var].dims) - {level_dim, "bnds"})
            if surface_term and declared is None:
                problems.append(f"surface term {key}: {var} has no units")

        bounds_name = coord.attrs.get("bounds")
        if not bounds_name or bounds_name not in ds.variables:
            problems.append(f"bounds variable {bounds_name!r} of {coord_name} not found")
            return problems
        bounds = ds[bounds_name]
        if set(bounds.dims) != {level_dim, "bnds"}:
            problems.append(f"bounds variable {bounds_name} has dims {bounds.dims}")
        bvals = np.asarray(bounds, dtype=float)
        if bvals.shape != (nlev, 2):
            problems.append(f"bounds variable {bounds_name} has shape {bvals.shape}, expected {(nlev, 2)}")
        elif nlev > 1 and not np.allclose(bvals[1:, 0], bvals[:-1, 1]):
            problems.append(f"bounds of {coord_name} are not contiguous (CF 7.1.1)")

        bterms = _parse_formula_terms(bounds.attrs["formula_terms"]) if "formula_terms" in bounds.attrs else None
        if spec["lenient"]:
            if bterms is not None:
                problems.append(f"{bounds_name} must not have formula_terms in the lenient variant")
            for key, var in terms.items():
                if var not in ds.variables:
                    continue
                level_dependent = ds[var].dims == (level_dim,)
                has_bounds = "bounds" in ds[var].attrs
                if level_dependent and not has_bounds:
                    problems.append(f"lenient form needs a bounds attribute on level-dependent term {key}: {var}")
                if not level_dependent and has_bounds:
                    problems.append(f"unexpected bounds attribute on term {key}: {var}")
        elif bterms is None:
            problems.append(f"CF 7.1.4: bounds variable {bounds_name} has no formula_terms")
        else:
            if set(bterms) != set(terms):
                problems.append(f"bounds formula terms {sorted(bterms)} != {sorted(terms)}")
            for key, var in bterms.items():
                if var not in ds.variables:
                    problems.append(f"bounds formula term {key}: {var} is missing")
                    continue
                full_var = terms.get(key)
                # a term that varies with the level must have half-level values of its own here;
                # a surface or scalar term (ps, p0, orog ...) is simply repeated
                level_dependent = full_var in ds.variables and set(ds[full_var].dims) == {level_dim}
                if level_dependent and set(ds[var].dims) != {level_dim, "bnds"}:
                    problems.append(
                        f"CF 7.1.4: bounds formula term {key}: {var} is not dimensioned "
                        f"{(level_dim, 'bnds')} like the half levels it should hold"
                    )

        # the formula, evaluated on one grid column, at full and at half levels
        try:
            full = _formula(ds, standard_name, terms, level_dim)
            interfaces = _formula(ds, standard_name, _half_terms(ds, terms, bterms), level_dim)
        except (KeyError, ValueError, TypeError) as error:
            # the terms of a broken file cannot be combined into a formula
            problems.append(f"the formula cannot be evaluated from the terms in the file: {error}")
            return problems
        if full is None or interfaces is None:
            problems.append("the formula cannot be evaluated: a term variable is missing")
            return problems
        full = np.asarray(full, dtype=float).ravel()
        interfaces = _interface_profile(interfaces)
        if full.size != nlev:
            problems.append(f"the formula gives {full.size} full-level values, expected {nlev}")
        if interfaces.size != nlev + 1:
            problems.append(f"the formula gives {interfaces.size} interface values, expected {nlev + 1}")
        for label, values in (("full levels", full), ("half levels", interfaces)):
            if values.size and np.any(values < 0.0):
                problems.append(f"the formula gives negative {label}: min {values.min()}")
            if values.size > 1 and not (np.all(np.diff(values) >= 0) or np.all(np.diff(values) <= 0)):
                problems.append(f"{label} are not monotonic along {level_dim}: {values}")
        if full.size and np.any(full <= 0.0):
            problems.append(f"the formula gives non-positive values at full levels: {full}")
        if spec["kind"] == "pressure" and full.size and (full.max() > 120000.0 or full.min() < 1.0):
            problems.append(f"implausible pressures {full.min()} .. {full.max()} Pa")
        if spec["kind"] == "height" and full.size and (full.max() > 70000.0 or full.min() < 0.0):
            problems.append(f"implausible heights {full.min()} .. {full.max()} m")
        if spec.get("expected") is not None and not np.allclose(full, spec["expected"], rtol=0.0, atol=1e-6):
            problems.append(f"full-level values {full} != expected {spec['expected']}")
        if spec.get("expected_interfaces") is not None and not np.allclose(
            interfaces, spec["expected_interfaces"], rtol=0.0, atol=1e-6
        ):
            problems.append(f"interface values {interfaces} != expected {spec['expected_interfaces']}")

    # second pass: xarray must attach the full-level terms to the data variable
    with xr.open_dataset(path, decode_coords="all") as dec:
        for key, var in terms.items():
            if var not in dec.variables:
                problems.append(f"decode_coords=all: term {key}: {var} is not in the dataset")
            elif set(dec[var].dims) <= set(dec[data_vars[0]].dims) and var not in dec[data_vars[0]].coords:
                problems.append(f"decode_coords=all: term {key}: {var} is not a coordinate of {data_vars[0]}")
    return problems


def _check_ml137() -> list[str]:
    """Check ps / q / zs consistency of the two IFS 137-level files."""
    problems: list[str] = []
    for name in ("parametric_hybrid_ap_137.nc", "parametric_hybrid_ap_137_lenient.nc"):
        with xr.open_dataset(OUT_DIR / name) as ds:
            ps = np.asarray(ds["ps"], dtype=float)
            zs = np.asarray(ds["zs"], dtype=float)
            q = np.asarray(ds["q"], dtype=float)
            if ps.shape != (7, 12):
                problems.append(f"{name}: unexpected ps shape {ps.shape}")
            if not (50000.0 <= ps.min() and ps.max() <= 103000.0):
                problems.append(f"{name}: ps {ps.min()} .. {ps.max()} outside 50000-103000 Pa")
            if np.any(np.isnan(ps)):
                problems.append(f"{name}: ps still contains NaN")
            orog = _geometric_height_from_geopotential(zs)
            if not (0.0 <= orog.min() and orog.max() <= 3801.0):
                problems.append(f"{name}: zs implies orography {orog.min()} .. {orog.max()} m")
            if q.shape != np.asarray(ds["t"]).shape:
                problems.append(f"{name}: q shape {q.shape} != t shape {ds['t'].shape}")
            if not (0.0 < q.min() and q.max() < 0.03):
                problems.append(f"{name}: implausible q {q.min()} .. {q.max()}")
            if len(ds["level"]) != 137:
                problems.append(f"{name}: expected all 137 levels, found {len(ds['level'])}")
    return problems


def _check_strict_equals_lenient() -> list[str]:
    """The lenient variants must carry exactly the same numbers as the strict ones."""
    problems: list[str] = []
    pairs = [
        ("parametric_hybrid_ap_137.nc", "parametric_hybrid_ap_137_lenient.nc"),
        ("parametric_hybrid_height.nc", "parametric_hybrid_height_lenient.nc"),
    ]
    for strict_name, lenient_name in pairs:
        with xr.open_dataset(OUT_DIR / strict_name) as a, xr.open_dataset(OUT_DIR / lenient_name) as b:
            for var in a.variables:
                if var not in b.variables:
                    problems.append(f"{lenient_name}: variable {var} is missing")
                    continue
                left = np.asarray(a[var])
                right = np.asarray(b[var])
                if left.shape != right.shape:
                    problems.append(f"{lenient_name}: variable {var} has shape {right.shape}, not {left.shape}")
                elif left.dtype.kind == "f" and not np.allclose(left, right, equal_nan=True, rtol=0.0, atol=0.0):
                    problems.append(f"{lenient_name}: variable {var} differs from {strict_name}")
                elif left.dtype.kind != "f" and not np.array_equal(left, right):
                    problems.append(f"{lenient_name}: variable {var} differs from {strict_name}")
    return problems


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------


def write_all(out_dir: Path = OUT_DIR) -> list[tuple[str, int]]:
    """Build every file and write it; return the list of (name, size)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    written: list[tuple[str, int]] = []
    for name, spec in FILES.items():
        ds = spec["builder"]()
        target = out_dir / name
        ds.to_netcdf(target, engine="netcdf4")
        ds.close()
        written.append((name, target.stat().st_size))
    return written


def main() -> int:
    print(f"writing {len(FILES)} files to {OUT_DIR}")
    written = write_all()
    for name, size in written:
        print(f"  {name:44s} {size:9,d} bytes")

    problems: list[str] = []
    for name, spec in FILES.items():
        problems += [f"{name}: {problem}" for problem in _check_file(name, spec)]
    problems += _check_ml137()
    problems += _check_strict_equals_lenient()

    for path in sorted(OUT_DIR.glob("parametric_*.nc")):
        if path.name not in FILES:
            problems.append(f"{path.name}: file is not produced by this script")

    if problems:
        print("\nCHECKS FAILED:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
