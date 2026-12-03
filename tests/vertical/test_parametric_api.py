# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges or immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

"""Tests of the public API of the CF parametric vertical levels.

Every new function of :mod:`earthkit.meteo.vertical` is called with the three kinds of input it
supports -- a mapping of CF formula terms (array-like), an xarray Dataset or DataArray and a
FieldList -- and its result is compared with the result of the backend function it must be routed
to, called with the same arguments: the public function only dispatches, so the two must agree.
A few values are also checked against the CF formulas computed with NumPy. The auto-read of the CF
metadata by the hybrid functions for xarray input, and one error case per routing branch, are
checked here as well.

The netCDF inputs are the files of ``tests/data/scripts/make_parametric_nc.py`` and the GRIB ones
the files of ``tests/data/scripts/make_parametric_grib.py`` (see their notes for their content).
"""

import numpy as np
import pytest

from earthkit.meteo.utils.testing import NO_EKD, NO_XARRAY, get_test_data
from earthkit.meteo.vertical import (
    geopotential_on_hybrid_levels,
    geopotential_on_parametric_levels,
    height_on_hybrid_levels,
    height_on_parametric_levels,
    interpolate_hybrid_to_height_levels,
    interpolate_hybrid_to_pressure_levels,
    interpolate_parametric_to_height_levels,
    interpolate_parametric_to_pressure_levels,
    pressure_on_hybrid_levels,
    pressure_on_parametric_levels,
    relative_geopotential_thickness_on_hybrid_levels,
    relative_geopotential_thickness_on_parametric_levels,
)

SN_SIGMA = "atmosphere_sigma_coordinate"
SN_HYBRID_SP = "atmosphere_hybrid_sigma_pressure_coordinate"
SN_HYBRID_H = "atmosphere_hybrid_height_coordinate"

# a CF sigma coordinate with two full levels: p = sigma * ps, the interfaces at sigma 0, 0.5, 1
SIGMA = {"sigma": [0.2, 0.7], "ps": 1e5}
SIGMA_HALF = {"sigma": [0.0, 0.5, 1.0]}
P_FULL = [2e4, 7e4]
P_HALF = [0.0, 5e4, 1e5]

# the same coordinate with its full levels at the midpoints of the layers: the hydrostatic
# integration of the height functions refuses the other one, and its pressure is the one of a
# hybrid coordinate with A = 0 and B = [0, 0.5, 1]
SIGMA_MID = {"sigma": [0.25, 0.75], "ps": 1e5}
SIGMA_MID_HALF = {"sigma": [0.0, 0.5, 1.0]}
A_HYBRID_OF_SIGMA = np.zeros(3)
B_HYBRID_OF_SIGMA = np.array([0.0, 0.5, 1.0])

# a CF hybrid height coordinate with two full levels: z = a + b * orog, above ground [950, 500]
HYBRID_HEIGHT = {"a": [1000.0, 500.0], "b": [0.5, 1.0], "orog": 100.0}
H_FULL = [950.0, 500.0]
HYBRID_HEIGHT_HALF = {"a": [1100.0, 600.0, 100.0], "b": [0.5, 0.9, 1.0]}
H_HALF_SEA = [1150.0, 690.0, 200.0]

T = [280.0, 260.0]
Q = [1e-3, 5e-4]

# the half-level coefficients of the synthetic hybridPressure (119) GRIB file
A_119 = np.array([0.0, 15.0, 110.0, 420.0, 1400.0, 0.0])
B_119 = np.array([0.0, 0.0125, 0.0625, 0.2125, 0.5375, 1.0])

NEW_FUNCTIONS = [
    pressure_on_parametric_levels,
    height_on_parametric_levels,
    interpolate_parametric_to_pressure_levels,
    interpolate_parametric_to_height_levels,
    relative_geopotential_thickness_on_parametric_levels,
    geopotential_on_parametric_levels,
]

XR = pytest.mark.skipif(NO_XARRAY, reason="xarray is not installed")
EKD = pytest.mark.skipif(NO_EKD, reason="earthkit-data is not installed")


def _array():
    from earthkit.meteo.vertical import array

    return array


def _xarray():
    import earthkit.meteo.vertical.xarray as module

    return module


def _fieldlist():
    import earthkit.meteo.vertical.fieldlist as module

    return module


def _open(name):
    import xarray as xr

    return xr.open_dataset(get_test_data(f"{name}.nc", "test-data"), decode_coords="all")


def _load(name):
    import earthkit.data as ekd

    return ekd.from_source("file", get_test_data(name, "test-data")).to_fieldlist()


def _merge(*fieldlists):
    from earthkit.data import FieldList

    fields = []
    for fields_in in fieldlists:
        fields.extend(list(fields_in))
    return FieldList.from_fields(fields)


def _values(fields):
    return np.stack([f.to_numpy(copy=False) for f in fields])


def assert_same(result, reference):
    """Assert that the public function gives what its backend implementation gives, with its type."""
    if isinstance(result, tuple):
        assert isinstance(reference, tuple), f"{type(result)} != {type(reference)}"
        assert len(result) == len(reference)
        for a, b in zip(result, reference):
            assert_same(a, b)
    elif hasattr(result, "dims"):  # xarray
        import xarray as xr

        assert isinstance(reference, xr.DataArray), f"{type(result)} != {type(reference)}"
        xr.testing.assert_identical(result, reference)
    elif hasattr(result[0], "to_numpy"):  # FieldList
        import earthkit.data as ekd

        assert isinstance(reference, ekd.FieldList), f"{type(result)} != {type(reference)}"
        assert_equal(_values(result), _values(reference))
        assert result.get("vertical.level") == reference.get("vertical.level")
    else:  # array-like
        assert_equal(np.asarray(result), np.asarray(reference))


def assert_equal(a, b):
    """Exact numerical equality, with the NaNs in the same positions."""
    np.testing.assert_allclose(a, b, rtol=0, atol=0, equal_nan=True)


def xr_allclose(a, b, rtol=1e-6):
    """Numerical closeness of two xarray objects, with their coordinates and names left identical."""
    import xarray as xr

    xr.testing.assert_allclose(a, b, rtol=rtol)


# ---------------------------------------------------------------------------------------
# the array-like input: a mapping of CF formula terms
# ---------------------------------------------------------------------------------------


def test_exported():
    """The new functions are attributes of the public module."""
    import earthkit.meteo.vertical as vertical

    for func in NEW_FUNCTIONS:
        assert getattr(vertical, func.__name__) is func


def test_pressure_on_parametric_levels_array():
    p = pressure_on_parametric_levels(SIGMA, standard_name=SN_SIGMA)
    np.testing.assert_allclose(p, P_FULL)

    res = pressure_on_parametric_levels(SIGMA, standard_name=SN_SIGMA, half_terms=SIGMA_HALF, output=["full", "half"])
    np.testing.assert_allclose(res[1], P_HALF)
    assert_same(
        res,
        _array().pressure_on_parametric_levels(
            SIGMA, standard_name=SN_SIGMA, half_terms=SIGMA_HALF, output=["full", "half"]
        ),
    )


def test_pressure_on_parametric_levels_array_units_and_order():
    """The ``units`` and ``level_order`` keywords of the array backend are forwarded."""
    terms = {"sigma": [0.2, 0.7], "ps": 1000.0}  # the surface pressure in hPa
    p = pressure_on_parametric_levels(terms, standard_name=SN_SIGMA, units={"ps": "hPa"})
    np.testing.assert_allclose(p, P_FULL)

    upside_down = {"sigma": [0.7, 0.2], "ps": 1000.0}
    p = pressure_on_parametric_levels(
        upside_down, standard_name=SN_SIGMA, units={"ps": "hPa"}, level_order="surface_to_top"
    )
    np.testing.assert_allclose(p, P_FULL[::-1])


def test_pressure_on_parametric_levels_array_midpoint():
    """``half_levels="midpoint"`` reaches the array backend: the interfaces are reconstructed."""
    p = pressure_on_parametric_levels(SIGMA, standard_name=SN_SIGMA, output="half", half_levels="midpoint")
    # the sigmas [0.2, 0.7] of the full levels are the midpoints of the interfaces [0, 0.4, 1]
    np.testing.assert_allclose(p, [0.0, 4e4, 1e5], atol=1e-6)


def test_height_on_parametric_levels_array_formula():
    h = height_on_parametric_levels(HYBRID_HEIGHT, standard_name=SN_HYBRID_H)
    np.testing.assert_allclose(h, H_FULL)

    kwargs = dict(standard_name=SN_HYBRID_H, half_terms=dict(HYBRID_HEIGHT_HALF), h_reference="sea")
    res = height_on_parametric_levels(HYBRID_HEIGHT, output=["full", "half"], **kwargs)
    assert_same(res, _array().height_on_parametric_levels(HYBRID_HEIGHT, output=["full", "half"], **kwargs))
    # above sea level the interfaces are z = a + b * orog, the full levels are given by their own terms
    np.testing.assert_allclose(res[0], [1050.0, 600.0])
    np.testing.assert_allclose(res[1], H_HALF_SEA)


def test_height_on_parametric_levels_array_hydrostatic():
    """A pressure-based coordinate is integrated hydrostatically, as the hybrid twin does."""
    kwargs = dict(standard_name=SN_SIGMA, half_terms=dict(SIGMA_MID_HALF), t=T, q=Q, zs=0.0, vertical_dim=0)
    h = height_on_parametric_levels(dict(SIGMA_MID), **kwargs)
    assert_same(h, _array().height_on_parametric_levels(dict(SIGMA_MID), **kwargs))
    # the height increases upward, and is the one of the equivalent hybrid coordinate
    assert h[0] > h[-1] > 0
    h_hybrid = _array().height_on_hybrid_levels(T, Q, 0.0, 1e5, A_HYBRID_OF_SIGMA, B_HYBRID_OF_SIGMA)
    np.testing.assert_allclose(h, h_hybrid, rtol=1e-10)
    # the full levels must be the midpoints of the interfaces, the integration cannot know better
    with pytest.raises(ValueError, match="not the midpoints"):
        height_on_parametric_levels(dict(SIGMA), **kwargs)


def test_interpolate_parametric_to_pressure_levels_array():
    targets = [7e4, 3e4]
    res = interpolate_parametric_to_pressure_levels(
        T, targets, standard_name=SN_SIGMA, terms=dict(SIGMA), interpolation="linear"
    )
    np.testing.assert_allclose(res, [260.0, 276.0], rtol=1e-12)
    assert_same(
        res,
        _array().interpolate_parametric_to_pressure_levels(
            T, targets, standard_name=SN_SIGMA, terms=dict(SIGMA), interpolation="linear"
        ),
    )


def test_interpolate_parametric_to_height_levels_array():
    res = interpolate_parametric_to_height_levels(
        T, [950.0, 500.0], standard_name=SN_HYBRID_H, terms=dict(HYBRID_HEIGHT)
    )
    np.testing.assert_allclose(res, T, rtol=1e-12)
    assert_same(
        res,
        _array().interpolate_parametric_to_height_levels(
            T, [950.0, 500.0], standard_name=SN_HYBRID_H, terms=dict(HYBRID_HEIGHT)
        ),
    )


def test_relative_geopotential_thickness_on_parametric_levels_array():
    kwargs = dict(standard_name=SN_SIGMA, terms=dict(SIGMA_MID), half_terms=dict(SIGMA_MID_HALF))
    res = relative_geopotential_thickness_on_parametric_levels(T, Q, **kwargs)
    assert_same(res, _array().relative_geopotential_thickness_on_parametric_levels(T, Q, **kwargs))
    # the sigma coordinate is the hybrid coordinate with A = 0 and B = [0, 0.5, 1]: same thickness
    th_hybrid = _array().relative_geopotential_thickness_on_hybrid_levels(
        T, Q, 1e5, A_HYBRID_OF_SIGMA, B_HYBRID_OF_SIGMA
    )
    np.testing.assert_allclose(res, th_hybrid, rtol=1e-10)


def test_geopotential_on_parametric_levels_array():
    kwargs = dict(standard_name=SN_SIGMA, terms=dict(SIGMA_MID), half_terms=dict(SIGMA_MID_HALF))
    res = geopotential_on_parametric_levels(T, Q, 100.0, **kwargs)
    assert_same(res, _array().geopotential_on_parametric_levels(T, Q, 100.0, **kwargs))
    thick = relative_geopotential_thickness_on_parametric_levels(T, Q, **kwargs)
    # the geopotential is the thickness of the layer above the surface value
    np.testing.assert_allclose(res, thick + 100.0, rtol=0, atol=1e-9)
    geo_hybrid = _array().geopotential_on_hybrid_levels(T, Q, 100.0, 1e5, A_HYBRID_OF_SIGMA, B_HYBRID_OF_SIGMA)
    np.testing.assert_allclose(res, geo_hybrid, rtol=1e-10)


@pytest.mark.parametrize(
    "call",
    [
        lambda: interpolate_parametric_to_pressure_levels(T, [7e4]),
        lambda: interpolate_parametric_to_height_levels(T, [500.0]),
        lambda: relative_geopotential_thickness_on_parametric_levels(T, Q),
        lambda: geopotential_on_parametric_levels(T, Q, 0.0),
    ],
    ids=["to-pressure", "to-height", "thickness", "geopotential"],
)
def test_array_field_input_needs_terms(call):
    """The array implementations of the functions describing a field have no metadata to read."""
    with pytest.raises(ValueError, match='"terms" is required for array-like input'):
        call()


def test_array_input_needs_column_keys():
    """``column_keys`` is only known by the FieldList implementations."""
    with pytest.raises(TypeError, match="column_keys"):
        pressure_on_parametric_levels(SIGMA, standard_name=SN_SIGMA, column_keys=["param"])


def test_array_pressure_of_a_height_coordinate():
    with pytest.raises(ValueError, match="height_on_parametric_levels"):
        pressure_on_parametric_levels(HYBRID_HEIGHT, standard_name=SN_HYBRID_H)


# ---------------------------------------------------------------------------------------
# the xarray input
# ---------------------------------------------------------------------------------------


@XR
def test_pressure_on_parametric_levels_xarray_dataset():
    ds = _open("parametric_hybrid_ap_137")
    res = pressure_on_parametric_levels(ds, output=["full", "half"])
    assert_same(res, _xarray().pressure_on_parametric_levels(ds, output=["full", "half"]))

    # the full-level formula, computed independently with NumPy
    np.testing.assert_allclose(
        res[0].values, (ds.ap + ds.b * ds.ps).transpose("level", "latitude", "longitude").values, rtol=1e-12
    )
    # the top interface is the top of the atmosphere, the bottom one the surface pressure
    np.testing.assert_allclose(res[1].isel({res[1].dims[0]: 0}).values, 0.0, atol=1e-6)
    np.testing.assert_allclose(res[1].isel({res[1].dims[0]: -1}).values, ds.ps.values, rtol=1e-12)


@XR
def test_pressure_on_parametric_levels_xarray_dataarray():
    ds = _open("parametric_hybrid_ap_137")
    res = pressure_on_parametric_levels(ds.t)
    assert_same(res, _xarray().pressure_on_parametric_levels(ds.t))
    # a DataArray carries no interface: only the full levels can be computed
    with pytest.raises(ValueError, match="[Hh]alf-level terms are required"):
        pressure_on_parametric_levels(ds.t, output="half")


@XR
def test_height_on_parametric_levels_xarray():
    ds = _open("parametric_hybrid_ap_137")
    res = height_on_parametric_levels(ds, t=ds.t, q=ds.q, zs=ds.zs)
    assert_same(res, _xarray().height_on_parametric_levels(ds, t=ds.t, q=ds.q, zs=ds.zs))
    assert res.dims == ds.t.dims and res.name == "h"
    # the level index increases downwards: the height of the last level is the smallest one
    assert bool((res.isel(level=-1) < res.isel(level=0)).all())

    hh = _open("parametric_hybrid_height")
    res = height_on_parametric_levels(hh, output=["full", "half"], h_reference="sea")
    assert_same(res, _xarray().height_on_parametric_levels(hh, output=["full", "half"], h_reference="sea"))
    assert [r.dims[0] for r in res] == ["model_level_number", "model_level_number_half"]


@XR
def test_interpolate_parametric_to_pressure_levels_xarray():
    ds = _open("parametric_hybrid_ap_137")
    targets = [85000.0, 50000.0]
    res = interpolate_parametric_to_pressure_levels(ds.t, targets)
    assert_same(res, _xarray().interpolate_parametric_to_pressure_levels(ds.t, targets))
    assert res.sizes["level"] == 2


@XR
def test_interpolate_parametric_to_height_levels_xarray():
    hh = _open("parametric_hybrid_height")
    levels = hh.model_level_number.values
    targets = [float(levels[1]), float(levels[5])]
    res = interpolate_parametric_to_height_levels(hh.air_potential_temperature, targets, h_reference="sea")
    assert_same(
        res,
        _xarray().interpolate_parametric_to_height_levels(hh.air_potential_temperature, targets, h_reference="sea"),
    )


@XR
def test_thickness_and_geopotential_on_parametric_levels_xarray():
    ds = _open("parametric_hybrid_ap_137")
    thick = relative_geopotential_thickness_on_parametric_levels(ds.t, ds.q, terms=ds)
    assert_same(thick, _xarray().relative_geopotential_thickness_on_parametric_levels(ds.t, ds.q, terms=ds))

    geo = geopotential_on_parametric_levels(ds.t, ds.q, ds.zs, terms=ds)
    assert_same(geo, _xarray().geopotential_on_parametric_levels(ds.t, ds.q, ds.zs, terms=ds))
    # the geopotential is the thickness plus the surface geopotential
    np.testing.assert_allclose(geo.values, thick.values + ds.zs.values, rtol=1e-12, atol=1e-6)


@XR
def test_xarray_input_needs_units():
    """``units`` is only known by the array implementations."""
    ds = _open("parametric_sigma")
    with pytest.raises(TypeError, match="units"):
        pressure_on_parametric_levels(ds, units={"ps": "Pa"})


@XR
def test_height_xarray_needs_the_interfaces():
    """A pressure-based coordinate read from a DataArray has no interfaces."""
    ds = _open("parametric_sigma")
    with pytest.raises(ValueError, match="[Hh]alf-level terms are required"):
        height_on_parametric_levels(ds.t, t=ds.t, q=ds.t * 1e-3, zs=0.0)


# ---------------------------------------------------------------------------------------
# the FieldList input
# ---------------------------------------------------------------------------------------


@EKD
def test_pressure_on_parametric_levels_fieldlist():
    ds = _load("parametric_hybrid_pressure_119.grib2")
    res = pressure_on_parametric_levels(ds, output=["full", "half"])
    assert_same(res, _fieldlist().pressure_on_parametric_levels(ds, output=["full", "half"]))

    sp = ds.sel({"parameter.variable": "sp"})[0].to_numpy()
    p_half = A_119[:, None, None] + B_119[:, None, None] * sp[None]
    assert isinstance(res, tuple) and len(res) == 2
    np.testing.assert_allclose(_values(res[1]), p_half, rtol=1e-6)
    assert res[0][0].get("parameter.variable") == "pres"
    assert res[1][0].get("parameter.variable") == "pres_half"


@EKD
def test_interpolate_parametric_to_pressure_levels_fieldlist():
    ds = _load("parametric_hybrid_pressure_119.grib2")
    targets = [50000.0, 20000.0]
    res = interpolate_parametric_to_pressure_levels(ds, targets)
    assert_same(res, _fieldlist().interpolate_parametric_to_pressure_levels(ds, targets))
    assert len(res) == 2
    assert res[0].get("vertical.level_type") == "pressure"


@EKD
def test_height_on_parametric_levels_fieldlist_icon():
    t = _load("parametric_icon_t_gvl.grib2")
    hhl = _load("parametric_icon_hhl.grib2")
    res = height_on_parametric_levels(t, terms={"hhl": hhl})
    assert_same(res, _fieldlist().height_on_parametric_levels(t, terms={"hhl": hhl}))
    assert res[0].get("parameter.variable") == "h"

    interfaces = np.stack([f.to_numpy(copy=False) for f in sorted(hhl, key=lambda f: f.get("vertical.level"))])
    np.testing.assert_allclose(_values(res), 0.5 * (interfaces[:-1] + interfaces[1:]) - interfaces[-1], rtol=1e-9)


@EKD
def test_interpolate_parametric_to_height_levels_fieldlist_icon():
    t = _load("parametric_icon_t_gvl.grib2")
    hhl = _load("parametric_icon_hhl.grib2")
    interfaces = np.stack([f.to_numpy(copy=False) for f in sorted(hhl, key=lambda f: f.get("vertical.level"))])
    h_full = 0.5 * (interfaces[:-1] + interfaces[1:]) - interfaces[-1]
    targets = [float(h_full[0, 0, 0]), float(h_full[2, 0, 0])]
    res = interpolate_parametric_to_height_levels(t, targets, terms={"hhl": hhl})
    assert_same(res, _fieldlist().interpolate_parametric_to_height_levels(t, targets, terms={"hhl": hhl}))
    assert res[0].get("vertical.level_type") == "height_above_ground_level"


@EKD
def test_thickness_and_geopotential_on_parametric_levels_fieldlist():
    ds = _load("tq_ml137.grib2")
    t = ds.sel({"parameter.variable": "t"})
    q = ds.sel({"parameter.variable": "q"})
    lnsp = ds.sel({"parameter.variable": "lnsp"})
    z = ds.sel({"parameter.variable": "z"})
    data = _merge(t, lnsp)

    thick = relative_geopotential_thickness_on_parametric_levels(data, q)
    assert_same(thick, _fieldlist().relative_geopotential_thickness_on_parametric_levels(data, q))
    assert thick[0].get("parameter.variable") == "rel_geopot_thick"

    geo = geopotential_on_parametric_levels(_merge(t, lnsp, z), q, None)
    assert_same(geo, _fieldlist().geopotential_on_parametric_levels(_merge(t, lnsp, z), q))
    assert geo[0].get("parameter.variable") == "z"

    # on hybrid levels the parametric functions give the pressure of the hybrid ones
    sp = lnsp[0].set(values=np.exp(lnsp[0].to_numpy(copy=False)))
    p_par = _values(pressure_on_parametric_levels(data))
    np.testing.assert_array_equal(p_par, _values(_fieldlist().pressure_on_hybrid_levels(sp)))


@EKD
def test_fieldlist_input_needs_vertical_dim():
    """``vertical_dim`` is not supported by the FieldList implementations."""
    ds = _load("parametric_hybrid_pressure_119.grib2")
    with pytest.raises(TypeError, match="vertical_dim"):
        pressure_on_parametric_levels(ds, vertical_dim=0)


@EKD
def test_fieldlist_pressure_needs_the_surface_pressure():
    t = _load("parametric_hybrid_pressure_119.grib2").sel({"parameter.variable": "t"})
    with pytest.raises(ValueError, match="[Ss]urface pressure"):
        pressure_on_parametric_levels(t)


# ---------------------------------------------------------------------------------------
# the CF auto-read of the hybrid functions for xarray input
# ---------------------------------------------------------------------------------------


@XR
def test_pressure_on_hybrid_levels_cf_dataset_carrier():
    """A Dataset passed as "sp" carries the surface pressure and the half-level coefficients."""
    ds = _open("parametric_hybrid_ap_137")
    res = pressure_on_hybrid_levels(ds, output=["full", "half"])
    assert_same(res, _xarray().pressure_on_hybrid_levels(ds, None, None, output=["full", "half"]))
    assert [r.name for r in res] == ["pres", "pres_half"]

    # the same, with the IFS 137 coefficients and the surface pressure passed explicitly: the file
    # is modelled on them, but not exactly on them, hence the loose tolerance
    A, B = _array().hybrid_level_parameters(137)
    ref = pressure_on_hybrid_levels(ds.ps, A, B, output=["full", "half"])
    for a, b in zip(res, ref):
        xr_allclose(a, b, rtol=1e-5)


@XR
def test_pressure_on_hybrid_levels_cf_explicit_coefficients_win():
    """The coefficients which are not None are never replaced by the ones read from the data."""
    ds = _open("parametric_hybrid_ap_137")
    A, B = _array().hybrid_level_parameters(137)
    res = pressure_on_hybrid_levels(ds, A, B, output=["full", "half"])
    assert_same(res, _xarray().pressure_on_hybrid_levels(ds, A, B, output=["full", "half"]))

    # the half-level pressure is p = A + B ps: doubling A shows which coefficients were used
    doubled = pressure_on_hybrid_levels(ds, 2 * A, B, output="half")
    diff = (doubled - res[1]).transpose("z_half", "latitude", "longitude").values
    np.testing.assert_allclose(diff, np.broadcast_to(A[:, None, None], diff.shape), rtol=1e-5, atol=1e-4)


@XR
def test_interpolate_hybrid_to_pressure_levels_cf_full_levels():
    """The interpolation only needs the pressure at the full levels: A and B can be omitted."""
    ds = _open("parametric_hybrid_ap_137")
    targets = [85000.0, 50000.0]
    res = interpolate_hybrid_to_pressure_levels(ds.t, targets, ds.ps)
    assert_same(res, _xarray().interpolate_hybrid_to_pressure_levels(ds.t, targets, ds.ps, None, None))
    # the vertical dimension of the input carries the target levels
    assert res.dims == ds.t.dims and res.sizes["level"] == 2

    # the same, with the coefficients of the file read by the parametric function and passed explicitly
    A, B = _array().hybrid_level_parameters(137)
    ref = interpolate_hybrid_to_pressure_levels(ds.t, targets, ds.ps, A, B, vertical_dim="level")
    xr_allclose(res, ref, rtol=1e-5)


@XR
def test_hybrid_functions_need_the_half_levels():
    """A DataArray carries no interface: the hybrid functions point to the parametric ones."""
    ds = _open("parametric_hybrid_ap_137")
    calls = [
        lambda: height_on_hybrid_levels(ds.t, ds.q, ds.zs, ds.ps),
        lambda: relative_geopotential_thickness_on_hybrid_levels(ds.t, ds.q, ds.ps),
        lambda: geopotential_on_hybrid_levels(ds.t, ds.q, ds.zs, ds.ps),
        lambda: interpolate_hybrid_to_height_levels(ds.t, [500.0], ds.t, ds.q, zs=ds.zs, sp=ds.ps),
    ]
    for call in calls:
        with pytest.raises(ValueError, match="use pressure_on_parametric_levels"):
            call()


@XR
def test_hybrid_cf_carrier_of_an_unusable_coordinate():
    """A coordinate which is not of the form p = A + B ps cannot be read by the hybrid functions."""
    ds = _open("parametric_sleve")
    with pytest.raises(ValueError, match=r"p = A \+ B \* ps"):
        pressure_on_hybrid_levels(ds)
