# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

"""Tests of the xarray CF decoder for parametric vertical coordinates.

The inputs are the synthetic netCDF files of ``tests/data/scripts/make_parametric_nc.py``,
built both in the strict (CF 7.1.4) and in the lenient (bounds attribute on the terms)
form. The decoded terms and the hybrid A/B coefficients are checked against the values
the data script has written, and the CF auto-read of the xarray hybrid functions is
checked against explicitly passed coefficients.
"""

import numpy as np
import pytest

from earthkit.meteo.utils.testing import NO_XARRAY

pytestmark = pytest.mark.skipif(NO_XARRAY, reason="xarray is not installed")


def _xr():
    import xarray as xr

    return xr


def _cf():
    from earthkit.meteo.vertical.xarray import _cf

    return _cf


def _vxr():
    import earthkit.meteo.vertical.xarray as vertical_xarray

    return vertical_xarray


def _open(name):
    from earthkit.meteo.utils import testing

    return _xr().open_dataset(testing.get_test_data(f"{name}.nc", "test-data"), decode_coords="all")


def _data_var(name):
    """The first data variable with the vertical dimension of the file ``name``."""
    ds = _open(name)
    return next(ds[v] for v in ds.data_vars if EXPECTED[name]["vertical_dim"] in ds[v].dims)


SN_LN_P = "atmosphere_ln_pressure_coordinate"
SN_SIGMA = "atmosphere_sigma_coordinate"
SN_HSP = "atmosphere_hybrid_sigma_pressure_coordinate"
SN_HSLP = "atmosphere_hybrid_sigma_ln_pressure_coordinate"
SN_HH = "atmosphere_hybrid_height_coordinate"
SN_SLEVE = "atmosphere_sleve_coordinate"

# the expected content of the decoded terms of every file: standard_name, coordinate and
# dimension names, number of levels, term keywords at each place and the units read
EXPECTED = {
    "parametric_hybrid_ap_137": dict(
        sn=SN_HSP,
        coord="hybrid",
        vertical_dim="level",
        nlev=137,
        full=("ap", "b"),
        half=("ap", "b"),
        surface=("ps",),
        scalar=("p0",),
        units=dict(ap="Pa", b="1", ps="Pa"),
    ),
    "parametric_hybrid_ap_137_lenient": dict(
        sn=SN_HSP,
        coord="hybrid",
        vertical_dim="level",
        nlev=137,
        full=("ap", "b"),
        half=("ap", "b"),
        surface=("ps",),
        scalar=("p0",),
        units=dict(ap="Pa", b="1", ps="Pa"),
    ),
    "parametric_hybrid_a_p0": dict(
        sn=SN_HSP,
        coord="lev",
        vertical_dim="level",
        nlev=91,
        full=("a", "b"),
        half=("a", "b"),
        surface=("ps",),
        scalar=("p0",),
        units=dict(a="1", b="1", ps="Pa", p0="hPa"),
    ),
    "parametric_sigma": dict(
        sn=SN_SIGMA,
        coord="sigma",
        vertical_dim="level",
        nlev=10,
        full=("sigma",),
        half=("sigma",),
        surface=("ps",),
        scalar=("ptop",),
        units=dict(sigma="1", ps="Pa", ptop="hPa"),
    ),
    "parametric_sigma_noptop": dict(
        sn=SN_SIGMA,
        coord="sigma",
        vertical_dim="level",
        nlev=6,
        full=("sigma",),
        half=("sigma",),
        surface=("ps",),
        scalar=(),
        units=dict(sigma="1", ps="Pa"),
    ),
    "parametric_sigma_nonmid": dict(
        sn=SN_SIGMA,
        coord="sigma",
        vertical_dim="level",
        nlev=2,
        full=("sigma",),
        half=("sigma",),
        surface=("ps",),
        scalar=("ptop",),
        units=dict(sigma="1", ps="Pa", ptop="hPa"),
    ),
    "parametric_ln_pressure": dict(
        sn=SN_LN_P,
        coord="lev",
        vertical_dim="level",
        nlev=8,
        full=("lev",),
        half=("lev",),
        surface=(),
        scalar=("p0",),
        units=dict(lev="1", p0="Pa"),
    ),
    "parametric_hybrid_sigma_ln_pressure": dict(
        sn=SN_HSLP,
        coord="eta",
        vertical_dim="level",
        nlev=12,
        full=("eta", "b"),
        half=("eta", "b"),
        surface=("ps",),
        scalar=("p0",),
        units=dict(eta="1", b="1", ps="Pa", p0="Pa"),
    ),
    "parametric_sleve": dict(
        sn=SN_SLEVE,
        coord="a",
        vertical_dim="level",
        nlev=8,
        full=("a", "b1", "b2"),
        half=("a", "b1", "b2"),
        surface=("zsurf1", "zsurf2"),
        scalar=("ztop",),
        units=dict(a="1", b1="1", b2="1", ztop="km", zsurf1="m", zsurf2="m"),
    ),
    "parametric_hybrid_height": dict(
        sn=SN_HH,
        coord="level_height",
        vertical_dim="model_level_number",
        nlev=10,
        full=("a", "b"),
        half=("a", "b"),
        surface=("orog",),
        scalar=(),
        units=dict(a="m", b="1", orog="m"),
    ),
    "parametric_hybrid_height_lenient": dict(
        sn=SN_HH,
        coord="level_height",
        vertical_dim="model_level_number",
        nlev=10,
        full=("a", "b"),
        half=("a", "b"),
        surface=("orog",),
        scalar=(),
        units=dict(a="m", b="1", orog="m"),
    ),
}

ALL_FILES = sorted(EXPECTED)


# -----------------------------------------------------------------------------
# decode
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("name", ALL_FILES)
def test_decode_dataset(name):
    want = EXPECTED[name]
    ds = _open(name)
    coord = _cf().decode(ds)

    assert coord.standard_name == want["sn"]
    assert sorted(coord.full) == sorted(want["full"])
    assert sorted(coord.half) == sorted(want["half"])
    assert sorted(coord.surface) == sorted(want["surface"])
    assert sorted(coord.scalar) == sorted(want["scalar"])
    assert coord.level_order is None  # the array backend detects the order

    # the values are not converted: the units are passed through for the array backend
    for term, unit in want["units"].items():
        assert coord.units[term] == unit

    nlev = want["nlev"]
    for term in want["full"]:
        assert np.asarray(coord.full[term]).shape == (nlev,)
    for term in want["half"]:
        assert np.asarray(coord.half[term]).shape == (nlev, 2)

    # the name of the found coordinate
    found = _cf().find_coordinate(ds)
    assert found[0] == want["coord"]
    assert found[2] == want["sn"]


@pytest.mark.parametrize("name", ALL_FILES)
def test_decode_surface_term_dims_follow_the_data(name):
    """The surface terms are reordered to the dimension order of the data (transposed orog)."""
    want = EXPECTED[name]
    ds = _open(name)
    coord = _cf().decode(ds)
    data = next(ds[v] for v in ds.data_vars if want["vertical_dim"] in ds[v].dims)
    refs = _cf()._term_refs(_cf().find_coordinate(ds)[1])
    for term in want["surface"]:
        var = ds[refs[term]]
        order = tuple(d for d in data.dims if d in var.dims and d != want["vertical_dim"])
        np.testing.assert_array_equal(np.asarray(coord.surface[term]), var.transpose(*order).data)


def test_decode_dataarray_only_full_levels():
    ds = _open("parametric_hybrid_ap_137")
    coord = _cf().decode(ds.t)
    assert sorted(coord.full) == ["ap", "b"]
    assert coord.half == {}  # a DataArray cannot carry the (level, bounds) variables
    assert sorted(coord.surface) == ["ps"]
    np.testing.assert_array_equal(np.asarray(coord.full["ap"]), ds.ap.values)
    np.testing.assert_array_equal(np.asarray(coord.surface["ps"]), ds.ps.values)


def test_decode_without_decode_coords():
    """A file opened without decode_coords attaches nothing to the data variables."""
    from earthkit.meteo.utils import testing

    path = testing.get_test_data("parametric_sigma.nc", "test-data")
    ds = _xr().open_dataset(path)
    # the data variable cannot resolve its formula terms: the error points to the fix
    with pytest.raises(ValueError, match='refers to the variable .ps.*decode_coords="all"'):
        _cf().decode(ds.t)
    # the Dataset itself carries the coordinate and its terms
    assert _cf().decode(ds).standard_name == SN_SIGMA


def test_decode_no_parametric_coordinate():
    xr = _xr()
    da = xr.DataArray(np.zeros((3, 2)), dims=["z", "x"])
    assert _cf().decode(da) is None
    assert _cf().decode(xr.Dataset(coords={"z": [1, 2, 3]})) is None
    # a standard_name which is not a parametric vertical coordinate
    p = xr.DataArray([1.0, 2.0, 3.0], dims=["z"], attrs={"standard_name": "air_pressure"})
    assert _cf().decode(p) is None


def _sigma_like_da(values, attrs, **terms):
    """A data DataArray with a synthetic 1D sigma-like coordinate and the given terms."""
    xr = _xr()
    da = xr.DataArray(np.zeros((len(values), 2)), dims=["lev", "x"])
    coord = xr.DataArray(np.asarray(values, dtype=float), dims=["lev"], attrs=attrs)
    return da.assign_coords(lev=coord, **terms)


def test_decode_term_not_found():
    da = _sigma_like_da([0.1, 0.5, 0.9], {"standard_name": SN_SIGMA, "formula_terms": "sigma: lev ps: ps"})
    with pytest.raises(ValueError, match="refers to the variable 'ps'") as info:
        _cf().decode(da)
    # the error points to the fix
    assert 'decode_coords="all"' in str(info.value)


def test_decode_missing_formula_terms():
    da = _sigma_like_da([0.1, 0.5, 0.9], {"standard_name": SN_SIGMA})
    with pytest.raises(ValueError, match="no formula_terms"):
        _cf().decode(da)


def test_decode_non_1d_coordinate():
    xr = _xr()
    da = xr.DataArray(np.zeros((3, 2)), dims=["lev", "y"])
    coord = xr.DataArray(
        np.zeros((3, 2)),
        dims=["lev", "y"],
        attrs={"standard_name": SN_SIGMA, "formula_terms": "sigma: lev2d"},
    )
    da = da.assign_coords(lev2d=coord)
    with pytest.raises(ValueError, match="only a 1D parametric vertical coordinate"):
        _cf().decode(da)


def test_decode_several_coordinates():
    ds = _open("parametric_sigma")
    ds = ds.assign_coords(lev2=(("lev2",), np.arange(8.0)), p0=100000.0)
    ds["lev2"].attrs = {"standard_name": SN_LN_P, "formula_terms": "lev: lev2 p0: p0"}
    with pytest.raises(ValueError, match="several parametric CF vertical coordinates"):
        _cf().decode(ds)
    # selecting one of them works
    assert _cf().decode(ds, standard_name=SN_SIGMA).standard_name == SN_SIGMA
    ln = _cf().decode(ds, standard_name=SN_LN_P)
    np.testing.assert_array_equal(np.ravel(ln.full["lev"]), ds.lev2.values)


def test_decode_unsupported_standard_name():
    with pytest.raises(ValueError, match="Unsupported CF vertical coordinate"):
        _cf().find_coordinate(_open("parametric_sigma"), standard_name="atmosphere_what_coordinate")
    # the name is matched case-insensitively
    found = _cf().find_coordinate(_open("parametric_sigma"), standard_name="Atmosphere_Sigma_Coordinate")
    assert found[0] == "sigma"


def test_decode_term_with_unknown_dimension():
    xr = _xr()
    ds = _open("parametric_sigma")
    bad = xr.DataArray(np.zeros((4, 6, 3)), dims=["latitude", "longitude", "extra"], name="ps")
    ds = ds.assign_coords(ps=bad)
    with pytest.raises(ValueError, match="is not a dimension of the data"):
        _cf().decode(ds, align=ds.t)


# -----------------------------------------------------------------------------
# hybrid_coefficients
# -----------------------------------------------------------------------------


def test_hybrid_coefficients_hybrid_sigma_pressure_ap():
    """The ap form: A = ap (Pa), B = b, compared with the IFS coefficients the file is built from."""
    from earthkit.meteo.vertical import array

    ds = _open("parametric_hybrid_ap_137")
    cf = _cf().hybrid_coefficients(ds)
    assert cf.has_half_levels
    assert cf.A_full.shape == (137,)  # a Dataset carries both the half and the full values
    A, B = array.hybrid_level_parameters(137)
    np.testing.assert_allclose(cf.A, A, rtol=1e-6, atol=1e-4)
    np.testing.assert_allclose(cf.B, B, rtol=1e-6, atol=1e-4)
    assert cf.vertical_dim == "level"
    assert cf.A.shape == (138,) and cf.B.shape == (138,)
    assert cf.B[0] == 0.0 and cf.B[-1] == 1.0


def test_hybrid_coefficients_lenient_equals_strict():
    strict = _cf().hybrid_coefficients(_open("parametric_hybrid_ap_137"))
    lenient = _cf().hybrid_coefficients(_open("parametric_hybrid_ap_137_lenient"))
    np.testing.assert_array_equal(strict.A, lenient.A)
    np.testing.assert_array_equal(strict.B, lenient.B)


def test_hybrid_coefficients_hybrid_sigma_pressure_a_p0_units():
    """The a*p0 form: A = a * p0, with p0 converted from its declared hPa unit to Pa."""
    ds = _open("parametric_hybrid_a_p0")
    cf = _cf().hybrid_coefficients(ds)
    # the surface half-level: a = 0, b = 1
    assert cf.A[-1] == 0.0 and cf.B[-1] == 1.0
    # the interfaces of a, dimensionless, times p0 = 1000 hPa = 1e5 Pa
    a_half = np.concatenate([ds.a_bnds.data[:1, 0], ds.a_bnds.data[:, 1]])
    np.testing.assert_allclose(cf.A, a_half * 1e5, rtol=1e-12)


def test_hybrid_coefficients_sigma():
    """P = ptop + sigma * (ps - ptop) = A + B * ps with A = ptop * (1 - sigma), ptop in hPa."""
    ds = _open("parametric_sigma")
    cf = _cf().hybrid_coefficients(ds)
    sigma_half = np.concatenate([ds.sigma_bnds.data[:1, 0], ds.sigma_bnds.data[:, 1]])
    ptop_si = 100.0  # the ptop of the file: 1 hPa
    np.testing.assert_allclose(cf.B, sigma_half)
    np.testing.assert_allclose(cf.A, ptop_si * (1.0 - sigma_half))
    np.testing.assert_allclose(cf.B_full, ds.sigma.values)


def test_hybrid_coefficients_sigma_noptop():
    """Without ptop the sigma coordinate is p = sigma * ps: A is zero."""
    ds = _open("parametric_sigma_noptop")
    cf = _cf().hybrid_coefficients(ds)
    np.testing.assert_array_equal(cf.A, 0.0)
    sigma_half = np.concatenate([ds.sigma_bnds.data[:1, 0], ds.sigma_bnds.data[:, 1]])
    np.testing.assert_allclose(cf.B, sigma_half)


def test_hybrid_coefficients_dataarray_needs_half_levels():
    """A DataArray cannot carry the half levels: they are required by default."""
    ds = _open("parametric_sigma")
    with pytest.raises(ValueError, match="only defines its terms at the full levels") as info:
        _cf().hybrid_coefficients(ds.t)
    # the error names the parametric functions as the way out
    assert "pressure_on_parametric_levels" in str(info.value)
    assert "height_on_parametric_levels" in str(info.value)
    # opt-in full-level read
    cf = _cf().hybrid_coefficients(ds.t, need_half=False)
    assert not cf.has_half_levels and cf.A is None
    np.testing.assert_allclose(cf.B_full, ds.sigma.values)


def test_hybrid_coefficients_not_midpoints():
    """The hybrid functions define the full levels as the midpoints of the half levels."""
    ds = _open("parametric_sigma_nonmid")
    with pytest.raises(ValueError, match="are not the midpoints") as info:
        _cf().hybrid_coefficients(ds)
    assert "pressure_on_parametric_levels" in str(info.value) and "height_on_parametric_levels" in str(info.value)
    # the sigma file with the midpoint bounds passes the same check
    assert _cf().hybrid_coefficients(_open("parametric_sigma")).has_half_levels


@pytest.mark.parametrize(
    "name", ["parametric_hybrid_sigma_ln_pressure", "parametric_sleve", "parametric_hybrid_height"]
)
def test_hybrid_coefficients_not_linear(name):
    """Coordinates which are not of the form p = A + B * ps are refused, pointing to the parametric functions."""
    with pytest.raises(ValueError, match=r"p = A \+ B \* ps") as info:
        _cf().hybrid_coefficients(_open(name), need_half=False)
    assert "pressure_on_parametric_levels" in str(info.value)


def test_hybrid_coefficients_surface_to_top():
    """The hybrid functions want the levels from the top of the atmosphere to the surface."""
    da = _sigma_like_da(
        [1.0, 0.6, 0.1],  # sigma decreasing: from the surface to the top
        {"standard_name": SN_SIGMA, "formula_terms": "sigma: lev ps: ps"},
        ps=_xr().DataArray(1e5),
    )
    with pytest.raises(ValueError, match="surface to the top") as info:
        _cf().hybrid_coefficients(da, need_half=False)
    assert "pressure_on_parametric_levels" in str(info.value)
    # top-to-surface is accepted
    da_top_down = _sigma_like_da(
        [0.1, 0.6, 1.0],
        {"standard_name": SN_SIGMA, "formula_terms": "sigma: lev ps: ps"},
        ps=_xr().DataArray(1e5),
    )
    assert _cf().hybrid_coefficients(da_top_down, need_half=False).has_half_levels is False


def test_hybrid_coefficients_ln_pressure_order():
    """The full levels of the ln-pressure file are midpoints in lev, but not in pressure."""
    ds = _open("parametric_ln_pressure")
    with pytest.raises(ValueError, match="are not the midpoints") as info:
        _cf().hybrid_coefficients(ds)
    assert "pressure_on_parametric_levels" in str(info.value)
    assert "height_on_parametric_levels" in str(info.value)
    # reversed, the coordinate is seen as ordered from the surface to the top of the atmosphere
    da = ds.t.isel(level=slice(None, None, -1)).assign_coords(lev=ds.lev[::-1])
    with pytest.raises(ValueError, match="surface to the top"):
        _cf().hybrid_coefficients(da, need_half=False)


def test_hybrid_coefficients_ln_pressure_full_levels():
    """The ln-pressure coordinate gives A = p0 * exp(-lev), B = 0 at the full levels."""
    xr = _xr()
    ds = _open("parametric_ln_pressure")
    cf = _cf().hybrid_coefficients(ds.t, need_half=False)  # the file is ordered top -> surface
    np.testing.assert_allclose(cf.A_full, 1e5 * np.exp(-ds.lev.values))
    np.testing.assert_array_equal(cf.B_full, 0.0)
    assert not cf.has_half_levels

    # the interpolation follows p = p0 * exp(-lev): B = 0 makes the surface pressure irrelevant
    res = _vxr().interpolate_hybrid_to_pressure_levels(ds.t, [20000.0], 1.0, None, None)
    res2 = _vxr().interpolate_hybrid_to_pressure_levels(ds.t, [20000.0], 2e5, None, None)
    xr.testing.assert_allclose(res, res2)
    # and it matches a monotonic interpolation from the full-level pressures
    p_full = xr.DataArray(np.broadcast_to(cf.A_full[:, None, None], ds.t.shape), dims=ds.t.dims)
    ref = _vxr().interpolate_monotonic(ds.t, p_full, [20000.0], vertical_dim="level")
    xr.testing.assert_allclose(res.transpose(*ds.t.dims), ref.transpose(*ds.t.dims))
    assert np.isfinite(res.values).all()


# -----------------------------------------------------------------------------
# surface_pressure
# -----------------------------------------------------------------------------


def test_surface_pressure():
    ds = _open("parametric_sigma")
    ps = _cf().surface_pressure(ds)
    assert ps.attrs["units"] == "Pa"
    np.testing.assert_array_equal(ps.values, ds.ps.values)
    np.testing.assert_array_equal(_cf().surface_pressure(ds.t).values, ds.ps.values)


def test_surface_pressure_unit_conversion():
    xr = _xr()
    ps = xr.DataArray([900.0, 1000.0], dims=["y"], name="ps", attrs={"units": "hPa"})
    coord = xr.DataArray(
        [0.5, 1.0],
        dims=["lev"],
        attrs={"standard_name": SN_SIGMA, "formula_terms": "sigma: sigma ps: ps"},
    )
    ds = xr.Dataset(coords={"ps": ps, "sigma": coord})
    out = _cf().surface_pressure(ds)
    np.testing.assert_allclose(out.values, [90000.0, 100000.0])
    assert out.attrs["units"] == "Pa"


def test_surface_pressure_incompatible_units():
    ds = _open("parametric_sigma")
    ds["ps"].attrs["units"] = "m"
    with pytest.raises(ValueError, match="Incompatible units 'm'"):
        _cf().surface_pressure(ds)


def test_surface_pressure_missing():
    assert _cf().surface_pressure(_open("parametric_ln_pressure")) is None
    assert _cf().surface_pressure(_open("parametric_sleve")) is None
    assert _cf().surface_pressure(_xr().DataArray(np.zeros(3))) is None


# -----------------------------------------------------------------------------
# auto_coefficients
# -----------------------------------------------------------------------------


def test_auto_coefficients_explicit_priority():
    ds = _open("parametric_sigma")
    A, B, dim, full = _cf().auto_coefficients(ds.t, [1.0, 2.0], [0.5, 1.0], vertical_dim="level")
    assert A == [1.0, 2.0] and B == [0.5, 1.0]
    assert dim == "level" and not full


def test_auto_coefficients_without_cf_metadata():
    xr = _xr()
    da = xr.DataArray(np.zeros((4, 2)), dims=["z", "x"])
    A, B, dim, full = _cf().auto_coefficients(da, None, None, vertical_dim="z")
    assert A is None and B is None and dim == "z" and not full
    # anything which is not xarray passes through, untouched
    assert _cf().auto_coefficients(100.0, None, None, vertical_dim="z") == (None, None, "z", False)
    assert _cf().auto_coefficients(None, 1.0, 2.0, vertical_dim="z") == (1.0, 2.0, "z", False)


def test_auto_coefficients_reads_full_levels_and_fixes_vertical_dim():
    ds = _open("parametric_sigma")
    A, B, dim, full = _cf().auto_coefficients(ds.t, None, None, vertical_dim="z", allow_full=True)
    assert full and dim == "level"  # "z" is not a dimension of the data: the CF one is used
    np.testing.assert_allclose(B, ds.sigma.values)
    np.testing.assert_allclose(A, 100.0 * (1.0 - ds.sigma.values))
    # each coefficient is taken separately: the one passed is kept
    A2, B2, _, _ = _cf().auto_coefficients(ds.t, [1.0], None, vertical_dim="level", allow_full=True)
    assert A2 == [1.0]
    np.testing.assert_allclose(B2, B)


def test_auto_coefficients_keeps_available_vertical_dim():
    ds = _open("parametric_sigma").rename({"level": "z"})
    _, _, dim, _ = _cf().auto_coefficients(ds.t, None, None, vertical_dim="z", allow_full=True)
    assert dim == "z"


def test_auto_coefficients_requires_half_levels_by_default():
    ds = _open("parametric_sigma")
    with pytest.raises(ValueError, match="only defines its terms at the full levels"):
        _cf().auto_coefficients(ds.t, None, None)


@pytest.mark.parametrize(
    "name", ["parametric_sleve", "parametric_hybrid_height", "parametric_hybrid_sigma_ln_pressure"]
)
def test_auto_coefficients_refuses_non_hybrid_coordinates(name):
    with pytest.raises(ValueError, match="cannot be used by the hybrid functions"):
        _cf().auto_coefficients(_data_var(name), None, None, allow_full=True)


# -----------------------------------------------------------------------------
# integration: the hybrid functions read the coefficients from the data
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["parametric_hybrid_ap_137", "parametric_hybrid_a_p0", "parametric_sigma"])
def test_pressure_on_hybrid_levels_dataset_carrier(name):
    """pressure_on_hybrid_levels(ds, None, None): sp, A and B are read from the Dataset."""
    ds = _open(name)
    cf = _cf().hybrid_coefficients(ds)
    res = _vxr().pressure_on_hybrid_levels(ds, None, None)
    ref = _vxr().pressure_on_hybrid_levels(_cf().surface_pressure(ds), cf.A, cf.B)
    _xr().testing.assert_allclose(res, ref)
    assert res.sizes["z"] == EXPECTED[name]["nlev"]


def test_pressure_on_hybrid_levels_carrier_reference_values():
    """The carrier result matches the IFS coefficients the data was generated with."""
    from earthkit.meteo.vertical import array

    ds = _open("parametric_hybrid_ap_137")
    res = _vxr().pressure_on_hybrid_levels(ds, None, None)
    A, B = array.hybrid_level_parameters(137)
    ref = _vxr().pressure_on_hybrid_levels(_cf().surface_pressure(ds), A, B)
    np.testing.assert_allclose(res.values, ref.values, rtol=1e-6, atol=1e-4)


def test_pressure_on_hybrid_levels_carrier_explicit_priority():
    ds = _open("parametric_sigma")
    cf = _cf().hybrid_coefficients(ds)
    res = _vxr().pressure_on_hybrid_levels(ds, cf.A, cf.B)  # only sp is read from the carrier
    ref = _vxr().pressure_on_hybrid_levels(_cf().surface_pressure(ds), cf.A, cf.B)
    _xr().testing.assert_allclose(res, ref)


def test_pressure_on_hybrid_levels_carrier_without_surface_pressure():
    xr = _xr()
    sigma = xr.DataArray([0.2, 0.5, 0.8], dims=["lev"])  # top to surface
    bnds = xr.DataArray([[0.1, 0.3], [0.3, 0.7], [0.7, 0.9]], dims=["lev", "bnds"])
    ds = xr.Dataset(coords=dict(lev=range(1, 4), sigma=sigma, sigma_bnds=bnds))
    attrs = {"standard_name": SN_SIGMA, "formula_terms": "sigma: sigma", "bounds": "sigma_bnds"}
    ds["sigma"].attrs = attrs
    with pytest.raises(ValueError, match="no surface pressure was found"):
        _vxr().pressure_on_hybrid_levels(ds, None, None)


@pytest.mark.parametrize("name", ["parametric_sleve", "parametric_hybrid_height"])
def test_pressure_on_hybrid_levels_carrier_non_hybrid(name):
    with pytest.raises(ValueError, match="cannot be used by the hybrid functions"):
        _vxr().pressure_on_hybrid_levels(_open(name), None, None)


@pytest.mark.parametrize("name", ALL_FILES)
def test_hybrid_profile_functions_error_without_readable_half_levels(name):
    """A DataArray never carries the half levels: the profile functions refuse it, naming the
    parametric functions (the non-hybrid coordinates with the same error message).
    """
    data = _data_var(name)
    fns = _vxr()
    calls = [
        lambda: fns.relative_geopotential_thickness_on_hybrid_levels(data, data, 1e5, None, None),
        lambda: fns.geopotential_on_hybrid_levels(data, data, 0.0, 1e5, None, None),
        lambda: fns.height_on_hybrid_levels(data, data, 0.0, 1e5, None, None),
        lambda: fns.interpolate_hybrid_to_height_levels(data, [100.0], data, data, 0.0, 1e5, None, None),
    ]
    for call in calls:
        with pytest.raises(ValueError) as info:
            call()
        assert "pressure_on_parametric_levels" in str(info.value), str(info.value)


def test_interpolate_hybrid_to_pressure_auto_equals_explicit():
    ds = _open("parametric_hybrid_ap_137")
    cf = _cf().hybrid_coefficients(ds)
    targets = [85000.0, 50000.0]
    auto = _vxr().interpolate_hybrid_to_pressure_levels(ds.t, targets, ds.ps, None, None)
    expl = _vxr().interpolate_hybrid_to_pressure_levels(ds.t, targets, ds.ps, cf.A, cf.B, vertical_dim="level")
    # the data carries its coefficients at the full levels: the same pressure, up to rounding
    # (85000 Pa is below the bottom full-level pressure at the low-ps points: NaN there, as in
    # the explicit computation, since no auxiliary bottom value is given)
    np.testing.assert_allclose(auto.values, expl.values, rtol=1e-9, atol=1e-9, equal_nan=True)
    assert auto.dims == ds.t.dims  # vertical_dim "z" was replaced by the CF one
    # the 50000 Pa level is inside the profile everywhere: no NaN
    assert np.isfinite(auto.sel(level=50000.0).values).all()


def test_interpolate_hybrid_to_pressure_explicit_priority():
    ds = _open("parametric_hybrid_ap_137")
    cf = _cf().hybrid_coefficients(ds)
    res = _vxr().interpolate_hybrid_to_pressure_levels(ds.t, [85000.0], ds.ps, cf.A, cf.B, vertical_dim="level")
    # explicit half levels never take the full-level code path
    assert res.dims == ds.t.dims


def test_interpolate_hybrid_missing_coefficients_plain_data():
    xr = _xr()
    da = xr.DataArray(np.linspace(300.0, 200.0, 5), dims=["z"], coords={"z": range(1, 6)})
    sp = xr.DataArray(1e5)
    for call in [
        lambda: _vxr().interpolate_hybrid_to_pressure_levels(da, [85000.0], sp, None, None),
        lambda: _vxr().interpolate_hybrid_to_height_levels(da, [1000.0], da, da, 0.0, sp, None, None),
    ]:
        with pytest.raises(ValueError, match='"A" and "B" must be provided') as info:
            call()
        assert "pressure_on_parametric_levels" in str(info.value)


def test_cf_read_with_dask_is_lazy():
    dask_array = pytest.importorskip("dask.array")
    ds = _open("parametric_hybrid_ap_137").chunk({"level": 40})
    res = _vxr().interpolate_hybrid_to_pressure_levels(ds.t, [85000.0], ds.ps, None, None)
    assert isinstance(res.data, dask_array.Array)
    np.testing.assert_allclose(res.compute().values, res.values, rtol=0, atol=0)


def test_find_coordinate_on_dataset_and_dataarray():
    ds = _open("parametric_sigma")
    name, var, sn = _cf().find_coordinate(ds)
    assert (name, sn) == ("sigma", SN_SIGMA)
    # on a DataArray only the attached coordinates are searched
    assert _cf().find_coordinate(ds.t)[0] == "sigma"
    assert _cf().find_coordinate(ds.t.drop_vars("sigma")) is None
