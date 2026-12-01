# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

import numpy as np
import pytest

from earthkit.meteo.utils.testing import NO_XARRAY

pytestmark = pytest.mark.skipif(NO_XARRAY, reason="xarray is not installed")

T_SFC = np.array([288.15, 290.0, 275.0, 290.0])
H_SFC = np.array([100.0, 2200.0, 3000.0, 3000.0])
P_SFC = np.array([100000.0, 78000.0, 70000.0, 70000.0])
TARGET_P = np.array([85000.0, 105000.0])

REF_T = np.array([
    [279.3761404060049, 293.7211819249435, 285.3488956941758, 294.42857704742926],
    [290.83740533454284, 303.07481159412237, 297.05478853917333, 299.32528337706367],
])
REF_Z = np.array([
    [14217.921951915694, 14361.339585332338, 13806.411852417126, 12954.764317094425],
    [-3073.864772922168, -3883.7196996812127, -3854.448773489843, -5669.41597931656],
])


def _da(values):
    import xarray as xr

    return xr.DataArray(values, dims="cell", coords={"cell": np.arange(len(values))})


def _levels():
    import xarray as xr

    return xr.DataArray(TARGET_P, dims="z", coords={"z": TARGET_P})


def _funcs():
    import earthkit.meteo.vertical.array as array
    import earthkit.meteo.vertical.xarray as xrv

    return {
        "t": (
            xrv.extrapolate_temperature_to_pressure_levels_below_surface,
            array.extrapolate_temperature_to_pressure_levels_below_surface,
            "air_temperature",
            "K",
        ),
        "z": (
            xrv.extrapolate_geopotential_to_pressure_levels_below_surface,
            array.extrapolate_geopotential_to_pressure_levels_below_surface,
            "geopotential",
            "m2 s-2",
        ),
    }


def _surface(chunks=None):
    """Surface fields on (y=3, x=4): the same length as ``x``."""
    import xarray as xr

    rng = np.random.default_rng(42)
    t = 285.0 + 10.0 * rng.random((3, 4))
    h = 3000.0 * rng.random((3, 4))
    p = 100000.0 - 30000.0 * rng.random((3, 4))
    dims = ["y", "x"]
    coords = {"y": np.arange(3), "x": np.arange(4)}
    out = [xr.DataArray(v, dims=dims, coords=coords) for v in (t, h, p)]
    if chunks is not None:
        out = [v.chunk(chunks) for v in out]
    return out


def test_xr_extrapolate_temperature_to_pressure_levels_below_surface():
    from earthkit.meteo.vertical.xarray import extrapolate_temperature_to_pressure_levels_below_surface

    res = extrapolate_temperature_to_pressure_levels_below_surface(_da(T_SFC), _da(H_SFC), _da(P_SFC), _levels())

    assert set(res.dims) == {"cell", "z"}
    np.testing.assert_allclose(res["z"].values, TARGET_P)
    assert res.attrs["standard_name"] == "air_temperature"
    assert res.attrs["units"] == "K"
    np.testing.assert_allclose(res.transpose("z", "cell").values, REF_T, rtol=1e-10)


def test_xr_extrapolate_geopotential_to_pressure_levels_below_surface():
    from earthkit.meteo.vertical.xarray import extrapolate_geopotential_to_pressure_levels_below_surface

    res = extrapolate_geopotential_to_pressure_levels_below_surface(_da(T_SFC), _da(H_SFC), _da(P_SFC), _levels())

    assert set(res.dims) == {"cell", "z"}
    np.testing.assert_allclose(res["z"].values, TARGET_P)
    assert res.attrs["standard_name"] == "geopotential"
    assert res.attrs["units"] == "m2 s-2"
    np.testing.assert_allclose(res.transpose("z", "cell").values, REF_Z, rtol=1e-10)


@pytest.mark.parametrize("key", ["t", "z"])
def test_xr_extrapolate_number_target(key):
    func, array_func, name, units = _funcs()[key]
    t, h, p = _surface()

    res = func(t, h, p, 105000.0)

    assert res.dims == ("y", "x")
    assert res.attrs["standard_name"] == name
    assert res.attrs["units"] == units
    np.testing.assert_allclose(res.values, array_func(t.values, h.values, p.values, 105000.0), rtol=1e-12)


@pytest.mark.parametrize("key", ["t", "z"])
@pytest.mark.parametrize(
    "target",
    [
        [85000.0, 105000.0, 90000.0],
        (85000.0, 105000.0, 90000.0),
        np.array([85000.0, 105000.0, 90000.0]),
        [85000, 105000],
    ],
    ids=["list", "tuple", "ndarray", "int_list"],
)
def test_xr_extrapolate_levels_target(key, target):
    func, array_func, name, units = _funcs()[key]
    t, h, p = _surface()
    levels = np.asarray(target)

    res = func(t, h, p, target)

    assert res.dims == ("z", "y", "x")
    np.testing.assert_array_equal(res["z"].values, levels)
    assert res.attrs["standard_name"] == name
    assert res.attrs["units"] == units
    ref = array_func(t.values, h.values, p.values, levels.astype(float))
    np.testing.assert_allclose(res.values, ref, rtol=1e-12)


@pytest.mark.parametrize("key", ["t", "z"])
def test_xr_extrapolate_1d_target_not_matched_with_surface_dim(key):
    # 4 target levels on a surface with x=4: the values must not be taken as one value per x
    func, array_func, _, _ = _funcs()[key]
    t, h, p = _surface()
    target = np.array([80000.0, 90000.0, 100000.0, 105000.0])
    assert target.shape[0] == t.sizes["x"]

    res = func(t, h, p, target)

    assert res.dims == ("z", "y", "x")
    assert res.shape == (4, 3, 4)
    np.testing.assert_allclose(res.values, array_func(t.values, h.values, p.values, target), rtol=1e-12)
    # not the per-point values along x
    for i, value in enumerate(target):
        np.testing.assert_allclose(res.isel(z=i).values, array_func(t.values, h.values, p.values, value), rtol=1e-12)


@pytest.mark.parametrize("key", ["t", "z"])
def test_xr_extrapolate_levels_target_1d_surface(key):
    func, array_func, _, _ = _funcs()[key]

    res = func(_da(T_SFC), _da(H_SFC), _da(P_SFC), list(TARGET_P))

    assert res.dims == ("z", "cell")
    np.testing.assert_allclose(res.values, REF_T if key == "t" else REF_Z, rtol=1e-10)


@pytest.mark.parametrize("key", ["t", "z"])
def test_xr_extrapolate_dataarray_target_unchanged(key):
    import xarray as xr

    func, array_func, _, _ = _funcs()[key]
    t, h, p = _surface()
    levels = xr.DataArray(TARGET_P, dims="lev", coords={"lev": TARGET_P})

    res = func(t, h, p, levels, vertical_dim="ignored")

    assert set(res.dims) == {"lev", "y", "x"}
    assert "ignored" not in res.dims
    ref = array_func(t.values, h.values, p.values, TARGET_P)
    np.testing.assert_allclose(res.transpose("lev", "y", "x").values, ref, rtol=1e-12)

    # a DataArray target varying along the surface dims
    nd = xr.DataArray(
        np.broadcast_to(TARGET_P[:, None, None], (2, 3, 4)).copy(), dims=("lev", "y", "x"), coords=t.coords
    )
    res = func(t, h, p, nd)
    np.testing.assert_allclose(res.transpose("lev", "y", "x").values, ref, rtol=1e-12)


@pytest.mark.parametrize("key", ["t", "z"])
def test_xr_extrapolate_custom_vertical_dim(key):
    func, array_func, _, _ = _funcs()[key]
    t, h, p = _surface()

    res = func(t, h, p, [85000.0, 105000.0], vertical_dim="plev")

    assert res.dims == ("plev", "y", "x")
    np.testing.assert_array_equal(res["plev"].values, TARGET_P)
    assert "z" not in res.dims
    np.testing.assert_allclose(res.values, array_func(t.values, h.values, p.values, TARGET_P), rtol=1e-12)


@pytest.mark.parametrize("key", ["t", "z"])
def test_xr_extrapolate_vertical_dim_clash(key):
    func = _funcs()[key][0]
    t, h, p = _surface()

    # dimension of one of the inputs
    with pytest.raises(ValueError, match="vertical_dim"):
        func(t, h, p, [85000.0, 105000.0], vertical_dim="x")

    # dimension of another input only
    with pytest.raises(ValueError, match="vertical_dim"):
        func(t, h.rename({"x": "z"}), p, [85000.0, 105000.0])

    # not an error for a number
    assert func(t, h, p, 105000.0, vertical_dim="x").dims == ("y", "x")


@pytest.mark.parametrize("key", ["t", "z"])
def test_xr_extrapolate_nd_numpy_target(key):
    func = _funcs()[key][0]
    t, h, p = _surface()

    with pytest.raises(ValueError, match="DataArray"):
        func(t, h, p, np.full((3, 4), 100000.0))

    with pytest.raises(ValueError, match="DataArray"):
        func(t, h, p, [[85000.0, 105000.0]])


@pytest.mark.parametrize("key", ["t", "z"])
@pytest.mark.parametrize("target", [105000.0, [85000.0, 105000.0], np.array([80000.0, 90000.0, 100000.0, 105000.0])])
def test_xr_extrapolate_dask_lazy(key, target):
    da = pytest.importorskip("dask.array")

    func = _funcs()[key][0]
    t, h, p = _surface()
    tc, hc, pc = _surface(chunks={"y": 2, "x": 2})

    res = func(tc, hc, pc, target)

    assert isinstance(res.data, da.Array)
    expected = func(t, h, p, target)
    assert res.dims == expected.dims
    np.testing.assert_allclose(res.compute().values, expected.values, rtol=1e-12)
