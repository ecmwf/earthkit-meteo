# (C) Copyright 2021 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

import numpy as np
import pytest
from numpy.testing import assert_allclose

from earthkit.meteo.utils.testing import NO_XARRAY

# These tests reuse the same test cases as in test_array_monotonic.py

# The type of the input data per level is encoded in the test name as three letters with:
#   s: scalar
#   a: array
#
# So, e.g. "s_a_s" means the following input data on a level:
#  - data is scalar
#  - coord is array
#  - target_coord is scalar


def _make_xr(xp, data, coord, vdim):
    """Make xarray Dataset from data and coord arrays."""
    import xarray as xr

    data_is_scalar = xp.ndim(data[0]) == 0
    coord_is_scalar = xp.ndim(coord[0]) == 0

    if data_is_scalar and coord_is_scalar:
        data_da = xr.DataArray(
            data,
            dims=(vdim,),
            coords={vdim: coord},
        )

        ds = xr.Dataset({"data": data_da})

    elif not data_is_scalar and coord_is_scalar:
        data_da = xr.DataArray(
            data,
            dims=(vdim, "x"),
            coords={vdim: coord},
        )

        ds = xr.Dataset({"data": data_da})

    elif not data_is_scalar and not coord_is_scalar:
        assert data.shape == coord.shape

        data_da = xr.DataArray(
            data,
            dims=(vdim, "x"),
            coords={"coord": ((vdim, "x"), coord)},
        )

        ds = xr.Dataset({"data": data_da})

    return ds


def _get_data():
    import os
    import sys

    here = os.path.dirname(__file__)
    sys.path.insert(0, here)

    from _monotonic_cases import cases

    return cases


DATA = _get_data()


def make_input(conf_id):
    if NO_XARRAY:
        return []

    params = []
    for d in DATA[conf_id]:
        data, coord, target_coord, mode, expected_data = d
        for vdim in ("z", "level"):
            params.append(pytest.param(*_make_input_xr(data, coord, target_coord, expected_data, vdim), mode))
    return params


def _make_input_xr(data, coord, target_coord, expected_data, vdim, xp=np, device="cpu"):
    data = xp.asarray(data, device=device)
    coord = xp.asarray(coord, device=device)
    target_coord = xp.asarray(target_coord, device=device)
    expected_data = xp.asarray(expected_data, device=device)

    ds_input = _make_xr(xp, data, coord, vdim)
    ds_expected = _make_xr(xp, expected_data, target_coord, vdim)

    return ds_input, ds_expected, vdim


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@pytest.mark.parametrize("ds_input,ds_expected,vdim,mode", make_input("pressure_s_s_s"))
def test_xr_interpolate_monotonic_s_s_s(ds_input, ds_expected, vdim, mode):
    from earthkit.meteo.vertical import interpolate_monotonic

    observed = interpolate_monotonic(
        ds_input.data,
        ds_input[vdim],
        ds_expected[vdim].values,
        "isobaricInhPa",
        mode,
        vertical_dim=vdim,
    )
    assert_allclose(observed, ds_expected.data)


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@pytest.mark.parametrize("ds_input,ds_expected,vdim,mode", make_input("pressure_a_a_s"))
def test_xr_interpolate_monotonic_a_a_s(ds_input, ds_expected, vdim, mode):
    from earthkit.meteo.vertical import interpolate_monotonic

    observed = interpolate_monotonic(
        ds_input.data,
        ds_input.coord,
        ds_expected[vdim].values,
        "isobaricInhPa",
        mode,
        vertical_dim=vdim,
    )
    assert_allclose(observed, ds_expected.data)


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@pytest.mark.parametrize("ds_input,ds_expected,vdim,mode", make_input("pressure_a_s_s"))
def test_xr_interpolate_monotonic_a_s_s(ds_input, ds_expected, vdim, mode):
    from earthkit.meteo.vertical import interpolate_monotonic

    observed = interpolate_monotonic(
        ds_input.data,
        ds_input[vdim],
        ds_expected[vdim].values,
        "isobaricInhPa",
        mode,
        vertical_dim=vdim,
    )
    assert_allclose(observed, ds_expected.data)


# ---------------------------------------------------------------------------------------------
# Output layout, targets, aux levels, errors and dask
# ---------------------------------------------------------------------------------------------

NZ, NY, NX = 6, 4, 5


def _columns(seed=0, z_position=1, dtype=np.float64):
    """Data and descending pressure with the vertical dimension "z" at ``z_position``.

    Returns the DataArrays and the numpy arrays with the vertical axis first.
    """
    import xarray as xr

    rng = np.random.default_rng(seed)
    p = np.linspace(100.0, 1000.0, NZ)[::-1, None, None] + rng.uniform(-20.0, 20.0, size=(NZ, NY, NX))
    d = rng.normal(loc=270.0, scale=5.0, size=(NZ, NY, NX))
    p, d = p.astype(dtype), d.astype(dtype)

    dims = ["y", "x"]
    dims.insert(z_position, "z")
    coords = {
        "y": np.arange(NY) * 10,
        "x": np.arange(NX) * 0.5,
        "z": np.arange(NZ) + 100,
        "lat": ("y", np.arange(NY) * 1.5),
        "scalar": 7,
        "pz": (dims, np.moveaxis(p, 0, z_position)),
    }
    data = xr.DataArray(
        np.moveaxis(d, 0, z_position),
        dims=dims,
        coords=coords,
        name="t",
        attrs={"units": "K", "long_name": "temperature"},
    )
    pressure = xr.DataArray(np.moveaxis(p, 0, z_position), dims=dims, coords={"y": coords["y"], "x": coords["x"]})
    return data, pressure, d, p


def _array_reference(d, p, target, z_position, **kwargs):
    import earthkit.meteo.vertical.array as array

    return np.moveaxis(array.interpolate_monotonic(d, p, target, **kwargs), 0, z_position)


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@pytest.mark.parametrize("z_position", [0, 1, 2])
@pytest.mark.parametrize("interpolation", ["linear", "log", "nearest"])
def test_xr_interpolate_monotonic_layout(z_position, interpolation):
    from earthkit.meteo.vertical import interpolate_monotonic

    data, pressure, d, p = _columns(z_position=z_position)
    target = [800.0, 500.0, 250.0]

    result = interpolate_monotonic(data, pressure, target, "isobaricInhPa", interpolation, vertical_dim="z")

    assert result.dims == data.dims
    assert result.sizes["z"] == 3
    np.testing.assert_array_equal(result["z"].values, target)
    assert result.name == "t"
    assert result.attrs == data.attrs
    # the coordinates that do not depend on the vertical dimension are kept
    assert set(result.coords) == {"y", "x", "z", "lat", "scalar"}
    np.testing.assert_array_equal(result["lat"].values, data["lat"].values)
    assert result["scalar"].item() == 7
    assert result.dtype == data.dtype
    np.testing.assert_allclose(
        result.values, _array_reference(d, p, target, z_position, interpolation=interpolation), equal_nan=True
    )


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
def test_xr_interpolate_monotonic_float32():
    from earthkit.meteo.vertical import interpolate_monotonic

    data, pressure, _, _ = _columns(dtype=np.float32)

    assert interpolate_monotonic(data, pressure, [500.0]).dtype == np.float32


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@pytest.mark.parametrize(
    "target",
    [[500.0, 300.0], (500.0, 300.0), np.array([500.0, 300.0]), np.array([500, 300])],
    ids=["list", "tuple", "array", "int_array"],
)
def test_xr_interpolate_monotonic_1d_targets(target):
    from earthkit.meteo.vertical import interpolate_monotonic

    data, pressure, d, p = _columns()

    result = interpolate_monotonic(data, pressure, target)

    np.testing.assert_array_equal(result["z"].values, target)
    np.testing.assert_allclose(result.values, _array_reference(d, p, [500.0, 300.0], 1))


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@pytest.mark.parametrize("target", [500.0, np.float64(500.0), np.array(500.0)])
def test_xr_interpolate_monotonic_scalar_target(target):
    from earthkit.meteo.vertical import interpolate_monotonic

    data, pressure, d, p = _columns()

    result = interpolate_monotonic(data, pressure, target)

    assert result.dims == data.dims
    assert result.sizes["z"] == 1
    np.testing.assert_array_equal(result["z"].values, [500.0])
    np.testing.assert_allclose(result.values, _array_reference(d, p, [500.0], 1))


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
def test_xr_interpolate_monotonic_target_dataarray_1d():
    import xarray as xr

    from earthkit.meteo.vertical import interpolate_monotonic

    data, pressure, d, p = _columns()
    target = xr.DataArray([500.0, 300.0], dims="z", coords={"z": ["a", "b"]})

    result = interpolate_monotonic(data, pressure, target)

    assert result.dims == data.dims
    np.testing.assert_array_equal(result["z"].values, ["a", "b"])
    np.testing.assert_allclose(result.values, _array_reference(d, p, [500.0, 300.0], 1))

    # without a coordinate the output levels are labelled by their index
    result = interpolate_monotonic(data, pressure, xr.DataArray([500.0, 300.0], dims="z"))
    np.testing.assert_array_equal(result["z"].values, [0, 1])
    np.testing.assert_allclose(result.values, _array_reference(d, p, [500.0, 300.0], 1))


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@pytest.mark.parametrize("target_dims", [("y", "z", "x"), ("x", "z", "y"), ("z", "x"), ("z", "y"), ("z",)])
def test_xr_interpolate_monotonic_target_dataarray_nd(target_dims):
    """The target levels vary over the dimensions of the data they have, matched by name."""
    import xarray as xr

    from earthkit.meteo.vertical import interpolate_monotonic

    data, pressure, d, p = _columns()
    sizes = {"y": NY, "x": NX, "z": 3}
    rng = np.random.default_rng(1)
    values = rng.uniform(300.0, 800.0, size=[sizes[dim] for dim in target_dims])
    target = xr.DataArray(values, dims=target_dims, coords={"z": [10, 20, 30]})

    result = interpolate_monotonic(data, pressure, target)

    assert result.dims == data.dims
    np.testing.assert_array_equal(result["z"].values, [10, 20, 30])
    full = target.broadcast_like(data.isel(z=0, drop=True)).transpose("z", "y", "x").values
    np.testing.assert_allclose(result.transpose("z", "y", "x").values, _array_reference(d, p, full, 0))


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
def test_xr_interpolate_monotonic_target_errors():
    import xarray as xr

    from earthkit.meteo.vertical import interpolate_monotonic

    data, pressure, _, _ = _columns()

    with pytest.raises(ValueError, match="wrap it into a DataArray"):
        interpolate_monotonic(data, pressure, np.full((3, NX), 500.0))
    with pytest.raises(ValueError, match='dimension "z"'):
        interpolate_monotonic(data, pressure, xr.DataArray([500.0, 300.0], dims="x"))
    with pytest.raises(ValueError, match="must be dimensions of"):
        interpolate_monotonic(data, pressure, xr.DataArray([500.0, 300.0], dims="level"))
    with pytest.raises(ValueError, match="must be dimensions of"):
        interpolate_monotonic(data, pressure, xr.DataArray(np.full((3, 2), 500.0), dims=("z", "w")))


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@pytest.mark.parametrize("aux_kind", ["numbers", "dataarrays", "mixed"])
@pytest.mark.parametrize("z_position", [0, 2])
def test_xr_interpolate_monotonic_aux(aux_kind, z_position):
    import xarray as xr

    from earthkit.meteo.vertical import interpolate_monotonic

    data, pressure, d, p = _columns(z_position=z_position)
    target = [1100.0, 900.0, 500.0, 50.0, 20.0]
    rng_aux = aux_t = np.random.default_rng(5).uniform(200.0, 300.0, size=(NY, NX))
    aux = {
        "aux_max_level_data": 310.0,
        "aux_max_level_coord": 1200.0,
        "aux_min_level_data": xr.DataArray(aux_t, dims=("y", "x"), coords={"y": data["y"], "x": data["x"]}),
        "aux_min_level_coord": 10.0,
    }
    if aux_kind == "dataarrays":
        aux["aux_max_level_data"] = xr.DataArray(np.full((NY, NX), 310.0), dims=("y", "x"))
        aux["aux_min_level_coord"] = xr.DataArray(np.full((NY, NX), 10.0), dims=("y", "x"))
    elif aux_kind == "numbers":
        aux["aux_min_level_data"] = 260.0
        rng_aux = np.full((NY, NX), 260.0)

    result = interpolate_monotonic(data, pressure, target, **aux)

    expected = _array_reference(
        d,
        p,
        target,
        z_position,
        aux_max_level_data=310.0,
        aux_max_level_coord=1200.0,
        aux_min_level_data=rng_aux,
        aux_min_level_coord=10.0,
    )
    assert result.dims == data.dims
    np.testing.assert_allclose(result.values, expected, equal_nan=True)
    # the aux levels extend the range: 1100 and 20 are inside it, and nothing is lost without them
    assert np.isfinite(result.values).all()
    without = interpolate_monotonic(data, pressure, target)
    assert np.isnan(without.values).any()


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
def test_xr_interpolate_monotonic_aux_1d_profile():
    import xarray as xr

    from earthkit.meteo.vertical import interpolate_monotonic

    data = xr.DataArray([10.0, 20.0, 30.0], dims="z")
    coords = xr.DataArray([1000.0, 900.0, 800.0], dims="z")

    result = interpolate_monotonic(
        data,
        coords,
        [1100.0, 950.0, 700.0, 600.0],
        aux_max_level_data=5.0,
        aux_max_level_coord=1100.0,
        aux_min_level_data=40.0,
        aux_min_level_coord=700.0,
    )

    np.testing.assert_allclose(result.values, [5.0, 15.0, 40.0, np.nan], equal_nan=True)


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@pytest.mark.parametrize(
    "aux,error",
    [
        ({"aux_max_level_data": 1.0}, "must be given together"),
        ({"aux_min_level_coord": 1.0}, "must be given together"),
        ({"aux_max_level_data": [1.0, 2.0], "aux_max_level_coord": 1.0}, "number or an xarray.DataArray"),
    ],
)
def test_xr_interpolate_monotonic_aux_errors(aux, error):
    from earthkit.meteo.vertical import interpolate_monotonic

    data, pressure, _, _ = _columns()

    with pytest.raises((ValueError, TypeError), match=error):
        interpolate_monotonic(data, pressure, [500.0], **aux)


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
def test_xr_interpolate_monotonic_unknown_kwargs():
    from earthkit.meteo.vertical import interpolate_monotonic
    from earthkit.meteo.vertical.xarray import interpolate_monotonic as xr_interpolate_monotonic

    data, pressure, _, _ = _columns()

    with pytest.raises(TypeError, match="unexpected keyword argument 'foo'"):
        xr_interpolate_monotonic(data, pressure, [500.0], foo=1)
    with pytest.raises(TypeError):
        interpolate_monotonic(data, pressure, [500.0], foo=1)


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
def test_xr_interpolate_monotonic_coord_type_is_unused():
    from earthkit.meteo.vertical import interpolate_monotonic

    data, pressure, _, _ = _columns()

    a = interpolate_monotonic(data, pressure, [500.0])
    b = interpolate_monotonic(data, pressure, [500.0], coord_type="isobaricInhPa")

    assert a.identical(b)


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
def test_xr_interpolate_monotonic_input_errors():
    import xarray as xr

    from earthkit.meteo.vertical import interpolate_monotonic

    data, pressure, _, _ = _columns()

    with pytest.raises(ValueError, match="Unknown interpolation"):
        interpolate_monotonic(data, pressure, [500.0], interpolation="cubic")
    with pytest.raises(ValueError, match="not in the dimensions"):
        interpolate_monotonic(data, pressure, [500.0], vertical_dim="level")
    with pytest.raises(ValueError, match="must have the vertical dimension"):
        interpolate_monotonic(data, pressure.isel(z=0), [500.0])
    with pytest.raises(ValueError, match="level"):
        interpolate_monotonic(data, pressure.isel(z=slice(0, 3)), [500.0])
    with pytest.raises(ValueError, match="must be dimensions of"):
        interpolate_monotonic(data.isel(y=0), pressure, [500.0])
    with pytest.raises(TypeError, match="xarray.DataArray"):
        interpolate_monotonic(data, pressure.values, [500.0])
    with pytest.raises(ValueError, match="must be 1D|The dimensions"):
        interpolate_monotonic(data, xr.DataArray(np.zeros((NZ, 3)), dims=("z", "w")), [500.0])


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
def test_xr_interpolate_monotonic_coord_labels_ignored():
    """The vertical values of the coordinates are matched by position, whatever their labels."""
    from earthkit.meteo.vertical import interpolate_monotonic

    data, pressure, d, p = _columns()
    labelled = pressure.assign_coords(z=np.arange(NZ) * 1000)

    result = interpolate_monotonic(data, labelled, [500.0, 300.0])

    np.testing.assert_allclose(result.values, _array_reference(d, p, [500.0, 300.0], 1))


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
def test_xr_interpolate_monotonic_horizontal_labels_must_match():
    from earthkit.meteo.vertical import interpolate_monotonic

    data, pressure, _, _ = _columns()

    with pytest.raises(ValueError, match="exact"):
        interpolate_monotonic(data, pressure.assign_coords(x=pressure["x"] + 1), [500.0])


# dask


def _scheduler_counter():
    """Dask scheduler that counts the computations."""
    import dask

    calls = []

    def get(dsk, keys, **kwargs):
        calls.append(1)
        return dask.get(dsk, keys, **kwargs)

    return calls, get


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@pytest.mark.parametrize(
    "chunks",
    [{"x": 2}, {"y": 3, "x": 2}, {"z": 2}, {"z": 2, "x": 3}, {"z": NZ}],
    ids=["x", "y_x", "z", "z_x", "full_z"],
)
@pytest.mark.parametrize("interpolation", ["linear", "log", "nearest"])
def test_xr_interpolate_monotonic_dask(chunks, interpolation):
    import dask
    import dask.array

    from earthkit.meteo.vertical import interpolate_monotonic

    data, pressure, _, _ = _columns()
    target = [1100.0, 800.0, 500.0, 250.0]
    expected = interpolate_monotonic(data, pressure, target, interpolation=interpolation)

    calls, get = _scheduler_counter()
    with dask.config.set(scheduler=get):
        # the coordinates have other chunks than the data along the vertical dimension
        other = {k: (v + 1 if k == "z" and v < NZ else v) for k, v in chunks.items()}
        result = interpolate_monotonic(data.chunk(chunks), pressure.chunk(other), target, interpolation=interpolation)
        assert isinstance(result.data, dask.array.Array)
        assert result.dims == data.dims
        assert result.sizes["z"] == len(target)
        assert result.dtype == data.dtype
        # the metadata is there without computing
        np.testing.assert_array_equal(result["z"].values, target)
        assert result.name == "t" and result.attrs == data.attrs
        assert not calls

    with dask.config.set(scheduler=get):
        computed = result.compute()
    assert calls
    np.testing.assert_allclose(computed.values, expected.values, equal_nan=True)
    assert computed.identical(expected)


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
def test_xr_interpolate_monotonic_dask_nd_target_and_aux():
    import dask
    import dask.array
    import xarray as xr

    from earthkit.meteo.vertical import interpolate_monotonic

    data, pressure, _, _ = _columns()
    rng = np.random.default_rng(2)
    target = xr.DataArray(rng.uniform(100.0, 1100.0, size=(NY, 4, NX)), dims=("y", "z", "x"))
    aux = {
        "aux_max_level_data": xr.DataArray(np.full((NY, NX), 310.0), dims=("y", "x")),
        "aux_max_level_coord": 1200.0,
    }
    expected = interpolate_monotonic(data, pressure, target, **aux)

    calls, get = _scheduler_counter()
    with dask.config.set(scheduler=get):
        result = interpolate_monotonic(
            data.chunk({"x": 2}),
            pressure.chunk({"y": 2}),
            target.chunk({"y": 3}),
            aux_max_level_data=aux["aux_max_level_data"].chunk({"x": 4}),
            aux_max_level_coord=1200.0,
        )
        assert isinstance(result.data, dask.array.Array)
        assert not calls

    np.testing.assert_allclose(result.compute().values, expected.values, equal_nan=True)


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
def test_xr_interpolate_to_pressure_dask():
    import dask
    import dask.array

    from earthkit.meteo.vertical.xarray import interpolate_to_pressure_levels

    data, pressure, _, _ = _columns()
    pressure = pressure * 100.0
    target = [800.0, 300.0, 500.0]
    expected = interpolate_to_pressure_levels(
        data, pressure, target, "hPa", aux_max_level_data=300.0, aux_max_level_coord=1.2e5
    )

    calls, get = _scheduler_counter()
    with dask.config.set(scheduler=get):
        result = interpolate_to_pressure_levels(
            data.chunk({"z": 2, "x": 2}),
            pressure.chunk({"x": 3}),
            target,
            "hPa",
            aux_max_level_data=300.0,
            aux_max_level_coord=1.2e5,
        )
        assert isinstance(result.data, dask.array.Array)
        np.testing.assert_allclose(result["z"].values, [30000.0, 50000.0, 80000.0])
        assert not calls

    np.testing.assert_allclose(result.compute().values, expected.values, equal_nan=True)


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
def test_xr_interpolate_to_pressure_dask_errors_are_eager():
    import dask  # noqa: F401

    from earthkit.meteo.vertical import interpolate_to_pressure_levels

    data, pressure, _, _ = _columns()

    with pytest.raises(ValueError, match="out of range"):
        interpolate_to_pressure_levels(data.chunk({"x": 2}), pressure.chunk({"x": 2}), [0.1])
    with pytest.raises(ValueError, match="Unknown interpolation"):
        interpolate_to_pressure_levels(data.chunk({"x": 2}), pressure.chunk({"x": 2}), [500.0], interpolation="x")


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
def test_xr_interpolate_to_pressure_aux():
    from earthkit.meteo.vertical.xarray import interpolate_to_pressure_levels

    data, pressure, d, p = _columns()
    pressure = pressure * 100.0

    result = interpolate_to_pressure_levels(
        data, pressure, [1100.0, 500.0], "hPa", aux_max_level_data=300.0, aux_max_level_coord=1.2e5
    )

    assert result.dims == data.dims
    np.testing.assert_allclose(result["z"].values, [50000.0, 110000.0])
    np.testing.assert_allclose(
        result.values,
        _array_reference(d, p * 100.0, [50000.0, 110000.0], 1, aux_max_level_data=300.0, aux_max_level_coord=1.2e5),
    )
    assert np.isfinite(result.values).all()
