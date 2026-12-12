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
@pytest.mark.parametrize("chunked", [False, True], ids=["eager", "dask"])
@pytest.mark.parametrize("function", ["interpolate_monotonic", "interpolate_to_pressure_levels"])
def test_xr_interpolate_complex_input(function, chunked):
    """Complex data keep their data type, also when the dask result is not computed yet."""
    import xarray as xr

    import earthkit.meteo.vertical as vertical

    data = xr.DataArray(np.array([[1 + 2j, 3 + 4j]]), dims=["x", "z"])
    pressure = xr.DataArray(np.array([[10000.0, 20000.0]]), dims=["x", "z"])
    if chunked:
        data, pressure = data.chunk({"x": 1}), pressure.chunk({"x": 1})

    result = getattr(vertical, function)(data, pressure, [15000.0])

    assert result.dtype == np.complex128
    computed = result.compute()
    assert computed.dtype == np.complex128
    np.testing.assert_allclose(computed.values, [[2 + 3j]])
    # a later reduction must keep the imaginary part
    np.testing.assert_allclose(result.sum().compute().values, 2 + 3j)


def _integer_columns(dtype):
    """Integer data and pressure with the matching float64 DataArrays, on the dims ("y", "z", "x").

    The pressure (Pa) decreases by 10000 Pa per level: the values stay strictly monotonic and
    fit into uint16. Returns ``(data, pressure, fdata, fpressure)``: DataArrays holding the same
    values, the first two with the integer ``dtype`` data type and the last two as float64.
    """
    import xarray as xr

    rng = np.random.default_rng(3)
    # whole numbers: the float64 and the integer values are the same
    d = np.round(rng.normal(loc=270.0, scale=5.0, size=(NZ, NY, NX)))
    p = 10000.0 * (NZ - np.arange(NZ))[:, None, None] + np.round(rng.uniform(-2000.0, 2000.0, size=(NY, NX)))
    dims = ["y", "z", "x"]

    def make(values):
        return xr.DataArray(np.moveaxis(values, 0, 1), dims=dims)

    return make(d.astype(dtype)), make(p.astype(dtype)), make(d), make(p)


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@pytest.mark.parametrize("chunked", [False, True], ids=["eager", "dask"])
@pytest.mark.parametrize("dtype", ["int32", "uint16"])
def test_xr_interpolate_monotonic_integer_input(dtype, chunked):
    """Integer data and coordinates are interpolated as float64, also when the dask result
    is not computed yet.
    """
    from earthkit.meteo.vertical import interpolate_monotonic

    data, pressure, fdata, fpressure = _integer_columns(dtype)
    if chunked:
        import dask.array

        data, pressure = data.chunk({"x": 2}), pressure.chunk({"x": 2})
    target = [55000.0, 30000.0, 12000.0]
    expected = interpolate_monotonic(fdata, fpressure, target)

    result = interpolate_monotonic(data, pressure, target)
    assert result.dtype == np.float64
    if chunked:
        assert isinstance(result.data, dask.array.Array)
    computed = result.compute()
    assert computed.dtype == np.float64
    np.testing.assert_allclose(computed.values, expected.values, equal_nan=True)


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@pytest.mark.parametrize("chunked", [False, True], ids=["eager", "dask"])
@pytest.mark.parametrize("dtype", ["int32", "uint16"])
def test_xr_interpolate_to_pressure_integer_input(dtype, chunked):
    """The same as above for :func:`interpolate_to_pressure_levels`."""
    from earthkit.meteo.vertical import interpolate_to_pressure_levels

    data, pressure, fdata, fpressure = _integer_columns(dtype)
    if chunked:
        import dask.array

        data, pressure = data.chunk({"x": 2}), pressure.chunk({"x": 2})
    target = [55000.0, 30000.0, 12000.0]
    expected = interpolate_to_pressure_levels(fdata, fpressure, target)

    result = interpolate_to_pressure_levels(data, pressure, target)
    assert result.dtype == np.float64
    if chunked:
        assert isinstance(result.data, dask.array.Array)
    computed = result.compute()
    assert computed.dtype == np.float64
    np.testing.assert_allclose(computed.values, expected.values, equal_nan=True)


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


# ---------------------------------------------------------------------------------------------
# The check that the vertical coordinate is monotonic
# ---------------------------------------------------------------------------------------------

NOT_MONOTONIC = "target data is not monotonic in the vertical dimension"

# the two functions that check their vertical coordinate, and the two modules they come from
CHECK_NAMES = pytest.mark.parametrize(
    "name", ["interpolate_monotonic", "interpolate_to_pressure_levels"], ids=["monotonic", "pressure"]
)
CHECK_PATHS = pytest.mark.parametrize("path", ["vertical", "vertical.xarray"], ids=["dispatch", "xarray"])


def _check_func(name, path):
    """The function ``name`` of :mod:`earthkit.meteo.vertical` or of its ``xarray`` submodule."""
    if path == "vertical":
        import earthkit.meteo.vertical as module
    else:
        from earthkit.meteo.vertical import xarray as module

    return getattr(module, name)


def _check_columns(coord, data=None, name="t"):
    """The ``data`` and ``coords`` DataArrays of coordinate ``coord``, with the dimensions ("x", "z").

    ``coord`` is one column or a list of them, along the last axis. ``data`` defaults to the level
    index times 10; one row of it is used for every column.
    """
    import xarray as xr

    coords = np.atleast_2d(np.asarray(coord, dtype=float))
    if data is None:
        values = np.tile(np.arange(coords.shape[1]) * 10.0, (coords.shape[0], 1))
    else:
        values = np.broadcast_to(np.atleast_2d(np.asarray(data, dtype=float)), coords.shape)
    return (
        xr.DataArray(np.array(values), dims=("x", "z"), name=name),
        xr.DataArray(coords, dims=("x", "z")),
    )


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@CHECK_NAMES
@CHECK_PATHS
def test_xr_monotonic_check_accepts_both_directions(name, path):
    """An increasing and a decreasing coordinate are both accepted, with the values of each column."""
    func = _check_func(name, path)

    for coord, expected in (
        ([1000.0, 900.0, 800.0], [[5.0]]),  # decreasing: 950 is between 1000 and 900
        ([800.0, 900.0, 1000.0], [[15.0]]),  # increasing
        ([[1000.0, 900.0, 800.0], [1100.0, 950.0, 890.0]], [[5.0], [10.0]]),  # all decreasing columns
        ([[800.0, 900.0, 1000.0], [700.0, 950.0, 1200.0]], [[15.0], [10.0]]),  # all increasing columns
    ):
        data, coords = _check_columns(coord)
        np.testing.assert_allclose(func(data, coords, [950.0], vertical_dim="z").values, expected)


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@CHECK_NAMES
@CHECK_PATHS
def test_xr_monotonic_check_more_dimensions(name, path):
    """The block of a data with more dimensions is checked column by column, with the vertical last."""
    func = _check_func(name, path)
    data, coords = _check_columns([[1000.0, 900.0, 800.0], [1100.0, 950.0, 890.0]])
    data, coords = data.expand_dims("level"), coords.expand_dims("level")

    result = func(data, coords, [950.0], vertical_dim="z")
    assert result.dims == ("level", "x", "z")
    np.testing.assert_allclose(result.values, [[[5.0], [10.0]]])

    # the same block with one column going the other way
    other = _check_columns([[1000.0, 900.0, 800.0], [800.0, 900.0, 1000.0]])
    with pytest.raises(ValueError, match=NOT_MONOTONIC):
        func(other[0].expand_dims("level"), other[1].expand_dims("level"), [950.0], vertical_dim="z")


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@CHECK_NAMES
@CHECK_PATHS
@pytest.mark.parametrize(
    "coord",
    [
        pytest.param([[1000.0, 900.0, 950.0, 800.0]], id="reversal"),
        pytest.param([[1000.0, 900.0, 900.0, 800.0]], id="equal_neighbours"),
        pytest.param([[1000.0, 1000.0]], id="constant"),
        pytest.param([[1000.0, np.nan, 1000.0]], id="equal_after_nan"),
        pytest.param([[1000.0, np.nan, 1100.0, 900.0]], id="reversal_after_nan"),
        pytest.param([[900.0, np.nan, 800.0, 1000.0]], id="reversal_after_nan_upwards"),
        pytest.param([[np.nan, 1000.0, np.inf, 1100.0, 900.0, np.nan]], id="reversal_between_non_finite"),
        pytest.param([[1100.0, 1000.0, 900.0], [900.0, 1000.0, 1100.0]], id="mixed_directions"),
        pytest.param([[np.nan] * 3, [1100.0, 1000.0, 900.0], [900.0, 1000.0, 1100.0]], id="mixed_with_nan_column"),
        pytest.param(
            [[np.nan, 1000.0, np.nan], [1100.0, 1000.0, 900.0], [800.0, 900.0, 1000.0]],
            id="mixed_with_one_finite_value",
        ),
    ],
)
def test_xr_monotonic_check_raises(name, path, coord):
    """A column that is not strictly monotonic, or that goes another way than its block, raises."""
    func = _check_func(name, path)
    data, coords = _check_columns(coord)

    with pytest.raises(ValueError, match=NOT_MONOTONIC):
        func(data, coords, [950.0], vertical_dim="z")


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@CHECK_NAMES
@CHECK_PATHS
@pytest.mark.parametrize(
    "coord,column,expected",
    [
        pytest.param([[np.nan] * 3, [800.0, 900.0, 1000.0]], 1, 15.0, id="all_nan_column"),
        pytest.param([[np.nan, 1000.0, np.nan], [800.0, 900.0, 1000.0]], 1, 15.0, id="one_finite_value"),
        pytest.param([[np.nan, 900.0, 1000.0], [800.0, 900.0, 1000.0]], 0, 15.0, id="nan_at_the_column_end"),
        pytest.param([[np.nan, 900.0, 1000.0], [800.0, 900.0, 1000.0]], 1, 15.0, id="clean_column_after_nan_end"),
        pytest.param([[1100.0, np.inf, 1000.0, 900.0], [1000.0, 950.0, 900.0, 800.0]], 0, 25.0, id="inf_between"),
        pytest.param([[1100.0, np.inf, 1000.0, 900.0], [1000.0, 950.0, 900.0, 800.0]], 1, 10.0, id="clean_after_inf"),
    ],
)
def test_xr_monotonic_check_ignores_non_finite_values(name, path, coord, column, expected):
    """A column of less than two finite values passes and the other columns keep their values."""
    func = _check_func(name, path)
    data, coords = _check_columns(coord)

    result = func(data, coords, [950.0], vertical_dim="z")

    np.testing.assert_allclose(result.values[column], [expected])


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@CHECK_NAMES
@CHECK_PATHS
def test_xr_monotonic_check_nan_end_values_keep_the_direction(name, path):
    """NaN at the end of the first column does not hide the direction of the other columns."""
    func = _check_func(name, path)
    data, coords = _check_columns([[np.nan, 900.0, 1000.0], [800.0, 900.0, 1000.0]], [[0.0, 10.0, 100.0]])

    result = func(data, coords, [950.0], vertical_dim="z")

    np.testing.assert_allclose(result.values, [[55.0], [55.0]])


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@CHECK_NAMES
@CHECK_PATHS
def test_xr_monotonic_check_one_level_keeps_the_array_error(name, path):
    """One level is not a monotonicity error: the array function still asks for at least two."""
    func = _check_func(name, path)
    data, coords = _check_columns([[1000.0]])

    with pytest.raises(ValueError, match="At least two levels"):
        func(data, coords, [950.0], vertical_dim="z")


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@CHECK_NAMES
@CHECK_PATHS
def test_xr_monotonic_check_dask_raises_at_compute(name, path):
    """With dask the check does not compute anything: the error comes when the result is computed."""
    import dask
    import dask.array

    func = _check_func(name, path)
    # the first column goes the wrong way, the second one is monotonic
    data, coords = _check_columns([[1000.0, 900.0, 950.0, 800.0], [1000.0, 900.0, 850.0, 800.0]])

    calls, get = _scheduler_counter()
    with dask.config.set(scheduler=get):
        result = func(data.chunk({"x": 1}), coords.chunk({"x": 1}), [950.0], vertical_dim="z")
        assert isinstance(result.data, dask.array.Array)
        assert not calls

    with dask.config.set(scheduler=get):
        with pytest.raises(ValueError, match=NOT_MONOTONIC):
            result.compute()
    assert calls


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@CHECK_NAMES
@CHECK_PATHS
@pytest.mark.parametrize(
    "coord,expected",
    [
        pytest.param([[np.nan, 900.0, 1000.0], [800.0, 900.0, 1000.0]], [[15.0], [15.0]], id="nan_at_the_end"),
        pytest.param([[np.nan] * 3, [800.0, 900.0, 1000.0]], [[np.nan], [15.0]], id="all_nan"),
        pytest.param([[np.nan, 1000.0, np.nan], [800.0, 900.0, 1000.0]], [[np.nan], [15.0]], id="one_finite_value"),
    ],
)
def test_xr_monotonic_check_dask_nan_first_column(name, path, coord, expected):
    """The first dask chunk may have no usable direction: the other chunks still compute correctly."""
    func = _check_func(name, path)
    data, coords = _check_columns(coord)

    result = func(data.chunk({"x": 1}), coords.chunk({"x": 1}), [950.0], vertical_dim="z")

    np.testing.assert_allclose(result.compute().values, expected, equal_nan=True)


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@CHECK_NAMES
@CHECK_PATHS
def test_xr_monotonic_check_dask_one_direction_per_chunk(name, path):
    """Chunks are checked on their own: an increasing and a decreasing chunk both compute."""
    func = _check_func(name, path)
    coord = [[1100.0, 1000.0, 900.0], [900.0, 1000.0, 1100.0]]
    data, coords = _check_columns(coord)

    # as one numpy block the two directions are in the same block, which is an error
    with pytest.raises(ValueError, match=NOT_MONOTONIC):
        func(data, coords, [950.0], vertical_dim="z")

    result = func(data.chunk({"x": 1}), coords.chunk({"x": 1}), [950.0], vertical_dim="z")
    np.testing.assert_allclose(result.compute().values, [[15.0], [5.0]])


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
def test_xr_monotonic_check_is_only_in_the_xarray_layer():
    """The array functions do not check the monotonicity of their coordinate."""
    import earthkit.meteo.vertical.array as array

    values = np.array([1.0, 2.0, 3.0, 4.0])
    coord = np.array([1000.0, 900.0, 950.0, 800.0])

    result = array.interpolate_monotonic(values, coord, [950.0])

    np.testing.assert_allclose(result, [1.5])


# The scan of the rule over blocks that mix columns with NaN and columns without it, in the two
# layouts it must keep its verdict for: a C-contiguous block (what _check_columns lays out, and
# what a dask chunk materialises as) and the F-contiguous view xarray gives when the vertical
# dimension comes first. The scan copies the point-major block itself, in tiles of columns.


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@CHECK_NAMES
@CHECK_PATHS
@pytest.mark.parametrize("layout", ["vertical last", "vertical first"], ids=["C block", "F block"])
@pytest.mark.parametrize(
    "coord,expected",
    [
        pytest.param(
            [[1000.0, 900.0, np.nan, 800.0], [1050.0, 950.0, 900.0, 850.0], [np.nan] * 4],
            [5.0, 10.0, np.nan],
            id="nan_and_clean_columns",
        ),
        pytest.param(
            [[1000.0, np.nan, 900.0, 800.0], [1000.0, 1050.0, 900.0, 800.0]],
            None,
            id="reversal_in_a_clean_column_next_to_a_nan_one",
        ),
        pytest.param(
            [[1000.0, np.nan, 1050.0, 800.0], [1050.0, 950.0, 900.0, 850.0]],
            None,
            id="reversal_in_the_nan_column",
        ),
        pytest.param(
            [[1000.0, np.nan, 900.0, 800.0], [1050.0, 950.0, np.nan, 950.0]],
            None,
            id="equal_values_separated_by_nan_in_another_column",
        ),
    ],
)
def test_xr_monotonic_check_nan_and_clean_columns_of_both_layouts(name, path, layout, coord, expected):
    """Only some columns contain NaN: the clean ones keep their rule, in either block layout."""
    func = _check_func(name, path)
    data, coords = _check_columns(coord)
    if layout == "vertical first":
        data, coords = data.transpose("z", "x"), coords.transpose("z", "x")

    if expected is None:
        with pytest.raises(ValueError, match=NOT_MONOTONIC):
            func(data, coords, [950.0], vertical_dim="z")
    else:
        result = func(data, coords, [950.0], vertical_dim="z")
        np.testing.assert_allclose(np.ravel(result.values), expected, equal_nan=True)


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
def test_xr_monotonic_check_scanned_block_layouts():
    """The scan judges the same columns the same way whatever layout and shape the block has."""
    from earthkit.meteo.vertical.xarray.interpolation import _scanned_monotonic

    def reference(block, direction):
        """The rule, in Python: every column strictly monotonic in direction over its finite values."""
        for column in np.atleast_2d(np.asarray(block, dtype=float)):
            values = column[np.isfinite(column)]
            diffs = np.diff(values)
            if len(diffs) and not bool((diffs > 0 if direction > 0 else diffs < 0).all()):
                return False
        return True

    block = np.array([
        [1100.0, 1000.0, np.nan, 900.0],  # decreasing over a NaN in the middle
        [1050.0, 950.0, 900.0, 850.0],  # clean and decreasing
        [np.nan] * 4,  # all NaN: monotonic both ways
        [900.0, np.nan, np.nan, np.nan],  # one finite value: monotonic both ways
        [1100.0, -np.inf, 1000.0, 900.0],  # decreasing over an -inf the scan must leave out
    ])
    layouts = {
        "C": block,
        "F": np.asfortranarray(block),
        "broadcast": np.broadcast_to(block[0], block.shape),
        "1D": block[0],
    }
    for name, view in layouts.items():
        one_column = np.atleast_2d(view)
        for direction in (-1, 1):
            assert _scanned_monotonic(view, np, direction) == reference(one_column, direction), name

    # the same block with one column the other way fails in both directions, in both layouts
    reversed_block = block.copy()
    reversed_block[1] = [850.0, 900.0, 950.0, 1050.0]
    for view in (reversed_block, np.asfortranarray(reversed_block)):
        for direction in (-1, 1):
            assert not _scanned_monotonic(view, np, direction)


# ---------------------------------------------------------------------------------------------
# The check of an integer vertical coordinate, which it must judge on its own values
# ---------------------------------------------------------------------------------------------

# A float64 cannot hold every 64-bit integer: the cast the floating point paths would need makes
# two consecutive values at and above 2**53 equal. And the differences of integers overflow for the
# signed data types and wrap around for the unsigned ones. The check compares the neighbours.

_LIMIT = 2**53  # the first float64 that cannot hold every integer below it
_I64 = np.iinfo(np.int64)
_U64 = np.iinfo(np.uint64)
_I32 = np.iinfo(np.int32)

# the values, their data type, whether they are strictly monotonic, and a name
_INTEGER_CASES = [
    # the 64-bit values a float64 rounds
    ([_LIMIT, _LIMIT + 1, _LIMIT + 2], "int64", True, "int64_float_limit_up"),
    ([_LIMIT + 2, _LIMIT + 1, _LIMIT], "int64", True, "int64_float_limit_down"),
    ([_LIMIT, _LIMIT, _LIMIT + 1], "int64", False, "int64_float_limit_equal_neighbours"),
    ([_LIMIT, _LIMIT + 2, _LIMIT + 1], "int64", False, "int64_float_limit_reversal"),
    # the three values are the same float64, and the first and the last the same int64
    ([_LIMIT, _LIMIT + 1, _LIMIT], "int64", False, "int64_float_limit_up_then_down"),
    # 2**53+1 and 2**53-1 are the same float64: as int64 this column strictly decreases
    ([_LIMIT + 1, _LIMIT, _LIMIT - 1], "int64", True, "int64_float_limit_down_odd"),
    ([_LIMIT, _LIMIT + 1, _LIMIT + 2], "uint64", True, "uint64_float_limit_up"),
    ([_LIMIT + 2, _LIMIT + 1, _LIMIT], "uint64", True, "uint64_float_limit_down"),
    ([_LIMIT, _LIMIT + 1, _LIMIT + 1], "uint64", False, "uint64_float_limit_equal_neighbours"),
    ([_LIMIT + 2, _LIMIT + 1, _LIMIT + 2], "uint64", False, "uint64_float_limit_reversal"),
    ([_LIMIT, _LIMIT + 1, _LIMIT + 2, _LIMIT + 2], "uint64", False, "uint64_float_limit_equal_at_the_end"),
    # the ends of the 64-bit ranges, where a difference overflows or wraps
    ([_I64.max - 2, _I64.max - 1, _I64.max], "int64", True, "int64_top_up"),
    ([_I64.max, _I64.max - 1, _I64.max - 2], "int64", True, "int64_top_down"),
    ([_I64.max - 2, _I64.max, _I64.max - 1], "int64", False, "int64_top_reversal"),
    ([_I64.min, _I64.min + 1, _I64.min + 2], "int64", True, "int64_bottom_up"),
    ([_I64.min + 2, _I64.min + 1, _I64.min], "int64", True, "int64_bottom_down"),
    ([0, 1, 2], "uint64", True, "uint64_bottom_up"),
    ([2, 1, 0], "uint64", True, "uint64_bottom_down"),
    ([_U64.max - 2, _U64.max - 1, _U64.max], "uint64", True, "uint64_top_up"),
    ([_U64.max, _U64.max - 1, _U64.max - 2], "uint64", True, "uint64_top_down"),
    ([_U64.max, 0, 1], "uint64", False, "uint64_wrap_reversal"),
    ([1, _U64.max, _U64.max - 1], "uint64", False, "uint64_wrap_up_then_down"),
    # the other integer data types
    ([_I32.max - 2, _I32.max - 1, _I32.max], "int32", True, "int32_top_up"),
    ([_I32.max, _I32.max - 1, _I32.max - 2], "int32", True, "int32_top_down"),
    ([_I32.min, _I32.min + 1, _I32.min + 2], "int32", True, "int32_bottom_up"),
    ([_I32.max - 2, _I32.max, _I32.max - 1], "int32", False, "int32_top_reversal"),
    ([_I32.max - 2, _I32.max - 2, _I32.max - 1], "int32", False, "int32_equal_neighbours"),
    ([32765, 32766, 32767], "int16", True, "int16_top_up"),
    ([32767, 32766, 32765], "int16", True, "int16_top_down"),
    ([65533, 65534, 65535], "uint16", True, "uint16_top_up"),
    ([250, 251, 252], "uint8", True, "uint8_top_up"),
    ([255, 254, 253], "uint8", True, "uint8_top_down"),
    ([125, 126, 127], "int8", True, "int8_top_up"),
    ([-128, -127, -126], "int8", True, "int8_bottom_up"),
    ([[1000, 900, 800], [1100, 1000, 900]], "int32", True, "int32_columns_down"),
    ([[1000, 900, 800], [800, 900, 1000]], "int32", False, "int32_columns_of_opposite_directions"),
    ([[_LIMIT, _LIMIT + 1, _LIMIT + 2], [_LIMIT + 2, _LIMIT + 1, _LIMIT]], "int64", False, "int64_mixed_at_the_limit"),
    ([False, True], "bool", True, "bool_up"),
    ([True, False], "bool", True, "bool_down"),
    ([True, True], "bool", False, "bool_equal"),
    ([False, False, True], "bool", False, "bool_equal_then_up"),
]


def _integer_cases(kinds=None, one_column=False):
    """The integer coordinate cases, as ("values", "dtype", "monotonic"), maybe of some data types only.

    ``one_column`` leaves out the cases of more than one column: a block holds the columns of one
    dask chunk, so the functions see those columns one at a time and each of them can be monotonic
    on its own (see :func:`test_xr_monotonic_check_integer_columns_share_their_direction`).
    """
    return [
        pytest.param(values, dtype, monotonic, id=case_id)
        for values, dtype, monotonic, case_id in _INTEGER_CASES
        if (kinds is None or dtype in kinds) and not (one_column and np.ndim(values) > 1)
    ]


def _integer_blocks(values, dtype):
    """The blocks of coordinate ``values`` of data type ``dtype``, by the layout the check tells apart.

    One column on its own, the same columns laid out point after point (C-contiguous) and level
    after level (F-contiguous), the broadcast of one column over the points (what a coordinate
    varying only vertically is in a block), and a block that keeps two horizontal dimensions.
    """
    columns = np.atleast_2d(np.asarray(values, dtype=dtype))
    blocks = {
        "C": columns,
        "F": np.asfortranarray(columns),
        "3D": columns.reshape((1,) + columns.shape),
    }
    if columns.shape[0] == 1:
        blocks["1D"] = columns[0]
        blocks["broadcast"] = np.broadcast_to(columns[0], columns.shape)
    return blocks


def _check_int_columns(coord, dtype):
    """The ``data`` and ``coords`` DataArrays of the integer coordinate ``coord``, as ("x", "z").

    Like :func:`_check_columns`, but the coordinate keeps its data type: only the data is float.
    """
    import xarray as xr

    coords = np.atleast_2d(np.asarray(coord, dtype=dtype))
    values = np.tile(np.arange(coords.shape[1]) * 10.0, (coords.shape[0], 1))
    return (
        xr.DataArray(np.array(values), dims=("x", "z"), name="t"),
        xr.DataArray(coords, dims=("x", "z")),
    )


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@pytest.mark.parametrize("layout", ["1D", "C", "F", "broadcast", "3D"])
@pytest.mark.parametrize("values,dtype,monotonic", _integer_cases())
def test_xr_monotonic_check_integer_values_decide(values, dtype, monotonic, layout):
    """An integer or boolean coordinate is checked on its own values, whatever layout the block has."""
    from earthkit.meteo.vertical.xarray.interpolation import _check_monotonic

    blocks = _integer_blocks(values, dtype)
    if layout not in blocks:
        pytest.skip("only one column can be laid out like that")

    if monotonic:
        _check_monotonic(blocks[layout])
    else:
        with pytest.raises(ValueError, match=NOT_MONOTONIC):
            _check_monotonic(blocks[layout])


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@CHECK_NAMES
@CHECK_PATHS
@pytest.mark.parametrize("values,dtype,monotonic", _integer_cases(("int64", "uint64", "int32"), one_column=True))
def test_xr_monotonic_check_integer_coordinate(name, path, values, dtype, monotonic):
    """The functions accept or refuse an integer coordinate on its values, with numpy and with dask.

    Only the monotonicity error is asserted here: the array function computes in float64 and cannot
    interpolate over integers that big, which has nothing to do with the check. The coordinates of
    several columns are only checked per block, so they are left to the check itself (see
    :func:`test_xr_monotonic_check_integer_values_decide`) and to
    :func:`test_xr_monotonic_check_integer_columns_share_their_direction`.
    """
    func = _check_func(name, path)
    data, coords = _check_int_columns(values, dtype)
    target = [95000.0]  # a valid pressure, in the range the pressure function asks for

    for chunked in (False, True):
        block_data, block_coords = (data.chunk({"x": 1}), coords.chunk({"x": 1})) if chunked else (data, coords)
        with np.errstate(over="ignore", invalid="ignore"):
            if monotonic:
                result = func(block_data, block_coords, target, vertical_dim="z")
                # a block per point with dask: the check has run on every one of them
                values_out = result.compute() if chunked else result
                assert values_out.shape == data.shape[:-1] + (1,)
            else:
                with pytest.raises(ValueError, match=NOT_MONOTONIC):
                    result = func(block_data, block_coords, target, vertical_dim="z")
                    # with dask the call is lazy and the error comes when the result is computed
                    result.compute()


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@CHECK_NAMES
@CHECK_PATHS
def test_xr_monotonic_check_integer_coordinate_of_one_level_axis(name, path):
    """A 64-bit integer coordinate varying only along the vertical keeps its exact order.

    Such a coordinate is broadcast over the points of the block, which the check collapses back into
    the one column it is: consecutive 64-bit levels above 2**53 are not the same float64 and must be
    judged on their own values.
    """
    import dask.array
    import xarray as xr

    func = _check_func(name, path)
    data = xr.DataArray(np.tile(np.arange(3) * 10.0, (2, 1)), dims=("x", "z"), name="t")
    levels = np.array([_LIMIT, _LIMIT + 1, _LIMIT + 2], dtype="int64")

    for column in (levels, levels[::-1]):  # one step up or one step down, both are monotonic
        coords = xr.DataArray(column, dims=("z",))
        for chunked in (False, True):
            block_data = data.chunk({"x": 1}) if chunked else data
            block_coords = coords.chunk({"z": -1}) if chunked else coords
            result = func(block_data, block_coords, [95000.0], vertical_dim="z")
            if chunked:
                assert isinstance(result.data, dask.array.Array)
                result = result.compute()  # the check runs on every block, so only when computed
            assert result.shape == (2, 1)

    # the same coordinate with two equal levels still raises
    coords = xr.DataArray(np.array([_LIMIT, _LIMIT, _LIMIT + 1], dtype="int64"), dims=("z",))
    with pytest.raises(ValueError, match=NOT_MONOTONIC):
        func(data, coords, [95000.0], vertical_dim="z")


# the pairs (data type, decreasing coordinate of levels 10 apart, a target level in the middle of
# it) an integer column of that data type interpolates on
_INTEGER_VALUE_CASES = [
    ("int64", [1100, 1000, 900, 800], 950.0),
    ("int32", [1100, 1000, 900, 800], 950.0),
    ("int16", [1100, 1000, 900, 800], 950.0),
    ("uint64", [1100, 1000, 900, 800], 950.0),
    ("uint16", [1100, 1000, 900, 800], 950.0),
    ("int8", [100, 90, 80, 70], 85.0),
    ("uint8", [100, 90, 80, 70], 85.0),
]


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@CHECK_NAMES
@CHECK_PATHS
@pytest.mark.parametrize("dtype,coord,target", _INTEGER_VALUE_CASES)
def test_xr_monotonic_check_integer_coordinate_keeps_the_values(name, path, dtype, coord, target):
    """The check does not change what an integer coordinate interpolates to, nor what it is given."""
    func = _check_func(name, path)
    data, coords = _check_int_columns([coord], dtype)

    with np.errstate(over="ignore", invalid="ignore"):  # see the note of the test below
        observed = func(data, coords, [target], vertical_dim="z")
        unchecked = func(data, coords, [target], vertical_dim="z", check_monotonic=False)

    np.testing.assert_array_equal(observed.values, unchecked.values)
    assert coords.dtype == np.dtype(dtype)  # the check does not change what it is given


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@CHECK_NAMES
@CHECK_PATHS
@pytest.mark.parametrize("dtype,coord,target", [c for c in _INTEGER_VALUE_CASES if c[0].startswith("int")])
def test_xr_monotonic_check_signed_integer_coordinate_gives_the_float_values(name, path, dtype, coord, target):
    """A signed integer coordinate interpolates as the very same coordinate in float64.

    The array function subtracts the neighbouring levels of a column, and the difference of two
    unsigned ones wraps around: that is the array layer's own doing, which this change leaves alone,
    so only the signed types are compared with their float64 equivalent.
    """
    func = _check_func(name, path)
    data, coords = _check_int_columns([coord], dtype)
    _, float_coords = _check_int_columns([coord], float)

    observed = func(data, coords, [target], vertical_dim="z")
    expected = func(data, float_coords, [target], vertical_dim="z")

    np.testing.assert_allclose(observed.values, expected.values)


# two columns, each of them strictly monotonic, the one up and the other one down
_MIXED_INTEGER_BLOCKS = [
    pytest.param(
        [[_LIMIT, _LIMIT + 1, _LIMIT + 2], [_LIMIT + 2, _LIMIT + 1, _LIMIT]], "int64", id="int64_at_the_limit"
    ),
    pytest.param([[1000, 900, 800], [800, 900, 1000]], "int32", id="int32_level_like"),
]


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@CHECK_NAMES
@CHECK_PATHS
@pytest.mark.parametrize("coord,dtype", _MIXED_INTEGER_BLOCKS)
def test_xr_monotonic_check_integer_columns_share_their_direction(name, path, coord, dtype):
    """Individually monotonic integer columns going opposite ways raise, as the floating point ones do."""
    import dask.array

    func = _check_func(name, path)
    data, coords = _check_int_columns(coord, dtype)

    # with numpy the whole call is one block, which has no direction of its own
    with pytest.raises(ValueError, match=NOT_MONOTONIC):
        func(data, coords, [95000.0], vertical_dim="z")

    # with dask each column is a block of its own, so both compute
    result = func(data.chunk({"x": 1}), coords.chunk({"x": 1}), [95000.0], vertical_dim="z")
    assert isinstance(result.data, dask.array.Array)
    with np.errstate(over="ignore", invalid="ignore"):
        assert result.compute().shape == (2, 1)


# ---------------------------------------------------------------------------------------------
# Turning the monotonicity check off with check_monotonic
# ---------------------------------------------------------------------------------------------


def _untrusted_columns():
    """The data and the coordinates of two columns, the first one not monotonic, as ("x", "z") inputs."""
    return _check_columns(
        [[1000.0, 900.0, 950.0, 800.0], [1000.0, 900.0, 850.0, 800.0]],
        [[0.0, 10.0, 20.0, 30.0]],
    )


def _spy_on_the_check(monkeypatch):
    """Record the coordinate blocks the monotonicity check receives, keeping its verdict.

    The block wrapper of :func:`_with_monotonic_check` looks the check up in its module, so the
    recording shows whether a call runs the check at all.
    """
    from earthkit.meteo.vertical.xarray import interpolation

    real = interpolation._check_monotonic
    calls = []

    def spy(coord):
        calls.append(np.asarray(coord).shape)
        real(coord)

    monkeypatch.setattr(interpolation, "_check_monotonic", spy)
    return calls


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@CHECK_NAMES
@CHECK_PATHS
def test_xr_monotonic_check_flag_is_keyword_only(name, path):
    """The flag is keyword only: True in the xarray functions, unspecified (None) in the public ones."""
    import inspect

    param = inspect.signature(_check_func(name, path)).parameters["check_monotonic"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default is (True if path == "vertical.xarray" else None)


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@CHECK_NAMES
@CHECK_PATHS
def test_xr_monotonic_check_off_returns_the_array_values(name, path):
    """With the flag off a non-monotonic coordinate is interpolated as the array function does."""
    import earthkit.meteo.vertical.array as array

    func = _check_func(name, path)
    data, coords = _untrusted_columns()

    with pytest.raises(ValueError, match=NOT_MONOTONIC):
        func(data, coords, [950.0, 900.0], vertical_dim="z")

    result = func(data, coords, [950.0, 900.0], vertical_dim="z", check_monotonic=False)

    backend = array.interpolate_monotonic if name == "interpolate_monotonic" else array.interpolate_to_pressure_levels
    expected = backend(np.asarray(data), np.asarray(coords), [950.0, 900.0], vertical_dim=-1)
    assert result.dims == data.dims
    np.testing.assert_allclose(result.values, expected, equal_nan=True)
    assert np.isfinite(result.values).all()


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@CHECK_NAMES
@CHECK_PATHS
def test_xr_monotonic_check_off_does_not_call_the_checker(name, path, monkeypatch):
    """With the flag off the check helper is never called, which is the whole point of the flag."""
    calls = _spy_on_the_check(monkeypatch)
    func = _check_func(name, path)
    data, coords = _untrusted_columns()

    # the default runs the check on every block, and a numpy call is one block
    with pytest.raises(ValueError, match=NOT_MONOTONIC):
        func(data, coords, [950.0], vertical_dim="z")
    assert calls == [(2, 4)]

    calls.clear()
    result = func(data, coords, [950.0], vertical_dim="z", check_monotonic=False)
    assert calls == []
    np.testing.assert_allclose(result.values, [[5.0], [5.0]])


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@CHECK_NAMES
@CHECK_PATHS
def test_xr_monotonic_check_off_with_dask(name, path, monkeypatch):
    """With dask the flag off computes the non-monotonic blocks, and the check never runs."""
    import dask
    import dask.array

    calls = _spy_on_the_check(monkeypatch)
    func = _check_func(name, path)
    data, coords = _untrusted_columns()

    scheduled, get = _scheduler_counter()
    with dask.config.set(scheduler=get):
        result = func(
            data.chunk({"x": 1}),
            coords.chunk({"x": 1}),
            [950.0],
            vertical_dim="z",
            check_monotonic=False,
        )
        assert isinstance(result.data, dask.array.Array)
        assert not scheduled
        computed = result.compute()

    assert scheduled
    assert calls == []
    np.testing.assert_allclose(computed.values, [[5.0], [5.0]])


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@CHECK_NAMES
@CHECK_PATHS
def test_xr_monotonic_check_off_keeps_the_valid_results(name, path):
    """For a monotonic coordinate the flag changes nothing but the cost of the check."""
    import xarray as xr

    func = _check_func(name, path)
    data, coords = _check_columns(
        [[1000.0, 900.0, 850.0, 800.0], [1100.0, 950.0, 900.0, 890.0]],
        [[0.0, 10.0, 20.0, 30.0]],
    )

    checked = func(data, coords, [950.0, 900.0], vertical_dim="z")
    unchecked = func(data, coords, [950.0, 900.0], vertical_dim="z", check_monotonic=False)

    xr.testing.assert_identical(checked, unchecked)


@pytest.mark.skipif(NO_XARRAY, reason="Xarray tests disabled")
@CHECK_NAMES
@CHECK_PATHS
def test_xr_monotonic_check_off_keeps_the_other_errors(name, path):
    """The flag only turns the monotonicity check off: the other errors are still raised, eagerly."""
    func = _check_func(name, path)
    data, coords = _untrusted_columns()
    one_level = _check_columns([[1000.0]])

    for chunked in (False, True):
        args = (data, coords)
        one = one_level
        if chunked:
            args = tuple(a.chunk({"x": 1}) for a in args)
            one = tuple(a.chunk({"x": 1}) for a in one)

        with pytest.raises(ValueError, match="Unknown interpolation"):
            func(args[0], args[1], [950.0], interpolation="cubic", check_monotonic=False)
        # the array function is still called, so its own errors stay, with dask at compute time
        with pytest.raises(ValueError, match="At least two levels"):
            func(one[0], one[1], [950.0], vertical_dim="z", check_monotonic=False).compute()
