import numpy as np
import pytest

from earthkit.meteo.thermo.array import potential_temperature
from earthkit.meteo.utils import testing

xr = pytest.importorskip("xarray")


@pytest.fixture
def input_ds():
    path = testing.get_test_data("sleve_to_theta_input.nc", "test-data")
    return xr.open_dataset(path)


@pytest.fixture
def output_ds():
    def f(coord, mode):
        path = testing.get_test_data(f"sleve_to_{coord}_ref_{mode}.nc", "test-data")
        return xr.open_dataset(path)

    return f


@pytest.mark.parametrize("mode", ["high_fold", "low_fold"])
def test_interpolate_sleve_to_theta_levels(mode, input_ds, output_ds):
    from earthkit.meteo.vertical import interpolate_sleve_to_theta_levels

    ds = input_ds.rename({"level": "z"})
    p = ds["P"]
    t = ds["T"]
    h = ds["HFL"]
    target_theta = [280.0, 290.0, 310.0, 315.0, 320.0, 325.0, 330.0, 335.0]
    theta = xr.apply_ufunc(potential_temperature, t, p)

    observed = interpolate_sleve_to_theta_levels(t, h, theta, target_theta, "K", folding_mode=mode).values
    expected = output_ds("theta", mode)["T"].values

    np.testing.assert_allclose(observed, expected, 1e-5, 1e-7)


@pytest.mark.parametrize("interpolation", ["linear", "log", "nearest"])
def test_interpolate_to_pressure(interpolation, input_ds, output_ds):
    from earthkit.meteo.vertical import interpolate_to_pressure_levels

    ds = input_ds.rename({"level": "z"})
    p = ds["P"]
    t = ds["T"]
    target_p = [40.0, 500.0, 600.0, 700.0, 800.0, 900.0, 1100.0]
    target_p_units = "hPa"

    result = interpolate_to_pressure_levels(t, p, target_p, target_p_units, interpolation=interpolation)
    observed = result.values
    expected = output_ds("pressure", interpolation)["T"].values.squeeze()

    assert result.dims == t.dims
    np.testing.assert_allclose(result["z"].values, np.array(target_p) * 100.0)

    if interpolation != "nearest":
        np.testing.assert_allclose(observed, expected, 1e-5, 1e-7)
        return

    # The reference was generated with the former xarray code, which gave nan for the targets
    # outside the pressure range of a column in the nearest mode. The array code, which
    # interpolate_to_pressure_levels wraps, gives the value of the closest end level.
    assert not np.isnan(observed).any()
    inside = ~np.isnan(expected)
    assert inside.any() and not inside.all()
    np.testing.assert_allclose(observed[inside], expected[inside], 1e-5, 1e-7)

    pv = p.transpose("z", ...).values
    tv = t.transpose("z", ...).values
    lowest = np.take_along_axis(tv, pv.argmin(axis=0)[None], axis=0)[0]
    highest = np.take_along_axis(tv, pv.argmax(axis=0)[None], axis=0)[0]
    for i, target in enumerate(np.array(target_p) * 100.0):
        outside = ~inside[i]
        above = outside & (target < pv.min(axis=0))
        below = outside & (target > pv.max(axis=0))
        assert np.array_equal(outside, above | below)
        np.testing.assert_allclose(observed[i][above], lowest[above])
        np.testing.assert_allclose(observed[i][below], highest[below])


def _sleve_inputs(nz=12, ny=5, nx=7, seed=0):
    """Random data, height and a non-monotonic coordinate (so with folds) with dims (y, z, x)."""
    rng = np.random.default_rng(seed)
    shape = (nz, ny, nx)
    coord = 285.0 + np.cumsum(rng.integers(-2, 3, size=shape), axis=0).astype(float)
    h = np.cumsum(rng.uniform(50.0, 500.0, size=shape), axis=0)
    data = rng.normal(loc=270.0, size=shape)

    coords = {"y": np.arange(ny), "x": np.arange(nx) * 0.5, "lat": ("y", np.arange(ny) * 2.0), "z": np.arange(nz)}
    da, dh, dc = (xr.DataArray(np.moveaxis(a, 0, 1), dims=("y", "z", "x"), coords=coords) for a in (data, h, coord))
    da.name = "t"
    da.attrs = {"units": "K"}
    return da, dh, dc


SLEVE_TARGETS = [280.0, 283.0, 285.0, 288.0, 290.0]
SLEVE_CHUNKS = [{"x": 2}, {"y": 2, "x": 3}, {"z": 5}, {"z": 5, "x": 2}]


def _count_computes():
    import dask

    calls = []

    def get(dsk, keys, **kwargs):
        calls.append(1)
        return dask.get(dsk, keys, **kwargs)

    return calls, get


def test_xr_sleve_to_coord_layout():
    from earthkit.meteo.vertical import interpolate_sleve_to_coord_levels

    data, h, coord = _sleve_inputs()

    result = interpolate_sleve_to_coord_levels(data, h, coord, SLEVE_TARGETS, folding_mode="low_fold")

    assert result.dims == ("y", "z", "x")
    assert result.sizes["z"] == len(SLEVE_TARGETS)
    np.testing.assert_array_equal(result["z"].values, SLEVE_TARGETS)
    assert result.name == "t" and result.attrs == {"units": "K"}
    assert set(result.coords) == {"y", "x", "lat", "z"}
    assert np.isfinite(result.values).any()


def test_xr_sleve_to_coord_args():
    from earthkit.meteo.vertical import interpolate_sleve_to_coord_levels
    from earthkit.meteo.vertical.xarray import interpolate_sleve_to_coord_levels as xr_interpolate

    data, h, coord = _sleve_inputs()

    one = interpolate_sleve_to_coord_levels(data, h, coord, 285.0, folding_mode="high_fold")
    assert one.sizes["z"] == 1
    np.testing.assert_array_equal(one["z"].values, [285.0])

    # coord_type is accepted and unused
    again = xr_interpolate(data, h, coord, 285.0, "theta", "high_fold")
    assert one.identical(again)

    labelled = interpolate_sleve_to_coord_levels(
        data, h, coord, xr.DataArray([285.0], dims="z", coords={"z": ["x"]}), folding_mode="high_fold"
    )
    np.testing.assert_array_equal(labelled["z"].values, ["x"])

    with pytest.raises(ValueError, match="Unsupported mode"):
        interpolate_sleve_to_coord_levels(data, h, coord, [285.0], folding_mode="x")
    with pytest.raises(ValueError, match="must be 1D"):
        interpolate_sleve_to_coord_levels(data, h, coord, xr.DataArray(np.full((3, 5), 285.0), dims=("z", "y")))
    with pytest.raises(ValueError, match="wrap it into a DataArray"):
        interpolate_sleve_to_coord_levels(data, h, coord, np.full((3, 5), 285.0))
    with pytest.raises(TypeError):
        interpolate_sleve_to_coord_levels(data, h, coord, [285.0], foo=1)


@pytest.mark.parametrize("chunks", SLEVE_CHUNKS, ids=["x", "y_x", "z", "z_x"])
@pytest.mark.parametrize("folding_mode", ["low_fold", "high_fold", "undef_fold"])
def test_xr_sleve_to_coord_dask(chunks, folding_mode):
    import dask
    import dask.array

    from earthkit.meteo.vertical import interpolate_sleve_to_coord_levels

    data, h, coord = _sleve_inputs()
    expected = interpolate_sleve_to_coord_levels(data, h, coord, SLEVE_TARGETS, folding_mode=folding_mode)

    calls, get = _count_computes()
    with dask.config.set(scheduler=get):
        result = interpolate_sleve_to_coord_levels(
            data.chunk(chunks), h.chunk(chunks), coord.chunk({"x": 3}), SLEVE_TARGETS, folding_mode=folding_mode
        )
        assert isinstance(result.data, dask.array.Array)
        assert result.dims == data.dims
        assert result.dtype == data.dtype
        np.testing.assert_array_equal(result["z"].values, SLEVE_TARGETS)
        assert not calls

    with dask.config.set(scheduler=get):
        computed = result.compute()
    assert calls
    assert computed.identical(expected)
    assert np.isfinite(computed.values).any()


@pytest.mark.parametrize("chunks", SLEVE_CHUNKS, ids=["x", "y_x", "z", "z_x"])
@pytest.mark.parametrize("units,factor", [("K", 1.0), ("cK", 100.0)])
def test_xr_sleve_to_theta_dask(chunks, units, factor):
    import dask
    import dask.array

    from earthkit.meteo.vertical import interpolate_sleve_to_theta_levels

    data, h, theta = _sleve_inputs(seed=1)
    targets = [t * factor for t in SLEVE_TARGETS]
    expected = interpolate_sleve_to_theta_levels(data, h, theta, targets, units, folding_mode="high_fold")

    calls, get = _count_computes()
    with dask.config.set(scheduler=get):
        result = interpolate_sleve_to_theta_levels(
            data.chunk(chunks), h.chunk(chunks), theta.chunk(chunks), targets, units, folding_mode="high_fold"
        )
        assert isinstance(result.data, dask.array.Array)
        np.testing.assert_allclose(result["z"].values, SLEVE_TARGETS)
        assert not calls

    with dask.config.set(scheduler=get):
        computed = result.compute()
    assert calls
    assert computed.identical(expected)
    np.testing.assert_allclose(computed["z"].values, SLEVE_TARGETS)


def test_xr_sleve_to_theta_dask_errors_are_eager():
    from earthkit.meteo.vertical import interpolate_sleve_to_theta_levels

    data, h, theta = _sleve_inputs()
    data, h, theta = (x.chunk({"x": 2}) for x in (data, h, theta))

    with pytest.raises(ValueError, match="out of range"):
        interpolate_sleve_to_theta_levels(data, h, theta, [2000.0])
    with pytest.raises(ValueError, match="unsupported value of th_tc_units"):
        interpolate_sleve_to_theta_levels(data, h, theta, [280.0], "C")
    with pytest.raises(ValueError, match="unsupported mode"):
        interpolate_sleve_to_theta_levels(data, h, theta, [280.0], folding_mode="x")
