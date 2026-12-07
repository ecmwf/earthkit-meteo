# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

"""Cross-check of the xarray interpolation functions, which wrap the array code, against the
pre-unification pure-xarray implementation in ``_xr_reference.py``.

The results are the same for SLEVE and, for interpolate_monotonic and interpolate_to_pressure_levels,
where the data has no nan values, no target is exactly at an end level and the "nearest" mode has no
ties and no targets outside the coordinate range. The tests at the end assert the behaviour of the
array code where it differs from the reference.
"""

import numpy as np
import pytest

xr = pytest.importorskip("xarray")

import _xr_reference as ref  # noqa: E402
from _monotonic_cases import cases  # noqa: E402

from earthkit.meteo.vertical import xarray as vx  # noqa: E402

FOLDING_MODES = ["low_fold", "high_fold", "undef_fold"]
# position of the vertical dimension in the data with the dimensions (z, y, x)
Z_POSITIONS = [0, 1, 2]

THETA_TARGETS = [250.0, 270.5, 275.0, 280.0, 281.5, 285.0, 290.25, 295.0, 310.0]


def _dims(z_position):
    dims = ["y", "x"]
    dims.insert(z_position, "z")
    return tuple(dims)


def _make(values, z_position, **kwargs):
    """DataArray from ``values`` with the vertical axis first and the dimensions (y, x)."""
    values = np.moveaxis(values, 0, z_position)
    return xr.DataArray(values, dims=_dims(z_position), **kwargs)


def _coords(shape):
    return {"y": np.arange(shape[0]) * 10, "x": np.arange(shape[1]) * 0.5}


def _assert_same(result, expected, rtol=1e-12):
    """Compare dimensions, coordinates, name, attributes, nan positions and values."""
    assert result.dims == expected.dims
    assert result.dtype == expected.dtype
    assert result.name == expected.name
    assert result.attrs == expected.attrs
    xr.testing.assert_allclose(result, expected, rtol=rtol, atol=0.0)
    np.testing.assert_array_equal(np.isnan(result.values), np.isnan(expected.values))


# ---------------------------------------------------------------------------------------------
# SLEVE
# ---------------------------------------------------------------------------------------------


def _sleve_columns(seed, kind="up", nlev=12, shape=(5, 7), nan_fraction=0.0, dtype=np.float64):
    """Random columns with the vertical axis first: data, height and a non-monotonic coordinate.

    The coordinate is a random walk of integers, so it has flat layers, folds and values that
    are equal to the targets. ``kind`` is the height: "up", "down" or "ties" (equal neighbours).
    """
    rng = np.random.default_rng(seed)
    full = (nlev,) + shape
    coord = 280.0 + np.cumsum(rng.integers(-2, 3, size=full), axis=0)
    if kind == "ties":
        h = 100.0 * np.cumsum(rng.integers(0, 3, size=full), axis=0)
    else:
        h = np.cumsum(rng.uniform(50.0, 500.0, size=full), axis=0)
        if kind == "down":
            h = h[::-1]
    data = rng.normal(size=full)

    arrays = [data, h, coord]
    if nan_fraction:
        arrays = [np.where(rng.uniform(size=full) < nan_fraction, np.nan, a) for a in arrays]
    return tuple(a.astype(dtype) for a in arrays)


def _sleve_inputs(columns, z_position):
    shape = columns[0].shape[1:]
    coords = _coords(shape)
    data, h, coord = (_make(a, z_position, coords=coords) for a in columns)
    data.name = "t"
    data.attrs = {"units": "K", "long_name": "temperature"}
    return data, h, coord


@pytest.mark.parametrize("z_position", Z_POSITIONS)
@pytest.mark.parametrize("folding_mode", FOLDING_MODES)
@pytest.mark.parametrize("kind", ["up", "down", "ties"])
@pytest.mark.parametrize("seed", [0, 1])
def test_xr_sleve_to_coord_vs_reference(seed, kind, folding_mode, z_position):
    data, h, coord = _sleve_inputs(_sleve_columns(seed, kind), z_position)

    result = vx.interpolate_sleve_to_coord_levels(data, h, coord, THETA_TARGETS, folding_mode=folding_mode)
    expected = ref.ref_interpolate_sleve_to_coord_levels(data, h, coord, THETA_TARGETS, folding_mode=folding_mode)

    _assert_same(result, expected)
    assert np.isfinite(result.values).sum() > 0


@pytest.mark.parametrize("folding_mode", FOLDING_MODES)
@pytest.mark.parametrize("seed", [10, 11])
def test_xr_sleve_to_coord_nan_vs_reference(seed, folding_mode):
    columns = _sleve_columns(seed, "up", nan_fraction=0.08)
    assert all(np.isnan(a).any() for a in columns)
    data, h, coord = _sleve_inputs(columns, 0)

    result = vx.interpolate_sleve_to_coord_levels(data, h, coord, THETA_TARGETS, folding_mode=folding_mode)
    expected = ref.ref_interpolate_sleve_to_coord_levels(data, h, coord, THETA_TARGETS, folding_mode=folding_mode)

    _assert_same(result, expected)


def test_xr_sleve_to_coord_float32_vs_reference():
    data, h, coord = _sleve_inputs(_sleve_columns(3, "up", dtype=np.float32), 0)

    result = vx.interpolate_sleve_to_coord_levels(data, h, coord, THETA_TARGETS, folding_mode="low_fold")
    expected = ref.ref_interpolate_sleve_to_coord_levels(data, h, coord, THETA_TARGETS, folding_mode="low_fold")

    assert result.dtype == np.float32
    _assert_same(result, expected, rtol=1e-5)


def test_xr_sleve_to_coord_broadcast_vs_reference():
    """H with fewer dimensions than data is broadcast."""
    data, _, coord = _sleve_inputs(_sleve_columns(4, "up"), 0)
    h = xr.DataArray(np.linspace(0.0, 3000.0, data.sizes["z"]), dims="z")

    result = vx.interpolate_sleve_to_coord_levels(data, h, coord, THETA_TARGETS, folding_mode="high_fold")
    expected = ref.ref_interpolate_sleve_to_coord_levels(
        data, h.broadcast_like(data), coord, THETA_TARGETS, folding_mode="high_fold"
    )

    _assert_same(result, expected)


@pytest.mark.parametrize("z_position", Z_POSITIONS)
@pytest.mark.parametrize("folding_mode", ["low_fold", "high_fold"])
@pytest.mark.parametrize("target_t_units,factor", [("K", 1.0), ("cK", 100.0)])
def test_xr_sleve_to_theta_vs_reference(target_t_units, factor, folding_mode, z_position):
    data, h, theta = _sleve_inputs(_sleve_columns(5, "up"), z_position)
    targets = [t * factor for t in THETA_TARGETS]

    result = vx.interpolate_sleve_to_theta_levels(data, h, theta, targets, target_t_units, folding_mode=folding_mode)
    expected = ref.ref_interpolate_sleve_to_theta_levels(
        data, h, theta, targets, target_t_units, folding_mode=folding_mode
    )

    _assert_same(result, expected)
    np.testing.assert_allclose(result["z"].values, THETA_TARGETS)


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"folding_mode": "xx"}, "unsupported mode"),
        ({"target_t_units": "C"}, "unsupported value of th_tc_units"),
        ({"target_theta": [0.5]}, "out of range"),
        ({"target_theta": [1001.0]}, "out of range"),
    ],
)
def test_xr_sleve_to_theta_errors_vs_reference(kwargs, error):
    data, h, theta = _sleve_inputs(_sleve_columns(6, "up"), 0)
    args = {"target_theta": [280.0], "target_t_units": "K", "folding_mode": "undef_fold"} | kwargs

    with pytest.raises(ValueError, match=error):
        ref.ref_interpolate_sleve_to_theta_levels(data, h, theta, **args)
    with pytest.raises(ValueError, match=error):
        vx.interpolate_sleve_to_theta_levels(data, h, theta, **args)


# ---------------------------------------------------------------------------------------------
# interpolate_monotonic and interpolate_to_pressure_levels
# ---------------------------------------------------------------------------------------------


def _monotonic_columns(seed, descending, nlev=9, shape=(5, 7)):
    """Random data with the vertical axis first and a strictly monotonic coordinate."""
    rng = np.random.default_rng(seed)
    full = (nlev,) + shape
    coord = 100.0 + np.cumsum(rng.uniform(5.0, 60.0, size=full), axis=0)
    if descending:
        coord = coord[::-1]
    data = rng.normal(loc=270.0, scale=10.0, size=full)
    return data, coord


def _inner_targets(coord, n=7, seed=0):
    """Targets inside the coordinate range of all the columns, plus levels of one of them."""
    rng = np.random.default_rng(seed)
    low = coord.min(axis=0).max()
    high = coord.max(axis=0).min()
    assert low < high
    targets = [float(x) for x in rng.uniform(low, high, size=n)]
    # exact hits of interior levels of a column
    targets += [float(x) for x in coord[:, 2, 2] if low < x < high][:2]
    assert len(targets) > n
    return targets


@pytest.mark.parametrize("z_position", Z_POSITIONS)
@pytest.mark.parametrize("descending", [True, False])
@pytest.mark.parametrize("interpolation", ["linear", "log", "nearest"])
def test_xr_interpolate_monotonic_vs_reference(interpolation, descending, z_position):
    data, coord = _monotonic_columns(0, descending)
    targets = _inner_targets(coord)
    da = _make(data, z_position, coords=_coords(data.shape[1:]), name="t", attrs={"units": "K"})
    dc = _make(coord, z_position, coords=_coords(data.shape[1:]))

    result = vx.interpolate_monotonic(da, dc, targets, "isobaricInhPa", interpolation, vertical_dim="z")
    expected = ref.ref_interpolate_monotonic(da, dc, targets, "isobaricInhPa", interpolation, vertical_dim="z")

    _assert_same(result, expected, rtol=1e-11)
    assert np.isfinite(result.values).all()


@pytest.mark.parametrize("descending", [True, False])
@pytest.mark.parametrize("interpolation", ["linear", "log"])
def test_xr_interpolate_monotonic_out_of_range_vs_reference(interpolation, descending):
    """The targets outside the coordinate range are nan in linear and log modes."""
    data, coord = _monotonic_columns(1, descending)
    targets = [float(coord.min() - 10.0), *_inner_targets(coord), float(coord.max() + 10.0)]
    da = _make(data, 0, coords=_coords(data.shape[1:]))
    dc = _make(coord, 0, coords=_coords(data.shape[1:]))

    result = vx.interpolate_monotonic(da, dc, targets, interpolation=interpolation)
    expected = ref.ref_interpolate_monotonic(da, dc, targets, interpolation=interpolation)

    _assert_same(result, expected, rtol=1e-11)
    assert np.isnan(result.values[0]).all() and np.isnan(result.values[-1]).all()


@pytest.mark.parametrize("descending", [True, False])
@pytest.mark.parametrize("interpolation", ["linear", "log", "nearest"])
def test_xr_interpolate_monotonic_1d_coords_vs_reference(interpolation, descending):
    """Coordinates defined only on the vertical dimension, broadcast over the data."""
    data, coord = _monotonic_columns(2, descending)
    coord1d = coord[:, 0, 0]
    targets = [float(x) for x in np.linspace(coord1d.min() + 1.0, coord1d.max() - 1.0, 9)]
    da = _make(data, 1, coords=_coords(data.shape[1:]), name="t")
    dc = xr.DataArray(coord1d, dims="z")

    result = vx.interpolate_monotonic(da, dc, targets, interpolation=interpolation)
    expected = ref.ref_interpolate_monotonic(da, dc, targets, interpolation=interpolation)

    assert result.dims == da.dims
    # the reference broadcasts the data against the coordinates, which puts the vertical dimension first
    _assert_same(result, expected.transpose(*da.dims), rtol=1e-11)


@pytest.mark.parametrize("mode", ["linear", "log", "nearest"])
def test_xr_interpolate_monotonic_cases_vs_reference(mode):
    """The 1D cases of the array tests without nan, ties and end-level hits are the same as the reference."""
    n = 0
    for data, coord, target, case_mode, _ in cases["pressure_s_s_s"]:
        if case_mode != mode or np.isnan(data).any():
            continue
        # without the targets outside the range or at the end levels, nor ties
        lo, hi = min(coord), max(coord)
        target = [t for t in target if lo < t < hi]
        if mode == "nearest":
            # no ties
            target = [t for t in target if not np.isclose(*sorted(abs(np.asarray(coord) - t))[:2])]
        da = xr.DataArray(np.asarray(data), dims="z", name="t")
        dc = xr.DataArray(np.asarray(coord), dims="z")

        result = vx.interpolate_monotonic(da, dc, target, interpolation=mode)
        expected = ref.ref_interpolate_monotonic(da, dc, target, interpolation=mode)

        _assert_same(result, expected)
        n += 1
    assert n > 0


@pytest.mark.parametrize("z_position", Z_POSITIONS)
@pytest.mark.parametrize("interpolation", ["linear", "log", "nearest"])
@pytest.mark.parametrize("units,factor", [("Pa", 1.0), ("hPa", 0.01)])
def test_xr_interpolate_to_pressure_vs_reference(units, factor, interpolation, z_position):
    rng = np.random.default_rng(3)
    shape = (8, 5, 7)
    p = np.linspace(10000.0, 100000.0, shape[0])[:, None, None] + rng.uniform(-3000.0, 3000.0, size=shape)
    data = rng.normal(loc=250.0, scale=10.0, size=shape)
    targets_pa = [90000.0, 30000.0, 70000.0, 50000.0, 60000.0]
    # the pressure range of all the columns
    assert p[0].max() < 30000.0 and p[-1].min() > 90000.0
    targets = [t * factor for t in targets_pa]

    da = _make(data, z_position, coords=_coords(shape[1:]), name="t", attrs={"units": "K"})
    dp = _make(p, z_position, coords=_coords(shape[1:]))

    result = vx.interpolate_to_pressure_levels(da, dp, targets, units, interpolation, vertical_dim="z")
    expected = ref.ref_interpolate_to_pressure_levels(da, dp, targets, units, interpolation, vertical_dim="z")

    _assert_same(result, expected, rtol=1e-11)
    # the targets are sorted and labelled in Pa
    np.testing.assert_allclose(result["z"].values, sorted(targets_pa))


@pytest.mark.parametrize(
    "kwargs,error",
    [
        ({"target_p_units": "bar"}, "unsupported value of target_p_units"),
        ({"target_p": [0.5]}, "out of range"),
        ({"target_p": [200000.0]}, "out of range"),
    ],
)
def test_xr_interpolate_to_pressure_errors_vs_reference(kwargs, error):
    da = xr.DataArray([1.0, 2.0, 3.0], dims="z")
    dp = xr.DataArray([900.0, 800.0, 700.0], dims="z")
    args = {"target_p": [800.0], "target_p_units": "Pa"} | kwargs

    with pytest.raises(ValueError, match=error):
        ref.ref_interpolate_to_pressure_levels(da, dp, **args)
    with pytest.raises(ValueError, match=error):
        vx.interpolate_to_pressure_levels(da, dp, **args)


# ---------------------------------------------------------------------------------------------
# Where the array code, and so the xarray wrapper, differs from the reference
# ---------------------------------------------------------------------------------------------


def _profile(data, coord, name="t"):
    return xr.DataArray(data, dims="z", name=name), xr.DataArray(coord, dims="z")


def test_xr_interpolate_monotonic_nearest_outside_range():
    """Nearest gives the value of the closest end level outside the coordinate range (nan in the reference)."""
    da, dc = _profile([1012.0, 1000.0, 990.0], [1012.0, 1000.0, 990.0])
    targets = [1022.0, 1012.0, 996.0, 987.0]

    result = vx.interpolate_monotonic(da, dc, targets, interpolation="nearest")
    expected = ref.ref_interpolate_monotonic(da, dc, targets, interpolation="nearest")

    np.testing.assert_array_equal(result.values, [1012.0, 1012.0, 1000.0, 990.0])
    np.testing.assert_array_equal(expected.values, [np.nan, 1012.0, 1000.0, np.nan])


@pytest.mark.parametrize("interpolation", ["linear", "log"])
def test_xr_interpolate_monotonic_outside_range_is_nan(interpolation):
    da, dc = _profile([1012.0, 1000.0, 990.0], [1012.0, 1000.0, 990.0])

    result = vx.interpolate_monotonic(da, dc, [1022.0, 987.0], interpolation=interpolation)

    assert np.isnan(result.values).all()


@pytest.mark.parametrize(
    "coord,expected_array,expected_reference",
    [
        # descending coordinate: the array code takes the level of the higher coordinate value (the
        # first one), the reference the one with the higher index
        ([1000.0, 900.0], 10.0, 20.0),
        # ascending coordinate: the higher coordinate value is also the higher index
        ([900.0, 1000.0], 20.0, 20.0),
    ],
)
def test_xr_interpolate_monotonic_nearest_tie(coord, expected_array, expected_reference):
    """The tie of the nearest mode goes to the level with the higher coordinate value."""
    da, dc = _profile([10.0, 20.0], coord)

    result = vx.interpolate_monotonic(da, dc, [950.0], interpolation="nearest")
    expected = ref.ref_interpolate_monotonic(da, dc, [950.0], interpolation="nearest")

    assert result.values[0] == expected_array
    assert expected.values[0] == expected_reference


def test_xr_interpolate_monotonic_exact_end_hit_next_to_nan():
    """A target at the first level of the coordinate (the highest value) gives its value even when
    the next level is nan (nan in the reference). At the last level the array code interpolates
    in the layer with the nan level, so the result is nan.
    """
    da, dc = _profile([1012.0, np.nan, 990.0], [1012.0, 1000.0, 990.0])
    targets = [1012.0, 990.0]

    result = vx.interpolate_monotonic(da, dc, targets)
    expected = ref.ref_interpolate_monotonic(da, dc, targets)

    np.testing.assert_array_equal(result.values, [1012.0, np.nan])
    assert np.isnan(expected.values).all()


def test_xr_interpolate_monotonic_nan_data_inside():
    da, dc = _profile([1012.0, np.nan, 990.0], [1012.0, 1000.0, 990.0])

    result = vx.interpolate_monotonic(da, dc, [1009.0, 995.0, 1000.0])

    assert np.isnan(result.values).all()


def test_xr_interpolate_monotonic_end_point_tolerance():
    """Targets within the tolerance of the array code of an end level get the value of the level."""
    da, dc = _profile([1012.0, 1000.0, 990.0], [1012.0, 1000.0, 990.0])
    targets = [1012.001, 989.999, 1012.5, 989.0]

    result = vx.interpolate_monotonic(da, dc, targets)
    expected = ref.ref_interpolate_monotonic(da, dc, targets)

    np.testing.assert_array_equal(result.values, [1012.0, 990.0, np.nan, np.nan])
    assert np.isnan(expected.values).all()


def test_xr_interpolate_monotonic_not_monotonic_raises():
    """The xarray wrapper checks the strict monotonicity of the coordinate, as the reference does."""
    da, dc = _profile([1.0, 2.0, 3.0, 4.0], [1000.0, 900.0, 950.0, 800.0])
    error = "target data is not monotonic in the vertical dimension"

    with pytest.raises(ValueError, match=error):
        ref.ref_interpolate_monotonic(da, dc, [850.0])
    with pytest.raises(ValueError, match=error):
        vx.interpolate_monotonic(da, dc, [850.0])


def test_xr_interpolate_to_pressure_not_monotonic_raises():
    da = xr.DataArray([1.0, 2.0, 3.0, 4.0], dims="z")
    dp = xr.DataArray([1000.0, 900.0, 950.0, 800.0], dims="z")
    error = "target data is not monotonic in the vertical dimension"

    with pytest.raises(ValueError, match=error):
        ref.ref_interpolate_to_pressure_levels(da, dp, [850.0])
    with pytest.raises(ValueError, match=error):
        vx.interpolate_to_pressure_levels(da, dp, [850.0])
