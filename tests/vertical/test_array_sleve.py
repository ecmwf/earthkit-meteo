# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

"""Tests for the array interpolate_sleve_to_coord_levels, interpolate_sleve_to_theta_levels
and interpolate_to_pressure_levels, cross-checked against the pre-unification pure-xarray
reference in ``_xr_reference.py`` on synthetic data.
"""

import os

import numpy as np
import pytest
from earthkit.utils.array.testing import NAMESPACE_DEVICES
from numpy.testing import assert_allclose, assert_array_equal

import earthkit.meteo.vertical.array as vertical
from earthkit.meteo.utils.testing import earthkit_test_data_path

xr = pytest.importorskip("xarray")

import _xr_reference as ref  # noqa: E402

NUMPY = [x for x in NAMESPACE_DEVICES if x[0]._earthkit_array_namespace_name == "numpy"]

FOLDING_MODES = ["low_fold", "high_fold", "undef_fold"]
# axis of the vertical dimension in arrays with three dimensions
VERTICAL_DIMS = [0, -1, 1]

THETA_TARGETS = [250.0, 270.5, 275.0, 280.0, 281.5, 285.0, 290.25, 295.0, 310.0]


def _layout(arr, vertical_dim):
    """Move the vertical axis of ``arr`` (first on input) to ``vertical_dim``."""
    return np.moveaxis(arr, 0, vertical_dim)


def _da(arr, vertical_dim):
    """DataArray with the vertical dimension "z" at ``vertical_dim``."""
    dims = ["y", "x"]
    dims.insert(vertical_dim % arr.ndim, "z")
    return xr.DataArray(arr, dims=dims)


def _assert_same(result, expected, rtol=1e-12, atol=0.0):
    """Compare an array result with a reference DataArray: shape, nan positions and values."""
    expected = expected.values
    assert result.shape == expected.shape
    assert_array_equal(np.isnan(result), np.isnan(expected))
    assert_allclose(result, expected, rtol=rtol, atol=atol, equal_nan=True)


def _sleve_columns(seed, kind="up", dtype=np.float64, nlev=12, shape=(5, 7), nan_fraction=0.0):
    """Random columns (vertical axis first) of data, height and a non-monotonic coordinate.

    The coordinate is a random walk with integer values and steps of -2..2, so it has flat layers,
    folds and values that are exactly equal to the integer targets.

    ``kind`` defines the height: "up" (increasing with the level index), "down" (decreasing) or
    "ties" (non-decreasing in steps of 100 m, with equal heights in neighbouring levels).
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


# ---------------------------------------------------------------------------------------------
# interpolate_sleve_to_coord_levels
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("vertical_dim", VERTICAL_DIMS)
@pytest.mark.parametrize("folding_mode", FOLDING_MODES)
@pytest.mark.parametrize("kind", ["up", "down", "ties"])
@pytest.mark.parametrize("seed", [0, 1, 2])
def test_sleve_to_coord_vs_reference(seed, kind, folding_mode, vertical_dim):
    data, h, coord = (_layout(x, vertical_dim) for x in _sleve_columns(seed, kind))

    result = vertical.interpolate_sleve_to_coord_levels(
        data, h, coord, THETA_TARGETS, folding_mode=folding_mode, vertical_dim=vertical_dim
    )
    expected = ref.ref_interpolate_sleve_to_coord_levels(
        _da(data, vertical_dim),
        _da(h, vertical_dim),
        _da(coord, vertical_dim),
        THETA_TARGETS,
        folding_mode=folding_mode,
    )

    _assert_same(result, expected)
    # the targets are found in the columns (the comparison is not only between nan)
    # (undef_fold gives nan for most of the columns, the targets are found many times)
    assert np.isfinite(result).sum() > (0 if folding_mode == "undef_fold" else result.size // 10)


@pytest.mark.parametrize("vertical_dim", VERTICAL_DIMS)
@pytest.mark.parametrize("folding_mode", FOLDING_MODES)
@pytest.mark.parametrize("seed", [10, 11])
def test_sleve_to_coord_nan_vs_reference(seed, folding_mode, vertical_dim):
    data, h, coord = (_layout(x, vertical_dim) for x in _sleve_columns(seed, "up", nan_fraction=0.08))
    assert np.isnan(data).any() and np.isnan(h).any() and np.isnan(coord).any()

    result = vertical.interpolate_sleve_to_coord_levels(
        data, h, coord, THETA_TARGETS, folding_mode=folding_mode, vertical_dim=vertical_dim
    )
    expected = ref.ref_interpolate_sleve_to_coord_levels(
        _da(data, vertical_dim),
        _da(h, vertical_dim),
        _da(coord, vertical_dim),
        THETA_TARGETS,
        folding_mode=folding_mode,
    )

    _assert_same(result, expected)
    assert np.isfinite(result).any()


@pytest.mark.parametrize("folding_mode", FOLDING_MODES)
def test_sleve_to_coord_float32_vs_reference(folding_mode):
    data, h, coord = _sleve_columns(3, "up", dtype=np.float32, nan_fraction=0.03)

    result = vertical.interpolate_sleve_to_coord_levels(data, h, coord, THETA_TARGETS, folding_mode)
    expected = ref.ref_interpolate_sleve_to_coord_levels(
        _da(data, 0), _da(h, 0), _da(coord, 0), THETA_TARGETS, folding_mode=folding_mode
    )

    assert result.dtype == np.float32
    _assert_same(result, expected, rtol=1e-5, atol=1e-6)


def test_sleve_to_coord_folding_modes_differ():
    """The three modes give different results where there are real folds."""
    data, h, coord = _sleve_columns(0, "up")
    res = {
        mode: vertical.interpolate_sleve_to_coord_levels(data, h, coord, [281.5], folding_mode=mode)
        for mode in FOLDING_MODES
    }

    low, high, undef = res["low_fold"], res["high_fold"], res["undef_fold"]
    folded = np.isnan(undef) & np.isfinite(low)
    assert folded.any()
    assert np.isfinite(high[folded]).all()
    assert (low != high)[folded].any()
    # without a fold all the modes agree
    unfolded = np.isfinite(undef)
    assert_array_equal(low[unfolded], undef[unfolded])
    assert_array_equal(high[unfolded], undef[unfolded])


@pytest.mark.parametrize(
    "folding_mode,expected",
    [("low_fold", 5.0), ("high_fold", 35.0), ("undef_fold", np.nan)],
)
def test_sleve_to_coord_explicit_fold(folding_mode, expected):
    # the target 0.5 is in the layers (0, 1) and (3, 4)
    data = np.array([0.0, 10.0, 20.0, 30.0, 40.0])
    h = np.array([0.0, 100.0, 200.0, 300.0, 400.0])
    coord = np.array([0.0, 1.0, 2.0, 1.0, 0.0])

    result = vertical.interpolate_sleve_to_coord_levels(data, h, coord, 0.5, folding_mode)

    assert result.shape == (1,)
    assert_allclose(result, [expected], equal_nan=True)


def test_sleve_to_coord_explicit_decreasing_and_flat():
    data = np.array([0.0, 10.0, 20.0, 30.0])
    h = np.array([0.0, 100.0, 200.0, 300.0])
    coord = np.array([3.0, 2.0, 2.0, 0.0])

    # decreasing coordinate, no extrapolation outside, the flat layer (1, 2) is only found with
    # the target that is equal to its coordinate (the lower level of the layer is used)
    result = vertical.interpolate_sleve_to_coord_levels(data, h, coord, [2.5, 1.0, 5.0, -1.0], "low_fold")
    assert_allclose(result, [5.0, 25.0, np.nan, np.nan], equal_nan=True)
    result = vertical.interpolate_sleve_to_coord_levels(data, h, coord, [2.0], "low_fold")
    assert_allclose(result, [10.0])
    # 2.0 is in the layers (0, 1), (1, 2) and (2, 3)
    result = vertical.interpolate_sleve_to_coord_levels(data, h, coord, [2.0], "undef_fold")
    assert_allclose(result, [np.nan], equal_nan=True)


@pytest.mark.parametrize("folding_mode", FOLDING_MODES)
def test_sleve_to_coord_flat_and_no_bracket_vs_reference(folding_mode):
    # columns with flat layers only, constant columns and columns not reaching the targets
    nlev = 6
    data = np.arange(nlev * 4, dtype=float).reshape(nlev, 4)
    h = np.tile(np.linspace(0.0, 500.0, nlev)[:, None], (1, 4))
    coord = np.stack(
        [
            np.full(nlev, 5.0),  # constant: flat everywhere
            np.array([5.0, 5.0, 6.0, 6.0, 7.0, 7.0]),  # flat layers between the steps
            np.linspace(0.0, 4.0, nlev),  # monotonic, does not reach 5.5
            np.linspace(10.0, 20.0, nlev),  # above all the targets
        ],
        axis=1,
    )
    targets = [5.0, 5.5, 6.0, 3.0, 25.0]

    result = vertical.interpolate_sleve_to_coord_levels(data, h, coord, targets, folding_mode)
    expected = ref.ref_interpolate_sleve_to_coord_levels(
        _da(data[..., None], 0).isel(x=0, drop=True),
        _da(h[..., None], 0).isel(x=0, drop=True),
        _da(coord[..., None], 0).isel(x=0, drop=True),
        targets,
        folding_mode=folding_mode,
    )
    _assert_same(result, expected)

    # the targets that are not in a column are nan
    assert np.isnan(result[3, 0])
    assert np.isnan(result[:, 3]).all()
    assert np.isnan(result[4]).all()
    if folding_mode != "undef_fold":
        # flat columns give the value of the lower level of the layer
        assert np.isfinite(result[0, 0])


def test_sleve_to_coord_no_target_found_is_nan_at_level_zero_data():
    # a column that never brackets the targets must not return the value at level 0
    data = np.array([[1.0], [2.0], [3.0]])
    coord = np.array([[1.0], [2.0], [3.0]])
    result = vertical.interpolate_sleve_to_coord_levels(data, data, coord, [10.0, 0.0], "low_fold")
    assert result.shape == (2, 1)
    assert np.isnan(result).all()


@pytest.mark.parametrize("vertical_dim", VERTICAL_DIMS)
def test_sleve_to_coord_scalar_target_and_shapes(vertical_dim):
    data, h, coord = (_layout(x, vertical_dim) for x in _sleve_columns(5, "up"))
    shape = list(data.shape)
    shape[vertical_dim] = 1

    scalar = vertical.interpolate_sleve_to_coord_levels(data, h, coord, 281.5, "low_fold", vertical_dim=vertical_dim)
    single = vertical.interpolate_sleve_to_coord_levels(data, h, coord, [281.5], "low_fold", vertical_dim=vertical_dim)
    several = vertical.interpolate_sleve_to_coord_levels(
        data, h, coord, [281.5, 281.5, 283.0], "low_fold", vertical_dim=vertical_dim
    )

    assert scalar.shape == tuple(shape)
    assert_array_equal(scalar, single)
    assert several.shape[vertical_dim] == 3
    assert_array_equal(np.take(several, [1], axis=vertical_dim), single)
    assert_array_equal(np.take(several, [0], axis=vertical_dim), single)


def test_sleve_to_coord_1d_and_default_mode():
    data, h, coord = (x[:, 0, 0] for x in _sleve_columns(7, "up"))
    result = vertical.interpolate_sleve_to_coord_levels(data, h, coord, THETA_TARGETS)
    expected = ref.ref_interpolate_sleve_to_coord_levels(
        _da(data[:, None, None], 0), _da(h[:, None, None], 0), _da(coord[:, None, None], 0), THETA_TARGETS
    )
    assert result.shape == (len(THETA_TARGETS),)
    _assert_same(result, expected.isel(y=0, x=0, drop=True))


def test_sleve_to_coord_integer_data_and_one_level():
    data = np.arange(5).reshape(5, 1)
    coord = np.arange(5).reshape(5, 1)
    result = vertical.interpolate_sleve_to_coord_levels(data, data, coord, [1.5], "low_fold")
    assert result.dtype == np.float64
    assert_allclose(result, [[1.5]])

    # fewer than two levels or no target: nothing to interpolate
    one = vertical.interpolate_sleve_to_coord_levels(data[:1], data[:1], coord[:1], [0.0, 1.0])
    assert one.shape == (2, 1)
    assert np.isnan(one).all()
    none = vertical.interpolate_sleve_to_coord_levels(data, data, coord, [])
    assert none.shape == (0, 1)


def test_sleve_to_coord_errors():
    data, h, coord = _sleve_columns(0, "up")

    with pytest.raises(ValueError, match="Unsupported mode"):
        vertical.interpolate_sleve_to_coord_levels(data, h, coord, [281.0], "bad_fold")
    with pytest.raises(ValueError, match="vertical_dim"):
        vertical.interpolate_sleve_to_coord_levels(data, h, coord, [281.0], vertical_dim=3)
    with pytest.raises(ValueError, match="same shape"):
        vertical.interpolate_sleve_to_coord_levels(data, h[:-1], coord, [281.0])

    # the same error as the reference
    with pytest.raises(ValueError, match="Unsupported mode"):
        ref.ref_interpolate_sleve_to_coord_levels(_da(data, 0), _da(h, 0), _da(coord, 0), [281.0], folding_mode="bad")


@pytest.mark.parametrize("xp,device", NUMPY)
def test_sleve_to_coord_namespace(xp, device):
    data, h, coord = (xp.asarray(x, device=device) for x in _sleve_columns(0, "up"))
    result = vertical.interpolate_sleve_to_coord_levels(data, h, coord, THETA_TARGETS)
    assert xp.asarray(result).shape == (len(THETA_TARGETS), 5, 7)


# ---------------------------------------------------------------------------------------------
# interpolate_sleve_to_theta_levels
# ---------------------------------------------------------------------------------------------


@pytest.mark.parametrize("vertical_dim", VERTICAL_DIMS)
@pytest.mark.parametrize("folding_mode", FOLDING_MODES)
def test_sleve_to_theta_vs_reference(folding_mode, vertical_dim):
    data, h, theta = (_layout(x, vertical_dim) for x in _sleve_columns(20, "up", nan_fraction=0.03))

    result = vertical.interpolate_sleve_to_theta_levels(
        data, h, theta, THETA_TARGETS, "K", folding_mode, vertical_dim=vertical_dim
    )
    expected = ref.ref_interpolate_sleve_to_theta_levels(
        _da(data, vertical_dim), _da(h, vertical_dim), _da(theta, vertical_dim), THETA_TARGETS, "K", folding_mode
    )

    _assert_same(result, expected)
    assert np.isfinite(result).any()


def test_sleve_to_theta_default_mode_is_undef_fold():
    data, h, theta = _sleve_columns(21, "up")
    result = vertical.interpolate_sleve_to_theta_levels(data, h, theta, THETA_TARGETS)
    expected = vertical.interpolate_sleve_to_theta_levels(data, h, theta, THETA_TARGETS, "K", "undef_fold")
    assert_array_equal(result, expected)


@pytest.mark.parametrize("folding_mode", FOLDING_MODES)
def test_sleve_to_theta_units(folding_mode):
    data, h, theta = _sleve_columns(22, "up")
    targets_ck = [t * 100.0 for t in THETA_TARGETS]

    in_k = vertical.interpolate_sleve_to_theta_levels(data, h, theta, THETA_TARGETS, "K", folding_mode)
    in_ck = vertical.interpolate_sleve_to_theta_levels(data, h, theta, targets_ck, "cK", folding_mode)
    expected = ref.ref_interpolate_sleve_to_theta_levels(
        _da(data, 0), _da(h, 0), _da(theta, 0), targets_ck, "cK", folding_mode
    )

    assert np.isfinite(in_k).any()
    _assert_same(in_ck, expected)
    assert_allclose(in_ck, in_k, rtol=1e-12, equal_nan=True)


def test_sleve_to_theta_targets_are_not_sorted():
    data, h, theta = _sleve_columns(23, "up")
    targets = [290.25, 270.5, 285.0]
    result = vertical.interpolate_sleve_to_theta_levels(data, h, theta, targets, folding_mode="low_fold")
    for i, t in enumerate(targets):
        single = vertical.interpolate_sleve_to_theta_levels(data, h, theta, [t], folding_mode="low_fold")
        assert_array_equal(result[i : i + 1], single)


def test_sleve_to_theta_scalar_target():
    data, h, theta = _sleve_columns(23, "up")
    scalar = vertical.interpolate_sleve_to_theta_levels(data, h, theta, 281.5, folding_mode="low_fold")
    single = vertical.interpolate_sleve_to_theta_levels(data, h, theta, [281.5], folding_mode="low_fold")
    assert_array_equal(scalar, single)


@pytest.mark.parametrize(
    "targets,units,match",
    [
        ([0.5], "K", "out of range"),
        ([1000.5], "K", "out of range"),
        ([280.0, 1001.0], "K", "out of range"),
        ([50.0], "cK", "out of range"),
        ([100001.0], "cK", "out of range"),
        ([280.0], "mK", "unsupported value of th_tc_units"),
        ([280.0], "hPa", "unsupported value of th_tc_units"),
    ],
)
def test_sleve_to_theta_errors(targets, units, match):
    data, h, theta = _sleve_columns(0, "up")

    with pytest.raises(ValueError, match=match):
        vertical.interpolate_sleve_to_theta_levels(data, h, theta, targets, units)
    # the same errors as the reference
    with pytest.raises(ValueError, match=match):
        ref.ref_interpolate_sleve_to_theta_levels(_da(data, 0), _da(h, 0), _da(theta, 0), targets, units)


def test_sleve_to_theta_folding_mode_error():
    data, h, theta = _sleve_columns(0, "up")
    with pytest.raises(ValueError, match="unsupported mode"):
        vertical.interpolate_sleve_to_theta_levels(data, h, theta, [280.0], folding_mode="bad")
    with pytest.raises(ValueError, match="unsupported mode"):
        ref.ref_interpolate_sleve_to_theta_levels(_da(data, 0), _da(h, 0), _da(theta, 0), [280.0], folding_mode="bad")


# ---------------------------------------------------------------------------------------------
# interpolate_to_pressure_levels
# ---------------------------------------------------------------------------------------------

# targets in hPa, not sorted, no exact hits of the levels, partly outside the pressure range
# of the columns (the top is at 10 hPa, the surface between 950 and 1050 hPa)
P_TARGETS_HPA = [850.3, 40.7, 500.9, 5.0, 250.2, 1100.5, 700.1]
# targets inside the range of all the columns
P_TARGETS_HPA_INNER = [850.3, 40.7, 500.9, 250.2, 700.1]


def _pressure_columns(seed, order="down", nlev=15, shape=(5, 7), p_unit="Pa"):
    """Random data and strictly monotonic pressure (Pa), vertical axis first.

    The pressure increases with the level index for ``order="down"`` (model levels) and decreases
    for ``order="up"``.
    """
    rng = np.random.default_rng(seed)
    p_sfc = rng.uniform(950.0, 1050.0, size=shape) * 100.0
    x = np.linspace(0.0, 1.0, nlev)[:, None, None]
    log_p = np.log(1000.0) * (1.0 - x) + np.log(p_sfc)[None] * x
    dlog = (np.log(p_sfc) - np.log(1000.0)) / (nlev - 1)
    log_p = log_p + rng.uniform(-0.3, 0.3, size=(nlev,) + shape) * dlog[None] * np.sin(np.pi * x)
    p = np.exp(log_p)
    data = 200.0 + 100.0 * rng.uniform(size=(nlev,) + shape)
    if order == "up":
        p = p[::-1]
    assert (np.diff(p, axis=0) > 0).all() or (np.diff(p, axis=0) < 0).all()
    return data, p


@pytest.mark.parametrize("vertical_dim", VERTICAL_DIMS)
@pytest.mark.parametrize("order", ["down", "up"])
@pytest.mark.parametrize("interpolation", ["linear", "log"])
def test_to_pressure_hpa_vs_reference(interpolation, order, vertical_dim):
    data, p = (_layout(x, vertical_dim) for x in _pressure_columns(0, order))

    result = vertical.interpolate_to_pressure_levels(
        data, p, P_TARGETS_HPA, "hPa", interpolation, vertical_dim=vertical_dim
    )
    expected = ref.ref_interpolate_to_pressure_levels(
        _da(data, vertical_dim), _da(p, vertical_dim), P_TARGETS_HPA, "hPa", interpolation
    )

    _assert_same(result, expected, rtol=1e-10)
    # both finite and nan values (outside of the column) are compared
    n = np.isnan(result).sum()
    assert 0 < n < result.size
    # the output levels are sorted: the tops of the columns are not found at 5 hPa
    assert np.isnan(np.take(result, [list(np.sort(P_TARGETS_HPA)).index(5.0)], axis=vertical_dim)).all()


@pytest.mark.parametrize("vertical_dim", VERTICAL_DIMS)
@pytest.mark.parametrize("interpolation", ["linear", "log", "nearest"])
def test_to_pressure_pa_inner_targets_vs_reference(interpolation, vertical_dim):
    data, p = (_layout(x, vertical_dim) for x in _pressure_columns(1))
    targets = [t * 100.0 for t in P_TARGETS_HPA_INNER]

    result = vertical.interpolate_to_pressure_levels(
        data, p, targets, "Pa", interpolation=interpolation, vertical_dim=vertical_dim
    )
    expected = ref.ref_interpolate_to_pressure_levels(
        _da(data, vertical_dim), _da(p, vertical_dim), targets, "Pa", interpolation
    )

    assert np.isfinite(result).all()
    _assert_same(result, expected, rtol=1e-10)


def test_to_pressure_default_arguments_vs_reference():
    data, p = _pressure_columns(2)
    targets = [30000.0, 85000.0]
    result = vertical.interpolate_to_pressure_levels(data, p, targets)
    expected = ref.ref_interpolate_to_pressure_levels(_da(data, 0), _da(p, 0), targets)
    _assert_same(result, expected, rtol=1e-10)


@pytest.mark.parametrize("vertical_dim", [0, -1])
def test_to_pressure_1d_pressure_vs_reference(vertical_dim):
    data, p = _pressure_columns(3)
    p1d = p[:, 0, 0]
    data = _layout(data, vertical_dim)
    targets = [t * 100.0 for t in P_TARGETS_HPA_INNER]

    result = vertical.interpolate_to_pressure_levels(data, p1d, targets, vertical_dim=vertical_dim)
    da = _da(data, vertical_dim)
    expected = ref.ref_interpolate_to_pressure_levels(da, xr.DataArray(p1d, dims=["z"]), targets, "Pa")
    # the reference may reorder the dimensions with a 1D pressure
    _assert_same(result, expected.transpose(*da.dims), rtol=1e-10)


def test_to_pressure_targets_are_sorted_and_in_pa():
    data, p = _pressure_columns(4)
    unsorted = vertical.interpolate_to_pressure_levels(data, p, [850.3, 40.7, 500.9], "hPa")
    ordered = vertical.interpolate_to_pressure_levels(data, p, [4070.0, 50090.0, 85030.0], "Pa")
    # (850.3 hPa is not exactly 85030 Pa in floating point)
    assert_allclose(unsorted, ordered, rtol=1e-12)

    # the same as interpolate_monotonic on the sorted targets
    expected = vertical.interpolate_monotonic(data, p, np.array([4070.0, 50090.0, 85030.0]))
    assert_allclose(unsorted, expected, rtol=1e-12)
    assert unsorted.shape == (3, 5, 7)


def test_to_pressure_scalar_target():
    data, p = _pressure_columns(4)
    scalar = vertical.interpolate_to_pressure_levels(data, p, 500.9, "hPa")
    single = vertical.interpolate_to_pressure_levels(data, p, [500.9], "hPa")
    assert scalar.shape == (1, 5, 7)
    assert_array_equal(scalar, single)


@pytest.mark.parametrize("interpolation", ["linear", "log", "nearest"])
def test_to_pressure_is_interpolate_monotonic(interpolation):
    # all the interpolate_monotonic options are passed on, including the auxiliary levels
    data, p = _pressure_columns(5)
    aux_min_data = np.full(data.shape[1:], 111.0)
    aux_max_data = np.full(data.shape[1:], 333.0)
    # 5 hPa is above the top (10 hPa) and 1100.5 hPa below the surface
    targets_hpa = [1100.5, 5.0, 500.9, 70.0]
    targets = np.sort(np.array(targets_hpa)) * 100.0

    kwargs = dict(
        aux_min_level_data=aux_max_data,  # the minimum level is the one with the lowest pressure
        aux_min_level_coord=200.0,
        aux_max_level_data=aux_min_data,
        aux_max_level_coord=130000.0,
    )
    result = vertical.interpolate_to_pressure_levels(data, p, targets_hpa, "hPa", interpolation, **kwargs)
    expected = vertical.interpolate_monotonic(data, p, targets, interpolation, **kwargs)
    without = vertical.interpolate_to_pressure_levels(data, p, targets_hpa, "hPa", interpolation)

    assert_allclose(result, expected, rtol=1e-12, equal_nan=True)
    # the auxiliary levels make a difference
    assert not np.array_equal(result, without, equal_nan=True)


@pytest.mark.parametrize(
    "targets,units,match",
    [
        ([0.5], "Pa", "out of range"),
        ([120001.0], "Pa", "out of range"),
        ([500.0, 1201.0], "hPa", "out of range"),
        ([0.001], "hPa", "out of range"),
        ([500.0], "kPa", "unsupported value of target_p_units"),
        ([500.0], "K", "unsupported value of target_p_units"),
    ],
)
def test_to_pressure_errors(targets, units, match):
    data, p = _pressure_columns(0)

    with pytest.raises(ValueError, match=match):
        vertical.interpolate_to_pressure_levels(data, p, targets, units)
    # the same errors as the reference
    with pytest.raises(ValueError, match=match):
        ref.ref_interpolate_to_pressure_levels(_da(data, 0), _da(p, 0), targets, units)


def test_to_pressure_range_limits_are_valid():
    data, p = _pressure_columns(0)
    result = vertical.interpolate_to_pressure_levels(data, p, [1.0, 120000.0], "Pa")
    assert result.shape == (2, 5, 7)
    result = vertical.interpolate_to_pressure_levels(data, p, [0.01, 1200.0], "hPa")
    assert result.shape == (2, 5, 7)


def test_to_pressure_interpolation_error():
    data, p = _pressure_columns(0)
    with pytest.raises(ValueError, match="interpolation"):
        vertical.interpolate_to_pressure_levels(data, p, [50000.0], interpolation="cubic")
    with pytest.raises(ValueError, match="interpolation"):
        ref.ref_interpolate_to_pressure_levels(_da(data, 0), _da(p, 0), [50000.0], interpolation="cubic")


@pytest.mark.parametrize("xp,device", NUMPY)
def test_to_pressure_namespace(xp, device):
    data, p = (xp.asarray(x, device=device) for x in _pressure_columns(0))
    result = vertical.interpolate_to_pressure_levels(data, p, [500.0], "hPa")
    assert xp.asarray(result).shape == (1, 5, 7)


# ---------------------------------------------------------------------------------------------
# local reference data (not downloaded: the test is skipped when the files are not available)
# ---------------------------------------------------------------------------------------------


@pytest.fixture
def local_input():
    path = earthkit_test_data_path(os.path.join("test-data", "sleve_to_theta_input.nc"))
    if not os.path.exists(path):
        pytest.skip(f"{path} is not available locally")

    from earthkit.meteo.thermo.array import potential_temperature

    ds = xr.open_dataset(path).rename({"level": "z"})
    p, t, h = ds["P"], ds["T"], ds["HFL"]
    theta = xr.apply_ufunc(potential_temperature, t, p)
    return t, h, p, theta


@pytest.mark.parametrize("folding_mode", FOLDING_MODES)
def test_sleve_to_theta_local_data_vs_reference(folding_mode, local_input):
    t, h, _, theta = local_input
    targets = [280.0, 290.0, 310.0, 315.0, 320.0, 325.0, 330.0, 335.0]
    dims = t.dims
    axis = dims.index("z")

    result = vertical.interpolate_sleve_to_theta_levels(
        t.values,
        h.transpose(*dims).values,
        theta.transpose(*dims).values,
        targets,
        "K",
        folding_mode,
        vertical_dim=axis,
    )
    expected = ref.ref_interpolate_sleve_to_theta_levels(t, h, theta, targets, "K", folding_mode)

    _assert_same(result, expected.transpose(*dims), rtol=1e-6)


@pytest.mark.parametrize("interpolation", ["linear", "log"])
def test_to_pressure_local_data_vs_reference(interpolation, local_input):
    t, _, p, _ = local_input
    targets = [500.0, 600.0, 700.0, 800.0, 900.0]
    dims = t.dims
    axis = dims.index("z")

    result = vertical.interpolate_to_pressure_levels(
        t.values, p.transpose(*dims).values, targets, "hPa", interpolation, vertical_dim=axis
    )
    expected = ref.ref_interpolate_to_pressure_levels(t, p, targets, "hPa", interpolation)

    _assert_same(result, expected.transpose(*dims), rtol=1e-6)
