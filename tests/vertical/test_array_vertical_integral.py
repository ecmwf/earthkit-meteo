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
from earthkit.utils.array.convert import convert
from earthkit.utils.array.testing import NAMESPACE_DEVICES

import earthkit.meteo.vertical as vertical_high_level
import earthkit.meteo.vertical.array as vertical_array
from earthkit.meteo import constants
from earthkit.meteo.utils.testing import Tolerance


@pytest.fixture
def vertical():
    return vertical_array


# ----------------------------------------------------------------------------
# Test data (numpy float64; backend arrays are created from the .tolist()
# representations so that the default dtype of each backend is used).
# ----------------------------------------------------------------------------

G = constants.g

# pressure levels (Pa), data (3, 2) and the trapezoidal weights
# w0 = (20000 - 10000) / 2, w1 = (40000 - 10000) / 2, w2 = (40000 - 20000) / 2
P = np.array([10000.0, 20000.0, 40000.0])
W_P = np.array([5000.0, 15000.0, 10000.0])
F = np.array([[1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
EXP_P = F.T @ W_P / G  # (65000, 130000) / g

# pressure interfaces (N + 1 values) and layer pressure differences
P_INTF = np.array([5000.0, 15000.0, 30000.0, 70000.0])
DP_INTF = np.diff(P_INTF)  # (10000, 15000, 40000)
EXP_P_INTF = (F * DP_INTF[:, None]).sum(axis=0) / G  # (160000, 320000) / g

# heights (m), trapezoidal weights, interfaces, densities
Z = np.array([0.0, 1000.0, 2000.0])
W_Z = np.array([500.0, 1000.0, 500.0])
EXP_Z = F.T @ W_Z  # (4000, 8000)
Z_INTF = np.array([100.0, 600.0, 1500.0, 3000.0])
DZ_INTF = np.diff(Z_INTF)  # (500, 900, 1500)
EXP_Z_INTF = (F * DZ_INTF[:, None]).sum(axis=0)  # (6800, 13600)
RHO = np.array([1.2, 0.9, 0.6])  # kg m-3 on the data levels
EXP_RHO = (F * (W_Z * RHO)[:, None]).sum(axis=0)  # (3300, 6600)

# synthetic hybrid (IFS model) level definition: 5 full levels, 6 half levels
NLEV = 5
A_HYBRID = np.linspace(0.0, 1000.0, NLEV + 1)  # Pa
B_HYBRID = np.linspace(0.0, 1.0, NLEV + 1)
SP = np.array([100000.0, 98000.0])  # surface pressure (Pa) at two grid points
F_HYBRID = np.arange(1.0, NLEV + 1)[:, None] * np.ones((1, len(SP)))  # (NLEV, 2)

# tolerance of the backends (the tests are exact in float64; float32 needs slack)
TOL = Tolerance({64: (1e-8, 1e-6), 32: (1e-3, 1e-4)})


def _to_backend(xp, device, *objs):
    return tuple(xp.asarray(o, device=device) for o in objs)


def _lists(*arrays):
    return [a.tolist() if isinstance(a, np.ndarray) else a for a in arrays]


def _as_numpy(a):
    # results are compared in numpy on the CPU: the earthkit-utils isclose
    # helper fails when a torch MPS result is compared to an array living on
    # another device, and the torch array-api wrapper rejects negative strides
    return np.asarray(convert(a, array_namespace="numpy", device="cpu"), dtype="float64")


def _check(res, expected, dtype):
    atol, rtol = TOL.get(dtype=dtype)
    np.testing.assert_allclose(_as_numpy(res), np.asarray(expected, dtype="float64"), atol=atol, rtol=rtol)


def _hybrid_interfaces(idx):
    # interface pressures p_{k+1/2} = A_{k+1/2} + B_{k+1/2} * sp computed
    # independently from the A and B coefficients and the surface pressure,
    # with the half-level numbers in ``idx`` (vertical axis first)
    return A_HYBRID[idx][:, None] + B_HYBRID[idx][:, None] * SP[None, :]


def _interface_expected(data_np, p):
    # sum_k f_k * |p_{k+1} - p_k| / g with p computed by _hybrid_interfaces
    return (data_np * np.abs(np.diff(p, axis=0))).sum(axis=0) / G


# ----------------------------------------------------------------------------
# pressure: coordinates on the data levels (trapezoidal rule)
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
def test_pressure_trapezoid_manual(vertical, xp, device):
    # hand-computed example: sum(f_i * w_i) / g with w = [5000, 15000, 10000] Pa
    # column 0: (1 * 5000 + 2 * 15000 + 3 * 10000) / g = 65000 / g
    data, p = _to_backend(xp, device, *_lists(F, P))
    res = vertical.vertical_integral_pressure(data, p)
    assert res.shape == EXP_P.shape
    _check(res, EXP_P, data.dtype)

    # single column: 1D data gives a scalar result
    res_1d = vertical.vertical_integral_pressure(data[:, 0], p)
    assert _as_numpy(res_1d).shape == ()
    _check(res_1d, EXP_P[0], data.dtype)

    # a column given as (N, 1) returns shape (1,)
    res_col = vertical.vertical_integral_pressure(data[:, :1], p)
    assert _as_numpy(res_col).shape == (1,)
    _check(res_col, EXP_P[:1], data.dtype)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
def test_pressure_ascending_equals_descending(vertical, xp, device):
    # the absolute differences make the direction of the coordinate irrelevant
    data_up, p_up = _to_backend(xp, device, *_lists(F, P))
    data_down, p_down = _to_backend(xp, device, *_lists(F[::-1], P[::-1]))

    res_up = vertical.vertical_integral_pressure(data_up, p_up)
    res_down = vertical.vertical_integral_pressure(data_down, p_down)
    _check(res_up, EXP_P, data_up.dtype)
    _check(res_down, EXP_P, data_up.dtype)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
def test_pressure_constant_field(vertical, xp, device):
    # the trapezoidal rule is exact for a constant field: I = c * (p_bot - p_top) / g
    data_np = np.full((len(P), 2), 3.0)
    expected = np.full(2, 3.0 * (P[-1] - P[0]) / G)

    data, p = _to_backend(xp, device, *_lists(data_np, P))
    res = vertical.vertical_integral_pressure(data, p)
    _check(res, expected, data.dtype)

    # the descending order gives the same result
    data_d, p_d = _to_backend(xp, device, *_lists(data_np[::-1], P[::-1]))
    res = vertical.vertical_integral_pressure(data_d, p_d)
    _check(res, expected, data.dtype)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
def test_pressure_f_equals_p(vertical, xp, device):
    # f = p: the trapezoidal rule integrates p exactly, giving
    # I = (p_bot^2 - p_top^2) / (2 g)
    data_np = P[:, None] * np.ones((1, 2))
    expected = np.full(2, (P[-1] ** 2 - P[0] ** 2) / (2 * G))

    data, p = _to_backend(xp, device, *_lists(data_np, P))
    res = vertical.vertical_integral_pressure(data, p)
    _check(res, expected, data.dtype)

    # the descending order gives the same (positive) result
    data_d, p_d = _to_backend(xp, device, *_lists(data_np[::-1], P[::-1]))
    res = vertical.vertical_integral_pressure(data_d, p_d)
    _check(res, expected, data.dtype)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
def test_pressure_data_shaped(vertical, xp, device):
    # data-shaped coordinate with a different monotonic order in each column
    p_full = np.tile(P, (2, 1)).T.copy()  # (3, 2)
    p_full[:, 1] = [40000.0, 20000.0, 10000.0]  # descending column
    # column 1 weights: [10000, 15000, 5000] -> (2 * 10000 + 4 * 15000 + 6 * 5000) / g
    expected = np.array([65000.0, 110000.0]) / G

    data, coord = _to_backend(xp, device, *_lists(F, p_full))
    res = vertical.vertical_integral_pressure(data, coord)
    _check(res, expected, data.dtype)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
def test_pressure_coord_broadcast(vertical, xp, device):
    # singleton non-vertical dimensions of "p" are broadcast over the data
    data, p = _to_backend(xp, device, *_lists(F, P))

    p_col = xp.asarray(P.reshape(3, 1).tolist(), device=device)  # (N, 1)
    res = vertical.vertical_integral_pressure(data, p_col)
    _check(res, EXP_P, data.dtype)

    # 1D coordinate along a non-default vertical_dim
    d23 = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])  # vertical axis at 1
    p_row = P.reshape(1, 3)  # (1, N) broadcast over the rows
    expected = (d23 * W_P).sum(axis=1) / G
    d23_b, p_row_b = _to_backend(xp, device, *_lists(d23, p_row))
    res = vertical.vertical_integral_pressure(d23_b, p_row_b, vertical_dim=1)
    _check(res, expected, d23_b.dtype)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
def test_pressure_data_shaped_nondefault_dim(vertical, xp, device):
    # (1, N, 1) coordinate with the vertical axis at position 1
    p4 = np.arange(1.0, 5.0) * 10000.0
    data_np = np.ones((3, 4, 5))
    coord = p4.reshape(1, 4, 1)
    expected = np.full((3, 5), (p4[-1] - p4[0]) / G)  # constant field: span / g

    data, coord_b = _to_backend(xp, device, *_lists(data_np, coord))
    res = vertical.vertical_integral_pressure(data, coord_b, vertical_dim=1)
    assert res.shape == expected.shape
    _check(res, expected, data.dtype)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize("vertical_dim", [0, 1, -1])
def test_pressure_vertical_dim(vertical, xp, device, vertical_dim):
    # the same result is obtained regardless of the position of the vertical axis
    rng = np.random.default_rng(seed=7)
    data_0 = rng.random((len(P), 2, 3)) * 10.0
    shift = {0: 0, 1: 1, -1: 2}[vertical_dim]
    data_np = np.moveaxis(data_0, 0, shift)  # vertical axis moved to `vertical_dim`
    expected = np.tensordot(data_0, W_P, axes=(0, 0)) / G  # (2, 3)

    data, p = _to_backend(xp, device, *_lists(data_np, P))
    res = vertical.vertical_integral_pressure(data, p, vertical_dim=vertical_dim)
    assert res.shape == expected.shape
    _check(res, expected, data.dtype)


# ----------------------------------------------------------------------------
# pressure: coordinates on the layer interfaces (N + 1 values)
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
def test_pressure_interfaces_manual(vertical, xp, device):
    # hand-computed example: w_k = |p_{k+1} - p_k| = [10000, 15000, 40000] Pa
    # column 0: (1 * 10000 + 2 * 15000 + 3 * 40000) / g = 160000 / g
    data, p = _to_backend(xp, device, *_lists(F, P_INTF))
    res = vertical.vertical_integral_pressure(data, p)
    assert res.shape == EXP_P_INTF.shape
    _check(res, EXP_P_INTF, data.dtype)

    # constant field: I = c * (p_last_interface - p_first_interface) / g
    data_c = np.full((3, 2), 2.0)
    expected_c = np.full(2, 2.0 * (P_INTF[-1] - P_INTF[0]) / G)
    data_c_b, p_int = _to_backend(xp, device, *_lists(data_c, P_INTF))
    res = vertical.vertical_integral_pressure(data_c_b, p_int)
    _check(res, expected_c, data_c_b.dtype)

    # the descending order gives the same result
    data_d, p_d = _to_backend(xp, device, *_lists(F[::-1], P_INTF[::-1]))
    res = vertical.vertical_integral_pressure(data_d, p_d)
    _check(res, EXP_P_INTF, data.dtype)

    # a single level with two interfaces (N = 1) is exact for a layer-constant field
    d1 = np.array([[4.0, 8.0]])
    x1 = np.array([20000.0, 30000.0])
    exp1 = np.array([40000.0, 80000.0]) / G
    d1_b, x1_b = _to_backend(xp, device, *_lists(d1, x1))
    res = vertical.vertical_integral_pressure(d1_b, x1_b)
    _check(res, exp1, d1_b.dtype)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
def test_pressure_f_equals_p_interfaces(vertical, xp, device):
    # f sampled at the layer midpoints of the interfaces x_k:
    # sum_k (x_k + x_{k+1}) / 2 * |x_{k+1} - x_k| telescopes to
    # (x_N^2 - x_0^2) / 2, so I = (x_N^2 - x_0^2) / (2 g)
    data_np = (0.5 * (P_INTF[:-1] + P_INTF[1:]))[:, None] * np.ones((1, 2))
    expected = np.full(2, (P_INTF[-1] ** 2 - P_INTF[0] ** 2) / (2 * G))

    data, p = _to_backend(xp, device, *_lists(data_np, P_INTF))
    res = vertical.vertical_integral_pressure(data, p)
    _check(res, expected, data.dtype)

    # the descending order gives the same (positive) result
    data_d, p_d = _to_backend(xp, device, *_lists(data_np[::-1], P_INTF[::-1]))
    res = vertical.vertical_integral_pressure(data_d, p_d)
    _check(res, expected, data.dtype)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize("vertical_dim", [0, 1, -1])
def test_pressure_interfaces_vertical_dim(vertical, xp, device, vertical_dim):
    # N + 1 = 4 interface values with the vertical axis at any position
    rng = np.random.default_rng(seed=3)
    data_0 = rng.random((3, 2, 4)) * 10.0
    expected = (data_0 * DP_INTF[:, None, None]).sum(axis=0) / G  # (2, 4)

    shift = {0: 0, 1: 1, -1: 2}[vertical_dim]
    data_np = np.moveaxis(data_0, 0, shift)
    data, p = _to_backend(xp, device, *_lists(data_np, P_INTF))
    res = vertical.vertical_integral_pressure(data, p, vertical_dim=vertical_dim)
    assert res.shape == expected.shape
    _check(res, expected, data.dtype)

    # data-shaped interface coordinate with the vertical values at
    # `vertical_dim` and singleton non-vertical dimensions
    coord_shape = [1, 1, 1]
    coord_shape[shift] = len(P_INTF)
    coord_b = xp.asarray(P_INTF.reshape(coord_shape).tolist(), device=device)
    res = vertical.vertical_integral_pressure(data, coord_b, vertical_dim=vertical_dim)
    _check(res, expected, data.dtype)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
def test_pressure_interfaces_hybrid_all_levels(vertical, xp, device):
    # all levels: the interfaces come from
    # pressure_on_hybrid_levels(sp, A, B, output="half")
    p_half = vertical.pressure_on_hybrid_levels(SP, A_HYBRID, B_HYBRID, output="half")
    assert p_half.shape == (NLEV + 1, len(SP))

    interfaces = _hybrid_interfaces(np.arange(NLEV + 1))
    np.testing.assert_allclose(np.asarray(p_half), interfaces)
    expected = _interface_expected(F_HYBRID, interfaces)

    data, p = _to_backend(xp, device, *_lists(F_HYBRID, np.asarray(p_half)))
    res = vertical.vertical_integral_pressure(data, p)
    assert res.shape == expected.shape
    _check(res, expected, data.dtype)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize(
    "levels,level_idx,half_idx",
    [
        ([2, 3, 4], [1, 2, 3], [1, 2, 3, 4]),  # ascending subset -> interfaces 1..4
        ([4, 3, 2], [3, 2, 1], [4, 3, 2, 1]),  # descending subset -> interfaces 4..1
    ],
)
def test_pressure_interfaces_hybrid_subset(vertical, xp, device, levels, level_idx, half_idx):
    # a subset of the full levels: the enveloping interfaces come from
    # pressure_on_hybrid_levels(sp, A, B, levels=levels, output=("full", "half"))
    _, p_half = vertical.pressure_on_hybrid_levels(SP, A_HYBRID, B_HYBRID, levels=levels, output=("full", "half"))
    assert p_half.shape == (len(level_idx) + 1, len(SP))

    interfaces = _hybrid_interfaces(np.asarray(half_idx))
    np.testing.assert_allclose(np.asarray(p_half), interfaces)

    data_np = F_HYBRID[level_idx]
    expected = _interface_expected(data_np, interfaces)

    data, p = _to_backend(xp, device, *_lists(data_np, np.asarray(p_half)))
    res = vertical.vertical_integral_pressure(data, p)
    assert res.shape == expected.shape
    _check(res, expected, data.dtype)


# ----------------------------------------------------------------------------
# height
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
def test_height_trapezoid_manual(vertical, xp, device):
    # hand-computed example: w = [500, 1000, 500] m, no 1/g
    # column 0: (1 * 500 + 2 * 1000 + 3 * 500) = 4000
    data, h = _to_backend(xp, device, *_lists(F, Z))
    res = vertical.vertical_integral_height(data, h)
    assert res.shape == EXP_Z.shape
    _check(res, EXP_Z, data.dtype)

    # constant field: I = c * (h_bot - h_top)
    data_c = np.full((3, 2), 2.0)
    expected_c = np.full(2, 2.0 * (Z[-1] - Z[0]))
    data_c_b, h_b = _to_backend(xp, device, *_lists(data_c, Z))
    res = vertical.vertical_integral_height(data_c_b, h_b)
    _check(res, expected_c, data_c_b.dtype)

    # the descending order gives the same result
    data_d, h_d = _to_backend(xp, device, *_lists(F[::-1], Z[::-1]))
    res = vertical.vertical_integral_height(data_d, h_d)
    _check(res, EXP_Z, data.dtype)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
def test_height_interfaces(vertical, xp, device):
    # N + 1 interface heights: w_k = |h_{k+1} - h_k| = [500, 900, 1500] m
    # column 0: (1 * 500 + 2 * 900 + 3 * 1500) = 6800
    data, h = _to_backend(xp, device, *_lists(F, Z_INTF))
    res = vertical.vertical_integral_height(data, h)
    _check(res, EXP_Z_INTF, data.dtype)

    # constant field: I = c * (h_last_interface - h_first_interface)
    data_c = np.full((3, 2), 2.0)
    expected_c = np.full(2, 2.0 * (Z_INTF[-1] - Z_INTF[0]))
    data_c_b, h_b = _to_backend(xp, device, *_lists(data_c, Z_INTF))
    res = vertical.vertical_integral_height(data_c_b, h_b)
    _check(res, expected_c, data_c_b.dtype)

    # the descending order gives the same result
    data_d, h_d = _to_backend(xp, device, *_lists(F[::-1], Z_INTF[::-1]))
    res = vertical.vertical_integral_height(data_d, h_d)
    _check(res, EXP_Z_INTF, data.dtype)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
def test_height_rho_1d(vertical, xp, device):
    # mass-weighted integral: I = sum w_i rho_i f_i (no g)
    # column 0: (500 * 1.2 * 1 + 1000 * 0.9 * 2 + 500 * 0.6 * 3) = 3300
    data, h, rho = _to_backend(xp, device, *_lists(F, Z, RHO))
    res = vertical.vertical_integral_height(data, h, rho=rho)
    _check(res, EXP_RHO, data.dtype)

    # rho is applied to the data, not to the weights: a constant rho and data
    # gives rho * c * (h_bot - h_top)
    data_c = np.full((3, 2), 2.0)
    rho_c = np.full(3, 1.5)
    expected = np.full(2, 1.5 * 2.0 * (Z[-1] - Z[0]))
    data_c_b, rho_c_b, h_b = _to_backend(xp, device, *_lists(data_c, rho_c, Z))
    res = vertical.vertical_integral_height(data_c_b, h_b, rho=rho_c_b)
    _check(res, expected, data_c_b.dtype)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
def test_height_rho_data_shaped(vertical, xp, device):
    # data-shaped rho with a different profile in each column
    rho_full = np.tile(RHO, (2, 1)).T.copy()  # (3, 2)
    rho_full[:, 1] = [0.6, 0.9, 1.2]  # increasing downwards
    # column 1: (500 * 0.6 * 2 + 1000 * 0.9 * 4 + 500 * 1.2 * 6) = 7800
    expected = (F * W_Z[:, None] * rho_full).sum(axis=0)

    data, h, rho = _to_backend(xp, device, *_lists(F, Z, rho_full))
    res = vertical.vertical_integral_height(data, h, rho=rho)
    _check(res, expected, data.dtype)

    # singleton non-vertical dimension (N, 1) broadcasts like the 1D rho
    rho_col = xp.asarray(RHO.reshape(3, 1).tolist(), device=device)
    res = vertical.vertical_integral_height(data, h, rho=rho_col)
    _check(res, EXP_RHO, data.dtype)

    # rho on the data levels combined with interface heights:
    # column 0: (1 * 500 * 1.2 + 2 * 900 * 0.9 + 3 * 1500 * 0.6) = 4920
    expected_i = (F * DZ_INTF[:, None] * RHO[:, None]).sum(axis=0)
    data_i, h_i, rho_i = _to_backend(xp, device, *_lists(F, Z_INTF, RHO))
    res = vertical.vertical_integral_height(data_i, h_i, rho=rho_i)
    _check(res, expected_i, data_i.dtype)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize("vertical_dim", [0, 1, -1])
def test_height_vertical_dim(vertical, xp, device, vertical_dim):
    rng = np.random.default_rng(seed=5)
    data_0 = rng.random((3, 2, 4)) * 10.0
    expected = np.tensordot(data_0, W_Z, axes=(0, 0))
    expected_rho = np.tensordot(data_0 * RHO[:, None, None], W_Z, axes=(0, 0))

    shift = {0: 0, 1: 1, -1: 2}[vertical_dim]
    data_np = np.moveaxis(data_0, 0, shift)
    data, h, rho = _to_backend(xp, device, *_lists(data_np, Z, RHO))

    res = vertical.vertical_integral_height(data, h, vertical_dim=vertical_dim)
    assert res.shape == expected.shape
    _check(res, expected, data.dtype)

    res = vertical.vertical_integral_height(data, h, rho=rho, vertical_dim=vertical_dim)
    assert res.shape == expected_rho.shape
    _check(res, expected_rho, data.dtype)


# ----------------------------------------------------------------------------
# NaN propagation
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
def test_nan_propagates(vertical, xp, device):
    # NaN in the data propagates to the whole column, other columns are unaffected
    data_np = F.copy()
    data_np[1, 0] = np.nan
    data, p = _to_backend(xp, device, *_lists(data_np, P))
    res = vertical.vertical_integral_pressure(data, p)
    assert np.isnan(_as_numpy(res)[0])
    _check(res[1:], EXP_P[1:], data.dtype)

    # NaN in the level coordinate propagates to the whole result
    p_nan = P.copy()
    p_nan[2] = np.nan
    data, p_nan_b = _to_backend(xp, device, *_lists(F, p_nan))
    res = vertical.vertical_integral_pressure(data, p_nan_b)
    assert bool(xp.all(xp.isnan(res)))

    # NaN in the density propagates to the whole column
    rho_nan = RHO.copy()
    rho_nan[0] = np.nan
    data, h, rho = _to_backend(xp, device, *_lists(F, Z, rho_nan))
    res = vertical.vertical_integral_height(data, h, rho=rho)
    assert bool(xp.all(xp.isnan(res)))


# ----------------------------------------------------------------------------
# output shape
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
def test_output_shape(vertical, xp, device):
    # the vertical axis is removed from the output in every case
    shape = (4, 3, 5)
    data, p, h, p_int, h_int, rho = _to_backend(
        xp,
        device,
        *_lists(
            np.ones(shape),
            np.arange(1.0, 5.0) * 10000.0,  # 4 level values
            np.arange(1.0, 5.0) * 100.0,
            np.arange(5.0) * 10000.0,  # 5 interface values
            np.arange(5.0) * 100.0,
            np.linspace(0.5, 1.5, 4),
        ),
    )

    assert vertical.vertical_integral_pressure(data, p).shape == (3, 5)
    assert vertical.vertical_integral_height(data, h).shape == (3, 5)
    assert vertical.vertical_integral_pressure(data, p_int).shape == (3, 5)
    assert vertical.vertical_integral_height(data, h_int).shape == (3, 5)
    assert vertical.vertical_integral_height(data, h, rho=rho).shape == (3, 5)

    # the vertical axis at a non-default position
    data3 = xp.asarray(np.ones((3, 4, 5)).tolist(), device=device)  # 4 levels at axis 1
    assert vertical.vertical_integral_pressure(data3, p, vertical_dim=1).shape == (3, 5)
    assert vertical.vertical_integral_height(data3, h, rho=rho, vertical_dim=1).shape == (3, 5)
    data4 = xp.asarray(np.ones((3, 5, 4)).tolist(), device=device)  # 4 levels at axis -1
    assert vertical.vertical_integral_pressure(data4, p, vertical_dim=-1).shape == (3, 5)
    assert vertical.vertical_integral_height(data4, h, vertical_dim=-1).shape == (3, 5)


# ----------------------------------------------------------------------------
# error cases
# ----------------------------------------------------------------------------


def _coord_error_cases():
    f = F  # (3, 2): three levels
    return [
        # 1D coordinate: length is neither N nor N + 1
        ("pressure", f, np.array([10000.0, 20000.0]), {}),
        ("pressure", f, np.arange(1000.0, 51000.0, 10000.0), {}),  # 5 values
        ("height", f, np.array([0.0, 1000.0]), {}),
        ("height", f, np.array([0.0, 500.0, 1000.0, 1500.0, 2000.0]), {}),  # 5 values
        # data-shaped coordinate: wrong size along the vertical axis
        ("pressure", f, np.zeros((5, 2)), {}),
        ("height", f, np.zeros((2, 2)), {}),
        # coordinate with the wrong number of dimensions (3D for 2D data)
        ("pressure", f, np.zeros((3, 1, 1)), {}),
        ("height", f, np.zeros((4, 1, 1)), {}),
        # non-vertical dimension neither singleton nor matching the data
        ("pressure", f, np.zeros((3, 3)), {}),
        ("height", f, np.zeros((4, 3)), {}),
        ("pressure", f, np.zeros((2, 3)), {"vertical_dim": 1}),
        # a single level with level coordinates (N < 2 needs interfaces instead)
        ("pressure", np.array([[1.0, 2.0]]), np.array([10000.0]), {}),
        ("height", np.array([[1.0, 2.0]]), np.array([0.0]), {}),
    ]


@pytest.mark.parametrize("func,data,coord,kwargs", _coord_error_cases())
def test_coordinate_errors(vertical, func, data, coord, kwargs):
    with pytest.raises(ValueError):
        getattr(vertical, f"vertical_integral_{func}")(data, coord, **kwargs)


def _rho_error_cases():
    f = F  # (3, 2): three levels
    z = np.array([0.0, 1000.0, 2000.0])
    return [
        # rho must be defined on the N data levels
        (f, z, np.array([1.0, 2.0]), {}),  # too few values
        (f, z, np.array([1.0, 2.0, 3.0, 4.0]), {}),  # N + 1 is not allowed for rho
        (f, z, np.zeros((3, 3)), {}),  # non-vertical dimension neither 1 nor 2
        (f, z, np.zeros((3, 2, 1)), {}),  # wrong number of dimensions
        (f, z, np.zeros((2, 3)), dict(vertical_dim=1)),  # vertical axis at the wrong size
    ]


@pytest.mark.parametrize("data,h,rho,kwargs", _rho_error_cases())
def test_rho_errors(vertical, data, h, rho, kwargs):
    with pytest.raises(ValueError):
        vertical.vertical_integral_height(data, h, rho=rho, **kwargs)


# ----------------------------------------------------------------------------
# high-level wrapper consistency
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("vertical_dim", [0, 1, -1])
def test_high_level_wrappers_match_array(vertical_dim):
    rng = np.random.default_rng(seed=11)
    data_0 = rng.random((len(P), 2, 3)) * 10.0
    shift = {0: 0, 1: 1, -1: 2}[vertical_dim]
    data = np.moveaxis(data_0, 0, shift)

    rho_shape = [1, 1, 1]
    rho_shape[shift] = len(RHO)

    cases = [
        ("vertical_integral_pressure", (data, P)),
        ("vertical_integral_pressure", (data, P[::-1])),
        ("vertical_integral_pressure", (data, P_INTF)),  # N + 1 interfaces
        ("vertical_integral_height", (data, Z)),
        ("vertical_integral_height", (data, Z_INTF, RHO)),  # interfaces + rho
        ("vertical_integral_height", (data, Z, RHO.reshape(rho_shape))),  # broadcastable rho
    ]

    for name, args in cases:
        kwargs = dict(vertical_dim=vertical_dim)
        res_high = getattr(vertical_high_level, name)(*args, **kwargs)
        res_array = getattr(vertical_array, name)(*args, **kwargs)
        assert isinstance(res_high, np.ndarray)
        assert res_high.shape == res_array.shape
        np.testing.assert_allclose(res_high, res_array)


# ----------------------------------------------------------------------------
# equivalence with the reference formulas (weights built explicitly)
# ----------------------------------------------------------------------------


def _reference_weights(x, nlev):
    # x has the vertical axis first and the dimensionality of the data. The weights
    # are always built in a float dtype: integer and bool coordinates are converted
    # to float64 by the implementation and the reference must not reproduce the
    # differences in the raw integer dtype (they would truncate or wrap around)
    if not (np.issubdtype(x.dtype, np.floating) or np.issubdtype(x.dtype, np.complexfloating)):
        x = x.astype("float64")
    if x.shape[0] == nlev + 1:
        return np.abs(x[1:] - x[:-1])
    mid = 0.5 * (x[:-1] + x[1:])
    left = np.concatenate((x[:1], mid), axis=0)
    right = np.concatenate((mid, x[-1:]), axis=0)
    return np.abs(right - left)


def _reference_integral(data, x, rho=None, vertical_dim=0, gravity=False):
    # the trapezoidal/layer sum with the weights built explicitly, vertical axis first.
    # Integer and bool data are computed in float64: this is the dtype policy of the
    # implementation (see _vertical_sum), not the raw promotion of the dtypes
    if not (np.issubdtype(data.dtype, np.floating) or np.issubdtype(data.dtype, np.complexfloating)):
        data = data.astype("float64")
    data = np.moveaxis(data, vertical_dim, 0)

    def _first(a):
        a = np.asarray(a)
        if a.ndim == 1:
            return a.reshape((-1,) + (1,) * (data.ndim - 1))
        return np.moveaxis(a, vertical_dim, 0)

    w = _reference_weights(_first(x), data.shape[0])
    if rho is not None:
        data = data * _first(rho)
    res = np.sum(data * w, axis=0)
    return res / G if gravity else res


def _ascending(rng, shape, axis, n, scale=1000.0, offset=50000.0):
    # random increasing coordinate with ``n`` values along ``axis``; ``shape`` is the
    # shape of the other dimensions
    full_shape = list(shape)
    full_shape.insert(axis, n)
    return offset + np.cumsum(rng.random(full_shape) * scale + 0.1 * scale, axis=axis)


def _random_case(seed, vertical_dim, coord, nlev, interfaces, rho_kind, descending):
    rng = np.random.default_rng(seed)
    other = (3, 4)
    ndim = len(other) + 1
    axis = vertical_dim % ndim
    data_shape = list(other)
    data_shape.insert(axis, nlev)
    data = rng.random(data_shape) + 0.5

    n = nlev + 1 if interfaces else nlev
    if coord == "1d":
        x = _ascending(rng, (), 0, n)
        if descending:
            x = x[::-1].copy()
    else:
        # "full": data-shaped coordinate; "single": singleton non-vertical dimensions
        x = _ascending(rng, other if coord == "full" else (1, 1), axis, n)
        if descending:
            # the direction differs in every column of the full coordinate
            flip = rng.random(x.shape) < 0.5 if coord == "full" else np.ones(x.shape, dtype=bool)
            flip = np.broadcast_to(np.take(flip, [0], axis=axis), x.shape)
            x = np.where(flip, np.flip(x, axis=axis), x)

    if rho_kind is None:
        rho = None
    elif rho_kind == "1d":
        rho = rng.random(nlev) + 0.5
    elif rho_kind == "single":
        shape = [1] * ndim
        shape[axis] = nlev
        rho = (rng.random(nlev) + 0.5).reshape(shape)
    else:
        rho = rng.random(data_shape) + 0.5
    return data, x, rho


EQUIVALENCE_CASES = [
    (vertical_dim, coord, nlev, interfaces, rho_kind, descending)
    for vertical_dim in (0, 1, -1)
    for coord in ("1d", "full", "single")
    for nlev in (2, 5)
    for interfaces in (False, True)
    for rho_kind in (None, "1d", "single", "full")
    for descending in (False, True)
]


@pytest.mark.parametrize("vertical_dim,coord,nlev,interfaces,rho_kind,descending", EQUIVALENCE_CASES)
def test_height_equals_reference(vertical_dim, coord, nlev, interfaces, rho_kind, descending):
    data, x, rho = _random_case(17, vertical_dim, coord, nlev, interfaces, rho_kind, descending)
    expected = _reference_integral(data, x, rho, vertical_dim)
    res = vertical_array.vertical_integral_height(data, x, rho=rho, vertical_dim=vertical_dim)
    assert res.shape == expected.shape
    assert res.dtype == expected.dtype
    np.testing.assert_allclose(res, expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize(
    "vertical_dim,coord,nlev,interfaces,descending",
    [c[:4] + c[5:] for c in EQUIVALENCE_CASES if c[4] is None],
)
def test_pressure_equals_reference(vertical_dim, coord, nlev, interfaces, descending):
    data, x, _ = _random_case(23, vertical_dim, coord, nlev, interfaces, None, descending)
    expected = _reference_integral(data, x, None, vertical_dim, gravity=True)
    res = vertical_array.vertical_integral_pressure(data, x, vertical_dim=vertical_dim)
    assert res.shape == expected.shape
    assert res.dtype == expected.dtype
    np.testing.assert_allclose(res, expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize("vertical_dim", [0, -1])
def test_equals_reference_1d_data(vertical_dim):
    # a single column
    rng = np.random.default_rng(1)
    data = rng.random(6) + 0.5
    for x in (np.sort(rng.random(6)) * 1e4, np.sort(rng.random(7)) * 1e4):
        res = vertical_array.vertical_integral_pressure(data, x, vertical_dim=vertical_dim)
        expected = _reference_integral(data, x, None, vertical_dim, gravity=True)
        assert np.shape(res) == ()
        np.testing.assert_allclose(res, expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize("data_dtype", ["float32", "float64", "int32", "uint16"])
@pytest.mark.parametrize("coord_dtype", ["float32", "float64", "int16", "int64", "uint16", "uint32"])
@pytest.mark.parametrize("interfaces", [False, True])
@pytest.mark.parametrize("coord", ["1d", "full"])
@pytest.mark.parametrize("vertical_dim", [0, 1])
def test_output_dtype_unchanged(data_dtype, coord_dtype, interfaces, coord, vertical_dim):
    # integer (also unsigned) and bool data and coords are converted to float64 and
    # the output dtype follows the promotion rules of the product of the data and
    # the weights
    nlev = 4
    rng = np.random.default_rng(2)
    shape = (nlev, 3) if vertical_dim == 0 else (3, nlev)
    data = (rng.random(shape) * 10).astype(data_dtype)
    n = nlev + 1 if interfaces else nlev
    x = (np.arange(n) * 100 + 100).astype(coord_dtype)
    if coord == "full":
        xshape = (n, 3) if vertical_dim == 0 else (3, n)
        x = np.broadcast_to(np.moveaxis(x.reshape((n, 1)), 0, vertical_dim), xshape).copy()

    expected = _reference_integral(data, x, None, vertical_dim)
    res = vertical_array.vertical_integral_height(data, x, vertical_dim=vertical_dim)
    assert res.dtype == expected.dtype
    np.testing.assert_allclose(res, expected, rtol=1e-5)


@pytest.mark.parametrize("data_dtype", ["int32", "uint16"])
@pytest.mark.parametrize("coord_dtype", ["uint16", "int16", "uint32"])
@pytest.mark.parametrize("interfaces", [False, True])
@pytest.mark.parametrize("descending", [False, True])
def test_integer_inputs_in_float64(data_dtype, coord_dtype, interfaces, descending):
    # integer data and coordinates are integrated in float64: the interface
    # differences used to be computed in the raw coordinate dtype, which truncated
    # signed ints and wrapped around unsigned ones (e.g. 100 - 2100 above)
    nlev = 4
    data = np.broadcast_to(np.array([4, 3, 2, 1]).astype(data_dtype)[:, None], (nlev, 3)).copy()
    n = nlev + 1 if interfaces else nlev
    x = (np.arange(n) * 1000 + 100).astype(coord_dtype)
    if descending:
        x = x[::-1].copy()

    res = vertical_array.vertical_integral_height(data, x)

    assert res.shape == (3,)
    assert res.dtype == np.float64
    # interfaces: (4 + 3 + 2 + 1) * 1000; levels: 4 * 500 + 3 * 1000 + 2 * 1000 + 1 * 500
    expected = 10000.0 if interfaces else 7500.0
    np.testing.assert_allclose(res, np.full(3, expected), rtol=1e-12, atol=0)


def test_out_of_range_vertical_dim():
    data = np.ones((3, 2))
    for vertical_dim in (2, -3):
        with pytest.raises(ValueError):
            vertical_array.vertical_integral_pressure(data, P, vertical_dim=vertical_dim)
        with pytest.raises(ValueError):
            vertical_array.vertical_integral_height(data, Z, vertical_dim=vertical_dim)


def test_data_not_modified():
    data = np.arange(12.0).reshape(3, 4) + 1
    x = np.array([[1.0], [2.0], [4.0]])
    rho = np.full((3, 4), 2.0)
    data0, x0, rho0 = data.copy(), x.copy(), rho.copy()
    vertical_array.vertical_integral_height(data, x, rho=rho)
    vertical_array.vertical_integral_pressure(data, x)
    np.testing.assert_array_equal(data, data0)
    np.testing.assert_array_equal(x, x0)
    np.testing.assert_array_equal(rho, rho0)


# ----------------------------------------------------------------------------
# numerical robustness
# ----------------------------------------------------------------------------


@pytest.mark.parametrize("dtype", ["float32", "float64"])
@pytest.mark.parametrize("func", ["pressure", "height"])
def test_large_offset_coordinate_same_for_all_representations(func, dtype):
    # the weights come from coordinate differences, not from layer midpoints that are
    # rounded in float32: w = [4, 8, 4], I = 1 * 4 + 1 * 8 + 10 * 4 = 52
    data = np.array([[1.0, 1.0], [1.0, 1.0], [10.0, 10.0]], dtype=dtype)
    x = np.array([1e8, 1e8 + 8, 1e8 + 16], dtype=dtype)
    expected = np.full(2, 52.0 / G if func == "pressure" else 52.0)
    rtol = 1e-6 if dtype == "float32" else 1e-12

    fn = getattr(vertical_array, f"vertical_integral_{func}")
    for coord in (x, x.reshape(3, 1), np.broadcast_to(x[:, None], (3, 2)).copy()):
        res = fn(data, coord)
        assert res.dtype == data.dtype
        np.testing.assert_allclose(res, expected, rtol=rtol)

    # the vertical axis at the end
    for coord in (x, x.reshape(1, 3), np.broadcast_to(x[None, :], (2, 3)).copy()):
        res = fn(data.T.copy(), coord, vertical_dim=-1)
        np.testing.assert_allclose(res, expected, rtol=rtol)


def test_rho_applied_before_the_weights():
    # (data * rho) * w stays representable in float32, data * (rho * w) underflows
    data = np.full((3, 2), 1e30, dtype="float32")
    rho = np.full(3, 1e-30, dtype="float32")
    h = np.array([0.0, 1e-20, 2e-20], dtype="float32")
    expected = np.full(2, 2e-20)

    rho_full = np.broadcast_to(rho[:, None], (3, 2)).copy()
    h_full = np.broadcast_to(h[:, None], (3, 2)).copy()
    for coord in (h, h_full):
        for r in (rho, rho.reshape(3, 1), rho_full):
            res = vertical_array.vertical_integral_height(data, coord, rho=r)
            assert res.dtype == np.float32
            np.testing.assert_allclose(res, expected, rtol=1e-5)

    # interfaces
    h_intf = np.array([0.0, 1e-20, 2e-20, 3e-20], dtype="float32")
    res = vertical_array.vertical_integral_height(data, h_intf, rho=rho)
    np.testing.assert_allclose(res, np.full(2, 3e-20), rtol=1e-5)


@pytest.mark.parametrize("func", ["pressure", "height"])
@pytest.mark.parametrize("vertical_dim", [0, -1])
def test_no_overflow_when_result_is_representable(func, vertical_dim):
    # the factor 0.5 of the trapezoidal weights is applied before the products and sums:
    # the result is 2e38 but the sum with the unhalved weights [0.5, 1, 0.5] is 4e38, which
    # overflows float32
    data = np.full((3, 2), 2e38, dtype="float32")
    h = np.array([0.0, 0.5, 1.0], dtype="float32")
    expected = np.full(2, 2e38 / G if func == "pressure" else 2e38)
    fn = getattr(vertical_array, f"vertical_integral_{func}")

    if vertical_dim == -1:
        data = data.T.copy()
        coords = (h, h.reshape(1, 3), np.broadcast_to(h[None, :], data.shape).copy())
    else:
        coords = (h, h.reshape(3, 1), np.broadcast_to(h[:, None], data.shape).copy())

    results = []
    for coord in coords:
        res = fn(data, coord, vertical_dim=vertical_dim)
        assert res.dtype == np.float32
        assert np.all(np.isfinite(res))
        np.testing.assert_allclose(res, expected, rtol=1e-6)
        results.append(res)
    for res in results[1:]:
        np.testing.assert_array_equal(res, results[0])
