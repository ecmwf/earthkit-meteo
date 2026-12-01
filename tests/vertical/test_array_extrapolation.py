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

from earthkit.meteo.vertical.array import (
    extrapolate_geopotential_to_pressure_levels_below_surface,
    extrapolate_temperature_to_pressure_levels_below_surface,
)

# The surface points cover the regimes of the temperature lapse rate:
#   - h < 2000 m: standard lapse rate
#   - 2000 m <= h <= 2500 m: blended T0', capped at 298 K
#   - h > 2500 m: T0' = T0 (below 298 K)
#   - h > 2500 m: T0' capped at 298 K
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

FUNCS = [
    (extrapolate_temperature_to_pressure_levels_below_surface, REF_T),
    (extrapolate_geopotential_to_pressure_levels_below_surface, REF_Z),
]


def test_array_extrapolate_temperature_to_pressure_levels_below_surface():
    res = extrapolate_temperature_to_pressure_levels_below_surface(T_SFC, H_SFC, P_SFC, TARGET_P)

    assert res.shape == (2, 4)
    np.testing.assert_allclose(res, REF_T, rtol=1e-10)


def test_array_extrapolate_geopotential_to_pressure_levels_below_surface():
    res = extrapolate_geopotential_to_pressure_levels_below_surface(T_SFC, H_SFC, P_SFC, TARGET_P)

    assert res.shape == (2, 4)
    np.testing.assert_allclose(res, REF_Z, rtol=1e-10)


@pytest.mark.parametrize("func,ref", FUNCS)
@pytest.mark.parametrize("target", [list(TARGET_P), TARGET_P, TARGET_P.tolist()])
def test_array_extrapolate_below_surface_list_1d_targets_0d_surface(func, ref, target):
    # 0D surface: the output is just the level axis
    for i in range(4):
        res = func(T_SFC[i], H_SFC[i], P_SFC[i], target)
        assert res.shape == (2,)
        np.testing.assert_allclose(res, ref[:, i], rtol=1e-10)


@pytest.mark.parametrize("func,ref", FUNCS)
def test_array_extrapolate_below_surface_scalar_target(func, ref):
    # no axis is added for a scalar target
    res = func(T_SFC, H_SFC, P_SFC, TARGET_P[0])
    assert res.shape == (4,)
    np.testing.assert_allclose(res, ref[0], rtol=1e-10)

    res = func(T_SFC.reshape(2, 2), H_SFC.reshape(2, 2), P_SFC.reshape(2, 2), TARGET_P[1])
    assert res.shape == (2, 2)
    np.testing.assert_allclose(res, ref[1].reshape(2, 2), rtol=1e-10)

    res = func(T_SFC[1], H_SFC[1], P_SFC[1], TARGET_P[1])
    assert np.ndim(res) == 0
    np.testing.assert_allclose(res, ref[1, 1], rtol=1e-10)

    # vertical_dim is ignored for a scalar target
    res = func(T_SFC[1], H_SFC[1], P_SFC[1], TARGET_P[1], vertical_dim=5)
    np.testing.assert_allclose(res, ref[1, 1], rtol=1e-10)


@pytest.mark.parametrize("func,ref", FUNCS)
@pytest.mark.parametrize("target", [list(TARGET_P), TARGET_P])
def test_array_extrapolate_below_surface_vertical_dim_1d_surface(func, ref, target):
    args = (T_SFC, H_SFC, P_SFC, target)

    default = func(*args)
    assert default.shape == (2, 4)
    np.testing.assert_allclose(default, ref, rtol=1e-10)

    for vertical_dim in (0, -2):
        res = func(*args, vertical_dim=vertical_dim)
        assert res.shape == (2, 4)
        np.testing.assert_allclose(res, ref, rtol=1e-10)

    for vertical_dim in (1, -1):
        res = func(*args, vertical_dim=vertical_dim)
        assert res.shape == (4, 2)
        np.testing.assert_allclose(res, ref.T, rtol=1e-10)


@pytest.mark.parametrize("func,ref", FUNCS)
@pytest.mark.parametrize("target", [list(TARGET_P), TARGET_P])
def test_array_extrapolate_below_surface_vertical_dim_2d_surface(func, ref, target):
    args = (T_SFC.reshape(2, 2), H_SFC.reshape(2, 2), P_SFC.reshape(2, 2), target)

    default = func(*args)
    assert default.shape == (2, 2, 2)
    np.testing.assert_allclose(default, ref.reshape(2, 2, 2), rtol=1e-10)

    for vertical_dim in (0, 1, 2, -1, -2, -3):
        res = func(*args, vertical_dim=vertical_dim)
        np.testing.assert_allclose(res, np.moveaxis(default, 0, vertical_dim), rtol=1e-10)

    # the level axis really is where it is asked for
    res = func(*args, vertical_dim=1)
    np.testing.assert_allclose(res[:, 0, :], ref.reshape(2, 2, 2)[0], rtol=1e-10)
    res = func(*args, vertical_dim=-1)
    assert res.shape == (2, 2, 2)
    np.testing.assert_allclose(res[..., 1], ref.reshape(2, 2, 2)[1], rtol=1e-10)


@pytest.mark.parametrize("func,ref", FUNCS)
def test_array_extrapolate_below_surface_vertical_dim_non_square(func, ref):
    # (3, 4) surface, 2 levels: distinguishes every axis
    t = np.tile(T_SFC, (3, 1))
    h = np.tile(H_SFC, (3, 1))
    p = np.tile(P_SFC, (3, 1))

    for vertical_dim, shape in [(0, (2, 3, 4)), (1, (3, 2, 4)), (2, (3, 4, 2)), (-1, (3, 4, 2))]:
        res = func(t, h, p, TARGET_P, vertical_dim=vertical_dim)
        assert res.shape == shape
        expected = np.moveaxis(np.broadcast_to(ref[:, None, :], (2, 3, 4)), 0, vertical_dim)
        np.testing.assert_allclose(res, expected, rtol=1e-10)


@pytest.mark.parametrize("func,ref", FUNCS)
@pytest.mark.parametrize(
    "ndim,vertical_dim",
    [(0, 1), (0, -2), (1, 2), (1, -3), (2, 3), (2, -4)],
)
def test_array_extrapolate_below_surface_vertical_dim_out_of_range(func, ref, ndim, vertical_dim):
    shapes = {0: (), 1: (4,), 2: (2, 2)}
    t, h, p = (np.reshape(x[: int(np.prod(shapes[ndim]))], shapes[ndim]) for x in (T_SFC, H_SFC, P_SFC))
    assert t.ndim == ndim

    with pytest.raises(ValueError, match="vertical_dim"):
        func(t, h, p, TARGET_P, vertical_dim=vertical_dim)

    with pytest.raises(ValueError, match="vertical_dim"):
        func(t, h, p, list(TARGET_P), vertical_dim=vertical_dim)


@pytest.mark.parametrize("func,ref", FUNCS)
def test_array_extrapolate_below_surface_nd_target(func, ref):
    # an ND target is broadcast against the surface fields; vertical_dim is ignored
    target = TARGET_P.reshape(2, 1)
    res = func(T_SFC, H_SFC, P_SFC, target)
    assert res.shape == (2, 4)
    np.testing.assert_allclose(res, ref, rtol=1e-10)

    res = func(T_SFC, H_SFC, P_SFC, target, vertical_dim=1)
    assert res.shape == (2, 4)
    np.testing.assert_allclose(res, ref, rtol=1e-10)

    res = func(T_SFC, H_SFC, P_SFC, target, vertical_dim=10)
    np.testing.assert_allclose(res, ref, rtol=1e-10)

    # a target of the same shape as the surface fields is used pointwise
    target = np.array([85000.0, 105000.0, 85000.0, 105000.0]).reshape(2, 2)
    res = func(T_SFC.reshape(2, 2), H_SFC.reshape(2, 2), P_SFC.reshape(2, 2), target, vertical_dim=1)
    assert res.shape == (2, 2)
    np.testing.assert_allclose(res, np.array([[ref[0, 0], ref[1, 1]], [ref[0, 2], ref[1, 3]]]), rtol=1e-10)
