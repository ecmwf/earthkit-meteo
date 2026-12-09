# (C) Copyright 2021 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

from importlib import import_module

import numpy as np
import pytest
from earthkit.utils.array.namespace import _NUMPY_NAMESPACE
from earthkit.utils.array.testing import NAMESPACE_DEVICES

import earthkit.meteo.vertical.array as vertical
from earthkit.meteo.utils.testing import Tolerance

np.set_printoptions(formatter={"float_kind": "{:.10f}".format})

NUMPY = [x for x in NAMESPACE_DEVICES if x[0]._earthkit_array_namespace_name == "numpy"]


# The type of the input data per level is encoded in the test name as three letters with:
#   s: scalar
#   a: array
#
# So, e.g. "s_a_s" means the following input data on a level:
#  - data is scalar
#  - coord is array
#  - target_coord is scalar


def _get_data_1():
    import os
    import sys

    here = os.path.dirname(__file__)
    sys.path.insert(0, here)

    from _monotonic_cases import cases

    return cases


DATA = _get_data_1()


def _get_data_2(name):
    import os
    import sys

    here = os.path.dirname(__file__)
    sys.path.insert(0, here)

    return import_module(name)


DATA_HYBRID_CORE = _get_data_2("_hybrid_core_data")
DATA_HYBRID_H = _get_data_2("_hybrid_height_data")
DATA_PL = _get_data_2("_pl_data")


def _check_array_interpolate_monotonic(data, coord, target_coord, mode, expected_data, xp, device):
    """Test to_pressure with scalar value, scalar pres, scalar target."""
    data = xp.asarray(data, device=device)
    coord = xp.asarray(coord, device=device)
    target_coord = xp.asarray(target_coord, device=device)
    expected_data = xp.asarray(expected_data, device=device)

    r = vertical.interpolate_monotonic(data, coord, target_coord, mode)
    assert xp.allclose(r, expected_data, equal_nan=True)


# @pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize("xp, device", NUMPY)
@pytest.mark.parametrize(
    "data,coord,target_coord,mode,expected_data",
    DATA["pressure_s_s_s"],
)
def test_array_interpolate_monotonic_s_s_s_1(data, coord, target_coord, mode, expected_data, xp, device):
    """Test with scalar data, scalar coord, scalar target_coord."""
    _check_array_interpolate_monotonic(data, coord, target_coord, mode, expected_data, xp, device)


@pytest.mark.parametrize("xp, device", NUMPY)
@pytest.mark.parametrize(
    "data,coord,target_coord,mode,expected_data",
    DATA["height_s_s_s"],
)
def test_array_interpolate_monotonic_s_s_s_2(data, coord, target_coord, mode, expected_data, xp, device):
    """Test with scalar data, scalar coord, scalar target_coord."""
    _check_array_interpolate_monotonic(data, coord, target_coord, mode, expected_data, xp, device)


@pytest.mark.parametrize("xp, device", NUMPY)
@pytest.mark.parametrize(
    "data,coord,target_coord,mode,expected_data",
    DATA["pressure_a_a_s"],
)
def test_array_interpolate_monotonic_a_a_s(data, coord, target_coord, mode, expected_data, xp, device):
    """Test with array data, array coord, scalar target_coord."""
    _check_array_interpolate_monotonic(data, coord, target_coord, mode, expected_data, xp, device)


@pytest.mark.parametrize("xp, device", NUMPY)
@pytest.mark.parametrize(
    "data,coord,target_coord,mode,expected_data",
    DATA["pressure_a_s_s"],
)
def test_array_interpolate_monotonic_a_s_s(data, coord, target_coord, mode, expected_data, xp, device):
    """Test with array data, scalar coord, scalar target_coord."""
    _check_array_interpolate_monotonic(data, coord, target_coord, mode, expected_data, xp, device)


@pytest.mark.parametrize("xp, device", NUMPY)
@pytest.mark.parametrize(
    "data,coord,target_coord,mode,expected_data",
    DATA["pressure_a_s_a"],
)
def test_array_interpolate_monotonic_a_s_a(data, coord, target_coord, mode, expected_data, xp, device):
    """Test with array data, scalar coord, array target_coord."""
    _check_array_interpolate_monotonic(data, coord, target_coord, mode, expected_data, xp, device)


@pytest.mark.parametrize("xp, device", NUMPY)
@pytest.mark.parametrize(
    "data,coord,target_coord,mode,expected_data",
    DATA["pressure_a_a_a"],
)
def test_array_interpolate_monotonic_a_a_a_1(data, coord, target_coord, mode, expected_data, xp, device):
    """Test with array data, array coord, array target_coord."""
    _check_array_interpolate_monotonic(data, coord, target_coord, mode, expected_data, xp, device)


@pytest.mark.parametrize("xp, device", NUMPY)
@pytest.mark.parametrize(
    "data,coord,target_coord,mode,expected_data",
    DATA["height_a_a_a"],
)
def test_array_interpolate_monotonic_a_a_a_2(data, coord, target_coord, mode, expected_data, xp, device):
    """Test with array data, array coord, array target_coord."""
    _check_array_interpolate_monotonic(data, coord, target_coord, mode, expected_data, xp, device)


@pytest.mark.parametrize("xp, device", NUMPY)
@pytest.mark.parametrize(
    "value,pres,target,mode",
    [
        (
            [100.0, 200.0],
            [1000.0, 900.0],
            [[1000.0, 900.0, 1000.0], [800.0, 700.0, 600.0]],
            "linear",
        ),
    ],
)
def test_array_interpolate_monotonic_s_s_a(value, pres, target, mode, xp, device):
    value = xp.asarray(value, device=device)
    pres = xp.asarray(pres, device=device)
    target = xp.asarray(target, device=device)

    # s_s_a is not supported
    with pytest.raises(ValueError):
        vertical.interpolate_monotonic(value, pres, target, mode)


@pytest.mark.parametrize("xp, device", NUMPY)
@pytest.mark.parametrize(
    "value,pres,target,mode",
    [
        (
            [100.0, 200.0],
            [[1000.0, 900.0, 1000.0], [800.0, 700.0, 600.0]],
            [1000.0, 900.0],
            "linear",
        ),
    ],
)
def test_array_interpolate_monotonic_s_a_s(value, pres, target, mode, xp, device):
    value = xp.asarray(value, device=device)
    pres = xp.asarray(pres, device=device)
    target = xp.asarray(target, device=device)

    # s_a_s is not supported
    with pytest.raises(ValueError):
        vertical.interpolate_monotonic(value, pres, target, mode)


@pytest.mark.parametrize("xp, device", NUMPY)
@pytest.mark.parametrize(
    "value,pres,target,mode",
    [
        (
            [100.0, 200.0],
            [[1000.0, 900.0, 1000.0], [800.0, 700.0, 600.0]],
            [[1000.0, 900.0, 1000.0], [800.0, 700.0, 600.0], [700.0, 600.0, 500.0]],
            "linear",
        ),
    ],
)
def test_array_interpolate_monotonic_s_a_a(value, pres, target, mode, xp, device):
    value = xp.asarray(value, device=device)
    pres = xp.asarray(pres, device=device)
    target = xp.asarray(target, device=device)

    # s_a_a is not supported
    with pytest.raises(ValueError):
        vertical.interpolate_monotonic(value, pres, target, mode)


@pytest.mark.parametrize("xp, device", NUMPY)
@pytest.mark.parametrize(
    "data,coord,target_coord,mode,expected_data",
    [
        (
            [1012.0, 1000.0, 990.0],
            [1012.0, 1000.0, 990.0],
            [1101.0, 1100.0, 1022.0, 1012.0, 1009.0, 995.0, 990.0, 987.0],
            "linear",
            [np.nan, 1100.0, 1022.0, 1012.0, 1009.0, 995.0, 990.0, np.nan],
        ),
    ],
)
def test_array_interpolate_monotonic_to_pressure_s_s_s_aux(data, coord, target_coord, mode, expected_data, xp, device):
    """Test interpolation with auxiliary min/max level data."""
    data = xp.asarray(data, device=device)
    coord = xp.asarray(coord, device=device)
    target_coord = xp.asarray(target_coord, device=device)
    expected_data = xp.asarray(expected_data, device=device)

    # prescribe aux level at the bottom (max pressure in input is 1012 hPa)
    r = vertical.interpolate_monotonic(
        data=data,
        coords=coord,
        target_coords=target_coord,
        interpolation=mode,
        aux_max_level_data=1100,
        aux_max_level_coord=1100,
    )
    assert xp.allclose(r, expected_data, equal_nan=True)


@pytest.mark.parametrize("xp, device", NUMPY)
@pytest.mark.parametrize(
    "data,coord,target_coord,mode,expected_data",
    [
        (
            [10.0, 20.0, 100],
            [10.0, 20.0, 100],
            [-1.0, 0.0, 4.0, 10.0, 50.0, 100.0, 150.0],
            "linear",
            [np.nan, 0.0, 4.0, 10.0, 50.0, 100.0, np.nan],
        ),
    ],
)
def test_array_interpolate_monotonic_to_height_s_s_s_aux(data, coord, target_coord, mode, expected_data, xp, device):
    """Test interpolation with auxiliary min/max level data."""
    data = xp.asarray(data, device=device)
    coord = xp.asarray(coord, device=device)
    target_coord = xp.asarray(target_coord, device=device)
    expected_data = xp.asarray(expected_data, device=device)

    # prescribe aux level at the bottom (min height in input is 10.0 m)
    r = vertical.interpolate_monotonic(
        data=data,
        coords=coord,
        target_coords=target_coord,
        interpolation=mode,
        aux_min_level_data=0.0,
        aux_min_level_coord=0.0,
    )
    assert xp.allclose(r, expected_data, equal_nan=True)


@pytest.mark.parametrize("xp, device", NUMPY)
@pytest.mark.parametrize(
    "data,coord,target_coord,aux_data,aux_coord,mode,expected_data",
    [
        (
            [[200.0, 210.0, 220.0], [100, 110, 120], [0, 10.0, 20.0]],
            [[10.0, 20.0, 100.0], [110.0, 120.0, 200.0], [210.0, 220.0, 300.0]],
            [
                [-100.0, 2.0, 10.0],
                [-100.0, 30.0, 10.0],
                [10.0, 20.0, 100.0],
                [20.0, 30.0, 110.0],
                [120.0, 130.0, 210.0],
                [50.0, 130.0, 150.0],
                [220.0, 130.0, 320.0],
                [220.0, 230.0, 320.0],
            ],
            [300.0, 310.0, 320.0],
            [0.0, 0.0, 0.0],
            "linear",
            [
                [np.nan, 300.0, 310.0],
                [np.nan, 200.0, 310.0],
                [200.0, 210.0, 220.0],
                [190.0, 200.0, 210.0],
                [90.0, 100.0, 110.0],
                [160.0, 100.0, 170.0],
                [np.nan, 100.0, np.nan],
                [np.nan, np.nan, np.nan],
            ],
        ),
    ],
)
def test_array_interpolate_monotonic_to_height_a_a_a_aux(
    data, coord, target_coord, aux_data, aux_coord, mode, expected_data, xp, device
):
    """Test interpolation with auxiliary min/max level data."""
    data = xp.asarray(data, device=device)
    coord = xp.asarray(coord, device=device)
    target_coord = xp.asarray(target_coord, device=device)
    expected_data = xp.asarray(expected_data, device=device)

    # prescribe aux level at the bottom
    r = vertical.interpolate_monotonic(
        data=data,
        coords=coord,
        target_coords=target_coord,
        interpolation=mode,
        aux_min_level_data=aux_data,
        aux_min_level_coord=aux_coord,
    )
    assert xp.allclose(r, expected_data, equal_nan=True)


@pytest.mark.parametrize("xp, device", [(_NUMPY_NAMESPACE, "cpu")])
@pytest.mark.parametrize(
    "_kwargs,expected_values",
    [
        (
            {"target_p": [85000.0, 50000.0], "interpolation": "linear"},
            [[263.50982741, 287.70299692], [238.00383748, 259.50822691]],
        ),
        (
            {"target_p": [85000.0, 50000.0, 95100.0], "interpolation": "linear"},
            [
                [263.50982741, 287.70299692],
                [238.00383748, 259.50822691],
                [np.nan, 292.08454145],
            ],
        ),
        (
            {
                "target_p": [85000.0, 50000.0, 95100.0],
                "aux_bottom_p": [95178.337944, 102659.81019512],
                "aux_bottom_data": [270.0, 293.0],
                "interpolation": "linear",
            },
            [
                [263.50982741, 287.70299692],
                [238.00383748, 259.50822691],
                [269.21926951, 292.08454145],
            ],
        ),
        (
            {
                "target_p": [95100.0],
                "interpolation": "linear",
            },
            [np.nan, 292.08454145],
        ),
        (
            {
                "target_p": [95100.0],
                "aux_bottom_p": [95178.337944, 102659.81019512],
                "aux_bottom_data": [270.0, 293.0],
                "interpolation": "linear",
            },
            [269.21926951, 292.08454145],
        ),
    ],
)
@pytest.mark.parametrize("part", [None, slice(-50, None)])
def test_array_interpolate_hybrid_to_pressure_levels(_kwargs, expected_values, part, xp, device):
    r_ref = expected_values

    A, B = vertical.hybrid_level_parameters(137, model="ifs")
    A = A.tolist()
    B = B.tolist()

    sp = DATA_HYBRID_H.p_surf
    t = DATA_HYBRID_H.t

    t, r_ref, sp, A, B = (xp.asarray(x, device=device) for x in [t, r_ref, sp, A, B])

    if part:
        t = t[part]

    _kwargs = dict(_kwargs)
    target_p = _kwargs.pop("target_p")

    r = vertical.interpolate_hybrid_to_pressure_levels(
        t,  # data to interpolate
        target_p,
        sp,
        A,
        B,
        **_kwargs,
    )

    # print(repr(r))

    tolerance = Tolerance({64: (1e-8, 1e-6), 32: (10, 1e-6)})
    atol, rtol = tolerance.get(dtype=t.dtype)
    assert xp.allclose(r, r_ref, atol=atol, rtol=rtol, equal_nan=True), f"max abs diff={xp.max(xp.abs(r - r_ref))}"


@pytest.mark.parametrize("xp, device", [(_NUMPY_NAMESPACE, "cpu")])
@pytest.mark.parametrize(
    "_kwargs,expected_values",
    [
        (
            {
                "target_h": [1000.0, 5000.0],
                "h_type": "geometric",
                "h_reference": "ground",
                "interpolation": "linear",
            },
            [[262.3693894784, 291.4452034379], [236.7746100208, 265.4952859218]],
        ),
        (
            {
                "target_h": [1000.0, 5000.0],
                "h_type": "geometric",
                "h_reference": "sea",
                "interpolation": "linear",
            },
            [[265.8344752939, 291.0419484632], [239.8099274052, 264.9629089069]],
        ),
        (
            {
                "target_h": [1000.0, 5000.0],
                "h_type": "geopotential",
                "h_reference": "ground",
                "interpolation": "linear",
            },
            [[262.3657943604, 291.4447171210], [236.7517288039, 265.4713984425]],
        ),
        (
            {
                "target_h": [1000.0, 5000.0],
                "h_type": "geopotential",
                "h_reference": "sea",
                "interpolation": "linear",
            },
            [[265.8333668681, 291.0411459042], [239.7860545644, 264.9382000331]],
        ),
        (
            {
                "target_h": [1000.0, 5000.0, 5.0],
                "h_type": "geometric",
                "h_reference": "ground",
                "interpolation": "linear",
            },
            [
                [262.3693894784, 291.4452034379],
                [236.7746100208, 265.4952859218],
                [np.nan, np.nan],
            ],
        ),
        (
            {
                "target_h": [1000.0, 5000.0, 5.0],
                "h_type": "geometric",
                "h_reference": "ground",
                "aux_bottom_h": 0.0,
                "aux_bottom_data": [280.0, 300.0],
                "interpolation": "linear",
            },
            [
                [262.3693894784, 291.4452034379],
                [236.7746100208, 265.4952859218],
                [274.0481585682, 296.5000734836],
            ],
        ),
        (
            {
                "target_h": [5.0],
                "h_type": "geometric",
                "h_reference": "ground",
                "interpolation": "linear",
            },
            [np.nan, np.nan],
        ),
        (
            {
                "target_h": [5.0],
                "h_type": "geometric",
                "h_reference": "ground",
                "aux_bottom_h": 0.0,
                "aux_bottom_data": [280.0, 300.0],
                "interpolation": "linear",
            },
            [274.0481585682, 296.5000734836],
        ),
    ],
)
@pytest.mark.parametrize("part", [None, slice(-50, None)])
def test_array_interpolate_hybrid_to_height_levels(_kwargs, expected_values, part, xp, device):
    r_ref = expected_values

    A, B = vertical.hybrid_level_parameters(137, model="ifs")
    A = A.tolist()
    B = B.tolist()

    sp = DATA_HYBRID_H.p_surf
    t = DATA_HYBRID_H.t
    q = DATA_HYBRID_H.q
    zs = DATA_HYBRID_H.z_surf

    r_ref, t, q, zs, sp, A, B = (xp.asarray(x, device=device) for x in [r_ref, t, q, zs, sp, A, B])

    if part:
        t = t[part]
        q = q[part]

    _kwargs = dict(_kwargs)
    target_h = _kwargs.pop("target_h")

    r = vertical.interpolate_hybrid_to_height_levels(
        t,  # data to interpolate
        target_h,
        t,
        q,
        zs,
        sp,
        A,
        B,
        **_kwargs,
    )

    # print(repr(r))

    tolerance = Tolerance({64: (1e-8, 1e-6), 32: (10, 1e-6)})
    atol, rtol = tolerance.get(dtype=t.dtype)
    assert xp.allclose(r, r_ref, atol=atol, rtol=rtol, equal_nan=True), f"max abs diff={xp.max(xp.abs(r - r_ref))}"


@pytest.mark.parametrize("xp, device", [(_NUMPY_NAMESPACE, "cpu")])
@pytest.mark.parametrize(
    "_kwargs,expected_values",
    [
        (
            {
                "target_h": [1000.0, 5000.0],
                "h_type": "geometric",
                "h_reference": "ground",
                "interpolation": "linear",
            },
            [[294.20429573, 299.22387254], [271.02124509, 272.90306903]],
        ),
        (
            {
                "target_h": [1000.0, 5000.0],
                "h_type": "geometric",
                "h_reference": "sea",
                "interpolation": "linear",
            },
            [[298.4516800756, 298.9948524649], [274.0326115423, 272.7133842002]],
        ),
        (
            {
                "target_h": [1000.0, 5000.0],
                "h_type": "geopotential",
                "h_reference": "ground",
                "interpolation": "linear",
            },
            [[294.2022875759, 299.2221015691], [270.9937963229, 272.8758976631]],
        ),
        (
            {
                "target_h": [1000.0, 5000.0],
                "h_type": "geopotential",
                "h_reference": "sea",
                "interpolation": "linear",
            },
            [[298.4498485083, 298.9930209085], [274.0092073632, 272.6859411558]],
        ),
        (
            {
                "target_h": [1000.0, 5000.0, 2.0],
                "h_type": "geometric",
                "h_reference": "ground",
                "interpolation": "linear",
            },
            [
                [
                    294.20429573,
                    299.22387254,
                ],
                [271.02124509, 272.90306903],
                [302.0918370407, np.nan],
            ],
        ),
        (
            {
                "target_h": [1000.0, 5000.0, 2.0],
                "h_type": "geometric",
                "h_reference": "ground",
                "interpolation": "linear",
                "aux_bottom_h": 0.0,
                "aux_bottom_data": [304.0, 306.0],
            },
            [
                [
                    294.20429573,
                    299.22387254,
                ],
                [271.02124509, 272.90306903],
                [302.0918370407, 305.9996224989],
            ],
        ),
        (
            {
                "target_h": [2.0],
                "h_type": "geometric",
                "h_reference": "ground",
                "interpolation": "linear",
            },
            [302.0918370407, np.nan],
        ),
        (
            {
                "target_h": [2.0],
                "h_type": "geometric",
                "h_reference": "ground",
                "interpolation": "linear",
                "aux_bottom_h": 0.0,
                "aux_bottom_data": [304.0, 306.0],
            },
            [302.0918370407, 305.9996224989],
        ),
    ],
)
def test_array_interpolate_pressure_to_height_levels(_kwargs, expected_values, xp, device):
    r_ref = expected_values

    t = DATA_PL.t  # temperature [K]
    z = DATA_PL.z  # geopotential [m2/s2]
    sp = DATA_PL.p_surf  # surface pressure [Pa]
    zs = DATA_PL.z_surf  # surface geopotential [m2/s2]

    t, z, r_ref, sp, zs = (xp.asarray(x, device=device) for x in [t, z, r_ref, sp, zs])

    _kwargs = dict(_kwargs)
    target_h = _kwargs.pop("target_h")

    r = vertical.interpolate_pressure_to_height_levels(
        t,  # data to interpolate
        target_h,
        z,
        zs,
        **_kwargs,
    )

    tolerance = Tolerance({64: (1e-8, 1e-6), 32: (10, 1e-6)})
    atol, rtol = tolerance.get(dtype=t.dtype)
    assert xp.allclose(r, r_ref, atol=atol, rtol=rtol, equal_nan=True), f"max abs diff={xp.max(xp.abs(r - r_ref))}"


# ---------------------------------------------------------------------------
# vertical_dim and broadcastable coords
# ---------------------------------------------------------------------------

_VD_NLEV = 4
_VD_SHAPE = (2, 3)  # non-vertical shape of the data
_VD_COORD_DESC = [1000.0, 800.0, 500.0, 300.0]


def _vd_data(xp, device):
    rng = np.random.default_rng(42)
    d = 200.0 + 100.0 * rng.random((_VD_NLEV,) + _VD_SHAPE)
    return xp.asarray(d, device=device)


def _vd_coord(kind, ascending, xp, device):
    """Vertical coordinate in the layout with the vertical axis first."""
    c = np.array(_VD_COORD_DESC)
    if ascending:
        c = c[::-1]
    if kind == "1d":
        pass
    elif kind == "broadcast":
        c = c.reshape((_VD_NLEV,) + (1,) * len(_VD_SHAPE))
    elif kind == "full":
        # slightly different levels in each column, still monotonic
        scale = 1.0 + 0.01 * np.arange(np.prod(_VD_SHAPE)).reshape(_VD_SHAPE)
        c = c.reshape((_VD_NLEV,) + (1,) * len(_VD_SHAPE)) * scale
    else:
        raise ValueError(kind)
    return xp.asarray(c, device=device)


def _vd_target(kind, xp, device):
    """Target coordinates in the layout with the vertical axis first."""
    t = np.array([900.0, 400.0, 1100.0, 1000.0, 300.0, 250.0])
    if kind == "scalar":
        t = np.float64(650.0)
    elif kind == "1d":
        pass
    elif kind == "nd":
        scale = 1.0 + 0.005 * np.arange(np.prod(_VD_SHAPE)).reshape(_VD_SHAPE)
        t = t.reshape((-1,) + (1,) * len(_VD_SHAPE)) * scale
    else:
        raise ValueError(kind)
    return xp.asarray(t, device=device)


def _vd_move(x, vertical_dim, xp):
    """Move the vertical axis from the first position to ``vertical_dim``."""
    if x.ndim > 1:
        return xp.moveaxis(x, 0, vertical_dim)
    return x


@pytest.mark.parametrize("xp, device", NUMPY)
@pytest.mark.parametrize("vertical_dim", [0, 1, -1])
@pytest.mark.parametrize("coord_kind", ["1d", "broadcast", "full"])
@pytest.mark.parametrize("target_kind", ["scalar", "1d", "nd"])
@pytest.mark.parametrize("ascending", [False, True])
@pytest.mark.parametrize("mode", ["linear", "log", "nearest"])
def test_array_interpolate_monotonic_vertical_dim(mode, ascending, target_kind, coord_kind, vertical_dim, xp, device):
    """The vertical axis of the result is at vertical_dim and the values do not depend on it."""
    data = _vd_data(xp, device)
    coord = _vd_coord(coord_kind, ascending, xp, device)
    target = _vd_target(target_kind, xp, device)

    # reference: vertical axis first and fully broadcast coords
    coord_full = xp.broadcast_to(
        coord.reshape((_VD_NLEV,) + (1,) * (data.ndim - 1)) if coord.ndim == 1 else coord, data.shape
    )
    ref = vertical.interpolate_monotonic(data, coord_full, target, mode)
    assert ref.shape[1:] == _VD_SHAPE

    # same input with the vertical axis moved to vertical_dim
    r = vertical.interpolate_monotonic(
        _vd_move(data, vertical_dim, xp),
        _vd_move(coord, vertical_dim, xp),
        _vd_move(target, vertical_dim, xp),
        mode,
        vertical_dim=vertical_dim,
    )

    expected = _vd_move(ref, vertical_dim, xp)
    assert r.shape == expected.shape
    assert r.dtype == expected.dtype
    assert xp.allclose(r, expected, equal_nan=True)

    # not all values are nan
    assert not xp.all(xp.isnan(r))


@pytest.mark.parametrize("xp, device", NUMPY)
@pytest.mark.parametrize("vertical_dim", [0, 1, -1])
@pytest.mark.parametrize("ascending", [False, True])
def test_array_interpolate_monotonic_vertical_dim_values(ascending, vertical_dim, xp, device):
    """Check the actual values against np.interp for 1D coords."""
    data = _vd_data(xp, device)
    coord = _vd_coord("1d", ascending, xp, device)
    target = xp.asarray([900.0, 400.0, 1100.0, 650.0], device=device)

    r = vertical.interpolate_monotonic(
        _vd_move(data, vertical_dim, xp),
        coord,
        target,
        "linear",
        vertical_dim=vertical_dim,
    )
    r = xp.moveaxis(r, vertical_dim, 0)
    assert r.shape == (4,) + _VD_SHAPE

    c = np.asarray(coord)
    d = np.asarray(data)
    t = np.asarray(target)
    if not ascending:
        c = c[::-1]
        d = d[::-1]
    expected = np.empty((4,) + _VD_SHAPE)
    for i, ti in enumerate(t):
        for j in np.ndindex(*_VD_SHAPE):
            expected[(i,) + j] = np.interp(ti, c, d[(slice(None),) + j], left=np.nan, right=np.nan)
    assert np.allclose(np.asarray(r), expected, equal_nan=True)


@pytest.mark.parametrize("xp, device", NUMPY)
@pytest.mark.parametrize("vertical_dim", [0, 1, -1])
@pytest.mark.parametrize("coord_kind", ["1d", "broadcast", "full"])
@pytest.mark.parametrize("target_kind", ["scalar", "1d", "nd"])
@pytest.mark.parametrize("aux_kind", ["bottom", "top", "both"])
def test_array_interpolate_monotonic_vertical_dim_aux(aux_kind, target_kind, coord_kind, vertical_dim, xp, device):
    """The aux levels work for any vertical_dim and coords form."""
    data = _vd_data(xp, device)
    coord = _vd_coord(coord_kind, False, xp, device)
    target = _vd_target(target_kind, xp, device)

    aux = {}
    if aux_kind in ("bottom", "both"):
        # below the lowest level in the coordinate (index 0 has the highest values)
        aux["aux_max_level_data"] = xp.asarray(np.full(_VD_SHAPE, 310.0), device=device)
        aux["aux_max_level_coord"] = xp.asarray(np.full(_VD_SHAPE, 1100.0), device=device)
    if aux_kind in ("top", "both"):
        aux["aux_min_level_data"] = xp.asarray(np.full(_VD_SHAPE, 190.0), device=device)
        aux["aux_min_level_coord"] = xp.asarray(np.full(_VD_SHAPE, 200.0), device=device)

    coord_full = xp.broadcast_to(
        coord.reshape((_VD_NLEV,) + (1,) * (data.ndim - 1)) if coord.ndim == 1 else coord, data.shape
    )
    ref = vertical.interpolate_monotonic(data, coord_full, target, "linear", **aux)

    r = vertical.interpolate_monotonic(
        _vd_move(data, vertical_dim, xp),
        _vd_move(coord, vertical_dim, xp),
        _vd_move(target, vertical_dim, xp),
        "linear",
        vertical_dim=vertical_dim,
        **aux,
    )

    expected = _vd_move(ref, vertical_dim, xp)
    assert r.shape == expected.shape
    assert xp.allclose(r, expected, equal_nan=True)

    # the aux levels must make a difference: nan values are only expected when the
    # target is outside the aux range
    no_aux = vertical.interpolate_monotonic(data, coord_full, target, "linear")
    if target_kind != "scalar":
        assert int(xp.sum(xp.isnan(ref))) < int(xp.sum(xp.isnan(no_aux)))


@pytest.mark.parametrize("xp, device", NUMPY)
def test_array_interpolate_monotonic_broadcast_coord_leading_axes_missing(xp, device):
    """With vertical_dim=-1 coord can lack leading axes of data, as numpy would broadcast it."""
    data = _vd_data(xp, device)  # (nlev, 2, 3)
    # coord varying along the vertical and the last axis only
    coord = xp.asarray(
        np.array(_VD_COORD_DESC)[:, None] * (1.0 + 0.01 * np.arange(_VD_SHAPE[1]))[None, :],
        device=device,
    )  # (nlev, 3)
    target = xp.asarray([900.0, 400.0, 1100.0], device=device)

    coord_full = xp.broadcast_to(coord[:, None, :], data.shape)
    ref = vertical.interpolate_monotonic(data, coord_full, target)

    # data is (2, 3, nlev), coord is (3, nlev), which broadcasts against data
    r = vertical.interpolate_monotonic(
        xp.moveaxis(data, 0, -1),
        xp.moveaxis(coord, 0, -1),
        target,
        vertical_dim=-1,
    )
    assert r.shape == (2, 3, 3)
    assert xp.allclose(r, xp.moveaxis(ref, 0, -1), equal_nan=True)


@pytest.mark.parametrize("xp, device", NUMPY)
def test_array_interpolate_monotonic_coord_not_broadcastable(xp, device):
    data = _vd_data(xp, device)  # (nlev, 2, 3)
    coord = xp.asarray(np.ones((_VD_NLEV, 3, 2)), device=device)
    target = xp.asarray([900.0], device=device)
    with pytest.raises(ValueError):
        vertical.interpolate_monotonic(data, coord, target)


# ---------------------------------------------------------------------------
# direction of the levels when the first column has NaN end values
# ---------------------------------------------------------------------------

# The coords below have the vertical axis first. The reviewer's example is the same data
# in the xarray layout (vertical last): coords = [[nan, 900, 1000], [800, 900, 1000]] and
# data = [[0, 10, 100], [0, 10, 100]]. The direction used to be read from the end values
# of the FIRST column only, so the NaN at its top made the clean second column
# interpolate the wrong way and give 15 instead of 55 at 950.

# "coord, data, mode, target_coord, expected" with the vertical axis first
_DIRECTION_CASES = [
    pytest.param(
        np.array([[np.nan, 800.0], [900.0, 900.0], [1000.0, 1000.0]]),
        np.array([[0.0, 0.0], [10.0, 10.0], [100.0, 100.0]]),
        "linear",
        [950.0, 925.0, 1000.0, 1050.0],
        np.array([[55.0, 55.0], [32.5, 32.5], [100.0, 100.0], [np.nan, np.nan]]),
        id="ascending_nan_at_top",
    ),
    pytest.param(
        np.array([[1000.0, 1000.0], [900.0, 900.0], [np.nan, 800.0]]),
        np.array([[100.0, 100.0], [10.0, 10.0], [0.0, 0.0]]),
        "linear",
        [950.0, 925.0, 1000.0, 1050.0],
        np.array([[55.0, 55.0], [32.5, 32.5], [100.0, 100.0], [np.nan, np.nan]]),
        id="descending_nan_at_bottom",
    ),
    pytest.param(
        np.array([[800.0, 800.0], [900.0, 900.0], [1000.0, 1000.0]]),
        np.array([[0.0, 0.0], [10.0, 10.0], [100.0, 100.0]]),
        "linear",
        [950.0, 925.0, 1000.0, 1050.0],
        np.array([[55.0, 55.0], [32.5, 32.5], [100.0, 100.0], [np.nan, np.nan]]),
        id="increasing",
    ),
    pytest.param(
        np.array([[1000.0, 1000.0], [900.0, 900.0], [800.0, 800.0]]),
        np.array([[100.0, 100.0], [10.0, 10.0], [0.0, 0.0]]),
        "linear",
        [950.0, 925.0, 1000.0, 1050.0],
        np.array([[55.0, 55.0], [32.5, 32.5], [100.0, 100.0], [np.nan, np.nan]]),
        id="decreasing",
    ),
    pytest.param(
        # the first column has a single finite value: the direction comes from the next one
        np.array([[np.nan, 800.0], [np.nan, 900.0], [1000.0, 1000.0]]),
        np.array([[0.0, 0.0], [10.0, 10.0], [100.0, 100.0]]),
        "linear",
        [950.0, 925.0, 1000.0, 1050.0],
        np.array([[np.nan, 55.0], [np.nan, 32.5], [100.0, 100.0], [np.nan, np.nan]]),
        id="first_column_unusable",
    ),
    pytest.param(
        np.array([[np.nan, 800.0], [900.0, 900.0], [1000.0, 1000.0]]),
        np.array([[0.0, 0.0], [10.0, 10.0], [100.0, 100.0]]),
        "nearest",
        [925.0, 975.0, 1050.0],
        np.array([[10.0, 10.0], [100.0, 100.0], [100.0, 100.0]]),
        id="ascending_nan_at_top_nearest",
    ),
]


@pytest.mark.parametrize("xp, device", NUMPY)
@pytest.mark.parametrize("vertical_dim", [0, -1])
@pytest.mark.parametrize("coord,data,mode,target_coord,expected", _DIRECTION_CASES)
def test_array_interpolate_monotonic_direction(coord, data, mode, target_coord, expected, vertical_dim, xp, device):
    """The direction of the levels comes from the first column with two finite values."""
    coord = xp.asarray(coord, device=device)
    data = xp.asarray(data, device=device)
    target_coord = xp.asarray(target_coord, device=device)
    expected = xp.asarray(expected, device=device)

    r = vertical.interpolate_monotonic(data, coord, target_coord, mode)
    assert r.shape == expected.shape
    assert xp.allclose(r, expected, equal_nan=True)

    # the same input with the vertical axis moved to vertical_dim
    r = vertical.interpolate_monotonic(
        xp.moveaxis(data, 0, vertical_dim),
        xp.moveaxis(coord, 0, vertical_dim),
        target_coord,
        mode,
        vertical_dim=vertical_dim,
    )
    r = xp.moveaxis(r, vertical_dim, 0)
    assert r.shape == expected.shape
    assert xp.allclose(r, expected, equal_nan=True)


@pytest.mark.parametrize("xp, device", NUMPY)
def test_array_interpolate_monotonic_direction_reference(xp, device):
    """The clean column of the reviewer's example matches np.interp on its own levels."""
    coord = np.array([[np.nan, 800.0], [900.0, 900.0], [1000.0, 1000.0]])
    data = np.array([[0.0, 0.0], [10.0, 10.0], [100.0, 100.0]])
    targets = [950.0, 925.0, 1000.0, 850.0, 1050.0]

    r = np.asarray(vertical.interpolate_monotonic(xp.asarray(data), xp.asarray(coord), xp.asarray(targets)))

    # the second column is 800, 900, 1000 with values 0, 10, 100
    expected = [np.interp(t, [800.0, 900.0, 1000.0], [0.0, 10.0, 100.0], left=np.nan, right=np.nan) for t in targets]
    np.testing.assert_allclose(r[:, 1], expected, equal_nan=True)

    # the first column has the same levels above 800, its NaN top level gives NaN below 900
    np.testing.assert_allclose(r[:, 0], [55.0, 32.5, 100.0, np.nan, np.nan], equal_nan=True)


@pytest.mark.parametrize("xp, device", NUMPY)
@pytest.mark.parametrize("coord_kind", ["1d", "broadcast", "full", "partial"])
def test_array_interpolate_monotonic_direction_coord_shapes(coord_kind, xp, device):
    """The new direction rule works for every shape of coord the array code accepts."""
    levels = np.array([np.nan, 900.0, 1000.0])
    data = np.stack([np.full((2, 3), v) for v in (0.0, 10.0, 100.0)])  # (3, 2, 3)
    if coord_kind == "1d":
        coord = levels
    elif coord_kind == "broadcast":
        coord = levels.reshape(3, 1, 1)
    elif coord_kind == "partial":
        coord = np.stack([levels] * 3, axis=1)  # (nlev, 3), broadcasts against data
    else:
        coord = np.broadcast_to(levels.reshape(3, 1, 1), data.shape)

    r = vertical.interpolate_monotonic(xp.asarray(data), xp.asarray(coord), xp.asarray([950.0]))
    assert r.shape == (1, 2, 3)
    assert xp.allclose(r, xp.full((1, 2, 3), 55.0))


@pytest.mark.parametrize("xp, device", NUMPY)
@pytest.mark.parametrize("mode", ["linear", "nearest"])
def test_array_interpolate_monotonic_direction_fallback(mode, xp, device):
    """Without two finite values anywhere the first column's end values decide, as before.

    A NaN end value makes the comparison False, so the order is left untouched. These are
    the results of release 1.3.0/develop and they must not change.
    """
    data = xp.asarray([10.0, 20.0, 30.0], device=device)
    coord = xp.asarray([1000.0, np.nan, np.nan], device=device)
    r = vertical.interpolate_monotonic(data, coord, xp.asarray([1000.0], device=device), mode)
    assert xp.allclose(r, xp.asarray([10.0], device=device))

    # all NaN coordinate
    coord = xp.asarray([np.nan, np.nan, np.nan], device=device)
    r = vertical.interpolate_monotonic(data, coord, xp.asarray([1000.0], device=device), "nearest")
    assert xp.allclose(r, xp.asarray([10.0], device=device))

    # 2D coordinate whose every column has a single finite value
    data = xp.asarray([[10.0, 20.0], [30.0, 40.0], [50.0, 60.0]], device=device)
    coord = xp.asarray([[1000.0, np.nan], [np.nan, np.nan], [np.nan, 1000.0]], device=device)
    r = vertical.interpolate_monotonic(data, coord, xp.asarray([1000.0], device=device), "nearest")
    assert xp.allclose(r, xp.asarray([10.0, 20.0], device=device))


# --- vertical_dim and scalar surface fields in the hybrid interpolators ---


def _hybrid_h_inputs(ndim, part):
    """Return (t, q, zs, sp, A, B) with the vertical axis first (nlev, 2) or (nlev, 2, 3)."""
    A, B = vertical.hybrid_level_parameters(137, model="ifs")
    t = np.array(DATA_HYBRID_H.t)
    q = np.array(DATA_HYBRID_H.q)
    sp = np.array(DATA_HYBRID_H.p_surf)
    zs = np.array(DATA_HYBRID_H.z_surf)

    if ndim == 3:
        scale = 1.0 + 0.01 * np.arange(3)
        t = t[:, :, None] * scale
        q = q[:, :, None] * scale
        sp = sp[:, None] * scale
        zs = zs[:, None] * scale

    if part is not None:
        t = t[part]
        q = q[part]

    return t, q, zs, sp, np.asarray(A), np.asarray(B)


def _hybrid_h_aux(ndim):
    # auxiliary data/levels given with the shape of a single level
    shape = (2,) if ndim == 2 else (2, 3)
    return np.full(shape, 285.0), np.full(shape, 0.0)


@pytest.mark.parametrize("part", [None, slice(-50, None)])
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("vertical_dim", [0, 1, -1])
@pytest.mark.parametrize("interpolation", ["linear", "log", "nearest"])
@pytest.mark.parametrize("aux", [False, True])
@pytest.mark.parametrize("scalar_sp", [False, True])
def test_array_interpolate_hybrid_to_pressure_levels_vertical_dim(
    scalar_sp, aux, interpolation, vertical_dim, ndim, part
):
    t, _, _, sp, A, B = _hybrid_h_inputs(ndim, part)
    if scalar_sp:
        sp = np.full(t.shape[1:], sp.flat[0])

    kwargs = {"interpolation": interpolation}
    if aux:
        aux_data, _ = _hybrid_h_aux(ndim)
        kwargs.update(aux_bottom_data=aux_data, aux_bottom_p=sp * 1.05)
    target_p = [85000.0, 50000.0, 95100.0]

    ref = vertical.interpolate_hybrid_to_pressure_levels(t, target_p, sp, A, B, **kwargs)
    assert ref.shape == (3,) + t.shape[1:]

    sp_in = sp.flat[0] if scalar_sp else sp
    if scalar_sp:
        # a scalar sp must give the same result as the broadcast array
        r0 = vertical.interpolate_hybrid_to_pressure_levels(
            t,
            target_p,
            np.float64(sp_in),
            A,
            B,
            **{k: v for k, v in kwargs.items() if k != "aux_bottom_p"},
            **({"aux_bottom_p": np.float64(sp_in) * 1.05} if aux else {}),
        )
        np.testing.assert_allclose(r0, ref, rtol=1e-12, atol=0, equal_nan=True)

    r = vertical.interpolate_hybrid_to_pressure_levels(
        np.moveaxis(t, 0, vertical_dim), target_p, sp, A, B, vertical_dim=vertical_dim, **kwargs
    )
    np.testing.assert_allclose(r, np.moveaxis(ref, 0, vertical_dim), rtol=1e-12, atol=0, equal_nan=True)


@pytest.mark.parametrize("part", [None, slice(-50, None)])
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("vertical_dim", [0, 1, -1])
@pytest.mark.parametrize("h_type", ["geometric", "geopotential"])
@pytest.mark.parametrize("h_reference", ["ground", "sea"])
@pytest.mark.parametrize("aux", [False, True])
@pytest.mark.parametrize("scalar_surface", [False, True])
def test_array_interpolate_hybrid_to_height_levels_vertical_dim(
    scalar_surface, aux, h_reference, h_type, vertical_dim, ndim, part
):
    t, q, zs, sp, A, B = _hybrid_h_inputs(ndim, part)
    if scalar_surface:
        sp = np.float64(sp.flat[0])
        zs = np.float64(zs.flat[0])
        sp_b = np.full(t.shape[1:], sp)
        zs_b = np.full(t.shape[1:], zs)
    else:
        sp_b, zs_b = sp, zs

    kwargs = {"h_type": h_type, "h_reference": h_reference}
    if aux:
        aux_data, aux_h = _hybrid_h_aux(ndim)
        kwargs.update(aux_bottom_data=aux_data, aux_bottom_h=aux_h)
    target_h = [1000.0, 5000.0, 5.0]

    ref = vertical.interpolate_hybrid_to_height_levels(t, target_h, t, q, zs_b, sp_b, A, B, **kwargs)
    assert ref.shape == (3,) + t.shape[1:]

    mv = lambda x: np.moveaxis(x, 0, vertical_dim)  # noqa: E731
    r = vertical.interpolate_hybrid_to_height_levels(
        mv(t), target_h, mv(t), mv(q), zs, sp, A, B, vertical_dim=vertical_dim, **kwargs
    )
    np.testing.assert_allclose(r, mv(ref), rtol=1e-12, atol=0, equal_nan=True)


@pytest.mark.parametrize("part", [None, slice(-50, None)])
@pytest.mark.parametrize("sp_shape", [(1,), (1, 1), ()])
def test_array_interpolate_hybrid_to_pressure_levels_1d_size_one_sp(sp_shape, part):
    t, _, _, sp, A, B = _hybrid_h_inputs(2, part)
    t = t[:, 0]
    sp_s = np.float64(sp[0])

    ref = vertical.interpolate_hybrid_to_pressure_levels(t, [85000.0], sp_s, A, B)
    assert ref.shape == (1,)

    r = vertical.interpolate_hybrid_to_pressure_levels(t, [85000.0], np.full(sp_shape, sp_s), A, B)
    assert r.shape == (1,)
    np.testing.assert_allclose(r, ref, rtol=1e-12, atol=0)


@pytest.mark.parametrize("part", [None, slice(-50, None)])
def test_array_interpolate_hybrid_to_height_levels_1d_size_one_surface(part):
    t, q, zs, sp, A, B = _hybrid_h_inputs(2, part)
    t, q = t[:, 0], q[:, 0]
    ref = vertical.interpolate_hybrid_to_height_levels(
        t, [1000.0, 5000.0], t, q, np.float64(zs[0]), np.float64(sp[0]), A, B
    )
    r = vertical.interpolate_hybrid_to_height_levels(t, [1000.0, 5000.0], t, q, zs[:1], sp[:1], A, B)
    assert r.shape == ref.shape == (2,)
    np.testing.assert_allclose(r, ref, rtol=1e-12, atol=0)


# --- vertical_dim and surface fields in interpolate_pressure_to_height_levels ---


def _pl_h_inputs(ndim):
    """Return (t, z, zs) with the vertical axis first: (nlev, 2) or (nlev, 2, 3)."""
    t = np.array(DATA_PL.t)
    z = np.array(DATA_PL.z)
    zs = np.array(DATA_PL.z_surf)

    if ndim == 3:
        scale = 1.0 + 0.01 * np.arange(3)
        t = t[:, :, None] * scale
        z = z[:, :, None] * scale
        zs = zs[:, None] * scale

    return t, z, zs


def _surface_form(x, form):
    """Return ``x`` (the horizontal field) as the surface input in the given form and
    the equivalent field with the full horizontal shape.
    """
    full = np.asarray(x)
    if form == "full":
        return full, full
    value = full.flat[0]
    if form == "scalar":
        return np.float64(value), np.full(full.shape, value)
    if form == "scalar_0d":
        return np.asarray(value), np.full(full.shape, value)
    if form == "size1":
        return np.full((1,) * full.ndim, value), np.full(full.shape, value)
    if form == "size1_1d":
        return np.full((1,), value), np.full(full.shape, value)
    raise ValueError(form)


_SURFACE_FORMS = ["full", "scalar", "scalar_0d", "size1", "size1_1d"]


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("vertical_dim", [0, 1, -1])
@pytest.mark.parametrize("h_type", ["geometric", "geopotential"])
@pytest.mark.parametrize("h_reference", ["ground", "sea"])
@pytest.mark.parametrize("interpolation", ["linear", "nearest"])
@pytest.mark.parametrize("zs_form", _SURFACE_FORMS)
def test_array_interpolate_pressure_to_height_levels_vertical_dim_zs(
    zs_form, interpolation, h_reference, h_type, vertical_dim, ndim
):
    t, z, zs = _pl_h_inputs(ndim)
    zs_in, zs_full = _surface_form(zs, zs_form)
    kwargs = {"h_type": h_type, "h_reference": h_reference, "interpolation": interpolation}
    target_h = [1000.0, 5000.0, 5.0]

    ref = vertical.interpolate_pressure_to_height_levels(t, target_h, z, zs_full, **kwargs)
    assert ref.shape == (3,) + t.shape[1:]
    assert not np.isnan(ref[:2]).any()

    # surface field in any form with vertical_dim=0
    r0 = vertical.interpolate_pressure_to_height_levels(t, target_h, z, zs_in, **kwargs)
    np.testing.assert_allclose(r0, ref, rtol=1e-12, atol=0, equal_nan=True)

    mv = lambda x: np.moveaxis(x, 0, vertical_dim)  # noqa: E731
    r = vertical.interpolate_pressure_to_height_levels(
        mv(t), target_h, mv(z), zs_in, vertical_dim=vertical_dim, **kwargs
    )
    assert r.shape == mv(ref).shape
    np.testing.assert_allclose(r, mv(ref), rtol=1e-12, atol=0, equal_nan=True)


@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("vertical_dim", [0, 1, -1])
@pytest.mark.parametrize("h_type", ["geometric", "geopotential"])
@pytest.mark.parametrize("h_reference", ["ground", "sea"])
@pytest.mark.parametrize("aux_form", _SURFACE_FORMS)
@pytest.mark.parametrize("aux_part", ["bottom", "top", "both"])
def test_array_interpolate_pressure_to_height_levels_vertical_dim_aux(
    aux_part, aux_form, h_reference, h_type, vertical_dim, ndim
):
    t, z, zs = _pl_h_inputs(ndim)
    kwargs = {"h_type": h_type, "h_reference": h_reference}
    # targets below the lowest and above the highest level are only defined with aux data
    target_h = [1000.0, -1000.0, 20000.0]
    shape = t.shape[1:]

    ref_kwargs = dict(kwargs)
    in_kwargs = dict(kwargs)
    aux = {
        "bottom": {"aux_bottom_data": 290.0, "aux_bottom_h": -2000.0},
        "top": {"aux_top_data": 210.0, "aux_top_h": 30000.0},
    }
    parts = ["bottom", "top"] if aux_part == "both" else [aux_part]
    for p in parts:
        for k, v in aux[p].items():
            # a different value for each column makes broadcasting errors visible
            field = np.full(shape, v) + (np.arange(np.prod(shape)).reshape(shape) if aux_form == "full" else 0)
            in_kwargs[k], ref_kwargs[k] = _surface_form(field, aux_form)

    ref = vertical.interpolate_pressure_to_height_levels(t, target_h, z, zs, **ref_kwargs)
    assert ref.shape == (3,) + shape
    assert not np.isnan(ref[0]).any()
    assert np.isnan(ref[1]).any() == ("bottom" not in parts)
    assert np.isnan(ref[2]).any() == ("top" not in parts)

    r0 = vertical.interpolate_pressure_to_height_levels(t, target_h, z, zs, **in_kwargs)
    np.testing.assert_allclose(r0, ref, rtol=1e-12, atol=0, equal_nan=True)

    mv = lambda x: np.moveaxis(x, 0, vertical_dim)  # noqa: E731
    r = vertical.interpolate_pressure_to_height_levels(
        mv(t), target_h, mv(z), zs, vertical_dim=vertical_dim, **in_kwargs
    )
    np.testing.assert_allclose(r, mv(ref), rtol=1e-12, atol=0, equal_nan=True)


@pytest.mark.parametrize("vertical_dim", [0, -1])
def test_array_interpolate_pressure_to_height_levels_1d_scalar_zs(vertical_dim):
    t, z, zs = _pl_h_inputs(2)
    t, z, zs = t[:, 0], z[:, 0], zs[0]
    ref = vertical.interpolate_pressure_to_height_levels(t, [1000.0, 5000.0], z, zs)
    assert ref.shape == (2,)
    for zs_in in (np.float64(zs), np.full((1,), zs), np.full((), zs)):
        r = vertical.interpolate_pressure_to_height_levels(t, [1000.0, 5000.0], z, zs_in, vertical_dim=vertical_dim)
        np.testing.assert_allclose(r, ref, rtol=1e-12, atol=0)


def test_array_interpolate_pressure_to_height_levels_broadcast_z():
    # z varying only in the vertical (nlev, 1, 1) with a horizontal zs
    t, z, zs = _pl_h_inputs(3)
    z1 = z[:, :1, :1]
    zfull = np.broadcast_to(z1, z.shape)
    ref = vertical.interpolate_pressure_to_height_levels(t, [1000.0, 5000.0], zfull, zs)
    r = vertical.interpolate_pressure_to_height_levels(t, [1000.0, 5000.0], z1, zs)
    np.testing.assert_allclose(r, ref, rtol=1e-12, atol=0)


# ---------------------------------------------------------------------------
# unsigned integer coordinates and targets
# ---------------------------------------------------------------------------

_UINT_DTYPES = ["uint8", "uint16", "uint32", "uint64"]

# uint8 must be able to hold all of them
_UINT_LEVELS = [200, 150, 100, 50]
_UINT_TARGETS = [250, 200, 175, 150, 120, 100, 75, 50, 25]


def _uint_inputs(layout, ascending):
    """Return (data, coord) float64/int64 numpy arrays with the vertical axis first.

    layout:
      - "1d_1d": 1D coord and 1D data
      - "1d_nd": 1D coord and 2D data
      - "shaped": coord with the same shape as the 2D data
    """
    if layout == "shaped":
        coord = np.array([[200, 210], [150, 160], [100, 110], [50, 60]])
        data = np.array([[10.0, 12.0], [7.0, 8.0], [4.0, 5.0], [1.0, 2.0]])
    else:
        coord = np.array(_UINT_LEVELS)
        data = np.array([10.0, 7.0, 4.0, 1.0])
        if layout == "1d_nd":
            data = np.stack([data, data + 2.0], axis=1)
    if ascending:
        coord = coord[::-1]
        data = data[::-1]
    return np.asarray(data, dtype=np.float64), np.asarray(coord)


@pytest.mark.parametrize("xp, device", NUMPY)
@pytest.mark.parametrize("mode", ["linear", "log", "nearest"])
@pytest.mark.parametrize("coord_dtype", _UINT_DTYPES)
@pytest.mark.parametrize("target_dtype", _UINT_DTYPES)
@pytest.mark.parametrize("layout", ["1d_1d", "1d_nd", "shaped"])
@pytest.mark.parametrize("ascending", [False, True])
def test_array_interpolate_monotonic_unsigned_coord(ascending, layout, coord_dtype, target_dtype, mode, xp, device):
    """Unsigned int coords and targets give the same values as their float64 versions."""
    data_np, coord_np = _uint_inputs(layout, ascending)
    target_np = np.array(_UINT_TARGETS)

    data = xp.asarray(data_np, device=device)
    coord = xp.asarray(coord_np.astype(coord_dtype), device=device)
    target = xp.asarray(target_np.astype(target_dtype), device=device)

    r = vertical.interpolate_monotonic(data, coord, target, mode)

    # reference: the same input with the coordinates converted to float64
    ref = vertical.interpolate_monotonic(data, xp.astype(coord, xp.float64), xp.astype(target, xp.float64), mode)

    assert r.shape == ref.shape
    assert r.dtype == ref.dtype
    assert xp.allclose(r, ref, equal_nan=True)
    # the interior of the profile is interpolated: not everything is nan
    assert not xp.all(xp.isnan(r))


@pytest.mark.parametrize("xp, device", NUMPY)
@pytest.mark.parametrize("mode", ["linear", "log", "nearest"])
@pytest.mark.parametrize(
    "coord_dtype,target_dtype,aux_dtype",
    [
        ("uint8", "uint16", "uint32"),
        ("uint16", "uint32", "uint64"),
        ("uint32", "uint64", "uint16"),
    ],
)
def test_array_interpolate_monotonic_unsigned_aux(mode, coord_dtype, target_dtype, aux_dtype, xp, device):
    """The aux min/max layers also work with unsigned int coords."""
    data = xp.asarray(
        np.array([[10.0, 12.0], [7.0, 8.0], [4.0, 5.0], [1.0, 2.0]]),
        device=device,
    )
    coord = xp.asarray(np.array(_UINT_LEVELS).astype(coord_dtype), device=device)
    target = xp.asarray(np.array([250, 230, 200, 175, 120, 100, 50, 30, 24, 15]).astype(target_dtype), device=device)
    aux = {
        "aux_max_level_data": xp.asarray(np.array([30.0, 31.0]), device=device),
        "aux_max_level_coord": xp.asarray(np.array([250, 252]).astype(aux_dtype), device=device),
        "aux_min_level_data": xp.asarray(np.array([0.5, 0.6]), device=device),
        "aux_min_level_coord": xp.asarray(np.array([25, 20]).astype(aux_dtype), device=device),
    }

    r = vertical.interpolate_monotonic(data, coord, target, mode, **aux)

    # reference: the same input with the coordinates converted to float64
    aux_ref = {k: v for k, v in aux.items() if "coord" not in k}
    aux_ref.update({
        "aux_max_level_coord": xp.astype(aux["aux_max_level_coord"], xp.float64),
        "aux_min_level_coord": xp.astype(aux["aux_min_level_coord"], xp.float64),
    })
    ref = vertical.interpolate_monotonic(
        data, xp.astype(coord, xp.float64), xp.astype(target, xp.float64), mode, **aux_ref
    )

    assert r.shape == ref.shape
    assert r.dtype == ref.dtype
    assert xp.allclose(r, ref, equal_nan=True)
    # the interpolated and aux layer values are defined
    assert not xp.all(xp.isnan(r))


@pytest.mark.parametrize("xp, device", NUMPY)
@pytest.mark.parametrize("data_dtype", ["int32", "uint16"])
def test_array_interpolate_monotonic_integer_data_converted(xp, device, data_dtype):
    """Integer data is interpolated in float64: no truncation, nan out of range."""
    data = xp.asarray(np.array([10, 7, 4, 1]).astype(data_dtype), device=device)
    coord = xp.asarray(np.array(_UINT_LEVELS).astype("uint16"), device=device)
    # 250 and 25 are outside the coordinate range [50, 200]: they must give nan
    target = xp.asarray(np.array([250, 175, 120, 100, 25]).astype("uint16"), device=device)

    r = vertical.interpolate_monotonic(data, coord, target, "linear")

    # the output is float64: not the truncated integers of the input dtype
    assert r.dtype == xp.float64
    # hand-computed values: 175 -> (10 + 7) / 2; 120 -> 0.4 * 7 + 0.6 * 4; 100 -> 4
    expected = xp.asarray(np.array([np.nan, 8.5, 5.2, 4.0, np.nan]), device=device)
    assert xp.allclose(r, expected, equal_nan=True)

    # the same result as with the data converted to float64 beforehand
    ref = vertical.interpolate_monotonic(
        xp.astype(data, xp.float64), xp.astype(coord, xp.float64), xp.astype(target, xp.float64), "linear"
    )
    assert ref.dtype == r.dtype
    assert xp.allclose(r, ref, equal_nan=True)


@pytest.mark.parametrize("xp, device", NUMPY)
@pytest.mark.parametrize("mode", ["linear", "log"])
def test_array_interpolate_monotonic_integer_data_nan_out_of_range(xp, device, mode):
    """Out-of-range targets give nan with multi-column integer data.

    The nan assignment used to raise with the integer output dtype (nan cannot be
    stored in an integer array).
    """
    data = xp.asarray(np.array([[10, 12], [7, 8], [4, 5], [1, 2]]).astype("int32"), device=device)
    coord = xp.asarray(np.array(_UINT_LEVELS).astype("uint16"), device=device)
    target = xp.asarray(np.array([250, 175, 25]).astype("uint16"), device=device)

    r = vertical.interpolate_monotonic(data, coord, target, mode)

    assert r.dtype == xp.float64
    assert r.shape == (3, 2)
    # the out-of-range targets are nan in every column
    assert bool(xp.all(xp.isnan(r[0])))
    assert bool(xp.all(xp.isnan(r[-1])))
    # the in-range target 175 is between the levels 200 (10, 12) and 150 (7, 8)
    if mode == "linear":
        expected_mid = np.array([8.5, 10.0])
    else:
        f = np.log(175 / 200) / np.log(150 / 200)
        expected_mid = np.array([10.0 - 3.0 * f, 12.0 - 4.0 * f])
    assert xp.allclose(r[1], xp.asarray(expected_mid, device=device))


# the levels used for the isclose boundary checks: the target one step outside the
# range is still "close" to the end level (rtol * 1000001 = 10.0)
_BOUNDARY_LEVELS = [1000000, 900000]


def _uint_boundary_inputs(layout):
    """Return (data, coord) float64/int64 numpy arrays for the boundary cases."""
    coord = np.array(_BOUNDARY_LEVELS)
    if layout == "shaped":
        coord = np.stack([coord, coord], axis=1)
        data = np.array([[10.0, 12.0], [5.0, 6.0]])
    elif layout == "1d_nd":
        data = np.array([[10.0, 12.0], [5.0, 6.0]])
    else:
        data = np.array([10.0, 5.0])
    return data, coord


@pytest.mark.parametrize("boundary", ["max", "min"])
@pytest.mark.parametrize("coord_dtype", ["uint32", "uint64"])
@pytest.mark.parametrize("layout", ["1d_1d", "1d_nd", "shaped"])
@pytest.mark.parametrize("mode", ["linear", "log"])
def test_array_interpolate_monotonic_unsigned_isclose_generic_namespace(
    monkeypatch, mode, layout, coord_dtype, boundary
):
    """A target just outside the range returns the end level with the generic isclose too.

    Only numpy is available as a backend, so the generic (non-numpy) implementation of
    isclose is reached by wrapping the numpy module in UnknownPatchedNamespace and
    making the interpolator use it. It computes isclose(x, y) as
    abs(x - y) <= atol + rtol * abs(y), and the subtraction wraps around for unsigned
    ints, unlike numpy's version which promotes to float.
    """
    import array_api_compat
    from earthkit.utils.array.namespace import UnknownPatchedNamespace

    from earthkit.meteo.vertical.array import monotonic as monotonic_module

    generic = UnknownPatchedNamespace(array_api_compat.numpy)
    monkeypatch.setattr(monotonic_module, "array_namespace", lambda *args, **kwargs: generic)

    data_np, coord_np = _uint_boundary_inputs(layout)
    target_np = np.array([1000001] if boundary == "max" else [899999])

    data = generic.asarray(data_np)
    coord = generic.astype(generic.asarray(coord_np), coord_dtype)
    target = generic.astype(generic.asarray(target_np), coord_dtype)

    r = vertical.interpolate_monotonic(data, coord, target, mode)

    # reference: the same input with the coordinates converted to float64
    coord64 = generic.astype(coord, generic.float64)
    target64 = generic.astype(target, generic.float64)
    ref = vertical.interpolate_monotonic(data, coord64, target64, mode)

    assert r.shape == ref.shape
    assert r.dtype == ref.dtype
    assert generic.all(generic.equal(r, ref))

    # the target is close enough to the end level to get its value instead of nan
    end = 0 if boundary == "max" else -1
    assert generic.all(generic.equal(r, data[end]))


@pytest.mark.parametrize(
    "dtype,expected",
    [
        ("complex64", "complex64"),
        ("complex128", "complex128"),
        ("float32", "float32"),
        ("float64", "float64"),
        ("uint8", "float64"),
        ("uint64", "float64"),
        ("int16", "float64"),
        ("bool", "float64"),
    ],
)
def test_array_interpolate_monotonic_as_float_dtype(dtype, expected):
    """Only integer and bool values are converted, float and complex dtypes are kept."""
    from earthkit.meteo.vertical.array.monotonic import _as_float

    x = _NUMPY_NAMESPACE.asarray(np.array([200, 100], dtype=dtype))
    out = _as_float(_NUMPY_NAMESPACE, x)

    assert str(out.dtype) == expected
    if expected == dtype:
        # unchanged, including the imaginary part
        np.testing.assert_array_equal(np.asarray(out), np.asarray(x))


def test_array_interpolate_monotonic_complex_coord_unchanged():
    """A complex coordinate is not cast to float: no warning and the old values."""
    import warnings

    data = np.array([10.0, 5.0])
    coord = np.array([100 + 100j, 50 + 0j])
    target = np.array([75 + 0j])

    with warnings.catch_warnings():
        warnings.simplefilter("error")
        r = vertical.interpolate_monotonic(data, coord, target, "nearest")

    # the ordering of the complex levels (as numpy compares them) picks the 50+0j level
    np.testing.assert_array_equal(r, np.array([5.0]))


@pytest.mark.parametrize("xp, device", NUMPY)
def test_array_interpolate_monotonic_float32_coord_preserved(xp, device):
    """A float32 coordinate and target interpolate as before, at float32 input."""
    data = xp.asarray(np.array([10.0, 7.0, 4.0, 1.0], dtype=np.float32), device=device)
    coord = xp.asarray(np.array(_UINT_LEVELS, dtype=np.float32), device=device)
    target = xp.asarray(np.array([175.0, 100.0, 60.0], dtype=np.float32), device=device)

    r = vertical.interpolate_monotonic(data, coord, target, "linear")

    assert r.dtype == data.dtype
    expected = xp.asarray(np.array([8.5, 4.0, 1.6]), device=device)
    assert xp.allclose(r, expected, rtol=1e-6, atol=1e-6)


@pytest.mark.parametrize("xp, device", NUMPY)
@pytest.mark.parametrize("mode", ["linear", "nearest"])
@pytest.mark.parametrize("aux_form", ["scalar", "list"])
def test_array_interpolate_monotonic_unsigned_scalar_list_aux(mode, aux_form, xp, device):
    """Scalar or list aux coordinates still work with an unsigned int coord."""
    data = xp.asarray(np.array([10.0, 7.0, 4.0, 1.0]), device=device)
    coord = xp.asarray(np.array([2000, 1500, 1000, 500]).astype("uint16"), device=device)
    target = xp.asarray(np.array([2300, 1750, 1250, 300, 2600, 100]).astype("uint16"), device=device)

    if aux_form == "scalar":
        aux = {"aux_max_level_data": 30, "aux_max_level_coord": 2500}
        aux.update({"aux_min_level_data": 0.5, "aux_min_level_coord": 250})
    else:
        aux = {"aux_max_level_data": [30.0], "aux_max_level_coord": [2500]}
        aux.update({"aux_min_level_data": [0.5], "aux_min_level_coord": [250]})

    r = vertical.interpolate_monotonic(data, coord, target, mode, **aux)

    # reference: the same input with the coordinate and the target converted to float64
    ref = vertical.interpolate_monotonic(data, xp.astype(coord, xp.float64), xp.astype(target, xp.float64), mode, **aux)

    assert r.shape == ref.shape
    assert r.dtype == ref.dtype
    assert xp.allclose(r, ref, equal_nan=True)
    # the aux layers reach the targets outside the coordinate range
    assert not xp.all(xp.isnan(r))
