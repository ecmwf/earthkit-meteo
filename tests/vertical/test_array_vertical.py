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
from _hybrid_core_data import A as _CORE_A
from _hybrid_core_data import B as _CORE_B
from _hybrid_core_data import p_surf as _CORE_SP
from _hybrid_core_data import q as _CORE_Q
from _hybrid_core_data import t as _CORE_T
from _hybrid_core_data import z as _CORE_Z
from _hybrid_core_data import z_surf as _CORE_ZS
from _vertical_cases import *  # noqa: F401,F403

import earthkit.meteo.vertical as vertical_public
import earthkit.meteo.vertical.array as vertical_array


@pytest.fixture
def vertical():
    return vertical_array


# --- hybrid_level_parameters returns copies of the cached coefficients ---


@pytest.mark.parametrize("n_levels", [91, 137])
@pytest.mark.parametrize("entry_point", ["array", "public"])
def test_hybrid_level_parameters_returns_copies(entry_point, n_levels):
    get = vertical_array.hybrid_level_parameters
    if entry_point == "public":
        get = vertical_public.hybrid_level_parameters

    a, b = get(n_levels)
    assert a.shape == (n_levels + 1,)
    assert b.shape == (n_levels + 1,)
    a_ref, b_ref = a.copy(), b.copy()

    # in-place modification of the returned arrays must not corrupt later calls
    a *= 2
    b[:] = 0

    a2, b2 = get(n_levels)
    np.testing.assert_array_equal(a2, a_ref)
    np.testing.assert_array_equal(b2, b_ref)
    assert a2 is not a and b2 is not b

    # and the arrays returned on repeated calls are independent objects
    a2 *= 2
    a3, b3 = get(n_levels)
    np.testing.assert_array_equal(a3, a_ref)
    np.testing.assert_array_equal(b3, b_ref)


# --- vertical_dim and surface field handling of the hybrid functions ---


def _hybrid_inputs(ndim, part):
    """Return (t, q, zs, sp, A, B) with the vertical axis first.

    Profiles are (nlev, 2) for ndim=2 and (nlev, 2, 3) for ndim=3. ``part`` selects the
    last levels.
    """
    t = np.array(_CORE_T)
    q = np.array(_CORE_Q)
    sp = np.array(_CORE_SP)
    zs = np.array(_CORE_ZS)

    if ndim == 3:
        scale = 1.0 + 0.01 * np.arange(3)
        t = t[:, :, None] * scale
        q = q[:, :, None] * scale
        sp = sp[:, None] * scale
        zs = zs[:, None] * scale

    if part is not None:
        t = t[part]
        q = q[part]

    return t, q, zs, sp, np.array(_CORE_A), np.array(_CORE_B)


def _move(x, vertical_dim):
    return np.moveaxis(x, 0, vertical_dim)


def _hybrid_funcs(t, q, zs, sp, A, B):
    """Hybrid functions with the surface inputs as given, returning a function of vertical_dim."""
    f = vertical_array
    return {
        "thickness": lambda vd: f.relative_geopotential_thickness_on_hybrid_levels(
            _move(t, vd), _move(q, vd), sp, A, B, vertical_dim=vd
        ),
        "geopotential": lambda vd: f.geopotential_on_hybrid_levels(
            _move(t, vd), _move(q, vd), zs, sp, A, B, vertical_dim=vd
        ),
        "height_geometric_ground": lambda vd: f.height_on_hybrid_levels(
            _move(t, vd), _move(q, vd), zs, sp, A, B, h_type="geometric", h_reference="ground", vertical_dim=vd
        ),
        "height_geometric_sea": lambda vd: f.height_on_hybrid_levels(
            _move(t, vd), _move(q, vd), zs, sp, A, B, h_type="geometric", h_reference="sea", vertical_dim=vd
        ),
        "height_geopotential_ground": lambda vd: f.height_on_hybrid_levels(
            _move(t, vd), _move(q, vd), zs, sp, A, B, h_type="geopotential", h_reference="ground", vertical_dim=vd
        ),
        "height_geopotential_sea": lambda vd: f.height_on_hybrid_levels(
            _move(t, vd), _move(q, vd), zs, sp, A, B, h_type="geopotential", h_reference="sea", vertical_dim=vd
        ),
    }


@pytest.mark.parametrize("part", [None, slice(-50, None)])
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("vertical_dim", [0, 1, -1])
@pytest.mark.parametrize(
    "name",
    [
        "thickness",
        "geopotential",
        "height_geometric_ground",
        "height_geometric_sea",
        "height_geopotential_ground",
        "height_geopotential_sea",
    ],
)
def test_array_hybrid_vertical_dim(name, vertical_dim, ndim, part):
    t, q, zs, sp, A, B = _hybrid_inputs(ndim, part)
    func = _hybrid_funcs(t, q, zs, sp, A, B)[name]

    ref = func(0)
    assert ref.shape == t.shape

    r = func(vertical_dim)
    assert r.shape == _move(ref, vertical_dim).shape
    np.testing.assert_allclose(r, _move(ref, vertical_dim), rtol=1e-12, atol=0)


@pytest.mark.parametrize("vertical_dim", [0, 1, -1])
def test_array_hybrid_vertical_dim_known_values(vertical_dim):
    # the reference values come from an independent computation
    t, q, zs, sp, A, B = _hybrid_inputs(2, None)
    z = vertical_array.geopotential_on_hybrid_levels(
        _move(t, vertical_dim), _move(q, vertical_dim), 0.0 * zs, sp, A, B, vertical_dim=vertical_dim
    )
    np.testing.assert_allclose(z, _move(np.array(_CORE_Z), vertical_dim), rtol=1e-6)


@pytest.mark.parametrize("vertical_dim", [0, 1, -1])
@pytest.mark.parametrize("part", [None, slice(-50, None)])
def test_array_thickness_from_alpha_delta_vertical_dim(vertical_dim, part):
    t, q, zs, sp, A, B = _hybrid_inputs(3, part)
    levels = None if part is None else list(range(138 - t.shape[0], 138))
    alpha, delta = vertical_array.pressure_on_hybrid_levels(sp, A, B, levels=levels, output=("alpha", "delta"))
    ref = vertical_array.relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta(t, q, alpha, delta)

    r = vertical_array.relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta(
        _move(t, vertical_dim),
        _move(q, vertical_dim),
        _move(alpha, vertical_dim),
        _move(delta, vertical_dim),
        vertical_dim=vertical_dim,
    )
    np.testing.assert_allclose(r, _move(ref, vertical_dim), rtol=1e-12, atol=0)


@pytest.mark.parametrize("part", [None, slice(-50, None)])
@pytest.mark.parametrize("ndim", [2, 3])
@pytest.mark.parametrize("vertical_dim", [0, 1, -1])
@pytest.mark.parametrize(
    "name",
    [
        "thickness",
        "geopotential",
        "height_geometric_ground",
        "height_geometric_sea",
        "height_geopotential_ground",
        "height_geopotential_sea",
    ],
)
@pytest.mark.parametrize("scalar", ["sp", "zs", "both"])
def test_array_hybrid_scalar_surface(scalar, name, vertical_dim, ndim, part):
    t, q, zs, sp, A, B = _hybrid_inputs(ndim, part)

    # surface fields broadcast to the horizontal shape
    sp_s = np.float64(sp.flat[0])
    zs_s = np.float64(zs.flat[0])
    sp_b = np.full(t.shape[1:], sp_s)
    zs_b = np.full(t.shape[1:], zs_s)

    ref = _hybrid_funcs(t, q, zs_b, sp_b, A, B)[name](vertical_dim)

    sp_in = sp_s if scalar in ("sp", "both") else sp_b
    zs_in = zs_s if scalar in ("zs", "both") else zs_b
    r = _hybrid_funcs(t, q, zs_in, sp_in, A, B)[name](vertical_dim)

    assert r.shape == ref.shape
    np.testing.assert_allclose(r, ref, rtol=1e-12, atol=0)


def test_array_hybrid_scalar_surface_1d_profile():
    t, q, zs, sp, A, B = _hybrid_inputs(2, None)
    t = t[:, 0]
    q = q[:, 0]
    ref = vertical_array.geopotential_on_hybrid_levels(t, q, zs[0], sp[0], A, B)
    assert ref.shape == t.shape
    r = vertical_array.geopotential_on_hybrid_levels(
        t[:, np.newaxis], q[:, np.newaxis], zs[:1], sp[:1], A, B, vertical_dim=0
    )
    np.testing.assert_allclose(r[:, 0], ref, rtol=1e-12)


@pytest.mark.parametrize("levels", [[1, 3], [3, 1], [2, 1, 3], [1, 2, 2], [1, 1], [4, 3, 1], [1, 2, 4]])
@pytest.mark.parametrize("output", ["full", "half", ("alpha", "delta")])
def test_array_pressure_on_hybrid_levels_non_contiguous_levels(levels, output):
    A, B = np.array(_CORE_A), np.array(_CORE_B)
    sp = np.array(_CORE_SP)
    with pytest.raises(ValueError, match="contiguous"):
        vertical_array.pressure_on_hybrid_levels(sp, A, B, levels=levels, output=output)


@pytest.mark.parametrize("levels", [[1, 2, 3], [3, 2, 1], [5]])
def test_array_pressure_on_hybrid_levels_contiguous_levels(levels):
    A, B = np.array(_CORE_A), np.array(_CORE_B)
    sp = np.array(_CORE_SP)
    r = vertical_array.pressure_on_hybrid_levels(sp, A, B, levels=levels)
    assert r.shape == (len(levels), 2)


@pytest.mark.parametrize("part", [None, slice(-50, None)])
@pytest.mark.parametrize("sp_shape", [(1,), (1, 1), ()])
@pytest.mark.parametrize(
    "name",
    [
        "thickness",
        "geopotential",
        "height_geometric_ground",
        "height_geometric_sea",
        "height_geopotential_ground",
        "height_geopotential_sea",
    ],
)
def test_array_hybrid_size_one_surface_1d_profile(name, sp_shape, part):
    # surface fields of size 1 with 1D profiles are equivalent to scalars
    t, q, zs, sp, A, B = _hybrid_inputs(2, part)
    t = t[:, 0]
    q = q[:, 0]
    sp_s = np.float64(sp[0])
    zs_s = np.float64(zs[0])

    ref = _hybrid_funcs(t, q, zs_s, sp_s, A, B)[name](0)
    assert ref.shape == t.shape

    r = _hybrid_funcs(t, q, np.full(sp_shape, zs_s), np.full(sp_shape, sp_s), A, B)[name](0)
    assert r.shape == t.shape
    np.testing.assert_allclose(r, ref, rtol=1e-12, atol=0)


@pytest.mark.parametrize("vertical_dim", [0, 1, -1])
def test_array_hybrid_surface_extra_unit_axes(vertical_dim):
    # (2, 1) surface fields with (nlev, 2) profiles
    t, q, zs, sp, A, B = _hybrid_inputs(2, None)
    ref = _hybrid_funcs(t, q, zs, sp, A, B)["geopotential"](vertical_dim)
    r = _hybrid_funcs(t, q, zs[:, None], sp[:, None], A, B)["geopotential"](vertical_dim)
    np.testing.assert_allclose(r, ref, rtol=1e-12, atol=0)


def test_array_hybrid_surface_wrong_size():
    t, q, zs, sp, A, B = _hybrid_inputs(3, None)
    with pytest.raises(ValueError):
        # (3, 2) is not broadcastable to the horizontal shape (2, 3)
        vertical_array.relative_geopotential_thickness_on_hybrid_levels(t, q, sp.T, A, B)


# --- h_type validation in the array entry points taking it ---


BAD_H_TYPES = ["geometrical", "GeoMetric", "geopotential_height", "", "sea"]


@pytest.mark.parametrize("h_type", BAD_H_TYPES)
def test_array_height_on_hybrid_levels_bad_h_type(h_type):
    t, q, zs, sp, A, B = _hybrid_inputs(2, None)
    with pytest.raises(ValueError, match="h_type"):
        vertical_array.height_on_hybrid_levels(t, q, zs, sp, A, B, h_type=h_type)


@pytest.mark.parametrize("h_type", BAD_H_TYPES)
def test_array_interpolate_hybrid_to_height_levels_bad_h_type(h_type):
    t, q, zs, sp, A, B = _hybrid_inputs(2, None)
    with pytest.raises(ValueError, match="h_type"):
        vertical_array.interpolate_hybrid_to_height_levels(t, [500.0, 1500.0], t, q, zs, sp, A, B, h_type=h_type)


@pytest.mark.parametrize("h_type", BAD_H_TYPES)
def test_array_interpolate_pressure_to_height_levels_bad_h_type(h_type):
    nlev = 5
    data = np.linspace(300.0, 240.0, nlev).reshape(nlev, 1)
    z = np.linspace(1000.0, 50000.0, nlev).reshape(nlev, 1)  # geopotential (m2/s2)
    with pytest.raises(ValueError, match="h_type"):
        vertical_array.interpolate_pressure_to_height_levels(data, [1000.0], z, zs=0.0, h_type=h_type)


def test_array_hybrid_height_valid_h_types_do_not_raise():
    # the two documented values must keep working (regression guard for the validation)
    t, q, zs, sp, A, B = _hybrid_inputs(2, slice(-50, None))
    for h_type in ["geometric", "geopotential"]:
        for h_reference in ["ground", "sea"]:
            h = vertical_array.height_on_hybrid_levels(t, q, zs, sp, A, B, h_type=h_type, h_reference=h_reference)
            assert h.shape == t.shape


# --- zs=None: only accepted where the computation does not use it ---


H_COMBINATIONS = [
    ("geometric", "ground"),
    ("geometric", "sea"),
    ("geopotential", "ground"),
    ("geopotential", "sea"),
]

# the combinations that do not use zs (see the same dict in tests/vertical/test_vertical.py)
ZS_UNUSED = {
    "hybrid": [("geopotential", "ground")],
    "pressure": [("geometric", "sea"), ("geopotential", "sea")],
}

ZS_REQUIRED = {
    "hybrid": '"zs" must be provided unless "h_type" is "geopotential" and "h_reference" is "ground"',
    "pressure": '"zs" must be provided when "h_reference" is "ground"',
}


def _pressure_inputs():
    nlev = 5
    data = np.linspace(300.0, 240.0, nlev * 2).reshape(nlev, 2)
    z = np.linspace(1000.0, 50000.0, nlev * 2).reshape(nlev, 2)  # geopotential (m2/s2)
    return data, np.array([2000.0, 5000.0]), z, np.array([100.0, 300.0])


@pytest.mark.parametrize("kind", ["hybrid", "pressure"])
@pytest.mark.parametrize("h_type,h_reference", H_COMBINATIONS)
def test_array_zs_none(h_type, h_reference, kind):
    """zs=None gives the same result where zs is unused and a ValueError where it is used."""
    unused = (h_type, h_reference) in ZS_UNUSED[kind]

    if kind == "hybrid":
        t, q, zs, sp, A, B = _hybrid_inputs(2, None)
        calls = [
            lambda z_: vertical_array.height_on_hybrid_levels(
                t, q, z_, sp, A, B, h_type=h_type, h_reference=h_reference
            ),
            lambda z_: vertical_array.interpolate_hybrid_to_height_levels(
                t, [500.0, 1500.0], t, q, z_, sp, A, B, h_type=h_type, h_reference=h_reference
            ),
        ]
    else:
        data, target, z, zs = _pressure_inputs()
        calls = [
            lambda z_: vertical_array.interpolate_pressure_to_height_levels(
                data, target, z, z_, h_type=h_type, h_reference=h_reference
            )
        ]

    for call in calls:
        ref = call(zs)
        if unused:
            np.testing.assert_array_equal(call(None), ref)
        else:
            with pytest.raises(ValueError, match=ZS_REQUIRED[kind]):
                call(None)


def test_array_interpolate_pressure_to_height_levels_zs_none_default():
    # the default zs=None with the default h_reference="ground" is an early ValueError
    data, target, z, zs = _pressure_inputs()
    with pytest.raises(ValueError, match=ZS_REQUIRED["pressure"]):
        vertical_array.interpolate_pressure_to_height_levels(data, target, z)
    with pytest.raises(ValueError, match=ZS_REQUIRED["pressure"]):
        vertical_array.interpolate_pressure_to_height_levels(data, target, z, zs=None, h_type="geopotential")


@pytest.mark.parametrize("h_reference", ["sea", "ground"])
def test_array_zs_none_h_type_error_comes_first(h_reference):
    # an unknown h_type is reported even when zs is missing: zs is never used before it is checked
    t, q, zs, sp, A, B = _hybrid_inputs(2, None)
    with pytest.raises(ValueError, match="h_type"):
        vertical_array.height_on_hybrid_levels(t, q, None, sp, A, B, h_type="geometrical", h_reference=h_reference)


def test_array_zs_none_unknown_h_reference_error_comes_first():
    # the same for an unknown h_reference: it is validated before the zs rule
    t, q, zs, sp, A, B = _hybrid_inputs(2, None)
    with pytest.raises(ValueError, match="h_reference"):
        vertical_array.height_on_hybrid_levels(t, q, None, sp, A, B, h_reference="bogus")


# --- zs is always required by geopotential_on_hybrid_levels ---


ZS_REQUIRED_GEOPOTENTIAL = '"zs" must be provided'


def _geopotential_calls():
    """geopotential_on_hybrid_levels on 1D, 2D and partial profiles, taking zs as its third argument."""
    t, q, zs, sp, A, B = _hybrid_inputs(2, None)
    calls = [
        lambda z_: vertical_array.geopotential_on_hybrid_levels(t[:, 0], q[:, 0], z_, np.float64(sp[0]), A, B),
        lambda z_: vertical_array.geopotential_on_hybrid_levels(_move(t, 1), _move(q, 1), z_, sp, A, B, vertical_dim=1),
        lambda z_: vertical_array.geopotential_on_hybrid_levels(t[-50:], q[-50:], z_, sp, A, B),
    ]
    zses = [zs[0], zs, zs]
    shapes = [t[:, 0].shape, _move(t, 1).shape, t[-50:].shape]
    return calls, zses, shapes


@pytest.mark.parametrize("profile", [0, 1, 2])
def test_array_geopotential_on_hybrid_levels_zs_none(profile):
    # the surface geopotential is part of the result: zs=None is a clear ValueError, not a TypeError
    calls, zses, shapes = _geopotential_calls()
    call, zs = calls[profile], zses[profile]

    assert call(zs).shape == shapes[profile]
    with pytest.raises(ValueError, match=ZS_REQUIRED_GEOPOTENTIAL):
        call(None)


def test_array_geopotential_on_hybrid_levels_zs_none_zerod_zs():
    # a zero-dimensional zs is a value, not a missing one: it is used as such
    t, q, zs, sp, A, B = _hybrid_inputs(2, None)
    np.testing.assert_allclose(
        vertical_array.geopotential_on_hybrid_levels(t, q, 0.0, sp, A, B),
        vertical_array.relative_geopotential_thickness_on_hybrid_levels(t, q, sp, A, B),
        rtol=1e-12,
        atol=0,
    )


# --- vertical_dim of pressure_on_hybrid_levels: the axis must exist in the result ---

OUT_OF_RANGE = "is out of range for a result with"


@pytest.mark.parametrize("vertical_dim", [1, 2, -2, 137])
@pytest.mark.parametrize("output", ["full", "half", ("alpha", "delta"), ("full", "half", "alpha", "delta", "level")])
def test_array_pressure_on_hybrid_levels_vertical_dim_out_of_range_1d_result(output, vertical_dim):
    # a scalar sp gives a 1D result: no other axis can hold the vertical coordinate
    A, B = np.array(_CORE_A), np.array(_CORE_B)
    sp = np.float64(_CORE_SP[0])
    with pytest.raises(ValueError, match=OUT_OF_RANGE):
        vertical_array.pressure_on_hybrid_levels(sp, A, B, output=output, vertical_dim=vertical_dim)


@pytest.mark.parametrize("vertical_dim", [0, -1])
def test_array_pressure_on_hybrid_levels_vertical_dim_1d_result(vertical_dim):
    # the valid values give the same 1D result
    A, B = np.array(_CORE_A), np.array(_CORE_B)
    sp = np.float64(_CORE_SP[0])
    ref = vertical_array.pressure_on_hybrid_levels(sp, A, B, vertical_dim=0)
    assert ref.ndim == 1
    r = vertical_array.pressure_on_hybrid_levels(sp, A, B, vertical_dim=vertical_dim)
    assert r.shape == ref.shape
    np.testing.assert_allclose(r, ref, rtol=0, atol=0)


@pytest.mark.parametrize("vertical_dim", [2, -3])
def test_array_pressure_on_hybrid_levels_vertical_dim_out_of_range_2d_result(vertical_dim):
    # a 1D sp gives a 2D result: only the axes it has can hold the vertical coordinate
    A, B = np.array(_CORE_A), np.array(_CORE_B)
    sp = np.array([_CORE_SP[0]])
    with pytest.raises(ValueError, match=OUT_OF_RANGE):
        vertical_array.pressure_on_hybrid_levels(sp, A, B, vertical_dim=vertical_dim)


@pytest.mark.parametrize("vertical_dim", [1, -1])
def test_array_pressure_on_hybrid_levels_vertical_dim_2d_result(vertical_dim):
    # the vertical axis is moved, not dropped
    A, B = np.array(_CORE_A), np.array(_CORE_B)
    sp = np.array([_CORE_SP[0]])
    ref = vertical_array.pressure_on_hybrid_levels(sp, A, B, vertical_dim=0)
    r = vertical_array.pressure_on_hybrid_levels(sp, A, B, vertical_dim=vertical_dim)
    assert r.shape == ref.shape[::-1]
    np.testing.assert_allclose(r, np.moveaxis(ref, 0, vertical_dim), rtol=0, atol=0)


def test_array_pressure_on_hybrid_levels_vertical_dim_1d_result_with_levels():
    # the same rule for a request for a subset of levels
    A, B = np.array(_CORE_A), np.array(_CORE_B)
    sp = np.float64(_CORE_SP[0])
    with pytest.raises(ValueError, match=OUT_OF_RANGE):
        vertical_array.pressure_on_hybrid_levels(sp, A, B, levels=[137], output="half", vertical_dim=1)


# --- _hybrid_subset: the level definition of the data must match the coefficients ---


def _subset_calls(t, q, sp, A, B):
    """The entry points which determine the hybrid level subset from the data shape."""
    return [
        lambda: vertical_array.relative_geopotential_thickness_on_hybrid_levels(t, q, sp, A, B),
        lambda: vertical_array.interpolate_hybrid_to_pressure_levels(t, [50000.0], sp, A, B),
    ]


@pytest.mark.parametrize("case", ["stacked", "column", "scalar"])
def test_array_hybrid_subset_coefficients_not_1d(case):
    t, q, zs, sp, A, B = _hybrid_inputs(2, None)
    if case == "stacked":
        A = B = np.stack([A, A], axis=1)
    elif case == "column":
        A = B = A.reshape(-1, 1)
    else:
        A = B = np.array(1.0)
    assert A.ndim != 1
    for call in _subset_calls(t, q, sp, A, B):
        with pytest.raises(ValueError, match="must be 1D arrays") as info:
            call()
        # a shape problem is not reported as a level numbering one
        assert "numbering" not in str(info.value)


@pytest.mark.parametrize("other", ["shorter", "column"])
def test_array_hybrid_subset_coefficients_mismatched_shape(other):
    t, q, zs, sp, A, B = _hybrid_inputs(2, None)
    # "column" has the same len() as A but a different shape
    B = B[:-1] if other == "shorter" else B.reshape(-1, 1)
    for call in _subset_calls(t, q, sp, A, B):
        match = "same shape" if other == "shorter" else "must be 1D arrays"
        with pytest.raises(ValueError, match=match):
            call()


@pytest.mark.parametrize("nlev_data,nlev_coeff", [(137, 60), (137, 1), (0, 138)])
def test_array_hybrid_subset_inconsistent_number_of_levels(nlev_data, nlev_coeff):
    t, q, zs, sp, A, B = _hybrid_inputs(2, None)
    t = t[:nlev_data]
    q = q[:nlev_data]
    A = A[:nlev_coeff]
    B = B[:nlev_coeff]
    for call in _subset_calls(t, q, sp, A, B):
        with pytest.raises(ValueError, match="Inconsistent number of levels") as info:
            call()
        # a shape problem is not reported as a level numbering one
        assert "numbering" not in str(info.value)
        assert "contiguous" not in str(info.value)


def test_array_hybrid_subset_bottom_levels():
    # fewer levels than the coefficients define are the bottom-most ones
    t, q, zs, sp, A, B = _hybrid_inputs(2, None)
    part = slice(-50, None)
    full = vertical_array.geopotential_on_hybrid_levels(t, q, zs, sp, A, B)
    sub = vertical_array.geopotential_on_hybrid_levels(t[part], q[part], zs, sp, A, B)
    assert sub.shape == t[part].shape
    np.testing.assert_allclose(sub, full[part], rtol=1e-12, atol=0)
