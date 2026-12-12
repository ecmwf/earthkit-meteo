# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

"""Hybrid level computations of the FieldList API on several horizontal columns.

The inputs hold several steps x members (6 columns), in a shuffled order and interleaved: the
fields of the columns are mixed and the levels of a column are in an arbitrary order. The expected
values are computed here from the definitions with plain numpy (not with the array functions).
"""

import datetime
import sys
from importlib import import_module

import numpy as np
import pytest

from earthkit.meteo import constants
from earthkit.meteo.utils.testing import NO_EKD

pytestmark = pytest.mark.skipif(NO_EKD, reason="EKD is not installed")

SHAPE = (2, 3)
GRID = np.arange(6.0).reshape(SHAPE)
LAT = np.array([[10.0, 10.0, 10.0], [20.0, 20.0, 20.0]])
LON = np.array([[0.0, 5.0, 10.0], [0.0, 5.0, 10.0]])
BASE = datetime.datetime(2018, 8, 1, 12)
HOURS = datetime.timedelta(hours=1)

STEPS = (0 * HOURS, 6 * HOURS, 12 * HOURS)
MEMBERS = (0, 1)
KEYS = [(s, m) for s in STEPS for m in MEMBERS]  # the index of a column is the position in KEYS

# hybrid levels with 4 full-levels (the half-levels 0..4); the top half-level has p=0
A = np.array([0.0, 2000.0, 4000.0, 1500.0, 0.0])
B = np.array([0.0, 0.0, 0.2, 0.7, 1.0])
NLEV = 4
# t and q are on the lowest 3 levels (a contiguous subset including the bottom one)
LEVELS = (2, 3, 4)


def _perm():
    # the columns in the order they appear in the data (shuffled)
    return [KEYS[i] for i in (3, 0, 5, 1, 4, 2)]


def _index(step, member):
    return KEYS.index((step, member))


def _field(level, variable, level_type, values, step, member, units="1"):
    from earthkit.data import Field

    return Field.from_components(
        values=np.asarray(values, dtype=float),
        parameter={"variable": variable, "units": units},
        vertical={"level": level, "level_type": level_type},
        geography={"latitudes": LAT, "longitudes": LON},
        time={"base_datetime": BASE, "step": step},
        ensemble={"member": member},
    )


def _fl(fields):
    from earthkit.data import FieldList

    return FieldList.from_fields(list(fields))


def _interleaved(columns):
    n = max(len(c) for c in columns)
    return [c[i] for i in range(n) for c in columns if i < len(c)]


def _profile_fl(variable, values, level_type="hybrid", levels=LEVELS, keys=None):
    """A FieldList with a profile for each column: columns interleaved, levels shuffled."""
    columns = []
    for i, (step, member) in enumerate(keys or _perm()):
        # the levels of the columns in a different order: rotated, and reversed for every other column
        r = i % len(levels)
        order = list(levels[r:] + levels[:r])
        if i % 2:
            order.reverse()
        columns.append([
            _field(lev, variable, level_type, values(_index(step, member), lev), step, member) for lev in order
        ])
    return _fl(_interleaved(columns))


def _single_fl(variable, values, keys, level_type="surface"):
    return _fl([_field(0, variable, level_type, values(_index(s, m)), s, m) for s, m in keys])


# values of the input fields: a different one for each column, level and grid point
def _sp_values(n):
    return 100000.0 + 1000.0 * n + 10.0 * GRID


def _zs_values(n):
    return 50.0 * (n + 1) + GRID


def _t_values(n, level):
    return 230.0 + 5.0 * n + 10.0 * level + 0.1 * GRID


def _q_values(n, level):
    return 1e-3 * (1 + level) * (1 + 0.1 * n) + 1e-5 * GRID


def _t():
    return _profile_fl("t", _t_values)


def _q():
    return _profile_fl("q", _q_values)


def _sp():
    # one sp for each column, in another order
    return _single_fl("sp", _sp_values, list(reversed(_perm())))


def _zs():
    # and in yet another one
    return _single_fl("z", _zs_values, KEYS)


# --------------------------------------------------------------------------------------
# reference computations from the definitions
# --------------------------------------------------------------------------------------


def _ref_pressure(sp, A=A, B=B, alpha_top=np.log(2.0)):
    """Pressure on the half- and full-levels, delta and alpha, as dicts by the model level number."""
    half = {k: A[k] + B[k] * sp for k in range(len(A))}
    full, delta, alpha = {}, {}, {}
    for k in range(1, len(A)):
        top, bot = half[k - 1], half[k]
        full[k] = 0.5 * (top + bot)
        if k == 1 and np.all(top <= 0.1):
            # the top of the atmosphere is at p=0
            delta[k] = np.log(bot / 0.1)
            alpha[k] = np.full_like(bot, alpha_top)
        else:
            delta[k] = np.log(bot / top)
            alpha[k] = 1.0 - top / (bot - top) * delta[k]
    return {"full": full, "half": half, "delta": delta, "alpha": alpha}


def _ref_thickness(n, levels=LEVELS):
    """Relative geopotential thickness for the levels (by level) of the column n."""
    ref = _ref_pressure(_sp_values(n))
    R = {k: constants.Rd + (constants.Rv - constants.Rd) * _q_values(n, k) for k in levels}
    res = {}
    for k in levels:
        res[k] = R[k] * _t_values(n, k) * ref["alpha"][k] + sum(
            R[j] * _t_values(n, j) * ref["delta"][j] for j in levels if j > k
        )
    return res


def _ref_geopotential(n, levels=LEVELS):
    return {k: v + _zs_values(n) for k, v in _ref_thickness(n, levels).items()}


def _ref_height(n, h_type, h_reference, levels=LEVELS):
    def geometric(z):
        gh = z / constants.g
        return constants.R_earth * gh / (constants.R_earth - gh)

    res = {}
    for k, thickness in _ref_thickness(n, levels).items():
        z = thickness + _zs_values(n)
        if h_reference == "sea":
            res[k] = geometric(z) if h_type == "geometric" else z / constants.g
        elif h_type == "geometric":
            res[k] = geometric(z) - geometric(_zs_values(n))
        else:
            res[k] = thickness / constants.g
    return res


def _check(out, variable, units, levels, ref, keys=None, level_type="hybrid"):
    """Check all the output fields: order, metadata and values.

    ``ref(n)`` returns the dict of the expected values of the column n by level.
    """
    keys = keys or _perm()
    assert len(out) == len(keys) * len(levels)
    i = 0
    for step, member in keys:
        for level in levels:
            f = out[i]
            i += 1
            where = f"field {i - 1} (step={step}, member={member}, level={level})"
            assert f.get("parameter.variable") == variable, where
            assert f.get("parameter.units") == units, where
            assert f.get("vertical.level_type") == level_type, where
            assert f.get("vertical.level") == level, where
            assert f.get("time.step") == step, where
            assert int(f.get("ensemble.member")) == member, where
            assert f.get("time.base_datetime") == BASE, where
            np.testing.assert_allclose(f.to_numpy(), ref(_index(step, member))[level], rtol=1e-12, err_msg=where)


# --------------------------------------------------------------------------------------
# pressure_on_hybrid_levels
# --------------------------------------------------------------------------------------

PARAMS = {
    "full": ("pres", "Pa"),
    "half": ("pres_half", "Pa"),
    "delta": ("hybrid_delta", "1"),
    "alpha": ("hybrid_alpha", "1"),
}

FULL = [1, 2, 3, 4]
HALF = [0, 1, 2, 3, 4]

# output, levels and the levels expected in each output
PRESSURE_CASES = [
    ("full", None, {"full": FULL}),
    ("half", None, {"half": HALF}),
    ("delta", None, {"delta": FULL}),
    ("alpha", None, {"alpha": FULL}),
    (["full"], None, {"full": FULL}),
    (["full", "half", "delta", "alpha"], None, {"full": FULL, "half": HALF, "delta": FULL, "alpha": FULL}),
    (("alpha", "full"), None, {"alpha": FULL, "full": FULL}),
    (["half", "alpha"], None, {"half": HALF, "alpha": FULL}),
    ("full", [2, 3, 4], {"full": [2, 3, 4]}),
    (["half", "delta"], [3, 4], {"half": [2, 3, 4], "delta": [3, 4]}),
    ("half", [0, 1, 2], {"half": [0, 1, 2]}),
    (["full", "half"], [4, 3, 2], {"full": [4, 3, 2], "half": [4, 3, 2, 1]}),
]


@pytest.mark.parametrize("output,levels,expected", PRESSURE_CASES)
def test_pressure_on_hybrid_levels_multicolumn(output, levels, expected):
    import earthkit.meteo.vertical.fieldlist as vertical

    sp = _sp()
    out = vertical.pressure_on_hybrid_levels(sp, A=A, B=B, levels=levels, output=output)

    # the columns are in the order of sp
    keys = list(reversed(_perm()))
    if len(expected) == 1:
        outs = [out]
    else:
        assert isinstance(out, tuple)
        outs = list(out)
    assert len(outs) == len(expected)

    for fl, (name, lev) in zip(outs, expected.items()):
        name = name.split("#")[0]
        variable, units = PARAMS[name]
        _check(fl, variable, units, lev, lambda n, name=name: _ref_pressure(_sp_values(n))[name], keys=keys)


def test_pressure_on_hybrid_levels_arpege_alpha_top():
    import earthkit.meteo.vertical.fieldlist as vertical

    out = vertical.pressure_on_hybrid_levels(_sp(), A=A, B=B, alpha_top="arpege", output="alpha")
    _check(
        out,
        "hybrid_alpha",
        "1",
        FULL,
        lambda n: _ref_pressure(_sp_values(n), alpha_top=1.0)["alpha"],
        keys=list(reversed(_perm())),
    )


def test_pressure_on_hybrid_levels_single_field_and_single_column():
    import earthkit.meteo.vertical.fieldlist as vertical

    step, member = STEPS[1], 1
    n = _index(step, member)
    sp = _field(0, "sp", "surface", _sp_values(n), step, member)
    for arg in (sp, _fl([sp])):
        p_full, alpha = vertical.pressure_on_hybrid_levels(arg, A=A, B=B, output=["full", "alpha"])
        _check(p_full, "pres", "Pa", FULL, lambda n: _ref_pressure(_sp_values(n))["full"], keys=[(step, member)])
        _check(alpha, "hybrid_alpha", "1", FULL, lambda n: _ref_pressure(_sp_values(n))["alpha"], keys=[(step, member)])


def test_pressure_on_hybrid_levels_every_sp_field_is_a_column():
    import earthkit.meteo.vertical.fieldlist as vertical

    # fields with the same metadata (or on different levels) are not an error: each one is a column
    f1 = _field(0, "sp", "surface", _sp_values(0), STEPS[0], 0)
    f2 = _field(0, "sp", "surface", _sp_values(1), STEPS[0], 0)
    out = vertical.pressure_on_hybrid_levels(_fl([f2, f1]), A=A, B=B, levels=[4])
    assert len(out) == 2
    for f, n in zip(out, (1, 0)):
        assert f.get("vertical.level") == 4
        np.testing.assert_allclose(f.to_numpy(), _ref_pressure(_sp_values(n))["full"][4], rtol=1e-12)


def test_pressure_on_hybrid_levels_errors():
    import earthkit.meteo.vertical.fieldlist as vertical

    with pytest.raises(ValueError, match='"sp" must be a Field or a FieldList'):
        vertical.pressure_on_hybrid_levels(None, A=A, B=B)
    with pytest.raises(ValueError, match='"sp" must be a Field or a FieldList'):
        vertical.pressure_on_hybrid_levels(1000.0, A=A, B=B)
    with pytest.raises(ValueError, match="at least one field"):
        vertical.pressure_on_hybrid_levels(_fl([]), A=A, B=B)
    with pytest.raises(ValueError, match="'level' is not supported"):
        vertical.pressure_on_hybrid_levels(_sp(), A=A, B=B, output=["full", "level"])
    with pytest.raises(ValueError, match="vertical key"):
        vertical.pressure_on_hybrid_levels(_sp(), A=A, B=B, column_keys=["vertical.level"])
    # A and B cannot be inferred from the metadata
    with pytest.raises(ValueError, match="could not be inferred"):
        vertical.pressure_on_hybrid_levels(_sp())
    with pytest.raises(ValueError, match="B must also be provided"):
        vertical.pressure_on_hybrid_levels(_sp(), A=A)


# --------------------------------------------------------------------------------------
# the other functions
# --------------------------------------------------------------------------------------


def test_relative_geopotential_thickness_on_hybrid_levels_multicolumn():
    import earthkit.meteo.vertical.fieldlist as vertical

    out = vertical.relative_geopotential_thickness_on_hybrid_levels(_t(), _q(), _sp(), A=A, B=B)
    _check(out, "rel_geopot_thick", "m2/s2", list(LEVELS), _ref_thickness)


def test_relative_geopotential_thickness_on_hybrid_levels_all_levels():
    import earthkit.meteo.vertical.fieldlist as vertical

    # all the levels including the top of the atmosphere (p=0)
    levels = (1, 2, 3, 4)
    t = _profile_fl("t", _t_values, levels=levels)
    q = _profile_fl("q", _q_values, levels=levels)
    out = vertical.relative_geopotential_thickness_on_hybrid_levels(t, q, _sp(), A=A, B=B)
    _check(out, "rel_geopot_thick", "m2/s2", list(levels), lambda n: _ref_thickness(n, levels))


def test_relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta_multicolumn():
    import earthkit.meteo.vertical.fieldlist as vertical

    def alpha_values(n, level):
        return _ref_pressure(_sp_values(n))["alpha"][level]

    def delta_values(n, level):
        return _ref_pressure(_sp_values(n))["delta"][level]

    # alpha and delta in other orders of the columns and levels
    keys = [_perm()[i] for i in (2, 4, 0, 5, 1, 3)]
    alpha = _profile_fl("hybrid_alpha", alpha_values, keys=keys)
    delta = _profile_fl("hybrid_delta", delta_values, keys=list(reversed(keys)))

    out = vertical.relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta(_t(), _q(), alpha, delta)
    _check(out, "rel_geopot_thick", "m2/s2", list(LEVELS), _ref_thickness)


def test_relative_geopotential_thickness_from_alpha_delta_of_pressure_on_hybrid_levels():
    import earthkit.meteo.vertical.fieldlist as vertical

    # the outputs of pressure_on_hybrid_levels (in the order of sp) are the inputs
    alpha, delta = vertical.pressure_on_hybrid_levels(_sp(), A=A, B=B, levels=list(LEVELS), output=["alpha", "delta"])
    out = vertical.relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta(_t(), _q(), alpha, delta)
    _check(out, "rel_geopot_thick", "m2/s2", list(LEVELS), _ref_thickness)


def test_geopotential_on_hybrid_levels_multicolumn():
    import earthkit.meteo.vertical.fieldlist as vertical

    out = vertical.geopotential_on_hybrid_levels(_t(), _q(), _zs(), _sp(), A=A, B=B)
    _check(out, "z", "m2/s2", list(LEVELS), _ref_geopotential)


@pytest.mark.parametrize(
    "h_type,h_reference,variable,units",
    [
        ("geometric", "ground", "h", "m"),
        ("geometric", "sea", "h", "m"),
        ("geopotential", "ground", "gh", "gpm"),
        ("geopotential", "sea", "gh", "gpm"),
    ],
)
def test_height_on_hybrid_levels_multicolumn(h_type, h_reference, variable, units):
    import earthkit.meteo.vertical.fieldlist as vertical

    out = vertical.height_on_hybrid_levels(_t(), _q(), _zs(), _sp(), A=A, B=B, h_type=h_type, h_reference=h_reference)
    _check(out, variable, units, list(LEVELS), lambda n: _ref_height(n, h_type, h_reference))


def test_height_on_hybrid_levels_default_is_geometric_above_ground():
    import earthkit.meteo.vertical.fieldlist as vertical

    out = vertical.height_on_hybrid_levels(_t(), _q(), _zs(), _sp(), A=A, B=B)
    _check(out, "h", "m", list(LEVELS), lambda n: _ref_height(n, "geometric", "ground"))


def test_height_on_hybrid_levels_invalid_h_type_and_reference():
    import earthkit.meteo.vertical.fieldlist as vertical

    with pytest.raises(ValueError, match="h_type"):
        vertical.height_on_hybrid_levels(_t(), _q(), _zs(), _sp(), A=A, B=B, h_type="other")
    with pytest.raises(ValueError, match="h_reference"):
        vertical.height_on_hybrid_levels(_t(), _q(), _zs(), _sp(), A=A, B=B, h_reference="other")


# zs is only optional where the computation does not use it
ZS_NEEDED = [("geometric", "ground"), ("geometric", "sea"), ("geopotential", "sea")]
ZS_REQUIRED = '"zs" must be provided unless "h_type" is "geopotential" and "h_reference" is "ground"'


def test_height_on_hybrid_levels_zs_none_when_unused():
    # zs is not used for the geopotential height above the ground: None is accepted
    import earthkit.meteo.vertical.fieldlist as vertical

    h_type, h_reference = "geopotential", "ground"
    kw = dict(A=A, B=B, h_type=h_type, h_reference=h_reference)
    out = vertical.height_on_hybrid_levels(_t(), _q(), None, _sp(), **kw)
    ref = vertical.height_on_hybrid_levels(_t(), _q(), _zs(), _sp(), **kw)

    _check(out, "gh", "gpm", list(LEVELS), lambda n: _ref_height(n, h_type, h_reference))
    assert len(out) == len(ref)
    for f, g in zip(out, ref):
        np.testing.assert_array_equal(f.to_numpy(), g.to_numpy())


@pytest.mark.parametrize("h_type,h_reference", ZS_NEEDED)
def test_height_on_hybrid_levels_zs_none_when_needed(h_type, h_reference):
    import earthkit.meteo.vertical.fieldlist as vertical

    with pytest.raises(ValueError, match=ZS_REQUIRED):
        vertical.height_on_hybrid_levels(_t(), _q(), None, _sp(), A=A, B=B, h_type=h_type, h_reference=h_reference)

    # the error is raised before the columns are matched: a missing column in q does not hide it
    q = _fl([f for f in _q() if (f.get("time.step"), int(f.get("ensemble.member"))) != (STEPS[1], 1)])
    with pytest.raises(ValueError, match=ZS_REQUIRED):
        vertical.height_on_hybrid_levels(_t(), q, None, _sp(), A=A, B=B, h_type=h_type, h_reference=h_reference)


# --------------------------------------------------------------------------------------
# the output template, the single column, column_keys
# --------------------------------------------------------------------------------------


def test_output_template_is_the_lowest_level_field_of_the_column():
    import earthkit.meteo.vertical.fieldlist as vertical

    t = _t()
    out = vertical.relative_geopotential_thickness_on_hybrid_levels(t, _q(), _sp(), A=A, B=B)
    # the metadata not set by the function comes from the lowest level field of the column
    for i, (step, member) in enumerate(_perm()):
        for j in range(len(LEVELS)):
            f = out[len(LEVELS) * i + j]
            assert f.get("time.step") == step
            assert int(f.get("ensemble.member")) == member
            np.testing.assert_array_equal(f.get("geography.latitudes"), LAT)
    # the fields of the input are not changed
    assert t[0].get("parameter.variable") == "t"
    assert set(t.get("vertical.level")) == set(LEVELS)


@pytest.mark.parametrize("level_order", [(4, 2, 3), (2, 3, 4), (4, 3, 2)])
def test_single_column(level_order):
    import earthkit.meteo.vertical.fieldlist as vertical

    step, member = STEPS[2], 1
    n = _index(step, member)

    def fl(variable, values):
        return _fl([_field(lev, variable, "hybrid", values(n, lev), step, member) for lev in level_order])

    t, q = fl("t", _t_values), fl("q", _q_values)
    sp = _field(0, "sp", "surface", _sp_values(n), step, member)
    zs = _fl([_field(0, "z", "surface", _zs_values(n), step, member)])

    keys = [(step, member)]
    out = vertical.relative_geopotential_thickness_on_hybrid_levels(t, q, sp, A=A, B=B)
    _check(out, "rel_geopot_thick", "m2/s2", list(LEVELS), _ref_thickness, keys=keys)
    out = vertical.geopotential_on_hybrid_levels(t, q, zs, sp, A=A, B=B)
    _check(out, "z", "m2/s2", list(LEVELS), _ref_geopotential, keys=keys)
    out = vertical.height_on_hybrid_levels(t, q, zs, sp, A=A, B=B, h_type="geopotential", h_reference="sea")
    _check(out, "gh", "gpm", list(LEVELS), lambda n: _ref_height(n, "geopotential", "sea"), keys=keys)


def test_a_column_of_the_result_is_the_result_of_the_column():
    import earthkit.meteo.vertical.fieldlist as vertical

    t, q, zs, sp = _t(), _q(), _zs(), _sp()
    out = vertical.geopotential_on_hybrid_levels(t, q, zs, sp, A=A, B=B)
    for i, (step, member) in enumerate(_perm()):
        sel = {"time.step": step, "ensemble.member": member}
        one = vertical.geopotential_on_hybrid_levels(t.sel(sel), q.sel(sel), zs.sel(sel), sp.sel(sel), A=A, B=B)
        assert len(one) == len(LEVELS)
        for j, f in enumerate(one):
            g = out[len(LEVELS) * i + j]
            assert g.get("vertical.level") == f.get("vertical.level")
            np.testing.assert_array_equal(g.to_numpy(), f.to_numpy())


def test_column_keys():
    import earthkit.meteo.vertical.fieldlist as vertical

    t, q, zs, sp = _t(), _q(), _zs(), _sp()

    # the keys identifying a column, all the other metadata is ignored
    keys = ["time.step", "ensemble.member"]
    out = vertical.height_on_hybrid_levels(t, q, zs, sp, A=A, B=B, column_keys=keys)
    _check(out, "h", "m", list(LEVELS), lambda n: _ref_height(n, "geometric", "ground"))

    # not enough keys: duplicate levels in a column of t
    with pytest.raises(ValueError, match="column_keys"):
        vertical.height_on_hybrid_levels(t, q, zs, sp, A=A, B=B, column_keys=["time.step"])
    # vertical keys are not allowed
    with pytest.raises(ValueError, match="vertical key"):
        vertical.height_on_hybrid_levels(t, q, zs, sp, A=A, B=B, column_keys=["vertical.level"])

    # the other functions accept them too
    out = vertical.relative_geopotential_thickness_on_hybrid_levels(t, q, sp, A=A, B=B, column_keys=keys)
    _check(out, "rel_geopot_thick", "m2/s2", list(LEVELS), _ref_thickness)
    out = vertical.geopotential_on_hybrid_levels(t, q, zs, sp, A=A, B=B, column_keys=keys)
    _check(out, "z", "m2/s2", list(LEVELS), _ref_geopotential)
    alpha, delta = vertical.pressure_on_hybrid_levels(
        sp, A=A, B=B, levels=list(LEVELS), output=["alpha", "delta"], column_keys=keys
    )
    out = vertical.relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta(
        t, q, alpha, delta, column_keys=keys
    )
    _check(out, "rel_geopot_thick", "m2/s2", list(LEVELS), _ref_thickness)


def test_several_parameters_in_a_fieldlist_with_column_keys():
    import earthkit.meteo.vertical.fieldlist as vertical

    # t of two members and the same sp (one step): the members are not in the key of the column,
    # each parameter is a column
    t1 = _profile_fl("t", _t_values, keys=[KEYS[0]])
    t2 = _profile_fl("t2", lambda n, lev: _t_values(n, lev) + 1.0, keys=[KEYS[0]])
    q1 = _profile_fl("q", _q_values, keys=[KEYS[0]])
    sp = _field(0, "sp", "surface", _sp_values(0), *KEYS[0])
    out = vertical.relative_geopotential_thickness_on_hybrid_levels(
        _fl(list(t1) + list(t2)), q1, sp, A=A, B=B, column_keys=["parameter.variable"]
    )
    assert len(out) == 2 * len(LEVELS)
    ref0 = _ref_thickness(0)
    for i, shift in enumerate((0.0, 1.0)):
        for j, level in enumerate(LEVELS):
            f = out[len(LEVELS) * i + j]
            assert f.get("vertical.level") == level
            # the metadata of the template: the temperature field of the column
            assert f.get("time.step") == KEYS[0][0]
            if shift == 0.0:
                np.testing.assert_allclose(f.to_numpy(), ref0[level], rtol=1e-12)
            else:
                assert not np.allclose(f.to_numpy(), ref0[level])


# --------------------------------------------------------------------------------------
# A and B from the metadata of the matched surface pressure field of each column
# --------------------------------------------------------------------------------------


def _patch_hybrid_parameters(monkeypatch):
    """Resolve A and B from the step and member of the surface pressure field, and record the calls."""
    module = import_module("earthkit.meteo.vertical.fieldlist.vertical")
    assert module is sys.modules["earthkit.meteo.vertical.fieldlist.vertical"]
    calls = []

    def column_AB(n):
        # A and B different for each column
        return A * (1.0 + 0.01 * n), B

    def fake(*args, A=None, B=None):
        calls.append(args)
        assert A is None and B is None
        sp = args[0]
        return column_AB(_index(sp.get("time.step"), int(sp.get("ensemble.member"))))

    monkeypatch.setattr(module, "get_hybrid_level_parameters", fake)
    return calls, column_AB


def test_pressure_on_hybrid_levels_ab_for_each_column(monkeypatch):
    import earthkit.meteo.vertical.fieldlist as vertical

    calls, column_AB = _patch_hybrid_parameters(monkeypatch)
    sp = _sp()
    out = vertical.pressure_on_hybrid_levels(sp)

    assert len(calls) == len(_perm())
    _check(
        out,
        "pres",
        "Pa",
        FULL,
        lambda n: _ref_pressure(_sp_values(n), *column_AB(n))["full"],
        keys=list(reversed(_perm())),
    )
    # the sp field of each column
    for args, (step, member) in zip(calls, reversed(_perm())):
        assert args[0].get("time.step") == step
        assert int(args[0].get("ensemble.member")) == member


def test_hybrid_functions_ab_for_each_column(monkeypatch):
    import earthkit.meteo.vertical.fieldlist as vertical

    calls, column_AB = _patch_hybrid_parameters(monkeypatch)
    t, q, zs, sp = _t(), _q(), _zs(), _sp()

    def thickness(n):
        ref = _ref_pressure(_sp_values(n), *column_AB(n))
        R = {k: constants.Rd + (constants.Rv - constants.Rd) * _q_values(n, k) for k in LEVELS}
        return {
            k: R[k] * _t_values(n, k) * ref["alpha"][k]
            + sum(R[j] * _t_values(n, j) * ref["delta"][j] for j in LEVELS if j > k)
            for k in LEVELS
        }

    out = vertical.relative_geopotential_thickness_on_hybrid_levels(t, q, sp)
    _check(out, "rel_geopot_thick", "m2/s2", list(LEVELS), thickness)
    assert len(calls) == len(_perm())
    # the matched sp field of the column and the fields of the column of t
    for args, (step, member) in zip(calls, _perm()):
        assert args[0].get("parameter.variable") == "sp"
        assert args[0].get("time.step") == step
        assert int(args[0].get("ensemble.member")) == member
        assert sorted(args[1].get("vertical.level")) == list(LEVELS)
        assert set(args[1].get("parameter.variable")) == {"t"}
        assert set(args[1].get("time.step")) == {step}
        assert set(int(m) for m in args[1].get("ensemble.member")) == {member}

    calls.clear()
    out = vertical.geopotential_on_hybrid_levels(t, q, zs, sp)
    _check(out, "z", "m2/s2", list(LEVELS), lambda n: {k: v + _zs_values(n) for k, v in thickness(n).items()})
    assert len(calls) == len(_perm())

    # A and B given are used for all the columns
    calls.clear()
    monkeypatch.setattr(
        import_module("earthkit.meteo.vertical.fieldlist.vertical"),
        "get_hybrid_level_parameters",
        lambda *args, A=None, B=None: (A, B),
    )
    out = vertical.geopotential_on_hybrid_levels(t, q, zs, sp, A=A, B=B)
    _check(out, "z", "m2/s2", list(LEVELS), _ref_geopotential)


def test_ab_from_the_metadata_of_a_grib_sp_for_several_columns():
    # sp and the model levels from GRIB (they hold the A and B coefficients): not given
    import earthkit.data as ekd

    import earthkit.meteo.vertical.fieldlist as vertical
    from earthkit.meteo.utils import testing

    ds = ekd.from_source("file", testing.get_test_data("tq_ml137.grib2", "test-data")).to_fieldlist()
    sp = ds.sel({"parameter.variable": "lnsp", "vertical.level": 1})[0]
    sp = sp.set(values=np.exp(sp.values))

    # two surface pressure fields for the same grid: both give the A and B of the file
    out = vertical.pressure_on_hybrid_levels(_fl([sp, sp]), levels=[136, 137], output="full")
    assert len(out) == 4
    assert out.get("vertical.level") == [136, 137, 136, 137]
    ref = vertical.pressure_on_hybrid_levels(sp, levels=[136, 137], output="full")
    for i in range(4):
        np.testing.assert_array_equal(out[i].to_numpy(), ref[i % 2].to_numpy())


# --------------------------------------------------------------------------------------
# A and B are inferred for every column, before any column is computed
# --------------------------------------------------------------------------------------

# the six hybrid functions which can infer A and B: the call without A and B, the array function
# computing one column and the (step, member) keys of the columns, in the order they are computed
HYBRID_AB_FUNCTIONS = {
    "pressure": (
        lambda v, t, q, zs, sp, **kw: v.pressure_on_hybrid_levels(sp, **kw),
        "pressure_on_hybrid_levels",
        lambda: list(reversed(_perm())),
    ),
    "thickness": (
        lambda v, t, q, zs, sp, **kw: v.relative_geopotential_thickness_on_hybrid_levels(t, q, sp, **kw),
        "relative_geopotential_thickness_on_hybrid_levels",
        _perm,
    ),
    "geopotential": (
        lambda v, t, q, zs, sp, **kw: v.geopotential_on_hybrid_levels(t, q, zs, sp, **kw),
        "geopotential_on_hybrid_levels",
        _perm,
    ),
    "height": (
        lambda v, t, q, zs, sp, **kw: v.height_on_hybrid_levels(t, q, zs, sp, **kw),
        "height_on_hybrid_levels",
        _perm,
    ),
    "interpolate_p": (
        lambda v, t, q, zs, sp, **kw: v.interpolate_hybrid_to_pressure_levels(t, [30000.0], sp, **kw),
        "interpolate_hybrid_to_pressure_levels",
        _perm,
    ),
    "interpolate_h": (
        lambda v, t, q, zs, sp, **kw: v.interpolate_hybrid_to_height_levels(t, [500.0], t, q, zs, sp, **kw),
        "interpolate_hybrid_to_height_levels",
        _perm,
    ),
}


@pytest.mark.parametrize("function", HYBRID_AB_FUNCTIONS)
def test_ab_inferred_before_any_computation(monkeypatch, function):
    # the last column has a surface pressure field whose A and B cannot be inferred (no usable
    # NV/pv metadata): the error is raised when the coefficients of every column have been
    # inferred, and before any column is computed
    call, array_function, columns = HYBRID_AB_FUNCTIONS[function]
    import earthkit.meteo.vertical.fieldlist as vertical

    module = import_module("earthkit.meteo.vertical.fieldlist.vertical")
    order = columns()
    bad = order[-1]
    ok_AB = (A, B)

    inferred = []

    def fake_AB(*args, A=None, B=None):
        # the test fields hold no coefficients: the inference of a column whose surface pressure
        # field does not provide them is made here, and fails for the last column
        sp = args[0]
        key = (sp.get("time.step"), int(sp.get("ensemble.member")))
        if key == bad:
            raise ValueError("A and B parameters could not be inferred from the input fields.")
        inferred.append(key)
        return ok_AB

    computed = []
    real_array_function = getattr(module.array, array_function)

    def spy(*args, **kwargs):
        computed.append(args)
        return real_array_function(*args, **kwargs)

    monkeypatch.setattr(module, "get_hybrid_level_parameters", fake_AB)
    monkeypatch.setattr(module.array, array_function, spy)

    with pytest.raises(ValueError, match="could not be inferred"):
        call(vertical, _t(), _q(), _zs(), _sp())

    # the inference was made for every column, in the order of the columns, and no column was
    # computed before the error of the last one
    assert inferred == order[:-1]
    assert computed == []


def test_ab_metadata_parsed_once_per_source(monkeypatch):
    # the coefficients of a surface pressure field shared by several columns are parsed once
    import earthkit.data as ekd

    import earthkit.meteo.vertical.fieldlist as vertical
    from earthkit.meteo.utils import testing

    module = import_module("earthkit.meteo.vertical.fieldlist.vertical")

    ds = ekd.from_source("file", testing.get_test_data("tq_ml137.grib2", "test-data")).to_fieldlist()
    sp = ds.sel({"parameter.variable": "lnsp", "vertical.level": 1})[0]
    sp = sp.set(values=np.exp(sp.values))

    parsed = []
    real = module.hybrid_level_parameters_from_fieldlist

    def spy(*args):
        parsed.append(args)
        return real(*args)

    monkeypatch.setattr(module, "hybrid_level_parameters_from_fieldlist", spy)

    # two columns sharing the same surface pressure field
    out = vertical.pressure_on_hybrid_levels(_fl([sp, sp]), levels=[136, 137], output="full")
    assert len(out) == 4
    # the NV/pv metadata of the field is parsed once, not once per column
    assert len(parsed) == 1

    ref = vertical.pressure_on_hybrid_levels(sp, levels=[136, 137], output="full")
    for i in range(4):
        np.testing.assert_array_equal(out[i].to_numpy(), ref[i % 2].to_numpy())


@pytest.mark.parametrize("levels", [None, [1]])
def test_ab_malformed_metadata_before_any_computation(monkeypatch, levels):
    # the A and B inferred from the metadata of a surface pressure field go through the same
    # checks as in get_hybrid_level_parameters: the last column, whose NV/pv metadata gives
    # coefficients of unequal lengths (NV=5 with 5 pv values), fails BEFORE any column is
    # computed, also when the requested levels would not show the malformed coefficients
    module = import_module("earthkit.meteo.vertical.fieldlist.vertical")
    import earthkit.meteo.vertical.fieldlist as vertical

    order = list(reversed(_perm()))  # the columns of pressure_on_hybrid_levels, in order
    bad = order[-1]
    # the coefficients of a field with NV=5 and 5 pv values, sliced as the metadata parser does
    pv = [0.0, 100.0, 1.0, 0.5, 1.0]
    malformed = (np.array(pv[:2]), np.array(pv[2:]))

    parsed = []

    def fake_from(*args):
        # the metadata parser, run on the surface pressure field of a column: the last column
        # behaves like a field with malformed coefficients (A and B of different lengths)
        sp = args[0]
        key = (sp.get("time.step"), int(sp.get("ensemble.member")))
        parsed.append(key)
        return malformed if key == bad else (A, B)

    computed = []
    real = module.array.pressure_on_hybrid_levels

    def spy(*args, **kwargs):
        computed.append(args)
        return real(*args, **kwargs)

    monkeypatch.setattr(module, "hybrid_level_parameters_from_fieldlist", fake_from)
    monkeypatch.setattr(module.array, "pressure_on_hybrid_levels", spy)

    with pytest.raises(ValueError, match="A and B must have the same length"):
        vertical.pressure_on_hybrid_levels(_sp(), levels=levels)

    # the coefficients of every column were checked, in the order of the columns, and no
    # column was computed before the error of the malformed one
    assert parsed == order
    assert computed == []


# --------------------------------------------------------------------------------------
# errors: missing and ambiguous sp and zs
# --------------------------------------------------------------------------------------

SURFACE_FUNCTIONS = {
    "thickness": (lambda v, t, q, zs, sp, **kw: v.relative_geopotential_thickness_on_hybrid_levels(t, q, sp, **kw)),
    "geopotential": (lambda v, t, q, zs, sp, **kw: v.geopotential_on_hybrid_levels(t, q, zs, sp, **kw)),
    "height": (lambda v, t, q, zs, sp, **kw: v.height_on_hybrid_levels(t, q, zs, sp, **kw)),
}


@pytest.mark.parametrize("function", SURFACE_FUNCTIONS)
def test_missing_sp_for_a_column(function):
    import earthkit.meteo.vertical.fieldlist as vertical

    call = SURFACE_FUNCTIONS[function]
    sp = _fl([f for f in _sp() if (f.get("time.step"), int(f.get("ensemble.member"))) != (STEPS[1], 1)])
    with pytest.raises(ValueError, match=r'"sp" holds 5 field sets.*has no matching field set'):
        call(vertical, _t(), _q(), _zs(), sp, A=A, B=B)


@pytest.mark.parametrize("function", SURFACE_FUNCTIONS)
def test_ambiguous_sp_for_a_column(function):
    import earthkit.meteo.vertical.fieldlist as vertical

    call = SURFACE_FUNCTIONS[function]
    extra = _field(0, "sp", "surface", _sp_values(0) + 1.0, STEPS[0], 0)
    sp = _fl(list(_sp()) + [extra])
    with pytest.raises(ValueError, match=r'"sp" must contain exactly one field for each data column'):
        call(vertical, _t(), _q(), _zs(), sp, A=A, B=B)


@pytest.mark.parametrize("function", ["geopotential", "height"])
def test_missing_and_ambiguous_zs(function):
    import earthkit.meteo.vertical.fieldlist as vertical

    call = SURFACE_FUNCTIONS[function]
    zs = _fl([f for f in _zs() if (f.get("time.step"), int(f.get("ensemble.member"))) != (STEPS[2], 0)])
    with pytest.raises(ValueError, match=r'"zs" holds 5 field sets.*has no matching field set'):
        call(vertical, _t(), _q(), zs, _sp(), A=A, B=B)

    extra = _field(0, "z", "surface", _zs_values(0) + 1.0, STEPS[0], 0)
    zs = _fl(list(_zs()) + [extra])
    with pytest.raises(ValueError, match=r'"zs" must contain exactly one field for each data column'):
        call(vertical, _t(), _q(), zs, _sp(), A=A, B=B)

    # a profile is not a surface field
    with pytest.raises(ValueError, match=r'"zs" must contain single-level fields'):
        call(vertical, _t(), _q(), _q(), _sp(), A=A, B=B)


@pytest.mark.parametrize("function", SURFACE_FUNCTIONS)
def test_sp_and_zs_not_given(function):
    import earthkit.meteo.vertical.fieldlist as vertical

    call = SURFACE_FUNCTIONS[function]
    with pytest.raises(ValueError, match='"sp" must be a Field or a FieldList'):
        call(vertical, _t(), _q(), _zs(), None, A=A, B=B)
    if function == "height":
        # zs is optional only for the geopotential height above the ground, and this is the default
        with pytest.raises(ValueError, match=ZS_REQUIRED):
            call(vertical, _t(), _q(), None, _sp(), A=A, B=B)
    elif function == "geopotential":
        # the geopotential on hybrid levels always uses zs
        with pytest.raises(ValueError, match='"zs" must be a Field or a FieldList'):
            call(vertical, _t(), _q(), None, _sp(), A=A, B=B)
    if function != "thickness":
        with pytest.raises(ValueError, match='"zs" must be a Field or a FieldList'):
            call(vertical, _t(), _q(), 10.0, _sp(), A=A, B=B)


@pytest.mark.parametrize("function", SURFACE_FUNCTIONS)
def test_ab_not_available(function):
    import earthkit.meteo.vertical.fieldlist as vertical

    call = SURFACE_FUNCTIONS[function]
    with pytest.raises(ValueError, match="could not be inferred"):
        call(vertical, _t(), _q(), _zs(), _sp())
    with pytest.raises(ValueError, match="A must also be provided"):
        call(vertical, _t(), _q(), _zs(), _sp(), B=B)


@pytest.mark.parametrize("function", SURFACE_FUNCTIONS)
def test_partner_profiles_not_matching(function):
    import earthkit.meteo.vertical.fieldlist as vertical

    call = SURFACE_FUNCTIONS[function]
    # q misses a column
    q = _fl([f for f in _q() if (f.get("time.step"), int(f.get("ensemble.member"))) != (STEPS[1], 1)])
    with pytest.raises(ValueError, match=r'"q" holds 5 columns.*has no matching column'):
        call(vertical, _t(), q, _zs(), _sp(), A=A, B=B)

    # q on other levels
    q = _profile_fl("q", _q_values, levels=(1, 2, 3))
    with pytest.raises(ValueError, match=r'Levels of "q"'):
        call(vertical, _t(), q, _zs(), _sp(), A=A, B=B)

    # q not given
    with pytest.raises(ValueError, match='"q" must be a Field or a FieldList'):
        call(vertical, _t(), None, _zs(), _sp(), A=A, B=B)


def test_alpha_delta_not_matching():
    import earthkit.meteo.vertical.fieldlist as vertical

    def values(n, level):
        return _ref_pressure(_sp_values(n))["alpha"][level]

    alpha = _profile_fl("hybrid_alpha", values)
    delta = _fl([
        f
        for f in _profile_fl("hybrid_delta", values)
        if f.get("vertical.level") != 3 or f.get("time.step") != 0 * HOURS
    ])
    with pytest.raises(ValueError, match=r'"delta" must contain 3 fields'):
        vertical.relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta(_t(), _q(), alpha, delta)
    with pytest.raises(ValueError, match='"alpha" must be a Field or a FieldList'):
        vertical.relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta(_t(), _q(), None, alpha)
    with pytest.raises(ValueError, match="at least one field"):
        vertical.relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta(_fl([]), _q(), alpha, alpha)
