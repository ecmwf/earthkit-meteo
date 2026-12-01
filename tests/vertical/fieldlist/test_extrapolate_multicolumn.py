# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

"""Extrapolation below the surface (FieldList API) on several horizontal columns and target pressures.

The inputs hold several steps x members (6 columns), in a shuffled order, a different one for each
input. The expected values are computed here from the definitions (FULL-POS scheme) with plain
python scalars, not with the array functions.
"""

import datetime
import math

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

FUNCS = {
    "temperature": ("extrapolate_temperature_to_pressure_levels_below_surface", "t", "K"),
    "geopotential": ("extrapolate_geopotential_to_pressure_levels_below_surface", "z", "m2/s2"),
}
KINDS = list(FUNCS)

# surface heights (m) cover both lapse rate regimes of the scheme and the three ranges of h
H0 = np.array([[100.0, 1500.0, 1990.0], [2200.0, 2600.0, 3000.0]])


def _order(i):
    # the columns in different shuffled orders
    orders = {
        0: (3, 0, 5, 1, 4, 2),
        1: (2, 4, 0, 5, 1, 3),
        2: (5, 1, 3, 0, 2, 4),
    }
    return [KEYS[j] for j in orders[i]]


def _index(step, member):
    return KEYS.index((step, member))


def _t(n):
    return 270.0 + 2.0 * n + 3.0 * GRID


def _h(n):
    return H0 + 20.0 * n


def _p(n):
    return 101325.0 * np.exp(-_h(n) / 8000.0)


def _field(variable, units, values, step, member, level_type="surface", level=0):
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


def _singles(variable, units, values, keys):
    return _fl(_field(variable, units, values(_index(s, m)), s, m) for s, m in keys)


def _t_fl(keys=None):
    return _singles("t", "K", _t, keys or _order(0))


def _h_fl(keys=None):
    return _singles("h", "m", _h, keys or _order(1))


def _p_fl(keys=None):
    return _singles("sp", "Pa", _p, keys or _order(2))


def _target_counts(n):
    return 1 + n % 3


def _target_values(n, k):
    # target pressures (Pa) that differ from point to point, column to column and level to level
    return 100000.0 + 5000.0 * k + 500.0 * n + 100.0 * GRID


def _target_fl(keys=None):
    """Target fields of the columns: the columns are interleaved, the targets are in a descending k order."""
    columns = []
    for step, member in keys or _order(2):
        n = _index(step, member)
        columns.append([
            _field("tgt", "Pa", _target_values(n, k), step, member) for k in reversed(range(_target_counts(n)))
        ])
    size = max(len(c) for c in columns)
    return _fl(c[i] for i in range(size) for c in columns if i < len(c))


# --------------------------------------------------------------------------------------
# reference computations
# --------------------------------------------------------------------------------------


def _ref_point(kind, t, h, p, target):
    g, rd, gamma_std = constants.g, constants.Rd, constants.standard_lapse_rate
    log_p = math.log(target / p)
    if kind == "temperature":
        t0 = t + gamma_std * h
        t0_min = min(t0, 298.0)
        t0_prime = t0_min if h > 2500.0 else 0.5 * t0_min + 0.5 * t0
        gamma = gamma_std if h < 2000.0 else max(t0_prime - t, 0.0) / h
        y = gamma * rd / g * log_p
        return t * (1.0 + y + y**2 / 2.0 + y**3 / 6.0)
    y = gamma_std * rd / g * log_p
    return h * g - rd * t * log_p * (1.0 + y / 2.0 + y**2 / 6.0)


def _ref(kind, n, target, h=None, p=None):
    """The reference for the column n at a target pressure (a number or an array like GRID)."""
    h = _h(n) if h is None else h
    p = _p(n) if p is None else p
    t, h, p, target = np.broadcast_arrays(_t(n), h, p, target)
    out = np.empty(SHAPE)
    for idx in np.ndindex(SHAPE):
        out[idx] = _ref_point(kind, t[idx], h[idx], p[idx], target[idx])
    return out


# --------------------------------------------------------------------------------------
# checks
# --------------------------------------------------------------------------------------


def _check(out, expected, kind):
    """Check all the output fields: order, metadata and values.

    ``expected`` is a list with an item for each column in the expected order of the output:
    (step, member, [(level_pa, values), ...]) with the levels in the expected order.
    """
    from earthkit.data import FieldList

    _, variable, units = FUNCS[kind]
    assert isinstance(out, FieldList)
    assert len(out) == sum(len(levels) for _, _, levels in expected)
    i = 0
    for step, member, levels in expected:
        for level, values in levels:
            f = out[i]
            where = f"field {i} (step={step}, member={member}, level={level})"
            i += 1
            assert f.get("parameter.variable") == variable, where
            assert f.get("parameter.units") == units, where
            assert f.get("vertical.level_type") == "pressure", where
            assert f.get("vertical.level") == pytest.approx(level / 100.0, rel=1e-12), where
            assert f.vertical.level(units="Pa") == pytest.approx(level, rel=1e-12), where
            assert f.get("time.step") == step, where
            assert int(f.get("ensemble.member")) == member, where
            assert f.get("time.base_datetime") == BASE, where
            np.testing.assert_allclose(f.get("geography.latitudes"), LAT, err_msg=where)
            np.testing.assert_allclose(f.get("geography.longitudes"), LON, err_msg=where)
            assert f.to_numpy().shape == SHAPE, where
            np.testing.assert_allclose(f.to_numpy(), values, rtol=1e-10, err_msg=where)


def _expected(kind, levels, keys=None, h=None, p=None):
    """The expected items of ``_check`` for numbers as target levels (Pa), columns in ``keys``."""
    return [
        (
            s,
            m,
            [
                (level, _ref(kind, _index(s, m), level, None if h is None else h(_index(s, m)), p and p(_index(s, m))))
                for level in levels
            ],
        )
        for s, m in (keys or _order(0))
    ]


# --------------------------------------------------------------------------------------
# targets: number, list, array, FieldList
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "target_p",
    [
        [105000.0, 90000.0, 110000.0],
        np.array([105000.0, 90000.0, 110000.0]),
        [105000, 90000, 110000],
        (105000.0, 90000.0, 110000.0),
    ],
    ids=["list", "array", "int_list", "tuple"],
)
def test_extrapolate_several_levels_multicolumn(kind, target_p):
    import earthkit.meteo.vertical.fieldlist as vertical

    out = getattr(vertical, FUNCS[kind][0])(_t_fl(), _h_fl(), _p_fl(), target_p)

    # columns in the order of t_sfc, the targets in the given order (not sorted)
    _check(out, _expected(kind, [105000.0, 90000.0, 110000.0]), kind)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize("target_p", [105000.0, 105000, np.float64(105000.0), np.array(105000.0), [105000.0]])
def test_extrapolate_one_level_multicolumn(kind, target_p):
    import earthkit.meteo.vertical.fieldlist as vertical

    out = getattr(vertical, FUNCS[kind][0])(_t_fl(), _h_fl(), _p_fl(), target_p)

    _check(out, _expected(kind, [105000.0]), kind)


@pytest.mark.parametrize("kind", KINDS)
def test_extrapolate_fieldlist_targets_multicolumn(kind):
    import earthkit.meteo.vertical.fieldlist as vertical

    out = getattr(vertical, FUNCS[kind][0])(_t_fl(), _h_fl(), _p_fl(), _target_fl())

    # the targets of a column are paired by the metadata, in the order of the FieldList (descending k);
    # the level is the first value of the target field
    expected = []
    for s, m in _order(0):
        n = _index(s, m)
        levels = []
        for k in reversed(range(_target_counts(n))):
            target = _target_values(n, k)
            levels.append((target[0, 0], _ref(kind, n, target)))
        expected.append((s, m, levels))
    assert sorted(len(levels) for _, _, levels in expected) == [1, 1, 2, 2, 3, 3]
    _check(out, expected, kind)


@pytest.mark.parametrize("kind", KINDS)
def test_extrapolate_single_field_target_is_reused(kind):
    import earthkit.meteo.vertical.fieldlist as vertical

    target = _field("tgt", "Pa", 105000.0 + 100.0 * GRID, STEPS[0], MEMBERS[0])
    out = getattr(vertical, FUNCS[kind][0])(_t_fl(), _h_fl(), _p_fl(), target)

    values = 105000.0 + 100.0 * GRID
    expected = [(s, m, [(105000.0, _ref(kind, _index(s, m), values))]) for s, m in _order(0)]
    _check(out, expected, kind)


# --------------------------------------------------------------------------------------
# h_sfc and p_sfc: matched by metadata, a single field or a number is reused
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_extrapolate_h_p_in_other_orders(kind):
    import earthkit.meteo.vertical.fieldlist as vertical

    # h and p in an order different from t: they are paired by the metadata, not by the position
    for h_keys, p_keys in [(_order(1), _order(2)), (_order(2), _order(0)), (_order(0), _order(1))]:
        out = getattr(vertical, FUNCS[kind][0])(_t_fl(), _h_fl(h_keys), _p_fl(p_keys), [105000.0, 95000.0])
        _check(out, _expected(kind, [105000.0, 95000.0]), kind)


@pytest.mark.parametrize("kind", KINDS)
def test_extrapolate_h_p_single_field_reused(kind):
    import earthkit.meteo.vertical.fieldlist as vertical

    h = _field("h", "m", _h(2), STEPS[1], MEMBERS[0])
    p = _field("sp", "Pa", _p(3), STEPS[2], MEMBERS[1])
    out = getattr(vertical, FUNCS[kind][0])(_t_fl(), h, p, [105000.0, 95000.0])

    expected = _expected(kind, [105000.0, 95000.0], h=lambda n: _h(2), p=lambda n: _p(3))
    _check(out, expected, kind)

    # a FieldList with one field is also reused
    out = getattr(vertical, FUNCS[kind][0])(_t_fl(), _fl([h]), _fl([p]), [105000.0, 95000.0])
    _check(out, expected, kind)


@pytest.mark.parametrize("kind", KINDS)
def test_extrapolate_h_p_numbers(kind):
    import earthkit.meteo.vertical.fieldlist as vertical

    out = getattr(vertical, FUNCS[kind][0])(_t_fl(), 1200.0, 90000.0, [105000.0, 95000.0])

    expected = _expected(kind, [105000.0, 95000.0], h=lambda n: 1200.0, p=lambda n: 90000.0)
    _check(out, expected, kind)

    # one of them a number, the other one fields
    out = getattr(vertical, FUNCS[kind][0])(_t_fl(), 1200.0, _p_fl(), [105000.0, 95000.0])
    _check(out, _expected(kind, [105000.0, 95000.0], h=lambda n: 1200.0), kind)


@pytest.mark.parametrize("kind", KINDS)
def test_extrapolate_column_keys(kind):
    import earthkit.meteo.vertical.fieldlist as vertical

    func = getattr(vertical, FUNCS[kind][0])

    # h and p with a field for each step only: reused for the members with column_keys=["time.step"]
    h = _fl(_field("h", "m", _h(_index(s, 0)), s, 0) for s in reversed(STEPS))
    p = _fl(_field("sp", "Pa", _p(_index(s, 0)), s, 0) for s in STEPS)
    out = func(_t_fl(), h, p, [105000.0, 95000.0], column_keys=["time.step"])
    expected = _expected(
        kind,
        [105000.0, 95000.0],
        h=lambda n: _h(_index(KEYS[n][0], 0)),
        p=lambda n: _p(_index(KEYS[n][0], 0)),
    )
    _check(out, expected, kind)

    # all the keys given: the same as the default
    out = func(
        _t_fl(),
        _h_fl(),
        _p_fl(),
        _target_fl(),
        column_keys=["time.step", "ensemble.member"],
    )
    default = func(_t_fl(), _h_fl(), _p_fl(), _target_fl())
    assert len(out) == len(default)
    for a, b in zip(out, default):
        np.testing.assert_allclose(a.to_numpy(), b.to_numpy())
        assert a.get("vertical.level") == b.get("vertical.level")

    # without the members the h fields do not identify a column of t
    with pytest.raises(ValueError, match=r"h_sfc.*exactly one field"):
        func(_t_fl(), _h_fl(), _p_fl(), 105000.0, column_keys=["time.step"])

    with pytest.raises(ValueError, match="vertical"):
        func(_t_fl(), _h_fl(), _p_fl(), 105000.0, column_keys=["vertical.level"])


# --------------------------------------------------------------------------------------
# return type
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_extrapolate_return_type(kind):
    from earthkit.data import Field, FieldList

    import earthkit.meteo.vertical.fieldlist as vertical

    func = getattr(vertical, FUNCS[kind][0])
    t = _field("t", "K", _t(0), STEPS[0], MEMBERS[0])
    h = _field("h", "m", _h(0), STEPS[0], MEMBERS[0])
    p = _field("sp", "Pa", _p(0), STEPS[0], MEMBERS[0])

    # a single field and a single number: a Field
    for target in (105000.0, 105000, np.float64(105000.0), np.array(105000.0)):
        out = func(t, h, p, target)
        assert isinstance(out, Field)
        assert out.get("vertical.level") == 1050.0
        np.testing.assert_allclose(out.values.reshape(SHAPE), _ref(kind, 0, 105000.0), rtol=1e-10)

    # anything else: a FieldList
    for target in ([105000.0], np.array([105000.0]), [105000.0, 100000.0], _target_fl()[:1]):
        out = func(t, h, p, target)
        assert isinstance(out, FieldList)
    assert len(func(t, h, p, [105000.0])) == 1
    assert len(func(t, h, p, [105000.0, 100000.0])) == 2
    assert isinstance(func(_fl([t]), h, p, 105000.0), FieldList)
    assert isinstance(func(_fl([t]), _fl([h]), _fl([p]), 105000.0), FieldList)

    out = func(t, h, p, [105000.0, 100000.0])
    _check(out, [(STEPS[0], MEMBERS[0], [(lev, _ref(kind, 0, lev)) for lev in (105000.0, 100000.0)])], kind)


# --------------------------------------------------------------------------------------
# errors
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("kind", KINDS)
def test_extrapolate_h_p_mismatch_errors(kind):
    import earthkit.meteo.vertical.fieldlist as vertical

    func = getattr(vertical, FUNCS[kind][0])

    # a column of t without h or p
    with pytest.raises(ValueError, match="h_sfc"):
        func(_t_fl(), _h_fl(_order(1)[:-1]), _p_fl(), 105000.0)
    with pytest.raises(ValueError, match="p_sfc"):
        func(_t_fl(), _h_fl(), _p_fl(_order(2)[:-1]), 105000.0)

    # several fields for a column, identical or not
    h = _h_fl()
    with pytest.raises(ValueError, match=r"h_sfc.*exactly one field"):
        func(_t_fl(), _fl(list(h) + [h[0]]), _p_fl(), 105000.0)
    with pytest.raises(ValueError, match=r"p_sfc.*exactly one field"):
        func(_t_fl(), _h_fl(), _fl(list(_p_fl()) + [_field("sp", "Pa", _p(0) + 1.0, *KEYS[0])]), 105000.0)

    # not fields or numbers
    with pytest.raises(ValueError, match="h_sfc"):
        func(_t_fl(), "a", _p_fl(), 105000.0)


@pytest.mark.parametrize("kind", KINDS)
def test_extrapolate_duplicate_identical_h_p_fields(kind):
    import earthkit.meteo.vertical.fieldlist as vertical

    func = getattr(vertical, FUNCS[kind][0])
    t = _field("t", "K", _t(0), *KEYS[0])
    h = _field("h", "m", _h(0), *KEYS[0])
    p = _field("sp", "Pa", _p(0), *KEYS[0])
    t_sfc = _fl([t, _field("t", "K", _t(0) + 1.0, *KEYS[0])])

    with pytest.raises(ValueError, match=r"h_sfc.*exactly one field.*identical"):
        func(t_sfc, _fl([h, h]), p, 105000.0)
    with pytest.raises(ValueError, match=r"p_sfc.*exactly one field.*identical"):
        func(t_sfc, h, _fl([p, p]), 105000.0)


@pytest.mark.parametrize("kind", KINDS)
def test_extrapolate_target_mismatch_errors(kind):
    import earthkit.meteo.vertical.fieldlist as vertical

    func = getattr(vertical, FUNCS[kind][0])

    # targets of a column are missing
    target = _target_fl(_order(2)[:-1])
    with pytest.raises(ValueError, match="target_p"):
        func(_t_fl(), _h_fl(), _p_fl(), target)


@pytest.mark.parametrize("kind", KINDS)
@pytest.mark.parametrize(
    "target_p",
    [[], np.array([]), [[105000.0, 100000.0]], np.ones((2, 2)), "a", None, ["a", "b"], [True]],
    ids=["empty_list", "empty_array", "2d_list", "2d_array", "string", "none", "list_of_str", "bool"],
)
def test_extrapolate_invalid_target(kind, target_p):
    import earthkit.meteo.vertical.fieldlist as vertical

    with pytest.raises(ValueError, match="target_p"):
        getattr(vertical, FUNCS[kind][0])(_t_fl(), _h_fl(), _p_fl(), target_p)


@pytest.mark.parametrize("kind", KINDS)
def test_extrapolate_invalid_t_sfc(kind):
    import earthkit.meteo.vertical.fieldlist as vertical

    with pytest.raises(ValueError, match="t_sfc"):
        getattr(vertical, FUNCS[kind][0])(np.ones(3), _h_fl(), _p_fl(), 105000.0)
