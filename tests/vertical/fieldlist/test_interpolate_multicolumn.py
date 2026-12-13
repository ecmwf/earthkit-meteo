# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

"""Interpolation functions of the FieldList API on several horizontal columns.

The inputs hold several steps x members (6 columns), in a shuffled order and interleaved: the
fields of the columns are mixed and the levels of a column are in an arbitrary order. The expected
values are computed here from the definitions with plain numpy (``np.interp`` for the
interpolation), not with the array functions.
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

# pressure levels (hPa), the metadata of the fields
PLEVELS = (850, 700, 500, 300)

# the same pressure levels in Pa, for fields whose level metadata holds the level in Pa
PLEVELS_PA = tuple(100.0 * level for level in PLEVELS)

# hybrid levels with 4 full-levels (the half-levels 0..4)
A = np.array([0.0, 2000.0, 4000.0, 1500.0, 0.0])
B = np.array([0.0, 0.0, 0.2, 0.7, 1.0])
# the data are on the lowest 3 levels (a contiguous subset including the bottom one)
HLEVELS = (2, 3, 4)

# the message of every implementation when zs is missing while it is used: zs is unused for the
# geopotential height above the ground on hybrid levels and above the sea level on pressure levels
ZS_REQUIRED_HYBRID = '"zs" must be provided unless "h_type" is "geopotential" and "h_reference" is "ground"'
ZS_REQUIRED_PRESSURE = '"zs" must be provided when "h_reference" is "ground"'


def _perm():
    # the columns in the order they appear in the data (shuffled)
    return [KEYS[i] for i in (3, 0, 5, 1, 4, 2)]


def _other(i=1):
    # other shuffled orders of the columns
    orders = {1: (2, 4, 0, 5, 1, 3), 2: (5, 1, 3, 0, 2, 4)}
    return [KEYS[j] for j in orders[i]]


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


def _profile_fl(variable, values, level_type, levels, keys=None, units="1"):
    """A FieldList with a profile for each column: columns interleaved, levels shuffled."""
    columns = []
    for i, (step, member) in enumerate(keys or _perm()):
        # the levels of the columns in a different order: rotated, and reversed for every other column
        r = i % len(levels)
        order = list(levels[r:] + levels[:r])
        if i % 2:
            order.reverse()
        columns.append([
            _field(lev, variable, level_type, values(_index(step, member), lev), step, member, units) for lev in order
        ])
    return _fl(_interleaved(columns))


def _single_fl(variable, values, keys, level_type="surface", units="1"):
    return _fl([_field(0, variable, level_type, values(_index(s, m)), s, m, units) for s, m in keys])


def _target_fl(values, counts, keys=None, level_type="surface"):
    """Target fields: ``counts(n)`` for each column, in a descending order of the target index k.

    The fields of the columns are interleaved and the columns are in the order ``keys``.
    """
    columns = []
    for step, member in keys or _other(2):
        n = _index(step, member)
        columns.append([_field(0, "tgt", level_type, values(n, k), step, member) for k in reversed(range(counts(n)))])
    return _fl(_interleaved(columns))


def _expected_target_order(counts, n):
    return list(reversed(range(counts(n))))


# --------------------------------------------------------------------------------------
# reference computations
# --------------------------------------------------------------------------------------


def _ref_interp(coords, values, targets, aux=()):
    """Linear interpolation with ``np.interp`` at every grid point, NaN outside the coordinates.

    ``coords`` and ``values`` are lists of arrays, one for each level (in any order), ``aux`` is a
    list of (coordinate, data) additional points and ``targets`` a list of scalars or arrays.
    """
    pts = [(np.broadcast_to(c, SHAPE), np.broadcast_to(v, SHAPE)) for c, v in list(zip(coords, values)) + list(aux)]
    res = []
    for target in targets:
        target = np.broadcast_to(target, SHAPE)
        out = np.empty(SHAPE)
        for idx in np.ndindex(SHAPE):
            c = np.array([p[0][idx] for p in pts])
            v = np.array([p[1][idx] for p in pts])
            order = np.argsort(c)
            out[idx] = np.interp(target[idx], c[order], v[order], left=np.nan, right=np.nan)
        res.append(out)
    return res


def _geometric(z):
    gh = z / constants.g
    return constants.R_earth * gh / (constants.R_earth - gh)


def _check(out, expected, variable, units, level_type):
    """Check all the output fields: order, metadata and values.

    ``expected`` is a list with an item for each column in the expected order of the output:
    (step, member, [(level, values), ...]) with the levels in the expected order. The level
    is the one in the metadata of the output field.
    """
    assert len(out) == sum(len(levels) for _, _, levels in expected)
    i = 0
    for step, member, levels in expected:
        for level, values in levels:
            f = out[i]
            where = f"field {i} (step={step}, member={member}, level={level})"
            i += 1
            assert f.get("parameter.variable") == variable, where
            assert f.get("parameter.units") == units, where
            assert f.get("vertical.level_type") == level_type, where
            assert f.get("vertical.level") == pytest.approx(level, rel=1e-12), where
            assert f.get("time.step") == step, where
            assert int(f.get("ensemble.member")) == member, where
            assert f.get("time.base_datetime") == BASE, where
            np.testing.assert_allclose(f.to_numpy(), values, rtol=1e-9, equal_nan=True, err_msg=where)
            assert np.isnan(values).any() == np.isnan(f.to_numpy()).any(), where


def _columns(levels_fn, keys=None):
    """The expected items for ``_check``: ``levels_fn(n)`` returns the (level, values) list."""
    return [(s, m, levels_fn(_index(s, m))) for s, m in (keys or _perm())]


# --------------------------------------------------------------------------------------
# interpolate_monotonic
# --------------------------------------------------------------------------------------


def _d_values(n, level):
    return 250.0 - 0.1 * level + 2.0 * n + 0.05 * GRID


def _d():
    return _profile_fl("d", _d_values, "pressure", PLEVELS, units="K")


def _c_values(n, level):
    # a vertical coordinate: increases when the pressure decreases
    return 100.0 * (1 + n) + (850 - level) * 2.0 + GRID


def _c():
    return _profile_fl("c", _c_values, "pressure", PLEVELS, keys=_other(1))


def _d_levels():
    return list(PLEVELS)


def _mono(n):
    return [_d_values(n, level) for level in PLEVELS]


def _pressure_level_type_in_pa():
    """The "pressure" level type, with the level in Pa instead of its default hPa.

    earthkit-data resolves the units of the vertical levels of a field with the registered level
    types when the field is created. It passes a level type built here (with its own units)
    through, while the level type stays named "pressure".
    """
    from earthkit.data.field.component.level_type import LevelType, get_level_type

    registered = get_level_type("pressure")
    return LevelType(
        name=registered.name,
        abbreviation=registered.abbreviation,
        standard_name=registered.standard_name,
        long_name=registered.long_name,
        units="Pa",
        layer=registered.layer,
        positive=registered.positive,
    )


def _d_pa():
    """The ``_d()`` profiles with the pressure levels in Pa in the field metadata."""
    return _profile_fl(
        "d", lambda n, level: _d_values(n, level / 100.0), _pressure_level_type_in_pa(), PLEVELS_PA, units="K"
    )


def _check_pressure_levels(out, units, levels_pa):
    """Check the pressure level metadata of the output fields.

    Every field must store its level in ``units`` and that level must be the pressure
    ``levels_pa`` (Pa) of the corresponding output level.
    """
    from earthkit.utils.units import Units

    assert len(out) == len(levels_pa)
    for f, level_pa in zip(out, levels_pa):
        assert f.get("vertical.level_type") == "pressure", f"level {f.get('vertical.level')}"
        assert Units.from_any(f.get("vertical.units")) == Units.from_any(units), f"level {level_pa}"
        assert f.vertical.level(units="Pa") == pytest.approx(level_pa, rel=1e-12), f"level {level_pa}"


def test_interpolate_monotonic_coords_from_the_levels_multicolumn():
    import earthkit.meteo.vertical.fieldlist as vertical

    # coords=None: the pressure levels of the fields, in Pa
    targets = [60000.0, 40000.0, 100000.0, 20000.0]
    out = vertical.interpolate_monotonic(_d(), None, targets, coord_type="pressure")

    coords = [level * 100.0 for level in PLEVELS]
    expected = _columns(lambda n: [(t / 100.0, v) for t, v in zip(targets, _ref_interp(coords, _mono(n), targets))])
    _check(out, expected, "d", "K", "pressure")
    # outside the pressure range
    assert np.isnan(out[2].to_numpy()).all() and np.isnan(out[3].to_numpy()).all()
    assert not np.isnan(out[0].to_numpy()).any()


def test_interpolate_monotonic_coords_from_the_pressure_levels_in_pa():
    from earthkit.utils.units import Units

    import earthkit.meteo.vertical.fieldlist as vertical

    # coords=None and fields whose level metadata holds the level in Pa: the pressure is
    # converted to Pa with the units of the fields, not assumed to be hPa
    targets = [60000.0, 40000.0, 100000.0, 20000.0]
    d_pa = _d_pa()
    for f in d_pa:
        assert f.get("vertical.level_type") == "pressure"
        assert Units.from_any(f.get("vertical.units")) == Units.from_any("Pa")

    out_pa = vertical.interpolate_monotonic(d_pa, None, targets, coord_type="pressure")
    out_hpa = vertical.interpolate_monotonic(_d(), None, targets, coord_type="pressure")

    # the same physical result as for the fields with levels in hPa
    assert len(out_pa) == len(out_hpa)
    for f, g in zip(out_pa, out_hpa):
        assert f.get("time.step") == g.get("time.step")
        assert int(f.get("ensemble.member")) == int(g.get("ensemble.member"))
        np.testing.assert_array_equal(f.to_numpy(), g.to_numpy())

    # the output levels are the ones of the hPa case: the level type of the output fields
    # (the registered "pressure" one) stores the level in hPa
    coords = [level * 100.0 for level in PLEVELS]
    expected = _columns(lambda n: [(t / 100.0, v) for t, v in zip(targets, _ref_interp(coords, _mono(n), targets))])
    _check(out_pa, expected, "d", "K", "pressure")
    _check_pressure_levels(out_pa, "hPa", list(targets) * len(KEYS))


def test_interpolate_monotonic_coords_from_the_levels_written_in_pa(monkeypatch):
    from earthkit.data.field.component import level_type as ekd_level_type

    import earthkit.meteo.vertical.fieldlist as vertical

    targets = [60000.0, 40000.0, 100000.0, 20000.0]
    out_hpa = vertical.interpolate_monotonic(_d(), None, targets, coord_type="pressure")

    # a level type storing pressure levels in Pa: the fields created from now on keep their
    # level in Pa and so does the metadata of the output fields
    monkeypatch.setitem(ekd_level_type._LEVEL_TYPES, "pressure", _pressure_level_type_in_pa())
    d_pa = _profile_fl("d", lambda n, level: _d_values(n, level / 100.0), "pressure", PLEVELS_PA, units="K")

    out = vertical.interpolate_monotonic(d_pa, None, targets, coord_type="pressure")

    # the same physical result: the same coordinates converted to Pa and the same targets
    assert len(out) == len(out_hpa)
    for f, g in zip(out, out_hpa):
        assert f.get("time.step") == g.get("time.step")
        assert int(f.get("ensemble.member")) == int(g.get("ensemble.member"))
        np.testing.assert_array_equal(f.to_numpy(), g.to_numpy())

    # the output levels hold the targets in Pa, with the units of the level type
    def levels(n):
        coords = [level * 100.0 for level in PLEVELS]
        return list(zip(targets, _ref_interp(coords, _mono(n), targets)))

    _check(out, _columns(levels), "d", "K", "pressure")
    _check_pressure_levels(out, "Pa", list(targets) * len(KEYS))


def test_interpolate_to_pressure_levels_p_from_the_pressure_levels_in_pa():
    import earthkit.meteo.vertical.fieldlist as vertical

    # p=None and fields whose level metadata holds the level in Pa: the pressure is converted
    # to Pa with the units of the fields, not assumed to be hPa (as in interpolate_monotonic,
    # the two read the same metadata the same way)
    targets = [60000.0, 40000.0]
    out_pa = vertical.interpolate_to_pressure_levels(_d_pa(), None, targets)
    out_hpa = vertical.interpolate_to_pressure_levels(_d(), None, targets)

    # the same physical result as for the fields with levels in hPa
    assert len(out_pa) == len(out_hpa) == 2 * len(KEYS)
    for f, g in zip(out_pa, out_hpa):
        assert f.get("time.step") == g.get("time.step")
        assert int(f.get("ensemble.member")) == int(g.get("ensemble.member"))
        np.testing.assert_array_equal(f.to_numpy(), g.to_numpy())

    # the output levels are sorted by pressure and stored in hPa
    st = sorted(targets)
    coords = [level * 100.0 for level in PLEVELS]
    expected = _columns(lambda n: [(t / 100.0, v) for t, v in zip(st, _ref_interp(coords, _mono(n), st))])
    _check(out_pa, expected, "d", "K", "pressure")
    _check_pressure_levels(out_pa, "hPa", st * len(KEYS))


def test_interpolate_monotonic_coords_fieldlist_multicolumn():
    import earthkit.meteo.vertical.fieldlist as vertical

    # the coordinates in another order of columns and levels: paired by the level
    targets = [800.0, 1000.0, 250.0, 1500.0]
    out = vertical.interpolate_monotonic(_d(), _c(), targets, coord_type="height_above_ground_level")

    expected = _columns(
        lambda n: [
            (t, v)
            for t, v in zip(
                targets,
                _ref_interp([_c_values(n, level) for level in PLEVELS], _mono(n), targets),
            )
        ]
    )
    _check(out, expected, "d", "K", "height_above_ground_level")
    # 250 is inside the coordinate range of the first two columns only (the lowest value is 100 * (1 + n))
    for i, (step, member) in enumerate(_perm()):
        n = _index(step, member)
        assert np.isnan(out[4 * i + 2].to_numpy()).all() == (n >= 2)


def test_interpolate_monotonic_coords_array_pairing():
    import earthkit.meteo.vertical.fieldlist as vertical

    # an array is paired with the levels sorted in DESCENDING order, whatever the order of the fields
    coords = [10.0, 20.0, 30.0, 45.0]
    by_level = dict(zip(sorted(PLEVELS, reverse=True), coords))
    assert by_level == {850: 10.0, 700: 20.0, 500: 30.0, 300: 45.0}
    targets = [15.0, 25.0, 40.0, 5.0]

    for arg in (coords, np.array(coords), tuple(coords)):
        out = vertical.interpolate_monotonic(_d(), arg, targets, coord_type="height_above_ground_level")
        expected = _columns(
            lambda n: list(
                zip(
                    targets,
                    _ref_interp([by_level[level] for level in PLEVELS], _mono(n), targets),
                )
            )
        )
        _check(out, expected, "d", "K", "height_above_ground_level")

    # 5.0 is outside of the coordinates
    assert np.isnan(out[3].to_numpy()).all()


def test_interpolate_monotonic_coords_array_pairing_sorted_by_level_not_by_position():
    import earthkit.meteo.vertical.fieldlist as vertical

    # the same data but with the fields of every column sorted ascending: the same result
    d = _d()
    ascending = d.order_by({"vertical.level": "ascending"})
    coords = [10.0, 20.0, 30.0, 45.0]
    ref = vertical.interpolate_monotonic(d, coords, [15.0, 25.0], coord_type="height_above_ground_level")
    out = vertical.interpolate_monotonic(ascending, coords, [15.0, 25.0], coord_type="height_above_ground_level")
    assert len(out) == len(ref) == 12

    # (the order of the columns is the order of first appearance, which differs)
    def by_column(fl):
        return {(f.get("time.step"), int(f.get("ensemble.member")), f.get("vertical.level")): f.to_numpy() for f in fl}

    a, b = by_column(out), by_column(ref)
    assert a.keys() == b.keys() and len(a) == 12
    for key in a:
        np.testing.assert_array_equal(a[key], b[key])


def _tgt_values(n, k):
    # the heights, the same in the grid points but the first one
    return 100.0 * (1 + n) + 300.0 + 250.0 * k + 3.0 * GRID


def _tgt_counts(n):
    return 2 + n % 2


def test_interpolate_monotonic_fieldlist_targets_per_column():
    import earthkit.meteo.vertical.fieldlist as vertical

    target = _target_fl(_tgt_values, _tgt_counts)
    out = vertical.interpolate_monotonic(_d(), _c(), target, coord_type="height_above_ground_level")

    def levels(n):
        ks = _expected_target_order(_tgt_counts, n)
        targets = [_tgt_values(n, k) for k in ks]
        res = _ref_interp([_c_values(n, level) for level in PLEVELS], _mono(n), targets)
        # the level metadata is the first value of the target field
        return [(_tgt_values(n, k)[0, 0], v) for k, v in zip(ks, res)]

    _check(out, _columns(levels), "d", "K", "height_above_ground_level")
    # different number of targets in the columns
    assert len(out) == sum(_tgt_counts(n) for n in range(len(KEYS)))


def test_interpolate_monotonic_fieldlist_targets_pressure_level_in_hpa():
    import earthkit.meteo.vertical.fieldlist as vertical

    # the target values are in Pa and the level metadata in hPa
    def values(n, k):
        return 60000.0 - 10000.0 * k + 100.0 * n + 10.0 * GRID

    target = _target_fl(values, lambda n: 2)
    out = vertical.interpolate_monotonic(_d(), None, target, coord_type="pressure")

    coords = [level * 100.0 for level in PLEVELS]

    def levels(n):
        ks = _expected_target_order(lambda n: 2, n)
        res = _ref_interp(coords, _mono(n), [values(n, k) for k in ks])
        return [(values(n, k)[0, 0] / 100.0, v) for k, v in zip(ks, res)]

    _check(out, _columns(levels), "d", "K", "pressure")


def test_interpolate_monotonic_single_field_target_is_used_for_every_column():
    import earthkit.meteo.vertical.fieldlist as vertical

    # one target field of one column (any metadata) is used for every column
    tgt = _field(0, "tgt", "surface", 900.0 + 3.0 * GRID, STEPS[1], 1)
    out = vertical.interpolate_monotonic(_d(), _c(), tgt, coord_type="height_above_ground_level")

    def levels(n):
        (res,) = _ref_interp([_c_values(n, level) for level in PLEVELS], _mono(n), [900.0 + 3.0 * GRID])
        return [(900.0, res)]

    _check(out, _columns(levels), "d", "K", "height_above_ground_level")

    out = vertical.interpolate_monotonic(_d(), _c(), _fl([tgt]), coord_type="height_above_ground_level")
    _check(out, _columns(levels), "d", "K", "height_above_ground_level")


@pytest.mark.parametrize("aux_kind", ["numbers", "fieldlists", "fields", "mixed"])
def test_interpolate_monotonic_aux_multicolumn(aux_kind):
    import earthkit.meteo.vertical.fieldlist as vertical

    # extend the profile below the minimum and above the maximum of the coordinate
    def min_coord(n):
        return 50.0 + 0.0 * GRID

    def min_data(n):
        return 100.0 + n + GRID

    def max_coord(n):
        return 3000.0 + 10.0 * n + GRID

    def max_data(n):
        return 400.0 - n + 0.5 * GRID

    if aux_kind == "numbers":
        aux = {
            "aux_min_level_coord": 50.0,
            "aux_min_level_data": 100.0,
            "aux_max_level_coord": 3000.0,
            "aux_max_level_data": 400.0,
        }

        def aux_points(n):
            return [(50.0, 100.0), (3000.0, 400.0)]

    else:
        aux = {}
        for name, fn in (
            ("aux_min_level_coord", min_coord),
            ("aux_min_level_data", min_data),
            ("aux_max_level_coord", max_coord),
            ("aux_max_level_data", max_data),
        ):
            # the fields of the columns in some other order than the data
            fl = _single_fl(name, lambda n, fn=fn: fn(n), _other(2))
            aux[name] = fl
        if aux_kind == "fields":
            # one field for every column
            aux = {
                "aux_min_level_coord": 50.0,
                "aux_min_level_data": _field(0, "x", "surface", 100.0 + GRID, STEPS[0], 0),
                "aux_max_level_coord": _field(0, "x", "surface", 3000.0 + GRID, STEPS[2], 1),
                "aux_max_level_data": _single_fl("x", lambda n: 400.0 + 0.0 * GRID, [KEYS[4]]),
            }

            def aux_points(n):
                return [(50.0, 100.0 + GRID), (3000.0 + GRID, 400.0)]

        elif aux_kind == "mixed":
            aux["aux_min_level_coord"] = 50.0
            aux["aux_max_level_data"] = 400.0

            def aux_points(n):
                return [(50.0, min_data(n)), (max_coord(n), 400.0)]

        else:

            def aux_points(n):
                return [(min_coord(n), min_data(n)), (max_coord(n), max_data(n))]

    # the coordinate (a height) of the data goes from 100 * (1 + n) to 100 * (1 + n) + 1100
    targets = [100.0, 60.0, 20.0, 1500.0, 2500.0, 4000.0]
    out = vertical.interpolate_monotonic(_d(), _c(), targets, coord_type="height_above_ground_level", **aux)

    def levels(n):
        res = _ref_interp([_c_values(n, level) for level in PLEVELS], _mono(n), targets, aux=aux_points(n))
        return list(zip(targets, res))

    _check(out, _columns(levels), "d", "K", "height_above_ground_level")
    # the auxiliary levels are used: no NaN for the targets between the profile and the aux levels
    assert not np.isnan(out[1].to_numpy()).any()
    assert not np.isnan(out[4].to_numpy()).any()
    # and not beyond them
    assert np.isnan(out[2].to_numpy()).all()
    assert np.isnan(out[5].to_numpy()).all()


@pytest.mark.parametrize("interpolation", ["linear", "log", "nearest"])
def test_interpolate_monotonic_interpolation_modes(interpolation):
    import earthkit.meteo.vertical.fieldlist as vertical

    out = vertical.interpolate_monotonic(
        _d(), None, [60000.0, 40000.0], coord_type="pressure", interpolation=interpolation
    )
    assert len(out) == 12
    coords = np.array([level * 100.0 for level in PLEVELS])
    for i, (step, member) in enumerate(_perm()):
        n = _index(step, member)
        for j, target in enumerate((60000.0, 40000.0)):
            f = out[2 * i + j]
            assert f.get("time.step") == step and int(f.get("ensemble.member")) == member
            assert f.get("vertical.level") == pytest.approx(target / 100.0)
            lo = max(k for k in range(3) if coords[k] >= target)
            hi = lo + 1
            d_lo, d_hi = _d_values(n, PLEVELS[lo]), _d_values(n, PLEVELS[hi])
            if interpolation == "linear":
                w = (coords[lo] - target) / (coords[lo] - coords[hi])
            elif interpolation == "log":
                w = np.log(coords[lo] / target) / np.log(coords[lo] / coords[hi])
            else:
                w = 0.0 if abs(coords[lo] - target) <= abs(coords[hi] - target) else 1.0
            np.testing.assert_allclose(f.to_numpy(), (1 - w) * d_lo + w * d_hi, rtol=1e-12)


def test_interpolate_monotonic_errors():
    import earthkit.meteo.vertical.fieldlist as vertical

    d = _d()
    kw = {"coord_type": "pressure"}

    with pytest.raises(ValueError, match="No coordinate type"):
        vertical.interpolate_monotonic(d, None, [50000.0])
    with pytest.raises(ValueError, match="aux_min_level_data and aux_min_level_coord must be provided together"):
        vertical.interpolate_monotonic(d, None, [50000.0], aux_min_level_data=1.0, **kw)
    with pytest.raises(ValueError, match="aux_max_level_data and aux_max_level_coord must be provided together"):
        vertical.interpolate_monotonic(d, None, [50000.0], aux_max_level_coord=1.0, **kw)

    # targets
    for bad in (None, [], [[50000.0, 60000.0], [1.0, 2.0]], "abc", [None]):
        with pytest.raises(ValueError, match='"target_coords"'):
            vertical.interpolate_monotonic(d, None, bad, **kw)

    # coords
    with pytest.raises(ValueError, match="Length of provided coords array"):
        vertical.interpolate_monotonic(d, [1.0, 2.0, 3.0], [1.5], **kw)
    with pytest.raises(ValueError, match='Invalid input for "coords"'):
        vertical.interpolate_monotonic(d, [[1.0, 2.0, 3.0, 4.0]], [1.5], **kw)
    with pytest.raises(ValueError, match='"coords"'):
        vertical.interpolate_monotonic(d, ["a", "b", "c", "d"], [1.5], **kw)

    # data
    with pytest.raises(ValueError, match="at least one field"):
        vertical.interpolate_monotonic(_fl([]), None, [50000.0], **kw)
    with pytest.raises(ValueError, match='"data" must be a FieldList'):
        vertical.interpolate_monotonic(None, None, [50000.0], **kw)


def test_interpolate_monotonic_partners_not_matching():
    import earthkit.meteo.vertical.fieldlist as vertical

    d = _d()
    kw = {"coord_type": "height_above_ground_level"}

    # coords misses a column
    c = _fl([f for f in _c() if (f.get("time.step"), int(f.get("ensemble.member"))) != (STEPS[1], 1)])
    with pytest.raises(ValueError, match=r'"coords" holds 5 columns.*has no matching column'):
        vertical.interpolate_monotonic(d, c, [800.0], **kw)

    # coords on other levels
    c = _profile_fl("c", _c_values, "pressure", (850, 700, 500, 200), keys=_other(1))
    with pytest.raises(ValueError, match=r'Levels of "coords"'):
        vertical.interpolate_monotonic(d, c, [800.0], **kw)

    # a level is missing
    c = _fl([f for f in _c() if (f.get("time.step"), f.get("vertical.level")) != (STEPS[0], 500)])
    with pytest.raises(ValueError, match=r'"coords" must contain 4 fields'):
        vertical.interpolate_monotonic(d, c, [800.0], **kw)

    # targets of a column are missing
    tgt = _target_fl(_tgt_values, _tgt_counts)
    tgt = _fl([f for f in tgt if (f.get("time.step"), int(f.get("ensemble.member"))) != (STEPS[1], 0)])
    with pytest.raises(ValueError, match=r'"target_coords" holds 5 target sets.*has no matching target set'):
        vertical.interpolate_monotonic(d, _c(), tgt, **kw)

    # aux of a column are missing or ambiguous
    aux = _single_fl("x", lambda n: 1.0 + GRID, [k for k in KEYS if k != (STEPS[1], 0)])
    with pytest.raises(ValueError, match=r'"aux_min_level_data" holds 5 field sets.*has no matching field set'):
        vertical.interpolate_monotonic(d, _c(), [800.0], aux_min_level_data=aux, aux_min_level_coord=1.0, **kw)

    aux = _fl(list(_single_fl("x", lambda n: 1.0 + GRID, KEYS)) + [_field(0, "x", "surface", 5.0 + GRID, STEPS[0], 0)])
    with pytest.raises(ValueError, match=r'"aux_max_level_coord" must contain exactly one field for each data column'):
        vertical.interpolate_monotonic(d, _c(), [800.0], aux_max_level_data=1.0, aux_max_level_coord=aux, **kw)

    # a profile is not a single-level aux field
    with pytest.raises(ValueError, match=r'"aux_max_level_data" must contain single-level fields'):
        vertical.interpolate_monotonic(d, _c(), [800.0], aux_max_level_data=_c(), aux_max_level_coord=1.0, **kw)

    # aux of the wrong type
    with pytest.raises(ValueError, match=r'"aux_min_level_coord" must be a Field, a FieldList, a number or None'):
        vertical.interpolate_monotonic(d, _c(), [800.0], aux_min_level_data=1.0, aux_min_level_coord="a", **kw)


def test_interpolate_monotonic_column_keys_and_single_column():
    import earthkit.meteo.vertical.fieldlist as vertical

    d, c = _d(), _c()
    kw = {"coord_type": "height_above_ground_level"}
    targets = [800.0, 1000.0]

    keys = ["time.step", "ensemble.member"]
    out = vertical.interpolate_monotonic(d, c, targets, column_keys=keys, **kw)
    ref = vertical.interpolate_monotonic(d, c, targets, **kw)
    assert len(out) == len(ref) == 12
    for f, g in zip(out, ref):
        assert f.get("time.step") == g.get("time.step")
        np.testing.assert_array_equal(f.to_numpy(), g.to_numpy())

    with pytest.raises(ValueError, match="column_keys"):
        vertical.interpolate_monotonic(d, c, targets, column_keys=["time.step"], **kw)
    with pytest.raises(ValueError, match="vertical key"):
        vertical.interpolate_monotonic(d, c, targets, column_keys=["vertical.level"], **kw)

    # a column of the result is the result of the column; the template is the lowest level field
    for i, (step, member) in enumerate(_perm()):
        sel = {"time.step": step, "ensemble.member": member}
        one = vertical.interpolate_monotonic(d.sel(sel), c.sel(sel), targets, **kw)
        assert len(one) == 2
        for j, f in enumerate(one):
            g = out[2 * i + j]
            assert g.get("time.step") == step and int(g.get("ensemble.member")) == member
            assert g.get("vertical.level") == f.get("vertical.level") == targets[j]
            np.testing.assert_array_equal(g.to_numpy(), f.to_numpy())


# --------------------------------------------------------------------------------------
# interpolate_pressure_to_height_levels
# --------------------------------------------------------------------------------------


def _z_values(n, level):
    # geopotential of a height of 300 + 40 n + 5 (850 - level) m
    return constants.g * (300.0 + 40.0 * n + (850 - level) * 5.0 + 0.2 * GRID)


def _zs_values(n):
    return constants.g * (100.0 + 10.0 * n + 0.1 * GRID)


def _z():
    return _profile_fl("z", _z_values, "pressure", PLEVELS, keys=_other(1), units="m2/s2")


def _zs():
    return _single_fl("zs", _zs_values, _other(2), units="m2/s2")


def _p2h_heights(n, h_type, h_reference):
    res = []
    for level in PLEVELS:
        z = _z_values(n, level)
        if h_type == "geometric":
            h = _geometric(z)
            if h_reference == "ground":
                h = h - _geometric(_zs_values(n))
        else:
            h = (z - _zs_values(n)) / constants.g if h_reference == "ground" else z / constants.g
        res.append(h)
    return res


HEIGHT_TYPES = {"ground": "height_above_ground_level", "sea": "height_above_mean_sea_level"}


@pytest.mark.parametrize("h_type", ["geometric", "geopotential"])
@pytest.mark.parametrize("h_reference", ["ground", "sea"])
def test_interpolate_pressure_to_height_levels_multicolumn(h_type, h_reference):
    import earthkit.meteo.vertical.fieldlist as vertical

    # heights of the levels: above ground 200 + 30 n ... 2650 + 30 n, above sea 100 more
    targets = [1000.0, 1500.0, 100.0, 4000.0, 2300.0]
    out = vertical.interpolate_pressure_to_height_levels(
        _d(), targets, _z(), zs=_zs(), h_type=h_type, h_reference=h_reference
    )

    def levels(n):
        res = _ref_interp(_p2h_heights(n, h_type, h_reference), _mono(n), targets)
        return list(zip(targets, res))

    _check(out, _columns(levels), "d", "K", HEIGHT_TYPES[h_reference])
    assert np.isnan(out[3].to_numpy()).all()
    assert not np.isnan(out[0].to_numpy()).any()


def test_interpolate_pressure_to_height_levels_zs_is_optional_above_sea():
    import earthkit.meteo.vertical.fieldlist as vertical

    targets = [1000.0, 1500.0]
    out = vertical.interpolate_pressure_to_height_levels(_d(), targets, _z(), h_reference="sea")

    def levels(n):
        return list(zip(targets, _ref_interp(_p2h_heights(n, "geometric", "sea"), _mono(n), targets)))

    _check(out, _columns(levels), "d", "K", "height_above_mean_sea_level")

    # zs is unused above the sea level: the result does not depend on it
    ref = vertical.interpolate_pressure_to_height_levels(_d(), targets, _z(), zs=_zs(), h_reference="sea")
    assert len(out) == len(ref)
    for f, g in zip(out, ref):
        np.testing.assert_array_equal(f.to_numpy(), g.to_numpy())


@pytest.mark.parametrize("h_type", ["geometric", "geopotential"])
def test_interpolate_pressure_to_height_levels_zs_none_above_sea(h_type):
    # the rule does not depend on the type of height: zs is never used above the sea level
    import earthkit.meteo.vertical.fieldlist as vertical

    targets = [1000.0, 1500.0]
    out = vertical.interpolate_pressure_to_height_levels(_d(), targets, _z(), h_type=h_type, h_reference="sea")
    ref = vertical.interpolate_pressure_to_height_levels(
        _d(), targets, _z(), zs=_zs(), h_type=h_type, h_reference="sea"
    )
    assert len(out) == len(ref)
    for f, g in zip(out, ref):
        np.testing.assert_array_equal(f.to_numpy(), g.to_numpy())


@pytest.mark.parametrize("h_type", ["geometric", "geopotential"])
def test_interpolate_pressure_to_height_levels_zs_none_above_ground(h_type):
    # zs is used above the ground, whatever the type of height: None is an early error
    import earthkit.meteo.vertical.fieldlist as vertical

    # the default h_reference is "ground" and the default zs is None
    with pytest.raises(ValueError, match=ZS_REQUIRED_PRESSURE):
        vertical.interpolate_pressure_to_height_levels(_d(), [1000.0], _z(), h_type=h_type)

    # the error comes before the columns are matched
    z = _fl([f for f in _z() if (f.get("time.step"), int(f.get("ensemble.member"))) != (STEPS[1], 1)])
    with pytest.raises(ValueError, match=ZS_REQUIRED_PRESSURE):
        vertical.interpolate_pressure_to_height_levels(_d(), [1000.0], z, zs=None, h_type=h_type)

    # a value is accepted, also a number
    out = vertical.interpolate_pressure_to_height_levels(_d(), [1000.0], _z(), zs=100.0, h_type=h_type)
    assert len(out) == len(KEYS)


def test_interpolate_pressure_to_height_levels_fieldlist_targets_per_column():
    import earthkit.meteo.vertical.fieldlist as vertical

    def values(n, k):
        return 700.0 + 100.0 * k + 5.0 * n + 2.0 * GRID

    target = _target_fl(values, _tgt_counts)
    out = vertical.interpolate_pressure_to_height_levels(_d(), target, _z(), zs=_zs())

    def levels(n):
        ks = _expected_target_order(_tgt_counts, n)
        res = _ref_interp(_p2h_heights(n, "geometric", "ground"), _mono(n), [values(n, k) for k in ks])
        return [(values(n, k)[0, 0], v) for k, v in zip(ks, res)]

    _check(out, _columns(levels), "d", "K", "height_above_ground_level")


@pytest.mark.parametrize("aux_kind", ["numbers", "fieldlists"])
def test_interpolate_pressure_to_height_levels_aux_multicolumn(aux_kind):
    import earthkit.meteo.vertical.fieldlist as vertical

    def bottom_data(n):
        return 290.0 + n + GRID

    def bottom_h(n):
        return -10.0 * (1 + n) + 0.0 * GRID

    if aux_kind == "numbers":
        aux = {"aux_bottom_data": 290.0, "aux_bottom_h": -20.0, "aux_top_data": 200.0, "aux_top_h": 6000.0}

        def points(n):
            return [(-20.0, 290.0), (6000.0, 200.0)]

    else:
        aux = {
            "aux_bottom_data": _single_fl("x", bottom_data, _other(1)),
            "aux_bottom_h": _single_fl("x", bottom_h, _perm()),
            # the top: a single field, used for every column
            "aux_top_data": _field(0, "x", "surface", 200.0 + GRID, STEPS[0], 0),
            "aux_top_h": 6000.0,
        }

        def points(n):
            return [(bottom_h(n), bottom_data(n)), (6000.0, 200.0 + GRID)]

    targets = [100.0, 1500.0, 4500.0, 7000.0, -100.0]
    out = vertical.interpolate_pressure_to_height_levels(_d(), targets, _z(), zs=_zs(), **aux)

    def levels(n):
        res = _ref_interp(_p2h_heights(n, "geometric", "ground"), _mono(n), targets, aux=points(n))
        return list(zip(targets, res))

    _check(out, _columns(levels), "d", "K", "height_above_ground_level")
    assert not np.isnan(out[0].to_numpy()).any()  # between the aux data below and the lowest level
    assert not np.isnan(out[2].to_numpy()).any()  # between the highest level and the aux data above
    assert np.isnan(out[3].to_numpy()).all()
    assert np.isnan(out[4].to_numpy()).all()


def test_interpolate_pressure_to_height_levels_errors():
    import earthkit.meteo.vertical.fieldlist as vertical

    d, z, zs = _d(), _z(), _zs()
    targets = [1000.0]

    with pytest.raises(ValueError, match="aux_bottom_data and aux_bottom_h must be provided together"):
        vertical.interpolate_pressure_to_height_levels(d, targets, z, zs=zs, aux_bottom_data=1.0)
    with pytest.raises(ValueError, match="aux_top_data and aux_top_h must be provided together"):
        vertical.interpolate_pressure_to_height_levels(d, targets, z, zs=zs, aux_top_h=1.0)
    for bad in (None, [], [[1.0, 2.0]]):
        with pytest.raises(ValueError, match='"target_h"'):
            vertical.interpolate_pressure_to_height_levels(d, bad, z, zs=zs)
    with pytest.raises(ValueError, match='"z" must be a Field or a FieldList'):
        vertical.interpolate_pressure_to_height_levels(d, targets, None, zs=zs)

    # z misses a column, z on other levels
    z_missing = _fl([f for f in z if (f.get("time.step"), int(f.get("ensemble.member"))) != (STEPS[1], 1)])
    with pytest.raises(ValueError, match=r'"z" holds 5 columns.*has no matching column'):
        vertical.interpolate_pressure_to_height_levels(d, targets, z_missing, zs=zs)
    z_other = _profile_fl("z", _z_values, "pressure", (850, 700, 500, 200), keys=_other(1))
    with pytest.raises(ValueError, match=r'Levels of "z"'):
        vertical.interpolate_pressure_to_height_levels(d, targets, z_other, zs=zs)

    # zs misses a column or is ambiguous
    zs_missing = _fl([f for f in zs if (f.get("time.step"), int(f.get("ensemble.member"))) != (STEPS[2], 0)])
    with pytest.raises(ValueError, match=r'"zs" holds 5 field sets.*has no matching field set'):
        vertical.interpolate_pressure_to_height_levels(d, targets, z, zs=zs_missing)
    zs_extra = _fl(list(zs) + [_field(0, "zs", "surface", 1.0 + GRID, STEPS[0], 0)])
    with pytest.raises(ValueError, match=r'"zs" must contain exactly one field for each data column'):
        vertical.interpolate_pressure_to_height_levels(d, targets, z, zs=zs_extra)

    # targets missing for a column
    tgt = _target_fl(lambda n, k: 1000.0 + 0.0 * GRID, lambda n: 1)
    tgt = _fl([f for f in tgt if (f.get("time.step"), int(f.get("ensemble.member"))) != (STEPS[0], 1)])
    with pytest.raises(ValueError, match=r'"target_h" holds 5 target sets.*has no matching target set'):
        vertical.interpolate_pressure_to_height_levels(d, tgt, z, zs=zs)

    # an aux per column misses a column
    aux = _single_fl("x", lambda n: 1.0 + GRID, [k for k in KEYS if k != (STEPS[1], 0)])
    with pytest.raises(ValueError, match=r'"aux_top_h" holds 5 field sets.*has no matching field set'):
        vertical.interpolate_pressure_to_height_levels(d, targets, z, zs=zs, aux_top_data=1.0, aux_top_h=aux)

    # column keys
    with pytest.raises(ValueError, match="vertical key"):
        vertical.interpolate_pressure_to_height_levels(d, targets, z, zs=zs, column_keys=["vertical.level"])
    out = vertical.interpolate_pressure_to_height_levels(
        d, targets, z, zs=zs, column_keys=["time.step", "ensemble.member"]
    )
    assert len(out) == 6


# --------------------------------------------------------------------------------------
# hybrid levels
# --------------------------------------------------------------------------------------


def _sp_values(n):
    return 100000.0 + 1000.0 * n + 10.0 * GRID


def _hzs_values(n):
    return 50.0 * (n + 1) + GRID


def _t_values(n, level):
    return 230.0 + 5.0 * n + 10.0 * level + 0.1 * GRID


def _q_values(n, level):
    return 1e-3 * (1 + level) * (1 + 0.1 * n) + 1e-5 * GRID


def _hd_values(n, level):
    return 250.0 + 2.0 * n + 3.0 * level + 0.1 * GRID


def _hd():
    return _profile_fl("d", _hd_values, "hybrid", HLEVELS, units="K")


def _sp():
    return _single_fl("sp", _sp_values, list(reversed(_perm())), units="Pa")


def _hzs():
    return _single_fl("z", _hzs_values, KEYS, units="m2/s2")


def _t():
    return _profile_fl("t", _t_values, "hybrid", HLEVELS, keys=_other(1), units="K")


def _q():
    return _profile_fl("q", _q_values, "hybrid", HLEVELS, keys=_other(2))


def _ref_pressure(sp):
    """Pressure on the full-levels, as a dict by the model level number."""
    half = {k: A[k] + B[k] * sp for k in range(len(A))}
    return {k: 0.5 * (half[k - 1] + half[k]) for k in range(1, len(A))}, half


def _ref_hybrid_height(n, h_type, h_reference):
    """Height on the data levels, as a list in the order of HLEVELS."""
    sp = _sp_values(n)
    half = {k: A[k] + B[k] * sp for k in range(len(A))}
    full, delta, alpha = {}, {}, {}
    for k in HLEVELS:  # (the top half-level is at p=0, but it is not needed)
        top, bot = half[k - 1], half[k]
        full[k] = 0.5 * (top + bot)
        delta[k] = np.log(bot / top)
        alpha[k] = 1.0 - top / (bot - top) * delta[k]
    R = {k: constants.Rd + (constants.Rv - constants.Rd) * _q_values(n, k) for k in HLEVELS}
    res = []
    for k in HLEVELS:
        thickness = R[k] * _t_values(n, k) * alpha[k] + sum(R[j] * _t_values(n, j) * delta[j] for j in HLEVELS if j > k)
        z = thickness + _hzs_values(n)
        if h_reference == "sea":
            res.append(_geometric(z) if h_type == "geometric" else z / constants.g)
        elif h_type == "geometric":
            res.append(_geometric(z) - _geometric(_hzs_values(n)))
        else:
            res.append(thickness / constants.g)
    return res


def _hybrid_data(n):
    return [_hd_values(n, k) for k in HLEVELS]


def test_interpolate_hybrid_to_pressure_levels_multicolumn():
    import earthkit.meteo.vertical.fieldlist as vertical

    targets = [30000.0, 60000.0, 80000.0, 5000.0, 120000.0]
    out = vertical.interpolate_hybrid_to_pressure_levels(_hd(), targets, _sp(), A=A, B=B)

    def levels(n):
        full, _ = _ref_pressure(_sp_values(n))
        res = _ref_interp([full[k] for k in HLEVELS], _hybrid_data(n), targets)
        return [(t / 100.0, v) for t, v in zip(targets, res)]

    _check(out, _columns(levels), "d", "K", "pressure")
    assert np.isnan(out[3].to_numpy()).all() and np.isnan(out[4].to_numpy()).all()
    assert not np.isnan(out[0].to_numpy()).any()


def test_interpolate_hybrid_to_pressure_levels_fieldlist_targets_per_column():
    import earthkit.meteo.vertical.fieldlist as vertical

    def values(n, k):
        return 30000.0 + 20000.0 * k + 100.0 * n + 10.0 * GRID

    target = _target_fl(values, _tgt_counts)
    out = vertical.interpolate_hybrid_to_pressure_levels(_hd(), target, _sp(), A=A, B=B)

    def levels(n):
        full, _ = _ref_pressure(_sp_values(n))
        ks = _expected_target_order(_tgt_counts, n)
        res = _ref_interp([full[k] for k in HLEVELS], _hybrid_data(n), [values(n, k) for k in ks])
        return [(values(n, k)[0, 0] / 100.0, v) for k, v in zip(ks, res)]

    _check(out, _columns(levels), "d", "K", "pressure")


@pytest.mark.parametrize("aux_kind", ["numbers", "fieldlists", "fields"])
def test_interpolate_hybrid_to_pressure_levels_aux_multicolumn(aux_kind):
    import earthkit.meteo.vertical.fieldlist as vertical

    def bottom_data(n):
        return 300.0 + n + GRID

    def bottom_p(n):
        return 110000.0 + 100.0 * n + 0.0 * GRID

    if aux_kind == "numbers":
        aux = {"aux_bottom_data": 300.0, "aux_bottom_p": 110000.0, "aux_top_data": 50.0, "aux_top_p": 5000.0}

        def points(n):
            return [(110000.0, 300.0), (5000.0, 50.0)]

    elif aux_kind == "fieldlists":
        aux = {
            "aux_bottom_data": _single_fl("x", bottom_data, _other(1)),
            "aux_bottom_p": _single_fl("x", bottom_p, _other(2)),
            "aux_top_data": 50.0,
            "aux_top_p": _single_fl("x", lambda n: 5000.0 + 10.0 * n + GRID, _perm()),
        }

        def points(n):
            return [(bottom_p(n), bottom_data(n)), (5000.0 + 10.0 * n + GRID, 50.0)]

    else:
        aux = {
            "aux_bottom_data": _field(0, "x", "surface", 300.0 + GRID, STEPS[2], 0),
            "aux_bottom_p": 110000.0,
            "aux_top_data": _fl([_field(0, "x", "surface", 50.0 + GRID, STEPS[1], 1)]),
            "aux_top_p": 5000.0,
        }

        def points(n):
            return [(110000.0, 300.0 + GRID), (5000.0, 50.0 + GRID)]

    targets = [95000.0, 30000.0, 8000.0, 130000.0, 2000.0]
    out = vertical.interpolate_hybrid_to_pressure_levels(_hd(), targets, _sp(), A=A, B=B, **aux)

    def levels(n):
        full, _ = _ref_pressure(_sp_values(n))
        res = _ref_interp([full[k] for k in HLEVELS], _hybrid_data(n), targets, aux=points(n))
        return [(t / 100.0, v) for t, v in zip(targets, res)]

    _check(out, _columns(levels), "d", "K", "pressure")
    assert not np.isnan(out[0].to_numpy()).any()  # between the lowest level and the aux level below
    assert not np.isnan(out[2].to_numpy()).any()  # between the highest level and the aux level above
    assert np.isnan(out[3].to_numpy()).all() and np.isnan(out[4].to_numpy()).all()


@pytest.mark.parametrize(
    "h_type,h_reference",
    [("geometric", "ground"), ("geometric", "sea"), ("geopotential", "ground"), ("geopotential", "sea")],
)
def test_interpolate_hybrid_to_height_levels_multicolumn(h_type, h_reference):
    import earthkit.meteo.vertical.fieldlist as vertical

    heights = [_ref_hybrid_height(n, h_type, h_reference) for n in range(len(KEYS))]
    lo = max(h[-1].max() for h in heights)  # the lowest level
    hi = min(h[0].min() for h in heights)  # the highest level
    targets = [lo + 0.25 * (hi - lo), lo + 0.5 * (hi - lo), lo + 0.75 * (hi - lo), hi + 1000.0, lo - 1000.0]
    targets = [float(np.round(t)) for t in targets]

    out = vertical.interpolate_hybrid_to_height_levels(
        _hd(), targets, _t(), _q(), _hzs(), _sp(), A=A, B=B, h_type=h_type, h_reference=h_reference
    )

    def levels(n):
        res = _ref_interp(heights[n], _hybrid_data(n), targets)
        return list(zip(targets, res))

    _check(out, _columns(levels), "d", "K", HEIGHT_TYPES[h_reference])
    # inside the heights of all the columns; below the lowest level of all of them
    for i in range(len(KEYS)):
        assert not np.isnan(out[5 * i].to_numpy()).any()
        assert np.isnan(out[5 * i + 4].to_numpy()).all()
    # above the highest level of the lowest column only
    assert sum(np.isnan(out[5 * i + 3].to_numpy()).all() for i in range(len(KEYS))) >= 1


def test_interpolate_hybrid_to_height_levels_zs_none_when_unused():
    # zs is not used for the geopotential height above the ground: None is accepted
    import earthkit.meteo.vertical.fieldlist as vertical

    h_type, h_reference = "geopotential", "ground"
    heights = [_ref_hybrid_height(n, h_type, h_reference) for n in range(len(KEYS))]
    lo = max(h[-1].max() for h in heights)  # the lowest level
    hi = min(h[0].min() for h in heights)  # the highest level
    targets = [float(np.round(lo + 0.5 * (hi - lo))), float(np.round(hi + 1000.0))]

    out = vertical.interpolate_hybrid_to_height_levels(
        _hd(), targets, _t(), _q(), None, _sp(), A=A, B=B, h_type=h_type, h_reference=h_reference
    )

    def levels(n):
        return list(zip(targets, _ref_interp(heights[n], _hybrid_data(n), targets)))

    _check(out, _columns(levels), "d", "K", HEIGHT_TYPES[h_reference])
    for i in range(len(KEYS)):
        assert not np.isnan(out[2 * i].to_numpy()).any()

    # the result does not depend on zs
    ref = vertical.interpolate_hybrid_to_height_levels(
        _hd(), targets, _t(), _q(), _hzs(), _sp(), A=A, B=B, h_type=h_type, h_reference=h_reference
    )
    assert len(out) == len(ref)
    for f, g in zip(out, ref):
        np.testing.assert_array_equal(f.to_numpy(), g.to_numpy())


@pytest.mark.parametrize("h_type,h_reference", [("geometric", "ground"), ("geometric", "sea"), ("geopotential", "sea")])
def test_interpolate_hybrid_to_height_levels_zs_none_when_needed(h_type, h_reference):
    # unlike the geopotential height above the ground, every other height needs zs
    import earthkit.meteo.vertical.fieldlist as vertical

    with pytest.raises(ValueError, match=ZS_REQUIRED_HYBRID):
        vertical.interpolate_hybrid_to_height_levels(
            _hd(), [1500.0], _t(), _q(), None, _sp(), A=A, B=B, h_type=h_type, h_reference=h_reference
        )

    # the error comes before the columns are matched
    t = _fl([f for f in _t() if (f.get("time.step"), int(f.get("ensemble.member"))) != (STEPS[1], 1)])
    with pytest.raises(ValueError, match=ZS_REQUIRED_HYBRID):
        vertical.interpolate_hybrid_to_height_levels(
            _hd(), [1500.0], t, _q(), None, _sp(), A=A, B=B, h_type=h_type, h_reference=h_reference
        )


def test_interpolate_hybrid_to_height_levels_default_is_geometric_above_ground():
    import earthkit.meteo.vertical.fieldlist as vertical

    heights = [_ref_hybrid_height(n, "geometric", "ground") for n in range(len(KEYS))]
    t = float(np.round(max(h[-1].max() for h in heights) + 500.0))
    out = vertical.interpolate_hybrid_to_height_levels(_hd(), [t], _t(), _q(), _hzs(), _sp(), A=A, B=B)

    def levels(n):
        return [(t, _ref_interp(heights[n], _hybrid_data(n), [t])[0])]

    _check(out, _columns(levels), "d", "K", "height_above_ground_level")


def test_interpolate_hybrid_to_height_levels_fieldlist_targets_and_aux():
    import earthkit.meteo.vertical.fieldlist as vertical

    heights = [_ref_hybrid_height(n, "geometric", "ground") for n in range(len(KEYS))]
    lo = max(h[-1].max() for h in heights)

    def values(n, k):
        return np.round(lo) + 400.0 + 1000.0 * k + 5.0 * n + 2.0 * GRID

    # the targets, the aux data and the aux heights of every column
    target = _target_fl(values, _tgt_counts)
    aux = {
        "aux_bottom_data": _single_fl("x", lambda n: 290.0 + n + GRID, _other(2)),
        "aux_bottom_h": -10.0,
        "aux_top_data": 10.0,
        "aux_top_h": _single_fl("x", lambda n: 30000.0 + n + 0.0 * GRID, _other(1)),
    }

    def points(n):
        return [(-10.0, 290.0 + n + GRID), (30000.0 + n + 0.0 * GRID, 10.0)]

    out = vertical.interpolate_hybrid_to_height_levels(_hd(), target, _t(), _q(), _hzs(), _sp(), A=A, B=B, **aux)

    def levels(n):
        ks = _expected_target_order(_tgt_counts, n)
        res = _ref_interp(heights[n], _hybrid_data(n), [values(n, k) for k in ks], aux=points(n))
        return [(values(n, k)[0, 0], v) for k, v in zip(ks, res)]

    _check(out, _columns(levels), "d", "K", "height_above_ground_level")

    # one of the targets is below the lowest level: between the aux level and the lowest level
    out = vertical.interpolate_hybrid_to_height_levels(
        _hd(),
        [5.0, -5.0],
        _t(),
        _q(),
        _hzs(),
        _sp(),
        A=A,
        B=B,
        **{**aux, "aux_bottom_data": 290.0},
    )

    def levels(n):
        return list(
            zip(
                [5.0, -5.0],
                _ref_interp(heights[n], _hybrid_data(n), [5.0, -5.0], aux=[(-10.0, 290.0), points(n)[1]]),
            )
        )

    _check(out, _columns(levels), "d", "K", "height_above_ground_level")
    assert not np.isnan(out[0].to_numpy()).any()
    assert not np.isnan(out[1].to_numpy()).any()


@pytest.mark.parametrize("function", ["pressure", "height"])
def test_hybrid_interpolation_single_column_and_column_of_the_result(function):
    import earthkit.meteo.vertical.fieldlist as vertical

    d, t, q, zs, sp = _hd(), _t(), _q(), _hzs(), _sp()
    if function == "pressure":
        targets = [30000.0, 60000.0]

        def call(d, t, q, zs, sp, **kw):
            return vertical.interpolate_hybrid_to_pressure_levels(d, targets, sp, A=A, B=B, **kw)

    else:
        targets = [1500.0, 3000.0]

        def call(d, t, q, zs, sp, **kw):
            return vertical.interpolate_hybrid_to_height_levels(d, targets, t, q, zs, sp, A=A, B=B, **kw)

    out = call(d, t, q, zs, sp)
    assert len(out) == 12
    for i, (step, member) in enumerate(_perm()):
        sel = {"time.step": step, "ensemble.member": member}
        # a column of the result is the result of the column (single fields work too)
        one = call(d.sel(sel), t.sel(sel), q.sel(sel), zs.sel(sel)[0], sp.sel(sel)[0])
        assert len(one) == 2
        for j, f in enumerate(one):
            g = out[2 * i + j]
            assert g.get("time.step") == step and int(g.get("ensemble.member")) == member
            assert g.get("vertical.level") == f.get("vertical.level")
            np.testing.assert_array_equal(g.to_numpy(), f.to_numpy())

    # column_keys
    keys = ["time.step", "ensemble.member"]
    out2 = call(d, t, q, zs, sp, column_keys=keys)
    assert len(out2) == 12
    for f, g in zip(out2, out):
        np.testing.assert_array_equal(f.to_numpy(), g.to_numpy())
    with pytest.raises(ValueError, match="column_keys"):
        call(d, t, q, zs, sp, column_keys=["time.step"])
    with pytest.raises(ValueError, match="vertical key"):
        call(d, t, q, zs, sp, column_keys=["vertical.level"])


def test_hybrid_interpolation_output_template_is_the_lowest_level_field():
    import earthkit.meteo.vertical.fieldlist as vertical

    d = _hd()
    out = vertical.interpolate_hybrid_to_pressure_levels(d, [30000.0, 60000.0], _sp(), A=A, B=B)
    for i, (step, member) in enumerate(_perm()):
        for j in range(2):
            f = out[2 * i + j]
            assert f.get("time.step") == step
            assert int(f.get("ensemble.member")) == member
            np.testing.assert_array_equal(f.get("geography.latitudes"), LAT)
    # the input is not changed
    assert d[0].get("parameter.variable") == "d"
    assert set(d.get("vertical.level")) == set(HLEVELS)


# --------------------------------------------------------------------------------------
# A and B from the metadata of the matched surface pressure field of each column
# --------------------------------------------------------------------------------------


def _patch_hybrid_parameters(monkeypatch):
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


def test_interpolate_hybrid_to_pressure_levels_ab_for_each_column(monkeypatch):
    import earthkit.meteo.vertical.fieldlist as vertical

    calls, column_AB = _patch_hybrid_parameters(monkeypatch)
    targets = [30000.0, 60000.0]
    out = vertical.interpolate_hybrid_to_pressure_levels(_hd(), targets, _sp())

    def levels(n):
        col_A, col_B = column_AB(n)
        sp = _sp_values(n)
        half = {k: col_A[k] + col_B[k] * sp for k in range(len(col_A))}
        full = {k: 0.5 * (half[k - 1] + half[k]) for k in range(1, len(col_A))}
        res = _ref_interp([full[k] for k in HLEVELS], _hybrid_data(n), targets)
        return [(t / 100.0, v) for t, v in zip(targets, res)]

    _check(out, _columns(levels), "d", "K", "pressure")
    assert len(calls) == len(_perm())
    # the matched sp field of the column and the fields of the column of the data
    for args, (step, member) in zip(calls, _perm()):
        assert args[0].get("parameter.variable") == "sp"
        assert args[0].get("time.step") == step
        assert int(args[0].get("ensemble.member")) == member
        assert sorted(args[1].get("vertical.level")) == list(HLEVELS)
        assert set(args[1].get("parameter.variable")) == {"d"}
        assert set(args[1].get("time.step")) == {step}
        assert set(int(m) for m in args[1].get("ensemble.member")) == {member}


def test_interpolate_hybrid_to_height_levels_ab_for_each_column(monkeypatch):
    import earthkit.meteo.vertical.fieldlist as vertical

    calls, _ = _patch_hybrid_parameters(monkeypatch)
    out = vertical.interpolate_hybrid_to_height_levels(_hd(), [1500.0], _t(), _q(), _hzs(), _sp())
    assert len(out) == 6
    assert len(calls) == 6
    for args, (step, member) in zip(calls, _perm()):
        assert args[0].get("parameter.variable") == "sp"
        assert args[0].get("time.step") == step
        assert int(args[0].get("ensemble.member")) == member


# --------------------------------------------------------------------------------------
# errors
# --------------------------------------------------------------------------------------


def _hybrid_calls(function):
    import earthkit.meteo.vertical.fieldlist as vertical

    if function == "pressure":
        return lambda d, targets, t, q, zs, sp, **kw: vertical.interpolate_hybrid_to_pressure_levels(
            d, targets, sp, A=A, B=B, **kw
        )
    return lambda d, targets, t, q, zs, sp, **kw: vertical.interpolate_hybrid_to_height_levels(
        d, targets, t, q, zs, sp, A=A, B=B, **kw
    )


@pytest.mark.parametrize("function", ["pressure", "height"])
def test_hybrid_interpolation_missing_and_ambiguous_sp(function):
    call = _hybrid_calls(function)
    targets = [30000.0] if function == "pressure" else [1500.0]

    sp = _fl([f for f in _sp() if (f.get("time.step"), int(f.get("ensemble.member"))) != (STEPS[1], 1)])
    with pytest.raises(ValueError, match=r'"sp" holds 5 field sets.*has no matching field set'):
        call(_hd(), targets, _t(), _q(), _hzs(), sp)

    sp = _fl(list(_sp()) + [_field(0, "sp", "surface", _sp_values(0) + 1.0, STEPS[0], 0)])
    with pytest.raises(ValueError, match=r'"sp" must contain exactly one field for each data column'):
        call(_hd(), targets, _t(), _q(), _hzs(), sp)

    with pytest.raises(ValueError, match='"sp" must be a Field or a FieldList'):
        call(_hd(), targets, _t(), _q(), _hzs(), None)


@pytest.mark.parametrize("function", ["pressure", "height"])
def test_hybrid_interpolation_target_aux_and_ab_errors(function):
    call = _hybrid_calls(function)
    targets = [30000.0] if function == "pressure" else [1500.0]
    name = "p" if function == "pressure" else "h"

    # aux not given together
    with pytest.raises(ValueError, match=f"aux_bottom_data and aux_bottom_{name} must be provided together"):
        call(_hd(), targets, _t(), _q(), _hzs(), _sp(), aux_bottom_data=1.0)
    with pytest.raises(ValueError, match=f"aux_top_data and aux_top_{name} must be provided together"):
        call(_hd(), targets, _t(), _q(), _hzs(), _sp(), **{f"aux_top_{name}": 1.0})

    # aux of a column are missing
    aux = _single_fl("x", lambda n: 1.0 + GRID, [k for k in KEYS if k != (STEPS[2], 1)])
    with pytest.raises(ValueError, match=r'"aux_bottom_data" holds 5 field sets.*has no matching field set'):
        call(_hd(), targets, _t(), _q(), _hzs(), _sp(), **{"aux_bottom_data": aux, f"aux_bottom_{name}": 1.0})

    # targets: invalid, missing for a column
    for bad in (None, [], [[1.0, 2.0]]):
        with pytest.raises(ValueError, match="Invalid input for"):
            call(_hd(), bad, _t(), _q(), _hzs(), _sp())
    tgt = _target_fl(lambda n, k: 30000.0 + 0.0 * GRID, lambda n: 1)
    tgt = _fl([f for f in tgt if (f.get("time.step"), int(f.get("ensemble.member"))) != (STEPS[0], 0)])
    with pytest.raises(ValueError, match=r'"target_.*" holds 5 target sets.*has no matching target set'):
        call(_hd(), tgt, _t(), _q(), _hzs(), _sp())

    # data
    with pytest.raises(ValueError, match="at least one field"):
        call(_fl([]), targets, _t(), _q(), _hzs(), _sp())

    # A and B cannot be inferred from the metadata
    import earthkit.meteo.vertical.fieldlist as vertical

    with pytest.raises(ValueError, match="could not be inferred"):
        if function == "pressure":
            vertical.interpolate_hybrid_to_pressure_levels(_hd(), targets, _sp())
        else:
            vertical.interpolate_hybrid_to_height_levels(_hd(), targets, _t(), _q(), _hzs(), _sp())


def test_interpolate_hybrid_to_height_levels_missing_partners():
    import earthkit.meteo.vertical.fieldlist as vertical

    call = _hybrid_calls("height")
    targets = [1500.0]

    # t or q misses a column
    for name in ("t", "q"):
        fl = {"t": _t(), "q": _q()}[name]
        fl = _fl([f for f in fl if (f.get("time.step"), int(f.get("ensemble.member"))) != (STEPS[1], 1)])
        t, q = (fl, _q()) if name == "t" else (_t(), fl)
        with pytest.raises(ValueError, match=rf'"{name}" holds 5 columns.*has no matching column'):
            call(_hd(), targets, t, q, _hzs(), _sp())

    # q on other levels
    q = _profile_fl("q", _q_values, "hybrid", (1, 2, 3), keys=_other(2))
    with pytest.raises(ValueError, match=r'Levels of "q"'):
        call(_hd(), targets, _t(), q, _hzs(), _sp())

    # zs misses a column, is ambiguous, is a profile or is not given
    zs = _fl([f for f in _hzs() if (f.get("time.step"), int(f.get("ensemble.member"))) != (STEPS[2], 0)])
    with pytest.raises(ValueError, match=r'"zs" holds 5 field sets.*has no matching field set'):
        call(_hd(), targets, _t(), _q(), zs, _sp())
    zs = _fl(list(_hzs()) + [_field(0, "z", "surface", 1.0 + GRID, STEPS[0], 0)])
    with pytest.raises(ValueError, match=r'"zs" must contain exactly one field for each data column'):
        call(_hd(), targets, _t(), _q(), zs, _sp())
    with pytest.raises(ValueError, match=r'"zs" must contain single-level fields'):
        call(_hd(), targets, _t(), _q(), _q(), _sp())
    # zs is not given: an error unless the computation does not use it
    with pytest.raises(ValueError, match=ZS_REQUIRED_HYBRID):
        vertical.interpolate_hybrid_to_height_levels(_hd(), targets, _t(), _q(), None, _sp(), A=A, B=B)
    with pytest.raises(ValueError, match='"t" must be a Field or a FieldList'):
        vertical.interpolate_hybrid_to_height_levels(_hd(), targets, None, _q(), _hzs(), _sp(), A=A, B=B)
