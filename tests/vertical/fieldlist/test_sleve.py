# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

"""FieldList interpolate_to_pressure_levels and the SLEVE interpolation functions.

The inputs hold several steps x members (6 columns), in a shuffled order and interleaved: the
fields of the columns are mixed and the levels of a column are in an arbitrary order. The expected
values are computed here from the definitions with plain numpy, and compared with the array
functions column by column.
"""

import datetime
import os

import numpy as np
import pytest

from earthkit.meteo.utils.testing import NO_EKD, earthkit_test_data_path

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

# model levels (the level 1 is the highest), the metadata of the fields
MLEVELS = (1, 2, 3, 4, 5)
# pressure levels (hPa)
PLEVELS = (850, 700, 500, 300)

THETA_TYPE = "potential_temperature"


def _perm():
    # the columns in the order they appear in the data (shuffled)
    return [KEYS[i] for i in (3, 0, 5, 1, 4, 2)]


def _other():
    # another shuffled order of the columns
    return [KEYS[j] for j in (2, 4, 0, 5, 1, 3)]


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


def _single_fl(variable, values, keys, units="1"):
    return _fl([_field(0, variable, "surface", values(_index(s, m)), s, m, units) for s, m in keys])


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


def _stack(values, n, levels):
    """The values of the column ``n`` with the levels in ascending order: shape (nlev, 2, 3)."""
    return np.stack([np.broadcast_to(values(n, lev), SHAPE) for lev in sorted(levels)])


# --------------------------------------------------------------------------------------
# interpolate_to_pressure_levels
# --------------------------------------------------------------------------------------


def _d_values(n, level):
    return 10.0 * n + 3.0 * level + 0.1 * GRID


def _p_values(n, level):
    # Pa, increases with the model level
    return 20000.0 + 15000.0 * (level - 1) + 100.0 * n + 10.0 * GRID


def _d():
    return _profile_fl("d", _d_values, "hybrid", MLEVELS, units="K")


def _p():
    return _profile_fl("p", _p_values, "hybrid", MLEVELS, keys=_other(), units="Pa")


def _ref_interp(coords, values, targets, aux=()):
    """Linear interpolation with ``np.interp`` at every grid point, NaN outside the coordinates."""
    pts = [(np.broadcast_to(c, SHAPE), np.broadcast_to(v, SHAPE)) for c, v in list(zip(coords, values)) + list(aux)]
    res = []
    for target in targets:
        out = np.empty(SHAPE)
        for idx in np.ndindex(SHAPE):
            c = np.array([p[0][idx] for p in pts])
            v = np.array([p[1][idx] for p in pts])
            order = np.argsort(c)
            out[idx] = np.interp(target, c[order], v[order], left=np.nan, right=np.nan)
        res.append(out)
    return res


def _pressure_expected(targets_pa, n, aux=()):
    sorted_targets = sorted(targets_pa)
    values = _ref_interp(
        [_p_values(n, lev) for lev in MLEVELS], [_d_values(n, lev) for lev in MLEVELS], sorted_targets, aux
    )
    # the pressure levels are stored in hPa
    return [(t / 100.0, v) for t, v in zip(sorted_targets, values)]


def test_interpolate_to_pressure_levels_multicolumn():
    import earthkit.meteo.vertical.fieldlist as vertical

    targets = [60000.0, 25000.0, 5000.0, 79000.0]
    out = vertical.interpolate_to_pressure_levels(_d(), _p(), targets)

    # the levels are sorted: the 5000 Pa is outside the pressure range of the columns
    expected = _columns(lambda n: _pressure_expected(targets, n))
    _check(out, expected, "d", "K", "pressure")
    assert [out[i].get("vertical.level") for i in range(4)] == pytest.approx([50.0, 250.0, 600.0, 790.0])
    assert np.isnan(out[0].to_numpy()).all()
    assert not np.isnan(out[1].to_numpy()).any()

    # the same as the array function, column by column
    from earthkit.meteo.vertical import array

    for i, (step, member) in enumerate(_perm()):
        n = _index(step, member)
        ref = array.interpolate_to_pressure_levels(
            _stack(_d_values, n, MLEVELS), _stack(_p_values, n, MLEVELS), targets, vertical_dim=0
        )
        for j in range(4):
            np.testing.assert_array_equal(out[4 * i + j].to_numpy(), ref[j])


def test_interpolate_to_pressure_levels_single_column_and_units():
    import earthkit.meteo.vertical.fieldlist as vertical

    sel = {"time.step": STEPS[1], "ensemble.member": 1}
    n = _index(STEPS[1], 1)
    d, p = _d().sel(sel), _p().sel(sel)
    assert len(d) == 5

    # a scalar target
    out = vertical.interpolate_to_pressure_levels(d, p, 60000.0)
    _check(out, [(STEPS[1], 1, _pressure_expected([60000.0], n))], "d", "K", "pressure")

    # hPa, any order and numpy arrays
    out = vertical.interpolate_to_pressure_levels(d, p, np.array([790, 250, 600]), target_p_units="hPa")
    _check(out, [(STEPS[1], 1, _pressure_expected([25000.0, 60000.0, 79000.0], n))], "d", "K", "pressure")

    # one column of p is used for all the columns of the data
    out = vertical.interpolate_to_pressure_levels(_d(), p, [60000.0])
    assert len(out) == 6
    for i, (step, member) in enumerate(_perm()):
        values = _ref_interp(
            [_p_values(n, lev) for lev in MLEVELS], [_d_values(_index(step, member), lev) for lev in MLEVELS], [60000.0]
        )[0]
        np.testing.assert_allclose(out[i].to_numpy(), values, rtol=1e-9)


def test_interpolate_to_pressure_levels_interpolation_modes():
    import earthkit.meteo.vertical.fieldlist as vertical
    from earthkit.meteo.vertical import array

    targets = [60000.0, 25000.0]
    for mode in ("linear", "log", "nearest"):
        out = vertical.interpolate_to_pressure_levels(_d(), _p(), targets, interpolation=mode)
        assert len(out) == 12
        for i, (step, member) in enumerate(_perm()):
            n = _index(step, member)
            ref = array.interpolate_to_pressure_levels(
                _stack(_d_values, n, MLEVELS), _stack(_p_values, n, MLEVELS), targets, interpolation=mode
            )
            for j in range(2):
                np.testing.assert_array_equal(out[2 * i + j].to_numpy(), ref[j])

    # nearest and linear differ
    lin = vertical.interpolate_to_pressure_levels(_d(), _p(), targets)
    near = vertical.interpolate_to_pressure_levels(_d(), _p(), targets, interpolation="nearest")
    assert not np.allclose(lin[0].to_numpy(), near[0].to_numpy())


def test_interpolate_to_pressure_levels_p_from_the_pressure_levels():
    import earthkit.meteo.vertical.fieldlist as vertical

    def values(n, level):
        return 250.0 - 0.1 * level + 2.0 * n + 0.05 * GRID

    d = _profile_fl("t", values, "pressure", PLEVELS, units="K")
    targets = [40000.0, 100000.0, 60000.0, 20000.0]
    out = vertical.interpolate_to_pressure_levels(d, None, targets)

    coords = [level * 100.0 for level in PLEVELS]

    def expected(n):
        st = sorted(targets)
        vals = _ref_interp(coords, [values(n, lev) for lev in PLEVELS], st)
        return [(t / 100.0, v) for t, v in zip(st, vals)]

    _check(out, _columns(expected), "t", "K", "pressure")
    # the levels 200 and 1000 hPa are outside the range of the levels
    assert np.isnan(out[0].to_numpy()).all() and np.isnan(out[3].to_numpy()).all()

    # p is optional, as is the keyword
    out2 = vertical.interpolate_to_pressure_levels(d, target_p=targets)
    for f, g in zip(out, out2):
        np.testing.assert_array_equal(f.to_numpy(), g.to_numpy())

    # the levels must be pressure levels
    with pytest.raises(ValueError, match="pressure levels"):
        vertical.interpolate_to_pressure_levels(_d(), None, targets)


def test_interpolate_to_pressure_levels_aux():
    import earthkit.meteo.vertical.fieldlist as vertical

    def aux_values(n):
        return -5.0 + n + GRID

    aux_min = _single_fl("a", aux_values, _other(), units="K")
    targets = [15000.0, 90000.0, 60000.0]
    out = vertical.interpolate_to_pressure_levels(
        _d(),
        _p(),
        targets,
        aux_min_level_data=aux_min,
        aux_min_level_coord=10000.0,
        aux_max_level_data=7.0,
        aux_max_level_coord=100000.0,
    )

    def expected(n):
        aux = [(10000.0, aux_values(n)), (100000.0, np.full(SHAPE, 7.0))]
        return _pressure_expected(targets, n, aux)

    _check(out, _columns(expected), "d", "K", "pressure")
    # extrapolated by the aux data
    assert not np.isnan(out[0].to_numpy()).any() and not np.isnan(out[2].to_numpy()).any()

    # the aux coordinate can be a FieldList, as the data
    coord = _single_fl("c", lambda n: 10000.0 + 0.0 * GRID, _other(), units="Pa")
    out2 = vertical.interpolate_to_pressure_levels(
        _d(),
        _p(),
        targets,
        aux_min_level_data=aux_min,
        aux_min_level_coord=coord,
        aux_max_level_data=7.0,
        aux_max_level_coord=100000.0,
    )
    for f, g in zip(out, out2):
        np.testing.assert_array_equal(f.to_numpy(), g.to_numpy())

    with pytest.raises(ValueError, match="aux_min_level_data and aux_min_level_coord"):
        vertical.interpolate_to_pressure_levels(_d(), _p(), targets, aux_min_level_data=aux_min)
    with pytest.raises(ValueError, match="aux_max_level_data and aux_max_level_coord"):
        vertical.interpolate_to_pressure_levels(_d(), _p(), targets, aux_max_level_coord=1.0)


def test_interpolate_to_pressure_levels_column_keys():
    import earthkit.meteo.vertical.fieldlist as vertical

    targets = [60000.0, 25000.0]
    keys = ["time.step", "ensemble.member"]
    out = vertical.interpolate_to_pressure_levels(_d(), _p(), targets, column_keys=keys)
    ref = vertical.interpolate_to_pressure_levels(_d(), _p(), targets)
    _check(out, _columns(lambda n: _pressure_expected(targets, n)), "d", "K", "pressure")
    assert len(out) == len(ref) == 12
    for f, g in zip(out, ref):
        np.testing.assert_array_equal(f.to_numpy(), g.to_numpy())

    # with fewer keys several columns are mixed
    with pytest.raises(ValueError, match="column_keys"):
        vertical.interpolate_to_pressure_levels(_d(), _p(), targets, column_keys=["time.step"])
    with pytest.raises(ValueError, match="vertical key"):
        vertical.interpolate_to_pressure_levels(_d(), _p(), targets, column_keys=["vertical.level"])


def test_interpolate_to_pressure_levels_errors():
    import earthkit.meteo.vertical.fieldlist as vertical

    d, p = _d(), _p()

    # the targets
    with pytest.raises(ValueError, match="target_p"):
        vertical.interpolate_to_pressure_levels(d, p)
    with pytest.raises(ValueError, match="target_p"):
        vertical.interpolate_to_pressure_levels(d, p, [])
    with pytest.raises(ValueError, match="target_p"):
        vertical.interpolate_to_pressure_levels(d, p, [[1.0, 2.0]])
    with pytest.raises(ValueError, match="target_p"):
        vertical.interpolate_to_pressure_levels(d, p, "a")
    with pytest.raises(ValueError, match="out of range"):
        vertical.interpolate_to_pressure_levels(d, p, [60000.0, 200000.0])
    with pytest.raises(ValueError, match="out of range"):
        vertical.interpolate_to_pressure_levels(d, p, [0.005], target_p_units="hPa")
    with pytest.raises(ValueError, match="target_p_units"):
        vertical.interpolate_to_pressure_levels(d, p, [600.0], target_p_units="bar")

    # p is not a FieldList
    with pytest.raises(ValueError, match='"p" must be'):
        vertical.interpolate_to_pressure_levels(d, np.arange(5.0), [60000.0])

    # p without a column of the data
    p_missing = p.sel({"time.step": STEPS[:2]})
    with pytest.raises(ValueError, match="p"):
        vertical.interpolate_to_pressure_levels(d, p_missing, [60000.0])

    # p with other levels
    p_levels = p.sel({"vertical.level": [1, 2, 3, 4]})
    with pytest.raises(ValueError, match="p"):
        vertical.interpolate_to_pressure_levels(d, p_levels, [60000.0])

    # the data are not a FieldList
    with pytest.raises(ValueError):
        vertical.interpolate_to_pressure_levels(np.zeros((5, 2, 3)), p, [60000.0])


# --------------------------------------------------------------------------------------
# interpolate_sleve_to_coord_levels and interpolate_sleve_to_theta_levels
# --------------------------------------------------------------------------------------

# the coordinate is not monotonic: the targets between 295 and 305 are found in several layers
COORD_BASE = (310.0, 300.0, 305.0, 295.0, 290.0)
TARGETS = [297.0, 302.5, 308.0, 292.0, 400.0]


def _s_values(n, level):
    return 100.0 * n + 10.0 * level + GRID


def _h_values(n, level):
    # the height decreases with the level number
    return 5000.0 - 1000.0 * level + 10.0 * n + GRID


def _c_values(n, level):
    return COORD_BASE[level - 1] + 0.1 * n + 0.05 * GRID


def _s():
    return _profile_fl("s", _s_values, "hybrid", MLEVELS, units="m")


def _h():
    return _profile_fl("h", _h_values, "hybrid", MLEVELS, keys=_other(), units="m")


def _c():
    return _profile_fl("c", _c_values, "hybrid", MLEVELS, keys=_other(), units="K")


def _lin(n, layer, t):
    """Linear interpolation of the data of the column n in the layer (k-1, k), layer=(k-1, k)."""
    k1, k2 = (layer[0] + 1, layer[1] + 1)  # model levels
    c1, c2 = _c_values(n, k1), _c_values(n, k2)
    d1, d2 = _s_values(n, k1), _s_values(n, k2)
    r = (t - c1) / (c2 - c1)
    return (1 - r) * d1 + r * d2


# the layer (pair of consecutive levels, 0-based) enclosing the target, for each folding mode
LAYERS = {
    297.0: {"low_fold": (2, 3), "high_fold": (2, 3), "undef_fold": (2, 3)},
    # found in the layers (0, 1), (1, 2) and (2, 3) with the heights of the lower levels decreasing
    302.5: {"low_fold": (2, 3), "high_fold": (0, 1), "undef_fold": None},
    308.0: {"low_fold": (0, 1), "high_fold": (0, 1), "undef_fold": (0, 1)},
    292.0: {"low_fold": (3, 4), "high_fold": (3, 4), "undef_fold": (3, 4)},
    400.0: {"low_fold": None, "high_fold": None, "undef_fold": None},
}


def _sleve_expected(n, mode):
    res = []
    for t in TARGETS:
        layer = LAYERS[t][mode]
        res.append((t, np.full(SHAPE, np.nan) if layer is None else _lin(n, layer, t)))
    return res


@pytest.mark.parametrize("mode", ["low_fold", "high_fold", "undef_fold"])
def test_interpolate_sleve_to_coord_levels_multicolumn(mode):
    import earthkit.meteo.vertical.fieldlist as vertical
    from earthkit.meteo.vertical import array

    out = vertical.interpolate_sleve_to_coord_levels(_s(), _h(), _c(), TARGETS, "temperature", folding_mode=mode)

    _check(out, _columns(lambda n: _sleve_expected(n, mode)), "s", "m", "temperature")

    # the same as the array function, column by column
    for i, (step, member) in enumerate(_perm()):
        n = _index(step, member)
        ref = array.interpolate_sleve_to_coord_levels(
            _stack(_s_values, n, MLEVELS),
            _stack(_h_values, n, MLEVELS),
            _stack(_c_values, n, MLEVELS),
            TARGETS,
            folding_mode=mode,
            vertical_dim=0,
        )
        for j in range(len(TARGETS)):
            np.testing.assert_array_equal(out[len(TARGETS) * i + j].to_numpy(), ref[j])


def test_interpolate_sleve_to_coord_levels_default_mode_and_levels():
    import earthkit.meteo.vertical.fieldlist as vertical

    # the default is undef_fold; the targets are not sorted and keep their order
    out = vertical.interpolate_sleve_to_coord_levels(_s(), _h(), _c(), TARGETS, "temperature")
    _check(out, _columns(lambda n: _sleve_expected(n, "undef_fold")), "s", "m", "temperature")
    assert [f.get("vertical.level") for f in out[:5]] == TARGETS
    assert np.isnan(out[1].to_numpy()).all()

    # the level type is whatever is given
    out = vertical.interpolate_sleve_to_coord_levels(_s(), _h(), _c(), 297.0, "height_above_ground_level")
    assert len(out) == 6
    assert {f.get("vertical.level_type") for f in out} == {"height_above_ground_level"}
    assert {f.get("vertical.level") for f in out} == {297.0}

    with pytest.raises(ValueError, match="folding_mode|Unsupported mode"):
        vertical.interpolate_sleve_to_coord_levels(_s(), _h(), _c(), TARGETS, "temperature", folding_mode="a")


def test_interpolate_sleve_to_coord_levels_single_column_and_column_keys():
    import earthkit.meteo.vertical.fieldlist as vertical

    sel = {"time.step": STEPS[2], "ensemble.member": 0}
    n = _index(STEPS[2], 0)
    s, h, c = _s().sel(sel), _h().sel(sel), _c().sel(sel)

    out = vertical.interpolate_sleve_to_coord_levels(s, h, c, [297.0], "temperature", "low_fold")
    _check(out, [(STEPS[2], 0, [(297.0, _lin(n, (2, 3), 297.0))])], "s", "m", "temperature")

    # h and c for one column are used for all the columns
    out = vertical.interpolate_sleve_to_coord_levels(_s(), h, c, [297.0], "temperature")
    assert len(out) == 6
    for i, (step, member) in enumerate(_perm()):
        m = _index(step, member)
        c1, c2 = _c_values(n, 3), _c_values(n, 4)
        r = (297.0 - c1) / (c2 - c1)
        expected = (1 - r) * _s_values(m, 3) + r * _s_values(m, 4)
        np.testing.assert_allclose(out[i].to_numpy(), expected, rtol=1e-12)

    keys = ["time.step", "ensemble.member"]
    out = vertical.interpolate_sleve_to_coord_levels(_s(), _h(), _c(), TARGETS, "temperature", column_keys=keys)
    ref = vertical.interpolate_sleve_to_coord_levels(_s(), _h(), _c(), TARGETS, "temperature")
    assert len(out) == len(ref) == 30
    for f, g in zip(out, ref):
        assert f.get("time.step") == g.get("time.step")
        np.testing.assert_array_equal(f.to_numpy(), g.to_numpy())

    with pytest.raises(ValueError, match="column_keys"):
        vertical.interpolate_sleve_to_coord_levels(_s(), _h(), _c(), TARGETS, "temperature", column_keys=["time.step"])
    with pytest.raises(ValueError, match="vertical key"):
        vertical.interpolate_sleve_to_coord_levels(
            _s(), _h(), _c(), TARGETS, "temperature", column_keys=["vertical.level"]
        )


def test_interpolate_sleve_to_coord_levels_errors():
    import earthkit.meteo.vertical.fieldlist as vertical

    s, h, c = _s(), _h(), _c()

    # coord_type is required
    with pytest.raises(TypeError, match="coord_type"):
        vertical.interpolate_sleve_to_coord_levels(s, h, c, TARGETS)
    with pytest.raises(ValueError, match="coord_type"):
        vertical.interpolate_sleve_to_coord_levels(s, h, c, TARGETS, None)

    # targets
    for target in ([], [[1.0, 2.0]], None, "a", c):
        with pytest.raises(ValueError, match="target_coords"):
            vertical.interpolate_sleve_to_coord_levels(s, h, c, target, "temperature")

    # the partners must be FieldLists
    with pytest.raises(ValueError, match='"h" must be'):
        vertical.interpolate_sleve_to_coord_levels(s, np.zeros((5, 2, 3)), c, TARGETS, "temperature")
    with pytest.raises(ValueError, match='"coord" must be'):
        vertical.interpolate_sleve_to_coord_levels(s, h, None, TARGETS, "temperature")

    # a column without partner
    with pytest.raises(ValueError, match="coord"):
        vertical.interpolate_sleve_to_coord_levels(s, h, c.sel({"time.step": STEPS[:2]}), TARGETS, "temperature")
    with pytest.raises(ValueError, match="h"):
        vertical.interpolate_sleve_to_coord_levels(s, h.sel({"ensemble.member": 0}), c, TARGETS, "temperature")

    # partners with other levels
    with pytest.raises(ValueError, match="coord"):
        vertical.interpolate_sleve_to_coord_levels(
            s, h, c.sel({"vertical.level": [1, 2, 3, 4]}), TARGETS, "temperature"
        )
    with pytest.raises(ValueError, match="h"):
        vertical.interpolate_sleve_to_coord_levels(
            s, h.sel({"vertical.level": [2, 3, 4, 5]}), c, TARGETS, "temperature"
        )

    # several columns of a partner with the same metadata
    with pytest.raises(ValueError, match="coord"):
        vertical.interpolate_sleve_to_coord_levels(s, h, _fl(list(c) + list(c)), TARGETS, "temperature")


@pytest.mark.parametrize("mode", ["low_fold", "high_fold", "undef_fold"])
@pytest.mark.parametrize("units", ["K", "cK"])
def test_interpolate_sleve_to_theta_levels_multicolumn(mode, units):
    import earthkit.meteo.vertical.fieldlist as vertical
    from earthkit.meteo.vertical import array

    scale = {"K": 1.0, "cK": 100.0}[units]
    targets = [t * scale for t in TARGETS]
    out = vertical.interpolate_sleve_to_theta_levels(_s(), _h(), _c(), targets, target_t_units=units, folding_mode=mode)

    # the output levels are in K
    _check(out, _columns(lambda n: _sleve_expected(n, mode)), "s", "m", THETA_TYPE)

    for i, (step, member) in enumerate(_perm()):
        n = _index(step, member)
        ref = array.interpolate_sleve_to_theta_levels(
            _stack(_s_values, n, MLEVELS),
            _stack(_h_values, n, MLEVELS),
            _stack(_c_values, n, MLEVELS),
            targets,
            target_t_units=units,
            folding_mode=mode,
            vertical_dim=0,
        )
        for j in range(len(targets)):
            np.testing.assert_array_equal(out[len(targets) * i + j].to_numpy(), ref[j])


def test_interpolate_sleve_to_theta_levels_options_and_errors():
    import earthkit.meteo.vertical.fieldlist as vertical

    s, h, th = _s(), _h(), _c()

    # defaults, a scalar and the column keys
    out = vertical.interpolate_sleve_to_theta_levels(s, h, th, 297.0)
    assert len(out) == 6
    _check(out, _columns(lambda n: [(297.0, _lin(n, (2, 3), 297.0))]), "s", "m", THETA_TYPE)
    out2 = vertical.interpolate_sleve_to_theta_levels(
        s, h, th, 297.0, column_keys=["time.step", "ensemble.member"], folding_mode="undef_fold"
    )
    for f, g in zip(out, out2):
        np.testing.assert_array_equal(f.to_numpy(), g.to_numpy())

    # one column
    sel = {"time.step": STEPS[0], "ensemble.member": 1}
    one = vertical.interpolate_sleve_to_theta_levels(
        s.sel(sel), h.sel(sel), th.sel(sel), [308.0, 297.0], "K", "low_fold"
    )
    n = _index(STEPS[0], 1)
    _check(
        one, [(STEPS[0], 1, [(308.0, _lin(n, (0, 1), 308.0)), (297.0, _lin(n, (2, 3), 297.0))])], "s", "m", THETA_TYPE
    )

    # errors raised by the array function
    with pytest.raises(ValueError, match="out of range"):
        vertical.interpolate_sleve_to_theta_levels(s, h, th, [2000.0])
    with pytest.raises(ValueError, match="out of range"):
        vertical.interpolate_sleve_to_theta_levels(s, h, th, [2.0e6], target_t_units="cK")
    with pytest.raises(ValueError, match="out of range"):
        vertical.interpolate_sleve_to_theta_levels(s, h, th, [50.0], target_t_units="cK")
    with pytest.raises(ValueError, match="th_tc_units"):
        vertical.interpolate_sleve_to_theta_levels(s, h, th, [297.0], target_t_units="C")
    with pytest.raises(ValueError, match="mode"):
        vertical.interpolate_sleve_to_theta_levels(s, h, th, [297.0], folding_mode="a")

    # targets and partners
    with pytest.raises(ValueError, match="target_theta"):
        vertical.interpolate_sleve_to_theta_levels(s, h, th, [])
    with pytest.raises(ValueError, match='"theta" must be'):
        vertical.interpolate_sleve_to_theta_levels(s, h, 300.0, [297.0])
    with pytest.raises(ValueError, match="theta"):
        vertical.interpolate_sleve_to_theta_levels(s, h, th.sel({"time.step": STEPS[:2]}), [297.0])
    with pytest.raises(ValueError, match="h"):
        vertical.interpolate_sleve_to_theta_levels(s, h.sel({"vertical.level": [1, 2, 3, 4]}), th, [297.0])


def test_exported_from_the_fieldlist_package():
    import earthkit.meteo.vertical.fieldlist as vertical
    from earthkit.meteo.vertical.fieldlist import interpolation

    for name in (
        "interpolate_to_pressure_levels",
        "interpolate_sleve_to_coord_levels",
        "interpolate_sleve_to_theta_levels",
    ):
        assert getattr(vertical, name) is getattr(interpolation, name)


# --------------------------------------------------------------------------------------
# GRIB template
# --------------------------------------------------------------------------------------


def test_interpolate_sleve_to_theta_levels_grib_template(tmp_path):
    import earthkit.data as ekd

    path = os.path.join(earthkit_test_data_path("test-data"), "tq_ml137.grib2")
    if not os.path.exists(path):
        pytest.skip(f"{path} is not available")

    import earthkit.meteo.vertical.fieldlist as vertical

    t = ekd.from_source("file", path).to_fieldlist().sel({"parameter.variable": "t"})
    assert len(t) == 137
    levels = t.get("vertical.level")
    shape = t[0].to_numpy().shape

    # the potential temperature increases and the height decreases with the model level
    theta = _fl([f.set(values=np.full(shape, 250.0 + 2.0 * lev)) for f, lev in zip(t, levels)])
    h = _fl([f.set(values=np.full(shape, 20000.0 - 140.0 * lev)) for f, lev in zip(t, levels)])

    targets = [301.0, 401.0, 100.0]
    out = vertical.interpolate_sleve_to_theta_levels(t, h, theta, targets)
    assert len(out) == 3
    assert [f.get("vertical.level_type") for f in out] == [THETA_TYPE] * 3
    assert [f.get("vertical.level") for f in out] == targets
    assert {f.get("parameter.variable") for f in out} == {"t"}
    # theta = 301 K halfway between the model levels 25 and 26 (the levels are 1..137)
    lev = np.asarray(levels)
    for f, target in zip(out[:2], targets):
        k = int(np.where(250.0 + 2.0 * lev < target)[0][-1])
        assert 250.0 + 2.0 * lev[k + 1] - target == 1.0 and target - (250.0 + 2.0 * lev[k]) == 1.0
        expected = 0.5 * (t[k].to_numpy() + t[k + 1].to_numpy())
        np.testing.assert_allclose(f.to_numpy(), expected, rtol=1e-6)
    # outside the range of theta (252 .. 524)
    assert np.isnan(out[2].to_numpy()).all()

    # the level type and the levels are written to, and read from, GRIB
    target = os.path.join(str(tmp_path), "theta.grib")
    out.to_target("file", target)
    res = ekd.from_source("file", target).to_fieldlist()
    assert len(res) == 3
    assert [f.get("vertical.level_type") for f in res] == [THETA_TYPE] * 3
    assert [f.get("vertical.level") for f in res] == targets
    for f, g in zip(out, res):
        np.testing.assert_allclose(g.to_numpy(), f.to_numpy(), rtol=1e-5, equal_nan=True)
