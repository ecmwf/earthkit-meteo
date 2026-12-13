# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

import datetime

import numpy as np
import pytest

from earthkit.meteo.utils.testing import NO_EKD

pytestmark = pytest.mark.skipif(NO_EKD, reason="EKD is not installed")

SHAPE = (2, 3)
LAT = np.array([[10.0, 10.0, 10.0], [20.0, 20.0, 20.0]])
LON = np.array([[0.0, 5.0, 10.0], [0.0, 5.0, 10.0]])
BASE = datetime.datetime(2018, 8, 1, 12)
HOURS = datetime.timedelta(hours=1)

LEVELS = (300, 500, 850)
STEPS = (0 * HOURS, 6 * HOURS, 12 * HOURS)
MEMBERS = (0, 1)
# (step, member) of the columns, in the order of their first appearance in the tests
KEYS = [(s, m) for s in STEPS for m in MEMBERS]


def _field(level, variable="t", level_type="pressure", value=0.0, step=None, member=None, base=BASE):
    from earthkit.data import Field

    kwargs = {}
    if step is not None:
        kwargs["time"] = {"base_datetime": base, "step": step}
    if member is not None:
        kwargs["ensemble"] = {"member": member}
    return Field.from_components(
        values=np.full(SHAPE, float(value)),
        parameter={"variable": variable, "units": "K"},
        vertical={"level": level, "level_type": level_type},
        geography={"latitudes": LAT, "longitudes": LON},
        **kwargs,
    )


def _fl(fields):
    from earthkit.data import FieldList

    return FieldList.from_fields(list(fields))


def _code(step, member):
    # identifies a column in the values
    return 1000.0 * STEPS.index(step) + 100.0 * member


def _profile(step, member, variable="t", levels=LEVELS, scale=1.0, level_type="pressure"):
    base = _code(step, member)
    return [
        _field(level, variable=variable, level_type=level_type, value=scale * (base + level), step=step, member=member)
        for level in levels
    ]


def _interleaved(columns):
    """Fields level by level: the fields of the columns are interleaved, not grouped."""
    n = max(len(c) for c in columns)
    return [c[i] for i in range(n) for c in columns if i < len(c)]


def _perm():
    # the columns in a shuffled order
    return [KEYS[i] for i in (3, 0, 5, 1, 4, 2)]


def _shuffled_t(variable="t", scale=1.0):
    columns = [_profile(s, m, variable=variable, scale=scale, levels=(850, 300, 500)) for s, m in _perm()]
    return _fl(_interleaved(columns))


def _sp(step=None, member=None, value=1000.0, variable="sp", level=0, level_type="surface"):
    return _field(level, variable=variable, level_type=level_type, value=value, step=step, member=member)


def _sps(scale=1.0):
    # one sp for each column, in yet another order
    return _fl([_sp(s, m, value=scale * (_code(s, m) / 10.0 + 1.0)) for s, m in reversed(_perm())])


def _step_member(fields):
    return [(f.get("time.step"), int(f.get("ensemble.member"))) for f in fields]


# --------------------------------------------------------------------------------------
# several columns
# --------------------------------------------------------------------------------------


def test_iter_columns_shuffled_and_interleaved():
    from earthkit.meteo.vertical.fieldlist.multicolumn import ColumnInputs, iter_columns

    sp = _sps()
    cols = list(
        iter_columns(
            _shuffled_t(),
            "t",
            profiles={"q": _shuffled_t("q", 2.0)},
            singles={"sp": sp, "zs": 7.0, "aux": None},
        )
    )

    # the columns are in order of the first appearance
    assert len(cols) == 6
    assert [c.index for c in cols] == list(range(6))
    for c, (step, member) in zip(cols, _perm()):
        assert isinstance(c, ColumnInputs)
        base = _code(step, member)

        # levels ascending, in the metadata units
        np.testing.assert_array_equal(c.levels, [300.0, 500.0, 850.0])
        assert list(c.fields.get("vertical.level")) == [300, 500, 850]
        assert c.data.shape == (3, *SHAPE)
        for i, level in enumerate(LEVELS):
            np.testing.assert_array_equal(c.data[i], np.full(SHAPE, base + level))
            # the partner profile: same column, same levels
            np.testing.assert_array_equal(c.profiles["q"][i], np.full(SHAPE, 2.0 * (base + level)))

        # the template is the lowest level field of the column
        assert c.template.get("vertical.level") == 300
        assert c.template.get("time.step") == step
        assert int(c.template.get("ensemble.member")) == member
        assert c.template.get("parameter.variable") == "t"
        assert c.template.get("time.base_datetime") == BASE

        # the single-level partner of the column
        assert c.single_fields["sp"].get("time.step") == step
        assert int(c.single_fields["sp"].get("ensemble.member")) == member
        np.testing.assert_array_equal(c.singles["sp"], np.full(SHAPE, base / 10.0 + 1.0))
        assert c.singles["zs"] == 7.0
        assert c.single_fields["zs"] == 7.0
        assert c.singles["aux"] is None
        assert c.single_fields["aux"] is None
        assert c.targets == {}


def test_iter_columns_output_order_values_and_metadata():
    from earthkit.meteo.vertical.fieldlist.multicolumn import collect, column_fieldlist, iter_columns

    results = []
    for c in iter_columns(_shuffled_t(), "t", profiles={"q": _shuffled_t("q", 2.0)}, singles={"sp": _sps()}):
        # a result with 2 output levels (not the data levels), q + sp and t - sp
        values = np.stack([c.profiles["q"][0] + c.singles["sp"], c.data[2] - c.singles["sp"]])
        results.append(
            column_fieldlist(
                values,
                c,
                vertical={"level_type": "hybrid"},
                levels=[11, 5],
                param_name="geopotential",
            )
        )
    out = collect(results)

    # columns by first appearance, then the order of the levels of the function
    assert len(out) == 12
    assert _step_member(out) == [k for k in _perm() for _ in range(2)]
    assert list(out.get("vertical.level")) == [11, 5] * 6
    assert set(out.get("vertical.level_type")) == {"hybrid"}
    assert set(out.get("parameter.variable")) == {"z"}
    assert set(out.get("time.base_datetime")) == {BASE}
    for i, (step, member) in enumerate(_perm()):
        base = _code(step, member)
        sp = base / 10.0 + 1.0
        np.testing.assert_array_equal(out[2 * i].to_numpy(), np.full(SHAPE, 2.0 * (base + 300) + sp))
        np.testing.assert_array_equal(out[2 * i + 1].to_numpy(), np.full(SHAPE, base + 850 - sp))


def test_column_fieldlist_default_levels_and_pressure():
    from earthkit.meteo.vertical.fieldlist.multicolumn import collect, column_fieldlist, iter_columns

    results = []
    for c in iter_columns(_shuffled_t(), "t"):
        # levels of the column (hPa as in the metadata) for a hybrid output
        results.append(column_fieldlist(c.data * 2.0, c, vertical={"level_type": "hybrid"}))
    out = collect(results)
    assert _step_member(out) == [k for k in _perm() for _ in LEVELS]
    assert list(out.get("vertical.level")) == [300, 500, 850] * 6
    np.testing.assert_array_equal(out[0].to_numpy(), np.full(SHAPE, 2.0 * (_code(*_perm()[0]) + 300)))

    # a pressure output has its levels in Pa
    c = next(iter(iter_columns(_shuffled_t(), "t")))
    out = column_fieldlist(c.data[:2], c, vertical={"level_type": "pressure"}, levels=[30000.0, 85000.0])
    assert list(out.get("vertical.level")) == [300, 850]
    assert set(out.get("vertical.level_type")) == {"pressure"}


def test_iter_columns_targets():
    from earthkit.meteo.vertical.fieldlist.multicolumn import iter_columns

    # one target group for each column, unsorted and with a different size, in a shuffled order
    def target(step, member):
        base = _code(step, member)
        n = 2 + STEPS.index(step)
        return [
            _field(0, variable="p", level_type="pressure", value=base + 10 * (n - i), step=step, member=member)
            for i in range(n)
        ]

    fl = _fl(_interleaved([target(*k) for k in KEYS]))
    cols = list(
        iter_columns(
            _shuffled_t(),
            "t",
            targets={"tp": fl, "tc": [100.0, 50.0], "tn": 5, "none": None},
        )
    )
    assert len(cols) == 6
    for c, (step, member) in zip(cols, _perm()):
        base = _code(step, member)
        n = 2 + STEPS.index(step)
        # the matched fields in input order (not sorted)
        assert len(c.targets["tp"]) == n
        assert _step_member(c.targets["tp"]) == [(step, member)] * n
        np.testing.assert_array_equal(
            [f.to_numpy()[0, 0] for f in c.targets["tp"]], [base + 10 * (n - i) for i in range(n)]
        )
        # a constant, reused
        np.testing.assert_array_equal(c.targets["tc"], [100.0, 50.0])
        np.testing.assert_array_equal(c.targets["tn"], [5])
        assert c.targets["none"] is None

    # a single target Field is used for every column
    cols = list(iter_columns(_shuffled_t(), "t", targets={"tp": target(*KEYS[0])[0]}))
    assert all(len(c.targets["tp"]) == 1 for c in cols)


# --------------------------------------------------------------------------------------
# errors
# --------------------------------------------------------------------------------------


def test_iter_columns_errors_are_raised_when_called():
    from earthkit.meteo.vertical.fieldlist.multicolumn import iter_columns

    # the iterator is not consumed
    with pytest.raises(ValueError, match='"q"'):
        iter_columns(_shuffled_t(), "t", profiles={"q": _fl(_profile(STEPS[0], 0, "q", levels=LEVELS[:2]))})


def test_iter_columns_mismatched_profile_levels():
    from earthkit.meteo.vertical.fieldlist.multicolumn import iter_columns

    t = _shuffled_t()
    # another number of levels
    with pytest.raises(ValueError, match=r'"q" must contain 3 fields'):
        iter_columns(t, "t", profiles={"q": _fl(_profile(STEPS[0], 0, "q", levels=LEVELS[:2]))})
    # other levels
    with pytest.raises(ValueError, match=r'Levels of "q"'):
        iter_columns(t, "t", profiles={"q": _fl(_profile(STEPS[0], 0, "q", levels=(300, 500, 700)))})
    # the levels of the other columns are checked too
    bad = [f for f in _shuffled_t("q") if f.get("vertical.level") != 850 or f.get("time.step") != STEPS[2]]
    with pytest.raises(ValueError, match=r'"q" must contain 3 fields'):
        iter_columns(t, "t", profiles={"q": _fl(bad)})


def test_iter_columns_unmatched_partners():
    from earthkit.meteo.vertical.fieldlist.multicolumn import iter_columns

    t = _shuffled_t()
    # q misses a column
    q = [f for f in _shuffled_t("q") if (f.get("time.step"), int(f.get("ensemble.member"))) != (STEPS[1], 1)]
    with pytest.raises(ValueError, match=r'"q" holds 5 columns.*has no matching column'):
        iter_columns(t, "t", profiles={"q": _fl(q)})

    # sp misses a column
    sp = [f for f in _sps() if (f.get("time.step"), int(f.get("ensemble.member"))) != (STEPS[1], 1)]
    with pytest.raises(ValueError, match=r'"sp" holds 5 field sets.*has no matching field set'):
        iter_columns(t, "t", singles={"sp": _fl(sp)})

    # two sp fields for a column
    sp = list(_sps()) + [_sp(STEPS[0], 0, value=3.0)]
    with pytest.raises(ValueError, match=r'"sp" must contain exactly one field for each data column'):
        iter_columns(t, "t", singles={"sp": _fl(sp)})

    # a profile as a single-level partner
    with pytest.raises(ValueError, match=r'"sp" must contain single-level fields'):
        iter_columns(t, "t", singles={"sp": _shuffled_t("q")})

    # a target set misses a column
    tp = [_field(0, "p", value=1.0, step=s, member=m) for s, m in KEYS[1:]]
    with pytest.raises(ValueError, match=r'"tp" holds 5 target sets.*has no matching target set'):
        iter_columns(t, "t", targets={"tp": _fl(tp)})

    # not valid types and values
    with pytest.raises(ValueError, match=r'"sp" must be a Field'):
        iter_columns(t, "t", singles={"sp": "a"})
    with pytest.raises(ValueError, match='"t" must be a FieldList'):
        iter_columns("a", "t")
    with pytest.raises(ValueError, match="at least one field"):
        iter_columns(_fl([]), "t")
    with pytest.raises(ValueError, match="vertical key"):
        iter_columns(t, "t", column_keys=["vertical.level"])
    # duplicate levels in the primary input, with the hint on column_keys
    with pytest.raises(ValueError, match="column_keys"):
        iter_columns(_fl(_profile(STEPS[0], 0) + _profile(STEPS[0], 0)), "t")


# --------------------------------------------------------------------------------------
# single level primary input
# --------------------------------------------------------------------------------------


def test_iter_columns_single_level_primary():
    from earthkit.meteo.vertical.fieldlist.multicolumn import collect, column_fieldlist, iter_columns

    sp = _sps()
    zs = _fl([_sp(s, m, value=-_code(s, m), variable="z") for s, m in KEYS])
    cols = list(iter_columns(sp, "sp", singles={"zs": zs}, targets={"levels": [1, 2]}, single_level=True))

    # every sp field is a column, in input order
    assert len(cols) == 6
    for c, (step, member) in zip(cols, reversed(_perm())):
        assert len(c.fields) == 1
        assert c.template.get("time.step") == step
        assert int(c.template.get("ensemble.member")) == member
        # no vertical axis
        assert c.data.shape == SHAPE
        np.testing.assert_array_equal(c.data, np.full(SHAPE, _code(step, member) / 10.0 + 1.0))
        np.testing.assert_array_equal(c.levels, [0.0])
        np.testing.assert_array_equal(c.singles["zs"], np.full(SHAPE, -_code(step, member)))
        np.testing.assert_array_equal(c.targets["levels"], [1, 2])
        assert c.profiles == {}

    # the output: 2 levels for each sp
    out = collect([
        column_fieldlist(np.stack([c.data, 2 * c.data]), c, vertical={"level_type": "hybrid"}, levels=[1, 137])
        for c in cols
    ])
    assert len(out) == 12
    assert _step_member(out) == [k for k in reversed(_perm()) for _ in range(2)]
    assert list(out.get("vertical.level")) == [1, 137] * 6
    assert set(out.get("vertical.level_type")) == {"hybrid"}
    np.testing.assert_array_equal(out[1].to_numpy(), 2 * cols[0].data)


def test_iter_columns_single_level_primary_any_level_and_duplicates():
    from earthkit.meteo.vertical.fieldlist.multicolumn import iter_columns

    # the level is not checked: lnsp on the hybrid level 1 and a field with the same metadata as another
    fields = [
        _sp(STEPS[0], 0, variable="lnsp", level=1, level_type="hybrid", value=1.0),
        _sp(STEPS[1], 0, value=2.0),
        _sp(STEPS[1], 0, value=3.0),
    ]
    cols = list(iter_columns(_fl(fields), "sp", single_level=True))
    assert [c.data[0, 0] for c in cols] == [1.0, 2.0, 3.0]
    assert [c.levels[0] for c in cols] == [1.0, 0.0, 0.0]

    # a single Field
    (col,) = iter_columns(fields[0], "sp", single_level=True)
    assert col.data[0, 0] == 1.0


# --------------------------------------------------------------------------------------
# numbers, None, and single column
# --------------------------------------------------------------------------------------


def test_iter_columns_numbers_and_none():
    from earthkit.meteo.vertical.fieldlist.multicolumn import iter_columns

    cols = list(
        iter_columns(
            _shuffled_t(),
            "t",
            profiles={"q": None},
            singles={"sp": 1000, "zs": 2.5, "aux": None},
            targets={"target": [1, 2, 3], "other": None},
        )
    )
    assert len(cols) == 6
    for c in cols:
        assert c.profiles == {"q": None}
        assert c.singles == {"sp": 1000, "zs": 2.5, "aux": None}
        assert c.single_fields == {"sp": 1000, "zs": 2.5, "aux": None}
        np.testing.assert_array_equal(c.targets["target"], [1, 2, 3])
        assert c.targets["other"] is None
    # reused, not copied
    assert cols[0].targets["target"] is cols[1].targets["target"]

    # no partner at all
    cols = list(iter_columns(_shuffled_t(), "t"))
    assert len(cols) == 6
    assert cols[0].profiles == {} and cols[0].singles == {} and cols[0].targets == {}


def test_iter_columns_single_column():
    from earthkit.meteo.vertical.fieldlist.multicolumn import collect, column_fieldlist, iter_columns

    step, member = STEPS[1], 1
    # levels in a random order, a single partner of each kind (reused without any check of its metadata)
    t = _fl(_profile(step, member, levels=(500, 850, 300)))
    q = _fl(_profile(STEPS[2], 0, "q", scale=3.0))
    sp = _sp(STEPS[2], 1, value=5.0)
    tp = _fl([_field(0, "p", value=v) for v in (9.0, 7.0)])

    (c,) = iter_columns(t, "t", profiles={"q": q}, singles={"sp": sp}, targets={"tp": tp})
    assert c.index == 0
    np.testing.assert_array_equal(c.levels, [300, 500, 850])
    base = _code(step, member)
    np.testing.assert_array_equal(c.data[:, 0, 0], [base + 300, base + 500, base + 850])
    np.testing.assert_array_equal(c.profiles["q"][:, 0, 0], [3.0 * (_code(STEPS[2], 0) + lev) for lev in LEVELS])
    np.testing.assert_array_equal(c.singles["sp"], np.full(SHAPE, 5.0))
    assert c.single_fields["sp"] is sp
    assert [f.to_numpy()[0, 0] for f in c.targets["tp"]] == [9.0, 7.0]
    assert c.template.get("vertical.level") == 300

    out = collect([column_fieldlist(c.data, c, vertical={"level_type": "hybrid"}, levels=[3, 2, 1])])
    assert _step_member(out) == [(step, member)] * 3
    assert list(out.get("vertical.level")) == [3, 2, 1]

    # a single Field is a column of one level
    (c,) = iter_columns(_field(500, step=step, member=member), "t")
    assert c.data.shape == (1, *SHAPE)
    np.testing.assert_array_equal(c.levels, [500])


def test_iter_columns_column_keys():
    from earthkit.meteo.vertical.fieldlist.multicolumn import iter_columns

    # t and q on the same time: the columns are defined by the parameter only
    t = _fl(_profile(STEPS[0], 0, "t") + _profile(STEPS[0], 0, "q", scale=2.0))
    q = _fl(_profile(STEPS[0], 0, "w", scale=3.0))
    sp = _fl([_sp(STEPS[0], 0, value=9.0)])
    cols = list(iter_columns(t, "t", column_keys=["parameter.variable"], profiles={"w": q}, singles={"sp": sp}))
    assert [c.template.get("parameter.variable") for c in cols] == ["t", "q"]
    assert [c.data[0, 0, 0] for c in cols] == [300.0, 600.0]
    # the partners have no parameter key: they are reused
    assert all(c.profiles["w"][0, 0, 0] == 900.0 for c in cols)
    assert all(c.singles["sp"][0, 0] == 9.0 for c in cols)


# --------------------------------------------------------------------------------------
# the values are read column by column
# --------------------------------------------------------------------------------------


def test_iter_columns_profiles_are_read_lazily(monkeypatch):
    import weakref

    from earthkit.meteo.vertical.fieldlist import columns as columns_mod
    from earthkit.meteo.vertical.fieldlist.multicolumn import iter_columns

    reads = []  # the columns whose profile partner was converted to numpy, in order of read
    refs = []  # weak references to the arrays that were read
    peak = [0]  # maximum number of partner arrays alive at once

    class CountingValues(columns_mod._Values):
        def get(self, i):
            item = self.items[i]
            fresh = self._last is None or self._last[0] is not item
            v = super().get(i)
            if fresh:
                reads.append(i)
                refs.append(weakref.ref(v))
            peak[0] = max(peak[0], sum(1 for r in refs if r() is not None))
            return v

    monkeypatch.setattr(columns_mod, "_Values", CountingValues)

    # 6 data columns, each with its own q column of the same levels
    it = iter_columns(_shuffled_t(), "t", profiles={"q": _shuffled_t("q", 2.0)})
    # the split and the match of all the inputs are made and checked before any value is read
    assert reads == []

    for c in it:
        assert c.profiles["q"].shape == (3,) + SHAPE

    # every partner is read once, when its column is processed, and the arrays do not
    # accumulate: at most the previous column and the one being read are alive at once
    assert reads == list(range(6))
    assert peak[0] <= 2
    assert refs[-1]() is not None
