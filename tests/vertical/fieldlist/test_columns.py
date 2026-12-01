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

from earthkit.meteo.utils import testing
from earthkit.meteo.utils.testing import NO_EKD

pytestmark = pytest.mark.skipif(NO_EKD, reason="EKD is not installed")

SHAPE = (2, 3)
LAT = np.array([[10.0, 10.0, 10.0], [20.0, 20.0, 20.0]])
LON = np.array([[0.0, 5.0, 10.0], [0.0, 5.0, 10.0]])
BASE = datetime.datetime(2018, 8, 1, 12)
HOURS = datetime.timedelta(hours=1)


def _get_fieldlist(name):
    import earthkit.data as ekd

    path = testing.get_test_data(name, "test-data")
    return ekd.from_source("file", path).to_fieldlist()


def _field(
    level,
    variable="t",
    level_type="pressure",
    value=None,
    step=None,
    member=None,
    base_datetime=None,
    lat=LAT,
    lon=LON,
    proc=None,
    labels=None,
    **parameter,
):
    from earthkit.data import Field

    kwargs = {}
    time = {}
    if step is not None and base_datetime is None:
        # a step needs a base time
        base_datetime = BASE
    if base_datetime is not None:
        time["base_datetime"] = base_datetime
    if step is not None:
        time["step"] = step
    if time:
        kwargs["time"] = time
    if member is not None:
        kwargs["ensemble"] = {"member": member}
    if lat is not None:
        kwargs["geography"] = {"latitudes": lat, "longitudes": lon}
    if proc is not None:
        from earthkit.data.field.component.proc import Proc, TimeProcItem

        kwargs["proc"] = Proc([TimeProcItem(*proc)])
    if labels is not None:
        kwargs["labels"] = labels

    shape = SHAPE if lat is None else np.shape(lat)
    return Field.from_components(
        values=np.full(shape, float(level) if value is None else float(value)),
        parameter={"variable": variable, "units": "K", **parameter},
        vertical={"level": level, "level_type": level_type},
        **kwargs,
    )


def _column(levels=(300, 500, 850), **kwargs):
    return [_field(level, **kwargs) for level in levels]


def _fl(fields):
    from earthkit.data import FieldList

    return FieldList.from_fields(list(fields))


def _levels(column):
    return list(column.fields.get("vertical.level"))


# --------------------------------------------------------------------------------------
# split_columns: grouping
# --------------------------------------------------------------------------------------


def test_split_columns_many_columns_in_any_order():
    from earthkit.meteo.vertical.fieldlist.columns import Column, split_columns

    levels = (850, 300, 500)
    fields = []
    expected = []
    for base in (BASE, BASE + 12 * HOURS):
        for step in (0 * HOURS, 6 * HOURS):
            for member in (0, 1):
                for variable in ("t", "q"):
                    expected.append((variable, base, step, member))
                    fields.append(_column(levels, variable=variable, base_datetime=base, step=step, member=member))

    # the fields of the columns are interleaved: level by level
    interleaved = [col[i] for i in range(len(levels)) for col in fields]
    columns = split_columns(_fl(interleaved), "data")

    assert len(columns) == len(expected) == 16
    for col, (variable, base, step, member) in zip(columns, expected):
        assert isinstance(col, Column)
        assert _levels(col) == [300, 500, 850]
        assert set(col.fields.get("parameter.variable")) == {variable}
        assert set(col.fields.get("time.base_datetime")) == {base}
        assert set(col.fields.get("time.step")) == {step}
        assert set(col.fields.get("ensemble.member")) == {str(member)}
        hash(col.key)
        hash(col.match_key)
        assert dict(col.key)["parameter.variable"] == variable
        assert dict(col.key)["time.step"] == step

    # the order is the one of the first appearance: first the column of the first field
    assert columns[0].key == split_columns(_fl(interleaved[:1]), "data")[0].key
    # the identities are all different
    assert len({c.key for c in columns}) == 16
    # the association identity has neither parameter nor vertical keys
    for col in columns:
        names = [k for k, _ in col.match_key]
        assert names
        assert not [k for k in names if k.startswith(("parameter.", "proc.", "labels.", "vertical."))]
        assert "time.step" in names and "ensemble.member" in names and "grid.digest" in names


def test_split_columns_field_and_single_column():
    from earthkit.meteo.vertical.fieldlist.columns import split_columns

    columns = split_columns(_field(500), "data")
    assert len(columns) == 1
    assert _levels(columns[0]) == [500]

    columns = split_columns(_fl(_column((850, 300, 500))), "data")
    assert len(columns) == 1
    assert _levels(columns[0]) == [300, 500, 850]
    # the result is a FieldList sorted by level
    np.testing.assert_array_equal(columns[0].fields.to_numpy(copy=False)[:, 0, 0], [300.0, 500.0, 850.0])


@pytest.mark.parametrize(
    "kwargs_a,kwargs_b",
    [
        ({"chem": "so2"}, {"chem": "no2"}),
        ({"wavelength": 5.0}, {"wavelength": 6.0}),
        ({"proc": (HOURS, "accum")}, {"proc": (HOURS, "instant")}),
        ({"proc": (HOURS, "accum")}, {"proc": (2 * HOURS, "accum")}),
        ({"labels": {"experiment": "a"}}, {"labels": {"experiment": "b"}}),
        ({"labels": {"experiment": "a"}}, {"labels": {"other": "a"}}),
        ({"units": "m"}, {"units": "km"}),
    ],
)
def test_split_columns_variation_in_a_single_key(kwargs_a, kwargs_b):
    from earthkit.meteo.vertical.fieldlist.columns import split_columns

    # the variation is the only difference between the columns, which have disjoint levels,
    # so only the key can split them
    a = _column((300, 500), **kwargs_a)
    b = _column((700, 850), **kwargs_b)

    columns = split_columns(_fl(a + b), "data")
    assert len(columns) == 2
    assert [_levels(c) for c in columns] == [[300, 500], [700, 850]]
    # all the fields of a column are really together
    assert columns[0].key != columns[1].key

    # and the same values stay together
    columns = split_columns(_fl(a + [_field(850, **kwargs_a)]), "data")
    assert len(columns) == 1


def test_split_columns_proc_time_value_by_value():
    from earthkit.meteo.vertical.fieldlist.columns import split_columns

    # the proc.time items are different objects with the same value: the column is one
    fields = [_field(lev, proc=(HOURS, "accum")) for lev in (300, 500, 850)]
    assert fields[0].get("proc.time") is not fields[1].get("proc.time")
    assert fields[0].get("proc.time") != fields[1].get("proc.time")
    assert len(split_columns(_fl(fields), "data")) == 1


def test_split_columns_values_are_normalised_by_value():
    from earthkit.meteo.vertical.fieldlist.columns import _normalise

    a = {"b": 1, "a": [1.0, np.float64(2.0), np.array([1, 2])]}
    b = {"a": (1, 2, np.array([1, 2])), "b": np.int64(1)}
    assert _normalise(a) == _normalise(b)
    hash(_normalise(a))
    assert _normalise({"a": 1}) != _normalise({"a": 2})
    assert _normalise(np.array([1, 2])) != _normalise(np.array([1, 3]))
    assert _normalise(float("nan")) == _normalise(float("nan"))
    assert _normalise(None) is None

    class Item:
        def __init__(self, value, method):
            self.value = value
            self.method = method

    assert Item(1, "a") != Item(1, "a")
    assert _normalise(Item(1, "a")) == _normalise(Item(1, "a"))
    assert _normalise(Item(1, "a")) != _normalise(Item(1, "b"))


def test_split_columns_grid_with_same_shape_but_other_coordinates():
    from earthkit.meteo.vertical.fieldlist.columns import split_columns

    a = _column((300, 500))
    b = _column((700, 850), lat=LAT + 1.0)
    columns = split_columns(_fl(a + b), "data")
    assert len(columns) == 2
    assert [_levels(c) for c in columns] == [[300, 500], [700, 850]]
    assert dict(columns[0].key)["grid.shape"] == dict(columns[1].key)["grid.shape"] == SHAPE
    assert dict(columns[0].key)["grid.digest"] != dict(columns[1].key)["grid.digest"]

    # other longitudes
    c = _column((700, 850), lon=LON + 0.5)
    assert len(split_columns(_fl(a + c), "data")) == 2

    # the same coordinates in different arrays (and in float32 or 0-360 / -180-180) are the same grid
    d = _column((700, 850), lat=LAT.copy(), lon=LON.copy())
    assert len(split_columns(_fl(a + d), "data")) == 1
    e = _column((700, 850), lat=LAT.astype(np.float32), lon=np.where(LON > 5, LON - 360.0, LON))
    assert len(split_columns(_fl(a + e), "data")) == 1


def test_split_columns_fields_without_coordinates():
    from earthkit.meteo.vertical.fieldlist.columns import split_columns

    a = _column((300, 500), lat=None)
    b = _column((700, 850), lat=None)
    columns = split_columns(_fl(a + b), "data")
    assert len(columns) == 1
    assert dict(columns[0].key)["grid.digest"] is None
    assert dict(columns[0].key)["grid.shape"] == SHAPE


def test_split_columns_grib_levels_never_split():
    from earthkit.meteo.vertical.fieldlist.columns import split_columns

    fl = _get_fieldlist("tuv_pl.grib")
    assert len(fl) == 18

    columns = split_columns(fl, "data")
    assert [dict(c.key)["parameter.variable"] for c in columns] == ["t", "u", "v"]
    for col in columns:
        assert _levels(col) == [300, 400, 500, 700, 850, 1000]
        # the time processing is the same value object-wise different for every field
        assert dict(col.key)["proc.time_method"] is not None
        assert len(col.fields) == 6

    # the same with the metadata of the fields in another order
    columns = split_columns(fl.order_by({"vertical.level": "descending", "parameter.variable": "descending"}), "data")
    assert [dict(c.key)["parameter.variable"] for c in columns] == ["v", "u", "t"]
    assert all(len(c.fields) == 6 for c in columns)

    # hybrid levels
    fl = _get_fieldlist("tq_ml137.grib2")
    columns = split_columns(fl, "data")
    sizes = {dict(c.key)["parameter.variable"]: len(c.fields) for c in columns}
    assert sizes == {"lnsp": 1, "z": 1, "t": 137, "q": 137}


@pytest.mark.parametrize(
    "key,values",
    [("metadata.expver", ("0001", "xxxx")), ("metadata.stream", ("oper", "enfo")), ("metadata.class", ("od", "rd"))],
)
def test_split_columns_grib_variation_in_a_mars_key(key, values):
    from earthkit.meteo.vertical.fieldlist.columns import split_columns

    fl = _get_fieldlist("tuv_pl.grib").sel({"parameter.variable": "t"})
    # one single level of each column is changed by the same operation, so any other difference is excluded
    low = [f.set({key: values[0]}) for f in fl if f.get("vertical.level") >= 700]
    high = [f.set({key: values[1]}) for f in fl if f.get("vertical.level") < 700]

    columns = split_columns(_fl(low + high), "data")
    assert len(columns) == 2
    assert [_levels(c) for c in columns] == [[700, 850, 1000], [300, 400, 500]]
    mars_key = "metadata.mars." + key.split(".")[-1]
    assert dict(columns[0].key)[mars_key] == values[0]
    assert dict(columns[1].key)[mars_key] == values[1]

    # but with an override that does not contain the key the fields are together
    columns = split_columns(_fl(low + high), "data", column_keys=["parameter.variable"])
    assert len(columns) == 1
    assert _levels(columns[0]) == [300, 400, 500, 700, 850, 1000]


@pytest.mark.parametrize("name", ["tuv_pl.grib", "tq_ml137.grib2"])
def test_identities_are_the_same_before_and_after_field_set(name):
    from earthkit.meteo.vertical.fieldlist.columns import _GridDigests, _match_key, _read_field, split_columns

    fl = _get_fieldlist(name)
    indices = sorted({0, 1, 2, 3, len(fl) // 2, len(fl) - 1})
    for i in indices:
        f = fl[i]
        for g in (f.set({"time.step": f.get("time.step")}), f.set({"values": f.values})):
            kf = _read_field(f, None, _GridDigests())
            kg = _read_field(g, None, _GridDigests())
            assert kf == kg
            assert _match_key(kf[0]) == _match_key(kg[0])
            # and the same with the split of the single fields
            cf = split_columns(f, "data")[0]
            cg = split_columns(g, "data")[0]
            assert cf.key == cg.key
            assert cf.match_key == cg.match_key

    # a column of mixed original and updated fields is one column
    updated = [f.set({"time.step": f.get("time.step")}) if i % 2 else f for i, f in enumerate(fl)]
    assert [len(c.fields) for c in split_columns(_fl(updated), "data")] == [
        len(c.fields) for c in split_columns(fl, "data")
    ]


def test_split_columns_grib_set_does_not_change_the_columns():
    from earthkit.meteo.vertical.fieldlist.columns import split_columns

    fl = _get_fieldlist("tuv_pl.grib").sel({"parameter.variable": ["t", "u"]})
    fields = [f.set({"time.step": 6 * HOURS}) for f in fl]
    columns = split_columns(_fl(fields), "data")
    assert [dict(c.key)["parameter.variable"] for c in columns] == ["t", "u"]
    # the (stale) mars step, date, time, param and levelist are not part of the identity
    assert all(set(c.fields.get("time.step")) == {6 * HOURS} for c in columns)
    assert not [k for k, _ in columns[0].key if k.rsplit(".", 1)[-1] in ("step", "param", "levelist") and "mars" in k]


def test_split_columns_mixed_level_types():
    from earthkit.meteo.vertical.fieldlist.columns import split_columns

    a = _column((300, 500), level_type="pressure")
    b = _column((300, 500), level_type="hybrid")
    columns = split_columns(_fl(a + b), "data")
    assert len(columns) == 2
    assert {dict(c.key)["vertical.level_type"] for c in columns} == {"pressure", "hybrid"}

    with pytest.raises(ValueError, match="single vertical level type"):
        split_columns(_fl(a + b), "data", column_keys=["parameter.variable"])


# --------------------------------------------------------------------------------------
# split_columns: column_keys
# --------------------------------------------------------------------------------------


def test_split_columns_column_keys():
    from earthkit.meteo.vertical.fieldlist.columns import split_columns

    a = _column((300, 500), step=0 * HOURS, member=0, lat=LAT)
    b = _column((300, 500), step=6 * HOURS, member=0, lat=LAT + 1.0)
    c = _column((300, 500), step=6 * HOURS, member=1, lat=LAT + 2.0)
    fl = _fl(a + b + c)

    # all the metadata
    assert len(split_columns(fl, "data")) == 3
    # a single key given as a string, a tuple or a list is the same
    for keys in ("time.step", ("time.step",), ["time.step"]):
        columns = split_columns(_fl(a + b[:1]), "data", column_keys=keys)
        assert [_levels(c) for c in columns] == [[300, 500], [300]]

    columns = split_columns(_fl(a + c), "data", column_keys=["time.step", "ensemble.member"])
    assert len(columns) == 2
    assert [k for k, _ in columns[0].key] == ["ensemble.member", "time.step"]
    # the keys replace the automatic ones
    assert "grid.digest" not in dict(columns[0].key)
    # the association identity is the column keys without parameter / vertical keys
    columns = split_columns(_fl(a + c), "data", column_keys=["parameter.variable", "time.step", "ensemble.member"])
    assert [k for k, _ in columns[0].match_key] == ["ensemble.member", "time.step"]
    assert dict(columns[0].key)["parameter.variable"] == "t"

    # with a single key the fields of two members collide with the levels
    with pytest.raises(ValueError, match="one field for each vertical level"):
        split_columns(_fl(b + c), "data", column_keys=["time.step"])


@pytest.mark.parametrize(
    "key",
    [
        "vertical.level",
        "vertical.level_type",
        "level",
        "levelist",
        "levtype",
        "typeOfLevel",
        "metadata.levelist",
        "metadata.typeOfLevel",
        "metadata.mars.levtype",
    ],
)
def test_split_columns_column_keys_vertical(key):
    from earthkit.meteo.vertical.fieldlist.columns import split_columns

    with pytest.raises(ValueError, match="vertical key"):
        split_columns(_fl(_column()), "data", column_keys=["parameter.variable", key])


def test_split_columns_duplicate_levels_name_the_differing_keys():
    from earthkit.meteo.vertical.fieldlist.columns import split_columns

    fields = [_field(300, step=0 * HOURS), _field(300, step=6 * HOURS), _field(500, step=0 * HOURS)]
    with pytest.raises(ValueError, match="one field for each vertical level") as e:
        split_columns(_fl(fields), "data", column_keys=["parameter.variable"])
    assert "column_keys" in str(e.value)
    assert "'time.step'" in str(e.value)
    assert "level 300" in str(e.value)
    # the keys that are equal are not reported
    assert "parameter.variable" not in str(e.value).split("differ in")[1]

    # with the keys of the automatic split they are in separate columns
    assert len(split_columns(_fl(fields), "data")) == 2

    # several differences, among them the keys that are not Field components
    fl = _get_fieldlist("tuv_pl.grib").sel({"parameter.variable": "t", "vertical.level": [500, 850]})
    dup = [fl[0], fl[0].set({"metadata.expver": "xxxx"}), fl[0].set({"time.step": 6 * HOURS}), fl[1]]
    with pytest.raises(ValueError, match="differ in") as e:
        split_columns(_fl(dup), "data", column_keys=["parameter.variable"])
    assert "metadata.mars.expver" in str(e.value)
    assert "time.step" in str(e.value)

    # exact duplicates
    with pytest.raises(ValueError, match="identical in all the metadata"):
        split_columns(_fl([_field(300), _field(300)]), "data")


def test_split_columns_invalid_input():
    from earthkit.meteo.vertical.fieldlist.columns import split_columns

    with pytest.raises(ValueError, match="must be a FieldList"):
        split_columns(np.zeros(3), "data")
    with pytest.raises(ValueError, match="at least one field"):
        split_columns(_fl([]), "data")
    with pytest.raises(ValueError, match="list of metadata keys"):
        split_columns(_fl(_column()), "data", column_keys=[1])
    with pytest.raises(ValueError, match="list of metadata keys"):
        split_columns(_fl(_column()), "data", column_keys=1)


# --------------------------------------------------------------------------------------
# grid digest
# --------------------------------------------------------------------------------------


def test_grid_digest_grib_equals_components_and_is_cached(monkeypatch):
    from earthkit.meteo.vertical.fieldlist import columns as mod

    fl = _get_fieldlist("tq_ml137.grib2")
    calls = []
    digest = mod._GridDigests._digest

    def counting(field, shape):
        calls.append(1)
        return digest(field, shape)

    monkeypatch.setattr(mod._GridDigests, "_digest", staticmethod(counting))

    columns = mod.split_columns(fl, "data")
    assert len(fl) == 276
    # all the fields are on the same grid: one digest for all
    assert len(calls) == 1
    digests = {dict(c.key)["grid.digest"] for c in columns}
    assert len(digests) == 1

    # the same geometry built from components
    f = fl[0]
    lat = f.get("geography.latitudes")
    lon = f.get("geography.longitudes")
    col = mod.split_columns(_fl([_field(300, lat=lat, lon=lon)]), "p")[0]
    assert dict(col.key)["grid.digest"] == digests.pop()
    assert dict(col.key)["grid.shape"] == tuple(f.shape)

    # the fields of a FieldList with the same geography object cost one digest
    calls.clear()
    base = _field(1)
    fields = [base.set({"values": np.full(SHAPE, float(i)), "vertical.level": i}) for i in range(1, 20)]
    mod.split_columns(_fl(fields), "data")
    assert len(calls) == 1


# --------------------------------------------------------------------------------------
# match_columns
# --------------------------------------------------------------------------------------


def _pressure_column(levels, **kwargs):
    # pressure in Pa, constant over the grid
    return [_field(lev, variable="pres", level_type="pressure", value=lev * 100.0, **kwargs) for lev in levels]


def test_match_columns_grib_with_components_on_the_same_grid():
    from earthkit.meteo.vertical.fieldlist.columns import match_columns, split_columns

    fl = _get_fieldlist("tuv_pl.grib")
    f = fl[0]
    lat = f.get("geography.latitudes")
    lon = f.get("geography.longitudes")
    base = f.get("time.base_datetime")
    levels = (1000, 850, 700, 500, 400, 300)
    steps = (0 * HOURS, 6 * HOURS)

    # two steps of the GRIB data: the step is set on the fields
    data = list(fl)
    data += [x.set({"time.step": 6 * HOURS}) for x in fl]
    columns = split_columns(_fl(data), "data")
    assert len(columns) == 6

    # p built from components: the first step is the reference
    p = []
    for i, step in enumerate(steps):
        p += [
            _field(lev, variable="pres", value=lev * 100.0 + i, base_datetime=base, step=step, lat=lat, lon=lon)
            for lev in levels
        ]
    values = match_columns(columns, _fl(p), "p")
    assert len(values) == 6
    for col, v in zip(columns, values):
        step_index = steps.index(col.fields[0].get("time.step"))
        assert v.shape == (6,) + SHAPE_GRIB(fl)
        np.testing.assert_allclose(v[:, 0, 0], np.sort(levels) * 100.0 + step_index)

    # a column on another grid is not paired (and not an error), whatever the order
    other = _field(500, variable="pres", value=0.0, base_datetime=base, step=0 * HOURS, lat=lat + 1.0, lon=lon)
    shuffled = match_columns(columns, _fl([other, *p[::-1]]), "p")
    for a, b in zip(values, shuffled):
        np.testing.assert_array_equal(a, b)

    # the pressure on another grid does not match the data
    p_other = [
        _field(
            f.get("vertical.level"),
            variable="pres",
            base_datetime=base,
            step=f.get("time.step"),
            lat=lat + 1.0,
            lon=lon,
        )
        for f in p
    ]
    with pytest.raises(ValueError, match="has no matching column"):
        match_columns(columns, _fl(p_other), "p")


def SHAPE_GRIB(fl):
    return tuple(fl[0].shape)


def test_match_columns_hybrid_interfaces_per_step():
    import earthkit.meteo.vertical.fieldlist as vertical
    from earthkit.meteo.vertical.fieldlist.columns import match_columns, split_columns

    ds = _get_fieldlist("tq_ml137.grib2")
    sp = ds.sel({"parameter.variable": "lnsp", "vertical.level": 1})[0]
    sp = sp.set(values=np.exp(sp.values))
    tq = ds.sel({"parameter.variable": ["t", "q"]})

    steps = (0 * HOURS, 6 * HOURS, 12 * HOURS)
    data = []
    p = []
    expected = {}
    for i, step in enumerate(steps):
        # the hybrid coefficients are read from the GRIB message: the step is set on the result
        sp_step = sp.set(values=sp.values * (1.0 + 0.01 * i))
        p_half = vertical.pressure_on_hybrid_levels(sp_step, alpha_top="ifs", output="half")
        assert len(p_half) == 138
        p_half = _fl([f.set({"time.step": step}) for f in p_half])
        p += list(p_half)
        expected[step] = p_half.to_numpy(copy=False)
        data += [f.set({"time.step": step}) for f in tq]

    columns = split_columns(_fl(data), "data")
    assert len(columns) == 6
    pcolumns = split_columns(_fl(p), "p")
    assert len(pcolumns) == 3

    values = match_columns(columns, _fl(p), "p")
    assert len(values) == 6
    for col, v in zip(columns, values):
        step = col.fields[0].get("time.step")
        assert v.shape[0] == 138
        np.testing.assert_array_equal(v, expected[step])
    # the arrays of the columns of the same step are the same object (computed once)
    assert values[0] is values[1]
    assert values[0] is not values[2]

    # the interfaces are not accepted by "interfaces=False"
    with pytest.raises(ValueError, match=r'"rho" must contain 137 fields'):
        match_columns(columns, _fl(p), "rho", interfaces=False)

    # a missing step
    with pytest.raises(ValueError, match=r"time.step=12:00:00.*has no matching column"):
        match_columns(columns, _fl(p[:276]), "p")


def test_match_columns_one_coordinate_column_is_reused():
    from earthkit.meteo.vertical.fieldlist.columns import match_columns, split_columns

    levels = (300, 500, 850)
    data = []
    for variable in ("t", "q"):
        for step in (0 * HOURS, 6 * HOURS):
            data += _column(levels, variable=variable, step=step)
    columns = split_columns(_fl(data), "data")
    assert len(columns) == 4

    # one pressure column, without any time: used for all
    values = match_columns(columns, _fl(_pressure_column(levels)), "p")
    assert len(values) == 4
    for v in values:
        np.testing.assert_allclose(v[:, 0, 0], np.asarray(levels) * 100.0)
    assert all(v is values[0] for v in values)

    # a single field is a valid single column on the interfaces
    values = match_columns(split_columns(_field(500, variable="t"), "data"), _fl(_pressure_column([1.0, 2.0])), "p")
    assert values[0].shape == (2,) + SHAPE

    assert match_columns([], _fl(_pressure_column(levels)), "p") == []


def test_match_columns_none_is_ignored_and_parameter_is_not_compared():
    from earthkit.meteo.vertical.fieldlist.columns import match_columns, split_columns

    levels = (300, 500, 850)
    data = _column(levels, step=0 * HOURS, member=1) + _column(levels, step=6 * HOURS, member=1)
    columns = split_columns(_fl(data), "data")

    # the pressure has another parameter, no member, no base time; only the step is known
    p = _pressure_column(levels, step=0 * HOURS) + _pressure_column(levels, step=6 * HOURS)
    for i, f in enumerate(p[3:]):
        p[3 + i] = f.set({"values": f.values + 1.0})
    values = match_columns(columns, _fl(p), "p")
    np.testing.assert_allclose(values[0][:, 0, 0], np.asarray(levels) * 100.0)
    np.testing.assert_allclose(values[1][:, 0, 0], np.asarray(levels) * 100.0 + 1.0)

    # different members are not ignored
    p2 = _pressure_column(levels, step=0 * HOURS, member=2) + _pressure_column(levels, step=6 * HOURS, member=1)
    with pytest.raises(ValueError, match=r"time.step=0:00:00.*ensemble.member=1.*has no matching column"):
        match_columns(columns, _fl(p2), "p")

    # a column without member and a column of the member 1 at the same step: ambiguous
    p3 = _pressure_column(levels, step=0 * HOURS) + _pressure_column(levels, step=0 * HOURS, member=1)
    with pytest.raises(ValueError, match="2 matching columns"):
        match_columns(columns[:1], _fl(p3), "p")


def test_match_columns_coordinate_parameters_do_not_split_the_columns():
    from earthkit.meteo.vertical.fieldlist.columns import match_columns, split_columns

    levels = (1, 2, 3)
    steps = (0 * HOURS, 6 * HOURS)
    data = []
    p = []
    for i, step in enumerate(steps):
        data += _column(levels, level_type="hybrid", step=step)
        # the interfaces of a step: the surface pressure closes the column of the pressure on the levels
        p.append(_field(0, variable="sp", level_type="hybrid", value=90000.0 + i, step=step))
        p += [_field(lev, variable="pres", level_type="hybrid", value=lev * 1000.0 + i, step=step) for lev in levels]

    columns = split_columns(_fl(data), "data")
    assert len(columns) == 2

    # the data keeps the parameters apart, the coordinate does not
    assert len(split_columns(_fl(p), "p")) == 4
    values = match_columns(columns, _fl(p[::-1]), "p")
    assert len(values) == 2
    for i, v in enumerate(values):
        assert v.shape == (4,) + SHAPE
        np.testing.assert_allclose(v[:, 0, 0], [90000.0 + i, 1000.0 + i, 2000.0 + i, 3000.0 + i])

    # with column keys the parameter is not used for the coordinate either
    keys = ["parameter.variable", "time.step"]
    columns = split_columns(_fl(data), "data", column_keys=keys)
    values = match_columns(columns, _fl(p), "p", column_keys=keys)
    np.testing.assert_allclose(values[1][:, 0, 0], [90001.0, 1001.0, 2001.0, 3001.0])
    # a single column of several parameters is used for every data column
    values = match_columns(columns, _fl(p[:4]), "p", column_keys=keys)
    assert values[0] is values[1]

    # the level type is checked for each coordinate column: the surface pressure on another level type
    bad = [_field(0, variable="sp", level_type="surface", value=90000.0, step=steps[0]), *p[1:4]]
    bad += p[4:]
    with pytest.raises(ValueError, match="single vertical level type"):
        match_columns(columns, _fl(bad), "p")
    # and so are the levels
    dup = [*p[:4], _field(2, variable="other", level_type="hybrid", step=steps[0]), *p[4:]]
    with pytest.raises(ValueError, match="one field for each vertical level"):
        match_columns(columns, _fl(dup), "p")


def test_match_columns_level_type_is_not_compared():
    from earthkit.meteo.vertical.fieldlist.columns import match_columns, split_columns

    data = _column((1, 2, 3), level_type="hybrid", step=0 * HOURS) + _column(
        (1, 2, 3), level_type="hybrid", step=6 * HOURS
    )
    columns = split_columns(_fl(data), "data")
    p = _pressure_column([0, 1, 2, 3], step=0 * HOURS) + _pressure_column([0, 1, 2, 3], step=6 * HOURS)
    values = match_columns(columns, _fl(p), "p")
    assert [v.shape[0] for v in values] == [4, 4]


def test_match_columns_column_keys():
    from earthkit.meteo.vertical.fieldlist.columns import match_columns, split_columns

    levels = (300, 500)
    # the members differ in the grid, which is not used by the column keys
    data = _column(levels, member=0, step=0 * HOURS) + _column(levels, member=1, step=0 * HOURS, lat=LAT + 1.0)
    keys = ["parameter.variable", "ensemble.member"]
    columns = split_columns(_fl(data), "data", column_keys=keys)
    assert len(columns) == 2

    p = _pressure_column(levels, member=1) + _pressure_column(levels, member=0)
    p[:2] = [f.set({"values": f.values + 7.0}) for f in p[:2]]
    values = match_columns(columns, _fl(p), "p", column_keys=keys)
    np.testing.assert_allclose(values[0][:, 0, 0], np.asarray(levels) * 100.0)
    np.testing.assert_allclose(values[1][:, 0, 0], np.asarray(levels) * 100.0 + 7.0)

    # the column keys are used for the pressure too: the two columns do not collide
    with pytest.raises(ValueError, match="one field for each vertical level"):
        match_columns(columns, _fl(p), "p", column_keys=["parameter.variable"])
    with pytest.raises(ValueError, match="vertical key"):
        match_columns(columns, _fl(p), "p", column_keys=["vertical.level"])


def test_match_columns_errors():
    from earthkit.meteo.vertical.fieldlist.columns import match_columns, split_columns

    levels = (300, 500, 850)
    columns = split_columns(_fl(_column(levels)), "data")

    with pytest.raises(ValueError, match=r'"p" must contain 3 \(on the data levels\) or 4 \(on the layer interfaces\)'):
        match_columns(columns, _fl(_pressure_column((300, 500))), "p")
    with pytest.raises(ValueError, match=r'"rho" must contain 3 fields'):
        match_columns(columns, _fl(_pressure_column((300, 500, 700, 850))), "rho", interfaces=False)
    with pytest.raises(ValueError, match=r'Levels of "p" and "data" do not match'):
        match_columns(columns, _fl(_pressure_column((300, 500, 700))), "p")
    with pytest.raises(ValueError, match="must be a FieldList"):
        match_columns(columns, np.zeros(3), "p")
    with pytest.raises(ValueError, match="at least one field"):
        match_columns(columns, _fl([]), "p")
    with pytest.raises(ValueError, match="one field for each vertical level"):
        match_columns(columns, _fl(_pressure_column(levels) + _pressure_column(levels)), "p")

    # the error of several columns names the column
    two = split_columns(_fl(_column(levels, step=0 * HOURS) + _column(levels, step=6 * HOURS)), "data")
    p = _pressure_column(levels, step=0 * HOURS) + _pressure_column((300, 500, 700), step=6 * HOURS)
    with pytest.raises(ValueError, match=r'Levels of "p" and "data" do not match.*time.step=6:00:00'):
        match_columns(two, _fl(p), "p")
