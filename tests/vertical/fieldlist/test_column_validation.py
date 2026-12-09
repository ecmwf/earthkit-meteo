# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

"""Validation of the ``column_keys`` of the FieldList backend.

A key of the data that no field has (e.g. a misspelling) has the value None in every field: it
cannot separate anything and all the fields of the input are merged into a single column, with
wrong physics and no error. These tests check that such a key is an error, that a key only some
of the fields have keeps working, what an empty list of keys means, and the fallback of ``_get``
for the fields whose metadata cannot be read in one call.
"""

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


def _field(level, variable="t", level_type="pressure", value=None, step=None, member=None, labels=None):
    from earthkit.data import Field

    kwargs = {"geography": {"latitudes": LAT, "longitudes": LON}}
    if step is not None:
        kwargs["time"] = {"base_datetime": BASE, "step": step}
    if member is not None:
        kwargs["ensemble"] = {"member": member}
    if labels is not None:
        kwargs["labels"] = labels
    return Field.from_components(
        values=np.full(SHAPE, float(level) if value is None else float(value)),
        parameter={"variable": variable, "units": "K"},
        vertical={"level": level, "level_type": level_type},
        **kwargs,
    )


def _column(levels=(300, 500), **kwargs):
    return [_field(lev, **kwargs) for lev in levels]


def _fl(fields):
    from earthkit.data import FieldList

    return FieldList.from_fields(list(fields))


def _levels(column):
    return list(column.fields.get("vertical.level"))


def _disjoint_columns():
    """Two columns differing only in their step, with disjoint levels.

    Merged into a single column they hold 300, 500, 700 and 850: unique levels, so no other check
    would notice the merge.
    """
    return _fl(_column((300, 500), step=0 * HOURS) + _column((700, 850), step=6 * HOURS))


def _two_steps():
    """Two columns differing only in their step, on the same levels."""
    return _fl(_column((300, 500), step=0 * HOURS) + _column((300, 500), step=6 * HOURS))


# --------------------------------------------------------------------------------------
# a key without any value in the data is an error
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("key", ["time.stpp", "time.steps", "parameter.variabl", "metadata.expver", "nope"])
def test_split_columns_misspelled_key_is_an_error(key):
    from earthkit.meteo.vertical.fieldlist.columns import split_columns

    fl = _disjoint_columns()
    # the automatic identity and the right key both make two columns
    assert len(split_columns(fl, "data")) == 2
    assert len(split_columns(fl, "data", column_keys=["time.step"])) == 2

    with pytest.raises(ValueError, match="column_keys") as e:
        split_columns(fl, "data", column_keys=[key])
    text = str(e.value)
    assert key in text
    assert '"data"' in text

    # the same key given as a plain string
    with pytest.raises(ValueError, match="column_keys"):
        split_columns(fl, "data", column_keys=key)


def test_split_columns_only_the_keys_without_value_are_listed():
    from earthkit.meteo.vertical.fieldlist.columns import split_columns

    with pytest.raises(ValueError, match="column_keys") as e:
        split_columns(_disjoint_columns(), "data", column_keys=["time.step", "parameter.variabl", "ensemble.mber"])
    text = str(e.value)
    assert "parameter.variabl" in text
    assert "ensemble.mber" in text
    assert "time.step" not in text


def test_split_columns_a_key_without_value_is_reported_before_the_duplicate_levels():
    from earthkit.meteo.vertical.fieldlist.columns import split_columns

    # merged, these fields also collide on their level: the key is the cause, it is named first
    fields = _column([500], step=0 * HOURS) + _column([500], step=6 * HOURS)
    with pytest.raises(ValueError, match="column_keys") as e:
        split_columns(_fl(fields), "data", column_keys=["time.stpp"])
    assert "time.stpp" in str(e.value)
    assert "one field for each vertical level" not in str(e.value)


def test_split_columns_key_the_fields_do_not_have():
    from earthkit.meteo.vertical.fieldlist.columns import split_columns

    # these fields have no time at all: "time.step" cannot separate anything
    with pytest.raises(ValueError, match="column_keys") as e:
        split_columns(_fl(_column()), "data", column_keys=["time.step"])
    assert "time.step" in str(e.value)

    # the same key with fields that have it is the normal case
    assert len(split_columns(_disjoint_columns(), "data", column_keys=["time.step"])) == 2


def test_split_columns_key_without_value_grib():
    from earthkit.meteo.vertical.fieldlist.columns import split_columns

    fl = _get_fieldlist("tuv_pl.grib").sel({"parameter.variable": "t"})

    # the GRIB experiment key is readable, its misspelling is not
    assert len(split_columns(fl, "data", column_keys=["metadata.expver"])) == 1
    with pytest.raises(ValueError, match="column_keys") as e:
        split_columns(fl, "data", column_keys=["metadata.experr"])
    assert "metadata.experr" in str(e.value)

    # a raw GRIB key without the "metadata." prefix is not read: it is an error, not a silent merge
    with pytest.raises(ValueError, match="column_keys") as e:
        split_columns(fl, "data", column_keys=["parameter.variable", "shortName"])
    assert "shortName" in str(e.value)


def test_high_level_function_with_a_misspelled_key():
    import earthkit.meteo.vertical.fieldlist as vertical

    fl = _disjoint_columns()
    with pytest.raises(ValueError, match="column_keys") as e:
        vertical.interpolate_to_pressure_levels(fl, fl, [400.0, 600.0], column_keys=["time.stpp"])
    assert "time.stpp" in str(e.value)


# --------------------------------------------------------------------------------------
# a key only some of the fields have is not an error
# --------------------------------------------------------------------------------------


def test_split_columns_key_of_some_fields_only():
    from earthkit.meteo.vertical.fieldlist.columns import split_columns

    labelled = _column((300, 500), labels={"experiment": "a"})
    plain = _column((700, 850))
    columns = split_columns(_fl(labelled + plain), "data", column_keys=["labels.experiment"])

    # the fields without the key make a column of their own, as before
    assert len(columns) == 2
    assert [_levels(c) for c in columns] == [[300, 500], [700, 850]]
    assert dict(columns[0].key)["labels.experiment"] == "a"
    assert dict(columns[1].key)["labels.experiment"] is None

    # the columns that share the value, among them the absence of it, are merged
    columns = split_columns(_fl(labelled + _column((700, 850), labels={"experiment": "a"})), "data")
    assert len(columns) == 1


def test_split_columns_no_check_without_column_keys():
    from earthkit.meteo.vertical.fieldlist.columns import split_columns

    # the automatic identity always holds keys without any value: no time, no member, no label
    columns = split_columns(_fl(_column()), "data")
    assert len(columns) == 1
    identity = dict(columns[0].key)
    assert identity["time.step"] is None
    assert identity["ensemble.member"] is None


# --------------------------------------------------------------------------------------
# an empty list of keys
# --------------------------------------------------------------------------------------


def test_split_columns_empty_column_keys_is_a_single_column():
    from earthkit.meteo.vertical.fieldlist.columns import split_columns

    fl = _disjoint_columns()

    # documented: [] is an empty identity, so a single column with all the fields,
    # while None uses all the metadata
    columns = split_columns(fl, "data", column_keys=[])
    assert len(columns) == 1
    assert columns[0].key == ()
    assert columns[0].match_key == ()
    assert len(columns[0].fields) == len(fl)
    assert _levels(columns[0]) == [300, 500, 700, 850]

    assert len(split_columns(fl, "data", column_keys=None)) == 2
    assert len(split_columns(fl, "data", column_keys=["time.step"])) == 2


# --------------------------------------------------------------------------------------
# the partners of a match may have no value for any of the keys
# --------------------------------------------------------------------------------------


def test_match_functions_allow_keys_without_value():
    from earthkit.meteo.vertical.fieldlist.columns import match_columns, match_fields, match_targets, split_columns

    columns = split_columns(_two_steps(), "data", column_keys=["time.step"])
    assert len(columns) == 2

    # a coordinate, single-level fields and targets without any time: reused for every column
    p = _column((300, 500), variable="pres", value=50000.0)
    values = match_columns(columns, _fl(p), "p", column_keys=["time.step"])
    assert len(values) == 2
    assert values[0] is values[1]

    out = match_fields(
        columns, _field(0, variable="sp", level_type="surface", value=9.0), "sp", column_keys=["time.step"]
    )
    assert len(out) == 2 and out[0] is out[1]

    targets = _fl(_column((1.0, 2.0), variable="pres"))
    for keys in (["time.step"], [], None):
        out = match_targets(columns, targets, "target_p", column_keys=keys)
        assert len(out) == 2 and out[0] is out[1]


def test_match_functions_still_check_the_vertical_keys():
    from earthkit.meteo.vertical.fieldlist.columns import match_targets, split_columns

    columns = split_columns(_two_steps(), "data")
    targets = _fl(_column((1.0, 2.0), variable="pres"))
    with pytest.raises(ValueError, match="vertical key"):
        match_targets(columns, targets, "target_p", column_keys=["vertical.level"])
    with pytest.raises(ValueError, match="list of metadata keys"):
        match_targets(columns, targets, "target_p", column_keys=[1])


# --------------------------------------------------------------------------------------
# the fallback of _get: fields whose metadata cannot be read in one call
# --------------------------------------------------------------------------------------


class _KeyByKeysField:
    """A field whose metadata can only be read key by key, like a source that cannot read a list
    of keys or a whole namespace in one call.

    ``unreadable`` are the keys that cannot be read at all, ``namespaces`` the namespaces that can.
    """

    def __init__(self, values, unreadable=(), namespaces=None):
        self.values = dict(values)
        self.unreadable = set(unreadable)
        self.namespaces = dict(namespaces or {})

    def get(self, keys=None, collections=None, **kwargs):
        if collections is not None and keys is None:
            out = {}
            for c in collections:
                if c not in self.namespaces:
                    raise RuntimeError(f"the namespace {c} cannot be read")
                out.update(self.namespaces[c])
            return out
        if not isinstance(keys, str):
            raise RuntimeError("the keys cannot be read in one call")
        if keys in self.unreadable:
            raise KeyError(keys)
        return self.values.get(keys)


def test_get_reads_the_keys_one_by_one_when_the_bulk_read_fails():
    from earthkit.meteo.vertical.fieldlist.columns import _get

    field = _KeyByKeysField({"a": 1, "b": 2}, namespaces={"metadata.mars": {"metadata.mars.class": "od"}})

    assert _get(field, ["a", "b"]) == {"a": 1, "b": 2}
    assert _get(field, ["a", "b"], collections=["metadata.mars"]) == {"a": 1, "b": 2, "metadata.mars.class": "od"}


def test_get_unreadable_key_and_namespace_are_none():
    from earthkit.meteo.vertical.fieldlist.columns import _get

    field = _KeyByKeysField({"a": 1}, unreadable=["b"])

    # a key that raises, and a key the field does not have, are both None
    assert _get(field, ["a", "b", "c"]) == {"a": 1, "b": None, "c": None}

    # a namespace that cannot be read at all is None, held under its own name
    assert _get(field, ["a"], collections=["metadata.mars"]) == {"a": 1, "metadata.mars": None}
    assert _get(field, ["a"], collections=["metadata.mars", "metadata.ls"]) == {
        "a": 1,
        "metadata.mars": None,
        "metadata.ls": None,
    }


def test_read_field_with_a_key_by_key_field():
    from earthkit.meteo.vertical.fieldlist.columns import _check_keys_read, _GridDigests, _read_field

    field = _KeyByKeysField(
        {"time.step": 6 * HOURS, "vertical.level": 500, "vertical.level_type": "pressure"},
        unreadable=["ensemble.member"],
    )

    key, level, level_type = _read_field(field, ["time.step", "ensemble.member"], _GridDigests())
    assert key == (("ensemble.member", None), ("time.step", 6 * HOURS))
    assert level == 500
    assert level_type == "pressure"

    # a key the field cannot read at all is the one the new check rejects
    with pytest.raises(ValueError, match="ensemble.member"):
        _check_keys_read("data", ["time.step", "ensemble.member"], {k for k, v in key if v is not None})
    # the check passes when every key has a value in at least one field
    _check_keys_read("data", ["time.step", "ensemble.member"], {"ensemble.member", "time.step"})
