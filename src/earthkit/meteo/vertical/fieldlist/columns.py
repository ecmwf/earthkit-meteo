# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

r"""Splitting of a FieldList into vertical columns and pairing of columns.

A *vertical column* is a set of fields that differ only in their vertical level: one field
for each level. A FieldList can hold many columns (any mix of parameters, base times, steps,
ensemble members, experiments, grids, ...). :func:`split_columns` finds them and
:func:`match_columns` pairs the columns of a data FieldList with the columns of a
coordinate FieldList (pressure, height, density, ...). :func:`match_fields` pairs single-level
fields (surface pressure, orography, ...) and :func:`match_targets` pairs the target fields of an
interpolation with the columns of a data FieldList.

Column identity
---------------
By default (``column_keys=None``) two fields belong to the same column when ALL of their
non-vertical metadata is equal. The identity of a column is the tuple of ``(name, value)``
pairs sorted by name, holding:

* every key listed by ``keys()`` of the field components ``parameter``, ``time``,
  ``ensemble``, ``proc`` and ``labels`` (e.g. ``"parameter.variable"``, ``"time.step"``,
  ``"ensemble.member"``, ``"proc.time_method"``, ``"labels.<name>"``);
* the grid, as two pairs: ``"grid.shape"`` and ``"grid.digest"``. The digest is a value
  based hash of the shape and of the latitudes and longitudes (rounded to 6 decimals,
  longitudes taken modulo 360), identical for every kind of field: a GRIB field and a field
  built with ``Field.from_components`` on the same latitudes and longitudes have the same
  digest. It is None when the field has no coordinates (only its shape is known);
* the GRIB experiment keys that have no component equivalent: the keys of the ``mars``
  namespace (``"metadata.mars.class"``, ``"metadata.mars.stream"``,
  ``"metadata.mars.expver"``, ``"metadata.mars.type"``, ``"metadata.mars.domain"``, ...)
  except the ones covered by the components or by the vertical (date, time, step, number,
  param, levelist, levtype, fcmonth, fcperiod). The ``mars`` namespace is not updated by
  ``Field.set``, that is why the keys covered by the components are never read from it. Fields
  that are not GRIB have no such keys;
* the vertical level type, ``"vertical.level_type"``: a column has a single level type.

The identity only holds keys that read the SAME value before and after ``Field.set``: a field
updated with ``Field.set`` (e.g. ``set({"time.step": ...})``, ``set({"values": ...})``) must stay
in the column of the original GRIB fields. For this reason the raw GRIB keys read with the
``"metadata."`` prefix (e.g. ``"metadata.generatingProcessIdentifier"``, which reads None after a
``Field.set`` of the time) are NOT part of the automatic identity; only the mars namespace is, as
it still reads the same values after ``Field.set``. Raw ``"metadata."`` keys given in
``column_keys`` are used as they are, so they can split original and updated fields.

The values are normalised to hashable values BY VALUE (e.g. ``proc.time``, which is an
object compared by identity, becomes ``(value, method)``; dictionaries become tuples
sorted by key; arrays become a digest). A missing value is kept as None.

With ``column_keys`` (a list of metadata keys, the keys of
:py:meth:`earthkit.data.Field.get`) the identity of a column is made only of those keys,
which replace all the keys above. A vertical key (``"vertical.*"``, ``"level"``,
``"levelist"``, ``"levtype"``, ``"typeOfLevel"``, ...) cannot be a column key. A column
always has a single level type. Every key must have a value in at least one field of the
data: a key that cannot be read, e.g. a misspelled one, is None in every field and would
merge all the fields into a single column, so it is an error. A key that only some of the
fields have is not an error: these fields share an identity. An empty list is a single
column holding all the fields; pass None to use all the metadata. Keys with no value in
any field are allowed for the fields of a coordinate, of a target or of a single level
partner (see below): such a fieldlist has no identity and is reused.

Coordinate association identity
-------------------------------
The fields of a coordinate FieldList are grouped into columns by the association identity
(so their parameter does not split them) and the coordinate columns are paired with the columns of
the data by the same identity. It is the column identity WITHOUT the parameter keys
(``parameter.*``, ``proc.*``, ``labels.*``, the GRIB parameter aliases such as ``param`` or
``shortName``) and WITHOUT the vertical keys. It is therefore made of the time, the ensemble, the
grid and the experiment keys. The level type is not compared between data and coordinate (but a
coordinate column has a single one). A key that is None (or missing) in one of the two identities
is ignored, so that the fields computed without such metadata can be paired with any column.

Residual risk
-------------
No list of keys is guaranteed to be complete. If two distinct columns differ only in a
metadata value that is not read here AND their sets of levels are disjoint, they are merged
silently into one column (with the same levels they are reported as duplicate levels, see
below). Use ``column_keys`` when the columns are known to differ in some other key. When a
column has duplicate levels the error names the keys in which the duplicated fields
differ.

The metadata of each field is read in a single pass. Reading it does not decode the field
values.
"""

from __future__ import annotations

import datetime
import hashlib
from typing import Any, NamedTuple

import numpy as np
from earthkit.data import Field, FieldList  # type: ignore[import]
from numpy.typing import NDArray

__all__ = ["Column", "match_columns", "match_fields", "match_targets", "split_columns"]

# Components whose keys all identify a column
_COMPONENTS = ("parameter", "time", "ensemble", "proc", "labels")

_LEVEL = "vertical.level"
_LEVEL_TYPE = "vertical.level_type"
_UNIQUE_GRID_ID = "geography.unique_grid_id"
_SHAPE = "geography.shape"
_GRID_SHAPE = "grid.shape"
_GRID_DIGEST = "grid.digest"

# GRIB namespaces and keys without component equivalent
_MARS = "metadata.mars"
_MARS_PREFIX = _MARS + "."
_LS = "metadata.ls"
_GENERATING_PROCESS = "metadata.generatingProcessIdentifier"

# Keys of the mars namespace covered by the components (parameter, time, ensemble) or by the
# vertical. The namespace is not updated by Field.set, so they cannot be trusted.
_MARS_COVERED = frozenset({"date", "time", "step", "number", "param", "levelist", "levtype", "fcmonth", "fcperiod"})

# Names (last element of a key) of the vertical keys and aliases
_VERTICAL_NAMES = frozenset({
    "level",
    "levels",
    "levelist",
    "levtype",
    "level_type",
    "typeOfLevel",
    "topLevel",
    "bottomLevel",
    "layer",
    "abbreviation",
    "number_of_levels",
    "coefficients",
    "coefficient_names",
    "parametric",
    "pv",
})

# Names (last element of a key) of the parameter keys and aliases
_PARAMETER_NAMES = frozenset({
    "param",
    "paramId",
    "shortName",
    "name",
    "cfName",
    "cfVarName",
    "variable",
    "units",
    "long_name",
    "standard_name",
})

# Precedence when describing a column in the error messages
_DESCRIBE_FIRST = ("parameter.variable", "time.base_datetime", "time.step", "ensemble.member", _LEVEL_TYPE)
_DESCRIBE_MAX = 8

# number of decimals the coordinates are rounded to before they are hashed
_GRID_DECIMALS = 6


class Column(NamedTuple):
    r"""A vertical column of a FieldList.

    Attributes
    ----------
    key: tuple
        The column identity: a tuple of ``(name, value)`` pairs, hashable.
    match_key: tuple
        The coordinate association identity: the pairs of ``key`` that are neither parameter
        nor vertical keys.
    fields: FieldList
        The fields of the column, sorted by ``vertical.level`` in ascending order.
    """

    key: tuple
    match_key: tuple
    fields: Any


# --------------------------------------------------------------------------------------
# values
# --------------------------------------------------------------------------------------

_SIMPLE_TYPES = (str, bytes, bool, int, datetime.datetime, datetime.date, datetime.time, datetime.timedelta)


def _normalise(value: Any) -> Any:
    """Return a hashable representation of ``value`` that compares by value."""
    if value is None or isinstance(value, _SIMPLE_TYPES):
        return value
    if isinstance(value, np.generic):
        return _normalise(value.item())
    if isinstance(value, float):
        return ("nan",) if value != value else value
    if isinstance(value, np.ndarray):
        a = np.ascontiguousarray(value)
        return ("array", a.shape, str(a.dtype), hashlib.md5(a.tobytes()).hexdigest())
    if isinstance(value, dict):
        return ("dict", tuple(sorted(((str(k), _normalise(v)) for k, v in value.items()), key=lambda x: x[0])))
    if isinstance(value, (list, tuple)):
        return tuple(_normalise(v) for v in value)
    if isinstance(value, (set, frozenset)):
        return ("set", tuple(sorted((_normalise(v) for v in value), key=repr)))
    if hasattr(value, "value") and hasattr(value, "method"):
        # processing items (e.g. the "proc.time" key), compared by identity
        return ("item", _normalise(value.value), str(value.method))
    # everything else (units, enumerations, ...) is represented by its type and its text
    return ("object", type(value).__name__, str(value))


def _get(field: Field, keys: list[str], collections: list[str] | None = None) -> dict[str, Any]:
    """Read keys (and namespaces, flattened) of a field with a single call, missing keys are None."""
    try:
        return field.get(keys, collections=collections, default=None, output=dict, flatten_dict=True)
    except Exception:
        # a key that cannot be read for this kind of field is a missing key
        out: dict[str, Any] = {}
        for k in keys:
            try:
                out[k] = field.get(k, default=None)
            except Exception:
                out[k] = None
        for c in collections or []:
            try:
                out.update(field.get(collections=[c], output=dict, flatten_dict=True))
            except Exception:
                out[c] = None
        return out


def _component_keys(field: Field) -> list[str]:
    """Return the names of all the keys of the components identifying a column."""
    keys = []
    for name in _COMPONENTS:
        try:
            keys.extend(f"{name}.{k}" for k in getattr(field, name).keys())
        except Exception:
            continue
    return keys


def _is_vertical_key(key: str) -> bool:
    return key.startswith("vertical.") or key.rsplit(".", 1)[-1] in _VERTICAL_NAMES


def _is_parameter_key(key: str) -> bool:
    return key.startswith(("parameter.", "proc.", "labels.")) or key.rsplit(".", 1)[-1] in _PARAMETER_NAMES


def _describe(pairs: tuple) -> str:
    """Return a short text for a column identity, for the error messages."""
    items = {k: v for k, v in pairs if v is not None}
    names = [k for k in _DESCRIBE_FIRST if k in items] + [k for k in items if k not in _DESCRIBE_FIRST]
    text = ", ".join(f"{k}={items[k]}" for k in names[:_DESCRIBE_MAX])
    if len(names) > _DESCRIBE_MAX:
        text += ", ..."
    return "(" + text + ")"


# --------------------------------------------------------------------------------------
# grid
# --------------------------------------------------------------------------------------


def _is_grib_geography(geography: Any) -> bool:
    return any(c.__name__ == "GribGeography" for c in type(geography).__mro__)


class _GridDigests:
    """Value based grid identity of fields, computed once for each distinct (cheap) pre-key.

    The digest is a hash of the shape and of the rounded latitudes and longitudes, so it is the
    same for every kind of field on the same geometry. It is computed for the first field
    with a given pre-key and reused for the others: the pre-key is the md5 of the GRIB grid
    section for the GRIB fields and the identity of the geography object for the others
    (the unique grid id of a non-GRIB geography can be only the shape of the grid).
    """

    def __init__(self) -> None:
        self._cache: dict[tuple, tuple] = {}

    def get(self, field: Field, unique_id: Any, shape: Any) -> str | None:
        geography = field.geography
        if unique_id is not None and _is_grib_geography(geography):
            pre = ("grib", unique_id, shape)
        else:
            pre = ("object", id(geography))

        entry = self._cache.get(pre)
        if entry is None:
            # the geography object is kept to make sure its id is not reused during the call
            entry = (self._digest(field, shape), geography)
            self._cache[pre] = entry
        return entry[0]

    @staticmethod
    def _digest(field: Field, shape: Any) -> str | None:
        try:
            lat, lon = field.get(["geography.latitudes", "geography.longitudes"], default=None, output=tuple)
        except Exception:
            lat = lon = None
        if lat is None and lon is None:
            return None

        h = hashlib.md5()
        h.update(repr(shape).encode())
        for a, is_longitude in ((lat, False), (lon, True)):
            if a is None:
                h.update(b"none")
                continue
            # + 0.0 turns -0.0 into 0.0
            a = np.round(np.asarray(a, dtype=np.float64).ravel(), _GRID_DECIMALS) + 0.0
            if is_longitude:
                a = np.mod(a, 360.0)
            h.update(a.tobytes())
        return h.hexdigest()


# --------------------------------------------------------------------------------------
# splitting
# --------------------------------------------------------------------------------------


def _as_fieldlist(fl: Any, name: str) -> FieldList:
    if isinstance(fl, Field):
        fl = FieldList.from_fields([fl])

    if not isinstance(fl, FieldList):
        raise ValueError(f'"{name}" must be a FieldList. Found {type(fl)}.')
    if len(fl) == 0:
        raise ValueError(f'"{name}" must contain at least one field.')
    return fl


def _check_column_keys(column_keys: Any) -> list[str] | None:
    if column_keys is None:
        return None
    if isinstance(column_keys, str):
        column_keys = [column_keys]
    try:
        keys = list(column_keys)
    except TypeError:
        raise ValueError(f'"column_keys" must be a list of metadata keys. Found {type(column_keys)}.') from None
    for k in keys:
        if not isinstance(k, str):
            raise ValueError(f'"column_keys" must be a list of metadata keys. Found {k!r}.')
        if _is_vertical_key(k):
            raise ValueError(
                f'"column_keys" cannot contain the vertical key "{k}": the fields of a column differ in their vertical '
                "level."
            )
    return sorted(set(keys))


def _check_keys_read(name: str, column_keys: list[str], read: set) -> None:
    """Check that every column key has a value in at least one field.

    A key that cannot be read (e.g. a misspelling) is None in every field: it cannot separate
    anything and all the fields would be merged into a single column, with no error. Keys with
    no value in any field are only allowed for the partners of a match, which can have no
    identity at all (:class:`_Picker`).
    """
    missing = [k for k in column_keys if k not in read]
    if missing:
        raise ValueError(
            f'None of the fields of "{name}" has a value for the "column_keys" {missing}. Such a key cannot '
            "separate any column: all the fields would be merged into one. Check the spelling of the keys or "
            "pass a key with a value in at least one field."
        )


def _read_field(field: Field, column_keys: list[str] | None, digests: _GridDigests) -> tuple[tuple, Any, Any]:
    """Read the identity, the level and the level type of a field in a single pass."""
    if column_keys is None:
        keys = _component_keys(field) + [_LEVEL, _LEVEL_TYPE, _UNIQUE_GRID_ID, _SHAPE]
        values = _get(field, keys, collections=[_MARS])

        pairs = {}
        for k, v in values.items():
            if k in (_LEVEL, _UNIQUE_GRID_ID, _SHAPE, _MARS):
                continue
            if k.startswith(_MARS_PREFIX) and k[len(_MARS_PREFIX) :] in _MARS_COVERED:
                continue
            pairs[k] = _normalise(v)

        shape = _normalise(values.get(_SHAPE))
        pairs[_GRID_SHAPE] = shape
        pairs[_GRID_DIGEST] = digests.get(field, values.get(_UNIQUE_GRID_ID), shape)
    else:
        values = _get(field, list(column_keys) + [_LEVEL, _LEVEL_TYPE])
        pairs = {k: _normalise(values.get(k)) for k in column_keys}

    return tuple(sorted(pairs.items(), key=lambda x: x[0])), values.get(_LEVEL), values.get(_LEVEL_TYPE)


def _match_key(key: tuple) -> tuple:
    return tuple((k, v) for k, v in key if not (_is_vertical_key(k) or _is_parameter_key(k)))


def _differing_keys(fields: list[Field]) -> list[str]:
    """Return the names of the metadata keys with different values in some of the fields.

    A wider set of keys than the one identifying a column is compared: all the component keys,
    the full ``mars`` and ``ls`` namespaces and the grid.
    """
    digests = _GridDigests()
    rows = []
    for f in fields:
        # the raw GRIB keys are compared here, not in the identity: they are lost by Field.set
        keys = _component_keys(f) + [_UNIQUE_GRID_ID, _SHAPE, _GENERATING_PROCESS]
        values = _get(f, keys, collections=[_MARS, _LS])
        row = {k: _normalise(v) for k, v in values.items() if k not in (_MARS, _LS)}
        shape = row.pop(_SHAPE, None)
        row[_GRID_SHAPE] = shape
        row[_GRID_DIGEST] = digests.get(f, values.get(_UNIQUE_GRID_ID), shape)
        row.pop(_UNIQUE_GRID_ID, None)
        rows.append(row)

    names = set().union(*rows)
    return sorted(n for n in names if len({repr(r.get(n)) for r in rows}) > 1)


class _Group:
    def __init__(self) -> None:
        self.indices: list[int] = []
        self.levels: list[Any] = []
        self.level_types: dict[Any, None] = {}


def _check_column(fl: FieldList, name: str, key: tuple, group: _Group) -> NDArray[Any]:
    """Check a column and return the permutation sorting its fields by level."""
    if len(group.level_types) != 1:
        raise ValueError(
            f'"{name}" must contain fields with a single vertical level type in each column. '
            f"The column {_describe(key)} has {len(group.level_types)}: {list(group.level_types)}."
        )

    try:
        levels = np.asarray(group.levels, dtype=float)
        valid = levels.ndim == 1 and not np.isnan(levels).any()
    except (TypeError, ValueError):
        valid = False
    if not valid:
        raise ValueError(
            f'"{name}" must contain fields with a numeric vertical level. Found {group.levels} in the '
            f"column {_describe(key)}."
        )

    unique, counts = np.unique(levels, return_counts=True)
    if len(unique) != len(levels):
        level = unique[counts > 1][0]
        dup = [fl[group.indices[j]] for j in np.flatnonzero(levels == level)]
        diff = _differing_keys(dup)
        if diff:
            diff_text = f"The fields with the level {level:g} differ in: {diff}. "
        else:
            diff_text = f"The fields with the level {level:g} are identical in all the metadata compared. "
        raise ValueError(
            f'"{name}" must contain exactly one field for each vertical level in each column. The column '
            f"{_describe(key)} has {len(levels)} fields with {len(unique)} distinct levels. {diff_text}"
            'Pass "column_keys" with the metadata keys identifying a column to split them into columns.'
        )

    return np.argsort(levels, kind="stable")


def split_columns(fl: FieldList | Field, name: str, column_keys: list[str] | None = None) -> list[Column]:
    r"""Split a FieldList into vertical columns.

    The metadata of every field is read in a single pass and the fields are grouped by the
    column identity: all the non-vertical metadata (see the module documentation for the
    exact definition), or the keys in ``column_keys``. Every column is checked: it has one
    vertical level type and its levels are unique.

    The values of the identities are normalised, so they are hashable and compare by value.
    As no list of keys can be guaranteed to be complete, two columns that differ only in a key
    that is not read and that have disjoint levels are merged silently: pass ``column_keys`` in
    such a case.

    Parameters
    ----------
    fl: FieldList | Field
        Input to split. A single Field is accepted and wrapped into a FieldList.
    name: str
        Name of the argument, used in the error messages.
    column_keys: list of str | None
        Metadata keys (as in :py:meth:`earthkit.data.Field.get`) identifying a column. When
        None (default) all the non-vertical metadata is used. Vertical keys are not allowed.
        Each key must have a value in at least one field of ``fl``. An empty list gives a
        single column with all the fields of ``fl``.

    Returns
    -------
    list of Column
        The columns in order of first appearance in ``fl``. Each :class:`Column` has the
        fields ``key`` (the column identity, a hashable tuple of ``(name, value)`` pairs),
        ``match_key`` (the coordinate association identity, the same pairs without the
        parameter and vertical keys) and ``fields`` (a FieldList view with the fields of the
        column sorted by ``vertical.level`` in ascending order).

    Raises
    ------
    ValueError
        If ``fl`` is not a Field or a FieldList, if it is empty, if ``column_keys`` contains a
        vertical key or a key with no value in any field of ``fl`` (e.g. a misspelled key, which
        would merge all the fields into a single column), or if a column has more than one
        vertical level type or duplicate levels. In the last case the message lists the keys in
        which the duplicated fields differ.
    """
    return _split(fl, name, column_keys, coordinate=False)


def _split(fl: Any, name: str, column_keys: list[str] | None, coordinate: bool) -> list[Column]:
    """Split ``fl`` into columns; for coordinates the columns are defined by the association identity."""
    fl = _as_fieldlist(fl, name)
    column_keys = _check_column_keys(column_keys)

    digests = _GridDigests()
    groups: dict[tuple, _Group] = {}
    # the names of the column keys with a value in at least one field, only for the data: a
    # coordinate or a partner of a match is allowed to have none of them (see _check_keys_read)
    checked = column_keys if column_keys and not coordinate else None
    read: set = set()
    for i, field in enumerate(fl):
        key, level, level_type = _read_field(field, column_keys, digests)
        if checked is not None:
            read.update(k for k, v in key if v is not None)
        if coordinate:
            # the parameter (e.g. the surface pressure and the pressure of the model levels) does not
            # define a column of a coordinate
            key = _match_key(key)
        group = groups.get(key)
        if group is None:
            group = groups[key] = _Group()
        group.indices.append(i)
        group.levels.append(level)
        group.level_types[_normalise(level_type)] = None

    if checked is not None:
        _check_keys_read(name, checked, read)

    columns = []
    for key, group in groups.items():
        order = _check_column(fl, name, key, group)
        columns.append(Column(key, _match_key(key), fl[[group.indices[j] for j in order]]))
    return columns


# --------------------------------------------------------------------------------------
# pairing
# --------------------------------------------------------------------------------------


def _compatible(da: dict, db: dict) -> bool:
    """Whether two association identities are equal, ignoring the keys that are None or missing."""
    for k in da.keys() & db.keys():
        if da[k] is not None and db[k] is not None and da[k] != db[k]:
            return False
    return True


class _Picker:
    """Pairing of the data columns with a list of association identities, prepared once.

    ``keys`` are the identities of the partners (columns, field sets or target sets), in
    order. :meth:`pick` returns the index of the one that pairs with a data column. A single
    identity is used for every data column, without comparing it. Otherwise exactly one
    identity must be compatible with the one of the data column. With ``prefer_specific`` an
    identity without any value (e.g. fields without time and ensemble, when the column keys
    are only time keys) is used only when no other identity is compatible.

    The identities are turned into dicts once, for the None-tolerant scan. When all of them
    are complete (same key names everywhere and no value is None) and distinct, an identity
    exactly equal to the one of a data column cannot be compatible with any other one: a
    dictionary lookup then returns the partner without scanning the identities.
    """

    def __init__(self, keys: list[tuple], name: str, noun: str = "column", prefer_specific: bool = False) -> None:
        self.keys = keys
        self.name = name
        self.noun = noun
        self.prefer_specific = prefer_specific
        self.dicts = [dict(k) for k in keys]
        self.exact: dict[tuple, int] = {}
        if len(keys) > 1:
            names = {tuple(n for n, _ in key) for key in keys}
            if len(names) == 1 and len(set(keys)) == len(keys) and all(v is not None for key in keys for _, v in key):
                self.exact = {key: i for i, key in enumerate(keys)}

    def pick(self, data: Column) -> int:
        """Return the index of the identity that pairs with the data column ``data``."""
        if len(self.keys) == 1:
            return 0

        if self.exact:
            index = self.exact.get(data.match_key)
            if index is not None:
                return index

        da = dict(data.match_key)
        found = [i for i, db in enumerate(self.dicts) if _compatible(da, db)]
        if self.prefer_specific and len(found) > 1:
            found = [i for i in found if any(v is not None for _, v in self.keys[i])] or found
        if len(found) != 1:
            keys = self.keys
            options = "; ".join(_describe(keys[i]) for i in (found or range(len(keys))))
            problem = f"has no matching {self.noun}" if not found else f"has {len(found)} matching {self.noun}s"
            raise ValueError(
                f'"{self.name}" holds {len(keys)} {self.noun}s. The data column {_describe(data.key)} {problem} in '
                f'"{self.name}": exactly one is needed, with the same time, ensemble, grid and experiment metadata. '
                f"{'Candidates' if found else f'Available {self.noun}s'}: {options}."
            )
        return found[0]


class _Values:
    """Values of fields or field lists, an item reused by consecutive columns is read once."""

    def __init__(self, items: list[Any]) -> None:
        self.items = items
        self._last: tuple[Any, Any] | None = None

    def get(self, i: int) -> Any:
        item = self.items[i]
        if not isinstance(item, (Field, FieldList)):
            return item
        if self._last is None or self._last[0] is not item:
            self._last = (item, item.to_numpy(copy=False))
        return self._last[1]


class _LazyColumns(list):
    """The values of partner columns matched to the data columns, read one column at a time.

    A list with one element per data column, as returned by :func:`match_columns`: accessing
    the element of a data column returns the numpy values of its partner column. The partner
    fields are only converted to numpy when they are accessed, not when the columns are
    matched and checked (which uses the metadata only), and only the last read column is
    kept (:class:`_Values`): a run over many columns holds one partner at a time instead of
    all of them, while consecutive data columns sharing a partner share its array.
    """

    def __init__(self, fields: list[FieldList]) -> None:
        # the list itself holds the FieldList views of the partners: their values are read by __getitem__
        super().__init__(fields)
        self._values = _Values(fields)

    def __getitem__(self, index: Any) -> Any:
        if isinstance(index, slice):
            return [self._values.get(i) for i in range(*index.indices(len(self)))]
        return self._values.get(index)

    def __iter__(self) -> Any:
        for i in range(len(self)):
            yield self[i]


def match_columns(
    data_columns: list[Column],
    fl: FieldList | Field,
    name: str,
    column_keys: list[str] | None = None,
    interfaces: bool = True,
) -> _LazyColumns:
    r"""Pair the columns of a coordinate FieldList with data columns and return their values.

    ``fl`` (e.g. pressure, height or density) is split into columns, but not like the data:
    its fields are grouped by the association identity (``Column.match_key``: time, ensemble,
    grid and experiment keys), so the parameter of the coordinate fields does not define a
    column and a coordinate can be made of several parameters (e.g. the surface pressure and the
    pressure of the model levels, closing a column of layer interfaces). With ``column_keys``
    the coordinate fields are grouped by the keys of ``column_keys`` that are neither parameter
    nor vertical keys. Each coordinate column is checked like a data column: it has a single
    level type and unique levels.

    When ``fl`` holds a single column it is used for every data column. Otherwise each data
    column is paired with the coordinate column with the same association identity (a key that
    is None on either side is ignored; the parameter and the level type are not compared) and
    there must be exactly one.

    A coordinate column must have as many fields as the data column, defined on the same
    levels, or (when ``interfaces`` is True) one more field, defined on the layer interfaces
    enclosing the data levels. In the latter case the fields are matched to the data by their
    order, e.g. the hybrid half-levels 0, ..., N enclose the hybrid full-levels 1, ..., N.

    Parameters
    ----------
    data_columns: list of Column
        The data columns, as returned by :func:`split_columns`.
    fl: FieldList | Field
        The coordinate fields.
    name: str
        Name of ``fl``, used in the error messages.
    column_keys: list of str | None
        The same keys that were used to split the data. A key with no value in any of these
        fields is not an error, unlike for the data: the fields are matched without it.
    interfaces: bool
        Whether the coordinate may be defined on the layer interfaces.

    Returns
    -------
    list of ndarray
        For each data column, in the same order, the values of the coordinate column with the
        vertical axis first (sorted by level). The values are read lazily, column by column:
        a coordinate column is converted to numpy only when it is accessed and only the last
        accessed column is kept, so that a run over many data columns never holds all the
        coordinates at once (see :class:`_LazyColumns`).

    Raises
    ------
    ValueError
        If ``fl`` is not valid (see :func:`split_columns`; a coordinate column with several
        level types or duplicate levels is an error too), if a data column has no or more than
        one coordinate column or if the number of fields or the levels of its coordinate column do
        not match the data column. All the checks are made with metadata only, before any field
        value is read.
    """
    columns = _split(fl, name, column_keys, coordinate=True)

    # the identities are read once and every data column is checked with metadata only,
    # before any partner value is converted to numpy: the returned sequence reads the
    # values column by column
    picker = _Picker([c.match_key for c in columns], name)
    fields = []
    for col in data_columns:
        index = picker.pick(col)
        coord = columns[index].fields
        _check_coordinate(coord, name, col, interfaces, described=len(data_columns) > 1)
        fields.append(coord)
    return _LazyColumns(fields)


def _levels(fl: FieldList) -> NDArray[Any]:
    return np.asarray(fl.get(_LEVEL), dtype=float)


def _check_coordinate(coord: FieldList, name: str, data: Column, interfaces: bool, described: bool) -> None:
    nlev = len(data.fields)
    n = len(coord)
    where = f" (data column {_describe(data.key)})" if described else ""

    if interfaces and n == nlev + 1:
        # The coordinate defines the layer interfaces: they are matched to the data levels by
        # their order, their level values are not compared to the ones of the data.
        return
    if n == nlev:
        lev = _levels(coord)
        ref = _levels(data.fields)
        if not np.allclose(lev, ref, rtol=1e-9, atol=1e-9):
            raise ValueError(
                f'Levels of "{name}" and "data" do not match. "{name}" is on {tuple(lev)} '
                f"while the levels of the input data are on {tuple(ref)}.{where}"
            )
        return

    options = f"{nlev} (on the data levels) or {nlev + 1} (on the layer interfaces)" if interfaces else f"{nlev}"
    raise ValueError(
        f'"{name}" must contain {options} fields, to match the {nlev} level(s) of "data". Found {n} field(s).{where}'
    )


# --------------------------------------------------------------------------------------
# pairing of single-level fields and targets
# --------------------------------------------------------------------------------------


class _Set:
    """The fields of a FieldList with the same association identity (not a column: any levels)."""

    def __init__(self) -> None:
        self.indices: list[int] = []
        self.levels: dict[Any, Any] = {}


def _group_fields(fl: Any, name: str, column_keys: list[str] | None) -> tuple[FieldList, list[tuple], list[_Set]]:
    """Group the fields of ``fl`` by the association identity, in order of first appearance.

    Unlike the columns, the fields of a group are kept in their input order and their levels are
    not checked.
    """
    fl = _as_fieldlist(fl, name)
    column_keys = _check_column_keys(column_keys)

    digests = _GridDigests()
    groups: dict[tuple, _Set] = {}
    for i, field in enumerate(fl):
        key, level, _ = _read_field(field, column_keys, digests)
        key = _match_key(key)
        group = groups.get(key)
        if group is None:
            group = groups[key] = _Set()
        group.indices.append(i)
        group.levels.setdefault(_normalise(level), level)
    return fl, list(groups), list(groups.values())


def _is_number(x: Any) -> bool:
    return isinstance(x, (int, float, np.integer, np.floating)) and not isinstance(x, (bool, np.bool_))


def _check_single_level(fl: FieldList, name: str, data: Column, key: tuple, group: _Set, described: bool) -> None:
    n = len(group.indices)
    where = f" (data column {_describe(data.key)})" if described else ""
    if len(group.levels) > 1:
        raise ValueError(
            f'"{name}" must contain single-level fields, one for each data column. The fields with the metadata '
            f"{_describe(key)} have {len(group.levels)} levels: {list(group.levels.values())}.{where}"
        )
    if n > 1:
        diff = _differing_keys([fl[i] for i in group.indices])
        if diff:
            diff_text = f"The fields differ in: {diff}. "
        else:
            diff_text = "The fields are identical in all the metadata compared. "
        raise ValueError(
            f'"{name}" must contain exactly one field for each data column. Found {n} fields with the same time, '
            f"ensemble, grid and experiment metadata {_describe(key)}. {diff_text}"
            f'Pass "column_keys" with the metadata keys identifying a column to separate them.{where}'
        )


def match_fields(
    data_columns: list[Column],
    fl: FieldList | Field | float | None,
    name: str,
    column_keys: list[str] | None = None,
) -> list[Field | float | None]:
    r"""Pair single-level fields (e.g. the surface pressure) with data columns.

    The fields of ``fl`` are grouped by the association identity (``Column.match_key``: time,
    ensemble, grid and experiment keys), so their parameter and level do not matter. Each group
    must be made of a single field on a single level: it is the partner of one data column.

    When ``fl`` holds a single group (e.g. a single Field) it is used for every data column,
    without comparing its metadata. Otherwise each data column is paired with the group with the
    same association identity (a key that is None on either side is ignored; the parameter and
    the level type are not compared) and there must be exactly one; a group without any value
    (e.g. fields without time and ensemble, with ``column_keys`` of time keys) is used only when
    no other group is compatible. No check is made of the level of the field: it can be a surface
    level or a single model level (e.g. the log of the surface pressure on the hybrid level 1).

    Parameters
    ----------
    data_columns: list of Column
        The data columns, as returned by :func:`split_columns`.
    fl: FieldList | Field | number | None
        The single-level fields. A number or None is not matched: it is reused for every data
        column.
    name: str
        Name of ``fl``, used in the error messages.
    column_keys: list of str | None
        The same keys that were used to split the data. A key with no value in any of these
        fields is not an error, unlike for the data: the fields are matched without it.

    Returns
    -------
    list of (Field | number | None)
        For each data column, in the same order, the partner Field, the number, or None. The Field
        of a group is the same object for all the columns that use it.

    Raises
    ------
    ValueError
        If ``fl`` is not a Field, a FieldList, a number or None, if it is an empty FieldList, if
        ``column_keys`` contains a vertical key, if a data column has no or more than one
        matching group of fields, or if the group of a data column has more than one field (the
        message lists the keys in which the fields differ) or more than one level.
    """
    if fl is None:
        return [None] * len(data_columns)
    if _is_number(fl):
        return [fl] * len(data_columns)
    if not isinstance(fl, (Field, FieldList)):
        raise ValueError(f'"{name}" must be a Field, a FieldList, a number or None. Found {type(fl)}.')

    fl, keys, groups = _group_fields(fl, name, column_keys)

    picker = _Picker(keys, name, "field set", prefer_specific=True)
    cache: dict[int, Field] = {}
    out = []
    for col in data_columns:
        index = picker.pick(col)
        if index not in cache:
            _check_single_level(fl, name, col, keys[index], groups[index], described=len(data_columns) > 1)
            cache[index] = fl[groups[index].indices[0]]
        out.append(cache[index])
    return out


def match_targets(
    data_columns: list[Column],
    fl: FieldList | Field,
    name: str,
    column_keys: list[str] | None = None,
) -> list[FieldList]:
    r"""Pair target fields (e.g. target pressure levels given as fields) with data columns.

    The fields of ``fl`` are grouped by the association identity (``Column.match_key``: time,
    ensemble, grid and experiment keys), so their parameter does not matter. Each group is the
    set of targets of one data column. The targets are not sorted and their levels are not
    checked: a group can hold any number of fields, in any order, with duplicates.

    When ``fl`` holds a single group (e.g. a single Field, or fields without any identity) it is
    used for every data column, without comparing its metadata. Otherwise each data column is
    paired with the group with the same association identity (a key that is None on either side
    is ignored; the parameter and the level type are not compared) and there must be exactly
    one; a group without any value (e.g. fields without time and ensemble, with ``column_keys``
    of time keys) is used only when no other group is compatible.

    Parameters
    ----------
    data_columns: list of Column
        The data columns, as returned by :func:`split_columns`.
    fl: FieldList | Field
        The target fields. A single Field is accepted and wrapped into a FieldList.
    name: str
        Name of ``fl``, used in the error messages.
    column_keys: list of str | None
        The same keys that were used to split the data. A key with no value in any of these
        fields is not an error, unlike for the data: the fields are matched without it.

    Returns
    -------
    list of FieldList
        For each data column, in the same order, the target fields of the column, in the order
        of ``fl``. The FieldList of a group is the same object for all the columns that use it.

    Raises
    ------
    ValueError
        If ``fl`` is not a Field or a FieldList, if it is empty, if ``column_keys`` contains a
        vertical key, or if a data column has no or more than one matching group of targets.
    """
    fl, keys, groups = _group_fields(fl, name, column_keys)

    picker = _Picker(keys, name, "target set", prefer_specific=True)
    cache: dict[int, FieldList] = {}
    out = []
    for col in data_columns:
        index = picker.pick(col)
        if index not in cache:
            cache[index] = fl[groups[index].indices]
        out.append(cache[index])
    return out
