# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

r"""Driver for the FieldList vertical functions working column by column (private API).

A FieldList can hold several horizontal columns (dates, steps, ensemble members, ...). A vertical
function of the FieldList API works on one :class:`~earthkit.meteo.vertical.fieldlist.columns.Column`
at a time: :func:`iter_columns` splits the primary input into columns, pairs the other inputs with
each of them and yields the numpy arrays of each column. :func:`column_fieldlist` and
:func:`collect` build the output FieldList from the per-column results.

Typical use::

    results = []
    for col in iter_columns(t, "t", column_keys, profiles={"q": q}, singles={"sp": sp}):
        values = array_function(col.data, col.profiles["q"], col.singles["sp"], vertical_dim=0)
        results.append(column_fieldlist(values, col, vertical={"level_type": "hybrid"}))
    return collect(results)

All the inputs are split and matched when :func:`iter_columns` is called, so the errors are raised
before any computation is made.

Output order
------------
The columns are in order of first appearance in the primary input, and the fields of a column in
the order of the levels returned by the function for it. The metadata of the output fields is copied
from the template, the first (lowest level) field of the column.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from typing import Any, NamedTuple

import numpy as np
from earthkit.data import (
    Field,  # type: ignore[import]
    FieldList,
)
from numpy.typing import NDArray

from .columns import (
    Column,
    _as_fieldlist,
    _check_column_keys,
    _GridDigests,
    _match_key,
    _read_field,
    match_columns,
    match_fields,
    match_targets,
    split_columns,
)
from .utils import to_resulting_fieldlist

__all__ = ["ColumnInputs", "collect", "column_fieldlist", "iter_columns"]


class ColumnInputs(NamedTuple):
    r"""The inputs of a vertical function for one column.

    Attributes
    ----------
    index: int
        Position of the column in order of first appearance in the primary input.
    column: Column
        The column of the primary input.
    fields: FieldList
        The fields of the column, sorted by level in ascending order (``column.fields``).
    template: Field
        The first (lowest level) field of the column: the template of the output fields.
    levels: ndarray
        The vertical levels of the column in ascending order, as in the metadata
        (``"vertical.level"``), shape (nlev,). For a single-level primary input it has a single
        element, NaN when the level of the field is not a number.
    data: ndarray
        The values of the primary input, vertical axis first: shape (nlev, ...). For a
        single-level primary input there is no vertical axis: it is the values of the field.
    profiles: dict of str to ndarray or None
        The profile partners matched to the column, with the vertical axis first and the same
        levels as ``data``. None for a partner given as None.
    singles: dict of str to ndarray, number or None
        The values of the single-level partners (the shape of one field), a number as given or
        None.
    single_fields: dict of str to Field, number or None
        The same partners as ``singles`` but with the matched Field instead of its values, e.g. to
        read the hybrid level parameters from its metadata.
    targets: dict of str to FieldList, ndarray or None
        The targets of the column. A FieldList (or Field) target is the matched FieldList of
        target fields, in input order. Any other target is a constant, reused for every column, as
        a 1D numpy array. None for a target given as None.
    """

    index: int
    column: Column
    fields: Any
    template: Any
    levels: NDArray[Any]
    data: NDArray[Any]
    profiles: dict[str, NDArray[Any] | None]
    singles: dict[str, Any]
    single_fields: dict[str, Any]
    targets: dict[str, Any]


def _single_level_columns(fl: Any, name: str, column_keys: list[str] | None) -> list[Column]:
    """Return a column for each field of ``fl``, with no check on the levels."""
    fl = _as_fieldlist(fl, name)
    column_keys = _check_column_keys(column_keys)

    digests = _GridDigests()
    columns = []
    for field in fl:
        key, _, _ = _read_field(field, column_keys, digests)
        columns.append(Column(key, _match_key(key), FieldList.from_fields([field])))
    return columns


def _levels(fields: Any) -> NDArray[Any]:
    try:
        return np.asarray(fields.get("vertical.level"), dtype=float)
    except (TypeError, ValueError):
        return np.full(len(fields), np.nan)


class _Values:
    """Values of the fields, a field reused by consecutive columns is read once."""

    def __init__(self, items: list[Any]) -> None:
        self.items = items
        self._last: tuple[Any, Any] | None = None

    def get(self, i: int) -> Any:
        item = self.items[i]
        if not isinstance(item, Field):
            return item
        if self._last is None or self._last[0] is not item:
            self._last = (item, item.to_numpy(copy=False))
        return self._last[1]


def _match_targets(columns: list[Column], target: Any, name: str, column_keys: list[str] | None) -> list[Any]:
    if target is None:
        return [None] * len(columns)
    if isinstance(target, (Field, FieldList)):
        return match_targets(columns, target, name, column_keys)
    return [np.atleast_1d(np.asarray(target))] * len(columns)


def iter_columns(
    data: FieldList | Field,
    name: str = "data",
    column_keys: list[str] | None = None,
    *,
    profiles: Mapping[str, FieldList | Field | None] | None = None,
    singles: Mapping[str, FieldList | Field | float | None] | None = None,
    targets: Mapping[str, FieldList | Field | Any] | None = None,
    single_level: bool = False,
) -> Iterator[ColumnInputs]:
    r"""Split the primary input into columns and pair the other inputs with each of them.

    Everything is split and matched when the function is called, not when the iterator is
    consumed, so that the errors are raised before any computation. The values are read
    from the fields column by column.

    Parameters
    ----------
    data: FieldList | Field
        The primary input, e.g. the temperature or the data to interpolate. By default it is a
        profile: it is split into columns with
        :func:`~earthkit.meteo.vertical.fieldlist.columns.split_columns`.
    name: str
        Name of ``data``, used in the error messages.
    column_keys: list of str | None
        Metadata keys identifying a column, as in
        :func:`~earthkit.meteo.vertical.fieldlist.columns.split_columns`. They are also used to
        match the partners and the targets. When None (default) all the non-vertical metadata is
        used.
    profiles: dict of str to (FieldList | Field | None) | None
        The partners that are profiles (e.g. q, z, coords, h, alpha, delta), by name. The name
        is used in the error messages. Each one is paired with the columns of ``data`` by
        :func:`~earthkit.meteo.vertical.fieldlist.columns.match_columns` (without interfaces): it
        must be on the same levels as the column. None is kept as None.
    singles: dict of str to (FieldList | Field | number | None) | None
        The single-level partners (e.g. sp, zs, aux_*), by name. A FieldList or a Field is paired
        with the columns by :func:`~earthkit.meteo.vertical.fieldlist.columns.match_fields`: a
        single field (or a number) is used for every column. A number or None is kept as it is.
    targets: dict of str to (FieldList | Field | array-like | number | None) | None
        The targets, by name. A FieldList or a Field is paired with the columns by
        :func:`~earthkit.meteo.vertical.fieldlist.columns.match_targets`. Anything else (a number
        or an array) is a constant used for every column, returned as a 1D numpy array. None is
        kept as None.
    single_level: bool
        When True, ``data`` is not a profile but single-level fields (e.g. the surface pressure
        of :func:`pressure_on_hybrid_levels`): every field is a column of its own, whatever its
        level, and there is no check on the level. ``ColumnInputs.data`` then has no vertical
        axis.

    Returns
    -------
    Iterator of ColumnInputs
        One item for each column of ``data``, in order of first appearance in ``data``.

    Raises
    ------
    ValueError
        As the functions of :mod:`~earthkit.meteo.vertical.fieldlist.columns` do: if an input is
        not valid, if a column of ``data`` has duplicate levels or more than one level type, or if
        a partner or a target cannot be paired with a column, or its levels do not match.
    """
    if single_level:
        columns = _single_level_columns(data, name, column_keys)
    else:
        columns = split_columns(data, name, column_keys)

    matched_profiles = {}
    for key, fl in (profiles or {}).items():
        matched_profiles[key] = None if fl is None else match_columns(columns, fl, key, column_keys, interfaces=False)

    matched_singles = {key: _Values(match_fields(columns, fl, key, column_keys)) for key, fl in (singles or {}).items()}
    matched_targets = {key: _match_targets(columns, fl, key, column_keys) for key, fl in (targets or {}).items()}

    return _iter(columns, single_level, matched_profiles, matched_singles, matched_targets)


def _iter(
    columns: list[Column],
    single_level: bool,
    profiles: dict[str, list[NDArray[Any]] | None],
    singles: dict[str, _Values],
    targets: dict[str, list[Any]],
) -> Iterator[ColumnInputs]:
    for i, column in enumerate(columns):
        fields = column.fields
        values = fields.to_numpy(copy=False)
        yield ColumnInputs(
            index=i,
            column=column,
            fields=fields,
            template=fields[0],
            levels=_levels(fields),
            data=values[0] if single_level else values,
            profiles={k: None if v is None else v[i] for k, v in profiles.items()},
            singles={k: v.get(i) for k, v in singles.items()},
            single_fields={k: v.items[i] for k, v in singles.items()},
            targets={k: v[i] for k, v in targets.items()},
        )


def column_fieldlist(
    values: Any,
    column: ColumnInputs,
    vertical: dict[str, Any],
    levels: Any = None,
    metadata: dict[str, Any] | None = None,
    param_name: str = "",
) -> FieldList:
    r"""Build the output fields of one column.

    A thin wrapper of :func:`~earthkit.meteo.vertical.fieldlist.utils.to_resulting_fieldlist`
    with the template of the column.

    Parameters
    ----------
    values: array-like
        The result for the column with the vertical axis first: one array for each output level.
    column: ColumnInputs
        The inputs of the column, as yielded by :func:`iter_columns`. Its template is the template
        of the output fields.
    vertical: dict
        The vertical metadata of the output, with a "level_type" key. The level is set for
        each field from ``levels``.
    levels: array-like | None
        The levels of the output, one for each element of ``values``. For a pressure level type
        they are in Pa and written in hPa. When None (default) the levels of the column are used.
    metadata: dict | None
        Metadata set on every output field.
    param_name: str
        Name of the parameter of the output in ``PARAMS`` (the earthkit-utils parameter
        database), empty to keep the one of the template.

    Returns
    -------
    FieldList
        The output fields in the order of ``values``.
    """
    return to_resulting_fieldlist(
        values,
        template=column.template,
        levels=column.levels if levels is None else levels,
        vertical=vertical,
        metadata=metadata,
        param_name=param_name,
    )


def collect(results: list[FieldList]) -> FieldList:
    r"""Concatenate the FieldLists of the columns into one FieldList.

    Parameters
    ----------
    results: list of FieldList
        The output of each column, in the order of the columns.

    Returns
    -------
    FieldList
        The fields of ``results`` in the order of the list.
    """
    return FieldList.from_fields([f for r in results for f in r])
