# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from earthkit.data import (
    Field,  # type: ignore[import]
    FieldList,
)

from .. import array
from .._units import _PRESSURE_UNITS, _THETA_UNITS
from .multicolumn import collect, column_fieldlist, iter_columns
from .utils import _check_level_type, pressure_levels_from_metadata

__all__ = [
    "interpolate_sleve_to_coord_levels",
    "interpolate_sleve_to_theta_levels",
    "interpolate_to_pressure_levels",
]

# level type of the potential temperature (isentropic) levels in earthkit-data
THETA_LEVEL_TYPE = "potential_temperature"


def _numeric_targets(target: Any, name: str) -> np.ndarray:
    """Return the constant targets, a number or a non-empty 1D numeric array-like, as a 1D array."""
    arr = None
    if target is not None and not isinstance(target, (Field, FieldList)):
        try:
            arr = np.asarray(target)
        except ValueError:
            arr = None

    if arr is None or arr.ndim > 1 or arr.size == 0 or arr.dtype.kind not in "iuf":
        raise ValueError(
            f'Invalid input for "{name}". Must be a number or a non-empty 1D array-like of numeric values. '
            f"Got {type(target)}."
        )
    return np.atleast_1d(arr)


def _check_aux_pair(first_name: str, first: Any, second_name: str, second: Any) -> None:
    """Check that two auxiliary inputs are given together."""
    if (first is None) != (second is None):
        raise ValueError(f"Both {first_name} and {second_name} must be provided together.")


def interpolate_to_pressure_levels(
    data: FieldList | Field,
    p: FieldList | Field | None = None,
    target_p: float | list[float] | np.ndarray | None = None,
    target_p_units: Literal["Pa", "hPa"] = "Pa",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_min_level_data: float | FieldList | Field | None = None,
    aux_min_level_coord: float | FieldList | Field | None = None,
    aux_max_level_data: float | FieldList | Field | None = None,
    aux_max_level_coord: float | FieldList | Field | None = None,
    column_keys: list[str] | None = None,
) -> FieldList:
    r"""Interpolate a FieldList to pressure levels.

    *New in version 1.2.0*

    ``data`` can hold many horizontal columns (any mix of base times, steps, ensemble members,
    ...), each of them is computed separately. A column is the set of fields that differ only
    in their vertical level, one field for each level. By default two fields belong to the same
    column when all their non-vertical metadata is equal (see
    :func:`earthkit.meteo.vertical.fieldlist.vertical_integral_pressure`). ``column_keys``
    replaces this automatic identity.

    The computation is done by :func:`earthkit.meteo.vertical.array.interpolate_to_pressure_levels`
    for each column.

    Parameters
    ----------
    data: FieldList|Field
        Data to be interpolated. Each column must have a distinct set of levels and at least
        two fields.
    p: FieldList | Field | None
        Pressure (Pa) on the same levels as ``data``. It must have the same columns and
        levels as ``data``, but the level ordering can be different. When it holds a single
        column it is used for every column of ``data``, otherwise each column of ``data`` is
        paired with the column of ``p`` with the same time, ensemble, grid and experiment
        metadata. The pressure must be monotonic along the vertical axis when
        sorted by the level.
        When None (default) the pressure is taken from the levels of the fields of ``data``,
        which must be pressure levels, converted to Pa with their own vertical units.
    target_p: float | list of float | ndarray
        Target pressure values: a number or a 1D array-like. The values must be in the range
        [1, 120000] Pa (after the conversion from ``target_p_units``). The values are sorted in
        ascending order, so the output levels are always in ascending pressure order.
        It is used for every column.
    target_p_units: {"Pa", "hPa"}, default="Pa"
        Units of ``target_p``.
    interpolation: {"linear", "log", "nearest"}, default="linear"
        Interpolation mode. See
        :func:`earthkit.meteo.vertical.fieldlist.interpolate_monotonic` for the details.
    aux_min_level_data: float | FieldList | Field | None, optional
        Auxiliary data for interpolation to target levels below the minimum level
        of ``p`` and above `aux_min_level_coord`. Can be a number or a single Field
        (used for every column), or a FieldList with exactly one field for each column of
        ``data``, paired by the same time, ensemble, grid and experiment metadata. Must be
        provided together with ``aux_min_level_coord``.
    aux_min_level_coord: float | FieldList | Field | None, optional
        Pressure (Pa) of ``aux_min_level_data``, given in the same way. Must be
        provided together with ``aux_min_level_data``.
    aux_max_level_data: float | FieldList | Field | None, optional
        Auxiliary data for interpolation to target levels above the maximum level
        of ``p`` and below `aux_max_level_coord`, given as ``aux_min_level_data``. Must be
        provided together with ``aux_max_level_coord``.
    aux_max_level_coord: float | FieldList | Field | None, optional
        Pressure (Pa) of ``aux_max_level_data``, given in the same way. Must be
        provided together with ``aux_max_level_data``.
    column_keys: list of str | None
        Metadata keys (as in :py:meth:`earthkit.data.Field.get`, e.g. ``["time.step",
        "ensemble.member"]``) identifying a column. They replace the automatic identity both for ``data``
        and for the other inputs. Vertical keys are not allowed. When None (default) the automatic
        identity is used.

    Returns
    -------
    FieldList
        Data on the target pressure levels. When interpolation is not possible for a given
        target level, the corresponding output values are set to NaN. The columns are in the
        order they first appear in ``data``. For each column the fields are in ascending order
        of the target pressure. The metadata of the output fields are copied from the first
        (lowest level) field of the column and updated with the pressure level type and the
        target level (stored in hPa, as earthkit-data uses hPa for pressure levels).

    Raises
    ------
    ValueError
        If ``target_p`` is not a number or a 1D numeric array, if a target is out of the range
        [1, 120000] Pa, if ``target_p_units`` or ``interpolation`` is not supported, if only one
        of an aux data and coordinate pair is given, if ``p`` is None and the levels of ``data``
        are not pressure levels, if a column of ``data`` has duplicate levels or more than one
        level type, if a column of ``data`` has no, or more than one, matching column in ``p``
        or matching field in an aux input, if the levels of the columns do not match or if
        ``column_keys`` contains a vertical key.

    See Also
    --------
    earthkit.meteo.vertical.array.interpolate_to_pressure_levels
    earthkit.meteo.vertical.fieldlist.interpolate_monotonic

    """
    _check_aux_pair("aux_min_level_data", aux_min_level_data, "aux_min_level_coord", aux_min_level_coord)
    _check_aux_pair("aux_max_level_data", aux_max_level_data, "aux_max_level_coord", aux_max_level_coord)
    if p is not None and not isinstance(p, (Field, FieldList)):
        raise ValueError(f'"p" must be a Field, a FieldList or None. Found {type(p)}.')

    target = _numeric_targets(target_p, "target_p")

    aux = {
        "aux_min_level_data": aux_min_level_data,
        "aux_min_level_coord": aux_min_level_coord,
        "aux_max_level_data": aux_max_level_data,
        "aux_max_level_coord": aux_max_level_coord,
    }

    results = []
    for col in iter_columns(data, "data", column_keys, profiles={"p": p}, singles=aux):
        if p is not None:
            p_values = col.profiles["p"]
        else:
            if col.template.get("vertical.level_type") != "pressure" or np.any(np.isnan(col.levels)):
                raise ValueError("The levels of the data must be pressure levels when p is not given.")
            # the levels of the metadata, converted to Pa with the units of every field
            p_values = pressure_levels_from_metadata(col.fields)

        res = array.interpolate_to_pressure_levels(
            col.data,
            p_values,
            target,
            target_p_units=target_p_units,
            interpolation=interpolation,
            **{key: col.singles[key] for key in aux},
            vertical_dim=0,
        )
        levels = np.sort(target.astype(float)) * _PRESSURE_UNITS[target_p_units]
        results.append(column_fieldlist(res, col, vertical={"level_type": "pressure"}, levels=levels))

    return collect(results)


def _sleve(
    func: Any,
    data: FieldList | Field,
    profiles: dict[str, Any],
    target: np.ndarray,
    column_keys: list[str] | None,
    level_type: str,
    to_levels: Any,
    **kwargs: Any,
) -> FieldList:
    """Run an array SLEVE function ``func`` column by column.

    ``profiles`` are the partners of ``data`` (``h`` and the coordinate), passed to ``func`` in
    this order after the data. ``to_levels`` converts ``target`` into the levels of the output,
    it is called after the first computation (so that the array function validates its
    arguments first).
    """
    results = []
    for col in iter_columns(data, "data", column_keys, profiles=profiles):
        res = func(col.data, *(col.profiles[key] for key in profiles), target, **kwargs, vertical_dim=0)
        results.append(column_fieldlist(res, col, vertical={"level_type": level_type}, levels=to_levels(target)))
    return collect(results)


def interpolate_sleve_to_coord_levels(
    data: FieldList | Field,
    h: FieldList | Field,
    coord: FieldList | Field,
    target_coords: float | list[float] | np.ndarray,
    coord_type: str,
    folding_mode: Literal["low_fold", "high_fold", "undef_fold"] = "undef_fold",
    column_keys: list[str] | None = None,
) -> FieldList:
    r"""Interpolate a FieldList from SLEVE levels to the values of another field.

    *New in version 1.2.0*

    For each target value the layers (pairs of consecutive levels) whose ``coord`` values
    enclose the target are searched, independently of whether ``coord`` increases or
    decreases with the level. ``coord`` is not required to be monotonic, so
    the target can be found several times in a column (folding). The layer is then
    selected according to ``folding_mode`` and ``data`` is interpolated linearly in
    ``coord`` between its two levels.

    ``data`` can hold many horizontal columns (any mix of base times, steps, ensemble members,
    ...), each of them is computed separately. A column is the set of fields that differ only
    in their vertical level, one field for each level. By default two fields belong to the same
    column when all their non-vertical metadata is equal (see
    :func:`earthkit.meteo.vertical.fieldlist.vertical_integral_pressure`). ``column_keys``
    replaces this automatic identity.

    The computation is done by :func:`earthkit.meteo.vertical.array.interpolate_sleve_to_coord_levels`
    for each column.

    Parameters
    ----------
    data: FieldList|Field
        Data to be interpolated (e.g. on model levels). Each column must have a distinct set of
        levels and at least two fields.
    h: FieldList|Field
        Height (m) on the same levels as ``data``. Used to select the layer when the target
        is found more than once in a column. It must have the same columns and
        levels as ``data``, but the level ordering can be different. When it holds a single
        column it is used for every column of ``data``, otherwise each column of ``data`` is
        paired with the column of ``h`` with the same time, ensemble, grid and experiment
        metadata.
    coord: FieldList|Field
        The field the target values refer to, on the same levels as ``data`` and paired with
        its columns in the same way as ``h``.
    target_coords: float | list of float | ndarray
        Target coordinate values: a number or a 1D array-like. The order is kept in the output.
        It is used for every column.
    coord_type: str
        Type of the coordinate levels in ``coord`` and ``target_coords``, the level type of the
        output. The possible values are level types supported in a Field in earthkit.data.
        See: :py:class:`~earthkit.data.field.component.level_type.LevelType` for details. For
        the "pressure" type the targets must be in Pa and the output levels are stored in hPa.
    folding_mode: {"low_fold", "high_fold", "undef_fold"}, default="undef_fold"
        Handling of the target being found multiple times in a column. Possible values are:

        - "low_fold": use the layer with the lowest height ``h``
        - "high_fold": use the layer with the highest height ``h``
        - "undef_fold": the result is NaN where the target is found in more than one layer

    column_keys: list of str | None
        Metadata keys (as in :py:meth:`earthkit.data.Field.get`, e.g. ``["time.step",
        "ensemble.member"]``) identifying a column. They replace the automatic identity both for ``data``
        and for the other inputs. Vertical keys are not allowed. When None (default) the automatic
        identity is used.

    Returns
    -------
    FieldList
        ``data`` interpolated to the target values. The values are NaN where the target is not
        enclosed by any layer of the column, where the data or the coordinate is NaN in the
        selected layer and, for "undef_fold", where the target is found in more than one layer.
        The columns are in the order they first appear in ``data``. For each column the fields
        are in the order of ``target_coords``. The metadata of the output fields are copied from
        the first (lowest level) field of the column and updated with ``coord_type`` and the
        target value as the level.

    Raises
    ------
    ValueError
        If ``coord_type`` is not given or is not a level type supported in a Field in
        earthkit.data, if ``target_coords`` is not a number or a 1D numeric
        array, if ``folding_mode`` is not supported, if ``h`` or ``coord`` is not a Field or a
        FieldList, if a column of ``data`` has duplicate levels or more than one level type, if
        a column of ``data`` has no, or more than one, matching column in ``h`` or ``coord``, if
        the levels of the columns do not match or if ``column_keys`` contains a vertical key.

    See Also
    --------
    earthkit.meteo.vertical.array.interpolate_sleve_to_coord_levels

    """
    if coord_type is None:
        raise ValueError("No coordinate type specified. Please specify coord_type explicitly.")
    _check_level_type(coord_type, "coord_type")
    target = _numeric_targets(target_coords, "target_coords")
    for name, value in (("h", h), ("coord", coord)):
        if not isinstance(value, (Field, FieldList)):
            raise ValueError(f'"{name}" must be a Field or a FieldList. Found {type(value)}.')

    return _sleve(
        array.interpolate_sleve_to_coord_levels,
        data,
        {"h": h, "coord": coord},
        target,
        column_keys,
        coord_type,
        lambda t: t.astype(float),
        folding_mode=folding_mode,
    )


def interpolate_sleve_to_theta_levels(
    data: FieldList | Field,
    h: FieldList | Field,
    theta: FieldList | Field,
    target_theta: float | list[float] | np.ndarray,
    target_t_units: Literal["K", "cK"] = "K",
    folding_mode: Literal["low_fold", "high_fold", "undef_fold"] = "undef_fold",
    column_keys: list[str] | None = None,
) -> FieldList:
    r"""Interpolate a FieldList from SLEVE levels to potential temperature levels.

    *New in version 1.2.0*

    The computation is done by :func:`earthkit.meteo.vertical.array.interpolate_sleve_to_theta_levels`
    for each column. See :func:`interpolate_sleve_to_coord_levels` for the details of the
    algorithm and of the columns.

    Parameters
    ----------
    data: FieldList|Field
        Data to be interpolated (e.g. on model levels). Each column must have a distinct set of
        levels and at least two fields.
    h: FieldList|Field
        Height (m) on the same levels as ``data``, paired with the columns of ``data`` as in
        :func:`interpolate_sleve_to_coord_levels`.
    theta: FieldList|Field
        Potential temperature (K) on the same levels as ``data``, paired with the columns of
        ``data`` as ``h``.
    target_theta: float | list of float | ndarray
        Target potential temperature values: a number or a 1D array-like, in the range [1, 1000] K
        (after the conversion from ``target_t_units``). The order is kept in the output. It is
        used for every column.
    target_t_units: {"K", "cK"}, default="K"
        Units of ``target_theta``.
    folding_mode: {"low_fold", "high_fold", "undef_fold"}, default="undef_fold"
        Handling of the target being found multiple times in a column. See
        :func:`interpolate_sleve_to_coord_levels`.
    column_keys: list of str | None
        Metadata keys identifying a column. See :func:`interpolate_sleve_to_coord_levels`.

    Returns
    -------
    FieldList
        ``data`` interpolated to the target potential temperature values. The columns are in the
        order they first appear in ``data``. For each column the fields are in the order of
        ``target_theta``. The metadata of the output fields are copied from the first (lowest
        level) field of the column and updated with the level type "potential_temperature"
        (isentropic levels in earthkit-data) and the target value, in K, as the level.

    Raises
    ------
    ValueError
        If ``target_theta`` is not a number or a 1D numeric array, if a target is out of the range
        [1, 1000] K, if ``target_t_units`` or ``folding_mode`` is not supported, or in the cases
        listed for :func:`interpolate_sleve_to_coord_levels`.

    See Also
    --------
    earthkit.meteo.vertical.array.interpolate_sleve_to_theta_levels
    earthkit.meteo.vertical.fieldlist.interpolate_sleve_to_coord_levels

    """
    target = _numeric_targets(target_theta, "target_theta")
    for name, value in (("h", h), ("theta", theta)):
        if not isinstance(value, (Field, FieldList)):
            raise ValueError(f'"{name}" must be a Field or a FieldList. Found {type(value)}.')

    return _sleve(
        array.interpolate_sleve_to_theta_levels,
        data,
        {"h": h, "theta": theta},
        target,
        column_keys,
        THETA_LEVEL_TYPE,
        lambda t: t.astype(float) * _THETA_UNITS[target_t_units],
        target_t_units=target_t_units,
        folding_mode=folding_mode,
    )
