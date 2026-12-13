# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

from __future__ import annotations

from typing import Literal

import numpy as np
from earthkit.data import Field, FieldList  # type: ignore[import]
from numpy.typing import ArrayLike

from earthkit.meteo import constants
from earthkit.meteo.utils.decorators import fieldlist_ufunc
from earthkit.meteo.utils.fieldlist import get_hybrid_level_parameters, hybrid_level_parameters_from_fieldlist

from .. import array
from ..array.vertical import _check_zs
from .columns import match_fields, split_columns
from .multicolumn import collect, column_fieldlist, iter_columns
from .utils import _check_level_type, pressure_levels_from_metadata

__all__ = [
    "geopotential_height_from_geopotential",
    "geopotential_from_geopotential_height",
    "geopotential_height_from_geometric_height",
    "geopotential_from_geometric_height",
    "geometric_height_from_geopotential_height",
    "geometric_height_from_geopotential",
    "pressure_on_hybrid_levels",
    "relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta",
    "relative_geopotential_thickness_on_hybrid_levels",
    "geopotential_on_hybrid_levels",
    "height_on_hybrid_levels",
    "interpolate_hybrid_to_pressure_levels",
    "interpolate_hybrid_to_height_levels",
    "interpolate_pressure_to_height_levels",
    "interpolate_monotonic",
    "extrapolate_temperature_to_pressure_levels_below_surface",
    "extrapolate_geopotential_to_pressure_levels_below_surface",
]


def _check_fields(*, optional: tuple[str, ...] = (), **inputs: object) -> None:
    """Check that the (required) inputs are a Field or a FieldList.

    The inputs named in ``optional`` may also be None: they are the surface geopotential (``zs``),
    which some combinations of ``h_type`` and ``h_reference`` do not use. The array implementation
    checks the same rule, with the same message, for every backend.
    """
    for name, value in inputs.items():
        if value is None and name in optional:
            continue
        if not isinstance(value, (Field, FieldList)):
            raise ValueError(f'"{name}" must be a Field or a FieldList. Found {type(value)}.')


def _hybrid_levels(column) -> list:
    """Return the hybrid levels of a column as in the metadata, in ascending order."""
    return list(column.fields.get("vertical.level"))


class _HybridABs:
    """The A and B coefficients of each column of a hybrid FieldList function (private API).

    The coefficients are inferred from the metadata of the inputs, for every column, before
    the computation loop: the errors of the inference (e.g. "A and B parameters could not be
    inferred") are then raised before any column is computed, as the other errors of
    :func:`~earthkit.meteo.vertical.fieldlist.multicolumn.iter_columns`. Inferring them does not
    read any field value.

    Parameters
    ----------
    sp_fields: list
        One item per column, in the order of the columns: the surface pressure Field of the
        column, the same Field for every column using it. Ignored when ``A`` or ``B`` is given.
    A, B:
        The ``A`` and ``B`` arguments of the function. When at least one is given, no inference
        is made: they are checked (by the same call as before, raising when only one of them is
        given) and used for every column.
    col_fields: list of FieldList | None
        One item per column: the fields of the column, used as a fallback when the metadata of
        the surface pressure field does not hold the coefficients. None to use no fallback.
    """

    def __init__(self, sp_fields, A, B, col_fields=None) -> None:
        self._shared: tuple | None = None
        self._per_column: list | None = None

        if A is not None or B is not None:
            # no inference: check the arguments and use them for every column
            self._shared = get_hybrid_level_parameters(A=A, B=B)
            return

        self._per_column = []
        by_sp: dict[int, tuple] = {}
        by_pair: dict[tuple, tuple] = {}
        for i, sp_field in enumerate(sp_fields):
            AB = by_sp.get(id(sp_field))
            if AB is not None:
                # the coefficients of a shared surface pressure field are parsed once
                self._per_column.append(AB)
                continue
            fields = None if col_fields is None else col_fields[i]
            A_, B_ = hybrid_level_parameters_from_fieldlist(sp_field)
            if A_ is not None:
                # the coefficients come from the metadata of the surface pressure field alone:
                # they are the same for every column using that field. The same checks as in
                # get_hybrid_level_parameters (e.g. equal lengths of A and B) are made on them,
                # without re-parsing any metadata: with A and B both given its call reads no
                # field. A malformed coefficient metadata (e.g. NV=5 with 5 pv values) is then
                # rejected here, before any computation.
                AB = get_hybrid_level_parameters(A=A_, B=B_)
                by_sp[id(sp_field)] = AB
            else:
                # they are inferred from the metadata of the surface pressure field and, in
                # fallback, of the fields of the column, exactly as in the computation loop
                key = (id(sp_field), id(fields))
                AB = by_pair.get(key)
                if AB is None:
                    args = (sp_field,) if fields is None else (sp_field, fields)
                    AB = get_hybrid_level_parameters(*args)
                    by_pair[key] = AB
            self._per_column.append(AB)

    def __getitem__(self, index: int) -> tuple:
        """The (A, B) coefficients of the column at ``index``."""
        if self._per_column is None:
            return self._shared
        return self._per_column[index]


def _hybrid_ABs_columns(primary, name: str, column_keys, sp, A, B) -> _HybridABs:
    """The A and B of every column of the profile ``primary``, before the computation loop.

    The inference needs the surface pressure field matched to each column: ``primary`` is split
    into columns and paired with ``sp``, with metadata only (:func:`iter_columns` has already
    checked them when it was called, before this function). Nothing is split when ``A`` and
    ``B`` are given: the coefficients are then the same for every column.
    """
    if A is not None or B is not None:
        return _HybridABs([], A, B)
    columns = split_columns(primary, name, column_keys)
    sp_fields = match_fields(columns, sp, "sp", column_keys)
    return _HybridABs(sp_fields, A, B, [c.fields for c in columns])


def _check_aux_pair(first_name: str, first, second_name: str, second) -> None:
    """Check that two auxiliary inputs are given together."""
    if first is not None or second is not None:
        if first is None or second is None:
            raise ValueError(f"Both {first_name} and {second_name} must be provided together.")


# the output types of pressure_on_hybrid_levels; "level", the extra output of the array version,
# is not one: it only holds the levels of the other outputs
_OUTPUT_TYPES = ("full", "half", "delta", "alpha")

# the message of every invalid "output": what is accepted and what was given
_OUTPUT_ERROR = (
    'Invalid "output": {given}. Must be one of "full", "half", "delta" or "alpha", or a non-empty '
    "list/tuple of distinct ones, in the order the outputs are returned."
)


def _check_output(output) -> list:
    """Check the ``output`` argument of :func:`pressure_on_hybrid_levels`, before any computation.

    Returns the requested output types as a list. An empty value, a duplicated or unknown name
    and any value that is not a string or an iterable of strings are all rejected with the same
    message. The "level" type of the array version keeps its own message: the FieldList version
    does not return it as an output.
    """
    if isinstance(output, str):
        names = [output]
    else:
        try:
            names = list(output)
        except TypeError:
            raise ValueError(_OUTPUT_ERROR.format(given=repr(output))) from None

    if "level" in names:
        raise ValueError("Output type 'level' is not supported for the fieldlist version of pressure_on_hybrid_levels.")

    allowed = set(_OUTPUT_TYPES)
    if names and all(isinstance(n, str) for n in names) and len(set(names)) == len(names) and set(names) <= allowed:
        return names
    raise ValueError(_OUTPUT_ERROR.format(given=repr(output)))


def _check_target(target, name: str):
    """Check a target: a Field, a FieldList or a non-empty 1D numeric array-like (or a number).

    Returns the target; an array-like is returned as a numpy array.
    """
    if isinstance(target, (Field, FieldList)):
        return target

    arr = None
    if target is not None:
        try:
            arr = np.asarray(target)
        except ValueError:
            arr = None

    if arr is None or arr.ndim > 1 or arr.size == 0 or arr.dtype.kind not in "iuf":
        raise ValueError(
            f'Invalid input for "{name}". Must be a Field, a FieldList or a non-empty 1D array-like of '
            f"numeric values. Got {type(target)}."
        )
    return arr


class _TargetValues:
    """Values and levels of the targets of a column, a target reused by consecutive columns is read once."""

    def __init__(self) -> None:
        self._last = None

    def get(self, target):
        """Return the target values, with the target axis first, and the output levels.

        For a FieldList (or Field) the output levels are the first values of the target fields (and
        not their level metadata), for any other target its values.
        """
        if self._last is None or self._last[0] is not target:
            if isinstance(target, FieldList):
                values = target.to_numpy(copy=False)
                levels = values.reshape(len(target), -1)[:, 0]
            else:
                values, levels = target, target
            self._last = (target, values, levels)
        return self._last[1], self._last[2]


def geopotential_height_from_geopotential(
    z: FieldList | Field,
) -> FieldList | Field:
    r"""Compute geopotential height from geopotential.

    Parameters
    ----------
    z: FieldList|Field
        Geopotential (m^2/s^2).

    Returns
    -------
    FieldList|Field
        Geopotential height (m). The result has the same type as the input
        (FieldList or Field).

    Notes
    -----
    The computation is based on the following definition:

    .. math::

        gh = \frac{z}{g}

    where :math:`g` is the gravitational acceleration on the surface of
    the Earth (see :py:attr:`earthkit.meteo.constants.g`).
    """
    fieldlist_ufunc_kwargs = {"default_parameter": "geopotential_height"}

    return fieldlist_ufunc(
        array.geopotential_height_from_geopotential, z, fieldlist_ufunc_kwargs=fieldlist_ufunc_kwargs
    )


def geopotential_from_geopotential_height(
    gh: FieldList | Field,
) -> FieldList | Field:
    r"""Compute geopotential from geopotential height.

    Parameters
    ----------
    gh: FieldList|Field
        Geopotential height (m).

    Returns
    -------
    FieldList|Field
        Geopotential (m^2/s^2). The result has the same type as the input
        (FieldList or Field).

    Notes
    -----
    The computation is based on the following definition:

    .. math::

        z = gh \cdot g

    where :math:`g` is the gravitational acceleration on the surface of
    the Earth (see :py:attr:`earthkit.meteo.constants.g`).
    """
    fieldlist_ufunc_kwargs = {"default_parameter": "geopotential"}

    return fieldlist_ufunc(
        array.geopotential_from_geopotential_height, gh, fieldlist_ufunc_kwargs=fieldlist_ufunc_kwargs
    )


def geopotential_height_from_geometric_height(
    h: FieldList | Field,
    R_earth: float = constants.R_earth,
) -> FieldList | Field:
    r"""Compute geopotential height from geometric height.

    Parameters
    ----------
    h: FieldList|Field
        Geometric height with respect to the sea level (m).
    R_earth: float, optional
        Average radius of the Earth (m).

    Returns
    -------
    FieldList|Field
        Geopotential height (m). The result has the same type as the input
        (FieldList or Field).

    Notes
    -----
    The computation is based on the following formula:

    .. math::

        gh = \frac{h \cdot R_{earth}}{R_{earth} + h}

    where :math:`R_{earth}` is the average radius of the Earth
    (see :py:attr:`earthkit.meteo.constants.R_earth`).
    """
    fieldlist_ufunc_kwargs = {"default_parameter": "geopotential_height"}

    return fieldlist_ufunc(
        array.geopotential_height_from_geometric_height,
        h,
        R_earth=R_earth,
        fieldlist_ufunc_kwargs=fieldlist_ufunc_kwargs,
    )


def geopotential_from_geometric_height(
    h: FieldList | Field,
    R_earth: float = constants.R_earth,
) -> FieldList | Field:
    r"""Compute geopotential from geometric height.

    Parameters
    ----------
    h: FieldList|Field
        Geometric height with respect to the sea level (m).
    R_earth: float, optional
        Average radius of the Earth (m).

    Returns
    -------
    FieldList|Field
        Geopotential (m^2/s^2). The result has the same type as the input
        (FieldList or Field).

    Notes
    -----
    The computation is based on the following formula:

    .. math::

        z = \frac{h \cdot g \cdot R_{earth}}{R_{earth} + h}

    where

        * :math:`R_{earth}` is the average radius of the Earth
          (see :py:attr:`earthkit.meteo.constants.R_earth`)
        * :math:`g` is the gravitational acceleration on the surface of
          the Earth (see :py:attr:`earthkit.meteo.constants.g`)
    """
    fieldlist_ufunc_kwargs = {"default_parameter": "geopotential"}

    return fieldlist_ufunc(
        array.geopotential_from_geometric_height,
        h,
        R_earth=R_earth,
        fieldlist_ufunc_kwargs=fieldlist_ufunc_kwargs,
    )


def geometric_height_from_geopotential_height(
    gh: FieldList | Field,
    R_earth: float = constants.R_earth,
) -> FieldList | Field:
    r"""Compute geometric height from geopotential height.

    Parameters
    ----------
    gh: FieldList|Field
        Geopotential height (m).
    R_earth: float, optional
        Average radius of the Earth (m).

    Returns
    -------
    FieldList|Field
        Geometric height (m). The result has the same type as the input
        (FieldList or Field).

    Notes
    -----
    The computation is based on the following formula:

    .. math::

        h = \frac{R_{earth} \cdot gh}{R_{earth} - gh}

    where :math:`R_{earth}` is the average radius of the Earth
    (see :py:attr:`earthkit.meteo.constants.R_earth`).
    """
    fieldlist_ufunc_kwargs = {"default_parameter": "geometric_height_above_sea"}

    return fieldlist_ufunc(
        array.geometric_height_from_geopotential_height,
        gh,
        R_earth=R_earth,
        fieldlist_ufunc_kwargs=fieldlist_ufunc_kwargs,
    )


def geometric_height_from_geopotential(
    z: FieldList | Field,
    R_earth: float = constants.R_earth,
) -> FieldList | Field:
    r"""Compute geometric height from geopotential.

    Parameters
    ----------
    z: FieldList|Field
        Geopotential (m^2/s^2).
    R_earth: float, optional
        Average radius of the Earth (m).

    Returns
    -------
    FieldList|Field
        Geometric height (m). The result has the same type as the input
        (FieldList or Field).

    Notes
    -----
    The computation is based on the following formula:

    .. math::

        h = \frac{R_{earth} \cdot \frac{z}{g}}{R_{earth} - \frac{z}{g}}

    where

        * :math:`R_{earth}` is the average radius of the Earth
          (see :py:attr:`earthkit.meteo.constants.R_earth`)
        * :math:`g` is the gravitational acceleration on the surface of
          the Earth (see :py:attr:`earthkit.meteo.constants.g`)
    """
    fieldlist_ufunc_kwargs = {"default_parameter": "geometric_height_above_sea"}

    return fieldlist_ufunc(
        array.geometric_height_from_geopotential,
        z,
        R_earth=R_earth,
        fieldlist_ufunc_kwargs=fieldlist_ufunc_kwargs,
    )


def pressure_on_hybrid_levels(
    sp: FieldList | Field,
    A: ArrayLike | None = None,
    B: ArrayLike | None = None,
    levels: ArrayLike | None = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    output: Literal["full", "half", "delta", "alpha"] | list | tuple = "full",
    column_keys: list[str] | None = None,
) -> FieldList | tuple[FieldList, ...]:
    r"""Compute pressure and related parameters on hybrid (IFS model) levels.

    ``sp`` can hold many surface pressure fields (any mix of base times, steps, ensemble
    members, ...). The computation is done separately for each of them, i.e. for each
    horizontal column.

    Parameters
    ----------
    sp: FieldList|Field
        Surface pressure (Pa). Can be a single Field or a FieldList with any number of fields.
        Each field defines a horizontal column and gives a result with the levels requested.
    A: ArrayLike | None, optional
        A-coefficients defining the hybrid levels. Must contain all the
        half-levels in ascending order with respect to the model level number
        (from the top of the atmosphere toward the surface). When None (default), the A
        and B coefficients will be inferred from the metadata of each field in ``sp``. When
        given, they are used for all the fields.
    B: ArrayLike | None, optional
        B-coefficients defining the hybrid levels. Must contain all the
        half-levels in ascending order with respect to the model level number.
        (from the top of the atmosphere toward the surface).
        Must have the same size as ``A``. When None (default), the A and B coefficients
        will be inferred from the metadata of each field in ``sp``.
    levels: ArrayLike | None, optional
        Hybrid full-levels to return. Level numbering starts at 1 at the top
        of the atmosphere and increases towards the surface.  If None (default), all the levels are
        returned in the order defined by the A and B coefficients (i.e. ascending order
        with respect to the model level number). If only half-levels are requested in ``output``
        the ``levels`` are interpreted as half-level numbers (so 0 is a valid half-level
        number corresponding to the top of the atmosphere).
    alpha_top: {"ifs", "arpege"}, default="ifs"
        Option to initialise the alpha parameter on the top of the model
        atmosphere. See :func:`earthkit.meteo.vertical.array.pressure_on_hybrid_levels`
        for details.
    output : {"full", "half", "delta", "alpha"} | list | tuple, default="full"
        Specify which outputs to return. Possible values are "full", "half", "delta" and "alpha".
        Can be a single string or a non-empty list/tuple of distinct strings. Default is "full".
        The outputs are:

        - "full": pressure (Pa) on full-levels
        - "half": pressure (Pa) on half-levels. When ``levels`` is None, returns all the
          half-levels. When ``levels`` is not None, only returns the half-levels below
          the requested full-levels.
        - "delta": logarithm of pressure difference between two adjacent half-levels. Uses
          the same indexing as the full-levels.
        - "alpha": alpha parameter defined for layers (i.e. for full-levels). Uses the same
          indexing as the full-levels. Used for the calculation of the relative geopotential
          thickness on full-levels. See
          :func:`relative_geopotential_thickness_on_hybrid_levels` for details..

    column_keys: list of str | None
        Metadata keys (as in :py:meth:`earthkit.data.Field.get`) as in the other functions of the
        FieldList API. Every field in ``sp`` is a horizontal column on its own, whatever its
        metadata, so the keys do not change the result; vertical keys are not allowed.

    Returns
    -------
    FieldList|tuple[FieldList, ...]
        Pressure and/or related parameters on hybrid levels. When a single
        output type is requested, a single FieldList is returned. When
        multiple output types are requested, a tuple of FieldLists is
        returned, one for each requested output type, in the same order
        as specified in the input. Each FieldList has the fields of the first
        ``sp`` field first (in the order of the levels), then those of the second,
        and so on. The metadata is copied from the corresponding ``sp`` field.

    Raises
    ------
    ValueError
        If ``sp`` is not a Field or a non-empty FieldList, if A and B are not given and cannot
        be inferred from the metadata of an ``sp`` field, if ``output`` is empty or contains
        duplicated or unknown names or is not a string or a list/tuple of strings or if
        ``column_keys`` contains a vertical key.

    See Also
    --------
    earthkit.meteo.vertical.array.pressure_on_hybrid_levels

    Notes
    -----
    The hybrid model levels divide the atmosphere into :math:`NLEV` layers. These layers are defined
    by the pressures at the interfaces between them for :math:`0 \leq k \leq NLEV`, which are
    the half-levels :math:`p_{k+1/2}` (indices increase from the top of the atmosphere towards
    the surface). The half-levels are defined by the ``A`` and ``B`` coefficients in such a way
    that at the top of the atmosphere the first half-level pressure :math:`p_{0+1/2}` is a constant,
    while at the surface :math:`p_{NLEV+1/2}` is the surface pressure.

    The full-level pressure :math:`p_{k}` associated with each model
    level is defined as the middle of the layer for :math:`1 \leq k \leq NLEV`.

    The level definitions can be written as:

    .. math::

        p_{k+1/2} = A_{k+1/2} + p_{s}  B_{k+1/2}  \quad k=0, 1, ..., NLEV

        p_{k} = \frac{1}{2}  (p_{k-1/2} + p_{k+1/2})  \quad k=1, 2, ..., NLEV

    where

        - :math:`p_{s}` is the surface pressure
        - :math:`p_{k+1/2}` is the pressure at the half-levelss
        - :math:`p_{k}` is the pressure at the full-levels
        - :math:`A_{k+1/2}` and :math:`B_{k+1/2}` are the A- and B-coefficients defining
          the model levels.

    For more details see [IFS-CY49R1-Dynamics]_ Chapter 2, Section 2.2.1.

    Examples
    --------
    - :ref:`/tutorials/vertical/hybrid_levels_fieldlist.ipynb`

    """
    _check_fields(sp=sp)
    output = _check_output(output)
    output.append("level")
    output = tuple(output)

    params = {
        "full": "pressure_full_level",
        "half": "pressure_half_level",
        "delta": "hybrid_delta",
        "alpha": "hybrid_alpha",
    }

    res_keys = output[:-1]  # all output types except "level"
    results: list[list[FieldList]] = [[] for _ in res_keys]

    # each sp field is a column on its own: A and B are inferred for all of them, from their
    # metadata only, before any column is computed
    sp_fields = [sp] if isinstance(sp, Field) else list(sp)
    it = iter_columns(sp, "sp", column_keys, single_level=True)
    ABs = _HybridABs(sp_fields, A, B)
    for col in it:
        col_A, col_B = ABs[col.index]
        res_values = array.pressure_on_hybrid_levels(
            col.data,
            col_A,
            col_B,
            levels=levels,
            alpha_top=alpha_top,
            output=output,
        )

        # invariant of the array backend: the values of every requested output and the levels
        if len(res_values) < 2:
            raise ValueError(
                "The pressure computation on hybrid levels must return one array for each requested output "
                f"and the levels: got {len(res_values)} item(s) for the outputs {output[:-1]}."
            )

        res_levels = res_values[-1]
        res_values = res_values[:-1]

        for i, key in enumerate(res_keys):
            fl_levels = res_levels["half"] if key == "half" else res_levels["full"]
            results[i].append(
                column_fieldlist(
                    res_values[i],
                    col,
                    vertical={"level_type": "hybrid"},
                    levels=fl_levels,
                    param_name=params[key],
                )
            )

    if len(results) == 1:
        return collect(results[0])
    else:
        return tuple(collect(r) for r in results)


def relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta(
    t: FieldList | Field,
    q: FieldList | Field,
    alpha: FieldList | Field,
    delta: FieldList | Field,
    column_keys: list[str] | None = None,
) -> FieldList:
    r"""Compute the geopotential thickness between the surface and hybrid full-levels from alpha and delta.

    ``t`` can hold many horizontal columns (any mix of base times, steps, ensemble members,
    ...), each of them is computed separately. A column is the set of fields that differ only
    in their vertical level, one field for each level. By default two fields belong to the same
    column when all their non-vertical metadata is equal (see
    :func:`earthkit.meteo.vertical.fieldlist.vertical_integral_pressure`). ``column_keys``
    replaces this automatic identity.

    Parameters
    ----------
    t: FieldList|Field
        Temperature on hybrid full-levels (K). Each column must have a distinct
        set of levels in arbitrary order. Not
        all the levels must be present, but a contiguous level range including the bottom-most
        level must be used. E.g. if the vertical coordinate system has 137 model levels using
        only a subset of levels between e.g. 137-96 is allowed.
    q: FieldList|Field
        Specific humidity on hybrid full-levels (kg/kg). Must have the same
        columns and levels as ``t``, the level ordering can be different. When it holds a single
        column it is used for every column of ``t``, otherwise each column of ``t`` is paired with
        the column of ``q`` with the same time, ensemble, grid and experiment metadata.
    alpha: FieldList|Field
        Alpha parameter computed using
        :func:`pressure_on_hybrid_levels`. Must have the same columns and
        levels as ``t``, the level ordering can be different. Paired with the columns of ``t``
        like ``q``.
    delta: FieldList|Field
        Delta parameter computed using
        :func:`pressure_on_hybrid_levels`. Must have the same columns and
        levels as ``t``, the level ordering can be different. Paired with the columns of ``t``
        like ``q``.
    column_keys: list of str | None
        Metadata keys (as in :py:meth:`earthkit.data.Field.get`, e.g. ``["time.step",
        "ensemble.member"]``) identifying a column. They replace the automatic identity both for ``t``
        and for the other inputs. Vertical keys are not allowed. When None (default) the automatic
        identity is used.

    Returns
    -------
    FieldList
        Geopotential thickness (m^2/s^2) between the surface and hybrids
        full-levels. The columns are in the order they first appear in ``t``. The fields of each
        column are sorted by their hybrid level number in ascending order and their metadata is
        copied from the first (lowest level) field of the column.

    Raises
    ------
    ValueError
        If an input is not a Field or a non-empty FieldList, if a column of ``t`` has duplicate levels or more
        than one level type, if a column of ``t`` has no, or more than one, matching column in
        another input, if the levels of the columns do not match or if ``column_keys`` contains
        a vertical key.

    See Also
    --------
    pressure_on_hybrid_levels
    earthkit.meteo.vertical.array.relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta

    Examples
    --------
    - :ref:`/tutorials/vertical/hybrid_levels_fieldlist.ipynb`

    """
    _check_fields(q=q, alpha=alpha, delta=delta)

    results = []
    for col in iter_columns(t, "t", column_keys, profiles={"q": q, "alpha": alpha, "delta": delta}):
        res = array.relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta(
            t=col.data,
            q=col.profiles["q"],
            alpha=col.profiles["alpha"],
            delta=col.profiles["delta"],
            vertical_dim=0,
        )
        results.append(
            column_fieldlist(
                res,
                col,
                vertical={"level_type": "hybrid"},
                levels=_hybrid_levels(col),
                param_name="relative_geopotential_thickness",
            )
        )

    return collect(results)


def relative_geopotential_thickness_on_hybrid_levels(
    t: FieldList | Field,
    q: FieldList | Field,
    sp: FieldList | Field,
    A: ArrayLike | None = None,
    B: ArrayLike | None = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    column_keys: list[str] | None = None,
) -> FieldList:
    r"""Compute the geopotential thickness between the surface and hybrid full-levels.

    ``t`` can hold many horizontal columns (any mix of base times, steps, ensemble members,
    ...), each of them is computed separately. A column is the set of fields that differ only
    in their vertical level, one field for each level. By default two fields belong to the same
    column when all their non-vertical metadata is equal (see
    :func:`earthkit.meteo.vertical.fieldlist.vertical_integral_pressure`). ``column_keys``
    replaces this automatic identity.

    Parameters
    ----------
    t: FieldList|Field
        Temperature on hybrid full-levels (K). Each column must have a
        distinct set of levels in arbitrary order. Not
        all the levels must be present, but a contiguous level range including the bottom-most
        level must be used. E.g. if the vertical coordinate system has 137 model levels using
        only a subset of levels between e.g. 137-96 is allowed.
    q: FieldList|Field
        Specific humidity on hybrid full-levels (kg/kg). Must have the same
        columns and levels as ``t``, the level ordering can be different. When it holds a single
        column it is used for every column of ``t``, otherwise each column of ``t`` is paired with
        the column of ``q`` with the same time, ensemble, grid and experiment metadata.
    sp: FieldList|Field
        Surface pressure (Pa). Can be a single Field or a FieldList. A single field is used for
        every column of ``t``. Otherwise it must have exactly one field for each column of ``t``,
        paired by the same time, ensemble, grid and experiment metadata.
    A: ArrayLike|None, optional
        A-coefficients defining the hybrid levels. Must contain all the
        half-levels in ascending order with respect to the model level number. If None,
        the A and B coefficients will be inferred for each column from the metadata of its
        surface pressure field ``sp`` and its temperature fields ``t`` (tried in this order).
        When given they are used for all the columns.
    B: ArrayLike|None, optional
        B-coefficients defining the hybrid levels. Must contain all the
        half-levels in ascending order with respect to the model level number.
        Must be defined when ``A`` is provided and have the same size as ``A``.
        If None, the A and B coefficients will be inferred as for ``A``.
    alpha_top: {"ifs", "arpege"}, default="ifs"
        Option to initialise the alpha parameter on the top of the model
        atmosphere. See :func:`earthkit.meteo.vertical.array.pressure_on_hybrid_levels`
        for details.
    column_keys: list of str | None
        Metadata keys (as in :py:meth:`earthkit.data.Field.get`, e.g. ``["time.step",
        "ensemble.member"]``) identifying a column. They replace the automatic identity both for ``t``
        and for the other inputs. Vertical keys are not allowed. When None (default) the automatic
        identity is used.

    Returns
    -------
    FieldList
        Geopotential thickness (m^2/s^2) between the surface and hybrid
        full-levels. The columns are in the order they first appear in ``t``. The fields of each
        column are sorted by
        their hybrid level number in ascending order (from the top of the atmosphere
        towards the surface) and their metadata is copied from the first (lowest level) field
        of the column.

    Raises
    ------
    ValueError
        If an input is not valid (``sp`` must be a Field or a FieldList), if a column of ``t`` has
        duplicate levels or more than one level type, if a column of ``t`` has no, or more than
        one, matching column in ``q`` or matching field in ``sp``, if the levels of the columns
        do not match, if A and B cannot be determined or if ``column_keys`` contains a vertical key.

    See Also
    --------
    pressure_on_hybrid_levels
    relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta
    earthkit.meteo.vertical.array.relative_geopotential_thickness_on_hybrid_levels

    Notes
    -----
    ``alpha`` and ``delta`` can be calculated using :func:`pressure_on_hybrid_levels`.

    The computations are described in [IFS-CY49R1-Dynamics]_ Chapter 2, Section 2.2.1.

    Examples
    --------
    - :ref:`/tutorials/vertical/hybrid_levels_fieldlist.ipynb`

    """
    _check_fields(q=q, sp=sp)

    it = iter_columns(t, "t", column_keys, profiles={"q": q}, singles={"sp": sp})
    # A and B are inferred for every column, from their metadata only, before any is computed
    ABs = _hybrid_ABs_columns(t, "t", column_keys, sp, A, B)
    results = []
    for col in it:
        col_A, col_B = ABs[col.index]
        res = array.relative_geopotential_thickness_on_hybrid_levels(
            t=col.data,
            q=col.profiles["q"],
            sp=col.singles["sp"],
            A=col_A,
            B=col_B,
            alpha_top=alpha_top,
            vertical_dim=0,
        )
        results.append(
            column_fieldlist(
                res,
                col,
                vertical={"level_type": "hybrid"},
                levels=_hybrid_levels(col),
                param_name="relative_geopotential_thickness",
            )
        )

    return collect(results)


def geopotential_on_hybrid_levels(
    t: FieldList | Field,
    q: FieldList | Field,
    zs: FieldList | Field,
    sp: FieldList | Field,
    A: ArrayLike | None = None,
    B: ArrayLike | None = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    column_keys: list[str] | None = None,
) -> FieldList:
    r"""Compute geopotential on hybrid (IFS model) full-levels.

    ``t`` can hold many horizontal columns (any mix of base times, steps, ensemble members,
    ...), each of them is computed separately. A column is the set of fields that differ only
    in their vertical level, one field for each level. By default two fields belong to the same
    column when all their non-vertical metadata is equal (see
    :func:`earthkit.meteo.vertical.fieldlist.vertical_integral_pressure`). ``column_keys``
    replaces this automatic identity.

    Parameters
    ----------
    t: FieldList|Field
        Temperature on hybrid full-levels (K). Each column must have a
        distinct set of hybrid full-levels in arbitrary order. Not
        all the levels must be present, but a contiguous level range including the bottom-most
        level must be used. E.g. if the vertical coordinate system has 137 model levels using
        only a subset of levels between e.g. 137-96 is allowed.
    q: FieldList|Field
        Specific humidity on hybrid full-levels (kg/kg). Must have the same
        columns and levels as ``t``, the level ordering can be different. When it holds a single
        column it is used for every column of ``t``, otherwise each column of ``t`` is paired with
        the column of ``q`` with the same time, ensemble, grid and experiment metadata.
    zs: FieldList|Field
        Surface geopotential (m^2/s^2). Can be a single Field or a FieldList. A single field is
        used for every column of ``t``. Otherwise it must have exactly one field for each column
        of ``t``, paired by the same time, ensemble, grid and experiment metadata.
    sp: FieldList|Field
        Surface pressure (Pa). Can be a single Field or a FieldList. Paired with the columns of
        ``t`` like ``zs``.
    A: ArrayLike|None, optional
        A-coefficients defining the hybrid levels. Must contain all the
        half-levels in ascending order with respect to the model level number.
        When None, the A and B coefficients will be inferred for each column from the metadata of
        its surface pressure field ``sp`` and its temperature fields ``t`` (tried in this order).
        When given they are used for all the columns.
    B: ArrayLike| None, optional
        B-coefficients defining the hybrid levels. Must contain all the
        half-levels in ascending order with respect to the model level number.
        Must be defined when ``A`` is provided and have the same size as ``A``.
        When None, the A and B coefficients will be inferred as for ``A``.
    alpha_top: {"ifs", "arpege"}, default="ifs"
        Option to initialise the alpha parameter on the top of the model
        atmosphere. See :func:`earthkit.meteo.vertical.array.pressure_on_hybrid_levels`
        for details.
    column_keys: list of str | None
        Metadata keys (as in :py:meth:`earthkit.data.Field.get`, e.g. ``["time.step",
        "ensemble.member"]``) identifying a column. They replace the automatic identity both for ``t``
        and for the other inputs. Vertical keys are not allowed. When None (default) the automatic
        identity is used.

    Returns
    -------
    FieldList
        Geopotential (m^2/s^2) on hybrid full-levels. The columns are in the order they first
        appear in ``t``. The fields of each column are sorted by
        their hybrid level number in ascending order (from the top of the atmosphere
        towards the surface) and their metadata is copied from the first (lowest level) field
        of the column.

    Raises
    ------
    ValueError
        If an input is not valid (``zs`` and ``sp`` must be a Field or a FieldList), if a column
        of ``t`` has duplicate levels or more than one level type, if a column of ``t`` has no, or
        more than one, matching column in ``q`` or matching field in ``zs`` or ``sp``, if the
        levels of the columns do not match, if A and B cannot be determined or if ``column_keys``
        contains a vertical key.

    See Also
    --------
    pressure_on_hybrid_levels
    relative_geopotential_thickness_on_hybrid_levels
    earthkit.meteo.vertical.array.geopotential_on_hybrid_levels


    Notes
    -----
    The computations are described in [IFS-CY49R1-Dynamics]_ Chapter 2, Section 2.2.1.

    Examples
    --------
    - :ref:`/tutorials/vertical/hybrid_levels_fieldlist.ipynb`

    """
    _check_fields(q=q, zs=zs, sp=sp)

    it = iter_columns(t, "t", column_keys, profiles={"q": q}, singles={"zs": zs, "sp": sp})
    # A and B are inferred for every column, from their metadata only, before any is computed
    ABs = _hybrid_ABs_columns(t, "t", column_keys, sp, A, B)
    results = []
    for col in it:
        col_A, col_B = ABs[col.index]
        res = array.geopotential_on_hybrid_levels(
            col.data,
            col.profiles["q"],
            col.singles["zs"],
            col.singles["sp"],
            A=col_A,
            B=col_B,
            alpha_top=alpha_top,
            vertical_dim=0,
        )
        results.append(
            column_fieldlist(
                res,
                col,
                vertical={"level_type": "hybrid"},
                levels=_hybrid_levels(col),
                param_name="geopotential",
            )
        )

    return collect(results)


def height_on_hybrid_levels(
    t: FieldList | Field,
    q: FieldList | Field,
    zs: FieldList | Field | None,
    sp: FieldList | Field,
    A: ArrayLike | None = None,
    B: ArrayLike | None = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    column_keys: list[str] | None = None,
) -> FieldList:
    r"""Compute the height on hybrid (IFS model) full-levels.

    ``t`` can hold many horizontal columns (any mix of base times, steps, ensemble members,
    ...), each of them is computed separately. A column is the set of fields that differ only
    in their vertical level, one field for each level. By default two fields belong to the same
    column when all their non-vertical metadata is equal (see
    :func:`earthkit.meteo.vertical.fieldlist.vertical_integral_pressure`). ``column_keys``
    replaces this automatic identity.

    Parameters
    ----------
    t: FieldList|Field
        Temperature on hybrid full-levels (K). Each column must have a
        distinct set of hybrid full-levels in arbitrary order. Not
        all the levels must be present, but a contiguous level range including the bottom-most
        level must be used. E.g. if the vertical coordinate system has 137 model levels using
        only a subset of levels between e.g. 137-96 is allowed.
    q: FieldList|Field
        Specific humidity on hybrid full-levels (kg/kg). Must have the same
        columns and levels as ``t``, the level ordering can be different. When it holds a single
        column it is used for every column of ``t``, otherwise each column of ``t`` is paired with
        the column of ``q`` with the same time, ensemble, grid and experiment metadata.
    zs: FieldList|Field|None
        Surface geopotential (m^2/s^2). Can be a single Field or a FieldList. A single field is
        used for every column of ``t``. Otherwise it must have exactly one field for each column
        of ``t``, paired by the same time, ensemble, grid and experiment metadata. Not used, and
        can be None, when ``h_type`` is ``"geopotential"`` and ``h_reference`` is ``"ground"``.
        Required otherwise. A number is not accepted: use a Field or a FieldList.
    sp: FieldList|Field
        Surface pressure (Pa). Can be a single Field or a FieldList. Paired with the columns of
        ``t`` like ``zs``.
    A: ArrayLike|None, optional
        A-coefficients defining the hybrid levels. Must contain all the
        half-levels in ascending order with respect to the model level number.
        When None, the A and B coefficients will be inferred for each column from the metadata of
        its surface pressure field ``sp`` and its temperature fields ``t`` (tried in this order).
        When given they are used for all the columns.
    B: ArrayLike|None, optional
        B-coefficients defining the hybrid levels. Must contain all the
        half-levels in ascending order with respect to the model level number.
        Must be defined when ``A`` is provided and have the same size as ``A``. When None, the
        A and B coefficients will be inferred as for ``A``.
    alpha_top: {"ifs", "arpege"}, default="ifs"
        Option to initialise the alpha parameter on the top of the model
        atmosphere. See :func:`earthkit.meteo.vertical.array.pressure_on_hybrid_levels`
        for details.
    h_type: {"geometric", "geopotential"}, default="geometric"
        Type of height to compute. Default is ``"geometric"``. Possible values:

        - ``"geometric"``: geometric height (m)
        - ``"geopotential"``: geopotential height (m)

    h_reference: {"ground", "sea"}, default="ground"
        Reference level for the height calculation. Default is ``"ground"``.
        Possible values:

        - ``"ground"``: height with respect to the ground/surface level
        - ``"sea"``: height with respect to the sea level

    column_keys: list of str | None
        Metadata keys (as in :py:meth:`earthkit.data.Field.get`, e.g. ``["time.step",
        "ensemble.member"]``) identifying a column. They replace the automatic identity both for ``t``
        and for the other inputs. Vertical keys are not allowed. When None (default) the automatic
        identity is used.

    Returns
    -------
    FieldList
        Height (m) on hybrid full-levels. The columns are in the order they first
        appear in ``t``. The fields of each column are sorted by
        their hybrid level number in ascending order (from the top of the atmosphere
        towards the surface) and their metadata is copied from the first (lowest level) field
        of the column.

    Raises
    ------
    ValueError
        If an input is not valid (``zs`` and ``sp`` must be a Field or a FieldList), if
        ``h_type`` or ``h_reference`` is not valid, if ``zs`` is None while it is needed (unless
        ``h_type`` is ``"geopotential"`` and ``h_reference`` is ``"ground"``), if a column
        of ``t`` has duplicate levels or more than one level type, if a column of ``t`` has no, or
        more than one, matching column in ``q`` or matching field in ``zs`` or ``sp``, if the
        levels of the columns do not match, if A and B cannot be determined or if ``column_keys``
        contains a vertical key.

    See Also
    --------
    geopotential_on_hybrid_levels
    relative_geopotential_thickness_on_hybrid_levels
    earthkit.meteo.vertical.array.height_on_hybrid_levels

    Notes
    -----
    The height is calculated from the geopotential on hybrid levels, which is computed
    from the ``t``, ``q``, ``zs`` and the hybrid
    level definition (``A``, ``B``  or ``sp``). The
    computations are described in [IFS-CY49R1-Dynamics]_ Chapter 2, Section 2.2.1.

    Examples
    --------
    - :ref:`/tutorials/vertical/hybrid_levels_fieldlist.ipynb`

    """
    # there are no specific parameters for the geopotential height above the ground/sea
    param_names = {
        ("geopotential", "ground"): "geopotential_height",
        ("geopotential", "sea"): "geopotential_height",
        ("geometric", "ground"): "geometric_height_above_ground",
        ("geometric", "sea"): "geometric_height_above_sea",
    }
    if (h_type, h_reference) not in param_names:
        raise ValueError(
            f"Unknown {h_type=} or {h_reference=}. Use 'geometric' or 'geopotential' for h_type "
            "and 'ground' or 'sea' for h_reference."
        )
    param_name = param_names[(h_type, h_reference)]

    _check_fields(optional=("zs",), q=q, zs=zs, sp=sp)
    _check_zs(zs, h_type, h_reference, hybrid=True)

    it = iter_columns(t, "t", column_keys, profiles={"q": q}, singles={"zs": zs, "sp": sp})
    # A and B are inferred for every column, from their metadata only, before any is computed
    ABs = _hybrid_ABs_columns(t, "t", column_keys, sp, A, B)
    results = []
    for col in it:
        col_A, col_B = ABs[col.index]
        res = array.height_on_hybrid_levels(
            col.data,
            col.profiles["q"],
            col.singles["zs"],
            col.singles["sp"],
            A=col_A,
            B=col_B,
            alpha_top=alpha_top,
            h_type=h_type,
            h_reference=h_reference,
            vertical_dim=0,
        )
        results.append(
            column_fieldlist(
                res,
                col,
                vertical={"level_type": "hybrid"},
                levels=_hybrid_levels(col),
                param_name=param_name,
            )
        )

    return collect(results)


def interpolate_hybrid_to_pressure_levels(
    data: FieldList | Field,
    target_p: ArrayLike | FieldList | Field,
    sp: FieldList | Field,
    A: ArrayLike | None = None,
    B: ArrayLike | None = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: float | FieldList | Field | None = None,
    aux_bottom_p: float | FieldList | Field | None = None,
    aux_top_data: float | FieldList | Field | None = None,
    aux_top_p: float | FieldList | Field | None = None,
    column_keys: list[str] | None = None,
) -> FieldList:
    r"""Interpolate data from hybrid full-levels to pressure levels.

    ``data`` can hold many horizontal columns (any mix of base times, steps, ensemble members,
    ...), each of them is computed separately. A column is the set of fields that differ only
    in their vertical level, one field for each level. By default two fields belong to the same
    column when all their non-vertical metadata is equal (see
    :func:`earthkit.meteo.vertical.fieldlist.vertical_integral_pressure`). ``column_keys``
    replaces this automatic identity.

    Parameters
    ----------
    data: FieldList|Field
        Data on hybrid full-levels to be interpolated. Each column must have a distinct
        set of hybrid full-levels in arbitrary order. Not
        all the levels must be present, but a contiguous level range including the bottom-most
        level must be used. E.g. if the vertical coordinate system has 137 model levels using
        only a subset of levels between e.g. 137-96 is allowed.
        Each column must have at least two fields.
    target_p: ArrayLike | FieldList | Field
        Target pressures(s) (Pa) to which ``data`` will be interpolated.
        When provided as an ArrayLike, it must be a 1D array of pressures
        each defining a constant target (a single number is also allowed in
        this case); it is used for every column. When it is a
        FieldList or Field the field values themselves will provide the target pressures to the
        corresponding grid points in ``data`` (and not the level metadata). A single field, or
        fields with the same time, ensemble, grid and experiment metadata, are used for every
        column. Otherwise each column of ``data`` is paired with the target fields with the same
        time, ensemble, grid and experiment metadata, which can be any number of fields in any
        order.
    sp: FieldList | Field
        Surface pressure (Pa). Can be a single Field or a FieldList. A single field is used for
        every column of ``data``. Otherwise it must have exactly one field for each column of
        ``data``, paired by the same time, ensemble, grid and experiment metadata.
    A: ArrayLike | None, optional
        A-coefficients defining the hybrid levels. Must contain all the
        half-levels in ascending order with respect to the model level number.
        When None, the A and B coefficients will be inferred for each column from the metadata of
        its surface pressure field ``sp`` and its ``data`` fields (tried in this order).
        When given they are used for all the columns.
    B: ArrayLike | None, optional
        B-coefficients defining the hybrid levels. Must contain all the
        half-levels in ascending order with respect to the model level number.
        Must be defined when ``A`` is provided and have the same size as ``A``. When None, the
        A and B coefficients will be inferred as for ``A``.
    alpha_top: {"ifs", "arpege"}, default="ifs"
        Option to initialise the alpha parameter on the top of the model
        atmosphere. See :func:`earthkit.meteo.vertical.array.pressure_on_hybrid_levels`
        for details.
    interpolation: {"linear", "log", "nearest"}, default="linear"
        Interpolation mode. Possible values:

        - ``"linear"``: linear interpolation in pressure
        - ``"log"``: linear interpolation in log-pressure
        - ``"nearest"``: nearest level interpolation

    aux_bottom_data: float | FieldList | Field | None, optional
        Auxiliary data for interpolation to targets below the bottom hybrid full-level
        and above the level specified by ``aux_bottom_p``. Can be a number or a single Field
        (used for every column), or a FieldList with exactly one field for each column of
        ``data``, paired like ``sp``. Must be provided together with ``aux_bottom_p``.
    aux_bottom_p: float | FieldList | Field | None, optional
        Pressure(s) (Pa) of ``aux_bottom_data``. Can be a number, a single Field, or a FieldList
        with one field for each column, paired like ``sp``.
    aux_top_data: float | FieldList | Field | None, optional
        Auxiliary data for interpolation to targets above the top hybrid full-level
        and below the level specified by ``aux_top_p``. Can be a number or a single Field
        (used for every column), or a FieldList with exactly one field for each column of
        ``data``, paired like ``sp``. Must be provided together with ``aux_top_p``.
    aux_top_p: float | FieldList | Field | None, optional
        Pressure(s) (Pa) of ``aux_top_data``. Can be a number, a single Field, or a FieldList
        with one field for each column, paired like ``sp``.
    column_keys: list of str | None
        Metadata keys (as in :py:meth:`earthkit.data.Field.get`, e.g. ``["time.step",
        "ensemble.member"]``) identifying a column. They replace the automatic identity both for ``data``
        and for the other inputs. Vertical keys are not allowed. When None (default) the automatic
        identity is used.

    Returns
    -------
    FieldList
        Data interpolated to the target pressure levels. When interpolation is
        not possible for a given target pressure level, the corresponding output
        values are set to NaN. The columns are in the order they first appear in ``data``. For
        each column the fields are in the order of its target levels, their level type is
        pressure and their metadata is copied from the first (lowest level) field of the column.

    Raises
    ------
    ValueError
        If an input is not valid (``sp`` must be a Field or a FieldList, the targets must be
        Fields, FieldLists or 1D numeric arrays), if only one of an aux data and coordinate pair
        is given, if a column of ``data`` has duplicate levels or more than one level type, if
        a column of ``data`` has no, or more than one, matching field in ``sp`` or an aux input
        (or no matching targets), if the levels of the columns do not match, if A and B cannot be
        determined or if ``column_keys`` contains a vertical key.

    See Also
    --------
    interpolate_monotonic
    earthkit.meteo.vertical.array.interpolate_hybrid_to_pressure_levels

    Examples
    --------
    - :ref:`/tutorials/vertical/interpolate_hybrid_to_pl_fieldlist.ipynb`

    """
    _check_aux_pair("aux_bottom_data", aux_bottom_data, "aux_bottom_p", aux_bottom_p)
    _check_aux_pair("aux_top_data", aux_top_data, "aux_top_p", aux_top_p)
    _check_fields(sp=sp)
    target_p = _check_target(target_p, "target_p")

    aux = {
        "aux_bottom_data": aux_bottom_data,
        "aux_bottom_p": aux_bottom_p,
        "aux_top_data": aux_top_data,
        "aux_top_p": aux_top_p,
    }

    targets = _TargetValues()
    it = iter_columns(data, "data", column_keys, singles={"sp": sp, **aux}, targets={"target_p": target_p})
    # A and B are inferred for every column, from their metadata only, before any is computed
    ABs = _hybrid_ABs_columns(data, "data", column_keys, sp, A, B)
    results = []
    for col in it:
        col_A, col_B = ABs[col.index]
        target_values, target_levels = targets.get(col.targets["target_p"])
        res = array.interpolate_hybrid_to_pressure_levels(
            col.data,
            target_values,
            col.singles["sp"],
            A=col_A,
            B=col_B,
            alpha_top=alpha_top,
            interpolation=interpolation,
            **{key: col.singles[key] for key in aux},
            vertical_dim=0,
        )
        results.append(column_fieldlist(res, col, vertical={"level_type": "pressure"}, levels=target_levels))

    return collect(results)


def interpolate_hybrid_to_height_levels(
    data: FieldList | Field,
    target_h: ArrayLike | FieldList | Field,
    t: FieldList | Field,
    q: FieldList | Field,
    zs: FieldList | Field | None,
    sp: FieldList | Field,
    A: ArrayLike | None = None,
    B: ArrayLike | None = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: float | FieldList | Field | None = None,
    aux_bottom_h: float | FieldList | Field | None = None,
    aux_top_data: float | FieldList | Field | None = None,
    aux_top_h: float | FieldList | Field | None = None,
    column_keys: list[str] | None = None,
) -> FieldList:
    r"""Interpolate data from hybrid full-levels to height levels.

    ``data`` can hold many horizontal columns (any mix of base times, steps, ensemble members,
    ...), each of them is computed separately. A column is the set of fields that differ only
    in their vertical level, one field for each level. By default two fields belong to the same
    column when all their non-vertical metadata is equal (see
    :func:`earthkit.meteo.vertical.fieldlist.vertical_integral_pressure`). ``column_keys``
    replaces this automatic identity.

    Parameters
    ----------
    data: FieldList|Field
        Data to be interpolated. Each column must have a
        distinct set of hybrid full-levels in arbitrary order.
        Not all the levels must be present, but a contiguous level range including the bottom-most
        level must be used. E.g. if the vertical coordinate system has 137 model levels using
        only a subset of levels between e.g. 137-96 is allowed.
        Each column must have at least two fields.
    target_h: ArrayLike | FieldList | Field
        Target height(s) (m) to which ``data`` will be interpolated.
        When provided as an ArrayLike, it must be a 1D array of heights
        each defining a constant target (a single number is also allowed in
        this case); it is used for every column. When it is a
        FieldList or Field the field values themselves will provide the target heights to the
        corresponding grid points in ``data`` (and not the level metadata). A single field, or
        fields with the same time, ensemble, grid and experiment metadata, are used for every
        column. Otherwise each column of ``data`` is paired with the target fields with the same
        time, ensemble, grid and experiment metadata, which can be any number of fields in any
        order. The type and reference of the height are defined by ``h_type`` and ``h_reference``.
    t: FieldList|Field
        Temperature on hybrid full-levels (K). Must have the same columns and levels as ``data``,
        the level ordering can be different. When it holds a single column it is used for every
        column of ``data``, otherwise each column of ``data`` is paired with the column of ``t``
        with the same time, ensemble, grid and experiment metadata.
    q: FieldList|Field
        Specific humidity on hybrid full-levels (kg/kg). Must have the same columns and levels as
        ``data``, the level ordering can be different. Paired with the columns of ``data`` like ``t``.
    zs: FieldList|Field|None
        Surface geopotential (m^2/s^2). Can be a single Field or a FieldList. A single field is used
        for every column of ``data``. Otherwise it must have exactly one field for each column of
        ``data``, paired by the same time, ensemble, grid and experiment metadata. Not used, and
        can be None, when ``h_type`` is "geopotential" and ``h_reference`` is "ground". Required
        otherwise. A number is not accepted: use a Field or a FieldList.
    sp: FieldList|Field
        Surface pressure (Pa). Can be a single Field or a FieldList. Paired with the columns of
        ``data`` like ``zs``.
    A: ArrayLike | None, optional
        A-coefficients defining the hybrid levels. Must contain all the
        half-levels in ascending order with respect to the model level number. When None,
        the A and B coefficients will be inferred for each column from the metadata of its
        surface pressure field ``sp`` and its ``data`` fields (tried in this order).
        When given they are used for all the columns.
    B: ArrayLike | None, optional
        B-coefficients defining the hybrid levels. Must contain all the
        half-levels in ascending order with respect to the model level number.
        Must be defined when ``A`` is provided and have the same size as ``A``. When None, the
        A and B coefficients will be inferred as for ``A``.
    alpha_top: {"ifs", "arpege"}, default="ifs"
        Option to initialise the alpha parameter on the top of the model
        atmosphere. See :func:`earthkit.meteo.vertical.array.pressure_on_hybrid_levels`
        for details.
    h_type: {"geometric", "geopotential"}, default="geometric"
        Type of height to compute. Default is ``"geometric"``. Possible values:

        - ``"geometric"``: geometric height (m)
        - ``"geopotential"``: geopotential height (m)

    h_reference: {"ground", "sea"}, default="ground"
        Reference level for the height calculation. Default is ``"ground"``.
        Possible values:

        - ``"ground"``: height with respect to the ground/surface level
        - ``"sea"``: height with respect to the sea level

    interpolation: {"linear", "log", "nearest"}, default="linear"
        Interpolation mode. Default is ``"linear"``. Possible values:

        - ``"linear"``: linear interpolation in height
        - ``"log"``: linear interpolation in log-height
        - ``"nearest"``: nearest level interpolation

    aux_bottom_data: float|FieldList|Field|None, optional
        Auxiliary data for interpolation to heights between the bottom hybrid full-level
        and ``aux_bottom_h``. Can be a number or a single Field (used for every column), or a
        FieldList with exactly one field for each column of ``data``, paired like ``sp``.
        Must be provided together with ``aux_bottom_h``.
    aux_bottom_h: float|FieldList|Field|None, optional
        Heights (m) of ``aux_bottom_data``. Can be a number, a single Field or a FieldList with
        one field for each column, paired like ``sp``.
    aux_top_data: float|FieldList|Field|None, optional
        Auxiliary data for interpolation to heights above the top hybrid full-level
        and below ``aux_top_h``. Can be a number or a single Field (used for every column), or a
        FieldList with exactly one field for each column of ``data``, paired like ``sp``.
        Must be provided together with ``aux_top_h``.
    aux_top_h: float|FieldList|Field|None, optional
        Heights (m) of ``aux_top_data``. Can be a number, a single Field or a FieldList with
        one field for each column, paired like ``sp``.
    column_keys: list of str | None
        Metadata keys (as in :py:meth:`earthkit.data.Field.get`, e.g. ``["time.step",
        "ensemble.member"]``) identifying a column. They replace the automatic identity both for ``data``
        and for the other inputs. Vertical keys are not allowed. When None (default) the automatic
        identity is used.

    Returns
    -------
    FieldList
        Data interpolated to the target height levels. When interpolation is
        not possible for a given target height level, the corresponding output
        values are set to NaN. The columns are in the order they first appear in ``data``. For
        each column the fields are in the order of its target levels, their level type is
        height above ground level (``h_reference`` is "ground") or above mean sea level and their
        metadata is copied from the first (lowest level) field of the column.

    Raises
    ------
    ValueError
        If an input is not valid (``zs`` and ``sp`` must be a Field or a FieldList, the targets
        must be Fields, FieldLists or 1D numeric arrays), if ``zs`` is None while it is needed
        (unless ``h_type`` is "geopotential" and ``h_reference`` is "ground"), if only one of an
        aux data and coordinate pair is given, if a column of ``data`` has duplicate levels or
        more than one level type, if a column of ``data`` has no, or more than one, matching
        column in ``t`` or ``q``, matching field in ``zs``, ``sp`` or an aux input (or no matching
        targets), if the levels of the columns do not match, if A and B cannot be determined or if
        ``column_keys`` contains a vertical key.

    See Also
    --------
    interpolate_monotonic
    height_on_hybrid_levels
    earthkit.meteo.vertical.array.interpolate_hybrid_to_height_levels

    Examples
    --------
    - :ref:`/tutorials/vertical/interpolate_hybrid_to_hl_fieldlist.ipynb`

    """
    _check_aux_pair("aux_bottom_data", aux_bottom_data, "aux_bottom_h", aux_bottom_h)
    _check_aux_pair("aux_top_data", aux_top_data, "aux_top_h", aux_top_h)
    _check_fields(optional=("zs",), t=t, q=q, zs=zs, sp=sp)
    _check_zs(zs, h_type, h_reference, hybrid=True)
    target_h = _check_target(target_h, "target_h")

    if h_reference == "ground":
        vertical = {"level_type": "height_above_ground_level"}
    else:
        vertical = {"level_type": "height_above_mean_sea_level"}

    aux = {
        "aux_bottom_data": aux_bottom_data,
        "aux_bottom_h": aux_bottom_h,
        "aux_top_data": aux_top_data,
        "aux_top_h": aux_top_h,
    }

    targets = _TargetValues()
    it = iter_columns(
        data,
        "data",
        column_keys,
        profiles={"t": t, "q": q},
        singles={"zs": zs, "sp": sp, **aux},
        targets={"target_h": target_h},
    )
    # A and B are inferred for every column, from their metadata only, before any is computed
    ABs = _hybrid_ABs_columns(data, "data", column_keys, sp, A, B)
    results = []
    for col in it:
        col_A, col_B = ABs[col.index]
        target_values, target_levels = targets.get(col.targets["target_h"])
        res = array.interpolate_hybrid_to_height_levels(
            col.data,
            target_values,
            col.profiles["t"],
            col.profiles["q"],
            col.singles["zs"],
            col.singles["sp"],
            col_A,
            col_B,
            alpha_top=alpha_top,
            interpolation=interpolation,
            h_type=h_type,
            h_reference=h_reference,
            **{key: col.singles[key] for key in aux},
            vertical_dim=0,
        )
        results.append(column_fieldlist(res, col, vertical=vertical, levels=target_levels))

    return collect(results)


def interpolate_pressure_to_height_levels(
    data: FieldList | Field,
    target_h: ArrayLike | FieldList | Field,
    z: FieldList | Field,
    zs: FieldList | Field | None = None,
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: float | FieldList | Field | None = None,
    aux_bottom_h: float | FieldList | Field | None = None,
    aux_top_data: float | FieldList | Field | None = None,
    aux_top_h: float | FieldList | Field | None = None,
    column_keys: list[str] | None = None,
) -> FieldList:
    r"""Interpolate data from pressure levels to height levels.

    ``data`` can hold many horizontal columns (any mix of base times, steps, ensemble members,
    ...), each of them is computed separately. A column is the set of fields that differ only
    in their vertical level, one field for each level. By default two fields belong to the same
    column when all their non-vertical metadata is equal (see
    :func:`earthkit.meteo.vertical.fieldlist.vertical_integral_pressure`). ``column_keys``
    replaces this automatic identity.

    Parameters
    ----------
    data: FieldList|Field
        Data on pressure levels to be interpolated. Each column must have a
        distinct set of pressure levels in arbitrary order. Each column must have at least
        two fields.
    target_h: ArrayLike | FieldList | Field
        Target height levels (m). The type and reference of the height are
        defined by ``h_type`` and ``h_reference``. An ArrayLike (a 1D array or a single
        number) is used for every column. When it is a FieldList or Field the field values
        themselves will provide the target heights to the corresponding grid points in ``data``
        (and not the level metadata). A single field, or fields with the same time, ensemble,
        grid and experiment metadata, are used for every column. Otherwise each column of ``data``
        is paired with the target fields with the same time, ensemble, grid and experiment
        metadata, which can be any number of fields in any order.
    z: FieldList|Field
        Geopotential (m^2/s^2) on the same pressure levels as ``data``. Must have the same columns
        and levels as ``data``, the level ordering can be different. When it holds a single column
        it is used for every column of ``data``, otherwise each column of ``data`` is paired with
        the column of ``z`` with the same time, ensemble, grid and experiment metadata.
    zs: FieldList|Field|None, optional
        Surface geopotential (m^2/s^2). Can be a number, a single Field or a FieldList. A single
        field is used for every column of ``data``. Otherwise it must have exactly one field for
        each column of ``data``, paired by the same time, ensemble, grid and experiment metadata.
        Only used, and therefore required (cannot be None), when ``h_reference`` is "ground".
    h_type: {"geometric", "geopotential"}, default="geometric"
        Type of height to compute. Default is ``"geometric"``. Possible values:

        - ``"geometric"``: geometric height (m)
        - ``"geopotential"``: geopotential height (m)

    h_reference: {"ground", "sea"}, default="ground"
        Reference level for the height calculation. Default is ``"ground"``.
        Possible values:

        - ``"ground"``: height with respect to the ground/surface level
        - ``"sea"``: height with respect to the sea level

    interpolation: {"linear", "log", "nearest"}, default="linear"
        Interpolation mode. Default is ``"linear"``. Possible values:

        - ``"linear"``: linear interpolation in height
        - ``"log"``: linear interpolation in log-height
        - ``"nearest"``: nearest level interpolation

    aux_bottom_data: float | FieldList | Field | None
        Auxiliary data for interpolation below the bottom pressure level. Can be a number or a
        single Field (used for every column), or a FieldList with exactly one field for each column
        of ``data``, paired like ``zs``. Must be provided together with ``aux_bottom_h``.
    aux_bottom_h: float | FieldList | Field | None, optional
        Heights (m) of ``aux_bottom_data``. Can be a number, a single Field or a FieldList with
        one field for each column, paired like ``zs``.
    aux_top_data: float | FieldList | Field | None, optional
        Auxiliary data for interpolation above the top pressure level. Can be a number or a
        single Field (used for every column), or a FieldList with exactly one field for each column
        of ``data``, paired like ``zs``. Must be provided together with ``aux_top_h``.
    aux_top_h: float | FieldList | Field | None, optional
        Heights (m) of ``aux_top_data``. Can be a number, a single Field or a FieldList with
        one field for each column, paired like ``zs``.
    column_keys: list of str | None
        Metadata keys (as in :py:meth:`earthkit.data.Field.get`, e.g. ``["time.step",
        "ensemble.member"]``) identifying a column. They replace the automatic identity both for ``data``
        and for the other inputs. Vertical keys are not allowed. When None (default) the automatic
        identity is used.

    Returns
    -------
    FieldList
        Data interpolated to the target height levels. When interpolation is
        not possible for a given target height level, the corresponding output
        values are set to NaN. The columns are in the order they first appear in ``data``. For
        each column the fields are in the order of its target levels, their level type is
        height above ground level (``h_reference`` is "ground") or above mean sea level and their
        metadata is copied from the first (lowest level) field of the column.

    Raises
    ------
    ValueError
        If an input is not valid (``z`` must be a Field or a FieldList, the targets must be
        Fields, FieldLists or 1D numeric arrays), if ``zs`` is None while ``h_reference`` is
        "ground", if only one of an aux data and coordinate pair is given, if a column of
        ``data`` has duplicate levels or more than one level type, if a column of ``data`` has
        no, or more than one, matching column in ``z``, matching field in ``zs`` or an aux input
        (or no matching targets), if the levels of the columns do not match or if ``column_keys``
        contains a vertical key.

    See Also
    --------
    interpolate_monotonic
    earthkit.meteo.vertical.array.interpolate_pressure_to_height_levels

    Examples
    --------
    - :ref:`/tutorials/vertical/interpolate_pl_to_hl_fieldlist.ipynb`

    """
    _check_aux_pair("aux_bottom_data", aux_bottom_data, "aux_bottom_h", aux_bottom_h)
    _check_aux_pair("aux_top_data", aux_top_data, "aux_top_h", aux_top_h)
    _check_fields(z=z)
    _check_zs(zs, h_type, h_reference, hybrid=False)
    target_h = _check_target(target_h, "target_h")

    if h_reference == "ground":
        vertical = {"level_type": "height_above_ground_level"}
    else:
        vertical = {"level_type": "height_above_mean_sea_level"}

    aux = {
        "aux_bottom_data": aux_bottom_data,
        "aux_bottom_h": aux_bottom_h,
        "aux_top_data": aux_top_data,
        "aux_top_h": aux_top_h,
    }

    targets = _TargetValues()
    results = []
    for col in iter_columns(
        data,
        "data",
        column_keys,
        profiles={"z": z},
        singles={"zs": zs, **aux},
        targets={"target_h": target_h},
    ):
        target_values, target_levels = targets.get(col.targets["target_h"])
        res = array.interpolate_pressure_to_height_levels(
            col.data,
            target_values,
            col.profiles["z"],
            zs=col.singles["zs"],
            h_type=h_type,
            h_reference=h_reference,
            interpolation=interpolation,
            **{key: col.singles[key] for key in aux},
            vertical_dim=0,
        )
        results.append(column_fieldlist(res, col, vertical=vertical, levels=target_levels))

    return collect(results)


def interpolate_monotonic(
    data: FieldList | Field,
    coords: ArrayLike | FieldList | Field | None = None,
    target_coords: ArrayLike | FieldList | Field | None = None,
    coord_type: str | None = None,
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_min_level_data: float | FieldList | Field | None = None,
    aux_min_level_coord: float | FieldList | Field | None = None,
    aux_max_level_data: float | FieldList | Field | None = None,
    aux_max_level_coord: float | FieldList | Field | None = None,
    column_keys: list[str] | None = None,
) -> FieldList:
    r"""Interpolate data between the same type of monotonic coordinate levels.

    ``data`` can hold many horizontal columns (any mix of base times, steps, ensemble members,
    ...), each of them is computed separately. A column is the set of fields that differ only
    in their vertical level, one field for each level. By default two fields belong to the same
    column when all their non-vertical metadata is equal (see
    :func:`earthkit.meteo.vertical.fieldlist.vertical_integral_pressure`). ``column_keys``
    replaces this automatic identity.

    Parameters
    ----------
    data: FieldList|Field
        Data to be interpolated. Each column must have a distinct set of levels and at least
        two fields.
    coords: ArrayLike | FieldList | Field | None
        Vertical coordinates related to ``data``. A valid value must be
        provided. When it is a FieldList, it must have the same columns and
        levels as ``data``, but the level ordering can be different. When it holds a single
        column it is used for every column of ``data``, otherwise each column of ``data`` is
        paired with the column of ``coords`` with the same time, ensemble, grid and experiment
        metadata.
        The field values in ``coords`` define the vertical coordinate values for each
        corresponding field in ``data``. The level metadata
        is only used to pair up the fields in ``coords`` and ``data``.
        The vertical coordinate
        values defined in this way must be monotonic along the vertical
        axis when sorted by the level (either ascending or descending).
        When provided as an ArrayLike, it must be a 1D array and is used for every column.
        Its values are paired with the fields of a column sorted by their
        level in **descending** order: the i-th value is the coordinate of the field with the
        i-th highest level. Its size must be the number of levels of each column.
    target_coords: ArrayLike | FieldList | Field | None
        Target coordinate levels to which ``data`` will be interpolated. When it is a
        FieldList or Field each field value provides the coordinate values the ``data``
        will be interpolated to. A single field, or fields with the same time, ensemble, grid
        and experiment metadata, are used for every column. Otherwise each column of ``data``
        is paired with the target fields with the same time, ensemble, grid and experiment
        metadata, which can be any number of fields in any order.
        When provided as an ArrayLike, it must be a 1D array of
        coordinate values each defining a constant target
        level (a single number is also allowed in this case); it is used for every column.
        The values must be of the same type of coordinate as that of ``coords``.
    coord_type: str | None
        Type of the coordinate levels in ``coord`` and ``target_coords``.
        The possible values are level types supported in a Field in earthkit.data.
        See: :py:class:`~earthkit.data.field.component.level_type.LevelType` for details.
        A valid value must be provided.
    interpolation: {"linear", "log", "nearest"}, default="linear"
        Interpolation mode. Default is ``"linear"``. Possible values:

        - ``"linear"``: linear interpolation between the two nearest levels
        - ``"log"``: linear interpolation in logarithm of coordinate
        - ``"nearest"``: nearest level interpolation

    aux_min_level_data: float | FieldList | Field | None, optional
        Auxiliary data for interpolation to target levels below the minimum level
        of ``coord`` and above `aux_min_level_coord`. Can be a number or a single Field
        (used for every column), or a FieldList with exactly one field for each column of
        ``data``, paired by the same time, ensemble, grid and experiment metadata. Must be
        provided together with ``aux_min_level_coord``.
    aux_min_level_coord: float | FieldList | Field | None, optional
        Coordinates of ``aux_min_level_data``. Can be a number, a single Field or
        a FieldList with one field for each column, paired like ``aux_min_level_data``.
        Must be provided together with ``aux_min_level_data``.
    aux_max_level_data: float | FieldList | Field | None, optional
        Auxiliary data for interpolation to target levels above the maximum level
        of ``coord`` and below `aux_max_level_coord`. Can be a number or a single Field
        (used for every column), or a FieldList with exactly one field for each column of
        ``data``, paired by the same time, ensemble, grid and experiment metadata. Must be
        provided together with ``aux_max_level_coord``.
    aux_max_level_coord: float | FieldList | Field | None, optional
        Coordinates of ``aux_max_level_data``. Can be a number, a single Field or
        a FieldList with one field for each column, paired like ``aux_max_level_data``.
        Must be provided together with ``aux_max_level_data``.
    column_keys: list of str | None
        Metadata keys (as in :py:meth:`earthkit.data.Field.get`, e.g. ``["time.step",
        "ensemble.member"]``) identifying a column. They replace the automatic identity both for ``data``
        and for the other inputs. Vertical keys are not allowed. When None (default) the automatic
        identity is used.

    Returns
    -------
    FieldList
        Data interpolated to the target levels. When interpolation is not
        possible for a given target level, the corresponding output values
        are set to NaN. The columns are in the order they first appear in ``data``. For
        each column the fields are in the order of its target levels. The metadata of the output
        fields are copied from the first (lowest level) field of the column and updated with the
        target level type and value.

    Raises
    ------
    ValueError
        If ``coord_type`` is not given or is not a level type supported in a Field in
        earthkit.data, if an input is not valid (``coords`` must be a FieldList,
        a Field or a 1D numeric array, the targets must be Fields, FieldLists or 1D numeric
        arrays), if only one of an aux data and coordinate pair is given, if a column of ``data``
        has duplicate levels or more than one level type, if a column of ``data`` has no, or more
        than one, matching column in ``coords``, matching field in an aux input (or no matching
        targets), if the levels of the columns do not match, if the size of a ``coords`` array is not
        the number of levels of a column or if ``column_keys`` contains a vertical key.

    See Also
    --------
    earthkit.meteo.vertical.array.interpolate_monotonic


    Examples
    --------
    - :ref:`/tutorials/vertical/interpolate_hybrid_to_hl_fieldlist.ipynb`
    - :ref:`/tutorials/vertical/interpolate_pl_to_pl_fieldlist.ipynb`

    """
    _check_aux_pair("aux_min_level_data", aux_min_level_data, "aux_min_level_coord", aux_min_level_coord)
    _check_aux_pair("aux_max_level_data", aux_max_level_data, "aux_max_level_coord", aux_max_level_coord)

    if coord_type is None:
        raise ValueError("No coordinate type specified. Please specify coord_type explicitly.")
    _check_level_type(coord_type, "coord_type")

    target_coords = _check_target(target_coords, "target_coords")

    # coords: the fields (a profile partner of data), the numbers of the array (the same for every
    # column) or None (the levels of the fields)
    coords_fields = None
    coords_array = None
    if isinstance(coords, (Field, FieldList)):
        coords_fields = coords
    elif coords is not None:
        coords_array = _check_target(coords, "coords")
        if coords_array.ndim != 1:
            # _check_target accepts a number: for coords it is not a valid value, the size is
            # given by the number of levels of the data
            raise ValueError(
                'Invalid input for "coords". Must be a Field, a FieldList or a non-empty 1D array-like of '
                "numeric values, with one value for each level of the data. A single number is not valid. "
                f"Got {coords!r}."
            )

    aux = {
        "aux_min_level_data": aux_min_level_data,
        "aux_min_level_coord": aux_min_level_coord,
        "aux_max_level_data": aux_max_level_data,
        "aux_max_level_coord": aux_max_level_coord,
    }

    targets = _TargetValues()
    results = []
    for col in iter_columns(
        data,
        "data",
        column_keys,
        profiles={"coords": coords_fields},
        singles=aux,
        targets={"target_coords": target_coords},
    ):
        # The vertical coordinate is paired with the fields in descending level order. The fields
        # of a column are in ascending order.
        data_values = col.data[::-1]
        if coords_fields is not None:
            coord_values = col.profiles["coords"][::-1]
        elif coords_array is not None:
            if len(coords_array) != len(data_values):
                raise ValueError(
                    "Length of provided coords array does not match the number of fields in the data. "
                    f"{coords_array.size} values provided, but the data has {len(data_values)} fields."
                )
            coord_values = coords_array
        else:
            # the levels of the fields
            coord_values = col.levels
            if np.any(np.isnan(coord_values)):
                raise ValueError("The vertical levels of the data must be numbers when coords is not given.")
            if col.template.get("vertical.level_type") == "pressure":
                # the levels of the metadata, converted to Pa with the units of every field
                coord_values = pressure_levels_from_metadata(col.fields)
            coord_values = coord_values[::-1]

        target_values, target_levels = targets.get(col.targets["target_coords"])
        res = array.interpolate_monotonic(
            data_values,
            coord_values,
            target_values,
            interpolation=interpolation,
            **{key: col.singles[key] for key in aux},
            vertical_dim=0,
        )
        results.append(column_fieldlist(res, col, vertical={"level_type": coord_type}, levels=target_levels))

    return collect(results)


def _extrapolate_below_surface(
    func,
    param_name: str,
    t_sfc: FieldList | Field,
    h_sfc: FieldList | Field | float,
    p_sfc: FieldList | Field | float,
    target_p: ArrayLike | FieldList | Field,
    column_keys: list[str] | None,
) -> FieldList | Field:
    """Apply an array extrapolation function to every field of ``t_sfc`` and every target pressure.

    Every field of ``t_sfc`` is a column of its own. ``h_sfc`` and ``p_sfc`` are matched to the
    columns by metadata, a single field or a number is used for all of them.
    """
    target_p = _check_target(target_p, "target_p")
    # a single field and a single number: the result is a Field
    single = isinstance(t_sfc, Field) and isinstance(target_p, np.ndarray) and target_p.ndim == 0

    targets = _TargetValues()
    results = []
    for col in iter_columns(
        t_sfc,
        "t_sfc",
        column_keys,
        single_level=True,
        singles={"h_sfc": h_sfc, "p_sfc": p_sfc},
        targets={"target_p": target_p},
    ):
        target_values, target_levels = targets.get(col.targets["target_p"])
        res = func(col.data, col.singles["h_sfc"], col.singles["p_sfc"], target_values)
        results.append(
            column_fieldlist(
                res,
                col,
                vertical={"level_type": "pressure"},
                levels=target_levels,
                param_name=param_name,
            )
        )

    out = collect(results)
    return out[0] if single else out


def extrapolate_temperature_to_pressure_levels_below_surface(
    t_sfc: FieldList | Field,
    h_sfc: FieldList | Field | float,
    p_sfc: FieldList | Field | float,
    target_p: ArrayLike | FieldList | Field,
    column_keys: list[str] | None = None,
) -> FieldList | Field:
    r"""Extrapolate temperature from the surface to pressure levels below the surface.

    Every field of ``t_sfc`` is a column: the extrapolation is made for each of them to each of
    the target pressures.

    Parameters
    ----------
    t_sfc: FieldList|Field
        Surface temperature (K).
    h_sfc: FieldList|Field|float
        Surface height above sea level (m). Can be a number or a single Field (used for every
        field of ``t_sfc``), or a FieldList with exactly one field for each field of ``t_sfc``. The
        fields are paired with ``t_sfc`` by their metadata (time, ensemble, grid and experiment
        keys, or ``column_keys`` when given), not by their position in the FieldList.
    p_sfc: FieldList|Field|float
        Surface pressure (Pa). Paired with ``t_sfc`` like ``h_sfc``.
    target_p: number | list | 1D array | FieldList | Field
        Target pressure(s) (Pa): a number, a list or a 1D array of numbers (used for every field
        of ``t_sfc``), or a FieldList or a Field with the values of the target pressures, paired with
        ``t_sfc`` by metadata like ``h_sfc``. For each field of ``t_sfc`` the targets are the fields
        paired with it, in the order of the FieldList (each of them holds the target pressure for
        every grid point). The targets are not sorted.
    column_keys: list of str | None
        Metadata keys (as in :py:meth:`earthkit.data.Field.get`, e.g. ``["time.step",
        "ensemble.member"]``) identifying a column. They replace the automatic identity used to pair
        ``h_sfc``, ``p_sfc`` and ``target_p`` with ``t_sfc``. Vertical keys are not allowed. When
        None (default) the automatic identity is used.

    Returns
    -------
    FieldList|Field
        Temperature (K) on the target pressures. A Field when ``t_sfc`` is a single Field and
        ``target_p`` a single number, otherwise a FieldList. The fields are in the order the
        fields of ``t_sfc`` first appear, and for each of them in the order of its target pressures.
        The level type of the output is pressure, and the level is set to the target pressure
        (stored in hPa, as earthkit-data uses hPa for pressure levels; for a FieldList target it is
        the first value of the target field) and the parameter is set to temperature. The rest of
        the metadata is copied from the field of ``t_sfc``.

    Raises
    ------
    ValueError
        If an input is not valid (``target_p`` must be a number, a non-empty 1D array-like of numbers,
        a Field or a FieldList), if a field of ``t_sfc`` has no, or more than one, matching field in
        ``h_sfc`` or ``p_sfc`` (or no matching targets), or if ``column_keys`` contains a vertical key.

    Notes
    -----
    See :func:`earthkit.meteo.vertical.array.extrapolate_temperature_to_pressure_levels_below_surface`
    for the algorithm.
    """
    return _extrapolate_below_surface(
        array.extrapolate_temperature_to_pressure_levels_below_surface,
        "temperature",
        t_sfc,
        h_sfc,
        p_sfc,
        target_p,
        column_keys,
    )


def extrapolate_geopotential_to_pressure_levels_below_surface(
    t_sfc: FieldList | Field,
    h_sfc: FieldList | Field | float,
    p_sfc: FieldList | Field | float,
    target_p: ArrayLike | FieldList | Field,
    column_keys: list[str] | None = None,
) -> FieldList | Field:
    r"""Extrapolate geopotential from the surface to pressure levels below the surface.

    Every field of ``t_sfc`` is a column: the extrapolation is made for each of them to each of
    the target pressures.

    Parameters
    ----------
    t_sfc: FieldList|Field
        Surface temperature (K).
    h_sfc: FieldList|Field|float
        Surface height above sea level (m). Can be a number or a single Field (used for every
        field of ``t_sfc``), or a FieldList with exactly one field for each field of ``t_sfc``. The
        fields are paired with ``t_sfc`` by their metadata (time, ensemble, grid and experiment
        keys, or ``column_keys`` when given), not by their position in the FieldList.
    p_sfc: FieldList|Field|float
        Surface pressure (Pa). Paired with ``t_sfc`` like ``h_sfc``.
    target_p: number | list | 1D array | FieldList | Field
        Target pressure(s) (Pa): a number, a list or a 1D array of numbers (used for every field
        of ``t_sfc``), or a FieldList or a Field with the values of the target pressures, paired with
        ``t_sfc`` by metadata like ``h_sfc``. For each field of ``t_sfc`` the targets are the fields
        paired with it, in the order of the FieldList (each of them holds the target pressure for
        every grid point). The targets are not sorted.
    column_keys: list of str | None
        Metadata keys (as in :py:meth:`earthkit.data.Field.get`, e.g. ``["time.step",
        "ensemble.member"]``) identifying a column. They replace the automatic identity used to pair
        ``h_sfc``, ``p_sfc`` and ``target_p`` with ``t_sfc``. Vertical keys are not allowed. When
        None (default) the automatic identity is used.

    Returns
    -------
    FieldList|Field
        Geopotential (m^2/s^2) on the target pressures. A Field when ``t_sfc`` is a single Field and
        ``target_p`` a single number, otherwise a FieldList. The fields are in the order the
        fields of ``t_sfc`` first appear, and for each of them in the order of its target pressures.
        The level type of the output is pressure, and the level is set to the target pressure
        (stored in hPa, as earthkit-data uses hPa for pressure levels; for a FieldList target it is
        the first value of the target field) and the parameter is set to geopotential. The rest of
        the metadata is copied from the field of ``t_sfc``.

    Raises
    ------
    ValueError
        If an input is not valid (``target_p`` must be a number, a non-empty 1D array-like of numbers,
        a Field or a FieldList), if a field of ``t_sfc`` has no, or more than one, matching field in
        ``h_sfc`` or ``p_sfc`` (or no matching targets), or if ``column_keys`` contains a vertical key.

    Notes
    -----
    See :func:`earthkit.meteo.vertical.array.extrapolate_geopotential_to_pressure_levels_below_surface`
    for the algorithm.
    """
    return _extrapolate_below_surface(
        array.extrapolate_geopotential_to_pressure_levels_below_surface,
        "geopotential",
        t_sfc,
        h_sfc,
        p_sfc,
        target_p,
        column_keys,
    )
