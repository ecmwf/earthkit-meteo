# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

from __future__ import annotations

from typing import Any

import numpy as np
from earthkit.data import Field, FieldList  # type: ignore[import]
from numpy.typing import NDArray

from earthkit.meteo.utils.fieldlist import pressure_from_metadata

from .. import array
from .columns import match_columns, split_columns

__all__ = ["vertical_integral_pressure", "vertical_integral_height"]

# Vertical level types the geometric height can be taken from.
_HEIGHT_LEVEL_TYPES = ("height_above_ground_level", "height_above_mean_sea_level")

# Units that are not known. earthkit-data marks the units it cannot resolve with the
# "unknown" string (e.g. a GRIB parameter without units), and it parses the missing ones,
# None and "", as dimensionless. The units of a vertical integral can therefore never be
# left unset: when they cannot be computed from the ones of the input they are set to
# "unknown" to avoid keeping the units of the input, which are wrong.
_UNKNOWN_UNITS = "unknown"
_NO_UNITS = {"", _UNKNOWN_UNITS}


def _levels(fl: FieldList) -> NDArray[Any]:
    """Return the vertical level values of a FieldList as a 1D float array."""
    return np.asarray(fl.get("vertical.level"), dtype=float)


def _integral_fieldlist(values: NDArray[Any], template: Field, units: str) -> FieldList:
    """Wrap the result of a vertical integral of one column into a FieldList containing a single field.

    The metadata is copied from ``template``, the vertical level type is set to
    "entire_atmosphere" (level 0) and the parameter units are extended with ``units``. The
    units of the result are set to :data:`_UNKNOWN_UNITS` and never left as they were in the
    input when the units of the input are not known or when earthkit-data does not accept
    the resulting unit string.
    """
    metadata = {
        "values": values,
        # The vertical component is replaced as a whole: setting only the level type would
        # keep the parametric coefficients of the input levels, which earthkit-data rejects.
        "vertical": {"level_type": "entire_atmosphere", "level": 0},
    }

    prefix = template.get("parameter.units")
    # the units of the input are not known
    if prefix is None or str(prefix).strip().lower() in _NO_UNITS:
        metadata["parameter.units"] = _UNKNOWN_UNITS
    else:
        metadata["parameter.units"] = f"{prefix} {units}"

    try:
        field = template.set(metadata)
    except ValueError:
        # earthkit-data could not parse the compound unit string: the units of the result
        # are not known. They cannot be left out: that would keep the ones of the input.
        metadata["parameter.units"] = _UNKNOWN_UNITS
        field = template.set(metadata)

    return FieldList.from_fields([field])


def _collect(results: list[FieldList]) -> FieldList:
    """Merge the single-field results of the columns into one FieldList."""
    return FieldList.from_fields([f for r in results for f in r])


def vertical_integral_pressure(
    data: FieldList | Field,
    p: FieldList | Field | None = None,
    column_keys: list[str] | None = None,
) -> FieldList:
    r"""Integrate data over pressure.

    *New in version 1.4.0*

    Computes the integral of ``data`` over the vertical axis:

    .. math::

        I = \frac{1}{g} \int_{p_{top}}^{p_{bot}} f \, dp

    where :math:`f` are the data values, :math:`p` is the pressure (Pa) and :math:`g` is
    the gravitational acceleration on the surface of the Earth (see
    :py:attr:`earthkit.meteo.constants.g`). All the quantities are in SI units.

    ``data`` can hold many vertical columns (any mix of parameters, base times, steps,
    ensemble members, experiments, grids, ...), each of them is integrated separately. A
    column is the set of fields that differ only in their vertical level, one field for each
    level. By default two fields belong to the same column when all their non-vertical
    metadata is equal: the parameter, base date and time, step, ensemble member, processing
    and labels, the grid and, for GRIB, the experiment keys (e.g. "class", "stream", "type"
    and "expver"). The columns may have different numbers of levels. ``column_keys`` replaces
    this automatic identity.

    Parameters
    ----------
    data: FieldList | Field
        Data to be integrated. Each column must have unique levels and a single vertical
        level type. The fields of a column are sorted by the level before the integration.
    p: FieldList | Field | None
        Pressure (Pa) defining the vertical coordinate. For each column of ``data`` it is
        either a column with exactly one field for each level of ``data``, on the same
        levels, or a column with one more field than ``data``, holding the pressure of the
        layer interfaces enclosing the data levels (e.g.
        :func:`earthkit.meteo.vertical.fieldlist.pressure_on_hybrid_levels` with
        ``output="half"``). The fields are sorted by their own level. ``p`` is split into
        columns in the same way as ``data``. When it holds a single column, it is used for
        every column of ``data``. Otherwise each column of ``data`` is paired with the column of
        ``p`` with the same time, ensemble, grid and experiment metadata: the parameter and the
        vertical level are not compared, and a key that is None on either side is ignored.
        When None (default) the pressure is taken from the level metadata of ``data``, which
        must be on pressure levels.
    column_keys: list of str | None
        Metadata keys (as in :py:meth:`earthkit.data.Field.get`, e.g. ``["time.step",
        "ensemble.member"]``) identifying a column. They replace the automatic identity above both
        for ``data`` and ``p``: fields with equal values for these keys form a column, any
        other metadata is ignored. Vertical keys are not allowed. When None (default) the
        automatic identity is used.

    Returns
    -------
    FieldList
        A FieldList with one field for each column of ``data``, in the order the columns first
        appear in ``data``: the vertically integrated data. The metadata of each field is
        copied from the first (lowest level) field of its column, the vertical level type is set
        to "entire_atmosphere" (level 0) and the units are the units of ``data`` extended
        with "kg m-2". They are set to "unknown" when the units of ``data`` are not known
        or when their combination is not accepted: the units of ``data`` are never kept.

    Raises
    ------
    ValueError
        If ``data`` or ``p`` is not a FieldList or is empty, if a column has duplicate
        levels or more than one level type (the message names the keys that differ between
        the duplicated fields), if ``data`` is not on pressure levels and ``p`` is None, if
        a column of ``data`` has no, or more than one, matching column in ``p``, if the number
        of fields or the levels of the column of ``p`` do not match the ones of ``data`` or
        if ``column_keys`` contains a vertical key.

    See Also
    --------
    earthkit.meteo.vertical.array.vertical_integral_pressure

    Notes
    -----
    See :func:`earthkit.meteo.vertical.array.vertical_integral_pressure` for the formulas
    and the integration schemes used for the level and the interface coordinates.
    """
    columns = split_columns(data, "data", column_keys)
    coords = None if p is None else match_columns(columns, p, "p", column_keys)

    results = []
    for i, column in enumerate(columns):
        fields = column.fields
        if coords is None:
            level_type = fields[0].get("vertical.level_type")
            if level_type != "pressure":
                raise ValueError(
                    'The pressure could not be inferred from the metadata: "data" must be on pressure '
                    f'levels when "p" is not provided. Found level type "{level_type}". Provide the '
                    'pressure (Pa) as a FieldList in the "p" argument.'
                )
            coord = np.asarray(pressure_from_metadata(fields), dtype=float)
        else:
            coord = coords[i]

        res = array.vertical_integral_pressure(fields.to_numpy(copy=False), coord, vertical_dim=0)
        results.append(_integral_fieldlist(res, fields[0], "kg m-2"))

    return _collect(results)


def vertical_integral_height(
    data: FieldList | Field,
    h: FieldList | Field | None = None,
    rho: FieldList | Field | None = None,
    column_keys: list[str] | None = None,
) -> FieldList:
    r"""Integrate data over geometric height.

    *New in version 1.4.0*

    Computes the integral of ``data`` over the vertical axis. Without ``rho``:

    .. math::

        I = \int_{z_{bot}}^{z_{top}} f \, dz

    and with ``rho`` the mass-weighted integral:

    .. math::

        I = \int_{z_{bot}}^{z_{top}} \rho f \, dz

    where :math:`f` are the data values, :math:`z` is the geometric height (m) and
    :math:`\rho` is the air density (kg m-3). All the quantities are in SI units.

    ``data`` can hold many vertical columns (any mix of parameters, base times, steps,
    ensemble members, experiments, grids, ...), each of them is integrated separately. A
    column is the set of fields that differ only in their vertical level, one field for each
    level. By default two fields belong to the same column when all their non-vertical
    metadata is equal: the parameter, base date and time, step, ensemble member, processing
    and labels, the grid and, for GRIB, the experiment keys (e.g. "class", "stream", "type"
    and "expver"). The columns may have different numbers of levels. ``column_keys`` replaces
    this automatic identity.

    Parameters
    ----------
    data: FieldList | Field
        Data to be integrated. Each column must have unique levels and a single vertical
        level type. The fields of a column are sorted by the level before the integration.
    h: FieldList | Field | None
        Geometric height (m) defining the vertical coordinate. For each column of ``data`` it
        is either a column with exactly one field for each level of ``data``, on the same
        levels, or a column with one more field than ``data``, holding the height of the layer
        interfaces enclosing the data levels. The fields are sorted by their own level. ``h``
        is split into columns in the same way as ``data``. When it holds a single column, it
        is used for every column of ``data``. Otherwise each column of ``data`` is paired with
        the column of ``h`` with the same time, ensemble, grid and experiment metadata: the
        parameter and the vertical level are not compared, and a key that is None on either
        side is ignored. When None (default) the height is taken from the level metadata of
        ``data``, which must be on "height_above_ground_level" or
        "height_above_mean_sea_level" levels.
    rho: FieldList | Field | None
        Air density (kg m-3) on the levels of ``data``, in a FieldList with one field for
        each level of ``data``, on the same levels. It is split into columns and paired with
        the columns of ``data`` in the same way as ``h``. When None (default) the plain
        integral :math:`\int f dz` is computed.
    column_keys: list of str | None
        Metadata keys (as in :py:meth:`earthkit.data.Field.get`, e.g. ``["time.step",
        "ensemble.member"]``) identifying a column. They replace the automatic identity above for
        ``data``, ``h`` and ``rho``: fields with equal values for these keys form a column, any
        other metadata is ignored. Vertical keys are not allowed. When None (default) the
        automatic identity is used.

    Returns
    -------
    FieldList
        A FieldList with one field for each column of ``data``, in the order the columns first
        appear in ``data``: the vertically integrated data. The metadata of each field is
        copied from the first (lowest level) field of its column, the vertical level type is
        set to "entire_atmosphere" (level 0) and the units are the units of ``data`` extended
        with "kg m-2" when ``rho`` is given and with "m" when it is not. They are set to
        "unknown" when the units of ``data`` are not known or when their combination is not
        accepted: the units of ``data`` are never kept.

    Raises
    ------
    ValueError
        If ``data``, ``h`` or ``rho`` is not a FieldList or is empty, if a column has
        duplicate levels or more than one level type (the message names the keys that differ
        between the duplicated fields), if ``data`` is not on height levels and ``h`` is None,
        if a column of ``data`` has no, or more than one, matching column in ``h`` or ``rho``,
        if the number of fields or the levels of the column of ``h`` or ``rho`` do not match
        the ones of ``data`` or if ``column_keys`` contains a vertical key.

    See Also
    --------
    earthkit.meteo.vertical.array.vertical_integral_height

    Notes
    -----
    See :func:`earthkit.meteo.vertical.array.vertical_integral_height` for the formulas and
    the integration schemes used for the level and the interface coordinates.
    """
    columns = split_columns(data, "data", column_keys)
    coords = None if h is None else match_columns(columns, h, "h", column_keys)
    rhos = None if rho is None else match_columns(columns, rho, "rho", column_keys, interfaces=False)

    results = []
    for i, column in enumerate(columns):
        fields = column.fields
        if coords is None:
            level_type = fields[0].get("vertical.level_type")
            if level_type not in _HEIGHT_LEVEL_TYPES:
                raise ValueError(
                    'The height could not be inferred from the metadata: "data" must be on '
                    f'{" or ".join(_HEIGHT_LEVEL_TYPES)} levels when "h" is not provided. Found '
                    f'level type "{level_type}". Provide the height (m) as a FieldList in the "h" argument.'
                )
            coord = _levels(fields)
        else:
            coord = coords[i]

        rho_values = None if rhos is None else rhos[i]

        res = array.vertical_integral_height(fields.to_numpy(copy=False), coord, rho=rho_values, vertical_dim=0)
        results.append(_integral_fieldlist(res, fields[0], "kg m-2" if rho is not None else "m"))

    return _collect(results)
