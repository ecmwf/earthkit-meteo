# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

from __future__ import annotations

from math import prod
from typing import Any, Literal

from earthkit.utils.array import array_namespace
from numpy.typing import ArrayLike

from .vertical import interpolate_monotonic

__all__ = [
    "interpolate_sleve_to_coord_levels",
    "interpolate_sleve_to_theta_levels",
    "interpolate_to_pressure_levels",
]

_FOLDING_MODES = ("low_fold", "high_fold", "undef_fold")

# supported target units and the conversion factors to the units of the coordinate
_PRESSURE_UNITS = {"Pa": 1.0, "hPa": 100.0}
_PRESSURE_MIN = 1.0  # Pa
_PRESSURE_MAX = 120000.0  # Pa

_THETA_UNITS = {"K": 1.0, "cK": 0.01}
_THETA_MIN = 1.0  # K
_THETA_MAX = 1000.0  # K


def _is_float(xp: Any, x: ArrayLike) -> bool:
    return bool(xp.isdtype(x.dtype, "real floating"))


def _as_float_array(xp: Any, x: ArrayLike) -> ArrayLike:
    """Return ``x`` as an array of a floating point type (float64 for non-float input)."""
    x = xp.asarray(x)
    if not _is_float(xp, x):
        x = xp.astype(x, xp.float64)
    return x


def _target_array(xp: Any, target: ArrayLike, device: Any) -> ArrayLike:
    """Return the scalar or sequence ``target`` as a flat floating point array on ``device``."""
    x = _as_float_array(xp, xp.asarray(target, device=device))
    return xp.reshape(x, (-1,))


def _check_range(xp: Any, values: ArrayLike, vmin: float, vmax: float, unit: str) -> None:
    if bool(xp.any((values < vmin) | (values > vmax))):
        raise ValueError(f"target coordinate value out of range (must be in interval [{vmin}, {vmax}]{unit})")


def interpolate_sleve_to_coord_levels(
    data: ArrayLike,
    h: ArrayLike,
    coord: ArrayLike,
    target_coords: ArrayLike,
    folding_mode: Literal["low_fold", "high_fold", "undef_fold"] = "undef_fold",
    vertical_dim: int = 0,
) -> ArrayLike:
    """Interpolate a field from sleve levels to coordinates w.r.t. an arbitrary field.

    *New in version 1.2.0*

    For each target value the layers (pairs of consecutive levels) whose ``coord`` values
    enclose the target are searched, independently of whether ``coord`` increases or
    decreases with the level index. ``coord`` is not required to be monotonic, so
    the target can be found several times in a column (folding). The layer is then
    selected according to ``folding_mode`` and ``data`` is interpolated linearly in
    ``coord`` between its two levels.

    Parameters
    ----------
    data : ArrayLike
        Field to interpolate (e.g. on model levels). The axis corresponding to the vertical
        coordinate is defined by the ``vertical_dim`` parameter.
    h : ArrayLike
        Height (m) on the same levels as ``data``. Used to select the layer when the target
        is found more than once in a column. Must have the same shape as ``data``.
    coord : ArrayLike
        Field the target values refer to, on the same levels as ``data``. Must have the
        same shape as ``data``.
    target_coords : ArrayLike
        Target coordinate values. Either a scalar or a 1D array. The order is kept in the output.
    folding_mode : {"low_fold", "high_fold", "undef_fold"}, default="undef_fold"
        Handling of the target being found multiple times in a column. Possible values are:

        - "low_fold": use the layer with the lowest height ``h``
        - "high_fold": use the layer with the highest height ``h``
        - "undef_fold": the result is nan where the target is found in more than one layer

    vertical_dim : int, default=0
        Axis corresponding to the vertical coordinate in the input arrays and also in the
        output array. Negative values are allowed.

    Returns
    -------
    ArrayLike
        ``data`` interpolated to the target values. The axis at ``vertical_dim`` has the
        size of the number of targets. The values are nan where the target is not enclosed by
        any layer of the column, where ``data`` or ``coord`` is nan in the selected layer
        and, for "undef_fold", where the target is found in more than one layer. The data
        type is that of ``data`` (float64 for non-float input).

    Raises
    ------
    ValueError
        If ``folding_mode`` is not supported.
    ValueError
        If the shapes of ``data``, ``h`` and ``coord`` are not compatible or ``vertical_dim``
        is not an axis of them.

    Notes
    -----
    - The bounds of the layers are inclusive. Hence a target that is exactly equal to the
      coordinate of an inner level is found in the two layers adjacent to that level, which
      counts as folding.
    - Where ``coord`` is equal at both levels of the selected layer the value at the lower
      level of the layer (the one with the lower index) is returned.
    - The layer is selected by ``h`` and not by the level index. Values of ``h`` that are nan
      are ignored.
    - There is no extrapolation. Columns with less than two levels result in nan.

    """
    if folding_mode not in _FOLDING_MODES:
        raise ValueError(f"Unsupported mode: {folding_mode}")

    xp = array_namespace(data, h, coord)
    return _sleve(xp, data, h, coord, target_coords, folding_mode, vertical_dim)


def interpolate_sleve_to_theta_levels(
    data: ArrayLike,
    h: ArrayLike,
    theta: ArrayLike,
    target_theta: ArrayLike,
    target_t_units: Literal["K", "cK"] = "K",
    folding_mode: Literal["low_fold", "high_fold", "undef_fold"] = "undef_fold",
    vertical_dim: int = 0,
) -> ArrayLike:
    """Interpolate a field from sleve levels to potential temperature coordinates.

    *New in version 1.2.0*

    Parameters
    ----------
    data : ArrayLike
        Field to interpolate. The axis corresponding to the vertical
        coordinate is defined by the ``vertical_dim`` parameter.
    h : ArrayLike
        Height (m) on the same levels as ``data``. Must have the same shape as ``data``.
    theta : ArrayLike
        Potential temperature (K) on the same levels as ``data``. Must have the same shape
        as ``data``.
    target_theta : ArrayLike
        Target potential temperature values. Either a scalar or a 1D array. The values must
        be in the range [1, 1000] K. The order is kept in the output.
    target_t_units : {"K", "cK"}, default="K"
        Units of ``target_theta``.
    folding_mode : {"low_fold", "high_fold", "undef_fold"}, default="undef_fold"
        Handling of the target being found multiple times in a column. See
        :func:`interpolate_sleve_to_coord_levels` for the details.
    vertical_dim : int, default=0
        Axis corresponding to the vertical coordinate in the input arrays and also in the
        output array. Negative values are allowed.

    Returns
    -------
    ArrayLike
        ``data`` interpolated to the target potential temperature values. The axis at
        ``vertical_dim`` has the size of the number of targets. See
        :func:`interpolate_sleve_to_coord_levels` for the details.

    Raises
    ------
    ValueError
        If ``folding_mode`` or ``target_t_units`` is not supported.
    ValueError
        If any of the target values (converted to K) is outside the range [1, 1000] K.

    Notes
    -----
    The units of ``theta`` are not checked, it must be in K.

    """
    if folding_mode not in _FOLDING_MODES:
        raise ValueError(f"unsupported mode: {folding_mode}")

    if target_t_units not in _THETA_UNITS:
        raise ValueError(f"unsupported value of th_tc_units: {target_t_units}")

    xp = array_namespace(data, h, theta)
    # the targets are not sorted, theta is not monotonic in the vertical
    target = _target_array(xp, target_theta, xp.device(xp.asarray(data))) * _THETA_UNITS[target_t_units]
    _check_range(xp, target, _THETA_MIN, _THETA_MAX, "K")

    return _sleve(xp, data, h, theta, target, folding_mode, vertical_dim)


def interpolate_to_pressure_levels(
    data: ArrayLike,
    p: ArrayLike,
    target_p: ArrayLike,
    target_p_units: Literal["Pa", "hPa"] = "Pa",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_min_level_data: ArrayLike | None = None,
    aux_min_level_coord: ArrayLike | None = None,
    aux_max_level_data: ArrayLike | None = None,
    aux_max_level_coord: ArrayLike | None = None,
    vertical_dim: int = 0,
) -> ArrayLike:
    """Interpolate a field to pressure coordinates.

    *New in version 1.2.0*

    The function is a thin wrapper around :func:`interpolate_monotonic`, to which the
    ``interpolation`` and the ``aux_*`` arguments are passed.

    Parameters
    ----------
    data : ArrayLike
        Field to interpolate. The axis corresponding to the vertical
        coordinate is defined by the ``vertical_dim`` parameter.
    p : ArrayLike
        Pressure field (Pa). Either must have the same shape as ``data`` or be a 1D array
        with the length of the number of levels. Must be monotonic along the vertical axis.
    target_p : ArrayLike
        Target pressure values. Either a scalar or a 1D array. The values must be
        in the range [1, 120000] Pa. The values are sorted in ascending order, so the levels
        of the output are always in ascending pressure order.
    target_p_units : {"Pa", "hPa"}, default="Pa"
        Units of ``target_p``.
    interpolation : {"linear", "log", "nearest"}, default="linear"
        Interpolation mode, see :func:`interpolate_monotonic`.
    aux_min_level_data : ArrayLike|None, optional
        See :func:`interpolate_monotonic`.
    aux_min_level_coord : ArrayLike|None, optional
        Pressure (Pa) of ``aux_min_level_data``. See :func:`interpolate_monotonic`.
    aux_max_level_data : ArrayLike|None, optional
        See :func:`interpolate_monotonic`.
    aux_max_level_coord : ArrayLike|None, optional
        Pressure (Pa) of ``aux_max_level_data``. See :func:`interpolate_monotonic`.
    vertical_dim : int, default=0
        Axis corresponding to the vertical coordinate in the input arrays and also in the
        output array. Negative values are allowed.

    Returns
    -------
    ArrayLike
        ``data`` on the sorted target pressure levels (in Pa). The axis at ``vertical_dim`` has
        the size of the number of targets. See :func:`interpolate_monotonic` for the
        details, including the values for targets outside the pressure range of the column.

    Raises
    ------
    ValueError
        If ``target_p_units`` is not supported.
    ValueError
        If any of the target values (converted to Pa) is outside the range [1, 120000] Pa.
    ValueError
        If ``interpolation`` is not supported.

    Notes
    -----
    The units of ``p`` are not checked, it must be in Pa.

    """
    if target_p_units not in _PRESSURE_UNITS:
        raise ValueError(f"unsupported value of target_p_units: {target_p_units}")

    xp = array_namespace(data, p)
    target = _target_array(xp, target_p, xp.device(xp.asarray(data)))
    target = xp.sort(target) * _PRESSURE_UNITS[target_p_units]
    _check_range(xp, target, _PRESSURE_MIN, _PRESSURE_MAX, "Pa")

    return interpolate_monotonic(
        data,
        p,
        target,
        interpolation,
        aux_min_level_data=aux_min_level_data,
        aux_min_level_coord=aux_min_level_coord,
        aux_max_level_data=aux_max_level_data,
        aux_max_level_coord=aux_max_level_coord,
        vertical_dim=vertical_dim,
    )


def _sleve(
    xp: Any,
    data: ArrayLike,
    h: ArrayLike,
    coord: ArrayLike,
    target: ArrayLike,
    folding_mode: str,
    vertical_dim: int,
) -> ArrayLike:
    """Interpolate ``data`` to the ``target`` values of ``coord`` (see the public functions)."""
    data = xp.asarray(data)
    h = xp.asarray(h)
    coord = xp.asarray(coord)
    try:
        data, h, coord = xp.broadcast_arrays(data, h, coord)
    except (ValueError, RuntimeError) as e:
        raise ValueError(
            f'"data", "h" and "coord" must have the same shape. Found {data.shape}, {h.shape} and {coord.shape}.'
        ) from e

    ndim = data.ndim
    if not -ndim <= vertical_dim < ndim:
        raise ValueError(f"vertical_dim={vertical_dim} is out of bounds for arrays of dimension {ndim}")

    # all the floating point arrays have the type of the input, except for the target
    # which has that of the coord
    if not _is_float(xp, data):
        data = xp.astype(data, xp.float64)
    out_dtype = data.dtype
    coord = _as_float_array(xp, coord)
    h = _as_float_array(xp, h)
    device = xp.device(data)
    target = xp.astype(_target_array(xp, target, device), coord.dtype)

    # the vertical axis first and all the other axes flattened into columns
    data = xp.moveaxis(data, vertical_dim, 0)
    h = xp.moveaxis(h, vertical_dim, 0)
    coord = xp.moveaxis(coord, vertical_dim, 0)
    nlev = data.shape[0]
    other_shape = tuple(data.shape[1:])
    ncol = prod(other_shape)
    ntarget = target.shape[0]

    nan = xp.asarray(float("nan"), dtype=out_dtype, device=device)

    if nlev < 2 or ntarget == 0 or ncol == 0:
        out = xp.full((ntarget,) + other_shape, nan, dtype=out_dtype, device=device)
        return xp.moveaxis(out, 0, vertical_dim)

    data = xp.reshape(data, (nlev, ncol))
    h = xp.reshape(h, (nlev, ncol))
    coord = xp.reshape(coord, (nlev, ncol))

    # the layers are the pairs of levels (k-1, k) with k=1..nlev-1, k being the
    # upper level of the layer, which is the one that is labeled with the height
    c1 = coord[:-1]
    c2 = coord[1:]
    f1 = xp.reshape(data[:-1], (-1,))
    f2 = xp.reshape(data[1:], (-1,))
    t1_flat = xp.reshape(c1, (-1,))
    t2_flat = xp.reshape(c2, (-1,))
    h2 = h[1:]
    h_valid = ~xp.isnan(h2)

    # the sentinels replace the nan in the heights (and the non-matching layers) since
    # the position of nan in argmin/argmax is not defined
    high = folding_mode == "high_fold"
    sentinel = xp.asarray(-float("inf") if high else float("inf"), dtype=h.dtype, device=device)

    # the flat index of the layer k in the columns is k * ncol + column
    columns = xp.arange(ncol, dtype=xp.int64, device=device)
    zero = xp.asarray(0.0, dtype=coord.dtype, device=device)
    one = xp.asarray(1.0, dtype=coord.dtype, device=device)

    res = []
    for i in range(ntarget):
        t0 = target[i]

        # layers enclosing the target, in any direction; nan never matches
        mask = (((c2 >= t0) & (c1 <= t0)) | ((c2 <= t0) & (c1 >= t0))) & h_valid
        found = xp.any(mask, axis=0)

        key = xp.where(mask, h2, sentinel)
        k = xp.argmax(key, axis=0) if high else xp.argmin(key, axis=0)
        idx = xp.astype(k, xp.int64) * ncol + columns

        t1 = xp.take(t1_flat, idx, axis=0)
        t2 = xp.take(t2_flat, idx, axis=0)
        g1 = xp.take(f1, idx, axis=0)
        g2 = xp.take(f2, idx, axis=0)

        # flat layers use the lower level
        d = t2 - t1
        nonzero = xp.abs(d) > 0
        ratio = xp.where(nonzero, (t0 - t1) / xp.where(nonzero, d, one), zero)
        value = (1.0 - ratio) * g1 + ratio * g2

        undefined = ~found
        if folding_mode == "undef_fold":
            undefined = undefined | (xp.sum(xp.astype(mask, xp.int64), axis=0) > 1)

        res.append(xp.astype(xp.where(undefined, nan, value), out_dtype))

    out = xp.reshape(xp.stack(res, axis=0), (ntarget,) + other_shape)
    return xp.moveaxis(out, 0, vertical_dim)
