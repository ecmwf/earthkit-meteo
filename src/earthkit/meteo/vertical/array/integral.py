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
from typing import Any

from earthkit.utils.array import array_namespace
from numpy.typing import ArrayLike

from earthkit.meteo import constants

__all__ = ["vertical_integral_pressure", "vertical_integral_height"]


def _vertical_axis(xp: Any, data: ArrayLike, vertical_dim: int) -> int:
    """Return the non-negative position of the vertical axis of ``data``."""
    ndim = data.ndim
    if not -ndim <= vertical_dim < ndim:
        # let the array namespace raise its own out-of-bounds error
        xp.moveaxis(data, vertical_dim, 0)
        raise ValueError(f"axis {vertical_dim} is out of bounds for array of dimension {ndim}")
    return vertical_dim % ndim


def _vertical_slice(arr: ArrayLike, axis: int, start: int | None, stop: int | None) -> ArrayLike:
    """Return ``arr[start:stop]`` along ``axis`` (a view, keeping all the dimensions)."""
    return arr[(slice(None),) * axis + (slice(start, stop),)]


def _vertical_array(xp: Any, arr: ArrayLike, data_shape: tuple, axis: int, vertical_dim: int, name: str) -> ArrayLike:
    """Return ``arr`` with the dimensionality of the data and the vertical axis at ``axis``.

    ``data_shape`` is the shape of the data and ``axis`` the position of its vertical
    axis. ``arr`` is either 1D, in which case singleton dimensions are added to get the
    same number of dimensions as the data, or it has the same number of dimensions as the
    data with the vertical axis at ``vertical_dim`` and all the other dimensions
    singleton or matching those of the data. The array is never copied.
    """
    ndim = len(data_shape)
    arr = xp.asarray(arr)
    shape = arr.shape
    if arr.ndim == 1:
        return xp.reshape(arr, (1,) * axis + (shape[0],) + (1,) * (ndim - axis - 1))

    if arr.ndim != ndim:
        raise ValueError(
            f'"{name}" must be 1D or have the same number of dimensions as "data" ({ndim}). Found {name}.shape={shape}.'
        )

    # the shape of the data with the vertical axis first
    moved_shape = (data_shape[axis],) + tuple(data_shape[:axis]) + tuple(data_shape[axis + 1 :])
    others = tuple(shape[:axis]) + tuple(shape[axis + 1 :])
    if any(s != 1 and s != d for s, d in zip(others, moved_shape[1:])):
        raise ValueError(
            f'"{name}" with shape {shape} is not compatible with "data" with shape {moved_shape}. '
            f'The vertical axis must be at "vertical_dim"={vertical_dim} and all the other dimensions '
            "must be singleton or match those of the data."
        )
    return arr


def _vertical_coordinate(
    xp: Any, x: ArrayLike, data_shape: tuple, axis: int, vertical_dim: int, name: str
) -> tuple[ArrayLike, bool]:
    """Validate the vertical coordinate ``x`` and return it with the type of its values.

    ``x`` holds the coordinate values either on the data levels (``N`` values along the
    vertical axis, returned flag ``False``) or on the layer interfaces (``N + 1`` values,
    returned flag ``True``), as a 1D array or in the shape of the data (see
    :func:`_vertical_array`). The returned array has the dimensionality of the data.
    """
    nlev = data_shape[axis]
    x = _vertical_array(xp, x, data_shape, axis, vertical_dim, name)
    nx = x.shape[axis]

    if nx == nlev + 1:
        return x, True

    if nx != nlev:
        raise ValueError(
            f'Inconsistent number of levels: "{name}" has {nx} value(s) along the vertical axis, '
            f"but data has {nlev} level(s). It must contain {nlev} values (on the data levels) or "
            f"{nlev + 1} values (on the layer interfaces)."
        )

    if nlev < 2:
        raise ValueError(
            f'At least two levels are needed to integrate over "{name}" given on the data levels. Found '
            f"{nlev} level(s). Pass the {nlev + 1} layer interface values instead."
        )
    return x, False


def _vertical_sum(
    xp: Any, data: ArrayLike, x: ArrayLike, interfaces: bool, rho: ArrayLike | None, axis: int
) -> ArrayLike:
    """Sum ``data * rho * w`` along ``axis``, where ``w`` are the integration weights of ``x``.

    ``x`` and ``rho`` have the dimensionality of ``data`` and ``x`` is as returned by
    :func:`_vertical_coordinate`. ``rho`` is optional and is applied to the data before
    the weights.

    With level coordinates the trapezoidal rule is used: the weight of level ``i`` is
    ``abs(x[i + 1] - x[i - 1]) / 2`` with half weights ``abs(x[1] - x[0]) / 2`` and
    ``abs(x[-1] - x[-2]) / 2`` at the ends. With interface coordinates the weight of level
    ``k`` is the exact thickness of the layer between interfaces ``k`` and ``k + 1``:
    ``abs(x[k + 1] - x[k])``. The absolute differences make the direction of the
    coordinate irrelevant, but ``x`` must be monotonic along the vertical.

    The weights are always computed from differences of the coordinate values, never
    from layer midpoints: the midpoints of large values (e.g. ``1e8``) are rounded
    before they are subtracted, which cancels the layer thicknesses. The result is the
    same for all the representations of the coordinate (1D, singleton dimensions or
    same shape as the data).

    When the coordinate is the same for all the columns (all its dimensions but the
    vertical one are singleton) the weights are small and are built directly. Otherwise
    the weights would be as large as the data and the passes over such arrays are
    avoided: the weights are never concatenated or moved. The interior levels of the
    trapezoidal rule are summed first and the end levels are added next. The factor
    ``0.5`` is always applied to the weights, before the products with the data, so that
    the products and sums cannot overflow when the result is representable. The vertical
    axis is never moved.

    Integer and bool ``data`` and coordinates are converted to float64 before any
    arithmetic (the same policy as the interpolation functions): unsigned integer
    coordinates would wrap around in the weight differences and integer data could be
    truncated in the products and sums. Float and complex dtypes are kept as they are.
    """
    # integer (e.g. unsigned) data and coordinates must give floating point values and
    # weights before the differences and the products below
    if bool(xp.isdtype(data.dtype, ("integral", "bool"))):
        data = xp.astype(data, xp.float64)

    if rho is not None:
        data = data * rho

    if bool(xp.isdtype(x.dtype, ("integral", "bool"))):
        x = xp.astype(x, xp.float64)

    if interfaces:
        w = xp.abs(_vertical_slice(x, axis, 1, None) - _vertical_slice(x, axis, None, -1))
        return xp.sum(data * w, axis=axis)

    nlev = data.shape[axis]
    # the factor 0.5 is applied to the weights, before the products with the data, so that
    # the products and the sums cannot overflow when the result is representable
    w_first = 0.5 * xp.abs(_vertical_slice(x, axis, 1, 2) - _vertical_slice(x, axis, 0, 1))
    w_last = 0.5 * xp.abs(_vertical_slice(x, axis, -1, None) - _vertical_slice(x, axis, -2, -1))
    w_int = None
    if nlev > 2:
        w_int = 0.5 * xp.abs(_vertical_slice(x, axis, 2, None) - _vertical_slice(x, axis, None, -2))

    if prod(x.shape) == x.shape[axis]:
        # the coordinate is the same everywhere: the weights are cheap to build
        parts = (w_first, w_last) if w_int is None else (w_first, w_int, w_last)
        w = xp.concatenate(parts, axis=axis)
        return xp.sum(data * w, axis=axis)

    res = xp.sum(
        _vertical_slice(data, axis, 0, 1) * w_first + _vertical_slice(data, axis, -1, None) * w_last,
        axis=axis,
    )
    if w_int is not None:
        res = res + xp.sum(_vertical_slice(data, axis, 1, -1) * w_int, axis=axis)
    return res


def vertical_integral_pressure(data: ArrayLike, p: ArrayLike, vertical_dim: int = 0) -> ArrayLike:
    r"""Integrate data over pressure.

    *New in version 1.4.0*

    Computes the integral of ``data`` along the axis defined by ``vertical_dim``:

    .. math::

        I = \frac{1}{g} \int_{p_{top}}^{p_{bot}} f \, dp

    where :math:`f` are the data values, :math:`p` is the pressure (Pa) and :math:`g` is
    the gravitational acceleration on the surface of the Earth (see
    :py:attr:`earthkit.meteo.constants.g`). All quantities are in SI units.

    Parameters
    ----------
    data : ArrayLike
        Data to be integrated. The axis corresponding to the vertical coordinate is
        defined by ``vertical_dim``.
    p : ArrayLike
        Pressure (Pa), either on the data levels (:math:`N` values along the vertical)
        or on the layer interfaces (:math:`N + 1` values), where :math:`N` is the number
        of vertical levels of ``data``. Either a 1D array or an array with the same
        number of dimensions as ``data`` with the vertical axis at ``vertical_dim`` and
        all the other dimensions singleton or matching those of ``data``. When interfaces
        are given, the data level :math:`k` lies between interface :math:`k` and
        interface :math:`k + 1`, in the same order as ``data``. The values must be
        monotonic along the vertical axis, in either direction; they are neither checked
        nor reordered, because the absolute differences make the direction irrelevant.
        See Notes for the integration schemes.
    vertical_dim : int
        Axis corresponding to the vertical coordinate in ``data`` and in ``p``. Default
        is 0 (first axis).

    Returns
    -------
    ArrayLike
        The vertically integrated data. The shape is the shape of ``data`` with the
        vertical axis removed. NaN values in the input propagate to the output. Integer
        (also unsigned) and bool ``data``, ``p`` values are computed in float64.

    Raises
    ------
    ValueError
        If the number of vertical values of ``p`` is neither :math:`N` nor :math:`N + 1`,
        if the shape of ``p`` is incompatible with the shape of ``data`` or if the level
        coordinates contain fewer than two levels.

    See Also
    --------
    vertical_integral_height
    pressure_on_hybrid_levels

    Notes
    -----
    With the hydrostatic relation, :math:`dp = -\rho g \, dz` (:math:`\rho` is the air
    density), the integral above is the mass-weighted integral :math:`\int \rho f \, dz`.
    The :math:`1/g` form is therefore valid only for a pressure coordinate under
    hydrostatic balance. Otherwise use :func:`vertical_integral_height` with the density
    given in ``rho``.

    When ``p`` contains the :math:`N` level values the trapezoidal rule is used between
    the first and the last level:

    .. math::

        I = \frac{1}{g} \sum_{i=1}^{N} w_i f_i \ , \qquad w_i = \frac{| p_{i+1} - p_{i-1} |}{2}

    with the half weights :math:`w_1 = | p_2 - p_1 | / 2` and
    :math:`w_N = | p_N - p_{N-1} | / 2` at the ends. It requires :math:`N \geq 2`. The
    column is not extended to the surface or to the top of the atmosphere: only the layer
    between the outermost levels is integrated.

    When ``p`` contains the :math:`N + 1` interface values the exact layer thicknesses
    are used:

    .. math::

        I = \frac{1}{g} \sum_{k=1}^{N} f_k \, | p_{k+1/2} - p_{k-1/2} |

    This form is exact for layer-constant values (or when ``data`` holds layer means),
    not for arbitrary fields. It is the natural form for the IFS hybrid (model) levels.
    The interface pressures of all the levels are computed with::

        p_half = pressure_on_hybrid_levels(sp, A, B, output="half")

    and the ones enveloping a subset of the full levels with::

        _, p_half = pressure_on_hybrid_levels(sp, A, B, levels=levels, output=("full", "half"))

    which returns the :math:`N + 1` interfaces ordered like ``levels`` (e.g. full levels
    ``[2, 3, 4]`` give interfaces ``[1, 2, 3, 4]`` and full levels ``[4, 3, 2]`` give
    ``[4, 3, 2, 1]``). Note that ``levels=..., output="half"`` interprets ``levels`` as
    half-level numbers and returns only :math:`N` values. Both outputs have the vertical
    axis first, as the default ``vertical_dim=0`` expects.
    """
    xp = array_namespace(data, p)
    data = xp.asarray(data)
    axis = _vertical_axis(xp, data, vertical_dim)
    p, interfaces = _vertical_coordinate(xp, p, data.shape, axis, vertical_dim, "p")
    return _vertical_sum(xp, data, p, interfaces, None, axis) / constants.g


def vertical_integral_height(
    data: ArrayLike, h: ArrayLike, rho: ArrayLike | None = None, vertical_dim: int = 0
) -> ArrayLike:
    r"""Integrate data over geometric height.

    *New in version 1.4.0*

    Computes the integral of ``data`` along the axis defined by ``vertical_dim``.
    Without ``rho``:

    .. math::

        I = \int_{z_{bot}}^{z_{top}} f \, dz

    and with ``rho`` the mass-weighted integral:

    .. math::

        I = \int_{z_{bot}}^{z_{top}} \rho f \, dz

    where :math:`f` are the data values, :math:`z` is the geometric height (m) and
    :math:`\rho` is the air density (kg m-3). All quantities are in SI units.

    Parameters
    ----------
    data : ArrayLike
        Data to be integrated. The axis corresponding to the vertical coordinate is
        defined by ``vertical_dim``.
    h : ArrayLike
        Geometric height (m), either on the data levels (:math:`N` values along the
        vertical) or on the layer interfaces (:math:`N + 1` values), where :math:`N` is
        the number of vertical levels of ``data``. Either a 1D array or an array with the
        same number of dimensions as ``data`` with the vertical axis at ``vertical_dim``
        and all the other dimensions singleton or matching those of ``data``. When
        interfaces are given, the data level :math:`k` lies between interface :math:`k`
        and interface :math:`k + 1`, in the same order as ``data``. The values must be
        monotonic along the vertical axis, in either direction; they are neither checked
        nor reordered, because the absolute differences make the direction irrelevant.
        See Notes for the integration schemes.
    rho : ArrayLike | None
        Air density (kg m-3) on the data levels: a 1D array with :math:`N` values or an
        array in the shape of ``data``, defined the same way as ``h`` but only on the
        :math:`N` data levels. When None (default) the plain integral :math:`\int f dz`
        is computed.
    vertical_dim : int
        Axis corresponding to the vertical coordinate in ``data``, ``h`` and ``rho``.
        Default is 0 (first axis).

    Returns
    -------
    ArrayLike
        The vertically integrated data. The shape is the shape of ``data`` with the
        vertical axis removed. NaN values in the input propagate to the output. Integer
        (also unsigned) and bool ``data`` and ``h`` values are computed in float64.

    Raises
    ------
    ValueError
        If the number of vertical values of ``h`` is neither :math:`N` nor :math:`N + 1`,
        if ``rho`` is not defined on the :math:`N` data levels, if the shape of ``h`` or
        ``rho`` is incompatible with the shape of ``data`` or if the level coordinates
        contain fewer than two levels.

    See Also
    --------
    vertical_integral_pressure

    Notes
    -----
    No hydrostatic assumption is made and the gravitational acceleration is not used:
    the mass-weighted integral is computed directly from the density given in ``rho`` by
    applying the weights described below to the product :math:`\rho f`. With interface
    coordinates the result is exact only when :math:`\rho` and ``data`` are constant
    within each layer, or when their product :math:`\rho_k f_k` equals the layer mean of
    :math:`\rho f`. Separate layer means of :math:`\rho` and :math:`f` are not enough,
    because the mean of a product generally differs from the product of the means.

    When ``h`` contains the :math:`N` level values the trapezoidal rule is used between
    the first and the last level:

    .. math::

        I = \sum_{i=1}^{N} w_i f_i \ , \qquad w_i = \frac{| h_{i+1} - h_{i-1} |}{2}

    with the half weights :math:`w_1 = | h_2 - h_1 | / 2` and
    :math:`w_N = | h_N - h_{N-1} | / 2` at the ends. It requires :math:`N \geq 2`. The
    column is not extended to the surface or to the top of the atmosphere: only the layer
    between the outermost levels is integrated.

    When ``h`` contains the :math:`N + 1` interface values the exact layer thicknesses
    are used:

    .. math::

        I = \sum_{k=1}^{N} f_k \, | h_{k+1/2} - h_{k-1/2} |

    This form is exact for layer-constant values (or, without ``rho``, when ``data`` holds
    layer means), not for arbitrary fields.
    """
    xp = array_namespace(data, h, rho)
    data = xp.asarray(data)
    axis = _vertical_axis(xp, data, vertical_dim)
    h, interfaces = _vertical_coordinate(xp, h, data.shape, axis, vertical_dim, "h")

    if rho is not None:
        rho = _vertical_array(xp, rho, data.shape, axis, vertical_dim, "rho")
        if rho.shape[axis] != data.shape[axis]:
            raise ValueError(
                f'Inconsistent number of levels: "rho" has {rho.shape[axis]} value(s) along the vertical axis, '
                f"but data has {data.shape[axis]} level(s). It must be defined on the data levels."
            )

    return _vertical_sum(xp, data, h, interfaces, rho, axis)
