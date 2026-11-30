# (C) Copyright 2021 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

from __future__ import annotations

from typing import (
    TYPE_CHECKING,
    Any,  # noqa: F401
    Literal,
    TypeAlias,
    overload,
)

from earthkit.meteo import constants
from earthkit.meteo.utils.decorators import dispatch

if TYPE_CHECKING:
    import xarray  # type: ignore[import]
    from earthkit.data import Field, FieldList  # type: ignore[import]

ArrayLike: TypeAlias = Any


@overload
def geopotential_height_from_geopotential(z: "ArrayLike") -> "ArrayLike": ...


@overload
def geopotential_height_from_geopotential(z: "xarray.DataArray") -> "xarray.DataArray": ...


@overload
def geopotential_height_from_geopotential(z: "FieldList") -> "FieldList": ...


def geopotential_height_from_geopotential(
    z: "ArrayLike | xarray.DataArray | FieldList",
) -> "ArrayLike | xarray.DataArray | FieldList":
    r"""Compute geopotential height from geopotential.

    Parameters
    ----------
    z : array-like | xarray.DataArray | FieldList
        Geopotential (m2/s2).

    Returns
    -------
    array-like | xarray.DataArray | FieldList
        Geopotential height (m).


    The computation is based on the following definition:

    .. math::

        gh = \frac{z}{g}

    where :math:`g` is the gravitational acceleration on the surface of the Earth
    (see :data:`earthkit.meteo.constants.g`).


    Implementations
    ---------------
    :func:`geopotential_height_from_geopotential` calls one of the following implementations
    depending on the type of the input arguments:

    - :py:meth:`earthkit.meteo.vertical.array.geopotential_height_from_geopotential` for array-like
    - :py:meth:`earthkit.meteo.vertical.xarray.geopotential_height_from_geopotential` for xarray.DataArray
    - :py:meth:`earthkit.meteo.vertical.fieldlist.geopotential_height_from_geopotential` for FieldList

    The function returns an object of the same type as the input arguments.
    """
    return dispatch(geopotential_height_from_geopotential, array=True)(z)


@overload
def geopotential_from_geopotential_height(gh: "ArrayLike") -> "ArrayLike": ...


@overload
def geopotential_from_geopotential_height(gh: "xarray.DataArray") -> "xarray.DataArray": ...


@overload
def geopotential_from_geopotential_height(gh: "FieldList") -> "FieldList": ...


def geopotential_from_geopotential_height(
    gh: "ArrayLike | xarray.DataArray | FieldList",
) -> "ArrayLike | xarray.DataArray | FieldList":
    r"""Compute geopotential from geopotential height.

    Parameters
    ----------
    gh : array-like | xarray.DataArray | FieldList
        Geopotential height (m).

    Returns
    -------
    array-like | xarray.DataArray | FieldList
        Geopotential (m2/s2).


    The computation is based on the following definition:

    .. math::

        z = gh \cdot g

    where :math:`g` is the gravitational acceleration on the surface of the Earth
    (see :data:`earthkit.meteo.constants.g`).


    Implementations
    ---------------
    :func:`geopotential_from_geopotential_height` calls one of the following implementations
    depending on the type of the input arguments:

    - :py:meth:`earthkit.meteo.vertical.array.geopotential_from_geopotential_height` for array-like
    - :py:meth:`earthkit.meteo.vertical.xarray.geopotential_from_geopotential_height` for xarray.DataArray
    - :py:meth:`earthkit.meteo.vertical.fieldlist.geopotential_from_geopotential_height` for FieldList

    The function returns an object of the same type as the input arguments.
    """
    return dispatch(geopotential_from_geopotential_height, array=True)(gh)


@overload
def geopotential_height_from_geometric_height(
    h: "ArrayLike",
    R_earth: float = constants.R_earth,
) -> "ArrayLike": ...


@overload
def geopotential_height_from_geometric_height(
    h: "xarray.DataArray",
    R_earth: float = constants.R_earth,
) -> "xarray.DataArray": ...


@overload
def geopotential_height_from_geometric_height(
    h: "FieldList",
    R_earth: float = constants.R_earth,
) -> "FieldList": ...


def geopotential_height_from_geometric_height(
    h: "ArrayLike | xarray.DataArray | FieldList",
    R_earth: float = constants.R_earth,
) -> "ArrayLike | xarray.DataArray | FieldList":
    r"""Compute the geopotential height from geometric height.

    Parameters
    ----------
    h : array-like | xarray.DataArray | FieldList
        Geometric height with respect to sea level (m).
    R_earth : float, optional
        Average radius of the Earth (m). Default is :data:`earthkit.meteo.constants.R_earth`.

    Returns
    -------
    array-like | xarray.DataArray | FieldList
        Geopotential height (m).


    The computation is based on the following formula:

    .. math::

        gh = \frac{h \cdot R_{earth}}{R_{earth} + h}

    where :math:`R_{earth}` is the average radius of the Earth
    (see :data:`earthkit.meteo.constants.R_earth`).


    Implementations
    ---------------
    :func:`geopotential_height_from_geometric_height` calls one of the following implementations
    depending on the type of the input arguments:

    - :py:meth:`earthkit.meteo.vertical.array.geopotential_height_from_geometric_height` for array-like
    - :py:meth:`earthkit.meteo.vertical.xarray.geopotential_height_from_geometric_height` for xarray.DataArray
    - :py:meth:`earthkit.meteo.vertical.fieldlist.geopotential_height_from_geometric_height` for FieldList

    The function returns an object of the same type as the input arguments.
    """
    return dispatch(geopotential_height_from_geometric_height, array=True)(h, R_earth=R_earth)


@overload
def geopotential_from_geometric_height(
    h: "ArrayLike",
    R_earth: float = constants.R_earth,
) -> "ArrayLike": ...


@overload
def geopotential_from_geometric_height(
    h: "xarray.DataArray",
    R_earth: float = constants.R_earth,
) -> "xarray.DataArray": ...


@overload
def geopotential_from_geometric_height(
    h: "FieldList",
    R_earth: float = constants.R_earth,
) -> "FieldList": ...


def geopotential_from_geometric_height(
    h: "ArrayLike | xarray.DataArray | FieldList",
    R_earth: float = constants.R_earth,
) -> "ArrayLike | xarray.DataArray | FieldList":
    r"""Compute the geopotential from geometric height.

    Parameters
    ----------
    h : array-like | xarray.DataArray | FieldList
        Geometric height with respect to sea level (m).
    R_earth : float, optional
        Average radius of the Earth (m). Default is :data:`earthkit.meteo.constants.R_earth`.

    Returns
    -------
    array-like | xarray.DataArray | FieldList
        Geopotential (m2/s2).


    The computation is based on the following formula:

    .. math::

        z = \frac{h \cdot g \cdot R_{earth}}{R_{earth} + h}

    where

    - :math:`R_{earth}` is the average radius of the Earth
      (see :data:`earthkit.meteo.constants.R_earth`)
    - :math:`g` is the gravitational acceleration on the surface of the Earth
      (see :data:`earthkit.meteo.constants.g`)


    Implementations
    ---------------
    :func:`geopotential_from_geometric_height` calls one of the following implementations
    depending on the type of the input arguments:

    - :py:meth:`earthkit.meteo.vertical.array.geopotential_from_geometric_height` for array-like
    - :py:meth:`earthkit.meteo.vertical.xarray.geopotential_from_geometric_height` for xarray.DataArray
    - :py:meth:`earthkit.meteo.vertical.fieldlist.geopotential_from_geometric_height` for FieldList

    The function returns an object of the same type as the input arguments.
    """
    return dispatch(geopotential_from_geometric_height, array=True)(h, R_earth=R_earth)


@overload
def geometric_height_from_geopotential_height(
    gh: "ArrayLike",
    R_earth: float = constants.R_earth,
) -> "ArrayLike": ...


@overload
def geometric_height_from_geopotential_height(
    gh: "xarray.DataArray",
    R_earth: float = constants.R_earth,
) -> "xarray.DataArray": ...


@overload
def geometric_height_from_geopotential_height(
    gh: "FieldList",
    R_earth: float = constants.R_earth,
) -> "FieldList": ...


def geometric_height_from_geopotential_height(
    gh: "ArrayLike | xarray.DataArray | FieldList",
    R_earth: float = constants.R_earth,
) -> "ArrayLike | xarray.DataArray | FieldList":
    r"""Compute the geometric height from geopotential height.

    Parameters
    ----------
    gh : array-like | xarray.DataArray | FieldList
        Geopotential height (m).
    R_earth : float, optional
        Average radius of the Earth (m). Default is :data:`earthkit.meteo.constants.R_earth`.

    Returns
    -------
    array-like | xarray.DataArray | FieldList
        Geometric height (m).


    The computation is based on the following formula:

    .. math::

        h = \frac{R_{earth} \cdot gh}{R_{earth} - gh}

    where :math:`R_{earth}` is the average radius of the Earth
    (see :data:`earthkit.meteo.constants.R_earth`).


    Implementations
    ---------------
    :func:`geometric_height_from_geopotential_height` calls one of the following implementations
    depending on the type of the input arguments:

    - :py:meth:`earthkit.meteo.vertical.array.geometric_height_from_geopotential_height` for array-like
    - :py:meth:`earthkit.meteo.vertical.xarray.geometric_height_from_geopotential_height` for xarray.DataArray
    - :py:meth:`earthkit.meteo.vertical.fieldlist.geometric_height_from_geopotential_height` for FieldList

    The function returns an object of the same type as the input arguments.
    """
    return dispatch(geometric_height_from_geopotential_height, array=True)(gh, R_earth=R_earth)


@overload
def geometric_height_from_geopotential(
    z: "ArrayLike",
    R_earth: float = constants.R_earth,
) -> "ArrayLike": ...


@overload
def geometric_height_from_geopotential(
    z: "xarray.DataArray",
    R_earth: float = constants.R_earth,
) -> "xarray.DataArray": ...


@overload
def geometric_height_from_geopotential(
    z: "FieldList",
    R_earth: float = constants.R_earth,
) -> "FieldList": ...


def geometric_height_from_geopotential(
    z: "ArrayLike | xarray.DataArray | FieldList",
    R_earth: float = constants.R_earth,
) -> "ArrayLike | xarray.DataArray | FieldList":
    r"""Compute the geometric height from geopotential.

    Parameters
    ----------
    z : array-like | xarray.DataArray | FieldList
        Geopotential (m2/s2).
    R_earth : float, optional
        Average radius of the Earth (m). Default is :data:`earthkit.meteo.constants.R_earth`.

    Returns
    -------
    array-like | xarray.DataArray | FieldList
        Geometric height (m).


    The computation is based on the following formula:

    .. math::

        h = \frac{R_{earth} \cdot \frac{z}{g}}{R_{earth} - \frac{z}{g}}

    where

    - :math:`R_{earth}` is the average radius of the Earth
      (see :data:`earthkit.meteo.constants.R_earth`)
    - :math:`g` is the gravitational acceleration on the surface of the Earth
      (see :data:`earthkit.meteo.constants.g`)


    Implementations
    ---------------
    :func:`geometric_height_from_geopotential` calls one of the following implementations
    depending on the type of the input arguments:

    - :py:meth:`earthkit.meteo.vertical.array.geometric_height_from_geopotential` for array-like
    - :py:meth:`earthkit.meteo.vertical.xarray.geometric_height_from_geopotential` for xarray.DataArray
    - :py:meth:`earthkit.meteo.vertical.fieldlist.geometric_height_from_geopotential` for FieldList

    The function returns an object of the same type as the input arguments.
    """
    return dispatch(geometric_height_from_geopotential, array=True)(z, R_earth=R_earth)


# TODO: figure out to handle this case gracefully
def hybrid_level_parameters(n_levels: int, model: str = "ifs") -> "tuple[ArrayLike, ArrayLike]":
    r"""Get the A and B coefficients of hybrid levels for a given model configuration.

    Parameters
    ----------
    n_levels : int
        Number of (full) hybrid levels. Currently only ``n_levels`` 91 and 137 are supported.
    model : str, optional
        Model name. Default is ``"ifs"``. Currently only ``"ifs"`` is supported.

    Returns
    -------
    tuple[array-like, array-like]
        A tuple ``(A, B)`` of 1D arrays of length ``n_levels + 1`` containing the A and B
        coefficients on the hybrid half-levels.


    Notes
    -----
    The A and B coefficients are not unique; in theory there can be multiple definitions for a
    given number of levels and model. :func:`hybrid_level_parameters` returns the most typical
    set of coefficients used.


    Implementations
    ---------------
    :func:`hybrid_level_parameters` calls the following implementation:

    - :py:meth:`earthkit.meteo.vertical.array.hybrid_level_parameters` for array-like
    """
    from earthkit.meteo.vertical.array import hybrid

    return hybrid.hybrid_level_parameters(n_levels, model=model)


@overload
def pressure_on_hybrid_levels(
    sp: "ArrayLike",
    A: "ArrayLike",
    B: "ArrayLike",
    levels: "ArrayLike | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    output: "Literal['full', 'half', 'delta', 'alpha', 'level'] | list | tuple" = "full",
    vertical_dim: int = 0,
) -> "ArrayLike | tuple[ArrayLike, ...]": ...


@overload
def pressure_on_hybrid_levels(
    sp: "FieldList",
    A: "ArrayLike | None" = None,
    B: "ArrayLike | None" = None,
    levels: "ArrayLike | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    output: "Literal['full', 'half', 'delta', 'alpha'] | list | tuple" = "full",
) -> "FieldList | tuple[FieldList, ...]": ...


def pressure_on_hybrid_levels(
    sp: "ArrayLike | FieldList",
    A: "ArrayLike | None" = None,
    B: "ArrayLike | None" = None,
    levels: "ArrayLike | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    output: "str | list | tuple" = "full",
    vertical_dim: int = 0,
) -> "ArrayLike | tuple[ArrayLike, ...] | FieldList | tuple[FieldList, ...]":
    r"""Compute pressure and related parameters on hybrid (IFS model) levels.

    Parameters
    ----------
    sp : array-like | FieldList
        Surface pressure (Pa). See the concrete implementations for details.
    A : array-like | None
        A-coefficients defining the hybrid levels. Must contain all the half-levels
        in ascending order with respect to the model level number (from the top of the
        atmosphere toward the surface). If the total number of (full) model levels
        is :math:`NLEV`, ``A`` must contain :math:`NLEV+1` values, one for each
        half-level. See [IFS-CY49R1-Dynamics]_ Chapter 2, Section 2.2.1. for
        details. Can be None for FieldList/Field input if the coefficients can be
        resolved from the metadata of ``sp``.
    B : array-like | None
        B-coefficients defining the hybrid levels. Must contain all the half-levels
        in ascending order with respect to the model level number. Must have the same
        size and ordering as ``A``.
        See [IFS-CY49R1-Dynamics]_ Chapter 2, Section 2.2.1. for details.
        Can be None for FieldList/Field input if the coefficients can be
        resolved from metadata of ``sp``.
    levels : array-like | None, default=None
        Specify the hybrid full-levels to return. Must be contiguous range of levels in
        either ascending or descending order. Following the
        IFS convention model level numbering starts at 1 at the top of the atmosphere
        and increasing toward the surface.  If None (default), all the levels are
        returned in the order defined by the A and B coefficients (i.e. ascending order
        with respect to the model level number). If only half-levels are requested in ``output``
        the ``levels`` are interpreted as half-level numbers (so 0 is a valid half-level
        number corresponding to the top of the atmosphere).
    alpha_top : {"ifs", "arpege"}, default="ifs"
        Option to initialise alpha at the top of the model atmosphere. Possible values are
        ``"ifs"`` (default) and ``"arpege"``.
        See :func:`earthkit.meteo.vertical.array.pressure_on_hybrid_levels`
        for details.
    output : str | list | tuple, default="full"
        Output data to return. See the concrete implementations for details.
    vertical_dim : int, default=0
        Axis corresponding to the vertical coordinate in the output arrays. Default is 0.
        This keyword argument is not supported when the input data is FieldList.

    Returns
    -------
    array-like | tuple[array-like, ...] | FieldList | tuple[FieldList, ...]
        See the concrete implementations for details.


    See Also
    --------
    hybrid_level_parameters
    relative_geopotential_thickness_on_hybrid_levels


    Implementations
    ---------------
    :func:`pressure_on_hybrid_levels` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.vertical.array.pressure_on_hybrid_levels` for array-like
    - :py:meth:`earthkit.meteo.vertical.fieldlist.pressure_on_hybrid_levels` for FieldList/Field

    The function returns an object of the same type as the input arguments.
    """
    _kwargs = dict(A=A, B=B, levels=levels, alpha_top=alpha_top, output=output)
    if vertical_dim != 0:
        _kwargs["vertical_dim"] = vertical_dim

    return dispatch(pressure_on_hybrid_levels, xarray=False, fieldlist=True, array=True)(sp, **_kwargs)


@overload
def relative_geopotential_thickness_on_hybrid_levels(
    t: "ArrayLike",
    q: "ArrayLike",
    sp: "ArrayLike",
    A: "ArrayLike",
    B: "ArrayLike",
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    vertical_dim: int = 0,
) -> "ArrayLike": ...


@overload
def relative_geopotential_thickness_on_hybrid_levels(
    t: "FieldList",
    q: "FieldList",
    sp: "FieldList",
    A: "ArrayLike | None" = None,
    B: "ArrayLike | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
) -> "FieldList": ...


def relative_geopotential_thickness_on_hybrid_levels(
    t: "ArrayLike | FieldList",
    q: "ArrayLike | FieldList",
    sp: "ArrayLike |  FieldList",
    A: "ArrayLike | None" = None,
    B: "ArrayLike | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    vertical_dim: int = 0,
) -> "ArrayLike | FieldList":
    r"""Compute the geopotential thickness between the surface and hybrid full-levels.

    Parameters
    ----------
    t : array-like | FieldList
        Temperature on hybrid full-levels (K). See the concrete implementations for details.
    q : array-like | FieldList
        Specific humidity on hybrid full-levels (kg/kg). Must have the same shape, level
        range and order as ``t``.
    sp : array-like | FieldList
        Surface pressure (Pa). See the concrete implementations for details.
    A : array-like | None
        A-coefficients defining the hybrid levels. Must contain all the half-levels
        in ascending order with respect to the model level number.
        Can be None for FieldList/Field input if the coefficients can be
        resolved from the metadata of ``sp``.
    B : array-like | None, optional
        B-coefficients defining the hybrid levels. Must have the same size as ``A``.
        Can be None for FieldList/Field input if the coefficients can be
        resolved from the metadata of ``sp``.
    alpha_top : {"ifs", "arpege"}, default="ifs"
        Option to initialise alpha at the top of the model atmosphere. Default is ``"ifs"``.
        See :func:`pressure_on_hybrid_levels` for details.
    vertical_dim : int, default=0
        Axis corresponding to the vertical coordinate in the input and output arrays.
        Default is 0. This keyword argument is not supported when the input data is FieldList.

    Returns
    -------
    array-like | FieldList
        Geopotential thickness (m2/s2) between the surface and hybrid full-levels. The axis
        corresponding to the vertical coordinate is defined by ``vertical_dim``.


    See Also
    --------
    pressure_on_hybrid_levels
    relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta


    Implementations
    ---------------
    :func:`relative_geopotential_thickness_on_hybrid_levels` calls one of the following
    implementations depending on the type of the input arguments:

    - :py:meth:`earthkit.meteo.vertical.array.relative_geopotential_thickness_on_hybrid_levels`
      for array-like
    - :py:meth:`earthkit.meteo.vertical.fieldlist.relative_geopotential_thickness_on_hybrid_levels`
      for FieldList

    The function returns an object of the same type as the input arguments.
    """
    _kwargs = dict(A=A, B=B, alpha_top=alpha_top)
    if vertical_dim != 0:
        _kwargs["vertical_dim"] = vertical_dim

    return dispatch(relative_geopotential_thickness_on_hybrid_levels, xarray=False, fieldlist=True, array=True)(
        t, q, sp, **_kwargs
    )


@overload
def relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta(
    t: "ArrayLike",
    q: "ArrayLike",
    alpha: "ArrayLike",
    delta: "ArrayLike",
    vertical_dim: int = 0,
) -> "ArrayLike": ...


@overload
def relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta(
    t: "FieldList",
    q: "FieldList",
    alpha: "FieldList",
    delta: "FieldList",
) -> "FieldList": ...


def relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta(
    t: "ArrayLike |  FieldList",
    q: "ArrayLike |  FieldList",
    alpha: "ArrayLike |  FieldList",
    delta: "ArrayLike |  FieldList",
    vertical_dim: int = 0,
) -> "ArrayLike | FieldList":
    r"""Compute the geopotential thickness between the surface and hybrid full-levels from
    pre-computed alpha and delta.

    Parameters
    ----------
    t : ArrayLike |  FieldList
        Temperature on hybrid full-levels (K). See the concrete implementations for details.
    q : ArrayLike |  FieldList
        Specific humidity on hybrid full-levels (kg/kg). Must have the same shape, level
        range and order as ``t``. See the concrete implementations for details.
    alpha : ArrayLike |  FieldList
        Alpha term of pressure calculations computed using :func:`pressure_on_hybrid_levels`.
        Must have the same shape, level range and order as ``t``. See the concrete implementations for details.
    delta : ArrayLike |  FieldList
        Delta term of pressure calculations computed using :func:`pressure_on_hybrid_levels`.
        Must have the same shape, level range and order as ``t``. See the concrete implementations for details.
    vertical_dim : int, optional
        Axis corresponding to the vertical coordinate in the input and output arrays.
        Default is 0. This keyword argument is not supported when the input data is FieldList.

    Returns
    -------
    array-like | FieldList
        Geopotential thickness (m2/s2) between the surface and hybrid full-levels.
        See the concrete implementations for details.


    See Also
    --------
    pressure_on_hybrid_levels
    relative_geopotential_thickness_on_hybrid_levels


    Implementations
    ---------------
    :func:`relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta` calls one of the
    following implementations depending on the type of the input arguments:

    - :py:meth:`earthkit.meteo.vertical.array.relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta`
      for array-like
    - :py:meth:`earthkit.meteo.vertical.fieldlist.relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta`
      for FieldList

    The function returns an object of the same type as the input arguments.
    """
    _kwargs = dict()
    if vertical_dim != 0:
        _kwargs["vertical_dim"] = vertical_dim

    return dispatch(
        relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta,
        xarray=False,
        fieldlist=True,
        array=True,
    )(t, q, alpha, delta, **_kwargs)


@overload
def geopotential_on_hybrid_levels(
    t: "ArrayLike",
    q: "ArrayLike",
    zs: "ArrayLike",
    sp: "ArrayLike",
    A: "ArrayLike",
    B: "ArrayLike",
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    vertical_dim: int = 0,
) -> "ArrayLike": ...


@overload
def geopotential_on_hybrid_levels(
    t: "FieldList",
    q: "FieldList",
    zs: "FieldList",
    sp: "FieldList",
    A: "ArrayLike | None" = None,
    B: "ArrayLike | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
) -> "FieldList": ...


def geopotential_on_hybrid_levels(
    t: "ArrayLike | FieldList",
    q: "ArrayLike | FieldList",
    zs: "ArrayLike | FieldList",
    sp: "ArrayLike | FieldList",
    A: "ArrayLike | None" = None,
    B: "ArrayLike | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    vertical_dim: int = 0,
) -> "ArrayLike | FieldList":
    r"""Compute the geopotential on hybrid (IFS model) full-levels.

    Parameters
    ----------
    t : array-like | FieldList
        Temperature on hybrid full-levels (K). See the concrete implementations for details.
    q : array-like | FieldList
        Specific humidity on hybrid full-levels (kg/kg). Must have the same shape, level
        range and order as ``t``. See the concrete implementations for details.
    zs : array-like | FieldList
        Surface geopotential (m2/s2). See the concrete implementations for details.
    sp : array-like | FieldList
        Surface pressure (Pa). See the concrete implementations for details.
    A : array-like | None, optional
        A-coefficients defining the hybrid levels. Must contain all the half-levels
        in ascending order with respect to the model level number.
        Can be None for FieldList/Field input if the coefficients can be resolved
        from metadata (FieldList only).
    B : array-like | None, optional
        B-coefficients defining the hybrid levels. Must contain all the half-levels
        in ascending order with respect to the model level number.
        Must have the same size as ``A``.  Can be None for FieldList/Field input if
        the coefficients can be resolved from metadata (FieldList only).
    alpha_top : {"ifs", "arpege"}, optional
        Option to initialise alpha at the top of the model atmosphere. Default is ``"ifs"``.
        See :func:`earthkit.meteo.vertical.array.pressure_on_hybrid_levels`
        for details.
    vertical_dim : int, default=0
        Axis corresponding to the vertical coordinate in the input and output arrays.
        Default is 0. This keyword argument is not supported when the input data is FieldList.

    Returns
    -------
    array-like | FieldList
        Geopotential (m2/s2) on hybrid full-levels. See the concrete implementations for details.

    See Also
    --------
    pressure_on_hybrid_levels
    relative_geopotential_thickness_on_hybrid_levels


    Implementations
    ---------------
    :func:`geopotential_on_hybrid_levels` calls one of the following implementations depending
    on the type of the input arguments:

    - :py:meth:`earthkit.meteo.vertical.array.geopotential_on_hybrid_levels` for array-like
    - :py:meth:`earthkit.meteo.vertical.fieldlist.geopotential_on_hybrid_levels` for FieldList

    The function returns an object of the same type as the input arguments.
    """
    _kwargs = dict(A=A, B=B, alpha_top=alpha_top)
    if vertical_dim != 0:
        _kwargs["vertical_dim"] = vertical_dim

    return dispatch(geopotential_on_hybrid_levels, xarray=False, fieldlist=True, array=True)(t, q, zs, sp, **_kwargs)


@overload
def height_on_hybrid_levels(
    t: "ArrayLike",
    q: "ArrayLike",
    zs: "ArrayLike",
    sp: "ArrayLike",
    A: "ArrayLike",
    B: "ArrayLike",
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    vertical_dim: int = 0,
) -> "ArrayLike": ...


@overload
def height_on_hybrid_levels(
    t: "FieldList",
    q: "FieldList",
    zs: "FieldList",
    sp: "FieldList",
    A: "ArrayLike | None" = ...,
    B: "ArrayLike | None" = ...,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
) -> "FieldList": ...


def height_on_hybrid_levels(
    t: "ArrayLike | FieldList",
    q: "ArrayLike | FieldList",
    zs: "ArrayLike | FieldList",
    sp: "ArrayLike | FieldList",
    A: "ArrayLike | None" = None,
    B: "ArrayLike | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    vertical_dim: int = 0,
) -> "ArrayLike | FieldList":
    r"""Compute the height on hybrid (IFS model) full-levels.

    Parameters
    ----------
    t : ArrayLike | FieldList
        Temperature on hybrid full-levels (K). See the concrete implementations for details.
    q : ArrayLike | FieldList
        Specific humidity on hybrid full-levels (kg/kg). Must have the same shape, level
        range and order as ``t``. See the concrete implementations for details.
    zs : ArrayLike | FieldList
        Surface geopotential (m2/s2). Not used when ``h_type`` is ``"geopotential"`` and
        ``h_reference`` is ``"ground"``. See the concrete implementations for details.
    sp : ArrayLike | FieldList
        Surface pressure (Pa). See the concrete implementations for details.
    A : array-like | None, optional
        A-coefficients defining the hybrid levels. Must contain all the half-levels
        in ascending order with respect to the model level number.
        Can be None for FieldList/Field input if the coefficients can be resolved
        from metadata (FieldList only).
    B : array-like | None, optional
        B-coefficients defining the hybrid levels. Must contain all the half-levels
        in ascending order with respect to the model level number.
        Must have the same size as ``A``. Can be None for FieldList/Field input if the
        coefficients can be resolved from metadata (FieldList only).
    alpha_top : {"ifs", "arpege"}, default="ifs"
        Option to initialise alpha at the top of the model atmosphere.
        See :func:`earthkit.meteo.vertical.array.pressure_on_hybrid_levels`
        for details.
    h_type : {"geometric", "geopotential"}, default="geometric"
        Type of height to compute. Possible values are:

        - ``"geometric"``: geometric height (m) with respect to ``h_reference``
        - ``"geopotential"``: geopotential height (m) with respect to ``h_reference``

    h_reference : {"ground", "sea"}, default="ground"
        Reference level for the height calculation. Possible values are:

        - ``"ground"``: height with respect to the ground/surface level
        - ``"sea"``: height with respect to sea level

    vertical_dim : int, default=0
        Axis corresponding to the vertical coordinate in the input and output arrays.
        Default is 0. This keyword argument is not supported when the input data is FieldList.

    Returns
    -------
        array-like | FieldList
            Height (m) on hybrid full-levels with respect to ``h_reference``. The type of height
            is defined by ``h_type``. See the concrete implementations for details.

    See Also
    --------
        hybrid_level_parameters
        pressure_on_hybrid_levels
        geopotential_on_hybrid_levels
        relative_geopotential_thickness_on_hybrid_levels


    Implementations
    ---------------
    :func:`height_on_hybrid_levels` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.vertical.array.height_on_hybrid_levels` for array-like
    - :py:meth:`earthkit.meteo.vertical.fieldlist.height_on_hybrid_levels` for FieldList

    The function returns an object of the same type as the input arguments.
    """
    _kwargs = dict(A=A, B=B, alpha_top=alpha_top, h_type=h_type, h_reference=h_reference)
    if vertical_dim != 0:
        _kwargs["vertical_dim"] = vertical_dim

    return dispatch(height_on_hybrid_levels, xarray=False, fieldlist=True, array=True)(t, q, zs, sp, **_kwargs)


@overload
def interpolate_hybrid_to_pressure_levels(
    data: "ArrayLike",
    target_p: "ArrayLike",
    sp: "ArrayLike",
    A: "ArrayLike",
    B: "ArrayLike",
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: "ArrayLike | None" = None,
    aux_bottom_p: "ArrayLike | None" = None,
    aux_top_data: "ArrayLike | None" = None,
    aux_top_p: "ArrayLike | None" = None,
    vertical_dim: int = 0,
) -> "ArrayLike": ...


@overload
def interpolate_hybrid_to_pressure_levels(
    data: "FieldList",
    target_p: "ArrayLike|FieldList|Field",
    sp: "FieldList|Field",
    A: "ArrayLike | None" = None,
    B: "ArrayLike | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: "float | FieldList | Field | None" = None,
    aux_bottom_p: "float | FieldList | Field | None" = None,
    aux_top_data: "float | FieldList | Field | None" = None,
    aux_top_p: "float | FieldList | Field | None" = None,
) -> "FieldList": ...


def interpolate_hybrid_to_pressure_levels(
    data: "ArrayLike | FieldList",
    target_p: "ArrayLike | FieldList | Field",
    sp: "ArrayLike | FieldList | Field",
    A: "ArrayLike | None" = None,
    B: "ArrayLike | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: "ArrayLike | float | FieldList | Field | None" = None,
    aux_bottom_p: "ArrayLike | float | FieldList | Field | None" = None,
    aux_top_data: "ArrayLike | float | FieldList | Field | None" = None,
    aux_top_p: "ArrayLike | float | FieldList | Field | None" = None,
    vertical_dim: int = 0,
) -> "ArrayLike | FieldList":
    r"""Interpolate data from hybrid full-levels (IFS model levels) to pressure levels.

    Parameters
    ----------
    data : ArrayLike | FieldList
        Data to be interpolated. Levels must be in ascending order with respect to the model
        level number. The axis corresponding to the vertical coordinate is defined by
        ``vertical_dim``.
    target_p : ArrayLike|FieldList|Field
        Target pressure (Pa). See the concrete implementations for details.
    sp : ArrayLike|FieldList|Field
        Surface pressure (Pa). See the concrete implementations for details.
    A : ArrayLike | None, optional
        A-coefficients defining the hybrid levels. Must contain all the half-levels
        in ascending order with respect to the model level number.
        Can be None for FieldList/Field input if the coefficients can be resolved
        from metadata (FieldList only).
    B : ArrayLike | None, optional
        B-coefficients defining the hybrid levels. Must contain all the half-levels
        in ascending order with respect to the model level number.
        Must have the same size as ``A``. Can be None for FieldList/Field input if the
        coefficients can be resolved from metadata (FieldList only).
    alpha_top : {"ifs", "arpege"}, default="ifs"
        Option to initialise the alpha parameter at the top of the model atmosphere.
        See :func:`earthkit.meteo.vertical.array.pressure_on_hybrid_levels`
        for details.
    interpolation : {"linear", "log", "nearest"}, default="linear"
        Interpolation mode. Possible values:

        - ``"linear"``: linear interpolation in pressure
        - ``"log"``: linear interpolation in log-pressure
        - ``"nearest"``: nearest level interpolation

    aux_bottom_data : ArrayLike | float | FieldList | Field | None, optional
        Auxiliary data for interpolation to pressures between the bottom hybrid full-level
        and ``aux_bottom_p``. See the concrete implementations for details.
    aux_bottom_p : ArrayLike | float | FieldList | Field | None, optional
        Pressures (Pa) of ``aux_bottom_data``. See the concrete implementations for details.
    aux_top_data : ArrayLike | float | FieldList | Field | None, optional
        Auxiliary data for interpolation to pressures above the top hybrid full-level
        and below ``aux_top_p``. See the concrete implementations for details.
    aux_top_p : ArrayLike | float | FieldList | Field | None, optional
        Pressures (Pa) of ``aux_top_data``. See the concrete implementations for details.
    vertical_dim : int, default=0
        Axis corresponding to the vertical coordinate in the input and output arrays.
        Cannot be specified for FieldList/Field data. This keyword argument is not supported when
        the input data is FieldList.

    Returns
    -------
    array-like | FieldList
        Data interpolated to the target pressure. Values outside the available pressure
        range are set to nan. See the concrete implementations for details.


    See Also
    --------
    interpolate_monotonic


    Implementations
    ---------------
    :func:`interpolate_hybrid_to_pressure_levels` calls one of the following implementations
    depending on the type of the input arguments:

    - :py:meth:`earthkit.meteo.vertical.array.interpolate_hybrid_to_pressure_levels` for array-like
    - :py:meth:`earthkit.meteo.vertical.fieldlist.interpolate_hybrid_to_pressure_levels` for FieldList

    The function returns an object of the same type as the ``data`` argument.
    """
    _kawrgs = dict(
        alpha_top=alpha_top,
        interpolation=interpolation,
        aux_bottom_data=aux_bottom_data,
        aux_bottom_p=aux_bottom_p,
        aux_top_data=aux_top_data,
        aux_top_p=aux_top_p,
    )

    if vertical_dim != 0:
        _kawrgs["vertical_dim"] = vertical_dim

    return dispatch(interpolate_hybrid_to_pressure_levels, xarray=False, fieldlist=True, array=True)(
        data, target_p, sp, A, B, **_kawrgs
    )


@overload
def interpolate_hybrid_to_height_levels(
    data: "ArrayLike",
    target_h: "ArrayLike",
    t: "ArrayLike",
    q: "ArrayLike",
    za: "ArrayLike",
    sp: "ArrayLike",
    A: "ArrayLike",
    B: "ArrayLike",
    alpha_top: str = ...,
    h_type: str = ...,
    h_reference: str = ...,
    interpolation: str = ...,
    aux_bottom_data: "ArrayLike | None" = ...,
    aux_bottom_h: "ArrayLike | None" = ...,
    aux_top_data: "ArrayLike | None" = ...,
    aux_top_h: "ArrayLike | None" = ...,
    vertical_dim: int = ...,
) -> "ArrayLike": ...


@overload
def interpolate_hybrid_to_height_levels(
    data: "FieldList",
    target_h: "ArrayLike",
    t: "FieldList",
    q: "FieldList",
    za: "FieldList",
    sp: "FieldList",
    A: "ArrayLike | None" = ...,
    B: "ArrayLike | None" = ...,
    alpha_top: str = ...,
    h_type: str = ...,
    h_reference: str = ...,
    interpolation: str = ...,
    aux_bottom_data: "ArrayLike | None" = ...,
    aux_bottom_h: "ArrayLike | None" = ...,
    aux_top_data: "ArrayLike | None" = ...,
    aux_top_h: "ArrayLike | None" = ...,
) -> "FieldList": ...


def interpolate_hybrid_to_height_levels(
    data: "ArrayLike | FieldList",
    target_h: "ArrayLike",
    t: "ArrayLike | FieldList",
    q: "ArrayLike | FieldList",
    za: "ArrayLike | FieldList",
    sp: "ArrayLike | FieldList",
    A: "ArrayLike | None" = None,
    B: "ArrayLike | None" = None,
    alpha_top: str = "ifs",
    h_type: str = "geometric",
    h_reference: str = "ground",
    interpolation: str = "linear",
    aux_bottom_data: "ArrayLike | None" = None,
    aux_bottom_h: "ArrayLike | None" = None,
    aux_top_data: "ArrayLike | None" = None,
    aux_top_h: "ArrayLike | None" = None,
    vertical_dim: int = 0,
) -> "ArrayLike | FieldList":
    r"""Interpolate data from hybrid full-levels (IFS model levels) to height levels.

    Parameters
    ----------
    data : array-like | FieldList
        Data to be interpolated. Levels must be in ascending order with respect to the model
        level number. The axis corresponding to the vertical coordinate is defined by
        ``vertical_dim``.
    target_h : array-like
        Target height levels (m) to which ``data`` will be interpolated. Can be a scalar, a
        1D array, or a multidimensional array whose non-vertical axes match those of ``data``.
        The type of the height and the reference level are defined by ``h_type`` and
        ``h_reference``.
    t : array-like | FieldList
        Temperature on hybrid full-levels (K). Must have the same shape, level range and order
        as ``data``.
    q : array-like | FieldList
        Specific humidity on hybrid full-levels (kg/kg). Must have the same shape, level range
        and order as ``t``.
    za : array-like | FieldList
        Surface geopotential (m2/s2). Not used when ``h_type`` is ``"geopotential"`` and
        ``h_reference`` is ``"ground"``.
    sp : array-like | FieldList
        Surface pressure (Pa).
    A : array-like | None, optional
        A-coefficients defining the hybrid levels. If None (default), must be resolvable from
        metadata (FieldList only). See :func:`hybrid_level_parameters` for details.
    B : array-like | None, optional
        B-coefficients defining the hybrid levels. Must have the same size as ``A``. If None
        (default), must be resolvable from metadata (FieldList only).
    alpha_top : str, optional
        Option to initialise alpha at the top of the model atmosphere. Default is ``"ifs"``.
        See :func:`pressure_on_hybrid_levels` for details.
    h_type : str, optional
        Type of height. Default is ``"geometric"``. Possible values are ``"geometric"`` and
        ``"geopotential"``.
    h_reference : str, optional
        Reference level. Default is ``"ground"``. Possible values are ``"ground"`` and
        ``"sea"``.
    interpolation : str, optional
        Interpolation mode. Default is ``"linear"``. Possible values are ``"linear"``,
        ``"log"`` and ``"nearest"``.
    aux_bottom_data : array-like | None, optional
        Auxiliary data for interpolation to heights between the bottom hybrid full-level
        and ``aux_bottom_h``.
    aux_bottom_h : array-like | None, optional
        Heights (m) of ``aux_bottom_data``.
    aux_top_data : array-like | None, optional
        Auxiliary data for interpolation to heights above the top hybrid full-level and
        below ``aux_top_h``.
    aux_top_h : array-like | None, optional
        Heights (m) of ``aux_top_data``.
    vertical_dim : int, optional
        Axis corresponding to the vertical coordinate in the input and output arrays.
        Default is 0. This keyword argument is not supported when the input data is FieldList.

    Returns
    -------
    array-like | FieldList
        Data interpolated to the target height levels. Values outside the available height
        range are set to nan. The axis corresponding to the vertical coordinate is defined by
        ``vertical_dim``.


    See Also
    --------
    interpolate_monotonic


    Implementations
    ---------------
    :func:`interpolate_hybrid_to_height_levels` calls one of the following implementations
    depending on the type of the input arguments:

    - :py:meth:`earthkit.meteo.vertical.array.interpolate_hybrid_to_height_levels` for array-like
    - :py:meth:`earthkit.meteo.vertical.fieldlist.interpolate_hybrid_to_height_levels` for FieldList

    The function returns an object of the same type as the ``data`` argument.
    """
    _kwargs = dict(
        A=A,
        B=B,
        alpha_top=alpha_top,
        h_type=h_type,
        h_reference=h_reference,
        interpolation=interpolation,
        aux_bottom_data=aux_bottom_data,
        aux_bottom_h=aux_bottom_h,
        aux_top_data=aux_top_data,
        aux_top_h=aux_top_h,
    )
    if vertical_dim != 0:
        _kwargs["vertical_dim"] = vertical_dim
    return dispatch(interpolate_hybrid_to_height_levels, xarray=False, fieldlist=True, array=True)(
        data, target_h, t, q, za, sp, **_kwargs
    )


@overload
def interpolate_pressure_to_height_levels(
    data: "ArrayLike",
    target_h: "ArrayLike",
    z: "ArrayLike",
    zs: "ArrayLike",
    h_type: str = ...,
    h_reference: str = ...,
    interpolation: str = ...,
    aux_bottom_data: "ArrayLike | None" = ...,
    aux_bottom_h: "ArrayLike | None" = ...,
    aux_top_data: "ArrayLike | None" = ...,
    aux_top_h: "ArrayLike | None" = ...,
    vertical_dim: int = ...,
) -> "ArrayLike": ...


@overload
def interpolate_pressure_to_height_levels(
    data: "FieldList",
    target_h: "ArrayLike",
    z: "FieldList",
    zs: "FieldList",
    h_type: str = ...,
    h_reference: str = ...,
    interpolation: str = ...,
    aux_bottom_data: "ArrayLike | None" = ...,
    aux_bottom_h: "ArrayLike | None" = ...,
    aux_top_data: "ArrayLike | None" = ...,
    aux_top_h: "ArrayLike | None" = ...,
) -> "FieldList": ...


def interpolate_pressure_to_height_levels(
    data: "ArrayLike | FieldList",
    target_h: "ArrayLike",
    z: "ArrayLike | FieldList",
    zs: "ArrayLike | FieldList | None" = None,
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: "ArrayLike | None" = None,
    aux_bottom_h: "ArrayLike | None" = None,
    aux_top_data: "ArrayLike | None" = None,
    aux_top_h: "ArrayLike | None" = None,
    vertical_dim: int = 0,
) -> "ArrayLike | FieldList":
    r"""Interpolate data from pressure levels to height levels.

    Parameters
    ----------
    data : array-like | FieldList
        Data to be interpolated. Levels must be monotonic (ascending or descending with
        respect to pressure). The axis corresponding to the vertical coordinate is defined
        by ``vertical_dim``.
    target_h : array-like
        Target height levels (m) to which ``data`` will be interpolated. Can be a scalar, a
        1D array, or a multidimensional array whose non-vertical axes match those of ``data``.
        The type of the height and the reference level are defined by ``h_type`` and
        ``h_reference``.
    z : array-like | FieldList
        Geopotential (m2/s2) on the same pressure levels as ``data``.
    zs : array-like | FieldList | None
        Surface geopotential (m2/s2). Only used when ``h_reference`` is ``"ground"``.
    h_type : str, optional
        Type of height. Default is ``"geometric"``. Possible values are ``"geometric"`` and
        ``"geopotential"``.
    h_reference : str, optional
        Reference level. Default is ``"ground"``. Possible values are ``"ground"`` and
        ``"sea"``.
    interpolation : str, optional
        Interpolation mode. Default is ``"linear"``. Possible values are ``"linear"``,
        ``"log"`` and ``"nearest"``.
    aux_bottom_data : array-like | None, optional
        Auxiliary data for interpolation to heights between the bottom pressure level and
        ``aux_bottom_h``.
    aux_bottom_h : array-like | None, optional
        Heights (m) of ``aux_bottom_data``.
    aux_top_data : array-like | None, optional
        Auxiliary data for interpolation to heights between the top pressure level and
        ``aux_top_h``.
    aux_top_h : array-like | None, optional
        Heights (m) of ``aux_top_data``.
    vertical_dim : int, optional
        Axis corresponding to the vertical coordinate in the input and output arrays.
        Default is 0. This keyword argument is not supported when the input data is FieldList.

    Returns
    -------
    array-like | FieldList
        Data interpolated to the target height levels. Values outside the available height
        range are set to nan. The axis corresponding to the vertical coordinate is defined by
        ``vertical_dim``.


    See Also
    --------
    interpolate_monotonic


    Implementations
    ---------------
    :func:`interpolate_pressure_to_height_levels` calls one of the following implementations
    depending on the type of the input arguments:

    - :py:meth:`earthkit.meteo.vertical.array.interpolate_pressure_to_height_levels` for array-like
    - :py:meth:`earthkit.meteo.vertical.fieldlist.interpolate_pressure_to_height_levels` for FieldList

    The function returns an object of the same type as the input arguments.
    """
    _kwargs = dict(
        h_type=h_type,
        h_reference=h_reference,
        interpolation=interpolation,
        aux_bottom_data=aux_bottom_data,
        aux_bottom_h=aux_bottom_h,
        aux_top_data=aux_top_data,
        aux_top_h=aux_top_h,
    )
    if vertical_dim != 0:
        _kwargs["vertical_dim"] = vertical_dim

    return dispatch(interpolate_pressure_to_height_levels, xarray=False, fieldlist=True, array=True)(
        data, target_h, z, zs, **_kwargs
    )


@overload
def interpolate_monotonic(
    data: "ArrayLike",
    coords: "ArrayLike",
    target_coords: "ArrayLike",
    interpolation: str = "linear",
    aux_min_level_data=None,
    aux_min_level_coord=None,
    aux_max_level_data=None,
    aux_max_level_coord=None,
    vertical_dim=None,
) -> "ArrayLike": ...


@overload
def interpolate_monotonic(
    data: "xarray.DataArray",
    coords: "xarray.DataArray",
    target_coords: "ArrayLike",
    coord_type: str | None = None,
    interpolation: str = "linear",
    vertical_dim=None,
) -> "xarray.DataArray": ...


@overload
def interpolate_monotonic(
    data: "FieldList",
    coords: "ArrayLike | FieldList",
    target_coords: "ArrayLike | FieldList",
    coord_type: str | None = None,
    interpolation: str = "linear",
    aux_min_level_data=None,
    aux_min_level_coord=None,
    aux_max_level_data=None,
    aux_max_level_coord=None,
) -> "FieldList": ...


def interpolate_monotonic(
    data: "ArrayLike | xarray.DataArray | FieldList",
    coords: "ArrayLike | xarray.DataArray | FieldList",
    target_coords: "ArrayLike | xarray.DataArray | FieldList",
    coord_type: str | None = None,
    interpolation: str = "linear",
    aux_min_level_data=None,
    aux_min_level_coord=None,
    aux_max_level_data=None,
    aux_max_level_coord=None,
    vertical_dim=None,
):
    r"""Interpolate data between the same type of monotonic coordinate levels.

    Parameters
    ----------
    data: array-like | xarray.DataArray | FieldList
        Data to be interpolated. Must have at least two fields/elements.
    coords: array-like | xarray.DataArray | FieldList
        Vertical coordinates related to ``data``.
    target_coords: array-like | xarray.DataArray | FieldList
        Target coordinate levels to which ``data`` will be interpolated.
    coord_type: str | None, optional
        Type of the coordinate levels. This keyword argument is not supported
        when the input data is ArrayLike.
    interpolation: str, optional
        Interpolation mode ("linear", "log", or "nearest").
    aux_min_level_data: optional
        Auxiliary data for minimum level extrapolation. This keyword argument is not supported
        when the input data is Xarray..
    aux_min_level_coord: optional
        Coordinates of auxiliary minimum level data. This keyword argument is not supported
        when the input data is Xarray.
    aux_max_level_data: optional
        Auxiliary data for maximum level extrapolation. This keyword argument is not supported
        when the input data is Xarray.
    aux_max_level_coord: optional
        Coordinates of auxiliary maximum level data. This keyword argument is not supported
        when the input data is Xarray.
    vertical_dim: int | str | None, optional
        Vertical dimension specification. This keyword argument is not supported when the input
        data is FieldList.

    Returns
    -------
    array-like | xarray.DataArray | FieldList
        Interpolated data at target coordinate levels.


    Implementations
    ---------------
    :func:`interpolate_monotonic` calls one of the following implementations
    depending on the type of the input arguments:

    - :py:meth:`earthkit.meteo.vertical.array.interpolate_monotonic` for array-like
    - :py:meth:`earthkit.meteo.vertical.xarray.interpolate_monotonic` for xarray.DataArray
    - :py:meth:`earthkit.meteo.vertical.fieldlist.interpolate_monotonic` for FieldList

    The function returns an object of the same type as the ``data`` argument.

    """
    _kwargs = dict(
        interpolation=interpolation,
        aux_min_level_data=aux_min_level_data,
        aux_min_level_coord=aux_min_level_coord,
        aux_max_level_data=aux_max_level_data,
        aux_max_level_coord=aux_max_level_coord,
    )

    if vertical_dim is not None:
        _kwargs["vertical_dim"] = vertical_dim
    if coord_type is not None:
        _kwargs["coord_type"] = coord_type

    return dispatch(interpolate_monotonic, xarray=True, fieldlist=True, array=True)(
        data, coords, target_coords, **_kwargs
    )


def interpolate_to_pressure_levels(data, p, target_p, target_p_units="Pa", interpolation="linear", vertical_dim="z"):
    r"""Interpolate data to pressure levels.

    Parameters
    ----------
    data: xarray.DataArray
        Data to be interpolated.
    p:  xarray.DataArray
        Pressure coordinate of ``data``.
    target_p: ArrayLike
        Target pressure levels.
    target_p_units: str, optional
        Units of ``target_p`` (default: "Pa").
    interpolation: str, optional
        Interpolation mode (default: "linear").
    vertical_dim: str, optional
        Vertical dimension (default: "z").

    Returns
    -------
    xarray.DataArray
        Interpolated data at target pressure levels.


    Implementations
    ---------------
    :func:`interpolate_to_pressure_levels` calls one of the following implementations
    depending on the type of the input arguments:

    - :py:meth:`earthkit.meteo.vertical.xarray.interpolate_to_pressure_levels` for xarray.DataArray

    The function returns an object of the same type as the ``data`` argument.

    """
    return dispatch(interpolate_to_pressure_levels, xarray=True, fieldlist=False, array=False)(
        data,
        p,
        target_p,
        target_p_units=target_p_units,
        interpolation=interpolation,
        vertical_dim=vertical_dim,
    )


def interpolate_sleve_to_coord_levels(data, h, coord, target_coords, folding_mode="undef_fold", vertical_dim="z"):
    r"""Interpolate data from SLEVE levels to coordinate levels.

    Parameters
    ----------
    data: xarray.DataArray
        Data on SLEVE levels.
    h: xarray.DataArray
        SLEVE coordinate values.
    coord: xarray.DataArray
        Reference coordinate values.
    target_coords: ArrayLike
        Target coordinate levels.
    folding_mode: str, optional
        Folding mode (default: "undef_fold").
    vertical_dim: str, optional
        Vertical dimension (default: "z").

    Returns
    -------
    xarray.DataArray
        Interpolated data at target coordinate levels.


    Implementations
    ---------------
    :func:`interpolate_sleve_to_coord_levels` calls one of the following implementations
    depending on the type of the input arguments:

    - :py:meth:`earthkit.meteo.vertical.xarray.interpolate_sleve_to_coord_levels` for xarray.DataArray

    The function returns an object of the same type as the ``data`` argument.

    """
    return dispatch(interpolate_sleve_to_coord_levels, xarray=True, fieldlist=False, array=False)(
        data, h, coord, target_coords, folding_mode=folding_mode, vertical_dim=vertical_dim
    )


def interpolate_sleve_to_theta_levels(
    data, g, theta, target_theta, target_t_units="K", folding_mode="undef_fold", vertical_dim="z"
):
    r"""Interpolate data from SLEVE levels to theta (potential temperature) levels.

    Parameters
    ----------
    data: xarray.DataArray
        Data on SLEVE levels.
    g: xarray.DataArray
        Gravity or related SLEVE parameter.
    theta: xarray.DataArray
        Reference theta values.
    target_theta: ArrayLike
        Target theta levels.
    target_t_units: str, optional
        Units of target theta (default: "K").
    folding_mode: str, optional
        Folding mode (default: "undef_fold").
    vertical_dim: str, optional
        Vertical dimension (default: "z").

    Returns
    -------
    xarray.DataArray
        Interpolated data at target theta levels.


    Implementations
    ---------------
    :func:`interpolate_sleve_to_theta_levels` calls one of the following implementations
    depending on the type of the input arguments:

    - :py:meth:`earthkit.meteo.vertical.xarray.interpolate_sleve_to_theta_levels` for xarray.DataArray

    The function returns an object of the same type as the ``data`` argument.

    """
    return dispatch(interpolate_sleve_to_theta_levels, xarray=True, fieldlist=False, array=False)(
        data,
        g,
        theta,
        target_theta,
        target_t_units=target_t_units,
        folding_mode=folding_mode,
        vertical_dim=vertical_dim,
    )


@overload
def extrapolate_temperature_to_pressure_levels_below_surface(
    t_sfc: "ArrayLike",
    h_sfc: "ArrayLike",
    p_sfc: "ArrayLike",
    target_p: "ArrayLike",
) -> "ArrayLike": ...


@overload
def extrapolate_temperature_to_pressure_levels_below_surface(
    t_sfc: "xarray.DataArray",
    h_sfc: "xarray.DataArray",
    p_sfc: "xarray.DataArray",
    target_p: "ArrayLike",
) -> "xarray.DataArray": ...


@overload
def extrapolate_temperature_to_pressure_levels_below_surface(
    t_sfc: "FieldList | Field",
    h_sfc: "FieldList | Field",
    p_sfc: "FieldList | Field",
    target_p: "ArrayLike",
) -> "FieldList": ...


def extrapolate_temperature_to_pressure_levels_below_surface(
    t_sfc: "ArrayLike | xarray.DataArray | FieldList | Field",
    h_sfc: "ArrayLike | xarray.DataArray | FieldList | Field",
    p_sfc: "ArrayLike | xarray.DataArray | FieldList | Field",
    target_p: "ArrayLike",
) -> "ArrayLike | xarray.DataArray | FieldList":
    r"""Extrapolate temperature from the surface to pressure levels below the surface.

    *New in version 1.2.0*

    Parameters
    ----------
    t_sfc : array-like | xarray.DataArray | FieldList | Field
        Surface temperature (K).
    h_sfc : array-like | xarray.DataArray | FieldList | Field
        Surface height above sea level (m).
    p_sfc : array-like | xarray.DataArray | FieldList | Field
        Surface pressure (Pa).
    target_p : array-like
        Target pressure(s) (Pa). The accepted form depends on the type of the other
        arguments:

        - array-like: a scalar or a 1D array of pressure levels. In the 1D case a new
          leading vertical axis is added to the result.
        - xarray.DataArray: a scalar or a DataArray with a level dimension, e.g.
          ``xr.DataArray([85000.0, 100000.0], dims="z")``.
        - FieldList/Field: a single number.

    Returns
    -------
    array-like | xarray.DataArray | FieldList
        Temperature (K) on the target pressure(s). The result has the same type as
        ``t_sfc``.


    The computation implements the FULL-POS scheme [FULL-POS-CY46T1R1]_:

    .. math::

        T = T_{sfc} \left(1 + y + \frac{y^2}{2} + \frac{y^3}{6}\right), \qquad
        y = \Gamma \frac{R_d}{g} \ln\frac{p}{p_{sfc}}

    where:

        * :math:`\Gamma` is the lapse rate (K/m):

            * :math:`\Gamma = 0.0065` for :math:`h_{sfc} < 2000` m
            * :math:`\Gamma = \max(T_0' - T_{sfc}, 0) / h_{sfc}` otherwise

        * :math:`T_0 = T_{sfc} + 0.0065\,h_{sfc}`
        * :math:`T_0' = \min(T_0, 298)` for :math:`h_{sfc} > 2500` m, otherwise
          :math:`T_0' = (\min(T_0, 298) + T_0)/2`
        * :math:`R_d` is the gas constant of dry air (see :data:`earthkit.meteo.constants.Rd`)
        * :math:`g` is the gravitational acceleration on the surface of the Earth
          (see :data:`earthkit.meteo.constants.g`)

    .. caution::
        Values are computed at every point and are only meaningful where
        ``target_p > p_sfc``. Use this to fill values that are undefined below the
        surface (e.g. for data-driven models), not as a physical estimate.


    Implementations
    ---------------
    :func:`extrapolate_temperature_to_pressure_levels_below_surface` calls one of the following implementations
    depending on the type of the input arguments:

    - :py:meth:`earthkit.meteo.vertical.array.extrapolate_temperature_to_pressure_levels_below_surface` for array-like
    - :py:meth:`earthkit.meteo.vertical.xarray.extrapolate_temperature_to_pressure_levels_below_surface`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.vertical.fieldlist.extrapolate_temperature_to_pressure_levels_below_surface`
      for FieldList

    The function returns an object of the same type as the ``t_sfc`` argument.
    """
    return dispatch(extrapolate_temperature_to_pressure_levels_below_surface, xarray=True, fieldlist=True, array=True)(
        t_sfc, h_sfc, p_sfc, target_p
    )


@overload
def extrapolate_geopotential_to_pressure_levels_below_surface(
    t_sfc: "ArrayLike",
    h_sfc: "ArrayLike",
    p_sfc: "ArrayLike",
    target_p: "ArrayLike",
) -> "ArrayLike": ...


@overload
def extrapolate_geopotential_to_pressure_levels_below_surface(
    t_sfc: "xarray.DataArray",
    h_sfc: "xarray.DataArray",
    p_sfc: "xarray.DataArray",
    target_p: "ArrayLike",
) -> "xarray.DataArray": ...


@overload
def extrapolate_geopotential_to_pressure_levels_below_surface(
    t_sfc: "FieldList | Field",
    h_sfc: "FieldList | Field",
    p_sfc: "FieldList | Field",
    target_p: "ArrayLike",
) -> "FieldList": ...


def extrapolate_geopotential_to_pressure_levels_below_surface(
    t_sfc: "ArrayLike | xarray.DataArray | FieldList | Field",
    h_sfc: "ArrayLike | xarray.DataArray | FieldList | Field",
    p_sfc: "ArrayLike | xarray.DataArray | FieldList | Field",
    target_p: "ArrayLike",
) -> "ArrayLike | xarray.DataArray | FieldList":
    r"""Extrapolate geopotential from the surface to pressure levels below the surface.

    *New in version 1.2.0*

    Parameters
    ----------
    t_sfc : array-like | xarray.DataArray | FieldList | Field
        Surface temperature (K).
    h_sfc : array-like | xarray.DataArray | FieldList | Field
        Surface height above sea level (m).
    p_sfc : array-like | xarray.DataArray | FieldList | Field
        Surface pressure (Pa).
    target_p : array-like
        Target pressure(s) (Pa). The accepted form depends on the type of the other
        arguments:

        - array-like: a scalar or a 1D array of pressure levels. In the 1D case a new
          leading vertical axis is added to the result.
        - xarray.DataArray: a scalar or a DataArray with a level dimension, e.g.
          ``xr.DataArray([85000.0, 100000.0], dims="z")``.
        - FieldList/Field: a single number.

    Returns
    -------
    array-like | xarray.DataArray | FieldList
        Geopotential (m2/s2) on the target pressure(s). The result has the same type as
        ``t_sfc``.


    The computation implements the FULL-POS scheme [FULL-POS-CY46T1R1]_:

    .. math::

        z = g\,h_{sfc} - R_d T_{sfc} \ln\frac{p}{p_{sfc}}
            \left(1 + \frac{y}{2} + \frac{y^2}{6}\right), \qquad
        y = \Gamma \frac{R_d}{g} \ln\frac{p}{p_{sfc}}

    where:

        * :math:`\Gamma = 0.0065` K/m is the constant lapse rate
        * :math:`R_d` is the gas constant of dry air (see :data:`earthkit.meteo.constants.Rd`)
        * :math:`g` is the gravitational acceleration on the surface of the Earth
          (see :data:`earthkit.meteo.constants.g`)

    .. caution::
        Values are computed at every point and are only meaningful where
        ``target_p > p_sfc``. Use this to fill values that are undefined below the
        surface (e.g. for data-driven models), not as a physical estimate.


    Implementations
    ---------------
    :func:`extrapolate_geopotential_to_pressure_levels_below_surface` calls one of the following implementations
    depending on the type of the input arguments:

    - :py:meth:`earthkit.meteo.vertical.array.extrapolate_geopotential_to_pressure_levels_below_surface` for array-like
    - :py:meth:`earthkit.meteo.vertical.xarray.extrapolate_geopotential_to_pressure_levels_below_surface`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.vertical.fieldlist.extrapolate_geopotential_to_pressure_levels_below_surface`
      for FieldList

    The function returns an object of the same type as the ``t_sfc`` argument.
    """
    return dispatch(extrapolate_geopotential_to_pressure_levels_below_surface, xarray=True, fieldlist=True, array=True)(
        t_sfc, h_sfc, p_sfc, target_p
    )


@overload
def vertical_integral_pressure(data: "ArrayLike", p: "ArrayLike", vertical_dim: int | None = None) -> "ArrayLike": ...


@overload
def vertical_integral_pressure(
    data: "xarray.DataArray", p: "xarray.DataArray | None" = None, vertical_dim: str | None = None
) -> "xarray.DataArray": ...


@overload
def vertical_integral_pressure(
    data: "FieldList", p: "FieldList | None" = None, column_keys: "list[str] | None" = None
) -> "FieldList": ...


def vertical_integral_pressure(
    data: "ArrayLike | xarray.DataArray | FieldList",
    p: "ArrayLike | xarray.DataArray | FieldList | None" = None,
    vertical_dim: "int | str | None" = None,
    column_keys: "list[str] | None" = None,
):
    r"""Integrate data over pressure.

    *New in version 1.4.0*

    Computes the integral of ``data`` along the vertical axis defined by ``vertical_dim``:

    .. math::

        I = \frac{1}{g} \int_{p_{top}}^{p_{bot}} f \, dp

    where :math:`f` are the data values, :math:`p` is the pressure (Pa) and :math:`g` is
    the gravitational acceleration on the surface of the Earth (see
    :py:attr:`earthkit.meteo.constants.g`). All quantities are in SI units.

    Parameters
    ----------
    data : array-like | xarray.DataArray | FieldList
        Data to be integrated. The axis, dimension or fields corresponding to the vertical
        coordinate are defined by ``vertical_dim``. When the input data is FieldList it can
        hold many vertical columns (any mix of parameters, base times, steps, ensemble members,
        experiments, grids, ...): a column is the set of fields that differ only in their
        vertical level, one field per level with unique levels and a single level type. By
        default two fields belong to the same column when all their non-vertical metadata is
        equal. See ``column_keys``.
    p : array-like | xarray.DataArray | FieldList | None
        Pressure (Pa) on the data levels (:math:`N` values along the vertical) or on the
        layer interfaces (:math:`N + 1` values). The accepted form depends on the type of
        ``data``:

        - array-like: 1D or in the shape of ``data``. It is mandatory. See
          :py:meth:`earthkit.meteo.vertical.array.vertical_integral_pressure` for details.
        - xarray.DataArray: defined either on the ``vertical_dim`` dimension, holding the
          :math:`N` values of the data levels, or on its own dimension of :math:`N + 1`
          values that is not in ``data``, holding the layer interfaces. Its other dimensions
          must be dimensions of ``data``: the missing ones are broadcast over the data. When
          None (default) the ``vertical_dim`` coordinate of ``data`` is used; its "units"
          attribute may be "Pa" (default) or "hPa".
        - FieldList: for each column of ``data``, one field for each level, on the same
          levels, or one more field, holding the pressure of the layer interfaces enclosing
          the data levels. ``p`` is split into columns like ``data``. A single column is
          used for every column of ``data``, otherwise each column of ``data`` is paired
          with the column of ``p`` with the same time, ensemble, grid and experiment metadata
          (the parameter and the level are not compared). When None (default) the pressure
          is taken from the level metadata of ``data``, which must be on pressure levels.

    vertical_dim : int | str | None
        Vertical dimension specification. The accepted form depends on the type of ``data``:

        - array-like: the number of the axis corresponding to the vertical coordinate in
          ``data`` and in ``p`` (default: 0).
        - xarray.DataArray: the name of the vertical dimension in ``data`` (default: "z").
        - FieldList: this keyword argument is not supported.

    column_keys : list of str | None
        Only for FieldList input. Metadata keys (as in :py:meth:`earthkit.data.Field.get`)
        identifying a vertical column: fields with equal values for these keys form a column.
        They replace the automatic identity (all the non-vertical metadata) for ``data`` and
        ``p``. Vertical keys are not allowed. When None (default) the automatic identity is
        used. It is not supported for array-like and xarray.DataArray input.

    Returns
    -------
    array-like | xarray.DataArray | FieldList
        The vertically integrated data. The shape is the one of ``data`` with the vertical
        axis removed. For FieldList input the result is a FieldList holding one field with the
        level type "entire_atmosphere" for each column of ``data``, in the order the columns
        first appear in ``data``.

    Raises
    ------
    ValueError
        If the number of vertical values or the shape of ``p`` are inconsistent with
        ``data``. For FieldList input also if a column has duplicate levels or more than one
        level type, if a column of ``data`` has no (or more than one) matching column in ``p``
        or if ``column_keys`` contains a vertical key.
    TypeError
        If the input data is array-like and ``p`` is missing, or if the input data is
        FieldList and ``vertical_dim`` is given, or if the input data is array-like or
        xarray.DataArray and ``column_keys`` is given.

    See Also
    --------
    vertical_integral_height
    pressure_on_hybrid_levels


    Notes
    -----
    See :py:meth:`earthkit.meteo.vertical.array.vertical_integral_pressure` for the
    details of the integration schemes and for the hydrostatic assumption the
    :math:`1/g` form relies on.


    Implementations
    ---------------
    :func:`vertical_integral_pressure` calls one of the following implementations
    depending on the type of the input arguments:

    - :py:meth:`earthkit.meteo.vertical.array.vertical_integral_pressure` for array-like
    - :py:meth:`earthkit.meteo.vertical.xarray.vertical_integral_pressure` for xarray.DataArray
    - :py:meth:`earthkit.meteo.vertical.fieldlist.vertical_integral_pressure` for FieldList

    The function returns an object of the same type as the ``data`` argument.
    """
    _kwargs = {}
    if p is not None:
        _kwargs["p"] = p
    if vertical_dim is not None:
        _kwargs["vertical_dim"] = vertical_dim
    if column_keys is not None:
        _kwargs["column_keys"] = column_keys

    return dispatch(vertical_integral_pressure, xarray=True, fieldlist=True, array=True)(data, **_kwargs)


@overload
def vertical_integral_height(
    data: "ArrayLike", h: "ArrayLike", rho: "ArrayLike | None" = None, vertical_dim: int | None = None
) -> "ArrayLike": ...


@overload
def vertical_integral_height(
    data: "xarray.DataArray",
    h: "xarray.DataArray | None" = None,
    rho: "xarray.DataArray | None" = None,
    vertical_dim: str | None = None,
) -> "xarray.DataArray": ...


@overload
def vertical_integral_height(
    data: "FieldList",
    h: "FieldList | None" = None,
    rho: "FieldList | None" = None,
    column_keys: "list[str] | None" = None,
) -> "FieldList": ...


def vertical_integral_height(
    data: "ArrayLike | xarray.DataArray | FieldList",
    h: "ArrayLike | xarray.DataArray | FieldList | None" = None,
    rho: "ArrayLike | xarray.DataArray | FieldList | None" = None,
    vertical_dim: "int | str | None" = None,
    column_keys: "list[str] | None" = None,
):
    r"""Integrate data over geometric height.

    *New in version 1.4.0*

    Computes the integral of ``data`` along the vertical axis defined by ``vertical_dim``,
    without ``rho``:

    .. math::

        I = \int_{z_{bot}}^{z_{top}} f \, dz

    and with ``rho`` the mass-weighted integral :math:`\int \rho f \, dz`, where
    :math:`f` are the data values, :math:`z` is the geometric height (m) and
    :math:`\rho` is the air density (kg m-3). All quantities are in SI units.

    Parameters
    ----------
    data : array-like | xarray.DataArray | FieldList
        Data to be integrated. The axis, dimension or fields corresponding to the vertical
        coordinate are defined by ``vertical_dim``. When the input data is FieldList it can
        hold many vertical columns (any mix of parameters, base times, steps, ensemble members,
        experiments, grids, ...): a column is the set of fields that differ only in their
        vertical level, one field per level with unique levels and a single level type. By
        default two fields belong to the same column when all their non-vertical metadata is
        equal. See ``column_keys``.
    h : array-like | xarray.DataArray | FieldList | None
        Geometric height (m) on the data levels (:math:`N` values along the vertical) or on
        the layer interfaces (:math:`N + 1` values). The accepted form depends on the type of
        ``data``:

        - array-like: 1D or in the shape of ``data``. It is mandatory. See
          :py:meth:`earthkit.meteo.vertical.array.vertical_integral_height` for details.
        - xarray.DataArray: defined either on the ``vertical_dim`` dimension, holding the
          :math:`N` values of the data levels, or on its own dimension of :math:`N + 1`
          values that is not in ``data``, holding the layer interfaces. Its other dimensions
          must be dimensions of ``data``: the missing ones are broadcast over the data. When
          None (default) the ``vertical_dim`` coordinate of ``data`` is used; its "units"
          attribute may be "m" (default) or "km".
        - FieldList: for each column of ``data``, one field for each level, on the same
          levels, or one more field, holding the height of the layer interfaces enclosing
          the data levels. ``h`` is split into columns like ``data``. A single column is
          used for every column of ``data``, otherwise each column of ``data`` is paired
          with the column of ``h`` with the same time, ensemble, grid and experiment metadata
          (the parameter and the level are not compared). When None (default) the height is
          taken from the level metadata of ``data``, which must be on
          "height_above_ground_level" or "height_above_mean_sea_level" levels.
    rho : array-like | xarray.DataArray | FieldList | None
        Air density (kg m-3) on the :math:`N` data levels, in the same form as the level
        values of ``h``. When None (default) the plain integral over height is computed.
        For FieldList input it is a FieldList with, for each column of ``data``, one field
        for each level, on the same levels; it is split into columns and paired with the
        columns of ``data`` like ``h``.
    vertical_dim : int | str | None
        Vertical dimension specification. The accepted form depends on the type of ``data``:

        - array-like: the number of the axis corresponding to the vertical coordinate in
          ``data``, ``h`` and ``rho`` (default: 0).
        - xarray.DataArray: the name of the vertical dimension in ``data`` (default: "z").
        - FieldList: this keyword argument is not supported.

    column_keys : list of str | None
        Only for FieldList input. Metadata keys (as in :py:meth:`earthkit.data.Field.get`)
        identifying a vertical column: fields with equal values for these keys form a column.
        They replace the automatic identity (all the non-vertical metadata) for ``data``,
        ``h`` and ``rho``. Vertical keys are not allowed. When None (default) the automatic
        identity is used. It is not supported for array-like and xarray.DataArray input.

    Returns
    -------
    array-like | xarray.DataArray | FieldList
        The vertically integrated data. The shape is the one of ``data`` with the vertical
        axis removed. For FieldList input the result is a FieldList holding one field with the
        level type "entire_atmosphere" for each column of ``data``, in the order the columns
        first appear in ``data``.

    Raises
    ------
    ValueError
        If the number of vertical values or the shape of ``h`` and ``rho`` are
        inconsistent with ``data``. For FieldList input also if a column has duplicate levels
        or more than one level type, if a column of ``data`` has no (or more than one)
        matching column in ``h`` or ``rho`` or if ``column_keys`` contains a vertical key.
    TypeError
        If the input data is array-like and ``h`` is missing, or if the input data is
        FieldList and ``vertical_dim`` is given, or if the input data is array-like or
        xarray.DataArray and ``column_keys`` is given.

    See Also
    --------
    vertical_integral_pressure


    Notes
    -----
    See :py:meth:`earthkit.meteo.vertical.array.vertical_integral_height` for the details
    of the integration schemes. No hydrostatic assumption is made.


    Implementations
    ---------------
    :func:`vertical_integral_height` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.vertical.array.vertical_integral_height` for array-like
    - :py:meth:`earthkit.meteo.vertical.xarray.vertical_integral_height` for xarray.DataArray
    - :py:meth:`earthkit.meteo.vertical.fieldlist.vertical_integral_height` for FieldList

    The function returns an object of the same type as the ``data`` argument.
    """
    _kwargs = {}
    if h is not None:
        _kwargs["h"] = h
    if rho is not None:
        _kwargs["rho"] = rho
    if vertical_dim is not None:
        _kwargs["vertical_dim"] = vertical_dim
    if column_keys is not None:
        _kwargs["column_keys"] = column_keys

    return dispatch(vertical_integral_height, xarray=True, fieldlist=True, array=True)(data, **_kwargs)
