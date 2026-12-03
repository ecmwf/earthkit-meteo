# (C) Copyright 2021 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

from __future__ import annotations

import sys
import warnings
from collections.abc import Mapping
from importlib import import_module
from typing import (
    TYPE_CHECKING,
    Any,  # noqa: F401
    Literal,
    TypeAlias,
    overload,
)

import deprecation

from earthkit.meteo import constants
from earthkit.meteo.utils.decorators import dispatch

if TYPE_CHECKING:
    import xarray  # type: ignore[import]
    from earthkit.data import Field, FieldList  # type: ignore[import]

ArrayLike: TypeAlias = Any


def _add_optional(kwargs: dict, **optional: Any) -> None:
    """Add the optional keyword arguments to ``kwargs`` when they are not None.

    ``vertical_dim``, ``coord_type``, ``column_keys``, ``units`` and ``level_order`` are only
    supported by some of the implementations, so they are forwarded only when specified. The
    implementations use their own defaults otherwise.
    """
    kwargs.update({k: v for k, v in optional.items() if v is not None})


# Marks an argument that was not specified (None can be a valid value).
_UNSET: Any = object()


def _dispatch_extrapolate(func, t_sfc, h_sfc, p_sfc, target_p, **kwargs):
    """Call the implementation of an extrapolation function matching the type of ``t_sfc``.

    The ``dispatch`` decorator only matches a FieldList, so a single Field ``t_sfc`` is passed
    directly to the FieldList implementation, which accepts it. A Field can only exist when
    earthkit-data is already imported, so it is never imported here.
    """
    ekd = sys.modules.get("earthkit.data")
    if ekd is not None and isinstance(t_sfc, ekd.Field):
        impl = getattr(import_module("earthkit.meteo.vertical.fieldlist"), func.__name__)
        return impl(t_sfc, h_sfc, p_sfc, target_p, **kwargs)

    return dispatch(func, xarray=True, fieldlist=True, array=True)(t_sfc, h_sfc, p_sfc, target_p, **kwargs)


def _is_array_input(obj: Any) -> bool:
    """Check whether ``obj`` is routed to the array implementation.

    True for anything which is neither an xarray object nor a Field/FieldList: a mapping of CF
    formula terms, a ``ParametricCoordinate`` carrier or an array. The xarray and earthkit-data
    modules are never imported here: such an object can only exist when its module is loaded.
    """
    xr = sys.modules.get("xarray")
    if xr is not None and isinstance(obj, (xr.Dataset, xr.DataArray)):
        return False

    ekd = sys.modules.get("earthkit.data")
    if ekd is not None and isinstance(obj, (ekd.Field, ekd.FieldList)):
        return False

    return True


def _check_array_terms(name: str, data: Any, terms: Any) -> None:
    """Raise a clear error when an array input does not come with the terms of its coordinate.

    The array implementations of the parametric functions describing a field take the vertical
    coordinate in ``terms``: there is no metadata to read it from.
    """
    if terms is None and _is_array_input(data):
        raise ValueError(
            f'{name}: "terms" is required for array-like input: a mapping of CF formula term names '
            '("a", "b", "ap", "sigma", "ps", ...) to values, or a ParametricCoordinate. An xarray '
            "object or a FieldList reads the coordinate from its own metadata."
        )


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
    vertical_dim: "int | None" = None,
) -> "ArrayLike | tuple[ArrayLike, ...]": ...


@overload
def pressure_on_hybrid_levels(
    sp: "xarray.DataArray",
    A: "ArrayLike | xarray.DataArray",
    B: "ArrayLike | xarray.DataArray",
    levels: "ArrayLike | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    output: "Literal['full', 'half', 'delta', 'alpha', 'level'] | list | tuple" = "full",
    vertical_dim: "str | None" = None,
) -> "xarray.DataArray | tuple[xarray.DataArray | dict, ...]": ...


@overload
def pressure_on_hybrid_levels(
    sp: "xarray.Dataset",
    A: "ArrayLike | xarray.DataArray | None" = None,
    B: "ArrayLike | xarray.DataArray | None" = None,
    levels: "ArrayLike | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    output: "Literal['full', 'half', 'delta', 'alpha', 'level'] | list | tuple" = "full",
    vertical_dim: "str | None" = None,
) -> "xarray.DataArray | tuple[xarray.DataArray | dict, ...]": ...


@overload
def pressure_on_hybrid_levels(
    sp: "FieldList | Field",
    A: "ArrayLike | None" = None,
    B: "ArrayLike | None" = None,
    levels: "ArrayLike | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    output: "Literal['full', 'half', 'delta', 'alpha'] | list | tuple" = "full",
    vertical_dim: None = None,
    column_keys: "list[str] | None" = None,
) -> "FieldList | tuple[FieldList, ...]": ...


def pressure_on_hybrid_levels(
    sp: "ArrayLike | xarray.DataArray | FieldList | Field",
    A: "ArrayLike | xarray.DataArray | None" = None,
    B: "ArrayLike | xarray.DataArray | None" = None,
    levels: "ArrayLike | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    output: "str | list | tuple" = "full",
    vertical_dim: "int | str | None" = None,
    column_keys: "list[str] | None" = None,
) -> "ArrayLike | xarray.DataArray | FieldList | tuple | dict":
    r"""Compute pressure and related parameters on hybrid (IFS model) levels.

    Parameters
    ----------
    sp : array-like | xarray.DataArray | xarray.Dataset | FieldList | Field
        Surface pressure (Pa). See the concrete implementations for details. With xarray input
        an :class:`xarray.Dataset` is also accepted, as a carrier of the CF metadata of a
        parametric vertical coordinate: the surface pressure is then the ``ps`` formula term of
        the coordinate and ``A`` and ``B``, when None, are read from it (see Notes).
    A : array-like | xarray.DataArray | None
        A-coefficients defining the hybrid levels. Must contain all the half-levels
        in ascending order with respect to the model level number (from the top of the
        atmosphere toward the surface). If the total number of (full) model levels
        is :math:`NLEV`, ``A`` must contain :math:`NLEV+1` values, one for each
        half-level. See [IFS-CY49R1-Dynamics]_ Chapter 2, Section 2.2.1. for
        details. Required for array-like input; with xarray input they are read from the
        CF metadata of ``sp`` when it is a Dataset and they are None (see Notes). Can be None
        for FieldList/Field input if the coefficients can be resolved from the metadata of
        ``sp``.
    B : array-like | xarray.DataArray | None
        B-coefficients defining the hybrid levels. Must contain all the half-levels
        in ascending order with respect to the model level number. Must have the same
        size and ordering as ``A``.
        See [IFS-CY49R1-Dynamics]_ Chapter 2, Section 2.2.1. for details.
        Required for array-like input; with xarray input they are read from the CF metadata of
        ``sp`` when it is a Dataset and they are None (see Notes). Can be None for
        FieldList/Field input if the coefficients can be resolved from metadata of ``sp``.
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
        Output data to return. See the concrete implementations for details. The value
        ``"level"`` is not supported when the input data is FieldList.
    vertical_dim : int | str | None, optional
        Vertical dimension specification. The accepted form depends on the type of ``sp``:

        - array-like: the number of the axis corresponding to the vertical coordinate in
          the output arrays (default: 0).
        - xarray.DataArray: the name of the vertical dimension of the full-level outputs
          (default: "z"). The half-level output has the dimension ``f"{vertical_dim}_half"``.
        - FieldList/Field: this keyword argument is not supported.

    column_keys : list of str | None, optional
        Only for FieldList/Field input. Metadata keys (as in :py:meth:`earthkit.data.Field.get`).
        See :py:meth:`earthkit.meteo.vertical.fieldlist.pressure_on_hybrid_levels`
        for details. It is not supported for array-like and xarray.DataArray input.

    Returns
    -------
    array-like | xarray.DataArray | FieldList | tuple
        See the concrete implementations for details.


    See Also
    --------
    hybrid_level_parameters
    relative_geopotential_thickness_on_hybrid_levels


    Notes
    -----
    With xarray input the surface pressure and the coefficients can be read from the CF metadata
    of a parametric vertical coordinate: open the file with
    ``xr.open_dataset(f, decode_coords="all")`` and pass the :class:`xarray.Dataset` in place of
    ``sp``. The half levels of a coordinate are its bounds variables, which a
    :class:`xarray.DataArray` cannot carry, so a Dataset is the only carrier of the ``A`` and
    ``B`` coefficients::

        p_full, p_half = pressure_on_hybrid_levels(ds, output=["full", "half"])

    Explicitly passed ``sp``, ``A`` and ``B`` always take priority over the values of the data.
    The coordinate must be of the form :math:`p = A + B p_s`, and its full levels must be the
    midpoints of its interfaces: a coordinate which is not, or levels which are not, raise a
    ValueError pointing to :func:`pressure_on_parametric_levels`, which evaluates the formula of
    any CF parametric coordinate at its own levels.


    Implementations
    ---------------
    :func:`pressure_on_hybrid_levels` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.vertical.array.pressure_on_hybrid_levels` for array-like
    - :py:meth:`earthkit.meteo.vertical.xarray.pressure_on_hybrid_levels` for xarray.DataArray
    - :py:meth:`earthkit.meteo.vertical.fieldlist.pressure_on_hybrid_levels` for FieldList/Field

    The function returns an object of the same type as the ``sp`` argument.
    """
    _kwargs = dict(A=A, B=B, levels=levels, alpha_top=alpha_top, output=output)
    _add_optional(_kwargs, vertical_dim=vertical_dim, column_keys=column_keys)

    return dispatch(pressure_on_hybrid_levels, xarray=True, fieldlist=True, array=True)(sp, **_kwargs)


@overload
def relative_geopotential_thickness_on_hybrid_levels(
    t: "ArrayLike",
    q: "ArrayLike",
    sp: "ArrayLike",
    A: "ArrayLike",
    B: "ArrayLike",
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    vertical_dim: "int | None" = None,
) -> "ArrayLike": ...


@overload
def relative_geopotential_thickness_on_hybrid_levels(
    t: "xarray.DataArray",
    q: "xarray.DataArray",
    sp: "xarray.DataArray | float",
    A: "ArrayLike | xarray.DataArray",
    B: "ArrayLike | xarray.DataArray",
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    vertical_dim: "str | None" = None,
) -> "xarray.DataArray": ...


@overload
def relative_geopotential_thickness_on_hybrid_levels(
    t: "xarray.DataArray",
    q: "xarray.DataArray",
    sp: "xarray.DataArray | float",
    A: "ArrayLike | xarray.DataArray | None" = None,
    B: "ArrayLike | xarray.DataArray | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    vertical_dim: "str | None" = None,
) -> "xarray.DataArray": ...


@overload
def relative_geopotential_thickness_on_hybrid_levels(
    t: "FieldList",
    q: "FieldList",
    sp: "FieldList | Field",
    A: "ArrayLike | None" = None,
    B: "ArrayLike | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    vertical_dim: None = None,
    column_keys: "list[str] | None" = None,
) -> "FieldList": ...


def relative_geopotential_thickness_on_hybrid_levels(
    t: "ArrayLike | xarray.DataArray | FieldList",
    q: "ArrayLike | xarray.DataArray | FieldList",
    sp: "ArrayLike | xarray.DataArray | FieldList | Field | float",
    A: "ArrayLike | xarray.DataArray | None" = None,
    B: "ArrayLike | xarray.DataArray | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    vertical_dim: "int | str | None" = None,
    column_keys: "list[str] | None" = None,
) -> "ArrayLike | xarray.DataArray | FieldList":
    r"""Compute the geopotential thickness between the surface and hybrid full-levels.

    Parameters
    ----------
    t : array-like | xarray.DataArray | FieldList
        Temperature on hybrid full-levels (K). See the concrete implementations for details.
    q : array-like | xarray.DataArray | FieldList
        Specific humidity on hybrid full-levels (kg/kg). Must have the same shape, level
        range and order as ``t``.
    sp : array-like | xarray.DataArray | FieldList | Field | float
        Surface pressure (Pa). See the concrete implementations for details.
    A : array-like | xarray.DataArray | None
        A-coefficients defining the hybrid levels. Must contain all the half-levels
        in ascending order with respect to the model level number.
        Required for array-like input; with xarray input they are read from the
        CF metadata of the data when None (see Notes). Can be None for
        FieldList/Field input if the coefficients can be resolved from the metadata of ``sp``.
    B : array-like | xarray.DataArray | None, optional
        B-coefficients defining the hybrid levels. Must have the same size as ``A``.
        Required for array-like input; with xarray input they are read from the
        CF metadata of the data when None (see Notes). Can be None for
        FieldList/Field input if the coefficients can be resolved from the metadata of ``sp``.
    alpha_top : {"ifs", "arpege"}, default="ifs"
        Option to initialise alpha at the top of the model atmosphere. Default is ``"ifs"``.
        See :func:`pressure_on_hybrid_levels` for details.
    vertical_dim : int | str | None, optional
        Vertical dimension specification. The accepted form depends on the type of ``t``:

        - array-like: the number of the axis corresponding to the vertical coordinate in the
          input and output arrays (default: 0).
        - xarray.DataArray: the name of the vertical dimension in the inputs and the output
          (default: "z").
        - FieldList: this keyword argument is not supported.

    column_keys : list of str | None, optional
        Only for FieldList input. Metadata keys (as in :py:meth:`earthkit.data.Field.get`)
        identifying a vertical column: fields with equal values for these keys form a column.
        Vertical keys are not allowed. When None (default) the automatic identity (all the
        non-vertical metadata) is used. It is not supported for array-like and
        xarray.DataArray input.

    Returns
    -------
    array-like | xarray.DataArray | FieldList
        Geopotential thickness (m2/s2) between the surface and hybrid full-levels. The vertical
        coordinate is at ``vertical_dim`` for array-like and xarray.DataArray input.


    See Also
    --------
    pressure_on_hybrid_levels
    relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta


    Notes
    -----
    With xarray input the ``A`` and ``B`` coefficients which are not passed are read from the CF
    metadata of ``t``: open the file with ``xr.open_dataset(f, decode_coords="all")`` so that the
    data carries its parametric vertical coordinate. They can only be read when the coordinate
    defines its terms at the half levels, and a :class:`xarray.DataArray` cannot carry the
    (level, bounds) variables of the half levels: a parametric coordinate coming from a netCDF
    file therefore raises a ValueError pointing to :func:`pressure_on_parametric_levels` and
    :func:`height_on_parametric_levels`, the functions to use for a parametric CF coordinate.
    Explicitly passed coefficients always take priority.


    Implementations
    ---------------
    :func:`relative_geopotential_thickness_on_hybrid_levels` calls one of the following
    implementations depending on the type of the input arguments:

    - :py:meth:`earthkit.meteo.vertical.array.relative_geopotential_thickness_on_hybrid_levels`
      for array-like
    - :py:meth:`earthkit.meteo.vertical.xarray.relative_geopotential_thickness_on_hybrid_levels`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.vertical.fieldlist.relative_geopotential_thickness_on_hybrid_levels`
      for FieldList

    The function returns an object of the same type as the ``t`` argument.
    """
    _kwargs = dict(A=A, B=B, alpha_top=alpha_top)
    _add_optional(_kwargs, vertical_dim=vertical_dim, column_keys=column_keys)

    return dispatch(relative_geopotential_thickness_on_hybrid_levels, xarray=True, fieldlist=True, array=True)(
        t, q, sp, **_kwargs
    )


@overload
def relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta(
    t: "ArrayLike",
    q: "ArrayLike",
    alpha: "ArrayLike",
    delta: "ArrayLike",
    vertical_dim: "int | None" = None,
) -> "ArrayLike": ...


@overload
def relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta(
    t: "xarray.DataArray",
    q: "xarray.DataArray",
    alpha: "xarray.DataArray",
    delta: "xarray.DataArray",
    vertical_dim: "str | None" = None,
) -> "xarray.DataArray": ...


@overload
def relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta(
    t: "FieldList",
    q: "FieldList",
    alpha: "FieldList",
    delta: "FieldList",
    vertical_dim: None = None,
    column_keys: "list[str] | None" = None,
) -> "FieldList": ...


def relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta(
    t: "ArrayLike | xarray.DataArray | FieldList",
    q: "ArrayLike | xarray.DataArray | FieldList",
    alpha: "ArrayLike | xarray.DataArray | FieldList",
    delta: "ArrayLike | xarray.DataArray | FieldList",
    vertical_dim: "int | str | None" = None,
    column_keys: "list[str] | None" = None,
) -> "ArrayLike | xarray.DataArray | FieldList":
    r"""Compute the geopotential thickness between the surface and hybrid full-levels from
    pre-computed alpha and delta.

    Parameters
    ----------
    t : array-like | xarray.DataArray | FieldList
        Temperature on hybrid full-levels (K). See the concrete implementations for details.
    q : array-like | xarray.DataArray | FieldList
        Specific humidity on hybrid full-levels (kg/kg). Must have the same shape, level
        range and order as ``t``. See the concrete implementations for details.
    alpha : array-like | xarray.DataArray | FieldList
        Alpha term of pressure calculations computed using :func:`pressure_on_hybrid_levels`.
        Must have the same shape, level range and order as ``t``. See the concrete implementations for details.
    delta : array-like | xarray.DataArray | FieldList
        Delta term of pressure calculations computed using :func:`pressure_on_hybrid_levels`.
        Must have the same shape, level range and order as ``t``. See the concrete implementations for details.
    vertical_dim : int | str | None, optional
        Vertical dimension specification. The accepted form depends on the type of ``t``:

        - array-like: the number of the axis corresponding to the vertical coordinate in the
          input and output arrays (default: 0).
        - xarray.DataArray: the name of the vertical dimension in the inputs and the output
          (default: "z").
        - FieldList: this keyword argument is not supported.

    column_keys : list of str | None, optional
        Only for FieldList input. Metadata keys (as in :py:meth:`earthkit.data.Field.get`)
        identifying a vertical column: fields with equal values for these keys form a column.
        Vertical keys are not allowed. When None (default) the automatic identity (all the
        non-vertical metadata) is used. It is not supported for array-like and
        xarray.DataArray input.

    Returns
    -------
    array-like | xarray.DataArray | FieldList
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
    - :py:meth:`earthkit.meteo.vertical.xarray.relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.vertical.fieldlist.relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta`
      for FieldList

    The function returns an object of the same type as the ``t`` argument.
    """
    _kwargs: dict = {}
    _add_optional(_kwargs, vertical_dim=vertical_dim, column_keys=column_keys)

    return dispatch(
        relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta,
        xarray=True,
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
    vertical_dim: "int | None" = None,
) -> "ArrayLike": ...


@overload
def geopotential_on_hybrid_levels(
    t: "xarray.DataArray",
    q: "xarray.DataArray",
    zs: "xarray.DataArray | float",
    sp: "xarray.DataArray | float",
    A: "ArrayLike | xarray.DataArray",
    B: "ArrayLike | xarray.DataArray",
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    vertical_dim: "str | None" = None,
) -> "xarray.DataArray": ...


@overload
def geopotential_on_hybrid_levels(
    t: "xarray.DataArray",
    q: "xarray.DataArray",
    zs: "xarray.DataArray | float",
    sp: "xarray.DataArray | float",
    A: "ArrayLike | xarray.DataArray | None" = None,
    B: "ArrayLike | xarray.DataArray | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    vertical_dim: "str | None" = None,
) -> "xarray.DataArray": ...


@overload
def geopotential_on_hybrid_levels(
    t: "FieldList",
    q: "FieldList",
    zs: "FieldList | Field",
    sp: "FieldList | Field",
    A: "ArrayLike | None" = None,
    B: "ArrayLike | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    vertical_dim: None = None,
    column_keys: "list[str] | None" = None,
) -> "FieldList": ...


def geopotential_on_hybrid_levels(
    t: "ArrayLike | xarray.DataArray | FieldList",
    q: "ArrayLike | xarray.DataArray | FieldList",
    zs: "ArrayLike | xarray.DataArray | FieldList | Field | float",
    sp: "ArrayLike | xarray.DataArray | FieldList | Field | float",
    A: "ArrayLike | xarray.DataArray | None" = None,
    B: "ArrayLike | xarray.DataArray | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    vertical_dim: "int | str | None" = None,
    column_keys: "list[str] | None" = None,
) -> "ArrayLike | xarray.DataArray | FieldList":
    r"""Compute the geopotential on hybrid (IFS model) full-levels.

    Parameters
    ----------
    t : array-like | xarray.DataArray | FieldList
        Temperature on hybrid full-levels (K). See the concrete implementations for details.
    q : array-like | xarray.DataArray | FieldList
        Specific humidity on hybrid full-levels (kg/kg). Must have the same shape, level
        range and order as ``t``. See the concrete implementations for details.
    zs : array-like | xarray.DataArray | FieldList | Field | float
        Surface geopotential (m2/s2). See the concrete implementations for details.
    sp : array-like | xarray.DataArray | FieldList | Field | float
        Surface pressure (Pa). See the concrete implementations for details.
    A : array-like | xarray.DataArray | None, optional
        A-coefficients defining the hybrid levels. Must contain all the half-levels
        in ascending order with respect to the model level number.
        Required for array-like input; with xarray input they are read from the
        CF metadata of the data when None (see Notes). Can be None for
        FieldList/Field input if the coefficients can be resolved from metadata.
    B : array-like | xarray.DataArray | None, optional
        B-coefficients defining the hybrid levels. Must contain all the half-levels
        in ascending order with respect to the model level number.
        Must have the same size as ``A``. Required for array-like input; with xarray input they are read from the
        CF metadata of the data when None (see Notes).
        Can be None for FieldList/Field input if the coefficients can be resolved from metadata.
    alpha_top : {"ifs", "arpege"}, optional
        Option to initialise alpha at the top of the model atmosphere. Default is ``"ifs"``.
        See :func:`earthkit.meteo.vertical.array.pressure_on_hybrid_levels`
        for details.
    vertical_dim : int | str | None, optional
        Vertical dimension specification. The accepted form depends on the type of ``t``:

        - array-like: the number of the axis corresponding to the vertical coordinate in the
          input and output arrays (default: 0).
        - xarray.DataArray: the name of the vertical dimension in the inputs and the output
          (default: "z").
        - FieldList: this keyword argument is not supported.

    column_keys : list of str | None, optional
        Only for FieldList input. Metadata keys (as in :py:meth:`earthkit.data.Field.get`)
        identifying a vertical column: fields with equal values for these keys form a column.
        Vertical keys are not allowed. When None (default) the automatic identity (all the
        non-vertical metadata) is used. It is not supported for array-like and
        xarray.DataArray input.

    Returns
    -------
    array-like | xarray.DataArray | FieldList
        Geopotential (m2/s2) on hybrid full-levels. See the concrete implementations for details.

    See Also
    --------
    pressure_on_hybrid_levels
    relative_geopotential_thickness_on_hybrid_levels


    Notes
    -----
    With xarray input the ``A`` and ``B`` coefficients which are not passed are read from the CF
    metadata of ``t``: open the file with ``xr.open_dataset(f, decode_coords="all")`` so that the
    data carries its parametric vertical coordinate. They can only be read when the coordinate
    defines its terms at the half levels, and a :class:`xarray.DataArray` cannot carry the
    (level, bounds) variables of the half levels: a parametric coordinate coming from a netCDF
    file therefore raises a ValueError pointing to :func:`pressure_on_parametric_levels` and
    :func:`height_on_parametric_levels`, the functions to use for a parametric CF coordinate.
    Explicitly passed coefficients always take priority.


    Implementations
    ---------------
    :func:`geopotential_on_hybrid_levels` calls one of the following implementations depending
    on the type of the input arguments:

    - :py:meth:`earthkit.meteo.vertical.array.geopotential_on_hybrid_levels` for array-like
    - :py:meth:`earthkit.meteo.vertical.xarray.geopotential_on_hybrid_levels` for xarray.DataArray
    - :py:meth:`earthkit.meteo.vertical.fieldlist.geopotential_on_hybrid_levels` for FieldList

    The function returns an object of the same type as the ``t`` argument.
    """
    _kwargs = dict(A=A, B=B, alpha_top=alpha_top)
    _add_optional(_kwargs, vertical_dim=vertical_dim, column_keys=column_keys)

    return dispatch(geopotential_on_hybrid_levels, xarray=True, fieldlist=True, array=True)(t, q, zs, sp, **_kwargs)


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
    vertical_dim: "int | None" = None,
) -> "ArrayLike": ...


@overload
def height_on_hybrid_levels(
    t: "xarray.DataArray",
    q: "xarray.DataArray",
    zs: "xarray.DataArray | float | None",
    sp: "xarray.DataArray | float",
    A: "ArrayLike | xarray.DataArray",
    B: "ArrayLike | xarray.DataArray",
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    vertical_dim: "str | None" = None,
) -> "xarray.DataArray": ...


@overload
def height_on_hybrid_levels(
    t: "xarray.DataArray",
    q: "xarray.DataArray",
    zs: "xarray.DataArray | float | None",
    sp: "xarray.DataArray | float",
    A: "ArrayLike | xarray.DataArray | None" = None,
    B: "ArrayLike | xarray.DataArray | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    vertical_dim: "str | None" = None,
) -> "xarray.DataArray": ...


@overload
def height_on_hybrid_levels(
    t: "FieldList",
    q: "FieldList",
    zs: "FieldList | Field",
    sp: "FieldList | Field",
    A: "ArrayLike | None" = ...,
    B: "ArrayLike | None" = ...,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    vertical_dim: None = None,
    column_keys: "list[str] | None" = None,
) -> "FieldList": ...


def height_on_hybrid_levels(
    t: "ArrayLike | xarray.DataArray | FieldList",
    q: "ArrayLike | xarray.DataArray | FieldList",
    zs: "ArrayLike | xarray.DataArray | FieldList | Field | float | None",
    sp: "ArrayLike | xarray.DataArray | FieldList | Field | float",
    A: "ArrayLike | xarray.DataArray | None" = None,
    B: "ArrayLike | xarray.DataArray | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    vertical_dim: "int | str | None" = None,
    column_keys: "list[str] | None" = None,
) -> "ArrayLike | xarray.DataArray | FieldList":
    r"""Compute the height on hybrid (IFS model) full-levels.

    Parameters
    ----------
    t : ArrayLike | xarray.DataArray | FieldList
        Temperature on hybrid full-levels (K). See the concrete implementations for details.
    q : ArrayLike | xarray.DataArray | FieldList
        Specific humidity on hybrid full-levels (kg/kg). Must have the same shape, level
        range and order as ``t``. See the concrete implementations for details.
    zs : ArrayLike | xarray.DataArray | FieldList | Field | float | None
        Surface geopotential (m2/s2). Not used when ``h_type`` is ``"geopotential"`` and
        ``h_reference`` is ``"ground"``. See the concrete implementations for details.
    sp : ArrayLike | xarray.DataArray | FieldList | Field | float
        Surface pressure (Pa). See the concrete implementations for details.
    A : array-like | xarray.DataArray | None, optional
        A-coefficients defining the hybrid levels. Must contain all the half-levels
        in ascending order with respect to the model level number.
        Required for array-like input; with xarray input they are read from the
        CF metadata of the data when None (see Notes). Can be None for
        FieldList/Field input if the coefficients can be resolved from metadata.
    B : array-like | xarray.DataArray | None, optional
        B-coefficients defining the hybrid levels. Must contain all the half-levels
        in ascending order with respect to the model level number.
        Must have the same size as ``A``. Required for array-like input; with xarray input they are read from the
        CF metadata of the data when None (see Notes).
        Can be None for FieldList/Field input if the coefficients can be resolved from metadata.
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

    vertical_dim : int | str | None, optional
        Vertical dimension specification. The accepted form depends on the type of ``t``:

        - array-like: the number of the axis corresponding to the vertical coordinate in the
          input and output arrays (default: 0).
        - xarray.DataArray: the name of the vertical dimension in the inputs and the output
          (default: "z").
        - FieldList: this keyword argument is not supported.

    column_keys : list of str | None, optional
        Only for FieldList input. Metadata keys (as in :py:meth:`earthkit.data.Field.get`)
        identifying a vertical column: fields with equal values for these keys form a column.
        Vertical keys are not allowed. When None (default) the automatic identity (all the
        non-vertical metadata) is used. It is not supported for array-like and
        xarray.DataArray input.

    Returns
    -------
    array-like | xarray.DataArray | FieldList
        Height (m) on hybrid full-levels with respect to ``h_reference``. The type of height
        is defined by ``h_type``. See the concrete implementations for details.

    See Also
    --------
    hybrid_level_parameters
    pressure_on_hybrid_levels
    geopotential_on_hybrid_levels
    relative_geopotential_thickness_on_hybrid_levels


    Notes
    -----
    With xarray input the ``A`` and ``B`` coefficients which are not passed are read from the CF
    metadata of ``t``: open the file with ``xr.open_dataset(f, decode_coords="all")`` so that the
    data carries its parametric vertical coordinate. They can only be read when the coordinate
    defines its terms at the half levels, and a :class:`xarray.DataArray` cannot carry the
    (level, bounds) variables of the half levels: a parametric coordinate coming from a netCDF
    file therefore raises a ValueError pointing to :func:`pressure_on_parametric_levels` and
    :func:`height_on_parametric_levels`, the functions to use for a parametric CF coordinate.
    Explicitly passed coefficients always take priority.


    Implementations
    ---------------
    :func:`height_on_hybrid_levels` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.vertical.array.height_on_hybrid_levels` for array-like
    - :py:meth:`earthkit.meteo.vertical.xarray.height_on_hybrid_levels` for xarray.DataArray
    - :py:meth:`earthkit.meteo.vertical.fieldlist.height_on_hybrid_levels` for FieldList

    The function returns an object of the same type as the ``t`` argument.
    """
    _kwargs = dict(A=A, B=B, alpha_top=alpha_top, h_type=h_type, h_reference=h_reference)
    _add_optional(_kwargs, vertical_dim=vertical_dim, column_keys=column_keys)

    return dispatch(height_on_hybrid_levels, xarray=True, fieldlist=True, array=True)(t, q, zs, sp, **_kwargs)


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
    vertical_dim: "int | None" = None,
) -> "ArrayLike": ...


@overload
def interpolate_hybrid_to_pressure_levels(
    data: "xarray.DataArray",
    target_p: "ArrayLike | xarray.DataArray",
    sp: "xarray.DataArray | float",
    A: "ArrayLike | xarray.DataArray",
    B: "ArrayLike | xarray.DataArray",
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: "xarray.DataArray | float | None" = None,
    aux_bottom_p: "xarray.DataArray | float | None" = None,
    aux_top_data: "xarray.DataArray | float | None" = None,
    aux_top_p: "xarray.DataArray | float | None" = None,
    vertical_dim: "str | None" = None,
) -> "xarray.DataArray": ...


@overload
def interpolate_hybrid_to_pressure_levels(
    data: "xarray.DataArray",
    target_p: "ArrayLike | xarray.DataArray",
    sp: "xarray.DataArray | float",
    A: "ArrayLike | xarray.DataArray | None" = None,
    B: "ArrayLike | xarray.DataArray | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: "xarray.DataArray | float | None" = None,
    aux_bottom_p: "xarray.DataArray | float | None" = None,
    aux_top_data: "xarray.DataArray | float | None" = None,
    aux_top_p: "xarray.DataArray | float | None" = None,
    vertical_dim: "str | None" = None,
) -> "xarray.DataArray": ...


@overload
def interpolate_hybrid_to_pressure_levels(
    data: "FieldList",
    target_p: "ArrayLike | FieldList | Field",
    sp: "FieldList | Field",
    A: "ArrayLike | None" = None,
    B: "ArrayLike | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: "float | FieldList | Field | None" = None,
    aux_bottom_p: "float | FieldList | Field | None" = None,
    aux_top_data: "float | FieldList | Field | None" = None,
    aux_top_p: "float | FieldList | Field | None" = None,
    vertical_dim: None = None,
    column_keys: "list[str] | None" = None,
) -> "FieldList": ...


def interpolate_hybrid_to_pressure_levels(
    data: "ArrayLike | xarray.DataArray | FieldList",
    target_p: "ArrayLike | xarray.DataArray | FieldList | Field",
    sp: "ArrayLike | xarray.DataArray | FieldList | Field | float",
    A: "ArrayLike | xarray.DataArray | None" = None,
    B: "ArrayLike | xarray.DataArray | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: "ArrayLike | xarray.DataArray | float | FieldList | Field | None" = None,
    aux_bottom_p: "ArrayLike | xarray.DataArray | float | FieldList | Field | None" = None,
    aux_top_data: "ArrayLike | xarray.DataArray | float | FieldList | Field | None" = None,
    aux_top_p: "ArrayLike | xarray.DataArray | float | FieldList | Field | None" = None,
    vertical_dim: "int | str | None" = None,
    column_keys: "list[str] | None" = None,
) -> "ArrayLike | xarray.DataArray | FieldList":
    r"""Interpolate data from hybrid full-levels (IFS model levels) to pressure levels.

    Parameters
    ----------
    data : ArrayLike | xarray.DataArray | FieldList
        Data to be interpolated. Levels must be in ascending order with respect to the model
        level number. The axis, dimension or fields corresponding to the vertical coordinate
        are defined by ``vertical_dim``.
    target_p : ArrayLike | xarray.DataArray | FieldList | Field
        Target pressure (Pa). See the concrete implementations for details.
    sp : ArrayLike | xarray.DataArray | FieldList | Field | float
        Surface pressure (Pa). See the concrete implementations for details.
    A : ArrayLike | xarray.DataArray | None, optional
        A-coefficients defining the hybrid levels. Must contain all the half-levels
        in ascending order with respect to the model level number.
        Required for array-like input; with xarray input they are read from the
        CF metadata of the data when None (see Notes). Can be None for
        FieldList/Field input if the coefficients can be resolved from metadata.
    B : ArrayLike | xarray.DataArray | None, optional
        B-coefficients defining the hybrid levels. Must contain all the half-levels
        in ascending order with respect to the model level number.
        Must have the same size as ``A``. Required for array-like input; with xarray input they are read from the
        CF metadata of the data when None (see Notes).
        Can be None for FieldList/Field input if the coefficients can be resolved from metadata.
    alpha_top : {"ifs", "arpege"}, default="ifs"
        Option to initialise the alpha parameter at the top of the model atmosphere.
        See :func:`earthkit.meteo.vertical.array.pressure_on_hybrid_levels`
        for details.
    interpolation : {"linear", "log", "nearest"}, default="linear"
        Interpolation mode. Possible values:

        - ``"linear"``: linear interpolation in pressure
        - ``"log"``: linear interpolation in log-pressure
        - ``"nearest"``: nearest level interpolation

    aux_bottom_data : ArrayLike | xarray.DataArray | float | FieldList | Field | None, optional
        Auxiliary data for interpolation to pressures between the bottom hybrid full-level
        and ``aux_bottom_p``. See the concrete implementations for details.
    aux_bottom_p : ArrayLike | xarray.DataArray | float | FieldList | Field | None, optional
        Pressures (Pa) of ``aux_bottom_data``. See the concrete implementations for details.
    aux_top_data : ArrayLike | xarray.DataArray | float | FieldList | Field | None, optional
        Auxiliary data for interpolation to pressures above the top hybrid full-level
        and below ``aux_top_p``. See the concrete implementations for details.
    aux_top_p : ArrayLike | xarray.DataArray | float | FieldList | Field | None, optional
        Pressures (Pa) of ``aux_top_data``. See the concrete implementations for details.
    vertical_dim : int | str | None, optional
        Vertical dimension specification. The accepted form depends on the type of ``data``:

        - array-like: the number of the axis corresponding to the vertical coordinate in the
          input and output arrays (default: 0).
        - xarray.DataArray: the name of the vertical dimension in the input and the output
          (default: "z").
        - FieldList: this keyword argument is not supported.

    column_keys : list of str | None, optional
        Only for FieldList input. Metadata keys (as in :py:meth:`earthkit.data.Field.get`)
        identifying a vertical column: fields with equal values for these keys form a column.
        Vertical keys are not allowed. When None (default) the automatic identity (all the
        non-vertical metadata) is used. It is not supported for array-like and
        xarray.DataArray input.

    Returns
    -------
    array-like | xarray.DataArray | FieldList
        Data interpolated to the target pressure. Values outside the available pressure
        range are set to nan. See the concrete implementations for details.


    See Also
    --------
    interpolate_monotonic


    Notes
    -----
    With xarray input the ``A`` and ``B`` coefficients which are not passed are read from the CF
    metadata of ``data``: open the file with ``xr.open_dataset(f, decode_coords="all")`` so that
    the data carries its parametric vertical coordinate. Only the pressure at the full levels of
    ``data`` is needed here, so a coordinate which only defines its terms at the full levels is
    enough: as a :class:`xarray.DataArray` cannot carry the (level, bounds) variables of the half
    levels, the interpolation is then made from the pressure given by the formula of the
    coordinate at its full levels, instead of the midpoints of the hybrid definition. Explicitly
    passed coefficients always take priority, and ``sp`` stays required::

        res = interpolate_hybrid_to_pressure_levels(ds.t, [85000.0, 50000.0], ds.ps)


    Implementations
    ---------------
    :func:`interpolate_hybrid_to_pressure_levels` calls one of the following implementations
    depending on the type of the input arguments:

    - :py:meth:`earthkit.meteo.vertical.array.interpolate_hybrid_to_pressure_levels` for array-like
    - :py:meth:`earthkit.meteo.vertical.xarray.interpolate_hybrid_to_pressure_levels` for xarray.DataArray
    - :py:meth:`earthkit.meteo.vertical.fieldlist.interpolate_hybrid_to_pressure_levels` for FieldList

    The function returns an object of the same type as the ``data`` argument.
    """
    _kwargs = dict(
        A=A,
        B=B,
        alpha_top=alpha_top,
        interpolation=interpolation,
        aux_bottom_data=aux_bottom_data,
        aux_bottom_p=aux_bottom_p,
        aux_top_data=aux_top_data,
        aux_top_p=aux_top_p,
    )
    _add_optional(_kwargs, vertical_dim=vertical_dim, column_keys=column_keys)

    return dispatch(interpolate_hybrid_to_pressure_levels, xarray=True, fieldlist=True, array=True)(
        data, target_p, sp, **_kwargs
    )


@overload
def interpolate_hybrid_to_height_levels(
    data: "ArrayLike",
    target_h: "ArrayLike",
    t: "ArrayLike",
    q: "ArrayLike",
    zs: "ArrayLike",
    sp: "ArrayLike",
    A: "ArrayLike",
    B: "ArrayLike",
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: "ArrayLike | None" = None,
    aux_bottom_h: "ArrayLike | None" = None,
    aux_top_data: "ArrayLike | None" = None,
    aux_top_h: "ArrayLike | None" = None,
    vertical_dim: "int | None" = None,
) -> "ArrayLike": ...


@overload
def interpolate_hybrid_to_height_levels(
    data: "xarray.DataArray",
    target_h: "ArrayLike | xarray.DataArray",
    t: "xarray.DataArray",
    q: "xarray.DataArray",
    zs: "xarray.DataArray | float | None",
    sp: "xarray.DataArray | float",
    A: "ArrayLike | xarray.DataArray",
    B: "ArrayLike | xarray.DataArray",
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: "xarray.DataArray | float | None" = None,
    aux_bottom_h: "xarray.DataArray | float | None" = None,
    aux_top_data: "xarray.DataArray | float | None" = None,
    aux_top_h: "xarray.DataArray | float | None" = None,
    vertical_dim: "str | None" = None,
) -> "xarray.DataArray": ...


@overload
def interpolate_hybrid_to_height_levels(
    data: "xarray.DataArray",
    target_h: "ArrayLike | xarray.DataArray",
    t: "xarray.DataArray",
    q: "xarray.DataArray",
    zs: "xarray.DataArray | float | None",
    sp: "xarray.DataArray | float",
    A: "ArrayLike | xarray.DataArray | None" = None,
    B: "ArrayLike | xarray.DataArray | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: "xarray.DataArray | float | None" = None,
    aux_bottom_h: "xarray.DataArray | float | None" = None,
    aux_top_data: "xarray.DataArray | float | None" = None,
    aux_top_h: "xarray.DataArray | float | None" = None,
    vertical_dim: "str | None" = None,
) -> "xarray.DataArray": ...


@overload
def interpolate_hybrid_to_height_levels(
    data: "FieldList",
    target_h: "ArrayLike | FieldList | Field",
    t: "FieldList",
    q: "FieldList",
    zs: "FieldList | Field | None",
    sp: "FieldList | Field",
    A: "ArrayLike | None" = None,
    B: "ArrayLike | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: "float | FieldList | Field | None" = None,
    aux_bottom_h: "float | FieldList | Field | None" = None,
    aux_top_data: "float | FieldList | Field | None" = None,
    aux_top_h: "float | FieldList | Field | None" = None,
    vertical_dim: None = None,
    column_keys: "list[str] | None" = None,
) -> "FieldList": ...


# the deprecated ``za`` keyword argument (instead of ``zs``)
@overload
def interpolate_hybrid_to_height_levels(
    data: "ArrayLike",
    target_h: "ArrayLike",
    t: "ArrayLike",
    q: "ArrayLike",
    *,
    sp: "ArrayLike",
    za: "ArrayLike",
    A: "ArrayLike",
    B: "ArrayLike",
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: "ArrayLike | None" = None,
    aux_bottom_h: "ArrayLike | None" = None,
    aux_top_data: "ArrayLike | None" = None,
    aux_top_h: "ArrayLike | None" = None,
    vertical_dim: "int | None" = None,
) -> "ArrayLike": ...


@overload
def interpolate_hybrid_to_height_levels(
    data: "xarray.DataArray",
    target_h: "ArrayLike | xarray.DataArray",
    t: "xarray.DataArray",
    q: "xarray.DataArray",
    *,
    sp: "xarray.DataArray | float",
    za: "xarray.DataArray | float | None",
    A: "ArrayLike | xarray.DataArray",
    B: "ArrayLike | xarray.DataArray",
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: "xarray.DataArray | float | None" = None,
    aux_bottom_h: "xarray.DataArray | float | None" = None,
    aux_top_data: "xarray.DataArray | float | None" = None,
    aux_top_h: "xarray.DataArray | float | None" = None,
    vertical_dim: "str | None" = None,
) -> "xarray.DataArray": ...


@overload
def interpolate_hybrid_to_height_levels(
    data: "FieldList",
    target_h: "ArrayLike | FieldList | Field",
    t: "FieldList",
    q: "FieldList",
    *,
    sp: "FieldList | Field",
    za: "FieldList | Field | None",
    A: "ArrayLike | None" = None,
    B: "ArrayLike | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: "float | FieldList | Field | None" = None,
    aux_bottom_h: "float | FieldList | Field | None" = None,
    aux_top_data: "float | FieldList | Field | None" = None,
    aux_top_h: "float | FieldList | Field | None" = None,
    vertical_dim: None = None,
    column_keys: "list[str] | None" = None,
) -> "FieldList": ...


def interpolate_hybrid_to_height_levels(
    data: "ArrayLike | xarray.DataArray | FieldList",
    target_h: "ArrayLike | xarray.DataArray | FieldList | Field",
    t: "ArrayLike | xarray.DataArray | FieldList",
    q: "ArrayLike | xarray.DataArray | FieldList",
    zs: "ArrayLike | xarray.DataArray | FieldList | Field | float | None" = _UNSET,
    sp: "ArrayLike | xarray.DataArray | FieldList | Field | float" = _UNSET,
    A: "ArrayLike | xarray.DataArray | None" = None,
    B: "ArrayLike | xarray.DataArray | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: "ArrayLike | xarray.DataArray | float | FieldList | Field | None" = None,
    aux_bottom_h: "ArrayLike | xarray.DataArray | float | FieldList | Field | None" = None,
    aux_top_data: "ArrayLike | xarray.DataArray | float | FieldList | Field | None" = None,
    aux_top_h: "ArrayLike | xarray.DataArray | float | FieldList | Field | None" = None,
    vertical_dim: "int | str | None" = None,
    column_keys: "list[str] | None" = None,
    *,
    za: "ArrayLike | xarray.DataArray | FieldList | Field | float | None" = _UNSET,
) -> "ArrayLike | xarray.DataArray | FieldList":
    r"""Interpolate data from hybrid full-levels (IFS model levels) to height levels.

    Parameters
    ----------
    data : array-like | xarray.DataArray | FieldList
        Data to be interpolated. Levels must be in ascending order with respect to the model
        level number. The axis, dimension or fields corresponding to the vertical coordinate
        are defined by ``vertical_dim``.
    target_h : array-like | xarray.DataArray | FieldList | Field
        Target height levels (m) to which ``data`` will be interpolated. The accepted form depends
        on the type of ``data``:

        - array-like: a scalar, a 1D array, or a multidimensional array whose non-vertical
          axes match those of ``data``.
        - xarray.DataArray: a number, a list, a 1D array or a DataArray with the dimension
          ``vertical_dim`` holding the target levels.
        - FieldList: a number, a 1D array, or a Field/FieldList whose values are the target
          heights.

        The type of the height and the reference level are defined by ``h_type`` and
        ``h_reference``.
    t : array-like | xarray.DataArray | FieldList
        Temperature on hybrid full-levels (K). Must have the same shape, level range and order
        as ``data``.
    q : array-like | xarray.DataArray | FieldList
        Specific humidity on hybrid full-levels (kg/kg). Must have the same shape, level range
        and order as ``t``.
    zs : array-like | xarray.DataArray | FieldList | Field | float | None
        Surface geopotential (m2/s2). Not used when ``h_type`` is ``"geopotential"`` and
        ``h_reference`` is ``"ground"``.
    sp : array-like | xarray.DataArray | FieldList | Field | float
        Surface pressure (Pa).
    A : array-like | xarray.DataArray | None, optional
        A-coefficients defining the hybrid levels. Required for array-like input; with xarray
        input they are read from the CF metadata of the data when None (see Notes). If None
        (default), must be resolvable from metadata (FieldList only).
        See :func:`hybrid_level_parameters` for details.
    B : array-like | xarray.DataArray | None, optional
        B-coefficients defining the hybrid levels. Must have the same size as ``A``. Required
        for array-like input; with xarray input they are read from the CF metadata of the data
        when None (see Notes). If None (default), must be resolvable from metadata (FieldList
        only).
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
    aux_bottom_data : array-like | xarray.DataArray | float | FieldList | Field | None, optional
        Auxiliary data for interpolation to heights between the bottom hybrid full-level
        and ``aux_bottom_h``. See the concrete implementations for details.
    aux_bottom_h : array-like | xarray.DataArray | float | FieldList | Field | None, optional
        Heights (m) of ``aux_bottom_data``.
    aux_top_data : array-like | xarray.DataArray | float | FieldList | Field | None, optional
        Auxiliary data for interpolation to heights above the top hybrid full-level and
        below ``aux_top_h``. See the concrete implementations for details.
    aux_top_h : array-like | xarray.DataArray | float | FieldList | Field | None, optional
        Heights (m) of ``aux_top_data``.
    vertical_dim : int | str | None, optional
        Vertical dimension specification. The accepted form depends on the type of ``data``:

        - array-like: the number of the axis corresponding to the vertical coordinate in the
          input and output arrays (default: 0).
        - xarray.DataArray: the name of the vertical dimension in the input and the output
          (default: "z").
        - FieldList: this keyword argument is not supported.

    column_keys : list of str | None, optional
        Only for FieldList input. Metadata keys (as in :py:meth:`earthkit.data.Field.get`)
        identifying a vertical column: fields with equal values for these keys form a column.
        Vertical keys are not allowed. When None (default) the automatic identity (all the
        non-vertical metadata) is used. It is not supported for array-like and
        xarray.DataArray input.
    za : array-like | xarray.DataArray | FieldList | Field | float | None, optional
        Deprecated keyword-only alias of ``zs``. Passing both ``za`` and ``zs`` raises a
        TypeError.

        .. deprecated:: 1.4.0
            Use ``zs`` instead.

    Returns
    -------
    array-like | xarray.DataArray | FieldList
        Data interpolated to the target height levels. Values outside the available height
        range are set to nan. See the concrete implementations for details.


    See Also
    --------
    interpolate_monotonic


    Notes
    -----
    With xarray input the ``A`` and ``B`` coefficients which are not passed are read from the CF
    metadata of ``data``: open the file with ``xr.open_dataset(f, decode_coords="all")`` so that
    the data carries its parametric vertical coordinate. They can only be read when the
    coordinate defines its terms at the half levels, and a :class:`xarray.DataArray` cannot carry
    the (level, bounds) variables of the half levels: a parametric coordinate coming from a
    netCDF file therefore raises a ValueError pointing to :func:`pressure_on_parametric_levels`
    and :func:`height_on_parametric_levels`, the functions to use for a parametric CF coordinate.
    Explicitly passed coefficients always take priority.


    Implementations
    ---------------
    :func:`interpolate_hybrid_to_height_levels` calls one of the following implementations
    depending on the type of the input arguments:

    - :py:meth:`earthkit.meteo.vertical.array.interpolate_hybrid_to_height_levels` for array-like
    - :py:meth:`earthkit.meteo.vertical.xarray.interpolate_hybrid_to_height_levels` for xarray.DataArray
    - :py:meth:`earthkit.meteo.vertical.fieldlist.interpolate_hybrid_to_height_levels` for FieldList

    The function returns an object of the same type as the ``data`` argument.
    """
    # ``zs`` and ``sp`` have a default only to allow ``za`` to replace ``zs``
    if za is not _UNSET:
        if zs is not _UNSET:
            raise TypeError(
                "interpolate_hybrid_to_height_levels() got both 'zs' and 'za'. "
                "'za' is a deprecated alias of 'zs', use 'zs' only"
            )
        warnings.warn(
            deprecation.DeprecatedWarning(
                "interpolate_hybrid_to_height_levels(za=...)",
                deprecated_in="1.4.0",
                removed_in=None,
                details="Use 'zs' instead of 'za'.",
            ),
            stacklevel=2,
        )
        zs = za
    elif zs is _UNSET:
        raise TypeError("interpolate_hybrid_to_height_levels() missing required argument: 'zs'")
    if sp is _UNSET:
        raise TypeError("interpolate_hybrid_to_height_levels() missing required argument: 'sp'")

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
    _add_optional(_kwargs, vertical_dim=vertical_dim, column_keys=column_keys)

    return dispatch(interpolate_hybrid_to_height_levels, xarray=True, fieldlist=True, array=True)(
        data, target_h, t, q, zs, sp, **_kwargs
    )


@overload
def pressure_on_parametric_levels(
    data: "Mapping[str, ArrayLike]",
    standard_name: str | None = None,
    terms: "Mapping[str, ArrayLike] | None" = None,
    half_terms: "Mapping[str, ArrayLike] | None" = None,
    output: "Literal['full', 'half', 'alpha', 'delta'] | list | tuple" = "full",
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    vertical_dim: "int | None" = None,
    units: "Mapping[str, str] | None" = None,
    level_order: "Literal['auto', 'top_to_surface', 'surface_to_top'] | None" = None,
) -> "ArrayLike | tuple[ArrayLike, ...]": ...


@overload
def pressure_on_parametric_levels(
    data: "xarray.Dataset | xarray.DataArray",
    standard_name: str | None = None,
    terms: "Any" = None,
    half_terms: "Mapping[str, ArrayLike] | None" = None,
    output: "Literal['full', 'half', 'alpha', 'delta'] | list | tuple" = "full",
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    vertical_dim: "str | None" = None,
) -> "xarray.DataArray | tuple[xarray.DataArray, ...]": ...


@overload
def pressure_on_parametric_levels(
    data: "FieldList",
    standard_name: str | None = None,
    terms: "Mapping[str, Any] | None" = None,
    half_terms: "Mapping[str, ArrayLike] | None" = None,
    output: "Literal['full', 'half', 'alpha', 'delta'] | list | tuple" = "full",
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    column_keys: "list[str] | None" = None,
) -> "FieldList | tuple[FieldList, ...]": ...


def pressure_on_parametric_levels(
    data: "Mapping[str, ArrayLike] | xarray.Dataset | xarray.DataArray | FieldList | Any",
    standard_name: str | None = None,
    terms: Any = None,
    half_terms: "Mapping[str, ArrayLike] | None" = None,
    output: "str | list | tuple" = "full",
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    vertical_dim: "int | str | None" = None,
    column_keys: "list[str] | None" = None,
    units: "Mapping[str, str] | None" = None,
    level_order: "Literal['auto', 'top_to_surface', 'surface_to_top'] | None" = None,
) -> "ArrayLike | xarray.DataArray | FieldList | tuple":
    r"""Compute pressure and related parameters on CF parametric vertical levels.

    The pressure of the levels of a parametric vertical coordinate is evaluated from the
    formula of the coordinate, given either as a mapping of its CF (Appendix D) formula terms,
    read from the CF metadata of an xarray object or read from the GRIB metadata of a
    FieldList.

    Parameters
    ----------
    data : mapping | xarray.Dataset | xarray.DataArray | FieldList
        The vertical coordinate, in one of the following forms:

        - mapping: the CF formula terms of the coordinate, as a mapping of term name
          (``"a"``, ``"b"``, ``"ap"``, ``"sigma"``, ``"lev"``, ``"eta"``, ``"ps"``, ``"p0"``,
          ``"ptop"``) to array-like or scalar values. The level-dependent terms are 1D arrays
          with one value per full level, and ``standard_name`` is required. A
          ``ParametricCoordinate`` (see :py:meth:`earthkit.meteo.vertical.array.ParametricCoordinate`)
          is also accepted.
        - xarray.Dataset | xarray.DataArray: data carrying a parametric CF vertical coordinate,
          typically ``xr.open_dataset(f, decode_coords="all")``. A Dataset also carries the
          bounds of the coordinate, i.e. its terms at the half levels, while a DataArray only
          carries the terms at the full levels: the "half", "alpha" and "delta" outputs then
          need ``half_terms`` or ``half_levels="midpoint"``.
        - FieldList: fields on parametric GRIB levels, one field for each full level of every
          vertical column. The level definition is read from the raw GRIB metadata of the
          "hybrid" (105/109), "hybridPressure" (119), "sigma" (GRIB2 104) and "hybridHeight"
          (118) level types; the "generalVerticalLayer" (150) levels of ICON have no pressure.
          The field list can also hold the surface pressure: the "sp" or "lnsp" field(s).

    standard_name : str, optional
        CF standard_name of the vertical coordinate. Required with a mapping; with an xarray
        object or a FieldList it selects the coordinate to read when there are several, or
        overrides the one of the metadata.
    terms : mapping | xarray object | FieldList | Field | number, optional
        Values overriding the terms read from ``data``, term by term. For FieldList input the
        ``ps`` term is the surface pressure, required when it is not one of the fields of
        ``data``: a Field or FieldList with one field per column (or a single one for all the
        columns) or a number.
    half_terms : mapping, optional
        Level-dependent terms at the half levels (the layer interfaces): 1D arrays of length
        :math:`NLEV + 1` or ``(NLEV, 2)`` CF bounds arrays.
    output : str | list | tuple, default="full"
        The outputs to return, as a single name or a list/tuple of names:

        - ``"full"``: pressure (Pa) on the full levels, from the formula of the coordinate
          when it defines its terms at the full levels and from the mean of the interfaces
          when it only defines the half levels.
        - ``"half"``: pressure (Pa) on the half levels (:math:`NLEV + 1` interfaces).
        - ``"alpha"``: the alpha parameter of the layer scheme, and ``"delta"``: its delta
          parameter (the log-pressure difference of the interfaces of a layer), as in
          :func:`pressure_on_hybrid_levels`.

    half_levels : {"bounds", "midpoint"}, default="bounds"
        What to do when the interfaces are needed and the data does not define them:
        ``"bounds"`` raises a ValueError, ``"midpoint"`` reconstructs them from the full-level
        terms with the surface-upward recurrence :math:`c_{k-1/2} = 2 c_k - c_{k+1/2}`, which
        is only possible for the linear coordinates with a known surface value, and is
        validated. Nothing is ever reconstructed automatically.
    vertical_dim : int | str | None, optional
        Vertical dimension specification. The accepted form depends on the type of ``data``:

        - mapping: the number of the axis corresponding to the vertical coordinate in the
          output arrays (default: 0).
        - xarray object: the name of the vertical dimension of the full-level outputs
          (default: the one of the CF coordinate). The "half" output has the dimension
          ``f"{vertical_dim}_half"``.
        - FieldList: this keyword argument is not supported.

    column_keys : list of str | None, optional
        Only for FieldList input. Metadata keys (as in :py:meth:`earthkit.data.Field.get`)
        identifying a vertical column: fields with equal values for these keys form a column.
        Vertical keys are not allowed. When None (default) the automatic identity (all the
        non-vertical metadata) is used. It is not supported for a mapping and for xarray input.
    units : mapping, optional
        Only for a mapping. Units of the dimensional terms: term name -> unit string (e.g.
        ``{"ps": "hPa"}``); the values are converted to SI. Missing units are taken as Pa. See
        :py:meth:`earthkit.meteo.vertical.array.pressure_on_parametric_levels`. The units of an
        xarray object and of a FieldList are read from their metadata.
    level_order : {"auto", "top_to_surface", "surface_to_top"}, optional
        Only for a mapping. Order of the level-dependent terms; "auto" (default) infers it from
        the values. The results keep the order of the input. The order of an xarray object and
        of a FieldList is read from their metadata.

    Returns
    -------
    array-like | xarray.DataArray | FieldList | tuple
        One result per requested ``output``, in the order of ``output`` (a single object when
        only one is requested): pressure (Pa) and/or the related parameters on the parametric
        levels, of the same type as ``data``. The vertical axis/dimension/fields are the ones
        of the input, and the half-level results have :math:`NLEV + 1` levels.

    Raises
    ------
    ValueError
        For an unsupported vertical coordinate (including the height-based ones, which have no
        pressure: use :func:`height_on_parametric_levels`), for unknown or missing formula
        terms, for incompatible units, for missing interfaces with
        ``half_levels="bounds"``, or when a failed midpoint reconstruction is validated.

    See Also
    --------
    height_on_parametric_levels
    pressure_on_hybrid_levels
    interpolate_parametric_to_pressure_levels


    Notes
    -----
    The pressure-based CF (Appendix D) atmosphere coordinates, with the surface pressure
    :math:`p_s`, are:

    - ``atmosphere_ln_pressure_coordinate``: :math:`p = p_0 e^{-lev}`
    - ``atmosphere_sigma_coordinate``: :math:`p = p_{top} + \sigma (p_s - p_{top})`
    - ``atmosphere_hybrid_sigma_pressure_coordinate``: :math:`p = a p_0 + b p_s`, also
      written :math:`p = ap + b p_s` with the pressure term ``ap``
    - ``atmosphere_hybrid_sigma_ln_pressure_coordinate``: :math:`p = p_0 \eta (p_s/p_0)^b`

    The height-based ones, ``atmosphere_hybrid_height_coordinate`` and
    ``atmosphere_sleve_coordinate``, raise a ValueError pointing to
    :func:`height_on_parametric_levels`.

    A term which the data does not define is taken as zero, so a coordinate written
    :math:`p = b p_s` needs no ``a`` and no ``p0``, and a sigma coordinate without ``ptop`` is
    :math:`p = \sigma p_s`. Term names are matched case-insensitively.

    A coordinate of the form :math:`p = A + B p_s` (ln-pressure, sigma, hybrid sigma
    pressure, and the GRIB "hybrid" and "hybridPressure" level types) whose input has
    half-level terms only, or whose full-level terms are the midpoints of the half-level ones,
    is delegated to :func:`pressure_on_hybrid_levels`: the results are then identical to the
    hybrid definition. All the other cases evaluate the formula directly.


    Implementations
    ---------------
    :func:`pressure_on_parametric_levels` calls one of the following implementations depending
    on the type of the ``data`` argument:

    - :py:meth:`earthkit.meteo.vertical.array.pressure_on_parametric_levels` for a mapping of
      CF formula terms (array-like)
    - :py:meth:`earthkit.meteo.vertical.xarray.pressure_on_parametric_levels` for an
      xarray.Dataset or xarray.DataArray
    - :py:meth:`earthkit.meteo.vertical.fieldlist.pressure_on_parametric_levels` for FieldList

    The function returns an object of the same type as the ``data`` argument.


    Examples
    --------
    The pressure of a CF sigma coordinate, from a mapping of its formula terms:

    >>> import numpy as np
    >>> from earthkit.meteo.vertical import pressure_on_parametric_levels
    >>> pressure_on_parametric_levels(
    ...     {"sigma": [0.2, 0.7], "ps": 1e5}, standard_name="atmosphere_sigma_coordinate"
    ... )
    array([20000., 70000.])

    From an xarray object, where the coordinate and its terms are read from the CF metadata:

    >>> import xarray as xr
    >>> ds = xr.open_dataset("parametric_hybrid_ap_137.nc", decode_coords="all")
    >>> p = pressure_on_parametric_levels(ds)  # the interfaces of the Dataset are available
    >>> p = pressure_on_parametric_levels(ds.t, output="full")  # a DataArray: full levels only
    """
    _kwargs = dict(
        standard_name=standard_name,
        terms=terms,
        half_terms=half_terms,
        output=output,
        half_levels=half_levels,
    )
    _add_optional(_kwargs, vertical_dim=vertical_dim, column_keys=column_keys, units=units, level_order=level_order)

    if _is_array_input(data):
        from earthkit.meteo.vertical import array

        return array.pressure_on_parametric_levels(data, **_kwargs)

    return dispatch(pressure_on_parametric_levels, match="data", xarray=True, fieldlist=True, array=True)(
        data, **_kwargs
    )


@overload
def height_on_parametric_levels(
    data: "Mapping[str, ArrayLike]",
    standard_name: str | None = None,
    terms: "Mapping[str, ArrayLike] | None" = None,
    half_terms: "Mapping[str, ArrayLike] | None" = None,
    t: "ArrayLike | None" = None,
    q: "ArrayLike | None" = None,
    zs: "ArrayLike | float | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    output: "Literal['full', 'half'] | list | tuple" = "full",
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    vertical_dim: "int | None" = None,
    units: "Mapping[str, str] | None" = None,
    level_order: "Literal['auto', 'top_to_surface', 'surface_to_top'] | None" = None,
) -> "ArrayLike | tuple[ArrayLike, ...]": ...


@overload
def height_on_parametric_levels(
    data: "xarray.Dataset | xarray.DataArray",
    standard_name: str | None = None,
    terms: "Any" = None,
    half_terms: "Mapping[str, ArrayLike] | None" = None,
    t: "xarray.DataArray | None" = None,
    q: "xarray.DataArray | None" = None,
    zs: "xarray.DataArray | float | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    output: "Literal['full', 'half'] | list | tuple" = "full",
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    vertical_dim: "str | None" = None,
) -> "xarray.DataArray | tuple[xarray.DataArray, ...]": ...


@overload
def height_on_parametric_levels(
    data: "FieldList",
    standard_name: str | None = None,
    terms: "Mapping[str, Any] | None" = None,
    half_terms: "Mapping[str, ArrayLike] | None" = None,
    t: "FieldList | None" = None,
    q: "FieldList | None" = None,
    zs: "FieldList | Field | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    output: "Literal['full', 'half'] | list | tuple" = "full",
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    column_keys: "list[str] | None" = None,
) -> "FieldList | tuple[FieldList, ...]": ...


def height_on_parametric_levels(
    data: "Mapping[str, ArrayLike] | xarray.Dataset | xarray.DataArray | FieldList | Any",
    standard_name: str | None = None,
    terms: Any = None,
    half_terms: "Mapping[str, ArrayLike] | None" = None,
    t: "ArrayLike | xarray.DataArray | FieldList | None" = None,
    q: "ArrayLike | xarray.DataArray | FieldList | None" = None,
    zs: "ArrayLike | xarray.DataArray | FieldList | Field | float | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    output: "str | list | tuple" = "full",
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    vertical_dim: "int | str | None" = None,
    column_keys: "list[str] | None" = None,
    units: "Mapping[str, str] | None" = None,
    level_order: "Literal['auto', 'top_to_surface', 'surface_to_top'] | None" = None,
) -> "ArrayLike | xarray.DataArray | FieldList | tuple":
    r"""Compute the height on CF parametric vertical levels.

    For a height-based vertical coordinate the height comes from the formula of the
    coordinate; for a pressure-based one it comes from the same hydrostatic integration as
    :func:`height_on_hybrid_levels`, which needs the temperature, the specific humidity and
    the surface geopotential.

    Parameters
    ----------
    data : mapping | xarray.Dataset | xarray.DataArray | FieldList
        The vertical coordinate, as in :func:`pressure_on_parametric_levels`: a mapping of CF
        formula terms (with ``standard_name``), an xarray object carrying a parametric CF
        vertical coordinate or a FieldList on parametric GRIB levels. For FieldList input the
        height is defined for the height-based "hybridHeight" (118) levels, for the
        "generalVerticalLayer" (150, ICON) levels with the interface heights passed as
        ``terms={"hhl": ...}`` and, by the hydrostatic integration, for the pressure-based
        "hybrid" (105/109), "hybridPressure" (119) and "sigma" (GRIB2 104) levels.
    standard_name : str, optional
        CF standard_name of the vertical coordinate. Required with a mapping.
    terms : mapping | xarray object | FieldList | Field | number, optional
        Values overriding the terms read from ``data``, term by term. For FieldList input the
        ``orog`` term is the orography of a "hybridHeight" coordinate and the ``hhl`` term the
        field list of interface heights of a "generalVerticalLayer" coordinate.
    half_terms : mapping, optional
        Level-dependent terms at the half levels (the layer interfaces).
    t : array-like | xarray.DataArray | FieldList | None, optional
        Temperature (K) on the parametric full levels. Required for a pressure-based
        coordinate, unused for a height-based one. For FieldList input it can be part of
        ``data``, which then also holds the surface pressure.
    q : array-like | xarray.DataArray | FieldList | None, optional
        Specific humidity (kg/kg) on the same levels as ``t``. Required for a pressure-based
        coordinate.
    zs : array-like | xarray.DataArray | FieldList | Field | float | None, optional
        Surface geopotential (m2/s2). Required for a pressure-based coordinate, unless
        ``h_type`` is ``"geopotential"`` and ``h_reference`` is ``"ground"``. For the
        ``atmosphere_hybrid_height_coordinate`` it is the orography (``orog = zs / g``) when
        the ``orog`` term is not defined.
    alpha_top : {"ifs", "arpege"}, default="ifs"
        Option to initialise alpha at the top of the model atmosphere, for the pressure-based
        coordinates. See :func:`pressure_on_hybrid_levels` for details.
    h_type : {"geometric", "geopotential"}, default="geometric"
        Type of height to compute: geometric (m) or geopotential height (m).
    h_reference : {"ground", "sea"}, default="ground"
        Reference level of the height: the ground/surface or the sea level.
    output : str | list | tuple, default="full"
        The outputs to return: ``"full"`` (the level values) and/or ``"half"`` (the layer
        interfaces). The height at the interfaces is only defined for a height-based
        coordinate.
    half_levels : {"bounds", "midpoint"}, default="bounds"
        Behaviour when the interfaces are needed and the data does not define them. See
        :func:`pressure_on_parametric_levels`.
    vertical_dim : int | str | None, optional
        Vertical dimension specification, as in :func:`pressure_on_parametric_levels`: the
        axis number for a mapping, the dimension name for an xarray object (default: the one
        of the CF coordinate, or of ``t`` for a pressure-based coordinate) and not supported
        for FieldList input.
    column_keys : list of str | None, optional
        Only for FieldList input. Metadata keys identifying a vertical column. See
        :func:`pressure_on_parametric_levels`.
    units : mapping, optional
        Only for a mapping. Units of the dimensional terms: term name -> unit string (e.g.
        ``{"orog": "km"}``); the values are converted to SI. Missing units are taken as Pa for
        the pressure terms and m for the height terms.
    level_order : {"auto", "top_to_surface", "surface_to_top"}, optional
        Only for a mapping. Order of the level-dependent terms; "auto" (default) infers it
        from the values. The results keep the order of the input.

    Returns
    -------
    array-like | xarray.DataArray | FieldList | tuple
        Height (m) on the parametric levels, with respect to ``h_reference`` and of the type
        ``h_type``: one result per requested ``output``, in the order of ``output`` (a single
        object when only one is requested), of the same type as ``data``. For a pressure-based
        coordinate the layout follows ``t``; for a height-based one the vertical axis comes
        first, followed by the dimensions of the surface terms.

    Raises
    ------
    ValueError
        For an unsupported vertical coordinate, for unknown or missing formula terms (the
        orography of a height-based coordinate, ``t``, ``q`` or ``zs`` of a pressure-based
        one), for incompatible units, for the ``"half"`` output of a pressure-based coordinate
        and for a pressure-based coordinate whose full levels are not the midpoints of its
        interfaces (the hydrostatic integration would place the layers at the wrong levels).

    See Also
    --------
    pressure_on_parametric_levels
    height_on_hybrid_levels
    interpolate_parametric_to_height_levels


    Notes
    -----
    The height-based CF (Appendix D) atmosphere coordinates are:

    - ``atmosphere_hybrid_height_coordinate``: :math:`z = a + b\,orog`, with the orography
      :math:`orog`
    - ``atmosphere_sleve_coordinate``: :math:`z = a z_{top} + b_1 z_{surf1} + b_2 z_{surf2}`

    Their formula gives the altitude above the geoid/datum, so ``h_reference="sea"`` returns
    that value and ``h_reference="ground"`` subtracts the surface altitude (``orog`` or
    ``zsurf1 + zsurf2``, or the bottom interface for the GRIB "generalVerticalLayer" levels).
    With ``h_type="geopotential"`` the absolute height of the level and the one of the surface
    are first converted with :func:`geopotential_height_from_geometric_height` and then
    subtracted.

    A pressure-based coordinate is integrated hydrostatically between the layer interfaces,
    as in :func:`height_on_hybrid_levels`, and the height of the interface of the surface
    pressure is the value of the formula there.


    Implementations
    ---------------
    :func:`height_on_parametric_levels` calls one of the following implementations depending on
    the type of the ``data`` argument:

    - :py:meth:`earthkit.meteo.vertical.array.height_on_parametric_levels` for a mapping of CF
      formula terms (array-like)
    - :py:meth:`earthkit.meteo.vertical.xarray.height_on_parametric_levels` for an
      xarray.Dataset or xarray.DataArray
    - :py:meth:`earthkit.meteo.vertical.fieldlist.height_on_parametric_levels` for FieldList

    The function returns an object of the same type as the ``data`` argument.


    Examples
    --------
    The height of a CF hybrid height coordinate, from a mapping of its formula terms:

    >>> from earthkit.meteo.vertical import height_on_parametric_levels
    >>> height_on_parametric_levels(
    ...     {"a": [1000.0, 500.0], "b": [0.5, 1.0], "orog": 100.0},
    ...     standard_name="atmosphere_hybrid_height_coordinate",
    ... )
    array([950., 500.])

    The height on the pressure-based levels of an xarray object, with the hydrostatic
    integration:

    >>> import xarray as xr
    >>> ds = xr.open_dataset("parametric_hybrid_ap_137.nc", decode_coords="all")
    >>> h = height_on_parametric_levels(ds, t=ds.t, q=ds.q, zs=ds.zs)
    """
    _kwargs = dict(
        standard_name=standard_name,
        terms=terms,
        half_terms=half_terms,
        t=t,
        q=q,
        zs=zs,
        alpha_top=alpha_top,
        h_type=h_type,
        h_reference=h_reference,
        output=output,
        half_levels=half_levels,
    )
    _add_optional(_kwargs, vertical_dim=vertical_dim, column_keys=column_keys, units=units, level_order=level_order)

    if _is_array_input(data):
        from earthkit.meteo.vertical import array

        return array.height_on_parametric_levels(data, **_kwargs)

    return dispatch(height_on_parametric_levels, match="data", xarray=True, fieldlist=True, array=True)(data, **_kwargs)


@overload
def interpolate_parametric_to_pressure_levels(
    data: "ArrayLike",
    target_p: "ArrayLike",
    standard_name: str | None = None,
    terms: "Mapping[str, ArrayLike] | None" = None,
    half_terms: "Mapping[str, ArrayLike] | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: "ArrayLike | None" = None,
    aux_bottom_p: "ArrayLike | None" = None,
    aux_top_data: "ArrayLike | None" = None,
    aux_top_p: "ArrayLike | None" = None,
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    vertical_dim: "int | None" = None,
    units: "Mapping[str, str] | None" = None,
    level_order: "Literal['auto', 'top_to_surface', 'surface_to_top'] | None" = None,
) -> "ArrayLike": ...


@overload
def interpolate_parametric_to_pressure_levels(
    data: "xarray.DataArray",
    target_p: "ArrayLike | xarray.DataArray",
    standard_name: str | None = None,
    terms: "Any" = None,
    half_terms: "Mapping[str, ArrayLike] | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: "xarray.DataArray | float | None" = None,
    aux_bottom_p: "xarray.DataArray | float | None" = None,
    aux_top_data: "xarray.DataArray | float | None" = None,
    aux_top_p: "xarray.DataArray | float | None" = None,
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    vertical_dim: "str | None" = None,
) -> "xarray.DataArray": ...


@overload
def interpolate_parametric_to_pressure_levels(
    data: "FieldList",
    target_p: "ArrayLike | FieldList | Field",
    standard_name: str | None = None,
    terms: "Mapping[str, Any] | None" = None,
    half_terms: "Mapping[str, ArrayLike] | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: "float | FieldList | Field | None" = None,
    aux_bottom_p: "float | FieldList | Field | None" = None,
    aux_top_data: "float | FieldList | Field | None" = None,
    aux_top_p: "float | FieldList | Field | None" = None,
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    column_keys: "list[str] | None" = None,
) -> "FieldList": ...


def interpolate_parametric_to_pressure_levels(
    data: "ArrayLike | xarray.DataArray | FieldList",
    target_p: "ArrayLike | xarray.DataArray | FieldList | Field",
    standard_name: str | None = None,
    terms: Any = None,
    half_terms: "Mapping[str, ArrayLike] | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: "ArrayLike | xarray.DataArray | float | FieldList | Field | None" = None,
    aux_bottom_p: "ArrayLike | xarray.DataArray | float | FieldList | Field | None" = None,
    aux_top_data: "ArrayLike | xarray.DataArray | float | FieldList | Field | None" = None,
    aux_top_p: "ArrayLike | xarray.DataArray | float | FieldList | Field | None" = None,
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    vertical_dim: "int | str | None" = None,
    column_keys: "list[str] | None" = None,
    units: "Mapping[str, str] | None" = None,
    level_order: "Literal['auto', 'top_to_surface', 'surface_to_top'] | None" = None,
) -> "ArrayLike | xarray.DataArray | FieldList":
    r"""Interpolate data from CF parametric full levels to pressure levels.

    Counterpart of :func:`interpolate_hybrid_to_pressure_levels` for the CF (Appendix D)
    parametric vertical coordinates: the data is interpolated from the pressure of the levels it
    sits on, evaluated with the formula of the coordinate at its full levels, and only from the
    midpoints of the layer interfaces when the coordinate does not define its terms there.

    Parameters
    ----------
    data : array-like | xarray.DataArray | FieldList
        Data to be interpolated, on the parametric full levels. The axis, dimension or fields
        corresponding to the vertical coordinate are defined by ``vertical_dim``. For array-like
        input the vertical coordinate is described by ``terms``, which is required. For xarray
        input ``data`` carries the parametric CF vertical coordinate; for FieldList input the
        level definition is read from the GRIB metadata of the fields (see
        :func:`pressure_on_parametric_levels` for the supported level types). A contiguous
        subset of the levels of the coordinate, including the bottom-most one, is allowed.
    target_p : array-like | xarray.DataArray | FieldList | Field
        Target pressure levels (Pa): a number, a list or a 1D array, or a multidimensional
        array/DataArray/FieldList whose vertical axis/dimension/fields hold the targets.
    standard_name : str, optional
        CF standard_name of the vertical coordinate. Required with array-like input, and used
        with the other input types only to select or override the coordinate of the data.
    terms : mapping | xarray object | ParametricCoordinate | FieldList | Field | number, optional
        The vertical coordinate the data sits on. Required for array-like input: a mapping of CF
        formula term names to values or a ``ParametricCoordinate``. With an xarray object it
        overrides the coordinate carried by ``data``, term by term (pass a Dataset to get its
        layer interfaces); with FieldList input the ``ps`` term is the surface pressure,
        required when it is not one of the fields of ``data``.
    half_terms : mapping, optional
        Level-dependent terms at the half levels (the layer interfaces).
    alpha_top : {"ifs", "arpege"}, default="ifs"
        Option to initialise alpha at the top of the model atmosphere. Only used when the call
        is delegated to :func:`interpolate_hybrid_to_pressure_levels`.
    interpolation : {"linear", "log", "nearest"}, default="linear"
        Interpolation mode in pressure: linear, linear in log-pressure or nearest level.
    aux_bottom_data : array-like | xarray.DataArray | float | FieldList | Field | None, optional
        Auxiliary data for interpolation to pressures between the bottom parametric full-level
        and ``aux_bottom_p``. See the concrete implementations for details.
    aux_bottom_p : array-like | xarray.DataArray | float | FieldList | Field | None, optional
        Pressures (Pa) of ``aux_bottom_data``.
    aux_top_data : array-like | xarray.DataArray | float | FieldList | Field | None, optional
        Auxiliary data for interpolation to pressures above the top parametric full-level and
        below ``aux_top_p``.
    aux_top_p : array-like | xarray.DataArray | float | FieldList | Field | None, optional
        Pressures (Pa) of ``aux_top_data``.
    half_levels : {"bounds", "midpoint"}, default="bounds"
        Behaviour when the interfaces are needed and the data does not define them. See
        :func:`pressure_on_parametric_levels`.
    vertical_dim : int | str | None, optional
        Vertical dimension specification. The accepted form depends on the type of ``data``:

        - array-like: the number of the axis corresponding to the vertical coordinate in
          ``data``, in a multidimensional ``target_p`` and in the output (default: 0).
        - xarray.DataArray: the name of the vertical dimension in the input and the output
          (default: the one of the CF coordinate).
        - FieldList: this keyword argument is not supported.

    column_keys : list of str | None, optional
        Only for FieldList input. Metadata keys (as in :py:meth:`earthkit.data.Field.get`)
        identifying a vertical column: fields with equal values for these keys form a column.
        Vertical keys are not allowed. When None (default) the automatic identity (all the
        non-vertical metadata) is used. It is not supported for array-like and
        xarray.DataArray input.
    units : mapping, optional
        Only for array-like input. Units of the dimensional terms: term name -> unit string.
        See :func:`pressure_on_parametric_levels`.
    level_order : {"auto", "top_to_surface", "surface_to_top"}, optional
        Only for array-like input. Order of the level-dependent terms and of ``data``; "auto"
        (default) infers it from the values.

    Returns
    -------
    array-like | xarray.DataArray | FieldList
        Data interpolated to the target pressure levels. Values outside the pressure range of
        the levels are set to NaN, unless they are covered by the ``aux_*`` arguments. The type
        of height of the results is the one of the input. See the concrete implementations for
        details.

    Raises
    ------
    ValueError
        For the errors of :func:`pressure_on_parametric_levels` (unsupported or missing
        coordinate, unknown or missing terms, incompatible units, missing interfaces), for the
        height-based coordinates (which have no pressure: use
        :func:`interpolate_parametric_to_height_levels`) and for the GRIB
        "generalVerticalLayer" levels.

    See Also
    --------
    interpolate_hybrid_to_pressure_levels
    interpolate_parametric_to_height_levels
    pressure_on_parametric_levels
    interpolate_monotonic


    Notes
    -----
    The formulas of the supported CF coordinates are listed in
    :func:`pressure_on_parametric_levels`. A coordinate of the form :math:`p = A + B p_s` whose
    input has half-level terms only, or whose full-level terms are the midpoints of the
    half-level ones, is delegated to :func:`interpolate_hybrid_to_pressure_levels`: the results
    are then identical to the hybrid definition.


    Implementations
    ---------------
    :func:`interpolate_parametric_to_pressure_levels` calls one of the following
    implementations depending on the type of the ``data`` argument:

    - :py:meth:`earthkit.meteo.vertical.array.interpolate_parametric_to_pressure_levels` for
      array-like input
    - :py:meth:`earthkit.meteo.vertical.xarray.interpolate_parametric_to_pressure_levels` for
      xarray.DataArray
    - :py:meth:`earthkit.meteo.vertical.fieldlist.interpolate_parametric_to_pressure_levels`
      for FieldList

    The function returns an object of the same type as the ``data`` argument.


    Examples
    --------
    >>> from earthkit.meteo.vertical import interpolate_parametric_to_pressure_levels
    >>> interpolate_parametric_to_pressure_levels(
    ...     [280.0, 260.0],
    ...     [70000.0],
    ...     standard_name="atmosphere_sigma_coordinate",
    ...     terms={"sigma": [0.2, 0.7], "ps": 1e5},
    ... )
    array([260.])

    >>> import xarray as xr
    >>> ds = xr.open_dataset("parametric_hybrid_ap_137.nc", decode_coords="all")
    >>> res = interpolate_parametric_to_pressure_levels(ds.t, [85000.0, 50000.0])
    """
    _check_array_terms("interpolate_parametric_to_pressure_levels", data, terms)

    _kwargs = dict(
        standard_name=standard_name,
        terms=terms,
        half_terms=half_terms,
        alpha_top=alpha_top,
        interpolation=interpolation,
        aux_bottom_data=aux_bottom_data,
        aux_bottom_p=aux_bottom_p,
        aux_top_data=aux_top_data,
        aux_top_p=aux_top_p,
        half_levels=half_levels,
    )
    _add_optional(_kwargs, vertical_dim=vertical_dim, column_keys=column_keys, units=units, level_order=level_order)

    if _is_array_input(data):
        from earthkit.meteo.vertical import array

        return array.interpolate_parametric_to_pressure_levels(data, target_p, **_kwargs)

    return dispatch(interpolate_parametric_to_pressure_levels, match="data", xarray=True, fieldlist=True, array=True)(
        data, target_p, **_kwargs
    )


@overload
def interpolate_parametric_to_height_levels(
    data: "ArrayLike",
    target_h: "ArrayLike",
    standard_name: str | None = None,
    terms: "Mapping[str, ArrayLike] | None" = None,
    half_terms: "Mapping[str, ArrayLike] | None" = None,
    t: "ArrayLike | None" = None,
    q: "ArrayLike | None" = None,
    zs: "ArrayLike | float | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: "ArrayLike | None" = None,
    aux_bottom_h: "ArrayLike | None" = None,
    aux_top_data: "ArrayLike | None" = None,
    aux_top_h: "ArrayLike | None" = None,
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    vertical_dim: "int | None" = None,
    units: "Mapping[str, str] | None" = None,
    level_order: "Literal['auto', 'top_to_surface', 'surface_to_top'] | None" = None,
) -> "ArrayLike": ...


@overload
def interpolate_parametric_to_height_levels(
    data: "xarray.DataArray",
    target_h: "ArrayLike | xarray.DataArray",
    standard_name: str | None = None,
    terms: "Any" = None,
    half_terms: "Mapping[str, ArrayLike] | None" = None,
    t: "xarray.DataArray | None" = None,
    q: "xarray.DataArray | None" = None,
    zs: "xarray.DataArray | float | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: "xarray.DataArray | float | None" = None,
    aux_bottom_h: "xarray.DataArray | float | None" = None,
    aux_top_data: "xarray.DataArray | float | None" = None,
    aux_top_h: "xarray.DataArray | float | None" = None,
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    vertical_dim: "str | None" = None,
) -> "xarray.DataArray": ...


@overload
def interpolate_parametric_to_height_levels(
    data: "FieldList",
    target_h: "ArrayLike | FieldList | Field",
    standard_name: str | None = None,
    terms: "Mapping[str, Any] | None" = None,
    half_terms: "Mapping[str, ArrayLike] | None" = None,
    t: "FieldList | None" = None,
    q: "FieldList | None" = None,
    zs: "FieldList | Field | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: "float | FieldList | Field | None" = None,
    aux_bottom_h: "float | FieldList | Field | None" = None,
    aux_top_data: "float | FieldList | Field | None" = None,
    aux_top_h: "float | FieldList | Field | None" = None,
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    column_keys: "list[str] | None" = None,
) -> "FieldList": ...


def interpolate_parametric_to_height_levels(
    data: "ArrayLike | xarray.DataArray | FieldList",
    target_h: "ArrayLike | xarray.DataArray | FieldList | Field",
    standard_name: str | None = None,
    terms: Any = None,
    half_terms: "Mapping[str, ArrayLike] | None" = None,
    t: "ArrayLike | xarray.DataArray | FieldList | None" = None,
    q: "ArrayLike | xarray.DataArray | FieldList | None" = None,
    zs: "ArrayLike | xarray.DataArray | FieldList | Field | float | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: "ArrayLike | xarray.DataArray | float | FieldList | Field | None" = None,
    aux_bottom_h: "ArrayLike | xarray.DataArray | float | FieldList | Field | None" = None,
    aux_top_data: "ArrayLike | xarray.DataArray | float | FieldList | Field | None" = None,
    aux_top_h: "ArrayLike | xarray.DataArray | float | FieldList | Field | None" = None,
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    vertical_dim: "int | str | None" = None,
    column_keys: "list[str] | None" = None,
    units: "Mapping[str, str] | None" = None,
    level_order: "Literal['auto', 'top_to_surface', 'surface_to_top'] | None" = None,
) -> "ArrayLike | xarray.DataArray | FieldList":
    r"""Interpolate data from CF parametric full levels to height levels.

    Counterpart of :func:`interpolate_hybrid_to_height_levels` for the CF (Appendix D)
    parametric vertical coordinates. For a height-based coordinate the height of the levels
    comes from the formula of the coordinate; for a pressure-based one it comes from the
    hydrostatic integration of :func:`height_on_parametric_levels`, which needs ``t``, ``q``
    and ``zs``.

    Parameters
    ----------
    data : array-like | xarray.DataArray | FieldList
        Data to be interpolated, on the parametric full levels. See
        :func:`interpolate_parametric_to_pressure_levels`: the vertical coordinate is carried by
        ``data`` for xarray and FieldList input and must be given in ``terms`` for array-like
        input.
    target_h : array-like | xarray.DataArray | FieldList | Field
        Target height levels (m), of type ``h_type`` and with respect to ``h_reference``. Unlike
        the target of :func:`interpolate_parametric_to_pressure_levels` it cannot be omitted.
    standard_name : str, optional
        CF standard_name of the vertical coordinate. Required with array-like input.
    terms : mapping | xarray object | ParametricCoordinate | FieldList | Field | number, optional
        The vertical coordinate the data sits on, as in
        :func:`interpolate_parametric_to_pressure_levels`. For FieldList input the ``hhl`` term
        is the list of interface heights of the "generalVerticalLayer" (ICON) levels and
        ``orog`` the orography of the "hybridHeight" ones.
    half_terms : mapping, optional
        Level-dependent terms at the half levels (the layer interfaces).
    t : array-like | xarray.DataArray | FieldList | None, optional
        Temperature (K) on the same levels as ``data``. Required for a pressure-based
        coordinate.
    q : array-like | xarray.DataArray | FieldList | None, optional
        Specific humidity (kg/kg) on the same levels as ``t``. Required for a pressure-based
        coordinate.
    zs : array-like | xarray.DataArray | FieldList | Field | float | None, optional
        Surface geopotential (m2/s2). See :func:`height_on_parametric_levels`.
    alpha_top : {"ifs", "arpege"}, default="ifs"
        Option to initialise alpha at the top of the model atmosphere, for the pressure-based
        coordinates.
    h_type : {"geometric", "geopotential"}, default="geometric"
        Type of height of ``target_h`` and of the levels of ``data``.
    h_reference : {"ground", "sea"}, default="ground"
        Reference level of the heights.
    interpolation : {"linear", "log", "nearest"}, default="linear"
        Interpolation mode in pressure, for the pressure-based coordinates; in height for the
        height-based ones.
    aux_bottom_data : array-like | xarray.DataArray | float | FieldList | Field | None, optional
        Auxiliary data for interpolation to heights between the bottom parametric full-level and
        ``aux_bottom_h``. See the concrete implementations for details.
    aux_bottom_h : array-like | xarray.DataArray | float | FieldList | Field | None, optional
        Heights (m) of ``aux_bottom_data``.
    aux_top_data : array-like | xarray.DataArray | float | FieldList | Field | None, optional
        Auxiliary data for interpolation to heights above the top parametric full-level and
        below ``aux_top_h``.
    aux_top_h : array-like | xarray.DataArray | float | FieldList | Field | None, optional
        Heights (m) of ``aux_top_data``.
    half_levels : {"bounds", "midpoint"}, default="bounds"
        Behaviour when the interfaces are needed and the data does not define them. See
        :func:`pressure_on_parametric_levels`.
    vertical_dim : int | str | None, optional
        Vertical dimension specification, as in
        :func:`interpolate_parametric_to_pressure_levels`.
    column_keys : list of str | None, optional
        Only for FieldList input. Metadata keys identifying a vertical column. See
        :func:`pressure_on_parametric_levels`.
    units : mapping, optional
        Only for array-like input. Units of the dimensional terms: term name -> unit string. See
        :func:`pressure_on_parametric_levels`.
    level_order : {"auto", "top_to_surface", "surface_to_top"}, optional
        Only for array-like input. Order of the level-dependent terms and of ``data``.

    Returns
    -------
    array-like | xarray.DataArray | FieldList
        Data interpolated to the target height levels. Values outside the height range of the
        levels are set to NaN, unless they are covered by the ``aux_*`` arguments. See the
        concrete implementations for details.

    Raises
    ------
    ValueError
        For the errors of :func:`height_on_parametric_levels` (unsupported or missing
        coordinate, unknown or missing terms, missing interfaces, missing ``t``, ``q`` or
        ``zs``).

    See Also
    --------
    interpolate_hybrid_to_height_levels
    interpolate_parametric_to_pressure_levels
    height_on_parametric_levels
    interpolate_monotonic


    Implementations
    ---------------
    :func:`interpolate_parametric_to_height_levels` calls one of the following implementations
    depending on the type of the ``data`` argument:

    - :py:meth:`earthkit.meteo.vertical.array.interpolate_parametric_to_height_levels` for
      array-like input
    - :py:meth:`earthkit.meteo.vertical.xarray.interpolate_parametric_to_height_levels` for
      xarray.DataArray
    - :py:meth:`earthkit.meteo.vertical.fieldlist.interpolate_parametric_to_height_levels` for
      FieldList

    The function returns an object of the same type as the ``data`` argument.


    Examples
    --------
    The height of a CF hybrid height coordinate, interpolated to the heights of the levels:

    >>> from earthkit.meteo.vertical import interpolate_parametric_to_height_levels
    >>> interpolate_parametric_to_height_levels(
    ...     [280.0, 260.0],
    ...     [950.0, 500.0],
    ...     standard_name="atmosphere_hybrid_height_coordinate",
    ...     terms={"a": [1000.0, 500.0], "b": [0.5, 1.0], "orog": 100.0},
    ... )
    array([280., 260.])

    >>> import xarray as xr
    >>> ds = xr.open_dataset("parametric_hybrid_height.nc", decode_coords="all")
    >>> res = interpolate_parametric_to_height_levels(ds.theta, [1000.0, 5000.0])
    """
    _check_array_terms("interpolate_parametric_to_height_levels", data, terms)

    _kwargs = dict(
        standard_name=standard_name,
        terms=terms,
        half_terms=half_terms,
        t=t,
        q=q,
        zs=zs,
        alpha_top=alpha_top,
        h_type=h_type,
        h_reference=h_reference,
        interpolation=interpolation,
        aux_bottom_data=aux_bottom_data,
        aux_bottom_h=aux_bottom_h,
        aux_top_data=aux_top_data,
        aux_top_h=aux_top_h,
        half_levels=half_levels,
    )
    _add_optional(_kwargs, vertical_dim=vertical_dim, column_keys=column_keys, units=units, level_order=level_order)

    if _is_array_input(data):
        from earthkit.meteo.vertical import array

        return array.interpolate_parametric_to_height_levels(data, target_h, **_kwargs)

    return dispatch(interpolate_parametric_to_height_levels, match="data", xarray=True, fieldlist=True, array=True)(
        data, target_h, **_kwargs
    )


@overload
def relative_geopotential_thickness_on_parametric_levels(
    t: "ArrayLike",
    q: "ArrayLike",
    standard_name: str | None = None,
    terms: "Mapping[str, ArrayLike] | None" = None,
    half_terms: "Mapping[str, ArrayLike] | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    vertical_dim: "int | None" = None,
    units: "Mapping[str, str] | None" = None,
    level_order: "Literal['auto', 'top_to_surface', 'surface_to_top'] | None" = None,
) -> "ArrayLike": ...


@overload
def relative_geopotential_thickness_on_parametric_levels(
    t: "xarray.DataArray",
    q: "xarray.DataArray",
    standard_name: str | None = None,
    terms: "Any" = None,
    half_terms: "Mapping[str, ArrayLike] | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    vertical_dim: "str | None" = None,
) -> "xarray.DataArray": ...


@overload
def relative_geopotential_thickness_on_parametric_levels(
    t: "FieldList",
    q: "FieldList",
    standard_name: str | None = None,
    terms: "Mapping[str, Any] | None" = None,
    half_terms: "Mapping[str, ArrayLike] | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    column_keys: "list[str] | None" = None,
) -> "FieldList": ...


def relative_geopotential_thickness_on_parametric_levels(
    t: "ArrayLike | xarray.DataArray | FieldList",
    q: "ArrayLike | xarray.DataArray | FieldList",
    standard_name: str | None = None,
    terms: Any = None,
    half_terms: "Mapping[str, ArrayLike] | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    vertical_dim: "int | str | None" = None,
    column_keys: "list[str] | None" = None,
    units: "Mapping[str, str] | None" = None,
    level_order: "Literal['auto', 'top_to_surface', 'surface_to_top'] | None" = None,
) -> "ArrayLike | xarray.DataArray | FieldList":
    r"""Compute the geopotential thickness between the surface and CF parametric full levels.

    Counterpart of :func:`relative_geopotential_thickness_on_hybrid_levels` for the CF
    (Appendix D) pressure-based parametric vertical coordinates: the thickness is integrated
    hydrostatically between the layer interfaces of the coordinate.

    Parameters
    ----------
    t : array-like | xarray.DataArray | FieldList
        Temperature (K) on the parametric full levels. The axis, dimension or fields
        corresponding to the vertical coordinate are defined by ``vertical_dim``. For array-like
        input the vertical coordinate is described by ``terms``, which is required; for a
        FieldList ``t`` can also hold the surface pressure ("sp" or "lnsp") field(s). For xarray
        input ``t`` carries the parametric CF vertical coordinate; pass a Dataset as ``terms``
        when it does not define the layer interfaces (a DataArray never does).
    q : array-like | xarray.DataArray | FieldList
        Specific humidity (kg/kg) on the parametric full levels. Must have the same shape, level
        range and order as ``t``.
    standard_name : str, optional
        CF standard_name of the vertical coordinate. Required with array-like input.
    terms : mapping | xarray object | ParametricCoordinate | FieldList | Field | number, optional
        The vertical coordinate ``t`` sits on, as in :func:`interpolate_parametric_to_pressure_levels`.
        The surface pressure ``ps`` is required by the pressure-based coordinates: for FieldList
        input a Field or FieldList with one field per column (or a single one for all the
        columns) or a number, unless ``t`` holds it.
    half_terms : mapping, optional
        Level-dependent terms at the half levels (the layer interfaces): they define the layers
        of the integration.
    alpha_top : {"ifs", "arpege"}, default="ifs"
        Option to initialise alpha at the top of the model atmosphere. Only used when the call
        is delegated to :func:`relative_geopotential_thickness_on_hybrid_levels`.
    half_levels : {"bounds", "midpoint"}, default="bounds"
        Behaviour when the interfaces are needed and the data does not define them. See
        :func:`pressure_on_parametric_levels`.
    vertical_dim : int | str | None, optional
        Vertical dimension specification. The accepted form depends on the type of ``t``:

        - array-like: the number of the axis corresponding to the vertical coordinate in ``t``,
          ``q`` and the output (default: 0).
        - xarray.DataArray: the name of the vertical dimension in the inputs and the output
          (default: the one of the CF coordinate).
        - FieldList: this keyword argument is not supported.

    column_keys : list of str | None, optional
        Only for FieldList input. Metadata keys (as in :py:meth:`earthkit.data.Field.get`)
        identifying a vertical column: fields with equal values for these keys form a column.
        Vertical keys are not allowed. When None (default) the automatic identity (all the
        non-vertical metadata) is used. It is not supported for array-like and
        xarray.DataArray input.
    units : mapping, optional
        Only for array-like input. Units of the dimensional terms: term name -> unit string. See
        :func:`pressure_on_parametric_levels`.
    level_order : {"auto", "top_to_surface", "surface_to_top"}, optional
        Only for array-like input. Order of the level-dependent terms and of ``t``/``q``.

    Returns
    -------
    array-like | xarray.DataArray | FieldList
        Geopotential thickness (m2/s2) between the surface and the parametric full levels. The
        vertical coordinate is at ``vertical_dim`` for array-like and xarray.DataArray input.
        See the concrete implementations for details.

    Raises
    ------
    ValueError
        For the errors of :func:`pressure_on_parametric_levels` (unsupported or missing
        coordinate, unknown or missing terms, incompatible units, missing interfaces) and for
        the height-based coordinates, which have no pressure to integrate over.

    See Also
    --------
    relative_geopotential_thickness_on_hybrid_levels
    geopotential_on_parametric_levels
    pressure_on_parametric_levels


    Notes
    -----
    The formulas of the supported CF coordinates are listed in
    :func:`pressure_on_parametric_levels`. A coordinate of the form :math:`p = A + B p_s` whose
    input has half-level terms only, or whose full-level terms are the midpoints of the
    half-level ones, is delegated to :func:`relative_geopotential_thickness_on_hybrid_levels`:
    the results are then identical to the hybrid definition.


    Implementations
    ---------------
    :func:`relative_geopotential_thickness_on_parametric_levels` calls one of the following
    implementations depending on the type of the ``t`` argument:

    - :py:meth:`earthkit.meteo.vertical.array.relative_geopotential_thickness_on_parametric_levels`
      for array-like input
    - :py:meth:`earthkit.meteo.vertical.xarray.relative_geopotential_thickness_on_parametric_levels`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.vertical.fieldlist.relative_geopotential_thickness_on_parametric_levels`
      for FieldList

    The function returns an object of the same type as the ``t`` argument.


    Examples
    --------
    >>> from earthkit.meteo.vertical import relative_geopotential_thickness_on_parametric_levels
    >>> relative_geopotential_thickness_on_parametric_levels(
    ...     [280.0, 260.0],
    ...     [1e-3, 5e-4],
    ...     standard_name="atmosphere_sigma_coordinate",
    ...     terms={"sigma": [0.2, 0.7], "ps": 1e5},
    ...     half_terms={"sigma": [0.0, 0.5, 1.0]},
    ... )
    array([125442.31835263,  27816.42465558])

    >>> import xarray as xr
    >>> ds = xr.open_dataset("parametric_hybrid_ap_137.nc", decode_coords="all")
    >>> res = relative_geopotential_thickness_on_parametric_levels(ds.t, ds.q, terms=ds)
    """
    _check_array_terms("relative_geopotential_thickness_on_parametric_levels", t, terms)

    _kwargs = dict(
        standard_name=standard_name,
        terms=terms,
        half_terms=half_terms,
        alpha_top=alpha_top,
        half_levels=half_levels,
    )
    _add_optional(_kwargs, vertical_dim=vertical_dim, column_keys=column_keys, units=units, level_order=level_order)

    if _is_array_input(t):
        from earthkit.meteo.vertical import array

        return array.relative_geopotential_thickness_on_parametric_levels(t, q, **_kwargs)

    return dispatch(
        relative_geopotential_thickness_on_parametric_levels,
        match="t",
        xarray=True,
        fieldlist=True,
        array=True,
    )(t, q, **_kwargs)


@overload
def geopotential_on_parametric_levels(
    t: "ArrayLike",
    q: "ArrayLike",
    zs: "ArrayLike | float",
    standard_name: str | None = None,
    terms: "Mapping[str, ArrayLike] | None" = None,
    half_terms: "Mapping[str, ArrayLike] | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    vertical_dim: "int | None" = None,
    units: "Mapping[str, str] | None" = None,
    level_order: "Literal['auto', 'top_to_surface', 'surface_to_top'] | None" = None,
) -> "ArrayLike": ...


@overload
def geopotential_on_parametric_levels(
    t: "xarray.DataArray",
    q: "xarray.DataArray",
    zs: "xarray.DataArray | float",
    standard_name: str | None = None,
    terms: "Any" = None,
    half_terms: "Mapping[str, ArrayLike] | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    vertical_dim: "str | None" = None,
) -> "xarray.DataArray": ...


@overload
def geopotential_on_parametric_levels(
    t: "FieldList",
    q: "FieldList",
    zs: "FieldList | Field | None" = None,
    standard_name: str | None = None,
    terms: "Mapping[str, Any] | None" = None,
    half_terms: "Mapping[str, ArrayLike] | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    column_keys: "list[str] | None" = None,
) -> "FieldList": ...


def geopotential_on_parametric_levels(
    t: "ArrayLike | xarray.DataArray | FieldList",
    q: "ArrayLike | xarray.DataArray | FieldList",
    zs: "ArrayLike | xarray.DataArray | FieldList | Field | float | None",
    standard_name: str | None = None,
    terms: Any = None,
    half_terms: "Mapping[str, ArrayLike] | None" = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    vertical_dim: "int | str | None" = None,
    column_keys: "list[str] | None" = None,
    units: "Mapping[str, str] | None" = None,
    level_order: "Literal['auto', 'top_to_surface', 'surface_to_top'] | None" = None,
) -> "ArrayLike | xarray.DataArray | FieldList":
    r"""Compute the geopotential on CF parametric vertical levels.

    Counterpart of :func:`geopotential_on_hybrid_levels` for the CF (Appendix D) pressure-based
    parametric vertical coordinates: the geopotential of a level is the relative geopotential
    thickness of :func:`relative_geopotential_thickness_on_parametric_levels` plus the surface
    geopotential.

    Parameters
    ----------
    t : array-like | xarray.DataArray | FieldList
        Temperature (K) on the parametric full levels. See
        :func:`relative_geopotential_thickness_on_parametric_levels`: for a FieldList it can
        also hold the surface pressure and the surface geopotential fields.
    q : array-like | xarray.DataArray | FieldList
        Specific humidity (kg/kg) on the parametric full levels. Must have the same shape, level
        range and order as ``t``.
    zs : array-like | xarray.DataArray | FieldList | Field | float | None
        Surface geopotential (m2/s2). Required for array-like and xarray.DataArray input. With
        FieldList input it can be None, which uses the surface "z" field found in ``t``.
    standard_name : str, optional
        CF standard_name of the vertical coordinate. Required with array-like input.
    terms : mapping | xarray object | ParametricCoordinate | FieldList | Field | number, optional
        The vertical coordinate ``t`` sits on, as in
        :func:`relative_geopotential_thickness_on_parametric_levels`.
    half_terms : mapping, optional
        Level-dependent terms at the half levels (the layer interfaces).
    alpha_top : {"ifs", "arpege"}, default="ifs"
        Option to initialise alpha at the top of the model atmosphere.
    half_levels : {"bounds", "midpoint"}, default="bounds"
        Behaviour when the interfaces are needed and the data does not define them. See
        :func:`pressure_on_parametric_levels`.
    vertical_dim : int | str | None, optional
        Vertical dimension specification, as in
        :func:`relative_geopotential_thickness_on_parametric_levels`.
    column_keys : list of str | None, optional
        Only for FieldList input. Metadata keys identifying a vertical column. See
        :func:`pressure_on_parametric_levels`.
    units : mapping, optional
        Only for array-like input. Units of the dimensional terms: term name -> unit string. See
        :func:`pressure_on_parametric_levels`.
    level_order : {"auto", "top_to_surface", "surface_to_top"}, optional
        Only for array-like input. Order of the level-dependent terms and of ``t``/``q``.

    Returns
    -------
    array-like | xarray.DataArray | FieldList
        Geopotential (m2/s2) on the parametric full levels. See the concrete implementations for
        details.

    Raises
    ------
    ValueError
        For the errors of :func:`relative_geopotential_thickness_on_parametric_levels`, and for
        the height-based and the "generalVerticalLayer" coordinates.

    See Also
    --------
    geopotential_on_hybrid_levels
    relative_geopotential_thickness_on_parametric_levels
    pressure_on_parametric_levels


    Implementations
    ---------------
    :func:`geopotential_on_parametric_levels` calls one of the following implementations
    depending on the type of the ``t`` argument:

    - :py:meth:`earthkit.meteo.vertical.array.geopotential_on_parametric_levels` for array-like
      input
    - :py:meth:`earthkit.meteo.vertical.xarray.geopotential_on_parametric_levels` for
      xarray.DataArray
    - :py:meth:`earthkit.meteo.vertical.fieldlist.geopotential_on_parametric_levels` for
      FieldList

    The function returns an object of the same type as the ``t`` argument.


    Examples
    --------
    >>> from earthkit.meteo.vertical import geopotential_on_parametric_levels
    >>> geopotential_on_parametric_levels(
    ...     [280.0, 260.0],
    ...     [1e-3, 5e-4],
    ...     100.0,
    ...     standard_name="atmosphere_sigma_coordinate",
    ...     terms={"sigma": [0.2, 0.7], "ps": 1e5},
    ...     half_terms={"sigma": [0.0, 0.5, 1.0]},
    ... )
    array([125542.31835263,  27916.42465558])

    >>> import xarray as xr
    >>> ds = xr.open_dataset("parametric_hybrid_ap_137.nc", decode_coords="all")
    >>> res = geopotential_on_parametric_levels(ds.t, ds.q, ds.zs, terms=ds)
    """
    _check_array_terms("geopotential_on_parametric_levels", t, terms)

    _kwargs = dict(
        standard_name=standard_name,
        terms=terms,
        half_terms=half_terms,
        alpha_top=alpha_top,
        half_levels=half_levels,
    )
    _add_optional(_kwargs, vertical_dim=vertical_dim, column_keys=column_keys, units=units, level_order=level_order)

    if _is_array_input(t):
        from earthkit.meteo.vertical import array

        return array.geopotential_on_parametric_levels(t, q, zs, **_kwargs)

    return dispatch(geopotential_on_parametric_levels, match="t", xarray=True, fieldlist=True, array=True)(
        t, q, zs, **_kwargs
    )


@overload
def interpolate_pressure_to_height_levels(
    data: "ArrayLike",
    target_h: "ArrayLike",
    z: "ArrayLike",
    zs: "ArrayLike | None" = None,
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: "ArrayLike | None" = None,
    aux_bottom_h: "ArrayLike | None" = None,
    aux_top_data: "ArrayLike | None" = None,
    aux_top_h: "ArrayLike | None" = None,
    vertical_dim: "int | None" = None,
) -> "ArrayLike": ...


@overload
def interpolate_pressure_to_height_levels(
    data: "xarray.DataArray",
    target_h: "ArrayLike | xarray.DataArray",
    z: "xarray.DataArray",
    zs: "xarray.DataArray | float | None" = None,
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: "xarray.DataArray | float | None" = None,
    aux_bottom_h: "xarray.DataArray | float | None" = None,
    aux_top_data: "xarray.DataArray | float | None" = None,
    aux_top_h: "xarray.DataArray | float | None" = None,
    vertical_dim: "str | None" = None,
) -> "xarray.DataArray": ...


@overload
def interpolate_pressure_to_height_levels(
    data: "FieldList",
    target_h: "ArrayLike | FieldList | Field",
    z: "FieldList",
    zs: "FieldList | Field | None" = None,
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: "float | FieldList | Field | None" = None,
    aux_bottom_h: "float | FieldList | Field | None" = None,
    aux_top_data: "float | FieldList | Field | None" = None,
    aux_top_h: "float | FieldList | Field | None" = None,
    vertical_dim: None = None,
    column_keys: "list[str] | None" = None,
) -> "FieldList": ...


def interpolate_pressure_to_height_levels(
    data: "ArrayLike | xarray.DataArray | FieldList",
    target_h: "ArrayLike | xarray.DataArray | FieldList | Field",
    z: "ArrayLike | xarray.DataArray | FieldList",
    zs: "ArrayLike | xarray.DataArray | FieldList | Field | float | None" = None,
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: "ArrayLike | xarray.DataArray | float | FieldList | Field | None" = None,
    aux_bottom_h: "ArrayLike | xarray.DataArray | float | FieldList | Field | None" = None,
    aux_top_data: "ArrayLike | xarray.DataArray | float | FieldList | Field | None" = None,
    aux_top_h: "ArrayLike | xarray.DataArray | float | FieldList | Field | None" = None,
    vertical_dim: "int | str | None" = None,
    column_keys: "list[str] | None" = None,
) -> "ArrayLike | xarray.DataArray | FieldList":
    r"""Interpolate data from pressure levels to height levels.

    Parameters
    ----------
    data : array-like | xarray.DataArray | FieldList
        Data to be interpolated. Levels must be monotonic (ascending or descending with
        respect to pressure). The axis, dimension or fields corresponding to the vertical
        coordinate are defined by ``vertical_dim``.
    target_h : array-like | xarray.DataArray | FieldList | Field
        Target height levels (m) to which ``data`` will be interpolated. The accepted form depends
        on the type of ``data``:

        - array-like: a scalar, a 1D array, or a multidimensional array whose non-vertical
          axes match those of ``data``.
        - xarray.DataArray: a number, a list, a 1D array or a DataArray with the dimension
          ``vertical_dim`` holding the target levels.
        - FieldList: a number, a 1D array, or a Field/FieldList whose values are the target
          heights.

        The type of the height and the reference level are defined by ``h_type`` and
        ``h_reference``.
    z : array-like | xarray.DataArray | FieldList
        Geopotential (m2/s2) on the same pressure levels as ``data``.
    zs : array-like | xarray.DataArray | FieldList | Field | float | None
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
    aux_bottom_data : array-like | xarray.DataArray | float | FieldList | Field | None, optional
        Auxiliary data for interpolation to heights between the bottom pressure level and
        ``aux_bottom_h``. See the concrete implementations for details.
    aux_bottom_h : array-like | xarray.DataArray | float | FieldList | Field | None, optional
        Heights (m) of ``aux_bottom_data``.
    aux_top_data : array-like | xarray.DataArray | float | FieldList | Field | None, optional
        Auxiliary data for interpolation to heights between the top pressure level and
        ``aux_top_h``. See the concrete implementations for details.
    aux_top_h : array-like | xarray.DataArray | float | FieldList | Field | None, optional
        Heights (m) of ``aux_top_data``.
    vertical_dim : int | str | None, optional
        Vertical dimension specification. The accepted form depends on the type of ``data``:

        - array-like: the number of the axis corresponding to the vertical coordinate in the
          input and output arrays (default: 0).
        - xarray.DataArray: the name of the vertical dimension in the input and the output
          (default: "z").
        - FieldList: this keyword argument is not supported.

    column_keys : list of str | None, optional
        Only for FieldList input. Metadata keys (as in :py:meth:`earthkit.data.Field.get`)
        identifying a vertical column: fields with equal values for these keys form a column.
        Vertical keys are not allowed. When None (default) the automatic identity (all the
        non-vertical metadata) is used. It is not supported for array-like and
        xarray.DataArray input.

    Returns
    -------
    array-like | xarray.DataArray | FieldList
        Data interpolated to the target height levels. Values outside the available height
        range are set to nan. See the concrete implementations for details.


    See Also
    --------
    interpolate_monotonic


    Implementations
    ---------------
    :func:`interpolate_pressure_to_height_levels` calls one of the following implementations
    depending on the type of the input arguments:

    - :py:meth:`earthkit.meteo.vertical.array.interpolate_pressure_to_height_levels` for array-like
    - :py:meth:`earthkit.meteo.vertical.xarray.interpolate_pressure_to_height_levels` for xarray.DataArray
    - :py:meth:`earthkit.meteo.vertical.fieldlist.interpolate_pressure_to_height_levels` for FieldList

    The function returns an object of the same type as the ``data`` argument.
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
    _add_optional(_kwargs, vertical_dim=vertical_dim, column_keys=column_keys)

    return dispatch(interpolate_pressure_to_height_levels, xarray=True, fieldlist=True, array=True)(
        data, target_h, z, zs, **_kwargs
    )


@overload
def interpolate_monotonic(
    data: "ArrayLike",
    coords: "ArrayLike",
    target_coords: "ArrayLike",
    coord_type: None = None,
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_min_level_data: "ArrayLike | None" = None,
    aux_min_level_coord: "ArrayLike | None" = None,
    aux_max_level_data: "ArrayLike | None" = None,
    aux_max_level_coord: "ArrayLike | None" = None,
    vertical_dim: "int | None" = None,
) -> "ArrayLike": ...


@overload
def interpolate_monotonic(
    data: "xarray.DataArray",
    coords: "xarray.DataArray",
    target_coords: "ArrayLike | xarray.DataArray",
    coord_type: "str | None" = None,
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_min_level_data: "xarray.DataArray | float | None" = None,
    aux_min_level_coord: "xarray.DataArray | float | None" = None,
    aux_max_level_data: "xarray.DataArray | float | None" = None,
    aux_max_level_coord: "xarray.DataArray | float | None" = None,
    vertical_dim: "str | None" = None,
) -> "xarray.DataArray": ...


@overload
def interpolate_monotonic(
    data: "FieldList",
    coords: "ArrayLike | FieldList",
    target_coords: "ArrayLike | FieldList | Field",
    coord_type: "str | None" = None,
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_min_level_data: "float | FieldList | Field | None" = None,
    aux_min_level_coord: "float | FieldList | Field | None" = None,
    aux_max_level_data: "float | FieldList | Field | None" = None,
    aux_max_level_coord: "float | FieldList | Field | None" = None,
    vertical_dim: None = None,
    column_keys: "list[str] | None" = None,
) -> "FieldList": ...


def interpolate_monotonic(
    data: "ArrayLike | xarray.DataArray | FieldList",
    coords: "ArrayLike | xarray.DataArray | FieldList",
    target_coords: "ArrayLike | xarray.DataArray | FieldList | Field",
    coord_type: "str | None" = None,
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_min_level_data: "ArrayLike | xarray.DataArray | float | FieldList | Field | None" = None,
    aux_min_level_coord: "ArrayLike | xarray.DataArray | float | FieldList | Field | None" = None,
    aux_max_level_data: "ArrayLike | xarray.DataArray | float | FieldList | Field | None" = None,
    aux_max_level_coord: "ArrayLike | xarray.DataArray | float | FieldList | Field | None" = None,
    vertical_dim: "int | str | None" = None,
    column_keys: "list[str] | None" = None,
) -> "ArrayLike | xarray.DataArray | FieldList":
    r"""Interpolate data between the same type of monotonic coordinate levels.

    Parameters
    ----------
    data: array-like | xarray.DataArray | FieldList
        Data to be interpolated. Must have at least two fields/elements.
    coords: array-like | xarray.DataArray | FieldList
        Vertical coordinates related to ``data``.
    target_coords: array-like | xarray.DataArray | FieldList | Field
        Target coordinate levels to which ``data`` will be interpolated. See the concrete
        implementations for details.
    coord_type: str | None, optional
        Type of the coordinate levels. Required for FieldList input (it defines the level type
        of the output). It is accepted but currently unused for xarray.DataArray input. It is
        not supported when the input data is array-like.
    interpolation: {"linear", "log", "nearest"}, optional
        Interpolation mode.
    aux_min_level_data: array-like | xarray.DataArray | float | FieldList | Field | None, optional
        Auxiliary data for minimum level extrapolation. See the concrete implementations for details.
    aux_min_level_coord: array-like | xarray.DataArray | float | FieldList | Field | None, optional
        Coordinates of auxiliary minimum level data.
    aux_max_level_data: array-like | xarray.DataArray | float | FieldList | Field | None, optional
        Auxiliary data for maximum level extrapolation. See the concrete implementations for details.
    aux_max_level_coord: array-like | xarray.DataArray | float | FieldList | Field | None, optional
        Coordinates of auxiliary maximum level data.
    vertical_dim: int | str | None, optional
        Vertical dimension specification. The accepted form depends on the type of ``data``:

        - array-like: the number of the axis corresponding to the vertical coordinate in
          ``data`` and ``coords`` (default: 0).
        - xarray.DataArray: the name of the vertical dimension in ``data`` (default: "z").
        - FieldList: this keyword argument is not supported.

    column_keys : list of str | None, optional
        Only for FieldList input. Metadata keys (as in :py:meth:`earthkit.data.Field.get`)
        identifying a vertical column: fields with equal values for these keys form a column.
        Vertical keys are not allowed. When None (default) the automatic identity (all the
        non-vertical metadata) is used. It is not supported for array-like and
        xarray.DataArray input.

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
    _add_optional(_kwargs, vertical_dim=vertical_dim, coord_type=coord_type, column_keys=column_keys)

    return dispatch(interpolate_monotonic, xarray=True, fieldlist=True, array=True)(
        data, coords, target_coords, **_kwargs
    )


@overload
def interpolate_to_pressure_levels(
    data: "ArrayLike",
    p: "ArrayLike",
    target_p: "ArrayLike",
    target_p_units: Literal["Pa", "hPa"] = "Pa",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    vertical_dim: "int | None" = None,
    aux_min_level_data: "ArrayLike | None" = None,
    aux_min_level_coord: "ArrayLike | None" = None,
    aux_max_level_data: "ArrayLike | None" = None,
    aux_max_level_coord: "ArrayLike | None" = None,
) -> "ArrayLike": ...


@overload
def interpolate_to_pressure_levels(
    data: "xarray.DataArray",
    p: "xarray.DataArray",
    target_p: "ArrayLike",
    target_p_units: Literal["Pa", "hPa"] = "Pa",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    vertical_dim: "str | None" = None,
    aux_min_level_data: "xarray.DataArray | float | None" = None,
    aux_min_level_coord: "xarray.DataArray | float | None" = None,
    aux_max_level_data: "xarray.DataArray | float | None" = None,
    aux_max_level_coord: "xarray.DataArray | float | None" = None,
) -> "xarray.DataArray": ...


@overload
def interpolate_to_pressure_levels(
    data: "FieldList",
    p: "FieldList | Field | None" = None,
    target_p: "ArrayLike | None" = None,
    target_p_units: Literal["Pa", "hPa"] = "Pa",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    vertical_dim: None = None,
    aux_min_level_data: "float | FieldList | Field | None" = None,
    aux_min_level_coord: "float | FieldList | Field | None" = None,
    aux_max_level_data: "float | FieldList | Field | None" = None,
    aux_max_level_coord: "float | FieldList | Field | None" = None,
    column_keys: "list[str] | None" = None,
) -> "FieldList": ...


def interpolate_to_pressure_levels(
    data: "ArrayLike | xarray.DataArray | FieldList",
    p: "ArrayLike | xarray.DataArray | FieldList | Field | None" = None,
    target_p: "ArrayLike | None" = None,
    target_p_units: Literal["Pa", "hPa"] = "Pa",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    vertical_dim: "int | str | None" = None,
    aux_min_level_data: "ArrayLike | xarray.DataArray | float | FieldList | Field | None" = None,
    aux_min_level_coord: "ArrayLike | xarray.DataArray | float | FieldList | Field | None" = None,
    aux_max_level_data: "ArrayLike | xarray.DataArray | float | FieldList | Field | None" = None,
    aux_max_level_coord: "ArrayLike | xarray.DataArray | float | FieldList | Field | None" = None,
    column_keys: "list[str] | None" = None,
) -> "ArrayLike | xarray.DataArray | FieldList":
    r"""Interpolate data to pressure levels.

    Parameters
    ----------
    data: array-like | xarray.DataArray | FieldList
        Data to be interpolated.
    p: array-like | xarray.DataArray | FieldList | Field | None
        Pressure coordinate of ``data``. It is required for array-like and xarray.DataArray
        input. For FieldList input it can be None (default), in which case the pressure is
        taken from the level metadata of ``data``, which must be on pressure levels.
    target_p: array-like
        Target pressure levels. Required.
    target_p_units: {"Pa", "hPa"}, optional
        Units of ``target_p`` (default: "Pa").
    interpolation: {"linear", "log", "nearest"}, optional
        Interpolation mode (default: "linear").
    vertical_dim: int | str | None, optional
        Vertical dimension specification. The accepted form depends on the type of ``data``:

        - array-like: the number of the axis corresponding to the vertical coordinate in
          ``data`` and ``p`` (default: 0).
        - xarray.DataArray: the name of the vertical dimension in ``data`` (default: "z").
        - FieldList: this keyword argument is not supported.

    aux_min_level_data: array-like | xarray.DataArray | float | FieldList | Field | None, optional
        Auxiliary data for interpolation to target levels below the minimum level of ``p``.
        See the concrete implementations for details.
    aux_min_level_coord: array-like | xarray.DataArray | float | FieldList | Field | None, optional
        Pressure (Pa) of ``aux_min_level_data``.
    aux_max_level_data: array-like | xarray.DataArray | float | FieldList | Field | None, optional
        Auxiliary data for interpolation to target levels above the maximum level of ``p``.
        See the concrete implementations for details.
    aux_max_level_coord: array-like | xarray.DataArray | float | FieldList | Field | None, optional
        Pressure (Pa) of ``aux_max_level_data``.
    column_keys : list of str | None, optional
        Only for FieldList input. Metadata keys (as in :py:meth:`earthkit.data.Field.get`)
        identifying a vertical column: fields with equal values for these keys form a column.
        Vertical keys are not allowed. When None (default) the automatic identity (all the
        non-vertical metadata) is used. It is not supported for array-like and
        xarray.DataArray input.

    Returns
    -------
    array-like | xarray.DataArray | FieldList
        Interpolated data at target pressure levels.


    See Also
    --------
    interpolate_monotonic


    Implementations
    ---------------
    :func:`interpolate_to_pressure_levels` calls one of the following implementations
    depending on the type of the input arguments:

    - :py:meth:`earthkit.meteo.vertical.array.interpolate_to_pressure_levels` for array-like
    - :py:meth:`earthkit.meteo.vertical.xarray.interpolate_to_pressure_levels` for xarray.DataArray
    - :py:meth:`earthkit.meteo.vertical.fieldlist.interpolate_to_pressure_levels` for FieldList

    The function returns an object of the same type as the ``data`` argument.

    """
    _kwargs = dict(
        target_p_units=target_p_units,
        interpolation=interpolation,
        aux_min_level_data=aux_min_level_data,
        aux_min_level_coord=aux_min_level_coord,
        aux_max_level_data=aux_max_level_data,
        aux_max_level_coord=aux_max_level_coord,
    )
    _add_optional(_kwargs, vertical_dim=vertical_dim, column_keys=column_keys)

    return dispatch(interpolate_to_pressure_levels, xarray=True, fieldlist=True, array=True)(
        data, p, target_p, **_kwargs
    )


@overload
def interpolate_sleve_to_coord_levels(
    data: "ArrayLike",
    h: "ArrayLike",
    coord: "ArrayLike",
    target_coords: "ArrayLike",
    folding_mode: Literal["low_fold", "high_fold", "undef_fold"] = "undef_fold",
    vertical_dim: "int | None" = None,
    coord_type: None = None,
) -> "ArrayLike": ...


@overload
def interpolate_sleve_to_coord_levels(
    data: "xarray.DataArray",
    h: "xarray.DataArray",
    coord: "xarray.DataArray",
    target_coords: "ArrayLike",
    folding_mode: Literal["low_fold", "high_fold", "undef_fold"] = "undef_fold",
    vertical_dim: "str | None" = None,
    coord_type: "str | None" = None,
) -> "xarray.DataArray": ...


@overload
def interpolate_sleve_to_coord_levels(
    data: "FieldList",
    h: "FieldList",
    coord: "FieldList",
    target_coords: "ArrayLike",
    folding_mode: Literal["low_fold", "high_fold", "undef_fold"] = "undef_fold",
    vertical_dim: None = None,
    *,
    coord_type: str,
    column_keys: "list[str] | None" = None,
) -> "FieldList": ...


def interpolate_sleve_to_coord_levels(
    data: "ArrayLike | xarray.DataArray | FieldList",
    h: "ArrayLike | xarray.DataArray | FieldList",
    coord: "ArrayLike | xarray.DataArray | FieldList",
    target_coords: "ArrayLike",
    folding_mode: Literal["low_fold", "high_fold", "undef_fold"] = "undef_fold",
    vertical_dim: "int | str | None" = None,
    coord_type: "str | None" = None,
    column_keys: "list[str] | None" = None,
) -> "ArrayLike | xarray.DataArray | FieldList":
    r"""Interpolate data from SLEVE levels to coordinate levels.

    Parameters
    ----------
    data: array-like | xarray.DataArray | FieldList
        Data on SLEVE levels.
    h: array-like | xarray.DataArray | FieldList
        Height (m) on the levels of ``data``. Used to select the layer when the target is found
        more than once along the vertical.
    coord: array-like | xarray.DataArray | FieldList
        Reference coordinate values on the levels of ``data``.
    target_coords: array-like
        Target coordinate levels.
    folding_mode: {"low_fold", "high_fold", "undef_fold"}, optional
        Folding mode (default: "undef_fold").
    vertical_dim: int | str | None, optional
        Vertical dimension specification. The accepted form depends on the type of ``data``:

        - array-like: the number of the axis corresponding to the vertical coordinate in
          the inputs (default: 0).
        - xarray.DataArray: the name of the vertical dimension in ``data`` (default: "z").
        - FieldList: this keyword argument is not supported.

    coord_type: str | None, optional
        Type of the coordinate levels. Required for FieldList input (it defines the level type
        of the output). It is accepted but currently unused for xarray.DataArray input. It is
        not supported when the input data is array-like.
    column_keys : list of str | None, optional
        Only for FieldList input. Metadata keys (as in :py:meth:`earthkit.data.Field.get`)
        identifying a vertical column: fields with equal values for these keys form a column.
        Vertical keys are not allowed. When None (default) the automatic identity (all the
        non-vertical metadata) is used. It is not supported for array-like and
        xarray.DataArray input.

    Returns
    -------
    array-like | xarray.DataArray | FieldList
        Interpolated data at target coordinate levels.


    Implementations
    ---------------
    :func:`interpolate_sleve_to_coord_levels` calls one of the following implementations
    depending on the type of the input arguments:

    - :py:meth:`earthkit.meteo.vertical.array.interpolate_sleve_to_coord_levels` for array-like
    - :py:meth:`earthkit.meteo.vertical.xarray.interpolate_sleve_to_coord_levels` for xarray.DataArray
    - :py:meth:`earthkit.meteo.vertical.fieldlist.interpolate_sleve_to_coord_levels` for FieldList

    The function returns an object of the same type as the ``data`` argument.

    """
    _kwargs = dict(folding_mode=folding_mode)
    _add_optional(_kwargs, vertical_dim=vertical_dim, coord_type=coord_type, column_keys=column_keys)

    return dispatch(interpolate_sleve_to_coord_levels, xarray=True, fieldlist=True, array=True)(
        data, h, coord, target_coords, **_kwargs
    )


@overload
def interpolate_sleve_to_theta_levels(
    data: "ArrayLike",
    h: "ArrayLike",
    theta: "ArrayLike",
    target_theta: "ArrayLike",
    target_t_units: Literal["K", "cK"] = "K",
    folding_mode: Literal["low_fold", "high_fold", "undef_fold"] = "undef_fold",
    vertical_dim: "int | None" = None,
) -> "ArrayLike": ...


@overload
def interpolate_sleve_to_theta_levels(
    data: "xarray.DataArray",
    h: "xarray.DataArray",
    theta: "xarray.DataArray",
    target_theta: "ArrayLike",
    target_t_units: Literal["K", "cK"] = "K",
    folding_mode: Literal["low_fold", "high_fold", "undef_fold"] = "undef_fold",
    vertical_dim: "str | None" = None,
) -> "xarray.DataArray": ...


@overload
def interpolate_sleve_to_theta_levels(
    data: "FieldList",
    h: "FieldList",
    theta: "FieldList",
    target_theta: "ArrayLike",
    target_t_units: Literal["K", "cK"] = "K",
    folding_mode: Literal["low_fold", "high_fold", "undef_fold"] = "undef_fold",
    vertical_dim: None = None,
    column_keys: "list[str] | None" = None,
) -> "FieldList": ...


def interpolate_sleve_to_theta_levels(
    data: "ArrayLike | xarray.DataArray | FieldList",
    h: "ArrayLike | xarray.DataArray | FieldList",
    theta: "ArrayLike | xarray.DataArray | FieldList",
    target_theta: "ArrayLike",
    target_t_units: Literal["K", "cK"] = "K",
    folding_mode: Literal["low_fold", "high_fold", "undef_fold"] = "undef_fold",
    vertical_dim: "int | str | None" = None,
    column_keys: "list[str] | None" = None,
) -> "ArrayLike | xarray.DataArray | FieldList":
    r"""Interpolate data from SLEVE levels to theta (potential temperature) levels.

    Parameters
    ----------
    data: array-like | xarray.DataArray | FieldList
        Data on SLEVE levels.
    h: array-like | xarray.DataArray | FieldList
        Height (m) on the levels of ``data``. Used to select the layer when the target is found
        more than once along the vertical.
    theta: array-like | xarray.DataArray | FieldList
        Potential temperature (K) on the levels of ``data``.
    target_theta: array-like
        Target theta levels.
    target_t_units: {"K", "cK"}, optional
        Units of target theta (default: "K").
    folding_mode: {"low_fold", "high_fold", "undef_fold"}, optional
        Folding mode (default: "undef_fold").
    vertical_dim: int | str | None, optional
        Vertical dimension specification. The accepted form depends on the type of ``data``:

        - array-like: the number of the axis corresponding to the vertical coordinate in
          the inputs (default: 0).
        - xarray.DataArray: the name of the vertical dimension in ``data`` (default: "z").
        - FieldList: this keyword argument is not supported.

    column_keys : list of str | None, optional
        Only for FieldList input. Metadata keys (as in :py:meth:`earthkit.data.Field.get`)
        identifying a vertical column: fields with equal values for these keys form a column.
        Vertical keys are not allowed. When None (default) the automatic identity (all the
        non-vertical metadata) is used. It is not supported for array-like and
        xarray.DataArray input.

    Returns
    -------
    array-like | xarray.DataArray | FieldList
        Interpolated data at target theta levels.


    Implementations
    ---------------
    :func:`interpolate_sleve_to_theta_levels` calls one of the following implementations
    depending on the type of the input arguments:

    - :py:meth:`earthkit.meteo.vertical.array.interpolate_sleve_to_theta_levels` for array-like
    - :py:meth:`earthkit.meteo.vertical.xarray.interpolate_sleve_to_theta_levels` for xarray.DataArray
    - :py:meth:`earthkit.meteo.vertical.fieldlist.interpolate_sleve_to_theta_levels` for FieldList

    The function returns an object of the same type as the ``data`` argument.

    """
    _kwargs = dict(target_t_units=target_t_units, folding_mode=folding_mode)
    _add_optional(_kwargs, vertical_dim=vertical_dim, column_keys=column_keys)

    return dispatch(interpolate_sleve_to_theta_levels, xarray=True, fieldlist=True, array=True)(
        data, h, theta, target_theta, **_kwargs
    )


@overload
def extrapolate_temperature_to_pressure_levels_below_surface(
    t_sfc: "ArrayLike",
    h_sfc: "ArrayLike",
    p_sfc: "ArrayLike",
    target_p: "ArrayLike",
    vertical_dim: "int | None" = None,
) -> "ArrayLike": ...


@overload
def extrapolate_temperature_to_pressure_levels_below_surface(
    t_sfc: "xarray.DataArray",
    h_sfc: "xarray.DataArray",
    p_sfc: "xarray.DataArray",
    target_p: "xarray.DataArray | ArrayLike",
    vertical_dim: "str | None" = None,
) -> "xarray.DataArray": ...


@overload
def extrapolate_temperature_to_pressure_levels_below_surface(
    t_sfc: "FieldList | Field",
    h_sfc: "FieldList | Field | float",
    p_sfc: "FieldList | Field | float",
    target_p: "ArrayLike | FieldList | Field",
    vertical_dim: None = None,
    column_keys: "list[str] | None" = None,
) -> "FieldList | Field": ...


def extrapolate_temperature_to_pressure_levels_below_surface(
    t_sfc: "ArrayLike | xarray.DataArray | FieldList | Field",
    h_sfc: "ArrayLike | xarray.DataArray | FieldList | Field | float",
    p_sfc: "ArrayLike | xarray.DataArray | FieldList | Field | float",
    target_p: "ArrayLike | xarray.DataArray | FieldList | Field",
    vertical_dim: "int | str | None" = None,
    column_keys: "list[str] | None" = None,
) -> "ArrayLike | xarray.DataArray | FieldList | Field":
    r"""Extrapolate temperature from the surface to pressure levels below the surface.

    *New in version 1.2.0*

    Parameters
    ----------
    t_sfc : array-like | xarray.DataArray | FieldList | Field
        Surface temperature (K).
    h_sfc : array-like | xarray.DataArray | FieldList | Field | float
        Surface height above sea level (m). For FieldList input it can also be a number or a
        single Field (used for every field of ``t_sfc``).
    p_sfc : array-like | xarray.DataArray | FieldList | Field | float
        Surface pressure (Pa). For FieldList input it can also be a number or a single Field
        (used for every field of ``t_sfc``).
    target_p : array-like | xarray.DataArray | FieldList | Field
        Target pressure(s) (Pa). The accepted form depends on the type of ``t_sfc``:

        - array-like: a scalar, a list or a 1D array of pressure levels (in the list/1D case a
          new vertical axis is added to the result, see ``vertical_dim``), or a
          multidimensional array broadcastable against the surface fields.
        - xarray.DataArray: a scalar, a list or a 1D array of pressure levels (in the list/1D
          case a new leading level dimension, named ``vertical_dim``, is added to the result),
          or a DataArray broadcast against the other inputs following xarray rules, e.g.
          ``xr.DataArray([85000.0, 100000.0], dims="z")``.
        - FieldList/Field: a number, a list or a 1D array of pressure levels (used for every
          field of ``t_sfc``), or a FieldList or a Field with the values of the target pressures,
          paired with ``t_sfc`` by metadata. The levels of the result are in the order of the
          targets.

    vertical_dim : int | str | None, optional
        Vertical dimension specification, used when ``target_p`` is a list or a 1D array. The
        accepted form depends on the type of ``t_sfc``:

        - array-like: the position of the new vertical axis in the result (default: 0, the first
          axis). It is ignored when ``target_p`` is a scalar or a multidimensional array.
        - xarray.DataArray: the name of the new level dimension (default: "z"). It is not used
          when ``target_p`` is a scalar or a DataArray.
        - FieldList/Field: this keyword argument is not supported.

    column_keys : list of str | None, optional
        Only for FieldList input. Metadata keys (as in :py:meth:`earthkit.data.Field.get`)
        identifying a vertical column: fields with equal values for these keys form a column,
        and ``h_sfc``, ``p_sfc`` and ``target_p`` are paired with ``t_sfc`` by them.
        Vertical keys are not allowed. When None (default) the automatic identity (all the
        non-vertical metadata) is used. It is not supported for array-like and
        xarray.DataArray input.

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Temperature (K) on the target pressure(s). For array-like and xarray.DataArray
        input the result has the same type as ``t_sfc``. For FieldList and Field input the result
        has the level type pressure and the level in hPa. It is a Field when ``t_sfc`` is a single
        Field and ``target_p`` a single number, otherwise a FieldList.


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
      for FieldList and Field

    The function returns an object of the same type as the ``t_sfc`` argument, except for a Field
    ``t_sfc`` and a ``target_p`` that is not a single number, which gives a FieldList.
    """
    _kwargs: dict = {}
    _add_optional(_kwargs, vertical_dim=vertical_dim, column_keys=column_keys)

    return _dispatch_extrapolate(
        extrapolate_temperature_to_pressure_levels_below_surface, t_sfc, h_sfc, p_sfc, target_p, **_kwargs
    )


@overload
def extrapolate_geopotential_to_pressure_levels_below_surface(
    t_sfc: "ArrayLike",
    h_sfc: "ArrayLike",
    p_sfc: "ArrayLike",
    target_p: "ArrayLike",
    vertical_dim: "int | None" = None,
) -> "ArrayLike": ...


@overload
def extrapolate_geopotential_to_pressure_levels_below_surface(
    t_sfc: "xarray.DataArray",
    h_sfc: "xarray.DataArray",
    p_sfc: "xarray.DataArray",
    target_p: "xarray.DataArray | ArrayLike",
    vertical_dim: "str | None" = None,
) -> "xarray.DataArray": ...


@overload
def extrapolate_geopotential_to_pressure_levels_below_surface(
    t_sfc: "FieldList | Field",
    h_sfc: "FieldList | Field | float",
    p_sfc: "FieldList | Field | float",
    target_p: "ArrayLike | FieldList | Field",
    vertical_dim: None = None,
    column_keys: "list[str] | None" = None,
) -> "FieldList | Field": ...


def extrapolate_geopotential_to_pressure_levels_below_surface(
    t_sfc: "ArrayLike | xarray.DataArray | FieldList | Field",
    h_sfc: "ArrayLike | xarray.DataArray | FieldList | Field | float",
    p_sfc: "ArrayLike | xarray.DataArray | FieldList | Field | float",
    target_p: "ArrayLike | xarray.DataArray | FieldList | Field",
    vertical_dim: "int | str | None" = None,
    column_keys: "list[str] | None" = None,
) -> "ArrayLike | xarray.DataArray | FieldList | Field":
    r"""Extrapolate geopotential from the surface to pressure levels below the surface.

    *New in version 1.2.0*

    Parameters
    ----------
    t_sfc : array-like | xarray.DataArray | FieldList | Field
        Surface temperature (K).
    h_sfc : array-like | xarray.DataArray | FieldList | Field | float
        Surface height above sea level (m). For FieldList input it can also be a number or a
        single Field (used for every field of ``t_sfc``).
    p_sfc : array-like | xarray.DataArray | FieldList | Field | float
        Surface pressure (Pa). For FieldList input it can also be a number or a single Field
        (used for every field of ``t_sfc``).
    target_p : array-like | xarray.DataArray | FieldList | Field
        Target pressure(s) (Pa). The accepted form depends on the type of ``t_sfc``:

        - array-like: a scalar, a list or a 1D array of pressure levels (in the list/1D case a
          new vertical axis is added to the result, see ``vertical_dim``), or a
          multidimensional array broadcastable against the surface fields.
        - xarray.DataArray: a scalar, a list or a 1D array of pressure levels (in the list/1D
          case a new leading level dimension, named ``vertical_dim``, is added to the result),
          or a DataArray broadcast against the other inputs following xarray rules, e.g.
          ``xr.DataArray([85000.0, 100000.0], dims="z")``.
        - FieldList/Field: a number, a list or a 1D array of pressure levels (used for every
          field of ``t_sfc``), or a FieldList or a Field with the values of the target pressures,
          paired with ``t_sfc`` by metadata. The levels of the result are in the order of the
          targets.

    vertical_dim : int | str | None, optional
        Vertical dimension specification, used when ``target_p`` is a list or a 1D array. The
        accepted form depends on the type of ``t_sfc``:

        - array-like: the position of the new vertical axis in the result (default: 0, the first
          axis). It is ignored when ``target_p`` is a scalar or a multidimensional array.
        - xarray.DataArray: the name of the new level dimension (default: "z"). It is not used
          when ``target_p`` is a scalar or a DataArray.
        - FieldList/Field: this keyword argument is not supported.

    column_keys : list of str | None, optional
        Only for FieldList input. Metadata keys (as in :py:meth:`earthkit.data.Field.get`)
        identifying a vertical column: fields with equal values for these keys form a column,
        and ``h_sfc``, ``p_sfc`` and ``target_p`` are paired with ``t_sfc`` by them.
        Vertical keys are not allowed. When None (default) the automatic identity (all the
        non-vertical metadata) is used. It is not supported for array-like and
        xarray.DataArray input.

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Geopotential (m2/s2) on the target pressure(s). For array-like and xarray.DataArray
        input the result has the same type as ``t_sfc``. For FieldList and Field input the result
        has the level type pressure and the level in hPa. It is a Field when ``t_sfc`` is a single
        Field and ``target_p`` a single number, otherwise a FieldList.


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
      for FieldList and Field

    The function returns an object of the same type as the ``t_sfc`` argument, except for a Field
    ``t_sfc`` and a ``target_p`` that is not a single number, which gives a FieldList.
    """
    _kwargs: dict = {}
    _add_optional(_kwargs, vertical_dim=vertical_dim, column_keys=column_keys)

    return _dispatch_extrapolate(
        extrapolate_geopotential_to_pressure_levels_below_surface, t_sfc, h_sfc, p_sfc, target_p, **_kwargs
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
