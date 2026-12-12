# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

from __future__ import annotations

from typing import Sequence

import numpy as np
import xarray as xr

from earthkit.meteo import constants
from earthkit.meteo.utils.decorators import xarray_ufunc

from .. import array
from ..array.vertical import _geopotential_below_surface, _temperature_below_surface

__all__ = [
    "geopotential_height_from_geopotential",
    "geopotential_from_geopotential_height",
    "geopotential_height_from_geometric_height",
    "geopotential_from_geometric_height",
    "geometric_height_from_geopotential_height",
    "geometric_height_from_geopotential",
    "extrapolate_temperature_to_pressure_levels_below_surface",
    "extrapolate_geopotential_to_pressure_levels_below_surface",
]


def geopotential_height_from_geopotential(z: xr.DataArray) -> xr.DataArray:
    r"""Compute geopotential height from geopotential.

    Parameters
    ----------
    z : xr.DataArray
        Geopotential (m^2/s^2)

    Returns
    -------
    xr.DataArray
        Geopotential height (m)


    The computation is based on the following definition:

    .. math::

        gh = \frac{z}{g}

    where :math:`g` is the gravitational acceleration on the surface of
    the Earth (see :py:attr:`earthkit.meteo.constants.g`)
    """
    return xarray_ufunc(
        array.geopotential_height_from_geopotential,
        z,
        xarray_ufunc_kwargs={"parameters": "geopotential_height"},
    )


def geopotential_from_geopotential_height(gh: xr.DataArray) -> xr.DataArray:
    r"""Compute geopotential from geopotential height.

    Parameters
    ----------
    gh : xr.DataArray
        Geopotential height (m)

    Returns
    -------
    xr.DataArray
        Geopotential (m^2/s^2)


    The computation is based on the following definition:

    .. math::

        z = gh \cdot g

    where :math:`g` is the gravitational acceleration on the surface of
    the Earth (see :py:attr:`earthkit.meteo.constants.g`)
    """
    return xarray_ufunc(
        array.geopotential_from_geopotential_height,
        gh,
        xarray_ufunc_kwargs={"parameters": "geopotential"},
    )


def geopotential_height_from_geometric_height(h: xr.DataArray, R_earth: float = constants.R_earth) -> xr.DataArray:
    r"""Compute the geopotential height from geometric height.

    Parameters
    ----------
    h : xr.DataArray
        Geometric height with respect to the sea level (m)
    R_earth : float
        Average radius of the Earth (m)

    Returns
    -------
    xr.DataArray
        Geopotential height (m)


    The computation is based on the following formula:

    .. math::

        gh = \frac{h \cdot R_{earth}}{R_{earth} + h}

    where :math:`R_{earth}` is the average radius of the Earth (see :py:attr:`earthkit.meteo.constants.R_earth`)
    """
    return xarray_ufunc(
        array.geopotential_height_from_geometric_height,
        h,
        R_earth,
        xarray_ufunc_kwargs={"parameters": "geopotential_height"},
    )


def geopotential_from_geometric_height(h: xr.DataArray, R_earth: float = constants.R_earth) -> xr.DataArray:
    r"""Compute the geopotential from geometric height.

    Parameters
    ----------
    h : xr.DataArray
        Geometric height with respect to the sea level (m)
    R_earth : float
        Average radius of the Earth (m)

    Returns
    -------
    xr.DataArray
        Geopotential (m^2/s^2)


    The computation is based on the following formula:

    .. math::

        z = \frac{h \cdot g \cdot R_{earth}}{R_{earth} + h}

    where

        * :math:`R_{earth}` is the average radius of the Earth (see :py:attr:`earthkit.meteo.constants.R_earth`)
        * :math:`g` is the gravitational acceleration on the surface of
          the Earth (see :py:attr:`earthkit.meteo.constants.g`)
    """
    return xarray_ufunc(
        array.geopotential_from_geometric_height,
        h,
        R_earth,
        xarray_ufunc_kwargs={"parameters": "geopotential"},
    )


def geometric_height_from_geopotential_height(gh: xr.DataArray, R_earth: float = constants.R_earth) -> xr.DataArray:
    r"""Compute the geometric height from geopotential height.

    Parameters
    ----------
    gh : xr.DataArray
        Geopotential height (m)
    R_earth : float
        Average radius of the Earth (m)

    Returns
    -------
    xr.DataArray
        Geometric height (m)


    The computation is based on the following formula:

    .. math::

        h = \frac{R_{earth} \cdot gh}{R_{earth} - gh}

    where :math:`R_{earth}` is the average radius of the Earth (see :py:attr:`earthkit.meteo.constants.R_earth`)
    """
    return xarray_ufunc(
        array.geometric_height_from_geopotential_height,
        gh,
        R_earth,
        xarray_ufunc_kwargs={"parameters": "geometric_height_above_sea"},
    )


def geometric_height_from_geopotential(z: xr.DataArray, R_earth: float = constants.R_earth) -> xr.DataArray:
    r"""Compute the geometric height from geopotential.

    Parameters
    ----------
    z : xr.DataArray
        Geopotential (m^2/s^2)
    R_earth : float
        Average radius of the Earth (m)

    Returns
    -------
    xr.DataArray
        Geometric height (m)


    The computation is based on the following formula:

    .. math::

        h = \frac{R_{earth} \cdot \frac{z}{g}}{R_{earth} - \frac{z}{g}}

    where

        * :math:`R_{earth}` is the average radius of the Earth (see :py:attr:`earthkit.meteo.constants.R_earth`)
        * :math:`g` is the gravitational acceleration on the surface of
          the Earth (see :py:attr:`earthkit.meteo.constants.g`)
    """
    return xarray_ufunc(
        array.geometric_height_from_geopotential,
        z,
        R_earth,
        xarray_ufunc_kwargs={"parameters": "geometric_height_above_sea"},
    )


def _below_surface(func, t_sfc, h_sfc, p_sfc, target_p, vertical_dim, xarray_ufunc_kwargs):
    """Apply ``func`` elementwise to the surface inputs and the target pressures.

    A list or 1D array ``target_p`` becomes a new leading dimension ``vertical_dim`` labelled
    with its values. A number or a DataArray is passed unchanged (xarray broadcasting).
    """
    levels = False
    if not isinstance(target_p, xr.DataArray):
        values = np.asarray(target_p)
        if values.ndim > 1:
            raise ValueError(
                '"target_p" must be a number, a list, a 1D array or an xarray.DataArray. Found an array of '
                f"shape {values.shape}: wrap it into a DataArray to give the dimensions of the target levels."
            )
        if values.ndim == 1:
            for x in (t_sfc, h_sfc, p_sfc):
                if vertical_dim in getattr(x, "dims", ()) or vertical_dim in getattr(x, "coords", ()):
                    raise ValueError(
                        f'"vertical_dim" ("{vertical_dim}") must not be a dimension or coordinate of the surface '
                        "inputs when target_p is a list or a 1D array."
                    )
            target_p = xr.DataArray(values, dims=[vertical_dim], coords={vertical_dim: values})
            levels = True

    res = xarray_ufunc(func, t_sfc, h_sfc, p_sfc, target_p, xarray_ufunc_kwargs=xarray_ufunc_kwargs)
    return res.transpose(vertical_dim, ...) if levels else res


def extrapolate_temperature_to_pressure_levels_below_surface(
    t_sfc: xr.DataArray,
    h_sfc: xr.DataArray,
    p_sfc: xr.DataArray,
    target_p: xr.DataArray | float | Sequence[float] | np.ndarray,
    vertical_dim: str = "z",
) -> xr.DataArray:
    r"""Extrapolate temperature from the surface to pressure levels below the surface.

    Parameters
    ----------
    t_sfc : xr.DataArray
        Surface temperature (K)
    h_sfc : xr.DataArray
        Surface height above sea level (m)
    p_sfc : xr.DataArray
        Surface pressure (Pa)
    target_p : xr.DataArray | float | list | numpy.ndarray
        Target pressure (Pa):

        - a number: no vertical dimension is added.
        - a list or a 1D array: the levels become a new dimension ``vertical_dim``, which is the
          first dimension of the result and has the target values as coordinate. The values are
          never matched with the dimensions of the surface inputs, even when their length is the
          same as the size of one of them.
        - an :class:`xarray.DataArray`: broadcast against the other inputs following xarray
          rules, e.g. ``xr.DataArray([85000.0, 100000.0], dims="z")`` adds a ``z`` dimension.
          ``vertical_dim`` is not used.

        A numpy array with more than one dimension is not accepted: wrap it into a DataArray.
    vertical_dim : str
        Name of the new level dimension made from a list or 1D array ``target_p``. It must not be a
        dimension or coordinate of the surface inputs.

    Returns
    -------
    xr.DataArray
        Temperature (K)

    See :func:`earthkit.meteo.vertical.array.extrapolate_temperature_to_pressure_levels_below_surface`
    for the algorithm.
    """
    return _below_surface(
        _temperature_below_surface,
        t_sfc,
        h_sfc,
        p_sfc,
        target_p,
        vertical_dim,
        xarray_ufunc_kwargs={"parameters": "temperature"},
    )


def extrapolate_geopotential_to_pressure_levels_below_surface(
    t_sfc: xr.DataArray,
    h_sfc: xr.DataArray,
    p_sfc: xr.DataArray,
    target_p: xr.DataArray | float | Sequence[float] | np.ndarray,
    vertical_dim: str = "z",
) -> xr.DataArray:
    r"""Extrapolate geopotential from the surface to pressure levels below the surface.

    Parameters
    ----------
    t_sfc : xr.DataArray
        Surface temperature (K)
    h_sfc : xr.DataArray
        Surface height above sea level (m)
    p_sfc : xr.DataArray
        Surface pressure (Pa)
    target_p : xr.DataArray | float | list | numpy.ndarray
        Target pressure (Pa):

        - a number: no vertical dimension is added.
        - a list or a 1D array: the levels become a new dimension ``vertical_dim``, which is the
          first dimension of the result and has the target values as coordinate. The values are
          never matched with the dimensions of the surface inputs, even when their length is the
          same as the size of one of them.
        - an :class:`xarray.DataArray`: broadcast against the other inputs following xarray
          rules, e.g. ``xr.DataArray([85000.0, 100000.0], dims="z")`` adds a ``z`` dimension.
          ``vertical_dim`` is not used.

        A numpy array with more than one dimension is not accepted: wrap it into a DataArray.
    vertical_dim : str
        Name of the new level dimension made from a list or 1D array ``target_p``. It must not be a
        dimension or coordinate of the surface inputs.

    Returns
    -------
    xr.DataArray
        Geopotential (m^2/s^2)

    See :func:`earthkit.meteo.vertical.array.extrapolate_geopotential_to_pressure_levels_below_surface`
    for the algorithm.
    """
    return _below_surface(
        _geopotential_below_surface,
        t_sfc,
        h_sfc,
        p_sfc,
        target_p,
        vertical_dim,
        xarray_ufunc_kwargs={"parameters": "geopotential"},
    )
