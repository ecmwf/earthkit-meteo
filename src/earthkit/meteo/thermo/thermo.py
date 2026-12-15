# (C) Copyright 2026 ECMWF.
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
    TypeAlias,
    overload,
)

from earthkit.meteo import constants
from earthkit.meteo.utils.decorators import dispatch

if TYPE_CHECKING:
    import numpy as np  # type: ignore[import]
    import xarray  # type: ignore[import]
    from earthkit.data import Field, FieldList  # type: ignore[import]


ArrayLike: TypeAlias = Any


@overload
def specific_humidity_from_mixing_ratio(
    w: "ArrayLike",
) -> "ArrayLike": ...


@overload
def specific_humidity_from_mixing_ratio(
    w: "xarray.DataArray",
) -> "xarray.DataArray": ...


@overload
def specific_humidity_from_mixing_ratio(
    w: "FieldList",
) -> "FieldList": ...


@overload
def specific_humidity_from_mixing_ratio(
    w: "Field",
) -> "Field": ...


def specific_humidity_from_mixing_ratio(
    w: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the specific humidity from mixing ratio.

    Parameters
    ----------
    w : array-like | xarray.DataArray | FieldList | Field
        Mixing ratio (kg/kg)

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Specific humidity (kg/kg)


    The result is the specific humidity in kg/kg units. The computation is based on
    the following definition [Wallace2006]_:

    .. math::

        q = \frac {w}{1+w}


    Implementations
    ------------------------
    :func:`specific_humidity_from_mixing_ratio` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.specific_humidity_from_mixing_ratio` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.specific_humidity_from_mixing_ratio`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.specific_humidity_from_mixing_ratio`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(specific_humidity_from_mixing_ratio, array=True)
    return dispatched(w)


@overload
def mixing_ratio_from_specific_humidity(
    q: "ArrayLike",
) -> "ArrayLike": ...


@overload
def mixing_ratio_from_specific_humidity(
    q: "xarray.DataArray",
) -> "xarray.DataArray": ...


@overload
def mixing_ratio_from_specific_humidity(
    q: "FieldList",
) -> "FieldList": ...


@overload
def mixing_ratio_from_specific_humidity(
    q: "Field",
) -> "Field": ...


def mixing_ratio_from_specific_humidity(
    q: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the mixing ratio from specific humidity.

    Parameters
    ----------
    q : array-like | xarray.DataArray | FieldList | Field
        Specific humidity (kg/kg)

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Mixing ratio (kg/kg)


    The result is the mixing ratio in kg/kg units. The computation is based on
    the following definition [Wallace2006]_:

    .. math::

        w = \frac {q}{1-q}


    Implementations
    ------------------------
    :func:`mixing_ratio_from_specific_humidity` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.mixing_ratio_from_specific_humidity` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.mixing_ratio_from_specific_humidity`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.mixing_ratio_from_specific_humidity`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(mixing_ratio_from_specific_humidity, array=True)
    return dispatched(q)


@overload
def vapour_pressure_from_specific_humidity(
    q: "ArrayLike",
    p: "ArrayLike",
) -> "ArrayLike": ...


@overload
def vapour_pressure_from_specific_humidity(
    q: "xarray.DataArray",
    p: "xarray.DataArray",
) -> "xarray.DataArray": ...


@overload
def vapour_pressure_from_specific_humidity(
    q: "FieldList",
    p: "FieldList",
) -> "FieldList": ...


@overload
def vapour_pressure_from_specific_humidity(
    q: "Field",
    p: "Field",
) -> "Field": ...


def vapour_pressure_from_specific_humidity(
    q: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    p: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the vapour pressure from specific humidity.

    Parameters
    ----------
    q: array-like | xarray.DataArray | FieldList | Field
        Specific humidity (kg/kg)
    p: array-like | xarray.DataArray | FieldList | Field
        Pressure (Pa)

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Vapour pressure (Pa)


    The computation is based on the following formula [Wallace2006]_:

    .. math::

        e = \frac{pq}{\epsilon (1 + q(\frac{1}{\epsilon} -1 ))}

    with :math:`\epsilon =  R_{d}/R_{v}` (see :data:`earthkit.meteo.constants.epsilon`).


    Implementations
    ------------------------
    :func:`vapour_pressure_from_specific_humidity` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.vapour_pressure_from_specific_humidity` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.vapour_pressure_from_specific_humidity`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.vapour_pressure_from_specific_humidity`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(vapour_pressure_from_specific_humidity, array=True)
    return dispatched(q, p)


@overload
def vapour_pressure_from_mixing_ratio(
    w: "ArrayLike",
    p: "ArrayLike",
) -> "ArrayLike": ...


@overload
def vapour_pressure_from_mixing_ratio(
    w: "xarray.DataArray",
    p: "xarray.DataArray",
) -> "xarray.DataArray": ...


@overload
def vapour_pressure_from_mixing_ratio(
    w: "FieldList",
    p: "FieldList",
) -> "FieldList": ...


@overload
def vapour_pressure_from_mixing_ratio(
    w: "Field",
    p: "Field",
) -> "Field": ...


def vapour_pressure_from_mixing_ratio(
    w: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    p: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the vapour pressure from mixing ratio.

    Parameters
    ----------
    w: array-like | xarray.DataArray | FieldList | Field
        Mixing ratio (kg/kg)
    p: array-like | xarray.DataArray | FieldList | Field
        Pressure (Pa)

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Vapour pressure (Pa)


    The computation is based on the following formula:

    .. math::

        e = \frac{pw}{\epsilon + w}

    with :math:`\epsilon =  R_{d}/R_{v}` (see :data:`earthkit.meteo.constants.epsilon`).


    Implementations
    ------------------------
    :func:`vapour_pressure_from_mixing_ratio` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.vapour_pressure_from_mixing_ratio` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.vapour_pressure_from_mixing_ratio`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.vapour_pressure_from_mixing_ratio`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(vapour_pressure_from_mixing_ratio, array=True)
    return dispatched(w, p)


@overload
def specific_humidity_from_vapour_pressure(
    e: "ArrayLike",
    p: "ArrayLike",
    eps: float = 1e-4,
) -> "ArrayLike": ...


@overload
def specific_humidity_from_vapour_pressure(
    e: "xarray.DataArray",
    p: "xarray.DataArray",
    eps: float = 1e-4,
) -> "xarray.DataArray": ...


@overload
def specific_humidity_from_vapour_pressure(
    e: "FieldList",
    p: "FieldList",
    eps: float = 1e-4,
) -> "FieldList": ...


@overload
def specific_humidity_from_vapour_pressure(
    e: "Field",
    p: "Field",
    eps: float = 1e-4,
) -> "Field": ...


def specific_humidity_from_vapour_pressure(
    e: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    p: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    eps: float = 1e-4,
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the specific humidity from vapour pressure.

    Parameters
    ----------
    e: array-like | xarray.DataArray | FieldList | Field
        Vapour pressure (Pa)
    p: array-like | xarray.DataArray | FieldList | Field
        Pressure (Pa)
    eps: number
        Where p - e < ``eps`` nan is returned.

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Specific humidity (kg/kg)


    The computation is based on the following formula:

    .. math::

       q = \frac{\epsilon e}{p + e(\epsilon-1)}

    with :math:`\epsilon = R_{d}/R_{v}` (see :data:`earthkit.meteo.constants.epsilon`).


    Implementations
    ------------------------
    :func:`specific_humidity_from_vapour_pressure` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.specific_humidity_from_vapour_pressure` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.specific_humidity_from_vapour_pressure`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.specific_humidity_from_vapour_pressure`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(specific_humidity_from_vapour_pressure, array=True)
    return dispatched(e, p, eps=eps)


@overload
def mixing_ratio_from_vapour_pressure(
    e: "ArrayLike",
    p: "ArrayLike",
    eps: float = 1e-4,
) -> "ArrayLike": ...


@overload
def mixing_ratio_from_vapour_pressure(
    e: "xarray.DataArray",
    p: "xarray.DataArray",
    eps: float = 1e-4,
) -> "xarray.DataArray": ...


@overload
def mixing_ratio_from_vapour_pressure(
    e: "FieldList",
    p: "FieldList",
    eps: float = 1e-4,
) -> "FieldList": ...


@overload
def mixing_ratio_from_vapour_pressure(
    e: "Field",
    p: "Field",
    eps: float = 1e-4,
) -> "Field": ...


def mixing_ratio_from_vapour_pressure(
    e: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    p: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    eps: float = 1e-4,
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the mixing ratio from vapour pressure.

    Parameters
    ----------
    e: array-like | xarray.DataArray | FieldList | Field
        Vapour pressure (Pa)
    p: array-like | xarray.DataArray | FieldList | Field
        Pressure (Pa)
    eps: number
        Where p - e < ``eps`` nan is returned.

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Mixing ratio (kg/kg).


    The computation is based on the following formula:

    .. math::

       w = \frac{\epsilon e}{p - e}

    with :math:`\epsilon = R_{d}/R_{v}` (see :data:`earthkit.meteo.constants.epsilon`).


    Implementations
    ------------------------
    :func:`mixing_ratio_from_vapour_pressure` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.mixing_ratio_from_vapour_pressure` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.mixing_ratio_from_vapour_pressure`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.mixing_ratio_from_vapour_pressure`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(mixing_ratio_from_vapour_pressure, array=True)
    return dispatched(e, p, eps=eps)


@overload
def saturation_vapour_pressure(t: "ArrayLike", phase: str = "mixed", method: str = "ifs") -> "ArrayLike": ...


@overload
def saturation_vapour_pressure(
    t: "xarray.DataArray", phase: str = "mixed", method: str = "ifs"
) -> "xarray.DataArray": ...


@overload
def saturation_vapour_pressure(t: "FieldList", phase: str = "mixed", method: str = "ifs") -> "FieldList": ...


@overload
def saturation_vapour_pressure(t: "Field", phase: str = "mixed", method: str = "ifs") -> "Field": ...


def saturation_vapour_pressure(
    t: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    phase: str = "mixed",
    method: str = "ifs",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the saturation vapour pressure from temperature with respect to a phase.

    Parameters
    ----------
    t: array-like | xarray.DataArray | FieldList | Field
        Temperature (K)
    phase: str, optional
        Define the phase with respect to the saturation vapour pressure is computed.
        It is either “water”, “ice” or “mixed”.
    method: str, optional
        The computation method: \"ifs\" or \"huang\".

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Saturation vapour pressure (Pa)


    The actual computation is based on the ``method``:

    * \"ifs\": the algorithm taken from the IFS model [IFS-CY47R3-PhysicalProcesses]_ (see Chapter 12)
      is used. It uses the following formula when ``phase`` is \"water\" or \"ice\":

        .. math::

            e_{sat} = a_{1}\operatorname{exp} \left(a_{3}\frac{t-273.16}{t-a_{4}}\right)

      where the parameters are set as follows:

      * ``phase`` = \"water\": :math:`a_{1}` =611.21 Pa, :math:`a_{3}` =17.502 and :math:`a_{4}` =32.19 K
      * ``phase`` = \"ice\": :math:`a_{1}` =611.21 Pa, :math:`a_{3}` =22.587 and :math:`a_{4}` =-0.7 K

    * \"huang\": the formulas by [Huang2018]_ are used when ``phase`` is \"water\" or \"ice\":

        .. math::

            e_{wsat} =
            \frac{\operatorname{exp} \left(34.494 - \frac{4924.99}{t_{c} + 237.1}\right)}{(t_{c} + 105)^{1.57}}

            e_{isat} =
            \frac{\operatorname{exp} \left(43.494 - \frac{6545.8}{t_{c} + 278}\right)}{(t_{c} + 868)^{2}}

      where :math:`t_{c} = t - 273.15` is the temperature in °C. These formulas were fitted to
      the IAPWS reference data between 0 °C and 100 °C for water and between -100 °C and 0 °C
      for ice.

    When ``phase`` is \"mixed\" the formula is based on the value of ``t`` (for both methods):

    * if :math:`t <= t_{i}`: the formula for ``phase`` = \"ice\" is used (:math:`t_{i} = 250.16 K`)
    * if :math:`t >= t_{0}`: the formula for ``phase`` = \"water\" is used (:math:`t_{0} = 273.16 K`)
    * for the range :math:`t_{i} < t < t_{0}` an interpolation is used
      between the \"ice\" and \"water\" phases:

    .. math::

        \alpha(t) e_{wsat}(t) + (1 - \alpha(t)) e_{isat}(t)

    with :math:`\alpha(t) = (\frac{t-t_{i}}{t_{0}-t_{i}})^2`.


    Implementations
    ------------------------
    :func:`saturation_vapour_pressure` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.saturation_vapour_pressure` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.saturation_vapour_pressure`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.saturation_vapour_pressure`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(saturation_vapour_pressure, array=True)
    return dispatched(t, phase=phase, method=method)


@overload
def saturation_mixing_ratio(
    t: "ArrayLike",
    p: "ArrayLike",
    phase: str = "mixed",
    method: str = "ifs",
) -> "ArrayLike": ...


@overload
def saturation_mixing_ratio(
    t: "xarray.DataArray",
    p: "xarray.DataArray",
    phase: str = "mixed",
    method: str = "ifs",
) -> "xarray.DataArray": ...


@overload
def saturation_mixing_ratio(
    t: "FieldList",
    p: "FieldList",
    phase: str = "mixed",
    method: str = "ifs",
) -> "FieldList": ...


@overload
def saturation_mixing_ratio(
    t: "Field",
    p: "Field",
    phase: str = "mixed",
    method: str = "ifs",
) -> "Field": ...


def saturation_mixing_ratio(
    t: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    p: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    phase: str = "mixed",
    method: str = "ifs",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the saturation mixing ratio from temperature with respect to a phase.

    Parameters
    ----------
    t: array-like | xarray.DataArray | FieldList | Field
        Temperature (K)
    p: array-like | xarray.DataArray | FieldList | Field
        Pressure (Pa)
    phase: str
        Define the phase with respect to the :func:`saturation_vapour_pressure` is computed.
        It is either “water”, “ice” or “mixed”.
    method: str, optional
        The computation method of :func:`saturation_vapour_pressure`: \"ifs\" or \"huang\".

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Saturation mixing ratio (kg/kg)


    Equivalent to the following code:

    .. code-block:: python

        e = saturation_vapour_pressure(t, phase=phase, method=method)
        return mixing_ratio_from_vapour_pressure(e, p)


    Implementations
    ------------------------
    :func:`saturation_mixing_ratio` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.saturation_mixing_ratio` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.saturation_mixing_ratio`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.saturation_mixing_ratio`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(saturation_mixing_ratio, array=True)
    return dispatched(t, p, phase=phase, method=method)


@overload
def saturation_specific_humidity(
    t: "ArrayLike",
    p: "ArrayLike",
    phase: str = "mixed",
    method: str = "ifs",
) -> "ArrayLike": ...


@overload
def saturation_specific_humidity(
    t: "xarray.DataArray",
    p: "xarray.DataArray",
    phase: str = "mixed",
    method: str = "ifs",
) -> "xarray.DataArray": ...


@overload
def saturation_specific_humidity(
    t: "FieldList",
    p: "FieldList",
    phase: str = "mixed",
    method: str = "ifs",
) -> "FieldList": ...


@overload
def saturation_specific_humidity(
    t: "Field",
    p: "Field",
    phase: str = "mixed",
    method: str = "ifs",
) -> "Field": ...


def saturation_specific_humidity(
    t: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    p: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    phase: str = "mixed",
    method: str = "ifs",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the saturation specific humidity from temperature with respect to a phase.

    Parameters
    ----------
    t: array-like | xarray.DataArray | FieldList | Field
        Temperature (K)
    p: array-like | xarray.DataArray | FieldList | Field
        Pressure (Pa)
    phase: str, optional
        Define the phase with respect to the :func:`saturation_vapour_pressure` is computed.
        It is either “water”, “ice” or “mixed”.
    method: str, optional
        The computation method of :func:`saturation_vapour_pressure`: \"ifs\" or \"huang\".

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Saturation specific humidity (kg/kg)


    Equivalent to the following code:

    .. code-block:: python

        e = saturation_vapour_pressure(t, phase=phase, method=method)
        return specific_humidity_from_vapour_pressure(e, p)


    Implementations
    ------------------------
    :func:`saturation_specific_humidity` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.saturation_specific_humidity` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.saturation_specific_humidity`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.saturation_specific_humidity`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(saturation_specific_humidity, array=True)
    return dispatched(t, p, phase=phase, method=method)


@overload
def saturation_vapour_pressure_slope(
    t: "ArrayLike",
    phase: str = "mixed",
    method: str = "ifs",
) -> "ArrayLike": ...


@overload
def saturation_vapour_pressure_slope(
    t: "xarray.DataArray",
    phase: str = "mixed",
    method: str = "ifs",
) -> "xarray.DataArray": ...


@overload
def saturation_vapour_pressure_slope(
    t: "FieldList",
    phase: str = "mixed",
    method: str = "ifs",
) -> "FieldList": ...


@overload
def saturation_vapour_pressure_slope(
    t: "Field",
    phase: str = "mixed",
    method: str = "ifs",
) -> "Field": ...


def saturation_vapour_pressure_slope(
    t: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    phase: str = "mixed",
    method: str = "ifs",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the slope of saturation vapour pressure with respect to temperature.

    Parameters
    ----------
    t: array-like | xarray.DataArray | FieldList | Field
        Temperature (K)
    phase: str, optional
        Define the phase with respect to the computation will be performed.
        It is either “water”, “ice” or “mixed”. See :func:`saturation_vapour_pressure`
        for details.
    method: str, optional
        The computation method: \"ifs\" or \"huang\". See :func:`saturation_vapour_pressure`
        for details.

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Slope of saturation vapour pressure (Pa/K)


    Implementations
    ------------------------
    :func:`saturation_vapour_pressure_slope` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.saturation_vapour_pressure_slope` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.saturation_vapour_pressure_slope`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.saturation_vapour_pressure_slope`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(saturation_vapour_pressure_slope, array=True)
    return dispatched(t, phase=phase, method=method)


@overload
def saturation_mixing_ratio_slope(
    t: "ArrayLike",
    p: "ArrayLike",
    es: "ArrayLike" | None = None,
    es_slope: "ArrayLike" | None = None,
    phase: str = "mixed",
    eps: float = 1e-4,
    method: str = "ifs",
) -> "ArrayLike": ...


@overload
def saturation_mixing_ratio_slope(
    t: "xarray.DataArray",
    p: "xarray.DataArray",
    es: "xarray.DataArray" | None = None,
    es_slope: "xarray.DataArray" | None = None,
    phase: str = "mixed",
    eps: float = 1e-4,
    method: str = "ifs",
) -> "xarray.DataArray": ...


@overload
def saturation_mixing_ratio_slope(
    t: "FieldList",
    p: "FieldList",
    es: "FieldList" | None = None,
    es_slope: "FieldList" | None = None,
    phase: str = "mixed",
    eps: float = 1e-4,
    method: str = "ifs",
) -> "FieldList": ...


@overload
def saturation_mixing_ratio_slope(
    t: "Field",
    p: "Field",
    es: "Field" | None = None,
    es_slope: "Field" | None = None,
    phase: str = "mixed",
    eps: float = 1e-4,
    method: str = "ifs",
) -> "Field": ...


def saturation_mixing_ratio_slope(
    t: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    p: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    es: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field" | None = None,
    es_slope: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field" | None = None,
    phase: str = "mixed",
    eps: float = 1e-4,
    method: str = "ifs",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the slope of saturation mixing ratio with respect to temperature.

    Parameters
    ----------
    t: array-like | xarray.DataArray | FieldList | Field
        Temperature (K)
    p: array-like | xarray.DataArray | FieldList | Field
        Pressure (Pa)
    es: array-like | xarray.DataArray | FieldList | Field or None, optional
        :func:`saturation_vapour_pressure` pre-computed for the given ``phase`` and ``method`` (Pa)
    es_slope: array-like | xarray.DataArray | FieldList | Field or None, optional
        :func:`saturation_vapour_pressure_slope` pre-computed for the given ``phase`` and ``method`` (Pa/K)
    phase: str, optional
        Define the phase with respect to the computation will be performed.
        It is either “water”, “ice” or “mixed”. See :func:`saturation_vapour_pressure`
        for details.
    eps: number
        Where p - es < ``eps`` nan is returned.
    method: str, optional
        The computation method: \"ifs\" or \"huang\". See :func:`saturation_vapour_pressure`
        for details.

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Slope of saturation mixing ratio (:math:`kg kg^{-1} K^{-1}`)


    The computation is based on the following formula:

    .. math::

        \frac{\partial w_{s}}{\partial t} = \frac{\epsilon p}{(p-e_{s})^{2}} \frac{d e_{s}}{d t}

    where

        * :math:`\epsilon = R_{d}/R_{v}` (see :data:`earthkit.meteo.constants.epsilon`).
        * :math:`e_{s}` is the :func:`saturation_vapour_pressure` for the given ``phase`` and ``method``


    Implementations
    ------------------------
    :func:`saturation_mixing_ratio_slope` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.saturation_mixing_ratio_slope` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.saturation_mixing_ratio_slope`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.saturation_mixing_ratio_slope`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(saturation_mixing_ratio_slope, array=True)
    return dispatched(t, p, es, es_slope, phase=phase, eps=eps, method=method)


@overload
def saturation_specific_humidity_slope(
    t: "ArrayLike",
    p: "ArrayLike",
    es: "ArrayLike" | None = None,
    es_slope: "ArrayLike" | None = None,
    phase: str = "mixed",
    eps: float = 1e-4,
    method: str = "ifs",
) -> "ArrayLike": ...


@overload
def saturation_specific_humidity_slope(
    t: "xarray.DataArray",
    p: "xarray.DataArray",
    es: "xarray.DataArray" | None = None,
    es_slope: "xarray.DataArray" | None = None,
    phase: str = "mixed",
    eps: float = 1e-4,
    method: str = "ifs",
) -> "xarray.DataArray": ...


@overload
def saturation_specific_humidity_slope(
    t: "FieldList",
    p: "FieldList",
    es: "FieldList" | None = None,
    es_slope: "FieldList" | None = None,
    phase: str = "mixed",
    eps: float = 1e-4,
    method: str = "ifs",
) -> "FieldList": ...


@overload
def saturation_specific_humidity_slope(
    t: "Field",
    p: "Field",
    es: "Field" | None = None,
    es_slope: "Field" | None = None,
    phase: str = "mixed",
    eps: float = 1e-4,
    method: str = "ifs",
) -> "Field": ...


def saturation_specific_humidity_slope(
    t: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    p: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    es: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field" | None = None,
    es_slope: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field" | None = None,
    phase: str = "mixed",
    eps: float = 1e-4,
    method: str = "ifs",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the slope of saturation specific humidity with respect to temperature.

    Parameters
    ----------
    t: array-like | xarray.DataArray | FieldList | Field
        Temperature (K)
    p: array-like | xarray.DataArray | FieldList | Field
        Pressure (Pa)
    es: array-like | xarray.DataArray | FieldList | Field or None, optional
        :func:`saturation_vapour_pressure` pre-computed for the given ``phase`` and ``method`` (Pa)
    es_slope: array-like | xarray.DataArray | FieldList | Field or None, optional
        :func:`saturation_vapour_pressure_slope` pre-computed for the given ``phase`` and ``method`` (Pa/K)
    phase: str, optional
        Define the phase with respect to the computation will be performed.
        It is either “water”, “ice” or “mixed”. See :func:`saturation_vapour_pressure`
        for details.
    eps: number
        Where p - es < ``eps`` nan is returned.
    method: str, optional
        The computation method: \"ifs\" or \"huang\". See :func:`saturation_vapour_pressure`
        for details.

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Slope of saturation specific humidity (:math:`kg kg^{-1} K^{-1}`)


    The computation is based on the following formula:

    .. math::

        \frac{\partial q_{s}}{\partial t} =
        \frac{\epsilon p}{(p+e_{s}(\epsilon - 1))^{2}} \frac{d e_{s}}{d t}

    where

        * :math:`\epsilon = R_{d}/R_{v}` (see :data:`earthkit.meteo.constants.epsilon`).
        * :math:`e_{s}` is the :func:`saturation_vapour_pressure` for the given ``phase`` and ``method``


    Implementations
    ------------------------
    :func:`saturation_specific_humidity_slope` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.saturation_specific_humidity_slope` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.saturation_specific_humidity_slope`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.saturation_specific_humidity_slope`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(saturation_specific_humidity_slope, array=True)
    return dispatched(t, p, es=es, es_slope=es_slope, phase=phase, eps=eps, method=method)


@overload
def temperature_from_saturation_vapour_pressure(
    es: "ArrayLike",
) -> "ArrayLike": ...


@overload
def temperature_from_saturation_vapour_pressure(
    es: "xarray.DataArray",
) -> "xarray.DataArray": ...


@overload
def temperature_from_saturation_vapour_pressure(
    es: "FieldList",
) -> "FieldList": ...


@overload
def temperature_from_saturation_vapour_pressure(
    es: "Field",
) -> "Field": ...


def temperature_from_saturation_vapour_pressure(
    es: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the temperature from saturation vapour pressure.

    Parameters
    ----------
    es: array-like | xarray.DataArray | FieldList | Field
        :func:`saturation_vapour_pressure` (Pa)

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Temperature (K). For zero ``es`` values returns nan.


    The computation is always based on the "water" phase of the "ifs" method of
    the :func:`saturation_vapour_pressure` formulation irrespective of the
    phase and method ``es`` was computed with.


    Implementations
    ------------------------
    :func:`temperature_from_saturation_vapour_pressure` calls one of the
    following implementations depending on the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.temperature_from_saturation_vapour_pressure` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.temperature_from_saturation_vapour_pressure`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.temperature_from_saturation_vapour_pressure`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(temperature_from_saturation_vapour_pressure, array=True)
    return dispatched(es)


@overload
def relative_humidity_from_dewpoint(
    t: "ArrayLike",
    td: "ArrayLike",
) -> "ArrayLike": ...


@overload
def relative_humidity_from_dewpoint(
    t: "xarray.DataArray",
    td: "xarray.DataArray",
) -> "xarray.DataArray": ...


@overload
def relative_humidity_from_dewpoint(
    t: "FieldList",
    td: "FieldList",
) -> "FieldList": ...


@overload
def relative_humidity_from_dewpoint(
    t: "Field",
    td: "Field",
) -> "Field": ...


def relative_humidity_from_dewpoint(
    t: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    td: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the relative humidity from dewpoint temperature.

    Parameters
    ----------
    t: array-like | xarray.DataArray | FieldList | Field
        Temperature (K)
    td: array-like | xarray.DataArray | FieldList | Field
        Dewpoint (K)

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Relative humidity (%)


    The computation is based on the following formula:

    .. math::

        r = 100 \frac {e_{wsat}(td)}{e_{wsat}(t)}

    where :math:`e_{wsat}` is the :func:`saturation_vapour_pressure` over water.


    Implementations
    ------------------------
    :func:`relative_humidity_from_dewpoint` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.relative_humidity_from_dewpoint` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.relative_humidity_from_dewpoint`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.relative_humidity_from_dewpoint`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(relative_humidity_from_dewpoint, array=True)
    return dispatched(t, td)


@overload
def relative_humidity_from_specific_humidity(
    t: "ArrayLike",
    q: "ArrayLike",
    p: "ArrayLike",
) -> "ArrayLike": ...


@overload
def relative_humidity_from_specific_humidity(
    t: "xarray.DataArray",
    q: "xarray.DataArray",
    p: "xarray.DataArray",
) -> "xarray.DataArray": ...


@overload
def relative_humidity_from_specific_humidity(
    t: "FieldList",
    q: "FieldList",
    p: "FieldList",
) -> "FieldList": ...


@overload
def relative_humidity_from_specific_humidity(
    t: "Field",
    q: "Field",
    p: "Field",
) -> "Field": ...


def relative_humidity_from_specific_humidity(
    t: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    q: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    p: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the relative humidity from specific humidity.

    Parameters
    ----------
    t: array-like | xarray.DataArray | FieldList | Field
        Temperature (K)
    q: array-like | xarray.DataArray | FieldList | Field
        Specific humidity (kg/kg)
    p: array-like | xarray.DataArray | FieldList | Field
        Pressure (Pa)

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Relative humidity (%)


    The computation is based on the following formula:

    .. math::

        r = 100 \frac {e(q, p)}{e_{msat}(t)}

    where:

        * :math:`e` is the vapour pressure (see :func:`vapour_pressure_from_specific_humidity`)
        * :math:`e_{msat}` is the :func:`saturation_vapour_pressure` based on the \"mixed\" phase


    Implementations
    ------------------------
    :func:`relative_humidity_from_specific_humidity` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.relative_humidity_from_specific_humidity` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.relative_humidity_from_specific_humidity`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.relative_humidity_from_specific_humidity`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(relative_humidity_from_specific_humidity, array=True)
    return dispatched(t, q, p)


@overload
def specific_humidity_from_dewpoint(
    td: "ArrayLike",
    p: "ArrayLike",
) -> "ArrayLike": ...


@overload
def specific_humidity_from_dewpoint(
    td: "xarray.DataArray",
    p: "xarray.DataArray",
) -> "xarray.DataArray": ...


@overload
def specific_humidity_from_dewpoint(
    td: "FieldList",
    p: "FieldList",
) -> "FieldList": ...


@overload
def specific_humidity_from_dewpoint(
    td: "Field",
    p: "Field",
) -> "Field": ...


def specific_humidity_from_dewpoint(
    td: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    p: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the specific humidity from dewpoint.

    Parameters
    ----------
    td: array-like | xarray.DataArray | FieldList | Field
        Dewpoint (K)
    p: array-like | xarray.DataArray | FieldList | Field
        Pressure (Pa)

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Specific humidity (kg/kg)


    The computation starts with determining the vapour pressure:

    .. math::

        e(q, p) = e_{wsat}(td)

    where:

        * :math:`e` is the vapour pressure (see :func:`vapour_pressure_from_specific_humidity`)
        * :math:`e_{wsat}` is the :func:`saturation_vapour_pressure` over water
        * :math:`q` is the specific humidity

    Then `q` is computed from :math:`e` using :func:`specific_humidity_from_vapour_pressure`.


    Implementations
    ------------------------
    :func:`specific_humidity_from_dewpoint` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.specific_humidity_from_dewpoint` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.specific_humidity_from_dewpoint`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.specific_humidity_from_dewpoint`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(specific_humidity_from_dewpoint, array=True)
    return dispatched(td, p)


@overload
def mixing_ratio_from_dewpoint(
    td: "ArrayLike",
    p: "ArrayLike",
) -> "ArrayLike": ...


@overload
def mixing_ratio_from_dewpoint(
    td: "xarray.DataArray",
    p: "xarray.DataArray",
) -> "xarray.DataArray": ...


@overload
def mixing_ratio_from_dewpoint(
    td: "FieldList",
    p: "FieldList",
) -> "FieldList": ...


@overload
def mixing_ratio_from_dewpoint(
    td: "Field",
    p: "Field",
) -> "Field": ...


def mixing_ratio_from_dewpoint(
    td: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    p: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the mixing ratio from dewpoint.

    Parameters
    ----------
    td: array-like | xarray.DataArray | FieldList | Field
        Dewpoint (K)
    p: array-like | xarray.DataArray | FieldList | Field
        Pressure (Pa)

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Specific humidity (kg/kg)


    The computation starts with determining the vapour pressure:

    .. math::

        e(w, p) = e_{wsat}(td)

    where:

        * :math:`e` is the vapour pressure (see :func:`vapour_pressure_from_mixing_ratio`)
        * :math:`e_{wsat}` is the :func:`saturation_vapour_pressure` over water
        * :math:`w` is the mixing ratio

    Then `w` is computed from :math:`e` using :func:`mixing_ratio_from_vapour_pressure`.


    Implementations
    ------------------------
    :func:`mixing_ratio_from_dewpoint` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.mixing_ratio_from_dewpoint` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.mixing_ratio_from_dewpoint`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.mixing_ratio_from_dewpoint`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(mixing_ratio_from_dewpoint, array=True)
    return dispatched(td, p)


@overload
def specific_humidity_from_relative_humidity(
    t: "ArrayLike",
    r: "ArrayLike",
    p: "ArrayLike",
) -> "ArrayLike": ...


@overload
def specific_humidity_from_relative_humidity(
    t: "xarray.DataArray",
    r: "xarray.DataArray",
    p: "xarray.DataArray",
) -> "xarray.DataArray": ...


@overload
def specific_humidity_from_relative_humidity(
    t: "FieldList",
    r: "FieldList",
    p: "FieldList",
) -> "FieldList": ...


@overload
def specific_humidity_from_relative_humidity(
    t: "Field",
    r: "Field",
    p: "Field",
) -> "Field": ...


def specific_humidity_from_relative_humidity(
    t: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    r: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    p: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the specific humidity from relative_humidity.

    Parameters
    ----------
    t: array-like | xarray.DataArray | FieldList | Field
        Temperature (K)
    r: array-like | xarray.DataArray | FieldList | Field
        Relative humidity(%)
    p: array-like | xarray.DataArray | FieldList | Field
        Pressure (Pa)

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Specific humidity (kg/kg) units


    The computation starts with determining the the vapour pressure:

    .. math::

        e(q, p) = r \frac{e_{msat}(t)}{100}

    where:

        * :math:`e` is the vapour pressure (see :func:`vapour_pressure`)
        * :math:`e_{msat}` is the :func:`saturation_vapour_pressure` based on the \"mixed\" phase
        * :math:`q` is the specific humidity

    Then :math:`q` is computed from :math:`e` using :func:`specific_humidity_from_vapour_pressure`.


    Implementations
    ------------------------
    :func:`specific_humidity_from_relative_humidity` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.specific_humidity_from_relative_humidity` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.specific_humidity_from_relative_humidity`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.specific_humidity_from_relative_humidity`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(specific_humidity_from_relative_humidity, array=True)
    return dispatched(t, r, p)


@overload
def dewpoint_from_relative_humidity(
    t: "ArrayLike",
    r: "ArrayLike",
) -> "ArrayLike": ...


@overload
def dewpoint_from_relative_humidity(
    t: "xarray.DataArray",
    r: "xarray.DataArray",
) -> "xarray.DataArray": ...


@overload
def dewpoint_from_relative_humidity(
    t: "FieldList",
    r: "FieldList",
) -> "FieldList": ...


@overload
def dewpoint_from_relative_humidity(
    t: "Field",
    r: "Field",
) -> "Field": ...


def dewpoint_from_relative_humidity(
    t: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    r: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the dewpoint temperature from relative humidity.

    Parameters
    ----------
    t: array-like | xarray.DataArray | FieldList | Field
        Temperature (K)
    r: array-like | xarray.DataArray | FieldList | Field
        Relative humidity (%)

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Dewpoint temperature (K). For zero ``r`` values returns nan.


    The computation starts with determining the the saturation vapour pressure over
    water at the dewpoint temperature:

    .. math::

        e_{wsat}(td) = \frac{r e_{wsat}(t)}{100}

    where:

    * :math:`e_{wsat}` is the :func:`saturation_vapour_pressure` over water
    * :math:`td` is the dewpoint.

    Then :math:`td` is computed from :math:`e_{wsat}(td)` by inverting the
    equations used in :func:`saturation_vapour_pressure`.


    Implementations
    ------------------------
    :func:`dewpoint_from_relative_humidity` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.dewpoint_from_relative_humidity` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.dewpoint_from_relative_humidity`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.dewpoint_from_relative_humidity`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(dewpoint_from_relative_humidity, array=True)
    return dispatched(t, r)


@overload
def dewpoint_from_specific_humidity(
    q: "ArrayLike",
    p: "ArrayLike",
) -> "ArrayLike": ...


@overload
def dewpoint_from_specific_humidity(
    q: "xarray.DataArray",
    p: "xarray.DataArray",
) -> "xarray.DataArray": ...


@overload
def dewpoint_from_specific_humidity(
    q: "FieldList",
    p: "FieldList",
) -> "FieldList": ...


@overload
def dewpoint_from_specific_humidity(
    q: "Field",
    p: "Field",
) -> "Field": ...


def dewpoint_from_specific_humidity(
    q: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    p: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the dewpoint temperature from specific humidity.

    Parameters
    ----------
    q: array-like | xarray.DataArray | FieldList | Field
        Specific humidity (kg/kg)
    p: array-like | xarray.DataArray | FieldList | Field
        Pressure (Pa)

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Dewpoint temperature (K). For zero ``q`` values returns nan.


    The computation starts with determining the the saturation vapour pressure over
    water at the dewpoint temperature:

    .. math::

        e_{wsat}(td) = e(q, p)

    where:

        * :math:`e` is the vapour pressure (see :func:`vapour_pressure_from_specific_humidity`)
        * :math:`e_{wsat}` is the :func:`saturation_vapour_pressure` over water
        * :math:`td` is the dewpoint

    Then :math:`td` is computed from :math:`e_{wsat}(td)` by inverting the equations
    used in :func:`saturation_vapour_pressure`.


    Implementations
    ------------------------
    :func:`dewpoint_from_specific_humidity` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.dewpoint_from_specific_humidity` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.dewpoint_from_specific_humidity`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.dewpoint_from_specific_humidity`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(dewpoint_from_specific_humidity, array=True)
    return dispatched(q, p)


@overload
def dewpoint_from_mixing_ratio(
    w: "ArrayLike",
    p: "ArrayLike",
) -> "ArrayLike": ...


@overload
def dewpoint_from_mixing_ratio(
    w: "xarray.DataArray",
    p: "xarray.DataArray",
) -> "xarray.DataArray": ...


@overload
def dewpoint_from_mixing_ratio(
    w: "FieldList",
    p: "FieldList",
) -> "FieldList": ...


@overload
def dewpoint_from_mixing_ratio(
    w: "Field",
    p: "Field",
) -> "Field": ...


def dewpoint_from_mixing_ratio(
    w: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    p: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the dewpoint temperature from mixing ratio.

    Parameters
    ----------
    w: array-like | xarray.DataArray | FieldList | Field
        Mixing ratio (kg/kg)
    p: array-like | xarray.DataArray | FieldList | Field
        Pressure (Pa)

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Dewpoint temperature (K). For zero ``w`` values returns nan.


    The computation starts with determining the saturation vapour pressure over
    water at the dewpoint temperature:

    .. math::

        e_{wsat}(td) = e(w, p)

    where:

        * :math:`e` is the vapour pressure (see :func:`vapour_pressure_from_mixing_ratio`)
        * :math:`e_{wsat}` is the :func:`saturation_vapour_pressure` over water
        * :math:`td` is the dewpoint

    Then :math:`td` is computed from :math:`e_{wsat}(td)` by inverting the equations
    used in :func:`saturation_vapour_pressure`. This is the inverse of
    :func:`mixing_ratio_from_dewpoint`.

    For a fixed ``w`` and a range of ``p`` the result is the saturation mixing ratio
    line (isohume) of thermodynamic diagrams.


    Implementations
    ------------------------
    :func:`dewpoint_from_mixing_ratio` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.dewpoint_from_mixing_ratio` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.dewpoint_from_mixing_ratio`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.dewpoint_from_mixing_ratio`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(dewpoint_from_mixing_ratio, array=True)
    return dispatched(w, p)


@overload
def virtual_temperature(
    t: "ArrayLike",
    q: "ArrayLike",
) -> "ArrayLike": ...


@overload
def virtual_temperature(
    t: "xarray.DataArray",
    q: "xarray.DataArray",
) -> "xarray.DataArray": ...


@overload
def virtual_temperature(
    t: "FieldList",
    q: "FieldList",
) -> "FieldList": ...


@overload
def virtual_temperature(
    t: "Field",
    q: "Field",
) -> "Field": ...


def virtual_temperature(
    t: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    q: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the virtual temperature from temperature and specific humidity.

    Parameters
    ----------
    t: array-like | xarray.DataArray | FieldList | Field
        Temperature (K)s
    q: array-like | xarray.DataArray | FieldList | Field
        Specific humidity (kg/kg)

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Virtual temperature (K)


    The computation is based on the following formula [Wallace2006]_:

    .. math::

        t_{v} = t (1 + \frac{1 - \epsilon}{\epsilon} q)

    with :math:`\epsilon = R_{d}/R_{v}` (see :data:`earthkit.meteo.constants.epsilon`).


    Implementations
    ------------------------
    :func:`virtual_temperature` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.virtual_temperature` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.virtual_temperature`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.virtual_temperature`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(virtual_temperature, array=True)
    return dispatched(t, q)


@overload
def virtual_potential_temperature(
    t: "ArrayLike",
    q: "ArrayLike",
    p: "ArrayLike",
) -> "ArrayLike": ...


@overload
def virtual_potential_temperature(
    t: "xarray.DataArray",
    q: "xarray.DataArray",
    p: "xarray.DataArray",
) -> "xarray.DataArray": ...


@overload
def virtual_potential_temperature(
    t: "FieldList",
    q: "FieldList",
    p: "FieldList",
) -> "FieldList": ...


@overload
def virtual_potential_temperature(
    t: "Field",
    q: "Field",
    p: "Field",
) -> "Field": ...


def virtual_potential_temperature(
    t: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    q: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    p: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the virtual potential temperature from temperature and specific humidity.

    Parameters
    ----------
    t: array-like | xarray.DataArray | FieldList | Field
        Temperature (K)
    q: array-like | xarray.DataArray | FieldList | Field
        Specific humidity (kg/kg)
    p: array-like | xarray.DataArray | FieldList | Field
        Pressure (Pa)

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Virtual potential temperature (K)


    The computation is based on the following formula:

    .. math::

        \Theta_{v} = \theta (1 + \frac{1 - \epsilon}{\epsilon} q)

    where:

        * :math:`\Theta` is the :func:`potential_temperature`
        * :math:`\epsilon = R_{d}/R_{v}` (see :data:`earthkit.meteo.constants.epsilon`).


    Implementations
    ------------------------
    :func:`virtual_potential_temperature` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.virtual_potential_temperature` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.virtual_potential_temperature`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.virtual_potential_temperature`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(virtual_potential_temperature, array=True)
    return dispatched(t, q, p)


@overload
def potential_temperature(
    t: "ArrayLike",
    p: "ArrayLike",
) -> "ArrayLike": ...


@overload
def potential_temperature(
    t: "xarray.DataArray",
    p: "xarray.DataArray",
) -> "xarray.DataArray": ...


@overload
def potential_temperature(
    t: "FieldList",
    p: "FieldList" | None = None,
) -> "FieldList": ...


@overload
def potential_temperature(
    t: "Field",
    p: "Field" | None = None,
) -> "Field": ...


def potential_temperature(
    t: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    p: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field" | None = None,
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the potential temperature.

    Parameters
    ----------
    t: array-like | xarray.DataArray | FieldList | Field
        Temperature (K)
    p: array-like | xarray.DataArray | FieldList | Field
        Pressure (Pa)

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Potential temperature (K)


    The computation is based on the following formula [Wallace2006]_:

    .. math::

       \theta = t \left(\frac{10^{5}}{p}\right)^{\kappa}

    with :math:`\kappa = R_{d}/c_{pd}` (see :data:`earthkit.meteo.constants.kappa`).


    Implementations
    ------------------------
    :func:`potential_temperature` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.potential_temperature` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.potential_temperature`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.potential_temperature`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(potential_temperature, array=True)
    return dispatched(t, p)


@overload
def temperature_from_potential_temperature(
    th: "ArrayLike",
    p: "ArrayLike",
) -> "ArrayLike": ...


@overload
def temperature_from_potential_temperature(
    th: "xarray.DataArray",
    p: "xarray.DataArray",
) -> "xarray.DataArray": ...


@overload
def temperature_from_potential_temperature(
    th: "FieldList",
    p: "FieldList" | None = None,
) -> "FieldList": ...


@overload
def temperature_from_potential_temperature(
    th: "Field",
    p: "Field" | None = None,
) -> "Field": ...


def temperature_from_potential_temperature(
    th: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    p: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field" | None = None,
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the temperature from potential temperature.

    Parameters
    ----------
    th: array-like | xarray.DataArray | FieldList | Field
        Potential temperature (K)
    p: array-like | xarray.DataArray | FieldList | Field
        Pressure (Pa)

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Temperature (K)


    The computation is based on the following formula:

    .. math::

       t = \theta (\frac{p}{10^{5}})^{\kappa}

    with :math:`\kappa = R_{d}/c_{pd}` (see :data:`earthkit.meteo.constants.kappa`).


    Implementations
    ------------------------
    :func:`temperature_from_potential_temperature` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.temperature_from_potential_temperature` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.temperature_from_potential_temperature`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.temperature_from_potential_temperature`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(temperature_from_potential_temperature, array=True)
    return dispatched(th, p)


@overload
def pressure_on_dry_adiabat(
    t: "ArrayLike",
    t_def: "ArrayLike",
    p_def: "ArrayLike",
) -> "ArrayLike": ...


@overload
def pressure_on_dry_adiabat(
    t: "xarray.DataArray",
    t_def: "xarray.DataArray",
    p_def: "xarray.DataArray",
) -> "xarray.DataArray": ...


@overload
def pressure_on_dry_adiabat(
    t: "FieldList",
    t_def: "FieldList",
    p_def: "FieldList",
) -> "FieldList": ...


@overload
def pressure_on_dry_adiabat(
    t: "Field",
    t_def: "Field",
    p_def: "Field",
) -> "Field": ...


def pressure_on_dry_adiabat(
    t: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    t_def: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    p_def: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the pressure on a dry adiabat.

    Parameters
    ----------
    t: array-like | xarray.DataArray | FieldList | Field
        Temperature on the dry adiabat (K)
    t_def: array-like | xarray.DataArray | FieldList | Field
        Temperature defining the dry adiabat (K)
    p_def: array-like | xarray.DataArray | FieldList | Field
        Pressure defining the dry adiabat (Pa)

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Pressure on the dry adiabat (Pa)


    The computation is based on the following formula:

    .. math::

       p = p_{def} (\frac{t}{t_{def}})^{\frac{1}{\kappa}}

    with :math:`\kappa =  R_{d}/c_{pd}` (see :data:`earthkit.meteo.constants.kappa`).


    Implementations
    ------------------------
    :func:`pressure_on_dry_adiabat` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.pressure_on_dry_adiabat` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.pressure_on_dry_adiabat`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.pressure_on_dry_adiabat`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(pressure_on_dry_adiabat, array=True)
    return dispatched(t, t_def, p_def)


@overload
def temperature_on_dry_adiabat(
    p: "ArrayLike",
    t_def: "ArrayLike",
    p_def: "ArrayLike",
) -> "ArrayLike": ...


@overload
def temperature_on_dry_adiabat(
    p: "xarray.DataArray",
    t_def: "xarray.DataArray",
    p_def: "xarray.DataArray",
) -> "xarray.DataArray": ...


@overload
def temperature_on_dry_adiabat(
    p: "FieldList",
    t_def: "FieldList",
    p_def: "FieldList",
) -> "FieldList": ...


@overload
def temperature_on_dry_adiabat(
    p: "Field",
    t_def: "Field",
    p_def: "Field",
) -> "Field": ...


def temperature_on_dry_adiabat(
    p: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    t_def: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    p_def: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the temperature on a dry adiabat.

    Parameters
    ----------
    p: array-like | xarray.DataArray | FieldList | Field
        Pressure on the dry adiabat (Pa)
    t_def: array-like | xarray.DataArray | FieldList | Field
        Temperature defining the dry adiabat (K)
    p_def: array-like | xarray.DataArray | FieldList | Field
        Pressure defining the dry adiabat (Pa)

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Temperature on the dry adiabat (K)


    The computation is based on the following formula:

    .. math::

       t = t_{def} (\frac{p}{p_{def}})^{\kappa}

    with :math:`\kappa =  R_{d}/c_{pd}` (see :data:`earthkit.meteo.constants.kappa`).


    Implementations
    ------------------------
    :func:`temperature_on_dry_adiabat` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.temperature_on_dry_adiabat` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.temperature_on_dry_adiabat`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.temperature_on_dry_adiabat`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(temperature_on_dry_adiabat, array=True)
    return dispatched(p, t_def, p_def)


@overload
def lcl_temperature(
    t: "ArrayLike",
    td: "ArrayLike",
    method: str = "davies",
) -> "ArrayLike": ...


@overload
def lcl_temperature(
    t: "xarray.DataArray",
    td: "xarray.DataArray",
    method: str = "davies",
) -> "xarray.DataArray": ...


@overload
def lcl_temperature(
    t: "FieldList",
    td: "FieldList",
    method: str = "davies",
) -> "FieldList": ...


@overload
def lcl_temperature(
    t: "Field",
    td: "Field",
    method: str = "davies",
) -> "Field": ...


def lcl_temperature(
    t: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    td: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    method: str = "davies",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the Lifting Condensation Level (LCL) temperature from dewpoint.

    Parameters
    ----------
    t: array-like | xarray.DataArray | FieldList | Field
        Temperature at the start level (K)
    td: array-like | xarray.DataArray | FieldList | Field
        Dewpoint at the start level (K)
    method: str, optional
        The computation method: "davies" or "bolton".

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Temperature of the LCL (K)


    The actual computation is based on the ``method``:

    * "davies": the formula by [DaviesJones1983]_ is used (it is also used by the IFS model):

        .. math::

            t_{LCL} = td - (0.212 + 1.571\times 10^{-3} (td - t_{0}) - 4.36\times 10^{-4} (t - t_{0})) (t - td)

      where :math:`t_{0}` is the triple point of water (see :data:`earthkit.meteo.constants.T0`).

    * "bolton": the formula by [Bolton1980]_ is used:

        .. math::

            t_{LCL} = 56.0 +  \frac{1}{\frac{1}{td - 56} + \frac{log(\frac{t}{td})}{800}}


    Implementations
    ------------------------
    :func:`lcl_temperature` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.lcl_temperature` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.lcl_temperature`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.lcl_temperature`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(lcl_temperature, array=True)
    return dispatched(t, td, method=method)


@overload
def lcl(
    t: "ArrayLike",
    td: "ArrayLike",
    p: "ArrayLike",
    method: str = "davies",
) -> tuple["ArrayLike", "ArrayLike"]: ...


@overload
def lcl(
    t: "xarray.DataArray",
    td: "xarray.DataArray",
    p: "xarray.DataArray",
    method: str = "davies",
) -> tuple["xarray.DataArray", "xarray.DataArray"]: ...


@overload
def lcl(
    t: "FieldList",
    td: "FieldList",
    p: "FieldList",
    method: str = "davies",
) -> tuple["FieldList", "FieldList"]: ...


@overload
def lcl(
    t: "Field",
    td: "Field",
    p: "Field",
    method: str = "davies",
) -> tuple["Field", "Field"]: ...


def lcl(
    t: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    td: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    p: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    method: str = "davies",
) -> tuple[
    "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
]:
    r"""Compute the temperature and pressure of the Lifting Condensation Level (LCL) from dewpoint.

    Parameters
    ----------
    t: array-like | xarray.DataArray | FieldList | Field
        Temperature at the start level (K)
    td: array-like | xarray.DataArray | FieldList | Field
        Dewpoint at the start level (K)
    p: array-like | xarray.DataArray | FieldList | Field
        Pressure at the start level (Pa)
        method: str
    method: str, optional
        The computation method: "davies" or "bolton".

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Temperature of the LCL (K)
    array-like | xarray.DataArray | FieldList | Field
        Pressure of the LCL (Pa)


    The LCL temperature is determined by :func:`lcl_temperature` with the given ``method``
    and the pressure is computed with :math:`t_{LCL}` using :func:`pressure_on_dry_adiabat`.


    Implementations
    ------------------------
    :func:`lcl` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.lcl` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.lcl`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.lcl`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(lcl, array=True)
    return dispatched(t, td, p, method=method)


@overload
def ept_from_dewpoint(
    t: "ArrayLike",
    td: "ArrayLike",
    p: "ArrayLike",
    method: str = "ifs",
) -> "ArrayLike": ...


@overload
def ept_from_dewpoint(
    t: "xarray.DataArray",
    td: "xarray.DataArray",
    p: "xarray.DataArray",
    method: str = "ifs",
) -> "xarray.DataArray": ...


@overload
def ept_from_dewpoint(
    t: "FieldList",
    td: "FieldList",
    p: "FieldList",
    method: str = "ifs",
) -> "FieldList": ...


@overload
def ept_from_dewpoint(
    t: "Field",
    td: "Field",
    p: "Field",
    method: str = "ifs",
) -> "Field": ...


def ept_from_dewpoint(
    t: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    td: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    p: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    method: str = "ifs",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the equivalent potential temperature from dewpoint.

    Parameters
    ----------
    t: array-like | xarray.DataArray | FieldList | Field
        Temperature (K)
    td: array-like | xarray.DataArray | FieldList | Field
        Dewpoint (K)
    p: array-like | xarray.DataArray | FieldList | Field
        Pressure (Pa)
    method: str, optional
        Specify the computation method. The possible values are: "ifs", "bolton35", "bolton39", "bolton43".

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Equivalent potential temperature (K)


    The actual computation is based on the value of ``method``:

    * "ifs": the formula from the IFS model [IFS-CY47R3-PhysicalProcesses]_ (Chapter 6.11) is used:

        .. math::

            \Theta_{e} = \Theta \operatorname{exp}(\frac{L_{v} q}{c_{pd} t_{LCL}})

    * "bolton35": Eq (35) from [Bolton1980]_ is used:

        .. math::

            \Theta_{e} = t (\frac{10^{5}}{p})^{\kappa (1-0.28 w)} \operatorname{exp}(\frac{2675 w}{t_{LCL}})

    * "bolton39": Eq (39) from [Bolton1980]_ is used:

        .. math::

            \Theta_{e} =
            t (\frac{10^{5}}{p-e})^{\kappa} (\frac{t}{t_{LCL}})^{0.28 w} \operatorname{exp}[(\frac{3036}{t_{LCL}} -
            1.78)w(1+0.448 w)]

    * "bolton43": Eq (43) from [Bolton1980]_ is used:

        .. math::

            \Theta_{e} =
            t (\frac{10^{5}}{p})^{\kappa (1-0.28 w)} exp[(\frac{3376}{t_{LCL}} -
            2.54)w(1+0.81w)]

    where:

        * :math:`\Theta` is the :func:`potential_temperature`
        * :math:`t_{LCL}` is the temperature at the Lifting Condensation Level computed
          with :func:`lcl_temperature` using option:

            * method="davis" when ``method`` is "ifs"
            * method="bolton" when ``method`` is "bolton35", "bolton39", or "bolton43"
        * :math:`q` is the specific humidity computed with :func:`specific_humidity_from_dewpoint`
        * :math:`w`: is the mixing ratio computed with :func:`mixing_ratio_from_dewpoint`
        * :math:`e` is the vapour pressure computed with :func:`vapour_pressure_from_mixing_ratio`
        * :math:`L_{v}`: is the latent heat of vaporisation
          (see :data:`earthkit.meteo.constants.Lv`)
        * :math:`c_{pd}` is the specific heat of dry air on constant pressure
          (see :data:`earthkit.meteo.constants.c_pd`)
        * :math:`\kappa = R_{d}/c_{pd}` (see :data:`earthkit.meteo.constants.kappa`)


    Implementations
    ------------------------
    :func:`ept_from_dewpoint` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.ept_from_dewpoint` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.ept_from_dewpoint`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.ept_from_dewpoint`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(ept_from_dewpoint, array=True)
    return dispatched(t, td, p, method=method)


@overload
def ept_from_specific_humidity(
    t: "ArrayLike",
    q: "ArrayLike",
    p: "ArrayLike",
    method: str = "ifs",
) -> "ArrayLike": ...


@overload
def ept_from_specific_humidity(
    t: "xarray.DataArray",
    q: "xarray.DataArray",
    p: "xarray.DataArray",
    method: str = "ifs",
) -> "xarray.DataArray": ...


@overload
def ept_from_specific_humidity(
    t: "FieldList",
    q: "FieldList",
    p: "FieldList",
    method: str = "ifs",
) -> "FieldList": ...


@overload
def ept_from_specific_humidity(
    t: "Field",
    q: "Field",
    p: "Field",
    method: str = "ifs",
) -> "Field": ...


def ept_from_specific_humidity(
    t: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    q: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    p: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    method: str = "ifs",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the equivalent potential temperature from specific humidity.

    Parameters
    ----------
    t: array-like | xarray.DataArray | FieldList | Field
        Temperature (K)
    q: array-like | xarray.DataArray | FieldList | Field
        Specific humidity (kg/kg)
    p: array-like | xarray.DataArray | FieldList | Field
        Pressure (Pa)
    method: str, optional
        Specify the computation method. The possible values are: "ifs",
        "bolton35", "bolton39", "bolton43". See :func:`ept_from_dewpoint` for details.

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Equivalent potential temperature (K)


    The computations are the same as in :func:`ept_from_dewpoint`
    (the dewpoint is computed from q with :func:`dewpoint_from_specific_humidity`).


    Implementations
    ------------------------
    :func:`ept_from_specific_humidity` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.ept_from_specific_humidity` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.ept_from_specific_humidity`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.ept_from_specific_humidity`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(ept_from_specific_humidity, array=True)
    return dispatched(t, q, p, method=method)


@overload
def saturation_ept(
    t: "ArrayLike",
    p: "ArrayLike",
    method: str = "ifs",
) -> "ArrayLike": ...


@overload
def saturation_ept(
    t: "xarray.DataArray",
    p: "xarray.DataArray",
    method: str = "ifs",
) -> "xarray.DataArray": ...


@overload
def saturation_ept(
    t: "FieldList",
    p: "FieldList",
    method: str = "ifs",
) -> "FieldList": ...


@overload
def saturation_ept(
    t: "Field",
    p: "Field",
    method: str = "ifs",
) -> "Field": ...


def saturation_ept(
    t: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    p: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    method: str = "ifs",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the saturation equivalent potential temperature.

    Parameters
    ----------
    t: array-like | xarray.DataArray | FieldList | Field
        Temperature (K)
    p: array-like | xarray.DataArray | FieldList | Field
        Pressure (Pa)
    method: str, optional
        Specifies the computation method. The possible values are: "ifs", "bolton35", "bolton39".

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Saturation equivalent potential temperature (K)


    The actual computation is based on the ``method``:

    * "ifs": The formula is based on the equivalent potential temperature definition used
       in the IFS model [IFS-CY47R3-PhysicalProcesses]_ (see Chapter 6.11) :

        .. math::

            \Theta_{esat} = \Theta \operatorname{exp}(\frac{L_{v} q_{sat}}{c_{pd} t})

    * "bolton35": Eq (35) from [Bolton1980]_ is used:

        .. math::

            \Theta_{e} = t (\frac{10^{5}}{p})^{\kappa (1-0.28 w_{sat})} \operatorname{exp}(\frac{2675 w_{sat}}{t})

    * "bolton39": Eq (39) from [Bolton1980]_ is used:

        .. math::

            \Theta_{e} =
            t (\frac{10^{5}}{p-e_{sat}})^{\kappa} \operatorname{exp}[(\frac{3036}{t} - 1.78)w_{sat}(1+0.448 w_{sat})]

    where:

        * :math:`\Theta` is the :func:`potential_temperature`
        * :math:`e_{sat}` is the :func:`saturation_vapor_pressure`
        * :math:`q_{sat}` is the :func:`saturation_specific_humidity`
        * :math:`w_{sat}` is the :func:`saturation_mixing_ratio`
        * :math:`L_{v}` is the specific latent heat of vaporization (see :data:`earthkit.meteo.constants.Lv`)
        * :math:`c_{pd}` is the specific heat of dry air on constant pressure
          (see :data:`earthkit.meteo.constants.c_pd`)


    Implementations
    ------------------------
    :func:`saturation_ept` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.saturation_ept` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.saturation_ept`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.saturation_ept`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(saturation_ept, array=True)
    return dispatched(t, p, method=method)


@overload
def temperature_on_moist_adiabat(
    ept: "ArrayLike",
    p: "ArrayLike",
    ept_method: str = "ifs",
    t_method: str = "bisect",
) -> "ArrayLike": ...


@overload
def temperature_on_moist_adiabat(
    ept: "xarray.DataArray",
    p: "xarray.DataArray",
    ept_method: str = "ifs",
    t_method: str = "bisect",
) -> "xarray.DataArray": ...


@overload
def temperature_on_moist_adiabat(
    ept: "FieldList",
    p: "FieldList",
    ept_method: str = "ifs",
    t_method: str = "bisect",
) -> "FieldList": ...


@overload
def temperature_on_moist_adiabat(
    ept: "Field",
    p: "Field",
    ept_method: str = "ifs",
    t_method: str = "bisect",
) -> "Field": ...


def temperature_on_moist_adiabat(
    ept: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    p: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    ept_method: str = "ifs",
    t_method: str = "bisect",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the temperature on a moist adiabat (pseudoadiabat).

    Parameters
    ----------
    ept: array-like | xarray.DataArray | FieldList | Field
        Equivalent potential temperature defining the moist adiabat (K)
    p: array-like | xarray.DataArray | FieldList | Field
        Pressure on the moist adiabat (Pa)
    ept_method: str, optional
        Specifies the computation method that was used to compute ``ept``. The possible
        values are: "ifs", "bolton35", "bolton39".
        (See :func:`ept_from_dewpoint` for details.)
    t_method: str, optional
        Specifies the iteration method along the moist adiabat to find the temperature
        for the given ``p`` pressure. The possible values are as follows:

        * "bisect": a bisection method is used as defined in [Stipanuk1973]_.
          The temperature is searched within the 50-420 K range and nan is returned
          where the solution lies outside this range.
        * "newton": Newtons's method is used as defined by Eq (2.6) in [DaviesJones2008]_.
          For extremely hot and humid conditions (``ept`` > 800 K) depending on
          ``ept_method`` the computation might not be carried out
          and nan will be returned.


    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Temperature on the moist adiabat (K). For values where the computation cannot
        be carried out nan is returned.

        At very low temperatures (e.g. the upper part of the moist adiabats on
        thermodynamic diagrams) the saturation vapour pressure formula is extrapolated
        far below its range of validity and becomes negligible (e.g. ~4e-23 Pa at 76 K).
        The moist adiabat is then numerically the same as the dry adiabat. This is adequate
        for drawing diagram lines but is not physically meaningful.


    Implementations
    ------------------------
    :func:`temperature_on_moist_adiabat` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.temperature_on_moist_adiabat` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.temperature_on_moist_adiabat`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.temperature_on_moist_adiabat`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(temperature_on_moist_adiabat, array=True)
    return dispatched(ept, p, ept_method=ept_method, t_method=t_method)


@overload
def wet_bulb_temperature_from_dewpoint(
    t: "ArrayLike",
    td: "ArrayLike",
    p: "ArrayLike",
    ept_method: str = "ifs",
    t_method: str = "bisect",
) -> "ArrayLike": ...


@overload
def wet_bulb_temperature_from_dewpoint(
    t: "xarray.DataArray",
    td: "xarray.DataArray",
    p: "xarray.DataArray",
    ept_method: str = "ifs",
    t_method: str = "bisect",
) -> "xarray.DataArray": ...


@overload
def wet_bulb_temperature_from_dewpoint(
    t: "FieldList",
    td: "FieldList",
    p: "FieldList",
    ept_method: str = "ifs",
    t_method: str = "bisect",
) -> "FieldList": ...


@overload
def wet_bulb_temperature_from_dewpoint(
    t: "Field",
    td: "Field",
    p: "Field",
    ept_method: str = "ifs",
    t_method: str = "bisect",
) -> "Field": ...


def wet_bulb_temperature_from_dewpoint(
    t: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    td: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    p: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    ept_method: str = "ifs",
    t_method: str = "bisect",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the pseudo adiabatic wet bulb temperature from dewpoint.

    Parameters
    ----------
    t: array-like | xarray.DataArray | FieldList | Field
        Temperature (K)
    td: array-like | xarray.DataArray | FieldList | Field
        Dewpoint (K)
    p: array-like | xarray.DataArray | FieldList | Field
        Pressure (Pa)
    ept_method: str, optional
        Specifies the computation method for the equivalent potential temperature.
        The possible values are: "ifs", "bolton35", "bolton39".
        (See :func:`ept_from_dewpoint` for details.)
    t_method: str, optional
        Specifies the method to find the temperature along the moist adiabat defined
        by the equivalent potential temperature. The possible values are as follows:

        * "bisect": :func:`temperature_on_moist_adiabat` with ``t_method`` = "bisect" is used
        * "newton": :func:`temperature_on_moist_adiabat` with ``t_method`` = "newton" is used

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Wet bulb temperature (K)


    The computation is based on Normand's rule [Wallace2006]_ (Chapter 3.5.6):

    * first the equivalent potential temperature is computed with the given
      ``ept_method`` (using :func:`ept_from_dewpoint`). This defines the moist adiabat.
    * then the wet bulb potential temperature is determined as the temperature at
      pressure ``p`` on the moist adiabat with the given ``t_method``.


    Implementations
    ------------------------
    :func:`wet_bulb_temperature_from_dewpoint` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.wet_bulb_temperature_from_dewpoint` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.wet_bulb_temperature_from_dewpoint`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.wet_bulb_temperature_from_dewpoint`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(wet_bulb_temperature_from_dewpoint, array=True)
    return dispatched(t, td, p, ept_method=ept_method, t_method=t_method)


@overload
def wet_bulb_temperature_from_specific_humidity(
    t: "ArrayLike",
    q: "ArrayLike",
    p: "ArrayLike",
    ept_method: str = "ifs",
    t_method: str = "bisect",
) -> "ArrayLike": ...


@overload
def wet_bulb_temperature_from_specific_humidity(
    t: "xarray.DataArray",
    q: "xarray.DataArray",
    p: "xarray.DataArray",
    ept_method: str = "ifs",
    t_method: str = "bisect",
) -> "xarray.DataArray": ...


@overload
def wet_bulb_temperature_from_specific_humidity(
    t: "FieldList",
    q: "FieldList",
    p: "FieldList",
    ept_method: str = "ifs",
    t_method: str = "bisect",
) -> "FieldList": ...


@overload
def wet_bulb_temperature_from_specific_humidity(
    t: "Field",
    q: "Field",
    p: "Field",
    ept_method: str = "ifs",
    t_method: str = "bisect",
) -> "Field": ...


def wet_bulb_temperature_from_specific_humidity(
    t: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    q: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    p: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    ept_method: str = "ifs",
    t_method: str = "bisect",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the pseudo adiabatic wet bulb temperature from specific humidity.

    Parameters
    ----------
    t: array-like | xarray.DataArray | FieldList | Field
        Temperature (K)
    q: array-like | xarray.DataArray | FieldList | Field
        Specific humidity (kg/kg)
    p: array-like | xarray.DataArray | FieldList | Field
        Pressure (Pa)
    ept_method: str, optional
        Specifies the computation method for the equivalent potential temperature.
        The possible values are: "ifs", "bolton35", "bolton39".
        (See :func:`ept_from_dewpoint` for details.)
    t_method: str, optional
        Specifies the method to find the temperature along the moist adiabat
        defined by the equivalent potential temperature. The possible values are
        as follows:

        * "bisect": :func:`temperature_on_moist_adiabat` with ``t_method`` = "bisect" is used
        * "newton": :func:`temperature_on_moist_adiabat` with ``t_method`` = "newton" is used

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Wet bulb temperature (K)


    The computation is based on Normand's rule [Wallace2006]_ (Chapter 3.5.6):

    * first the equivalent potential temperature is computed with the given
      ``ept_method`` (using :func:`ept_from_dewpoint`). This defines the moist adiabat.
    * then the wet bulb potential temperature is determined as the temperature at
      pressure ``p`` on the moist adiabat with the given ``t_method``.


    Implementations
    ------------------------
    :func:`wet_bulb_temperature_from_specific_humidity` calls one of the
    following implementations depending on the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.wet_bulb_temperature_from_specific_humidity` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.wet_bulb_temperature_from_specific_humidity`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.wet_bulb_temperature_from_specific_humidity`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(wet_bulb_temperature_from_specific_humidity, array=True)
    return dispatched(t, q, p, ept_method=ept_method, t_method=t_method)


@overload
def wet_bulb_potential_temperature_from_dewpoint(
    t: "ArrayLike",
    td: "ArrayLike",
    p: "ArrayLike",
    ept_method: str = "ifs",
    t_method: str = "direct",
) -> "ArrayLike": ...


@overload
def wet_bulb_potential_temperature_from_dewpoint(
    t: "xarray.DataArray",
    td: "xarray.DataArray",
    p: "xarray.DataArray",
    ept_method: str = "ifs",
    t_method: str = "direct",
) -> "xarray.DataArray": ...


@overload
def wet_bulb_potential_temperature_from_dewpoint(
    t: "FieldList",
    td: "FieldList",
    p: "FieldList",
    ept_method: str = "ifs",
    t_method: str = "direct",
) -> "FieldList": ...


@overload
def wet_bulb_potential_temperature_from_dewpoint(
    t: "Field",
    td: "Field",
    p: "Field",
    ept_method: str = "ifs",
    t_method: str = "direct",
) -> "Field": ...


def wet_bulb_potential_temperature_from_dewpoint(
    t: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    td: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    p: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    ept_method: str = "ifs",
    t_method: str = "direct",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the pseudo adiabatic wet bulb potential temperature from dewpoint.

    Parameters
    ----------
    t: array-like | xarray.DataArray | FieldList | Field
        Temperature (K)
    td: array-like | xarray.DataArray | FieldList | Field
        Dewpoint (K)
    p: array-like | xarray.DataArray | FieldList | Field
        Pressure (Pa)
    ept_method: str, optional
        Specifies the computation method for the equivalent potential temperature.
        The possible values are: "ifs", "bolton35", "bolton39".
        (See :func:`ept_from_dewpoint` for details.)
    t_method: str, optional
        Specifies the method to find the temperature along the moist adiabat defined
        by the equivalent potential temperature. The possible values are as follows:

        * "direct": the rational formula defined by Eq (3.8) in [DaviesJones2008]_ is used. For ``ept_method`` = "ifs"
          the coefficients of the formula were refitted to the IFS equivalent potential temperature.
        * "bisect": :func:`temperature_on_moist_adiabat` with ``t_method`` = "bisect" is used
        * "newton": :func:`temperature_on_moist_adiabat` with ``t_method`` = "newton" is used

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Wet bulb potential temperature (K)


    The computation is based on Normand's rule [Wallace2006]_ (Chapter 3.5.6):

    * first the equivalent potential temperature is computed with the given
      ``ept_method`` (using :func:`ept_from_dewpoint`). This defines the moist adiabat.
    * then the wet bulb potential temperature is determined as the temperature at
      pressure :math:`10^{5}` Pa on the moist adiabat with the given ``t_method``.


    Implementations
    ------------------------
    :func:`wet_bulb_potential_temperature_from_dewpoint` calls one of the
    following implementations depending on the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.wet_bulb_potential_temperature_from_dewpoint` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.wet_bulb_potential_temperature_from_dewpoint`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.wet_bulb_potential_temperature_from_dewpoint`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(wet_bulb_potential_temperature_from_dewpoint, array=True)
    return dispatched(t, td, p, ept_method=ept_method, t_method=t_method)


@overload
def wet_bulb_potential_temperature_from_specific_humidity(
    t: "ArrayLike",
    q: "ArrayLike",
    p: "ArrayLike",
    ept_method: str = "ifs",
    t_method: str = "direct",
) -> "ArrayLike": ...


@overload
def wet_bulb_potential_temperature_from_specific_humidity(
    t: "xarray.DataArray",
    q: "xarray.DataArray",
    p: "xarray.DataArray",
    ept_method: str = "ifs",
    t_method: str = "direct",
) -> "xarray.DataArray": ...


@overload
def wet_bulb_potential_temperature_from_specific_humidity(
    t: "FieldList",
    q: "FieldList",
    p: "FieldList",
    ept_method: str = "ifs",
    t_method: str = "direct",
) -> "FieldList": ...


@overload
def wet_bulb_potential_temperature_from_specific_humidity(
    t: "Field",
    q: "Field",
    p: "Field",
    ept_method: str = "ifs",
    t_method: str = "direct",
) -> "Field": ...


def wet_bulb_potential_temperature_from_specific_humidity(
    t: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    q: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    p: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
    ept_method: str = "ifs",
    t_method: str = "direct",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the pseudo adiabatic wet bulb potential temperature from specific humidity.

    Parameters
    ----------
    t: array-like | xarray.DataArray | FieldList | Field
        Temperature (K)
    q: array-like | xarray.DataArray | FieldList | Field
        Specific humidity (kg/kg)
    p: array-like | xarray.DataArray | FieldList | Field
        Pressure (Pa)
    ept_method: str, optional
        Specifies the computation method for the equivalent potential temperature.
        The possible values are: "ifs", "bolton35", "bolton39".
        (See :func:`ept_from_dewpoint` for details.)
    t_method: str, optional
        Specifies the method to find the temperature along the moist adiabat
        defined by the equivalent potential temperature. The possible values are as follows:

        * "direct": the rational formula defined by Eq (3.8) in [DaviesJones2008]_ is used. For ``ept_method`` = "ifs"
          the coefficients of the formula were refitted to the IFS equivalent potential temperature.
        * "bisect": :func:`temperature_on_moist_adiabat` with ``t_method`` = "bisect" is used
        * "newton": :func:`temperature_on_moist_adiabat` with ``t_method`` = "newton" is used

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Wet bulb potential temperature (K)


    The computations are the same as in
    :func:`wet_bulb_potential_temperature_from_dewpoint`
    (the dewpoint is computed from q with :func:`dewpoint_from_specific_humidity`).


    Implementations
    ------------------------
    :func:`wet_bulb_potential_temperature_from_specific_humidity` calls one of
    the following implementations depending on the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.wet_bulb_potential_temperature_from_specific_humidity` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.wet_bulb_potential_temperature_from_specific_humidity`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.wet_bulb_potential_temperature_from_specific_humidity`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(wet_bulb_potential_temperature_from_specific_humidity, array=True)
    return dispatched(t, q, p, ept_method=ept_method, t_method=t_method)


@overload
def specific_gas_constant(q: "ArrayLike") -> "ArrayLike": ...


@overload
def specific_gas_constant(q: "xarray.DataArray") -> "xarray.DataArray": ...


@overload
def specific_gas_constant(q: "FieldList") -> "FieldList": ...


@overload
def specific_gas_constant(q: "Field") -> "Field": ...


def specific_gas_constant(
    q: "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field",
) -> "ArrayLike" | "xarray.DataArray" | "FieldList" | "Field":
    r"""Compute the specific gas constant of moist air.

    Specific content of cloud particles and hydrometeors are neglected.

    Parameters
    ----------
    q: array-like | xarray.DataArray | FieldList | Field
        Specific humidity (kg/kg)

    Returns
    -------
    array-like | xarray.DataArray | FieldList | Field
        Specific gas constant of moist air (J kg-1 K-1)


    The computation is based on the following formula:

    .. math::

        R = R_{d} + (R_{v} - R_{d}) q

    where:

        * :math:`R_{d}` is the gas constant for dry air (see :data:`earthkit.meteo.constants.Rd`)
        * :math:`R_{v}` is the gas constant for water vapour (see :data:`earthkit.meteo.constants.Rv`)


    Implementations
    ------------------------
    :func:`specific_gas_constant` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.specific_gas_constant` for array-like
    - :py:meth:`earthkit.meteo.thermo.xarray.specific_gas_constant`
      for xarray.DataArray
    - :py:meth:`earthkit.meteo.thermo.fieldlist.specific_gas_constant`
      for FieldList | Field

    The function returns an object of the same type as the input arguments.
    """
    dispatched = dispatch(specific_gas_constant, array=True)
    return dispatched(q)


def surface_cape_cin(
    p: np.ndarray,
    t: np.ndarray,
    q: np.ndarray,
    zh: np.ndarray,
    p_sfc: np.ndarray,
    t_sfc: np.ndarray,
    q_sfc: np.ndarray,
    zh_sfc: np.ndarray,
    *,
    extra_outputs: list | None = None,
    vertical_axis: int = 0,
    ept_method: str = "bolton43",
    lcl_method: str = "davies",
    allow_nans: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Compute CAPE and CIN for a parcel lifted from the surface.

    The parcel properties are taken directly from ``p_sfc``/``t_sfc``/``q_sfc``.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    p: array-like
        Pressure (Pa) on pressure levels. The vertical axis must be the first axis
        (axis=0) unless ``vertical_axis`` is set.
    t: array-like
        Temperature (K) on pressure levels, same shape as ``p``.
    q: array-like
        Specific humidity (kg/kg) on pressure levels, same shape as ``p``.
    zh: array-like
        Geopotential height (m) on pressure levels, same shape as ``p``.
    p_sfc: array-like
        Surface pressure (Pa), shape equal to the horizontal dimensions of ``p``.
        The surface is included as an additional level in the computation.
    t_sfc: array-like
        Surface temperature (K), same horizontal shape as ``p_sfc``.
    q_sfc: array-like
        Surface specific humidity (kg/kg), same horizontal shape as ``p_sfc``.
    zh_sfc: array-like
        Surface geopotential height (m), same horizontal shape as ``p_sfc``.
        Used as the height reference: all profile heights are expressed relative
        to ``zh_sfc`` internally.
    extra_outputs: list of str, optional
        Optional diagnostics to compute and return as a third element. Allowed
        keys: ``"lcl"``, ``"lfc"``, ``"el"``, ``"parcel"``, ``"parcel_path"``.
        When ``None`` or empty the function returns only ``(cape, cin)``.
    vertical_axis: int, optional
        Axis of the input arrays that corresponds to the vertical dimension.
        Defaults to ``0``. ``-1`` may also be used to indicate the last axis.
        Surface arrays (``p_sfc``, ``t_sfc``, ``q_sfc``, ``zh_sfc``) have no
        vertical axis and are not affected by this parameter.
    ept_method: str, optional
        Method used to compute equivalent potential temperature. Passed to
        :func:`earthkit.meteo.thermo.array.ept_from_specific_humidity`.
        Defaults to ``"bolton43"``.
    lcl_method: str, optional
        Method used to compute the Lifted Condensation Level. Passed to
        :func:`earthkit.meteo.thermo.array.lcl`. Defaults to ``"davies"``.
    allow_nans: bool, optional
        If ``True``, allows NaNs in the input arrays, and ignores levels where
        NaNs are present in the input arrays for the computation.
        If ``False``, any NaNs in the input arrays will lead to a NaN result
        in the output at the corresponding locations. Defaults to ``True``.

    Returns
    -------
    cape: array-like
        CAPE (J/kg), shape equal to the horizontal dimensions of the input arrays.
    cin: array-like
        CIN (J/kg), shape equal to the horizontal dimensions of the input arrays.
    extras: dict, optional
        Only present when ``extra_outputs`` is non-empty.


    Implementations
    ------------------------
    :func:`surface_cape_cin` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.surface_cape_cin` for array-like

    Examples
    --------
    :ref:`/tutorials/thermo/cape_cin_fields_array.ipynb`
    """
    dispatched = dispatch(surface_cape_cin, fieldlist=False, array=True, xarray=False)
    return dispatched(
        p,
        t,
        q,
        zh,
        p_sfc,
        t_sfc,
        q_sfc,
        zh_sfc,
        extra_outputs=extra_outputs,
        vertical_axis=vertical_axis,
        ept_method=ept_method,
        lcl_method=lcl_method,
        allow_nans=allow_nans,
    )


def mixed_layer_cape_cin(
    p: np.ndarray,
    t: np.ndarray,
    q: np.ndarray,
    zh: np.ndarray,
    p_sfc: np.ndarray,
    t_sfc: np.ndarray,
    q_sfc: np.ndarray,
    zh_sfc: np.ndarray,
    *,
    layer_depth: float = 5000.0,
    extra_outputs: list | None = None,
    vertical_axis: int = 0,
    ept_method: str = "bolton43",
    lcl_method: str = "davies",
    allow_nans: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Compute CAPE and CIN for a parcel averaged over a mixed surface layer.

    The parcel temperature and specific humidity are pressure-weighted averages over
    the bottom ``layer_depth`` (Pa) of the column. The parcel is launched from
    the surface pressure.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    p: array-like
        Pressure (Pa) on pressure levels. The vertical axis must be the first axis
        (axis=0) unless ``vertical_axis`` is set.
    t: array-like
        Temperature (K) on pressure levels, same shape as ``p``.
    q: array-like
        Specific humidity (kg/kg) on pressure levels, same shape as ``p``.
    zh: array-like
        Geopotential height (m) on pressure levels, same shape as ``p``.
    p_sfc: array-like
        Surface pressure (Pa), shape equal to the horizontal dimensions of ``p``.
        The surface is included as an additional level in the computation.
    t_sfc: array-like
        Surface temperature (K), same horizontal shape as ``p_sfc``.
    q_sfc: array-like
        Surface specific humidity (kg/kg), same horizontal shape as ``p_sfc``.
    zh_sfc: array-like
        Surface geopotential height (m), same horizontal shape as ``p_sfc``.
        Used as the height reference: all profile heights are expressed relative
        to ``zh_sfc`` internally.
    layer_depth: float, optional
        Depth (Pa) of the layer over which the parcel is averaged. Defaults to
        ``5000`` Pa.
    extra_outputs: list of str, optional
        Optional diagnostics to compute and return as a third element. Allowed
        keys: ``"lcl"``, ``"lfc"``, ``"el"``, ``"parcel"``, ``"parcel_path"``.
        When ``None`` or empty the function returns only ``(cape, cin)``.
    vertical_axis: int, optional
        Axis of the input arrays that corresponds to the vertical dimension.
        Defaults to ``0``. ``-1`` may also be used to indicate the last axis.
        Surface arrays (``p_sfc``, ``t_sfc``, ``q_sfc``, ``zh_sfc``) have no
        vertical axis and are not affected by this parameter.
    ept_method: str, optional
        Method used to compute equivalent potential temperature. Passed to
        :func:`earthkit.meteo.thermo.array.ept_from_specific_humidity`.
        Defaults to ``"bolton43"``.
    lcl_method: str, optional
        Method used to compute the Lifted Condensation Level. Passed to
        :func:`earthkit.meteo.thermo.array.lcl`. Defaults to ``"davies"``.
    allow_nans: bool, optional
        If ``True``, allows NaNs in the input arrays, and ignores levels where
        NaNs are present in the input arrays for the computation.
        If ``False``, any NaNs in the input arrays will lead to a NaN result
        in the output at the corresponding locations. Defaults to ``True``.

    Returns
    -------
    cape: array-like
        CAPE (J/kg), shape equal to the horizontal dimensions of the input arrays.
    cin: array-like
        CIN (J/kg), shape equal to the horizontal dimensions of the input arrays.
    extras: dict, optional
        Only present when ``extra_outputs`` is non-empty.


    Implementations
    ------------------------
    :func:`mixed_layer_cape_cin` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.mixed_layer_cape_cin` for array-like

    Examples
    --------
    :ref:`/tutorials/thermo/cape_cin_fields_array.ipynb`
    """
    dispatched = dispatch(mixed_layer_cape_cin, fieldlist=False, array=True, xarray=False)
    return dispatched(
        p,
        t,
        q,
        zh,
        p_sfc,
        t_sfc,
        q_sfc,
        zh_sfc,
        layer_depth=layer_depth,
        extra_outputs=extra_outputs,
        vertical_axis=vertical_axis,
        ept_method=ept_method,
        lcl_method=lcl_method,
        allow_nans=allow_nans,
    )


def most_unstable_cape_cin(
    p: np.ndarray,
    t: np.ndarray,
    q: np.ndarray,
    zh: np.ndarray,
    p_sfc: np.ndarray,
    t_sfc: np.ndarray,
    q_sfc: np.ndarray,
    zh_sfc: np.ndarray,
    *,
    exclude_surface_layer: bool = False,
    max_search_height: float = 3000.0,
    extra_outputs: list | None = None,
    vertical_axis: int = 0,
    ept_method: str = "bolton43",
    lcl_method: str = "davies",
    allow_nans: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    r"""Compute CAPE and CIN for the most-unstable parcel.

    The parcel is selected as the level (within ``[0, max_search_height]`` m
    above the surface) that maximises equivalent potential temperature. When
    ``exclude_surface_layer`` is set, the surface parcel is excluded
    from the candidate set.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    p: array-like
        Pressure (Pa) on pressure levels. The vertical axis must be the first axis
        (axis=0) unless ``vertical_axis`` is set.
    t: array-like
        Temperature (K) on pressure levels, same shape as ``p``.
    q: array-like
        Specific humidity (kg/kg) on pressure levels, same shape as ``p``.
    zh: array-like
        Geopotential height (m) on pressure levels, same shape as ``p``.
    p_sfc: array-like
        Surface pressure (Pa), shape equal to the horizontal dimensions of ``p``.
        The surface is included as an additional level in the computation.
    t_sfc: array-like
        Surface temperature (K), same horizontal shape as ``p_sfc``.
    q_sfc: array-like
        Surface specific humidity (kg/kg), same horizontal shape as ``p_sfc``.
    zh_sfc: array-like
        Surface geopotential height (m), same horizontal shape as ``p_sfc``.
        Used as the height reference: all profile heights are expressed relative
        to ``zh_sfc`` internally.
    exclude_surface_layer: bool, optional
        If ``True``, the surface parcel (i.e. the level at
        ``zh_agl == 0``) is excluded from the candidate set, so the selected
        parcel always lies above the surface. Defaults to ``False``.
    max_search_height: float, optional
        Upper bound (m above the surface) of the search range for the most
        unstable parcel. Defaults to ``3000`` m.
    extra_outputs: list of str, optional
        Optional diagnostics to compute and return as a third element. Allowed
        keys: ``"lcl"``, ``"lfc"``, ``"el"``, ``"parcel"``, ``"parcel_path"``.
        When ``None`` or empty the function returns only ``(cape, cin)``.
    vertical_axis: int, optional
        Axis of the input arrays that corresponds to the vertical dimension.
        Defaults to ``0``. ``-1`` may also be used to indicate the last axis.
        Surface arrays (``p_sfc``, ``t_sfc``, ``q_sfc``, ``zh_sfc``) have no
        vertical axis and are not affected by this parameter.
    ept_method: str, optional
        Method used to compute equivalent potential temperature. Passed to
        :func:`earthkit.meteo.thermo.array.ept_from_specific_humidity`.
        Defaults to ``"bolton43"``.
    lcl_method: str, optional
        Method used to compute the Lifted Condensation Level. Passed to
        :func:`earthkit.meteo.thermo.array.lcl`. Defaults to ``"davies"``.
    allow_nans: bool, optional
        If ``True``, allows NaNs in the input arrays, and ignores levels where
        NaNs are present in the input arrays for the computation.
        If ``False``, any NaNs in the input arrays will lead to a NaN result
        in the output at the corresponding locations. Defaults to ``True``.

    Returns
    -------
    cape: array-like
        CAPE (J/kg), shape equal to the horizontal dimensions of the input arrays.
    cin: array-like
        CIN (J/kg), shape equal to the horizontal dimensions of the input arrays.
    extras: dict, optional
        Only present when ``extra_outputs`` is non-empty.


    Implementations
    ------------------------
    :func:`most_unstable_cape_cin` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.array.most_unstable_cape_cin` for array-like

    Examples
    --------
    :ref:`/tutorials/thermo/cape_cin_fields_array.ipynb`
    """
    dispatched = dispatch(most_unstable_cape_cin, fieldlist=False, array=True, xarray=False)
    return dispatched(
        p,
        t,
        q,
        zh,
        p_sfc,
        t_sfc,
        q_sfc,
        zh_sfc,
        exclude_surface_layer=exclude_surface_layer,
        max_search_height=max_search_height,
        extra_outputs=extra_outputs,
        vertical_axis=vertical_axis,
        ept_method=ept_method,
        lcl_method=lcl_method,
        allow_nans=allow_nans,
    )


def freezing_level(
    t: "xarray.DataArray",
    z: "xarray.DataArray",
    t_sfc: "xarray.DataArray" | float | None = None,
    z_sfc: "xarray.DataArray" | float | None = None,
    threshold: float = constants.T_C2K,
    lapse_rate: "xarray.DataArray" | float | None = None,
    min_height: float | None = None,
    vertical_dim: str = "z",
) -> "xarray.DataArray":
    r"""Compute the freezing level: the height where the temperature falls below 0 °C.

    The freezing level is the uppermost height where the temperature profile
    crosses ``threshold`` from above (warmer below, colder above), linearly
    interpolated in height. With several warm layers in a column, the top of the
    highest one is returned.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    t: xarray.DataArray
        Temperature on the vertical levels (K).
    z: xarray.DataArray
        Height of the vertical levels (m), e.g. geometric height above sea level.
        The levels can be ordered bottom-up or top-down.
    t_sfc: xarray.DataArray or float, optional
        Temperature at the surface, e.g. the 2 m temperature (K). Must be given
        together with ``z_sfc``.
    z_sfc: xarray.DataArray or float, optional
        Height of the surface (m), in the same reference as ``z``, e.g. the orography.
        ``t_sfc`` is taken as the value at this height, and the levels not above it
        (or with a missing height) are treated as below the surface. Must be given
        together with ``t_sfc``.
    threshold: float, optional
        Temperature defining the freezing level (K). Defaults to 0 °C (273.15 K).
    lapse_rate: xarray.DataArray or float, optional
        Rate at which the temperature decreases with height (K m-1), e.g. 0.0065.
        When given, columns without a crossing are extrapolated from the surface:
        :math:`z_{sfc} - (threshold - t_{sfc}) / lapse\_rate`. This lies below
        ``z_sfc`` when the column is colder than ``threshold`` everywhere. When not
        given, these columns are NaN. Requires ``t_sfc`` and ``z_sfc``. An array
        gives one rate per column; columns where it is not positive or missing are
        not extrapolated.
    min_height: float, optional
        Lower bound of the result (m). When not given, the result is not bounded.
    vertical_dim: str, optional
        Name of the vertical dimension (default: "z").

    Returns
    -------
    xarray.DataArray
        Height of the freezing level (m), in the same reference as ``z``, with the
        vertical dimension removed. NaN where there is no crossing and no
        extrapolation, and in columns containing missing values.


    Implementations
    ------------------------
    :func:`freezing_level` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.xarray.freezing_level` for xarray.DataArray

    The function returns an object of the same type as the ``t`` argument.
    """
    dispatched = dispatch(freezing_level, xarray=True, array=False, fieldlist=False)
    return dispatched(
        t,
        z,
        t_sfc=t_sfc,
        z_sfc=z_sfc,
        threshold=threshold,
        lapse_rate=lapse_rate,
        min_height=min_height,
        vertical_dim=vertical_dim,
    )


def snowfall_limit(
    tw: "xarray.DataArray",
    z: "xarray.DataArray",
    tw_sfc: "xarray.DataArray" | float | None = None,
    z_sfc: "xarray.DataArray" | float | None = None,
    threshold: float = constants.T_C2K + 1.3,
    lapse_rate: "xarray.DataArray" | float | None = None,
    min_height: float | None = None,
    vertical_dim: str = "z",
) -> "xarray.DataArray":
    r"""Compute the snowfall limit: the height where the wet-bulb temperature falls below 1.3 °C.

    The snowfall limit is the uppermost height where the wet-bulb temperature
    profile crosses ``threshold`` from above (warmer below, colder above), linearly
    interpolated in height. Below it, falling snow is expected to have mostly melted.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    tw: xarray.DataArray
        Wet-bulb temperature on the vertical levels (K), e.g. computed with
        :func:`wet_bulb_temperature_from_specific_humidity`.
    z: xarray.DataArray
        Height of the vertical levels (m), e.g. geometric height above sea level.
        The levels can be ordered bottom-up or top-down.
    tw_sfc: xarray.DataArray or float, optional
        Wet-bulb temperature at the surface, e.g. at 2 m (K). Must be given together
        with ``z_sfc``.
    z_sfc: xarray.DataArray or float, optional
        Height of the surface (m), in the same reference as ``z``, e.g. the orography.
        ``tw_sfc`` is taken as the value at this height, and the levels not above it
        (or with a missing height) are treated as below the surface. Must be given
        together with ``tw_sfc``.
    threshold: float, optional
        Wet-bulb temperature defining the snowfall limit (K). Defaults to 1.3 °C
        (274.45 K).
    lapse_rate: xarray.DataArray or float, optional
        Rate at which the wet-bulb temperature decreases with height (K m-1), e.g.
        0.005. When given, columns without a crossing are extrapolated from the
        surface: :math:`z_{sfc} - (threshold - tw_{sfc}) / lapse\_rate`. This lies
        below ``z_sfc`` when the column is colder than ``threshold`` everywhere. When
        not given, these columns are NaN. Requires ``tw_sfc`` and ``z_sfc``. An array
        gives one rate per column; columns where it is not positive or missing are
        not extrapolated.
    min_height: float, optional
        Lower bound of the result (m). When not given, the result is not bounded.
    vertical_dim: str, optional
        Name of the vertical dimension (default: "z").

    Returns
    -------
    xarray.DataArray
        Height of the snowfall limit (m), in the same reference as ``z``, with the
        vertical dimension removed. NaN where there is no crossing and no
        extrapolation, and in columns containing missing values.


    Implementations
    ------------------------
    :func:`snowfall_limit` calls one of the following implementations depending on
    the type of the input arguments:

    - :py:meth:`earthkit.meteo.thermo.xarray.snowfall_limit` for xarray.DataArray

    The function returns an object of the same type as the ``tw`` argument.
    """
    dispatched = dispatch(snowfall_limit, xarray=True, array=False, fieldlist=False)
    return dispatched(
        tw,
        z,
        tw_sfc=tw_sfc,
        z_sfc=z_sfc,
        threshold=threshold,
        lapse_rate=lapse_rate,
        min_height=min_height,
        vertical_dim=vertical_dim,
    )
