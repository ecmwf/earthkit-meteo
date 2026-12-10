# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

from __future__ import annotations

from typing import Any, TypeAlias

from earthkit.utils.array import array_namespace

from earthkit.meteo import constants
from earthkit.meteo.utils.convert import celsius_to_kelvin

# import numpy as np


ArrayLike: TypeAlias = Any

# def _valid_number(x):
#     return x is not None and not np.isnan(x)


def specific_humidity_from_mixing_ratio(w: ArrayLike) -> ArrayLike:
    r"""Compute the specific humidity from mixing ratio.

    Parameters
    ----------
    w : number or array-like
        Mixing ratio (kg/kg)

    Returns
    -------
    number or array-like
        Specific humidity (kg/kg)


    The result is the specific humidity in kg/kg units. The computation is based on
    the following definition [Wallace2006]_:

    .. math::

        q = \frac {w}{1+w}

    """
    return w / (1 + w)


def mixing_ratio_from_specific_humidity(q: ArrayLike) -> ArrayLike:
    r"""Compute the mixing ratio from specific humidity.

    Parameters
    ----------
    q : number or array-like
        Specific humidity (kg/kg)

    Returns
    -------
    number or array-like
        Mixing ratio (kg/kg)


    The result is the mixing ratio in kg/kg units. The computation is based on
    the following definition [Wallace2006]_:

    .. math::

        w = \frac {q}{1-q}

    """
    return q / (1 - q)


def vapour_pressure_from_specific_humidity(q: ArrayLike, p: ArrayLike) -> ArrayLike:
    r"""Compute the vapour pressure from specific humidity.

    Parameters
    ----------
    q: number or array-like
        Specific humidity (kg/kg)
    p: number or array-like
        Pressure (Pa)

    Returns
    -------
    number or array-like
        Vapour pressure (Pa)


    The computation is based on the following formula [Wallace2006]_:

    .. math::

        e = \frac{pq}{\epsilon (1 + q(\frac{1}{\epsilon} -1 ))}

    with :math:`\epsilon =  R_{d}/R_{v}` (see :data:`earthkit.meteo.constants.epsilon`).

    """
    c = constants.epsilon * (1.0 / constants.epsilon - 1.0)
    return (p * q) / (constants.epsilon + c * q)


def vapour_pressure_from_mixing_ratio(w: ArrayLike, p: ArrayLike) -> ArrayLike:
    r"""Compute the vapour pressure from mixing ratio.

    Parameters
    ----------
    w: number or array-like
        Mixing ratio (kg/kg)
    p: number or array-like
        Pressure (Pa)

    Returns
    -------
    number or array-like
        Vapour pressure (Pa)


    The computation is based on the following formula:

    .. math::

        e = \frac{pw}{\epsilon + w}

    with :math:`\epsilon =  R_{d}/R_{v}` (see :data:`earthkit.meteo.constants.epsilon`).

    """
    return (p * w) / (constants.epsilon + w)


def specific_humidity_from_vapour_pressure(e: ArrayLike, p: ArrayLike, eps: float = 1e-4) -> ArrayLike:
    r"""Compute the specific humidity from vapour pressure.

    Parameters
    ----------
    e: number or array-like
        Vapour pressure (Pa)
    p: number or array-like
        Pressure (Pa)
    eps: number
        Where p - e < ``eps`` nan is returned.

    Returns
    -------
    number or array-like
        Specific humidity (kg/kg)


    The computation is based on the following formula:

    .. math::

       q = \frac{\epsilon e}{p + e(\epsilon-1)}

    with :math:`\epsilon = R_{d}/R_{v}` (see :data:`earthkit.meteo.constants.epsilon`).

    """
    if eps <= 0:
        raise ValueError(f"specific_humidity_from_vapour_pressure(): eps={eps} must be > 0")

    xp = array_namespace(e, p)
    v = xp.asarray(p + (constants.epsilon - 1) * e)
    v[xp.asarray(p - e) < eps] = xp.nan
    x = constants.epsilon * e / v
    return x


def mixing_ratio_from_vapour_pressure(e: ArrayLike, p: ArrayLike, eps: float = 1e-4) -> ArrayLike:
    r"""Compute the mixing ratio from vapour pressure.

    Parameters
    ----------
    e: number or array-like
        Vapour pressure (Pa)
    p: number or array-like
        Pressure (Pa)
    eps: number
        Where p - e < ``eps`` nan is returned.

    Returns
    -------
    number or array-like
        Mixing ratio (kg/kg).


    The computation is based on the following formula:

    .. math::

       w = \frac{\epsilon e}{p - e}

    with :math:`\epsilon = R_{d}/R_{v}` (see :data:`earthkit.meteo.constants.epsilon`).

    """
    if eps <= 0:
        raise ValueError(f"mixing_ratio_from_vapour_pressure(): eps={eps} must be > 0")

    xp = array_namespace(e, p)
    e = xp.asarray(e, dtype=float)
    p = xp.asarray(p, dtype=float)

    denom = p - e
    return xp.where(denom >= eps, constants.epsilon * e / denom, xp.nan)


def saturation_vapour_pressure(t: ArrayLike, phase: str = "mixed", method: str = "ifs") -> ArrayLike:
    r"""Compute the saturation vapour pressure from temperature with respect to a phase.

    Parameters
    ----------
    t: array-like
        Temperature (K)
    phase: str, optional
        Define the phase with respect to the saturation vapour pressure is computed.
        It is either “water”, “ice” or “mixed”.
    method: str, optional
        The computation method: "ifs" or "huang".

    Returns
    -------
    array-like
        Saturation vapour pressure (Pa)


    The actual computation is based on the ``method``:

    * "ifs": the algorithm taken from the IFS model [IFS-CY47R3-PhysicalProcesses]_ (see Chapter 12)
      is used. It uses the following formula when ``phase`` is "water" or "ice":

        .. math::

            e_{sat} = a_{1} exp \left(a_{3}\frac{t-273.16}{t-a_{4}}\right)

      where the parameters are set as follows:

      * ``phase`` = "water": :math:`a_{1}` =611.21 Pa, :math:`a_{3}` =17.502 and :math:`a_{4}` =32.19 K
      * ``phase`` = "ice": :math:`a_{1}` =611.21 Pa, :math:`a_{3}` =22.587 and :math:`a_{4}` =-0.7 K

    * "huang": the formulas by [Huang2018]_ are used when ``phase`` is "water" or "ice":

        .. math::

            e_{wsat} = \frac{exp \left(34.494 - \frac{4924.99}{t_{c} + 237.1}\right)}{(t_{c} + 105)^{1.57}}

            e_{isat} = \frac{exp \left(43.494 - \frac{6545.8}{t_{c} + 278}\right)}{(t_{c} + 868)^{2}}

      where :math:`t_{c} = t - 273.15` is the temperature in °C. These formulas were fitted to
      the IAPWS reference data between 0 °C and 100 °C for water and between -100 °C and 0 °C
      for ice.

    When ``phase`` is "mixed" the formula is based on the value of ``t`` (for both methods):

    * if :math:`t <= t_{i}`: the formula for ``phase`` = "ice" is used (:math:`t_{i} = 250.16 K`)
    * if :math:`t >= t_{0}`: the formula for ``phase`` = "water" is used (:math:`t_{0} = 273.16 K`)
    * for the range :math:`t_{i} < t < t_{0}` an interpolation is used between the "ice" and "water" phases:

    .. math::

        \alpha(t) e_{wsat}(t) + (1 - \alpha(t)) e_{isat}(t)

    with :math:`\alpha(t) = (\frac{t-t_{i}}{t_{0}-t_{i}})^2`.

    """
    from .es_comp import compute_es

    return compute_es(t, phase, method)


def saturation_mixing_ratio(t: ArrayLike, p: ArrayLike, phase: str = "mixed", method: str = "ifs") -> ArrayLike:
    r"""Compute the saturation mixing ratio from temperature with respect to a phase.

    Parameters
    ----------
    t: array-like
        Temperature (K)
    p: array-like
        Pressure (Pa)
    phase: str
        Define the phase with respect to the :func:`saturation_vapour_pressure` is computed.
        It is either “water”, “ice” or “mixed”.
    method: str, optional
        The computation method of :func:`saturation_vapour_pressure`: "ifs" or "huang".

    Returns
    -------
    array-like
        Saturation mixing ratio (kg/kg)


    Equivalent to the following code:

    .. code-block:: python

        e = saturation_vapour_pressure(t, phase=phase, method=method)
        return mixing_ratio_from_vapour_pressure(e, p)

    """
    e = saturation_vapour_pressure(t, phase=phase, method=method)
    return mixing_ratio_from_vapour_pressure(e, p)


def saturation_specific_humidity(t: ArrayLike, p: ArrayLike, phase: str = "mixed", method: str = "ifs") -> ArrayLike:
    r"""Compute the saturation specific humidity from temperature with respect to a phase.

    Parameters
    ----------
    t: array-like
        Temperature (K)
    p: array-like
        Pressure (Pa)
    phase: str, optional
        Define the phase with respect to the :func:`saturation_vapour_pressure` is computed.
        It is either “water”, “ice” or “mixed”.
    method: str, optional
        The computation method of :func:`saturation_vapour_pressure`: "ifs" or "huang".

    Returns
    -------
    array-like
        Saturation specific humidity (kg/kg)


    Equivalent to the following code:

    .. code-block:: python

        e = saturation_vapour_pressure(t, phase=phase, method=method)
        return specific_humidity_from_vapour_pressure(e, p)

    """
    e = saturation_vapour_pressure(t, phase=phase, method=method)
    return specific_humidity_from_vapour_pressure(e, p)


def saturation_vapour_pressure_slope(t: ArrayLike, phase: str = "mixed", method: str = "ifs") -> ArrayLike:
    r"""Compute the slope of saturation vapour pressure with respect to temperature.

    Parameters
    ----------
    t: array-like
        Temperature (K)
    phase: str, optional
        Define the phase with respect to the computation will be performed.
        It is either “water”, “ice” or “mixed”. See :func:`saturation_vapour_pressure`
        for details.
    method: str, optional
        The computation method: "ifs" or "huang". See :func:`saturation_vapour_pressure`
        for details.

    Returns
    -------
    array-like
        Slope of saturation vapour pressure (Pa/K)

    """
    from .es_comp import compute_slope

    return compute_slope(t, phase, method)


def saturation_mixing_ratio_slope(
    t: ArrayLike,
    p: ArrayLike,
    es: ArrayLike | None = None,
    es_slope: ArrayLike | None = None,
    phase: str = "mixed",
    eps: float = 1e-4,
    method: str = "ifs",
) -> ArrayLike:
    r"""Compute the slope of saturation mixing ratio with respect to temperature.

    Parameters
    ----------
    t: array-like
        Temperature (K)
    p: array-like
        Pressure (Pa)
    es: array-like|None, optional
        :func:`saturation_vapour_pressure` pre-computed for the given ``phase`` and ``method`` (Pa).
        When specified, it is used in the computation instead of being computed from
        ``t``, ``phase`` and ``method`` using :func:`saturation_vapour_pressure`.
    es_slope: array-like|None, optional
        :func:`saturation_vapour_pressure_slope` pre-computed for the given ``phase`` and ``method`` (Pa/K).
        When specified, it is used in the computation instead of being computed from
        ``t``, ``phase`` and ``method`` using :func:`saturation_vapour_pressure_slope`.
    phase: str, optional
        Define the phase with respect to the computation will be performed.
        It is either “water”, “ice” or “mixed”. See :func:`saturation_vapour_pressure`
        for details.
    eps: number
        Where p - es < ``eps`` nan is returned.
    method: str, optional
        The computation method: "ifs" or "huang". See :func:`saturation_vapour_pressure`
        for details.

    Returns
    -------
    array-like
        Slope of saturation mixing ratio (:math:`kg kg^{-1} K^{-1}`)


    The computation is based on the following formula:

    .. math::

        \frac{\partial w_{s}}{\partial t} = \frac{\epsilon  p}{(p-e_{s})^{2}} \frac{d e_{s}}{d t}

    where

        * :math:`\epsilon = R_{d}/R_{v}` (see :data:`earthkit.meteo.constants.epsilon`).
        * :math:`e_{s}` is the :func:`saturation_vapour_pressure` for the given ``phase`` and ``method``

    """
    if eps <= 0:
        raise ValueError(f"saturation_mixing_ratio_slope(): eps={eps} must be > 0")
    if es is None:
        es = saturation_vapour_pressure(t, phase=phase, method=method)
    if es_slope is None:
        es_slope = saturation_vapour_pressure_slope(t, phase=phase, method=method)

    xp = array_namespace(p, es)
    v = xp.asarray(p - es)
    v[v < eps] = xp.nan
    return constants.epsilon * es_slope * p / xp.square(v)


def saturation_specific_humidity_slope(
    t: ArrayLike,
    p: ArrayLike,
    es: ArrayLike | None = None,
    es_slope: ArrayLike | None = None,
    phase: str = "mixed",
    eps: float = 1e-4,
    method: str = "ifs",
) -> ArrayLike:
    r"""Compute the slope of saturation specific humidity with respect to temperature.

    Parameters
    ----------
    t: array-like
        Temperature (K)
    p: array-like
        Pressure (Pa)
    es: array-like|None, optional
        :func:`saturation_vapour_pressure` pre-computed for the given ``phase`` and ``method`` (Pa).
        When specified, it is used in the computation instead of being computed from
        ``t``, ``phase`` and ``method`` using :func:`saturation_vapour_pressure`.
    es_slope: array-like|None, optional
        :func:`saturation_vapour_pressure_slope` pre-computed for the given ``phase`` and ``method`` (Pa/K).
        When specified, it is used in the computation instead of being computed from
        ``t``, ``phase`` and ``method`` using :func:`saturation_vapour_pressure_slope`.
    phase: str, optional
        Define the phase with respect to the computation will be performed.
        It is either “water”, “ice” or “mixed”. See :func:`saturation_vapour_pressure`
        for details.
    eps: number
        Where p - es < ``eps`` nan is returned.
    method: str, optional
        The computation method: "ifs" or "huang". See :func:`saturation_vapour_pressure`
        for details.

    Returns
    -------
    array-like
        Slope of saturation specific humidity (:math:`kg kg^{-1} K^{-1}`)


    The computation is based on the following formula:

    .. math::

        \frac{\partial q_{s}}{\partial t} =
        \frac{\epsilon  p}{(p+e_{s}(\epsilon - 1))^{2}} \frac{d e_{s}}{d t}

    where

        * :math:`\epsilon = R_{d}/R_{v}` (see :data:`earthkit.meteo.constants.epsilon`).
        * :math:`e_{s}` is the :func:`saturation_vapour_pressure` for the given ``phase`` and ``method``

    """
    if eps <= 0:
        raise ValueError(f"saturation_specific_humidity_slope(): eps={eps} must be > 0")
    if es is None:
        es = saturation_vapour_pressure(t, phase=phase, method=method)
    if es_slope is None:
        es_slope = saturation_vapour_pressure_slope(t, phase=phase, method=method)

    xp = array_namespace(p, es)
    v = xp.asarray(xp.square(p + es * (constants.epsilon - 1.0)))
    v[xp.asarray(p - es) < eps] = xp.nan
    return constants.epsilon * es_slope * p / v


def temperature_from_saturation_vapour_pressure(es: ArrayLike) -> ArrayLike:
    r"""Compute the temperature from saturation vapour pressure.

    Parameters
    ----------
    es: array-like
        :func:`saturation_vapour_pressure` (Pa)

    Returns
    -------
    array-like
        Temperature (K). For zero ``es`` values returns nan.


    The computation is always based on the "water" phase of the "ifs" method of
    the :func:`saturation_vapour_pressure` formulation irrespective of the
    phase and method ``es`` was computed with.

    """
    from .es_comp import compute_t_from_es

    return compute_t_from_es(es)


def relative_humidity_from_dewpoint(t: ArrayLike, td: ArrayLike) -> ArrayLike:
    r"""Compute the relative humidity from dewpoint temperature.

    Parameters
    ----------
    t: array-like
        Temperature (K)
    td: array-like
        Dewpoint (K)

    Returns
    -------
    array-like
        Relative humidity (%)


    The computation is based on the following formula:

    .. math::

        r = 100 \frac {e_{wsat}(td)}{e_{wsat}(t)}

    where :math:`e_{wsat}` is the :func:`saturation_vapour_pressure` over water.

    """
    e = saturation_vapour_pressure(td, phase="water")
    es = saturation_vapour_pressure(t, phase="water")
    return 100.0 * e / es


def relative_humidity_from_specific_humidity(t: ArrayLike, q: ArrayLike, p: ArrayLike) -> ArrayLike:
    r"""Compute the relative humidity from specific humidity.

    Parameters
    ----------
    t: array-like
        Temperature (K)
    q: array-like
        Specific humidity (kg/kg)
    p: array-like
        Pressure (Pa)

    Returns
    -------
    array-like
        Relative humidity (%)


    The computation is based on the following formula:

    .. math::

        r = 100 \frac {e(q, p)}{e_{msat}(t)}

    where:

        * :math:`e` is the vapour pressure (see :func:`vapour_pressure_from_specific_humidity`)
        * :math:`e_{msat}` is the :func:`saturation_vapour_pressure` based on the "mixed" phase

    """
    svp = saturation_vapour_pressure(t)
    e = vapour_pressure_from_specific_humidity(q, p)
    return 100.0 * e / svp


def specific_humidity_from_dewpoint(td: ArrayLike, p: ArrayLike) -> ArrayLike:
    r"""Compute the specific humidity from dewpoint.

    Parameters
    ----------
    td: array-like
        Dewpoint (K)
    p: array-like
        Pressure (Pa)

    Returns
    -------
    array-like
        Specific humidity (kg/kg)


    The computation starts with determining the vapour pressure:

    .. math::

        e(q, p) = e_{wsat}(td)

    where:

        * :math:`e` is the vapour pressure (see :func:`vapour_pressure_from_specific_humidity`)
        * :math:`e_{wsat}` is the :func:`saturation_vapour_pressure` over water
        * :math:`q` is the specific humidity

    Then `q` is computed from :math:`e` using :func:`specific_humidity_from_vapour_pressure`.

    """
    svp = saturation_vapour_pressure(td, phase="water")
    return specific_humidity_from_vapour_pressure(svp, p)


def mixing_ratio_from_dewpoint(td: ArrayLike, p: ArrayLike) -> ArrayLike:
    r"""Compute the mixing ratio from dewpoint.

    Parameters
    ----------
    td: array-like
        Dewpoint (K)
    p: array-like
        Pressure (Pa)

    Returns
    -------
    array-like
        Specific humidity (kg/kg)


    The computation starts with determining the vapour pressure:

    .. math::

        e(w, p) = e_{wsat}(td)

    where:

        * :math:`e` is the vapour pressure (see :func:`vapour_pressure_from_mixing_ratio`)
        * :math:`e_{wsat}` is the :func:`saturation_vapour_pressure` over water
        * :math:`w` is the mixing ratio

    Then `w` is computed from :math:`e` using :func:`mixing_ratio_from_vapour_pressure`.

    """
    svp = saturation_vapour_pressure(td, phase="water")
    return mixing_ratio_from_vapour_pressure(svp, p)


def specific_humidity_from_relative_humidity(t: ArrayLike, r: ArrayLike, p: ArrayLike) -> ArrayLike:
    r"""Compute the specific humidity from relative_humidity.

    Parameters
    ----------
    t: array-like
        Temperature (K)
    r: array-like
        Relative humidity(%)
    p: array-like
        Pressure (Pa)

    Returns
    -------
    array-like
        Specific humidity (kg/kg) units


    The computation starts with determining the the vapour pressure:

    .. math::

        e(q, p) = r  \frac{e_{msat}(t)}{100}

    where:

        * :math:`e` is the vapour pressure (see :func:`vapour_pressure`)
        * :math:`e_{msat}` is the :func:`saturation_vapour_pressure` based on the "mixed" phase
        * :math:`q` is the specific humidity

    Then :math:`q` is computed from :math:`e` using :func:`specific_humidity_from_vapour_pressure`.

    """
    e = r * saturation_vapour_pressure(t) / 100.0
    return specific_humidity_from_vapour_pressure(e, p)


def dewpoint_from_relative_humidity(t: ArrayLike, r: ArrayLike) -> ArrayLike:
    r"""Compute the dewpoint temperature from relative humidity.

    Parameters
    ----------
    t: array-like
        Temperature (K)
    r: array-like
        Relative humidity (%)

    Returns
    -------
    array-like
        Dewpoint temperature (K). For zero ``r`` values returns nan.


    The computation starts with determining the the saturation vapour pressure over
    water at the dewpoint temperature:

    .. math::

        e_{wsat}(td) = \frac{r  e_{wsat}(t)}{100}

    where:

    * :math:`e_{wsat}` is the :func:`saturation_vapour_pressure` over water
    * :math:`td` is the dewpoint.

    Then :math:`td` is computed from :math:`e_{wsat}(td)` by inverting the
    equations used in :func:`saturation_vapour_pressure`.

    """
    es = saturation_vapour_pressure(t, phase="water") * r / 100.0
    return temperature_from_saturation_vapour_pressure(es)


def dewpoint_from_specific_humidity(q: ArrayLike, p: ArrayLike) -> ArrayLike:
    r"""Compute the dewpoint temperature from specific humidity.

    Parameters
    ----------
    q: array-like
        Specific humidity (kg/kg)
    p: array-like
        Pressure (Pa)

    Returns
    -------
    array-like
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

    """
    return temperature_from_saturation_vapour_pressure(vapour_pressure_from_specific_humidity(q, p))


def dewpoint_from_mixing_ratio(w: ArrayLike, p: ArrayLike) -> ArrayLike:
    r"""Compute the dewpoint temperature from mixing ratio.

    .. versionadded:: 1.4.0

    Parameters
    ----------
    w: array-like
        Mixing ratio (kg/kg)
    p: array-like
        Pressure (Pa)

    Returns
    -------
    array-like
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

    """
    return temperature_from_saturation_vapour_pressure(vapour_pressure_from_mixing_ratio(w, p))


def virtual_temperature(t: ArrayLike, q: ArrayLike) -> ArrayLike:
    r"""Compute the virtual temperature from temperature and specific humidity.

    Parameters
    ----------
    t: number or array-like
        Temperature (K)s
    q: number or array-like
        Specific humidity (kg/kg)

    Returns
    -------
    number or array-like
        Virtual temperature (K)


    The computation is based on the following formula [Wallace2006]_:

    .. math::

        t_{v} = t (1 + \frac{1 - \epsilon}{\epsilon} q)

    with :math:`\epsilon = R_{d}/R_{v}` (see :data:`earthkit.meteo.constants.epsilon`).

    """
    c1 = (1.0 - constants.epsilon) / constants.epsilon
    return t * (1.0 + c1 * q)


def virtual_potential_temperature(t: ArrayLike, q: ArrayLike, p: ArrayLike) -> ArrayLike:
    r"""Compute the virtual potential temperature from temperature and specific humidity.

    Parameters
    ----------
    t: number or array-like
        Temperature (K)
    q: number or array-like
        Specific humidity (kg/kg)
    p: number or array-like
        Pressure (Pa)

    Returns
    -------
    number or array-like
        Virtual potential temperature (K)


    The computation is based on the following formula:

    .. math::

        \Theta_{v} = \theta (1 + \frac{1 - \epsilon}{\epsilon} q)

    where:

        * :math:`\Theta` is the :func:`potential_temperature`
        * :math:`\epsilon = R_{d}/R_{v}` (see :data:`earthkit.meteo.constants.epsilon`).

    """
    c1 = (1.0 - constants.epsilon) / constants.epsilon
    return potential_temperature(t, p) * (1.0 + c1 * q)


def potential_temperature(t: ArrayLike, p: ArrayLike) -> ArrayLike:
    r"""Compute the potential temperature.

    Parameters
    ----------
    t: number or array-like
        Temperature (K)
    p: number or array-like
        Pressure (Pa)

    Returns
    -------
    number or array-like
        Potential temperature (K)


    The computation is based on the following formula [Wallace2006]_:

    .. math::

       \theta = t \left(\frac{10^{5}}{p}\right)^{\kappa}

    with :math:`\kappa = R_{d}/c_{pd}` (see :data:`earthkit.meteo.constants.kappa`).

    """
    xp = array_namespace(t, p)
    t = xp.asarray(t)
    p = xp.asarray(p)
    return t * xp.pow(constants.p0 / p, constants.kappa)


def temperature_from_potential_temperature(th: ArrayLike, p: ArrayLike) -> ArrayLike:
    r"""Compute the temperature from potential temperature.

    Parameters
    ----------
    th: number or array-like
        Potential temperature (K)
    p: number or array-like
        Pressure (Pa)

    Returns
    -------
    number or array-like
        Temperature (K)


    The computation is based on the following formula:

    .. math::

       t = \theta (\frac{p}{10^{5}})^{\kappa}

    with :math:`\kappa = R_{d}/c_{pd}` (see :data:`earthkit.meteo.constants.kappa`).

    """
    xp = array_namespace(th, p)
    return th * xp.pow(p / constants.p0, constants.kappa)


def pressure_on_dry_adiabat(t: ArrayLike, t_def: ArrayLike, p_def: ArrayLike) -> ArrayLike:
    r"""Compute the pressure on a dry adiabat.

    Parameters
    ----------
    t: number or array-like
        Temperature on the dry adiabat (K)
    t_def: number or array-like
        Temperature defining the dry adiabat (K)
    p_def: number or array-like
        Pressure defining the dry adiabat (Pa)

    Returns
    -------
    number or array-like
        Pressure on the dry adiabat (Pa)


    The computation is based on the following formula:

    .. math::

       p = p_{def} (\frac{t}{t_{def}})^{\frac{1}{\kappa}}

    with :math:`\kappa =  R_{d}/c_{pd}` (see :data:`earthkit.meteo.constants.kappa`).

    """
    xp = array_namespace(t, t_def, p_def)
    return p_def * xp.pow(t / t_def, 1 / constants.kappa)


def temperature_on_dry_adiabat(p: ArrayLike, t_def: ArrayLike, p_def: ArrayLike) -> ArrayLike:
    r"""Compute the temperature on a dry adiabat.

    Parameters
    ----------
    p: number or array-like
        Pressure on the dry adiabat (Pa)
    t_def: number or array-like
        Temperature defining the dry adiabat (K)
    p_def: number or array-like
        Pressure defining the dry adiabat (Pa)

    Returns
    -------
    number or array-like
        Temperature on the dry adiabat (K)


    The computation is based on the following formula:

    .. math::

       t = t_{def} (\frac{p}{p_{def}})^{\kappa}

    with :math:`\kappa =  R_{d}/c_{pd}` (see :data:`earthkit.meteo.constants.kappa`).

    """
    xp = array_namespace(p, t_def, p_def)
    return t_def * xp.pow(p / p_def, constants.kappa)


def lcl_temperature(t: ArrayLike, td: ArrayLike, method: str = "davies") -> ArrayLike:
    r"""Compute the Lifting Condensation Level (LCL) temperature from dewpoint.

    Parameters
    ----------
    t: number or array-like
        Temperature at the start level (K)
    td: number or array-like
        Dewpoint at the start level (K)
    method: str, optional
        The computation method: "davies" or "bolton".

    Returns
    -------
    number or array-like
        Temperature of the LCL (K)


    The actual computation is based on the ``method``:

    * "davies": the formula by [DaviesJones1983]_ is used (it is also used by the IFS model):

        .. math::

            t_{LCL} =
            td - (0.212 + 1.571\times 10^{-3} (td - t_{0}) - 4.36\times 10^{-4} (t - t_{0})) (t - td)

      where :math:`t_{0}` is the triple point of water (see :data:`earthkit.meteo.constants.T0`).

    * "bolton": the formula by [Bolton1980]_ is used:

        .. math::

            t_{LCL} = 56.0 +  \frac{1}{\frac{1}{td - 56} + \frac{log(\frac{t}{td})}{800}}

    """
    # Davies-Jones formula
    if method == "davies":
        t_lcl = td - (0.212 + 1.571e-3 * (td - constants.T0) - 4.36e-4 * (t - constants.T0)) * (t - td)
        return t_lcl
    # Bolton formula
    elif method == "bolton":
        xp = array_namespace(t, td)
        return 56.0 + 1 / (1 / (td - 56) + xp.log(t / td) / 800)
    else:
        raise ValueError(f"lcl_temperature: invalid method={method} specified!")


def lcl(t: ArrayLike, td: ArrayLike, p: ArrayLike, method: str = "davies") -> tuple[ArrayLike, ArrayLike]:
    r"""Compute the temperature and pressure of the Lifting Condensation Level (LCL) from dewpoint.

    Parameters
    ----------
    t: number or array-like
        Temperature at the start level (K)
    td: number or array-like
        Dewpoint at the start level (K)
    p: number or array-like
        Pressure at the start level (Pa)
        method: str
    method: str, optional
        The computation method: "davies" or "bolton".

    Returns
    -------
    number or array-like
        Temperature of the LCL (K)
    number or array-like
        Pressure of the LCL (Pa)


    The LCL temperature is determined by :func:`lcl_temperature` with the given ``method``
    and the pressure is computed with :math:`t_{LCL}` using :func:`pressure_on_dry_adiabat`.

    """
    t_lcl = lcl_temperature(t, td, method=method)
    p_lcl = pressure_on_dry_adiabat(t_lcl, t, p)
    return t_lcl, p_lcl


class _ThermoState:
    def __init__(self, t=None, td=None, q=None, w=None, p=None):
        self.t = t
        self.td = td
        self.q = q
        self.w = w
        self.p = p
        self.e = None
        self.es = None
        self.ws = None
        self.qs = None

    @property
    def ns(self):
        return array_namespace(self.t, self.td, self.q, self.w, self.p)


class _EptComp:
    CM = {}
    c_lambda = 1.0 / constants.kappa

    @staticmethod
    def make(method):
        return _EptComp.CM[method]()

    def is_mixing_ratio_based(self):
        return True

    def compute_ept(self, t=None, td=None, q=None, p=None):
        if td is None and q is None:
            raise ValueError("ept: either td or q must have a valid value!")

        # compute dewpoint since all the methods require it
        if td is None:
            td = dewpoint_from_specific_humidity(q, p)

        ths = _ThermoState(t=t, td=td, q=q, p=p)
        return self._ept(ths)

    def compute_ept_sat(self, t, p):
        ths = _ThermoState(t=t, p=p)
        xp = ths.ns
        return self._th_sat(ths) * xp.exp(self._G_sat(ths))

    def compute_wbpt(self, ept):
        xp = array_namespace(ept)
        t0 = 273.16
        x = ept / t0
        a = [7.101574, -20.68208, 16.11182, 2.574631, -5.205688]
        b = [1.0, -3.552497, 3.781782, -0.6899655, -0.5929340]
        return ept - xp.exp(xp.polyval(x, a) / xp.polyval(x, b))

    # The Stipanuk iteration starts at T0 - 20 K and takes 12 halving steps from
    # 60 K, so it can only reach temperatures within STIPANUK_REACH of its start.
    STIPANUK_START = constants.T0 - 20
    STIPANUK_N_ITER = 12
    STIPANUK_DT = 120.0
    STIPANUK_REACH = STIPANUK_DT * (1.0 - 0.5**STIPANUK_N_ITER)

    # Temperature bracket (K) of the fallback bisection used where the solution
    # is beyond the reach of the Stipanuk iteration. It has to cover the cold
    # upper part of the moist adiabats drawn on thermodynamic diagrams (e.g.
    # about 76 K at 20 hPa on the -40 C moist adiabat) as well as very hot and
    # humid conditions. When the solution is outside the bracket nan is returned.
    T_MIN_MA = 50.0
    T_MAX_MA = 420.0
    # Number of bisection steps: (T_MAX_MA - T_MIN_MA) / 2**24 < 3e-5 K
    N_ITER_MA = 24

    def compute_t_on_ma_stipanuk(self, ept, p):
        xp = array_namespace(ept, p)
        ept = xp.asarray(ept)
        p = xp.asarray(p)

        shape = xp.broadcast_shapes(ept.shape, p.shape)
        t = xp.full(shape, self.STIPANUK_START, dtype=ept.dtype, device=xp.device(ept))
        dt = self.STIPANUK_DT

        for _ in range(self.STIPANUK_N_ITER):
            ths = _ThermoState(t=t, p=p)
            dt /= 2.0
            t += xp.sign(ept * xp.exp(self._G_sat(ths, scale=-1.0)) - self._th_sat(ths)) * dt

        # Where every step went the same way the solution is beyond the reach of
        # the iteration (e.g. the cold upper part of the moist adiabats) and the
        # result is clamped. Those values are recomputed with a bisection over a
        # wider bracket. The smallest step is about 0.03 K, so a tolerance of
        # 1e-3 K only selects the clamped values. A nan from the iteration (the
        # saturation vapour pressure is >= p at the probed temperatures, e.g. for
        # p below about 1 hPa) is also recomputed, unless the inputs are nan.
        # The bisection only runs on the selected values.
        tol = 1e-3
        clamped = (t < self.STIPANUK_START - self.STIPANUK_REACH + tol) | (
            t > self.STIPANUK_START + self.STIPANUK_REACH - tol
        )
        bad_t = xp.isnan(t) & ~xp.isnan(xp.broadcast_to(ept, shape)) & ~xp.isnan(xp.broadcast_to(p, shape))
        redo = clamped | bad_t
        if xp.any(redo):
            ept_b = xp.broadcast_to(ept, shape)
            p_b = xp.broadcast_to(p, shape)
            t[redo] = self._t_on_ma_bisect(ept_b[redo], p_b[redo], xp)

        return t

    def _t_on_ma_bisect(self, ept, p, xp):
        shape = ept.shape
        lo = xp.full(shape, self.T_MIN_MA, dtype=ept.dtype, device=xp.device(ept))
        hi = xp.full(shape, self.T_MAX_MA, dtype=ept.dtype, device=xp.device(ept))

        for _ in range(self.N_ITER_MA):
            t = 0.5 * (lo + hi)
            ths = _ThermoState(t=t, p=p)
            # Positive when the saturated parcel at t is colder than the moist
            # adiabat defined by ept. A NaN means the saturation vapour pressure
            # exceeds p, i.e. t is far too warm, so it is treated as negative.
            d = ept * xp.exp(self._G_sat(ths, scale=-1.0)) - self._th_sat(ths)
            warmer = d > 0
            lo = xp.where(warmer, t, lo)
            hi = xp.where(warmer, hi, t)

        t = 0.5 * (lo + hi)
        # The solution is outside the bracket if the bisection converged onto one
        # of its ends.
        tol = 1e-3
        outside = (t < self.T_MIN_MA + tol) | (t > self.T_MAX_MA - tol)
        return xp.where(outside, xp.asarray(xp.nan, dtype=t.dtype, device=xp.device(t)), t)

    def compute_t_on_ma_davies(self, ept, p):
        xp = array_namespace(ept, p)
        ept = xp.asarray(ept)
        p = xp.asarray(p)
        if xp.size(ept) > xp.size(p):
            p = xp.full(xp.size(ept), p, dtype=ept.dtype, device=xp.device(ept))

        # p = xp.full(ept.shape, p, dtype=ept.dtype)

        def _k1(pp):
            """Function k1 in the article."""
            a = [-53.737, 137.81, -38.5]
            return xp.polyval(pp, a)

        def _k2(pp):
            """Function k2 in the article."""
            a = [-0.384, 56.831, -4.392]
            return xp.polyval(pp, a)

        def _D(p):
            """Function D in the article."""
            return 1.0 / (0.1859e-5 * p + 0.6512)

        max_iter = 1
        A = 2675
        t0 = 273.16

        tw = xp.asarray(ept, copy=True)
        pp = xp.pow(p / constants.p0, constants.kappa)
        te = ept * pp
        c_te = xp.pow(t0 / te, _EptComp.c_lambda)

        # initial guess
        mask = c_te > _D(p)
        if xp.any(mask):
            es = saturation_vapour_pressure(te[mask])
            ws = mixing_ratio_from_vapour_pressure(es, p[mask])
            d_es = saturation_vapour_pressure_slope(te[mask])
            tw[mask] = te[mask] - t0 - (A * ws) / (1 + A * ws * d_es / es)

        mask = (1 <= c_te) & (c_te <= _D(p))
        tw[mask] = _k1(pp[mask]) - _k2(pp[mask]) * c_te[mask]

        mask = (0.4 <= c_te) & (c_te < 1)
        tw[mask] = (_k1(pp[mask]) - 1.21) - (_k2(pp[mask]) - 1.21) * c_te[mask]

        mask = c_te < 0.4
        tw[mask] = (_k1(pp[mask]) - 2.66) - (_k2(pp[mask]) - 1.21) * c_te[mask] + 0.58 / c_te[mask]
        # tw has to be converted to Kelvin
        tw = celsius_to_kelvin(tw)

        for i in range(max_iter):
            ths = _ThermoState(t=tw, p=p)
            ths.c_tw = xp.pow(t0 / ths.t, _EptComp.c_lambda)
            ths.es = saturation_vapour_pressure(ths.t)
            if self.is_mixing_ratio_based():
                ths.ws = mixing_ratio_from_vapour_pressure(ths.es, ths.p)
            else:
                ths.qs = specific_humidity_from_vapour_pressure(ths.es, ths.p)
            f_val = self._f(ths)
            # print(f"{i}")
            # print(f" p={p}")
            # print(f" t={ths.t}")
            # print(f" f_val={f_val}")
            # print(f" f_val_cte={f_val - c_te}")
            # print(f" d_lnf={self._d_lnf(ths)}")
            # print(tw[mask].shape)
            # print(f_val.shape)
            tw -= (f_val - c_te) / (f_val * self._d_lnf(ths))
            # print(f"tw={tw}")

        # when ept is derived with the Bolton methods the iteration breaks down for extremely
        # hot and humid conditions (roughly about t > 50C and r > 95%) and results in negative
        # tw values!
        tw[tw <= 0] = xp.nan

        # ths = _ThermoState(t=tw, p=p)
        # return ept - self._th_sat(ths) * np.exp(self._G_sat(ths))
        return tw


class _EptCompIfs(_EptComp):
    def __init__(self):
        self.K0 = constants.Lv / constants.c_pd

    def is_mixing_ratio_based(self):
        return False

    def compute_wbpt(self, ept):
        xp = array_namespace(ept)
        t0 = 273.16
        x = ept / t0
        # Davies-Jones (2008) Eq (3.8) with the coefficients refitted to the IFS
        # equivalent potential temperature (issue 232). The fit is valid for
        # theta-w about -70 .. +55 degC with a max error of about 0.04 K
        # against the exact solution (the "newton" method) in -40 .. +40 degC.
        a = [6.0904145536638055, -17.392501234747346, 12.263421054764812, 3.8185883578792397, -4.806272830221761]
        b = [1.0, -3.3895337568994055, 3.425322743484435, -0.5114885199723536, -0.5390661911083696]
        return ept - xp.exp(xp.polyval(x, a) / xp.polyval(x, b))

    def _ept(self, ths):
        xp = ths.ns
        th = potential_temperature(ths.t, ths.p)
        t_lcl = lcl_temperature(ths.t, ths.td, method="davies")
        if ths.q is None:
            ths.q = specific_humidity_from_dewpoint(ths.td, ths.p)
        return th * xp.exp(self.K0 * ths.q / t_lcl)

    def _th_sat(self, ths):
        return potential_temperature(ths.t, ths.p)

    def _G_sat(self, ths, scale=1.0):
        qs = saturation_specific_humidity(ths.t, ths.p)
        return (scale * self.K0) * qs / ths.t

    def _d_G_sat(self, ths):
        if ths.qs is None:
            ths.qs = saturation_specific_humidity(ths.t, ths.p)
        return -self.K0 * ths.qs / (ths.t**2) + self.K0 * saturation_specific_humidity_slope(ths.t, ths.p) / ths.t

    def _f(self, ths):
        xp = ths.ns
        return ths.c_tw * xp.exp(self._G_sat(ths, scale=-self.c_lambda))

    def _d_lnf(self, ths):
        return -self.c_lambda * (1 / ths.t + self._d_G_sat(ths))


class _EptCompBolton35(_EptComp):
    def __init__(self):
        self.K0 = 2675.0
        self.K3 = 0.28

    def _ept(self, ths):
        xp = ths.ns
        t_lcl = lcl_temperature(ths.t, ths.td, method="bolton")
        if ths.q is None:
            w = mixing_ratio_from_dewpoint(ths.td, ths.p)
        else:
            w = mixing_ratio_from_specific_humidity(ths.q)
        th = ths.t * xp.pow(constants.p0 / ths.p, constants.kappa * (1 - self.K3 * w))
        return th * xp.exp(self.K0 * w / t_lcl)

    def _th_sat(self, ths):
        xp = ths.ns
        if ths.ws is None:
            ths.ws = saturation_mixing_ratio(ths.t, ths.p)
        return ths.t * xp.pow(constants.p0 / ths.p, constants.kappa * (1 - self.K3 * ths.ws))

    def _G_sat(self, ths, scale=1.0):
        if ths.ws is None:
            ths.ws = saturation_mixing_ratio(ths.t, ths.p)
        return (scale * self.K0) * ths.ws / ths.t

    def _d_G_sat(self, ths):
        xp = ths.ns
        return -self.K0 * ths.ws / xp.square(ths.t) + self.K0 * saturation_mixing_ratio_slope(ths.t, ths.p) / ths.t

    def _f(self, ths):
        # print(f" c_tw={ths.c_tw}")
        # print(f" es_frac={ths.es / ths.p}")
        # print(f" exp={self._G_sat(ths, scale=-self.c_lambda)}")
        xp = ths.ns
        return (
            ths.c_tw * xp.pow(ths.p / constants.p0, self.K3 * ths.ws) * xp.exp(self._G_sat(ths, scale=-self.c_lambda))
        )

    def _d_lnf(self, ths):
        xp = ths.ns
        return -self.c_lambda * (
            1 / ths.t
            + self.K3 * xp.log(ths.p / constants.p0) * saturation_vapour_pressure_slope(ths.t)
            + self._d_G_sat(ths)
        )


class _EptCompBolton39(_EptComp):
    def __init__(self):
        # Comment on the Bolton formulas. The constants used by Bolton to
        # derive the formulas differ from the ones used by earthkit.meteo E.g.
        #           Bolton   earthkit.meteo
        #  Rd       287.04   287.0597
        #  cpd      1005.7   1004.79
        #  kappa    0.2854   0.285691
        #  epsilon  0.6220   0.621981

        self.K0 = 3036.0
        self.K1 = 1.78
        self.K2 = 0.448
        self.K4 = 0.28

    def _ept(self, ths):
        xp = ths.ns
        t_lcl = lcl_temperature(ths.t, ths.td, method="bolton")
        if ths.q is None:
            w = mixing_ratio_from_dewpoint(ths.td, ths.p)
        else:
            w = mixing_ratio_from_specific_humidity(ths.q)

        e = vapour_pressure_from_mixing_ratio(w, ths.p)
        th = potential_temperature(ths.t, ths.p - e) * xp.pow(ths.t / t_lcl, self.K4 * w)
        return th * xp.exp((self.K0 / t_lcl - self.K1) * w * (1.0 + self.K2 * w))

    def _th_sat(self, ths):
        if ths.es is None:
            xp = ths.ns
            ths.es = saturation_vapour_pressure(ths.t)
            ths.es[ths.p - ths.es < 1e-4] = xp.nan
        return potential_temperature(ths.t, ths.p - ths.es)

    def _G_sat(self, ths, scale=1.0):
        if ths.es is None:
            xp = ths.ns
            ths.es = saturation_vapour_pressure(ths.t)
            ths.es[ths.p - ths.es < 1e-4] = xp.nan
        # print(f" es={ths.es}")
        ws = mixing_ratio_from_vapour_pressure(ths.es, ths.p)
        # print(f" ws={ws}")
        return ((scale * self.K0) / ths.t - (scale * self.K1)) * ws * (1.0 + self.K2 * ws)

    def _d_G_sat(self, ths):
        xp = ths.ns
        # print(f" d_ws={saturation_mixing_ratio_slope(ths.t, ths.p)}")
        return -self.K0 * (ths.ws + self.K2 * xp.square(ths.ws)) / (xp.square(ths.t)) + (self.K0 / ths.t - self.K1) * (
            1 + (2 * self.K2) * ths.ws
        ) * saturation_mixing_ratio_slope(ths.t, ths.p)

    def _f(self, ths):
        xp = ths.ns
        # print(f" c_tw={ths.c_tw}")
        # print(f" es_frac={ths.es / ths.p}")
        # print(f" exp={self._G_sat(ths, scale=-self.c_lambda)}")
        return ths.c_tw * (1 - ths.es / ths.p) * xp.exp(self._G_sat(ths, scale=-self.c_lambda))

    def _d_lnf(self, ths):
        return -self.c_lambda * (
            1 / ths.t
            + constants.kappa * saturation_vapour_pressure_slope(ths.t) / (ths.p - ths.es)
            + self._d_G_sat(ths)
        )


class _EptCompBolton43(_EptComp):
    def __init__(self):
        # Comment on the Bolton formulas. The constants used by Bolton to
        # derive the formulas differ from the ones used by earthkit.meteo E.g.
        #           Bolton   earthkit.meteo
        #  kappa    0.2854   0.285691
        self.K4 = 0.28
        self.K5 = 0.81
        self.K6 = 3376
        self.K7 = 2.54

    def _ept(self, ths):
        xp = ths.ns
        t_lcl = lcl_temperature(ths.t, ths.td, method="bolton")
        if ths.q is None:
            w = mixing_ratio_from_dewpoint(ths.td, ths.p)
        else:
            w = mixing_ratio_from_specific_humidity(ths.q)

        return (
            ths.t
            * xp.pow(1e5 / ths.p, constants.kappa * (1 - self.K4 * w))
            * xp.exp(w * (1 + self.K5 * w) * (self.K6 / t_lcl - self.K7))
        )

    def compute_ept_sat(self, t, p):
        raise NotImplementedError("compute_ept_sat is not implemented for Bolton43 method!")

    def compute_wbpt(self, ept):
        raise NotImplementedError("compute_wbpt is not implemented for Bolton43 method!")

    def compute_t_on_ma_stipanuk(self, ept, p):
        raise NotImplementedError("compute_t_on_ma_stipanuk is not implemented for Bolton43 method!")

    def compute_t_on_ma_davies(self, ept, p):
        raise NotImplementedError("compute_t_on_ma_davies is not implemented for Bolton43 method!")


_EptComp.CM = {
    "ifs": _EptCompIfs,
    "bolton35": _EptCompBolton35,
    "bolton39": _EptCompBolton39,
    "bolton43": _EptCompBolton43,
}


def ept_from_dewpoint(t: ArrayLike, td: ArrayLike, p: ArrayLike, method: str = "ifs") -> ArrayLike:
    r"""Compute the equivalent potential temperature from dewpoint.

    Parameters
    ----------
    t: number or array-like
        Temperature (K)
    td: number or array-like
        Dewpoint (K)
    p: number or array-like
        Pressure (Pa)
    method: str, optional
        Specify the computation method. The possible values are: "ifs", "bolton35", "bolton39", "bolton43".

    Returns
    -------
    number or array-like
        Equivalent potential temperature (K)


    The actual computation is based on the value of ``method``:

    * "ifs": the formula from the IFS model [IFS-CY47R3-PhysicalProcesses]_ (Chapter 6.11) is used:

        .. math::

            \Theta_{e} = \Theta  exp(\frac{L_{v}  q}{c_{pd}  t_{LCL}})

    * "bolton35": Eq (35) from [Bolton1980]_ is used:


        .. math::

            \Theta_{e} = t (\frac{10^{5}}{p})^{\kappa (1-0.28 w)} exp(\frac{2675 w}{t_{LCL}})

    * "bolton39": Eq (39) from [Bolton1980]_ is used:

        .. math::

            \Theta_{e} =
            t (\frac{10^{5}}{p-e})^{\kappa} (\frac{t}{t_{LCL}})^{0.28 w} exp[(\frac{3036}{t_{LCL}} -
            1.78)w(1+0.448  w)]

    * "bolton43": Eq (43) from [Bolton1980]_ is used:

        .. math::

            \Theta_{e} =
            t (\frac{10^{5}}{p})^{\kappa (1-0.28 w)} exp[(\frac{3376}{t_{LCL}} -
            2.54)w(1+0.81w)]

    where:

        * :math:`\Theta` is the :func:`potential_temperature`
        * :math:`t` is the temperature at the start level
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

    """
    return _EptComp.make(method).compute_ept(t=t, td=td, p=p)


def ept_from_specific_humidity(t: ArrayLike, q: ArrayLike, p: ArrayLike, method: str = "ifs") -> ArrayLike:
    r"""Compute the equivalent potential temperature from specific humidity.

    Parameters
    ----------
    t: number or array-like
        Temperature (K)
    q: number or array-like
        Specific humidity (kg/kg)
    p: number or array-like
        Pressure (Pa)
    method: str, optional
        Specify the computation method. The possible values are: "ifs",
        "bolton35", "bolton39", "bolton43". See :func:`ept_from_dewpoint` for details.

    Returns
    -------
    number or array-like
        Equivalent potential temperature (K)


    The computations are the same as in :func:`ept_from_dewpoint`
    (the dewpoint is computed from q with :func:`dewpoint_from_specific_humidity`).

    """
    return _EptComp.make(method).compute_ept(t=t, q=q, p=p)


def saturation_ept(t: ArrayLike, p: ArrayLike, method: str = "ifs") -> ArrayLike:
    r"""Compute the saturation equivalent potential temperature.

    Parameters
    ----------
    t: number or array-like
        Temperature (K)
    p: number or array-like
        Pressure (Pa)
    method: str, optional
        Specifies the computation method. The possible values are: "ifs", "bolton35", "bolton39".

    Returns
    -------
    number or array-like
        Saturation equivalent potential temperature (K)


    The actual computation is based on the ``method``:

    * "ifs": The formula is based on the equivalent potential temperature definition used
       in the IFS model [IFS-CY47R3-PhysicalProcesses]_ (see Chapter 6.11) :

        .. math::

            \Theta_{esat} = \Theta  exp(\frac{L_{v}  q_{sat}}{c_{pd}  t})

    * "bolton35": Eq (35) from [Bolton1980]_ is used:

        .. math::

            \Theta_{e} = t (\frac{10^{5}}{p})^{\kappa (1-0.28 w_{sat})}  exp(\frac{2675  w_{sat}}{t})

    * "bolton39": Eq (39) from [Bolton1980]_ is used:

        .. math::

            \Theta_{e} =
            t (\frac{10^{5}}{p-e_{sat}})^{\kappa} exp[(\frac{3036}{t} - 1.78)w_{sat}(1+0.448  w_{sat})]

    where:

        * :math:`\Theta` is the :func:`potential_temperature`
        * :math:`e_{sat}` is the :func:`saturation_vapor_pressure`
        * :math:`q_{sat}` is the :func:`saturation_specific_humidity`
        * :math:`w_{sat}` is the :func:`saturation_mixing_ratio`
        * :math:`L_{v}` is the specific latent heat of vaporization (see :data:`earthkit.meteo.constants.Lv`)
        * :math:`c_{pd}` is the specific heat of dry air on constant pressure
          (see :data:`earthkit.meteo.constants.c_pd`)

    """
    return _EptComp.make(method).compute_ept_sat(t, p)


def temperature_on_moist_adiabat(
    ept: ArrayLike,
    p: ArrayLike,
    ept_method: str = "ifs",
    t_method: str = "bisect",
) -> ArrayLike:
    r"""Compute the temperature on a moist adiabat (pseudoadiabat).

    Parameters
    ----------
    ept: number or array-like
        Equivalent potential temperature defining the moist adiabat (K)
    p: number or array-like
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
    number or array-like
        Temperature on the moist adiabat (K). For values where the computation cannot
        be carried out nan is returned.

        At very low temperatures (e.g. the upper part of the moist adiabats on
        thermodynamic diagrams) the saturation vapour pressure formula is extrapolated
        far below its range of validity and becomes negligible (e.g. ~4e-23 Pa at 76 K).
        The moist adiabat is then numerically the same as the dry adiabat. This is adequate
        for drawing diagram lines but is not physically meaningful.

    """
    cm = _EptComp.make(ept_method)
    if t_method == "bisect":
        return cm.compute_t_on_ma_stipanuk(ept, p)
    elif t_method == "newton":
        return cm.compute_t_on_ma_davies(ept, p)
    else:
        raise ValueError(f"temperature_on_moist_adiabat: invalid t_method={t_method} specified!")


def wet_bulb_temperature_from_dewpoint(
    t: ArrayLike,
    td: ArrayLike,
    p: ArrayLike,
    ept_method: str = "ifs",
    t_method: str = "bisect",
) -> ArrayLike:
    r"""Compute the pseudo adiabatic wet bulb temperature from dewpoint.

    Parameters
    ----------
    t: number or array-like
        Temperature (K)
    td: number or array-like
        Dewpoint (K)
    p: number or array-like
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
    number or array-like
        Wet bulb temperature (K)


    The computation is based on Normand's rule [Wallace2006]_ (Chapter 3.5.6):

    * first the equivalent potential temperature is computed with the given
      ``ept_method`` (using :func:`ept_from_dewpoint`). This defines the moist adiabat.
    * then the wet bulb potential temperature is determined as the temperature at
      pressure ``p`` on the moist adiabat with the given ``t_method``.

    """
    ept = ept_from_dewpoint(t, td, p, method=ept_method)
    return temperature_on_moist_adiabat(ept, p, ept_method=ept_method, t_method=t_method)


def wet_bulb_temperature_from_specific_humidity(
    t: ArrayLike,
    q: ArrayLike,
    p: ArrayLike,
    ept_method: str = "ifs",
    t_method: str = "bisect",
) -> ArrayLike:
    r"""Compute the pseudo adiabatic wet bulb temperature from specific humidity.

    Parameters
    ----------
    t: number or array-like
        Temperature (K)
    q: number or array-like
        Specific humidity (kg/kg)
    p: number or array-like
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
    number or array-like
        Wet bulb temperature (K)


    The computation is based on Normand's rule [Wallace2006]_ (Chapter 3.5.6):

    * first the equivalent potential temperature is computed with the given
      ``ept_method`` (using :func:`ept_from_dewpoint`). This defines the moist adiabat.
    * then the wet bulb potential temperature is determined as the temperature at
      pressure ``p`` on the moist adiabat with the given ``t_method``.

    """
    ept = ept_from_specific_humidity(t, q, p, method=ept_method)
    return temperature_on_moist_adiabat(ept, p, ept_method=ept_method, t_method=t_method)


def wet_bulb_potential_temperature_from_dewpoint(
    t: ArrayLike,
    td: ArrayLike,
    p: ArrayLike,
    ept_method: str = "ifs",
    t_method: str = "direct",
) -> ArrayLike:
    r"""Compute the pseudo adiabatic wet bulb potential temperature from dewpoint.

    Parameters
    ----------
    t: number or array-like
        Temperature (K)
    td: number or array-like
        Dewpoint (K)
    p: number or array-like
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
    number or array-like
        Wet bulb potential temperature (K)


    The computation is based on Normand's rule [Wallace2006]_ (Chapter 3.5.6):

    * first the equivalent potential temperature is computed with the given
      ``ept_method`` (using :func:`ept_from_dewpoint`). This defines the moist adiabat.
    * then the wet bulb potential temperature is determined as the temperature at
      pressure :math:`10^{5}` Pa on the moist adiabat with the given ``t_method``.

    """
    ept = ept_from_dewpoint(t, td, p, method=ept_method)
    if t_method == "direct":
        return _EptComp.make(ept_method).compute_wbpt(ept)
    else:
        return temperature_on_moist_adiabat(ept, constants.p0, ept_method=ept_method, t_method=t_method)


def wet_bulb_potential_temperature_from_specific_humidity(
    t: ArrayLike,
    q: ArrayLike,
    p: ArrayLike,
    ept_method: str = "ifs",
    t_method: str = "direct",
) -> ArrayLike:
    r"""Compute the pseudo adiabatic wet bulb potential temperature from specific humidity.

    Parameters
    ----------
    t: number or array-like
        Temperature (K)
    q: number or array-like
        Specific humidity (kg/kg)
    p: number or array-like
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
    number or array-like
        Wet bulb potential temperature (K)


    The computations are the same as in
    :func:`wet_bulb_potential_temperature_from_dewpoint`
    (the dewpoint is computed from q with :func:`dewpoint_from_specific_humidity`).

    """
    ept = ept_from_specific_humidity(t, q, p, method=ept_method)
    if t_method == "direct":
        return _EptComp.make(ept_method).compute_wbpt(ept)
    else:
        return temperature_on_moist_adiabat(ept, constants.p0, ept_method=ept_method, t_method=t_method)


def specific_gas_constant(q: ArrayLike) -> ArrayLike:
    r"""Compute the specific gas constant of moist air.

    Specific content of cloud particles and hydrometeors are neglected.

    Parameters
    ----------
    q: number or array-like
        Specific humidity (kg/kg)

    Returns
    -------
    number or array-like
        Specific gas constant of moist air (J kg-1 K-1)


    The computation is based on the following formula:

    .. math::

        R = R_{d} + (R_{v} - R_{d}) q

    where:

        * :math:`R_{d}` is the gas constant for dry air (see :data:`earthkit.meteo.constants.Rd`)
        * :math:`R_{v}` is the gas constant for water vapour (see :data:`earthkit.meteo.constants.Rv`)

    """
    R = constants.Rd + (constants.Rv - constants.Rd) * q
    return R
