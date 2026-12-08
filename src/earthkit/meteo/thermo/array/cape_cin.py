# (C) Copyright 2021 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

import dataclasses as dc

import numpy as np
from scipy import interpolate

from earthkit.meteo import thermo
from earthkit.meteo.constants import constants
from earthkit.meteo.thermo.array import es_comp

# Latent heat of sublimation as used in the IFS (RLSTT) [J/kg]
_LS = 2.8345e6


@dc.dataclass(frozen=True)
class ParcelLevel:
    """Pressure, temperature and height at a single key level.

    All arrays have the shape of the horizontal dimensions of the input
    (i.e. the vertical axis is absent).  Values are NaN where the level does
    not exist (e.g. no LFC in a stable profile).
    """

    p: np.ndarray
    """Pressure (Pa)."""
    t: np.ndarray
    """Temperature (K)."""
    zh_agl: np.ndarray
    """Geopotential height above ground level (m)."""


@dc.dataclass(frozen=True)
class ParcelOrigin:
    """Properties of the lifted parcel at its launch level.

    All arrays have the shape of the horizontal dimensions of the input.
    """

    p: np.ndarray
    """Pressure (Pa)."""
    t: np.ndarray
    """Temperature (K)."""
    q: np.ndarray
    """Specific humidity (kg/kg)."""
    zh_agl: np.ndarray
    """Geopotential height above ground level (m)."""


@dc.dataclass(frozen=True)
class ParcelPath:
    """Parcel ascent profile and diagnostic levels.

    Profile arrays (``zh_agl``, ``t``, ``p``, ``q``, ``tv``, ``tv_env``) have
    shape ``(n_levels, ...)`` where the levels are the input levels plus the
    surface. They are ordered by ascending pressure, i.e. from the top of the
    profile downwards, with levels below the ground (and missing levels) at the
    end as NaN. All profile arrays share the same ordering, so e.g. ``t`` can be
    plotted against ``p``. The parcel arrays ``t``, ``q`` and ``tv`` are also
    NaN at the levels below the parcel origin, which for an elevated origin lie
    in the middle of the array, so mask them when plotting.

    The key diagnostic levels (``lcl``, ``lfc``, ``el``) and the parcel
    ``origin`` have shape ``(...)`` (horizontal dimensions only) so that the
    object is self-contained for skew-T / parcel-path plots.
    """

    # Profile arrays — shape (n_levels, ...)
    zh_agl: np.ndarray
    """Geopotential height above ground level (m)."""
    t: np.ndarray
    """Parcel temperature (K)."""
    p: np.ndarray
    """Pressure (Pa)."""
    q: np.ndarray
    """Parcel specific humidity (kg/kg)."""
    tv: np.ndarray
    """Parcel virtual temperature (K)."""
    tv_env: np.ndarray
    """Environment virtual temperature (K)."""

    # Key levels — shape (...) i.e. horizontal dims only
    lcl: ParcelLevel
    """Lifted Condensation Level."""
    lfc: ParcelLevel
    """Level of Free Convection (NaN where no convection)."""
    el: ParcelLevel
    """Equilibrium Level (NaN where no convection)."""

    # Parcel origin
    origin: ParcelOrigin
    """Parcel properties at the launch level."""


def _ept_from_mixing_ratio(t, p, r, method="bolton43"):
    specific_humidity = thermo.specific_humidity_from_mixing_ratio(r)
    return thermo.ept_from_specific_humidity(t, specific_humidity, p, method=method)


def _where_is_param_zero(level, p, param):
    """Linearly interpolate ``p`` to the level at which ``param`` crosses zero.

    Arrays are ordered with ASCENDING pressure, i.e. index 0 is the top of the
    profile and the index increases downwards.

    ``level`` is the index of the LOWER end of the bracketing pair: the zero
    crossing must lie between ``level - 1`` (above) and ``level`` (below).
    Callers that identify the level on the *upper* side of the crossing must
    therefore pass ``level + 1``. If the pair does not straddle zero the result
    is an extrapolation rather than an interpolation.
    """
    n_levels = p.shape[0]

    level = np.clip(level, 1, n_levels - 1)

    p_below = np.take_along_axis(p, level[None], axis=0).squeeze(0)
    p_above = np.take_along_axis(p, (level - 1)[None], axis=0).squeeze(0)
    param_below = np.take_along_axis(param, level[None], axis=0).squeeze(0)
    param_above = np.take_along_axis(param, (level - 1)[None], axis=0).squeeze(0)

    result = p_above + ((-param_above) / (param_below - param_above)) * (p_below - p_above)

    return result


def _vertical_weighted_mean(p, param, p_bottom, p_top):
    """
    Pressure-weighted mean for ASCENDING pressure.

    p[0, :]  = top / low pressure
    p[-1, :] = bottom / high pressure

    p_bottom > p_top
    """
    p = np.asarray(p)
    param = np.asarray(param)

    p_bottom = np.asarray(p_bottom)
    p_top = np.asarray(p_top)

    # Layer endpoints for ascending p
    p0 = p[:-1]  # upper / lower-pressure side of layer
    p1 = p[1:]  # lower / higher-pressure side of layer

    dp = p1 - p0  # positive for valid ascending layers

    valid = np.isfinite(dp) & (dp > 0.0)

    # Layer-mean parameter
    layer_param = 0.5 * (param[1:] + param[:-1])

    pb = np.expand_dims(p_bottom, 0)
    pt = np.expand_dims(p_top, 0)

    b = np.zeros_like(dp, dtype=float)
    c = np.zeros_like(dp, dtype=float)

    # Ascending-p equivalent of your original weighting
    np.divide(pb - p0, dp, out=b, where=valid)
    np.divide(p1 - pt, dp, out=c, where=valid)

    b = np.clip(b, 0.0, 1.0)
    c = np.clip(c, 0.0, 1.0)

    weights = b * c * dp
    weights[~valid] = 0.0

    sum_of_weights = np.nansum(weights, axis=0)
    sum_of_weights[sum_of_weights == 0.0] = np.nan

    weightedmean = np.nansum(weights * layer_param, axis=0) / sum_of_weights

    return weightedmean


def _lfc_index(z, b, z_lcl, min_depth=1000.0, threshold=0.0):
    """
    LFC index for DESCENDING z.

    z     : (n_levels, n_profiles), descending with index
            z[0, :] high/top, z[-1, :] low/surface
    b     : (n_levels, n_profiles), buoyancy
    z_lcl : (n_profiles,), LCL height
    min_depth : required contiguous buoyant depth in metres
    threshold : buoyancy threshold

    Returns the index of the BASE of the buoyant layer, i.e. the last buoyant
    level going downwards, so the LFC itself lies between that index and the
    one below it. Returns -1 where no LFC exists.
    """
    n_levels = b.shape[0]

    # Above LCL and positively buoyant
    is_buoyant = (z >= z_lcl[None]) & (b > threshold)

    # contig_depth[i] = depth of contiguous buoyant layer above level i
    contig_depth = np.zeros_like(b, dtype=float)

    # Start near the top and move downward.
    # For descending z, thickness between level i-1 and i is z[i-1] - z[i].
    for i in range(1, n_levels):
        dz = z[i - 1] - z[i]  # positive for descending z

        contig_depth[i] = np.where(is_buoyant[i], contig_depth[i - 1] + dz, 0.0)

    has_deep_buoyancy = contig_depth >= min_depth

    exists = np.any(has_deep_buoyancy, axis=0)

    # For descending z, surface is at high index.
    # LFC = lowest/base index of sufficiently deep buoyant layer
    idx_lfc = n_levels - 1 - np.argmax(has_deep_buoyancy[::-1], axis=0)

    # Sentinel for profiles without an LFC
    idx_lfc = np.where(exists, idx_lfc, -1)

    return idx_lfc


def _moist_ascent_lookup_table(ept_method):
    def dt_dp_moist(t_parcel, p):
        # moist adiabatic gradient according to Emanuel, 1995 (Eq. 4.7.3) ignoring liquid and solid water,
        # i.e. r_l = 0 and r_t = r
        es_parcel = thermo.saturation_vapour_pressure(t_parcel, phase="water")
        r_parcel = constants.epsilon * es_parcel / (p - es_parcel)

        dlv_dt = constants.c_pv - constants.c_l
        lv = constants.Lv + dlv_dt * (t_parcel - constants.T0)

        # Terms from Emanuel, 1995 (Eq. 4.7.3)
        a_prefactor = (
            -(constants.g / constants.c_pd) * (1 + r_parcel) / (1 + r_parcel * (constants.c_pv / constants.c_pd))
        )
        b_factor = 1 + (lv * r_parcel) / (constants.Rd * t_parcel)
        c_term = lv * lv * r_parcel * (1 + r_parcel / constants.epsilon)
        d_term = constants.Rv * np.power(t_parcel, 2) * (constants.c_pd + r_parcel * constants.c_pv)
        dt_dz = a_prefactor * b_factor / (1 + (c_term / d_term))

        t_v = thermo.virtual_temperature(t_parcel, thermo.specific_humidity_from_mixing_ratio(r_parcel))
        dz_dp = -(constants.Rd * t_v) / (p * constants.g)
        return dt_dz * dz_dp

    p_max = 110000
    p_min = 1000

    t_initial = np.arange(180, 320, 2)
    es_initial = thermo.saturation_vapour_pressure(t_initial, phase="water")
    r_initial = constants.epsilon * (es_initial / (p_max - es_initial))
    theta_ep_range = _ept_from_mixing_ratio(t_initial, p_max, r_initial, method=ept_method)

    pressure_levels = np.arange(p_max, p_min, -100)

    t_lookup = np.empty((pressure_levels.shape[0], t_initial.shape[0]))
    r_lookup = np.empty((pressure_levels.shape[0], r_initial.shape[0]))

    t_lookup[0, :] = t_initial
    r_lookup[0, :] = r_initial

    for level in range(1, pressure_levels.shape[0]):
        p_mid = (pressure_levels[level - 1] + pressure_levels[level]) / 2
        dp = pressure_levels[level] - pressure_levels[level - 1]
        t_lookup[level, :] = t_lookup[level - 1, :] + dt_dp_moist(t_lookup[level - 1, :], p_mid) * dp
        es_level = thermo.saturation_vapour_pressure(t_lookup[level, :], phase="water")
        r_lookup[level, :] = constants.epsilon * es_level / (pressure_levels[level] - es_level)

    t_lookup = t_lookup[::-10, :]
    pressure_levels = pressure_levels[::-10]

    return {"temperature": t_lookup, "theta_ep": theta_ep_range, "pressure": pressure_levels}


def _liquid_fraction(t):
    """Liquid fraction of the condensate in the IFS convection scheme (FOEALFCU).

    1 above 0 °C, 0 below -23 °C and quadratic in between.
    """
    return np.square((np.clip(t, es_comp.TI, es_comp.T0) - es_comp.TI) / (es_comp.T0 - es_comp.TI))


def _saturation_adjustment(p, t, q):
    """Isobaric saturation adjustment as in the IFS convection scheme (CUADJTQ, KCALL=1).

    Two Newton iterations with condensation only, for saturation over a mixture
    of water and ice (see :func:`_liquid_fraction`). Uses constant latent heats
    of vaporisation and sublimation, as in the IFS.

    Returns the adjusted temperature (K) and specific humidity (kg/kg).
    """
    rv_over_rd_minus_one = constants.Rv / constants.Rd - 1.0
    # Factors of (L / c_p) dq_sat/dT from the IFS saturation vapour pressure formulas
    dqsat_dt_factor_water = es_comp.C3W * (es_comp.T0 - es_comp.C4W) * constants.Lv / constants.c_pd
    dqsat_dt_factor_ice = es_comp.C3I * (es_comp.T0 - es_comp.C4I) * _LS / constants.c_pd

    condensate_first_step = None
    for _ in range(2):
        liquid_fraction = _liquid_fraction(t)
        q_sat = np.minimum(0.5, constants.epsilon * thermo.saturation_vapour_pressure(t, phase="mixed") / p)
        q_sat_correction = 1.0 - rv_over_rd_minus_one * q_sat
        dqsat_dt = liquid_fraction * dqsat_dt_factor_water / np.square(t - es_comp.C4W) + (
            1.0 - liquid_fraction
        ) * dqsat_dt_factor_ice / np.square(t - es_comp.C4I)
        condensate = (q * q_sat_correction**2 - q_sat * q_sat_correction) / (q_sat_correction**2 + q_sat * dqsat_dt)
        if condensate_first_step is None:
            # Condensation only: a subsaturated parcel is left unchanged
            condensate = np.maximum(condensate, 0.0)
            condensate_first_step = condensate
        else:
            condensate = np.where(condensate_first_step == 0.0, 0.0, condensate)
        latent_heat = liquid_fraction * constants.Lv + (1.0 - liquid_fraction) * _LS
        t = t + latent_heat / constants.c_pd * condensate
        q = q - condensate
    return t, q


def _lift_parcel_emanuel(p, p_start, t_start, q_start, p_lcl, ept_method):
    """Dry adiabatic ascent to the LCL, then pseudo-adiabatic ascent along the
    moist adiabats of :func:`_moist_ascent_lookup_table`, with saturation over water.

    ``p`` has shape ``(n_levels, ...)`` with ASCENDING pressure (index 0 is the
    top) and NaN levels at the end. Returns the parcel temperature and specific
    humidity on the levels of ``p``, NaN below the parcel origin.
    """
    theta_parcel = thermo.potential_temperature(t_start, p_start)
    theta_ep_parcel = thermo.ept_from_specific_humidity(t_start, q_start, p_start, method=ept_method)

    lookup_table = _moist_ascent_lookup_table(ept_method)
    t_interp = interpolate.RegularGridInterpolator(
        (lookup_table["theta_ep"], lookup_table["pressure"]),
        lookup_table["temperature"].T,
        method="linear",
        bounds_error=False,
        fill_value=np.nan,
    )
    theta_ep_points = np.broadcast_to(theta_ep_parcel, p.shape)
    t_parcel = t_interp(np.stack([theta_ep_points.ravel(), p.ravel()], axis=-1)).reshape(p.shape)
    q_parcel = np.full(p.shape, np.nan)

    # Moist adiabatic ascent above the LCL: the parcel is saturated
    above_lcl = p < p_lcl[None]
    q_parcel[above_lcl] = thermo.saturation_specific_humidity(t_parcel[above_lcl], p[above_lcl], phase="water")

    t_parcel[p > p_start[None]] = np.nan

    # Dry adiabatic ascent to the LCL: specific humidity is conserved
    below_lcl = (p > p_lcl[None]) & (p <= p_start[None])
    t_dry = thermo.temperature_from_potential_temperature(theta_parcel[None], p)
    t_parcel[below_lcl] = t_dry[below_lcl]
    q_parcel[below_lcl] = np.broadcast_to(q_start[None], p.shape)[below_lcl]

    return t_parcel, q_parcel


def _lift_parcel_ifs(p, p_start, t_start, q_start, max_dp=1000.0):
    """Parcel ascent as in the IFS CAPE/CIN diagnostics (CUANCAPE2).

    Between two levels the parcel is lifted at constant potential temperature
    and then saturation-adjusted with :func:`_saturation_adjustment`; the
    condensate falls out at once. Layers thicker than ``max_dp`` (Pa) are split
    into equal steps in log-pressure.

    ``p`` has shape ``(n_levels, ...)`` with ASCENDING pressure (index 0 is the
    top) and NaN levels at the end. Returns the parcel temperature and specific
    humidity on the levels of ``p``, NaN below the parcel origin.
    """
    n_levels = p.shape[0]
    t_parcel = np.full(p.shape, np.nan)
    q_parcel = np.full(p.shape, np.nan)

    # Lowest level at or above the parcel origin
    at_or_above_start = p <= p_start[None]
    has_start = at_or_above_start.any(axis=0)
    idx_start = np.where(has_start, n_levels - 1 - np.argmax(at_or_above_start[::-1], axis=0), -1)

    p_prev = np.array(p_start, dtype=float)
    t_prev = np.array(t_start, dtype=float)
    q_prev = np.array(q_start, dtype=float)

    # Lift level by level from the bottom (high index) to the top
    for level in range(n_levels - 1, -1, -1):
        active = (level <= idx_start) & np.isfinite(p[level])
        if not active.any():
            continue

        p_top = p[level][active]
        log_p_bottom = np.log(p_prev[active])
        log_p_top = np.log(p_top)
        n_substeps = max(1, int(np.ceil(np.max(p_prev[active] - p_top) / max_dp)))
        t_step, q_step = t_prev[active], q_prev[active]
        for step in range(1, n_substeps + 1):
            # Dry step at constant potential temperature, then saturation adjustment
            t_step = t_step * np.exp(constants.kappa * (log_p_top - log_p_bottom) / n_substeps)
            p_step = np.exp(log_p_bottom + (log_p_top - log_p_bottom) * step / n_substeps)
            t_step, q_step = _saturation_adjustment(p_step, t_step, q_step)

        p_prev[active] = p_top
        t_prev[active] = t_step
        q_prev[active] = q_step
        t_parcel[level][active] = t_step
        q_parcel[level][active] = q_step

    return t_parcel, q_parcel


_VALID_EXTRA_OUTPUTS = frozenset(["lcl", "lfc", "el", "parcel", "parcel_path"])
_VALID_LIFT_METHODS = frozenset(["emanuel", "ifs"])


@dc.dataclass(frozen=True)
class _CapeCinResult:
    """Internal container for the full set of CAPE/CIN computation outputs.

    Wrappers consume this to assemble the (cape, cin) tuple plus any requested
    ``extra_outputs`` dict.
    """

    cape: np.ndarray
    cin: np.ndarray
    lcl: "ParcelLevel"
    lfc: "ParcelLevel"
    el: "ParcelLevel"
    origin: "ParcelOrigin"
    parcel_path: "ParcelPath"


class _CapeCinComp:
    def __init__(
        self,
        lcl_method="davies",
        ept_method="bolton43",
        lift_method="emanuel",
    ):
        if lift_method not in _VALID_LIFT_METHODS:
            raise ValueError(f"Invalid lift_method={lift_method!r}. Allowed values are: {sorted(_VALID_LIFT_METHODS)}")
        self.lcl_method = lcl_method
        self.ept_method = ept_method
        self.lift_method = lift_method

    def _lifted_condensation_level_from_specific_humidity(self, t_departure, p_departure, q_departure):
        dewpoint = thermo.dewpoint_from_specific_humidity(q_departure, p_departure)
        t_LCL, p_LCL = thermo.lcl(t_departure, dewpoint, p_departure, method=self.lcl_method)
        return p_LCL, t_LCL

    def _lift_parcel(self, p_start, t_start, q_start, p, t, q, zh_agl):
        p_lcl, t_lcl = self._lifted_condensation_level_from_specific_humidity(t_start, p_start, q_start)
        cond = (p <= p_start[None, :]) & (p <= p_lcl[None, :])

        has_lcl = cond.any(axis=0)

        # Index of the last level at or above the LCL (p ascends with index, so
        # the index increases downwards).
        idx_lcl_level = np.where(
            has_lcl,
            p.shape[0] - 1 - np.argmax(cond[::-1], axis=0),
            -1,
        )
        # The LCL lies between that level and the one below it, and
        # ``_where_is_param_zero`` expects the lower end of the bracket.
        idx_below_lcl = np.clip(idx_lcl_level + 1, 0, p.shape[0] - 1)
        z_lcl = _where_is_param_zero(idx_below_lcl, zh_agl, p - p_lcl)

        # Where the LCL coincides with the lowest valid level (e.g. a saturated
        # parcel) there is no level below it to interpolate against, so take the
        # height of that level itself. ``~(... > ...)`` also catches NaN, i.e. a
        # sub-ground level below the LCL.
        p_below_lcl = np.take_along_axis(p, idx_below_lcl[None], axis=0).squeeze(0)
        z_at_lcl_level = np.take_along_axis(zh_agl, np.maximum(idx_lcl_level, 0)[None], axis=0).squeeze(0)
        lcl_at_level = has_lcl & ~(p_below_lcl > p_lcl)
        z_lcl[lcl_at_level] = z_at_lcl_level[lcl_at_level]

        if self.lift_method == "ifs":
            t_parcel, q_parcel = _lift_parcel_ifs(p, p_start, t_start, q_start)
        else:
            t_parcel, q_parcel = _lift_parcel_emanuel(p, p_start, t_start, q_start, p_lcl, self.ept_method)

        # Calculate buoyancy
        tv_env = thermo.virtual_temperature(t, q)
        tv_parcel = thermo.virtual_temperature(t_parcel, q_parcel)
        dtv = tv_parcel - tv_env
        buoyancy = dtv / tv_env

        # Level of Free Convection (LFC)
        # ---------------------------------
        # LFC is calculated assuming by default min_depths of the layer with positive buoyancy,
        # threshold=0.1 K for buoyancy;
        # min_depth and threshold could be changes as they are arguments of LFC_index func.
        # min_depth and threshold parameters are determined to avoid fake LFC selection
        # due to shallow buoyant layers or numerical errors.

        # ``_lfc_index`` returns the base of the buoyant layer, so the LFC lies
        # between that level and the one below it, which is the bracket
        # ``_where_is_param_zero`` expects.
        idx_lfc_level = _lfc_index(zh_agl, dtv, z_lcl)
        idx_below_lfc = np.clip(idx_lfc_level + 1, 0, p.shape[0] - 1)
        no_lfc = idx_lfc_level == -1

        p_lfc = _where_is_param_zero(idx_below_lfc, p, dtv)
        z_lfc = _where_is_param_zero(idx_below_lfc, zh_agl, dtv)

        p_lfc[no_lfc] = np.nan
        z_lfc[no_lfc] = np.nan

        # ``_lfc_index`` only considers levels above the LCL, so the base of the
        # buoyant layer may be the LCL cut-off rather than a genuine change of sign
        # in the buoyancy. In that case the parcel is already buoyant below the LCL
        # and the LFC is reported at the LCL instead. ``~(... <= 0)`` also catches
        # NaN, i.e. a sub-ground level below the base of the layer.
        dtv_below_lfc = np.take_along_axis(dtv, idx_below_lfc[None], axis=0).squeeze(0)
        lfc_at_lcl = ~no_lfc & ~(dtv_below_lfc <= 0.0)
        z_lfc[lfc_at_lcl] = z_lcl[lfc_at_lcl]
        p_lfc[lfc_at_lcl] = p_lcl[lfc_at_lcl]

        # Temperatures at LFC: interpolate t_parcel to where dtv crosses zero
        t_lfc = _where_is_param_zero(idx_below_lfc, t_parcel, dtv)
        t_lfc[no_lfc] = np.nan
        t_lfc[lfc_at_lcl] = t_lcl[lfc_at_lcl]

        # Equilibrium Level (EL)
        # -------------------------
        # The EL is the top of the buoyant layer. Since the index increases
        # downwards, the topmost buoyant level is the first one with dtv > 0 and
        # the crossing lies just above it, which is the bracket
        # ``_where_is_param_zero`` expects.
        el_level = np.argmax(dtv > 0, axis=0)
        # ``el_level == 0`` means either that no level is buoyant at all or that
        # the top of the profile is still buoyant, i.e. the EL is above the domain;
        # neither yields an EL. Without an LFC there is no convection either.
        no_el = no_lfc | (el_level == 0)

        z_el = _where_is_param_zero(el_level, zh_agl, dtv)
        p_el = _where_is_param_zero(el_level, p, dtv)
        # Temperature at EL: interpolate t_parcel to where dtv crosses zero
        t_el = _where_is_param_zero(el_level, t_parcel, dtv)

        z_el[no_el] = np.nan
        p_el[no_el] = np.nan
        t_el[no_el] = np.nan

        return (
            buoyancy,
            p_lcl,
            z_lcl,
            t_lcl,
            p_lfc,
            z_lfc,
            t_lfc,
            p_el,
            z_el,
            t_el,
            t_parcel,
            q_parcel,
            tv_parcel,
            tv_env,
        )

    def _sort_pressure_levels(self, p, t, q, zh):
        # NaN values (sub-ground levels) should sort to the end (treated as infinity)
        p_sort_key = np.where(np.isnan(p), np.inf, p)
        is_sorted = (np.diff(p_sort_key, axis=0) >= 0).all()
        if not is_sorted:
            sorted_inds = np.argsort(p_sort_key, axis=0, kind="stable")
            p = np.take_along_axis(p, sorted_inds, axis=0)
            t = np.take_along_axis(t, sorted_inds, axis=0)
            q = np.take_along_axis(q, sorted_inds, axis=0)
            zh = np.take_along_axis(zh, sorted_inds, axis=0)
        return p, t, q, zh

    def _integrate_buoyancy(self, buoyancy, p, zh_agl, p_lfc):
        """Trapezoidal integration of buoyancy to compute CAPE and CIN."""
        layer_thickness = -np.diff(zh_agl, axis=0)
        dcape = constants.g * ((buoyancy[:-1] + buoyancy[1:]) / 2) * layer_thickness
        dcin = np.copy(dcape)

        # Include the slice that straddles the LFC in the integration for CAPE and CIN
        reaches_above_lfc = p[:-1] <= p_lfc[None]
        reaches_below_lfc = p[1:] > p_lfc[None]

        dcape[dcape < 0] = 0
        dcape[~reaches_above_lfc] = 0
        cape = np.nansum(dcape, axis=0)
        cape[np.isnan(p_lfc)] = 0

        dcin[dcin > 0] = 0
        dcin[~reaches_below_lfc] = 0

        cin = -np.nansum(dcin, axis=0)
        pos_cape = cape > 0
        cin[~pos_cape] = 0
        return cape, cin

    def _determine_parcel(self, p, zh_agl, t, q, p_sfc, t_sfc, q_sfc):
        raise NotImplementedError("This method should be implemented in the subclass")

    def _cape_cin(self, p, zh, t, q, p_sfc, t_sfc, q_sfc, zh_sfc, allow_nans=True):
        # Profile arrays have shape (n_pressure_levels, ...) with the vertical axis
        # as axis=0. Surface arrays have the horizontal-only shape (...). Internally
        # the surface is concatenated as an additional level.
        p = np.concatenate([p_sfc[None], p], axis=0)
        zh = np.concatenate([zh_sfc[None], zh], axis=0)
        t = np.concatenate([t_sfc[None], t], axis=0)
        q = np.concatenate([q_sfc[None], q], axis=0)

        # Identify subground levels using height
        subground = (zh < zh_sfc[None, ...]) | np.isnan(zh)

        # Detect bad-data NaN: NaN at above-ground grid positions or NaN in the surface inputs.
        #    NaN at subground positions (which may already be present in the input) is expected
        #    and should NOT be treated as bad data.
        nan_in_grid = np.isnan(p) | np.isnan(t) | np.isnan(q) | np.isnan(zh)
        bad_data_in_grid = nan_in_grid & ~subground
        bad_data_in_sfc = np.isnan(p_sfc) | np.isnan(t_sfc) | np.isnan(q_sfc) | np.isnan(zh_sfc)
        unexpected_nan = np.any(bad_data_in_grid, axis=0) | bad_data_in_sfc

        # Mask sub-ground levels to NaN so they are excluded from all computations
        p = np.where(subground, np.nan, p)
        t = np.where(subground, np.nan, t)
        q = np.where(subground, np.nan, q)
        zh = np.where(subground, np.nan, zh)

        # If NaNs are allowed, mask unexpected NaNs in the input arrays to NaN
        # This means that any level containing unexpected NaNs will be masked to NaN
        # and ignored in subsequent computations.
        if allow_nans and unexpected_nan.any():
            p = np.where(unexpected_nan[None, ...], np.nan, p)
            t = np.where(unexpected_nan[None, ...], np.nan, t)
            q = np.where(unexpected_nan[None, ...], np.nan, q)
            zh = np.where(unexpected_nan[None, ...], np.nan, zh)

        # Sort ascending by pressure; NaN (sub-ground) levels sort to the end
        p, t, q, zh = self._sort_pressure_levels(p, t, q, zh)

        # Heights relative to the surface, i.e. above ground level (AGL)
        zh_agl = zh - zh_sfc[None]

        p_start, t_start, q_start, z_start = self._determine_parcel(p, zh_agl, t, q, p_sfc, t_sfc, q_sfc)

        buoyancy, p_lcl, z_lcl, t_lcl, p_lfc, z_lfc, t_lfc, p_el, z_el, t_el, t_parcel, q_parcel, tv_parcel, tv_env = (
            self._lift_parcel(p_start, t_start, q_start, p, t, q, zh_agl)
        )
        cape, cin = self._integrate_buoyancy(buoyancy, p, zh_agl, p_lfc)

        # If NaNs are not allowed in the input arrays, set the output to NaN in all locations
        # where unexpected NaNs were found in any level of the input arrays.
        if not allow_nans:
            cape[unexpected_nan] = np.nan
            cin[unexpected_nan] = np.nan
        else:
            # Even if NaNs are allowed, mask locations to NaN where all levels contain unexpected NaNs.
            all_levels_nan = np.all(nan_in_grid, axis=0)
            cape[all_levels_nan] = np.nan
            cin[all_levels_nan] = np.nan

        # TODO include LI calculation here and add to extra outputs if requested

        lcl = ParcelLevel(p=p_lcl, t=t_lcl, zh_agl=z_lcl)
        lfc = ParcelLevel(p=p_lfc, t=t_lfc, zh_agl=z_lfc)
        el = ParcelLevel(p=p_el, t=t_el, zh_agl=z_el)
        origin = ParcelOrigin(p=p_start, t=t_start, q=q_start, zh_agl=z_start)
        parcel_path = ParcelPath(
            zh_agl=zh_agl,
            t=t_parcel,
            p=p,
            q=q_parcel,
            tv=tv_parcel,
            tv_env=tv_env,
            lcl=lcl,
            lfc=lfc,
            el=el,
            origin=origin,
        )

        return _CapeCinResult(
            cape=cape,
            cin=cin,
            lcl=lcl,
            lfc=lfc,
            el=el,
            origin=origin,
            parcel_path=parcel_path,
        )


class _CapeCinSurface(_CapeCinComp):
    def _determine_parcel(self, p, zh_agl, t, q, p_sfc, t_sfc, q_sfc):
        z_sfc = np.zeros_like(p_sfc)
        return p_sfc, t_sfc, q_sfc, z_sfc


class _CapeCinMixed(_CapeCinComp):
    def __init__(self, layer_depth=5000.0, lcl_method="davies", ept_method="bolton43", lift_method="emanuel"):
        super().__init__(lcl_method=lcl_method, ept_method=ept_method, lift_method=lift_method)
        self.layer_depth = layer_depth

    def _determine_parcel(self, p, zh_agl, t, q, p_sfc, t_sfc, q_sfc):
        """Compute the mixed-layer parcel by pressure-weighted averaging over
        the bottom ``layer_depth`` Pa of the column.
        """
        p_bottom = p_sfc
        z_sfc = np.zeros_like(p_sfc)
        theta = thermo.potential_temperature(t, p)

        theta_mean = _vertical_weighted_mean(p, theta, p_bottom, p_bottom - self.layer_depth)
        t_mixed = thermo.temperature_from_potential_temperature(theta_mean, p_bottom)
        q_mixed = _vertical_weighted_mean(p, q, p_bottom, p_bottom - self.layer_depth)

        return p_bottom, t_mixed, q_mixed, z_sfc


class _CapeCinMostUnstable(_CapeCinComp):
    def __init__(
        self,
        exclude_surface_layer=False,
        max_search_height=3000.0,
        lcl_method="davies",
        ept_method="bolton43",
    ):
        super().__init__(lcl_method=lcl_method, ept_method=ept_method)
        self.exclude_surface_layer = exclude_surface_layer
        self.max_search_height = max_search_height

    def _determine_parcel(self, p, zh_agl, t, q, p_sfc, t_sfc, q_sfc):
        theta_ep_env = thermo.ept_from_specific_humidity(t, q, p, method=self.ept_method)

        # Mask out levels outside the search range
        condition = zh_agl > self.max_search_height
        if self.exclude_surface_layer:
            # ``zh_agl == 0`` corresponds to the surface parcel that
            # was concatenated at the bottom of the column.
            condition = condition | (zh_agl <= 0)
        theta_ep_copy = np.copy(theta_ep_env)
        theta_ep_copy[condition] = np.nan

        theta_ep_safe = np.where(np.isnan(theta_ep_copy), -np.inf, theta_ep_copy)
        level_max_theta_ep = np.argmax(theta_ep_safe, axis=0)

        t_start = np.take_along_axis(t, level_max_theta_ep[None], axis=0).squeeze(0)
        p_start = np.take_along_axis(p, level_max_theta_ep[None], axis=0).squeeze(0)
        q_start = np.take_along_axis(q, level_max_theta_ep[None], axis=0).squeeze(0)
        z_start = np.take_along_axis(zh_agl, level_max_theta_ep[None], axis=0).squeeze(0)

        return p_start, t_start, q_start, z_start


def _validate_extra_outputs(extra_outputs):
    if extra_outputs is None:
        return ()
    unknown = set(extra_outputs) - _VALID_EXTRA_OUTPUTS
    if unknown:
        raise ValueError(
            f"Invalid extra_outputs keys: {sorted(unknown)}. Allowed values are: {sorted(_VALID_EXTRA_OUTPUTS)}"
        )
    return tuple(extra_outputs)


def _normalise_vertical_axis(vertical_axis, ndim):
    if vertical_axis == -1:
        vertical_axis = ndim - 1
    if vertical_axis < 0 or vertical_axis >= ndim:
        raise ValueError(f"Invalid vertical_axis {vertical_axis} for input arrays with {ndim} dimensions")
    return vertical_axis


def _squeeze_level(lev):
    """Squeeze the single horizontal dimension from a ParcelLevel with shape (1,) fields."""
    return ParcelLevel(
        p=lev.p.squeeze(axis=0),
        t=lev.t.squeeze(axis=0),
        zh_agl=lev.zh_agl.squeeze(axis=0),
    )


def _squeeze_origin(origin):
    """Squeeze the single horizontal dimension from a ParcelOrigin with shape (1,) fields."""
    return ParcelOrigin(
        p=origin.p.squeeze(axis=0),
        t=origin.t.squeeze(axis=0),
        q=origin.q.squeeze(axis=0),
        zh_agl=origin.zh_agl.squeeze(axis=0),
    )


def _assemble_extras(result, extra_outputs, vertical_axis, *, is_profile=False):
    """Build the ``extras`` dict from the internal result.

    The ``parcel_path`` profile arrays are swapped back to the caller's
    ``vertical_axis`` layout if needed.  When ``is_profile`` is True all
    horizontal dimensions (size 1) are squeezed away so that the caller
    receives 0-D scalar arrays for key levels and 1-D arrays for profiles.
    """
    extras = {}
    for key in extra_outputs:
        if key == "lcl":
            lev = result.lcl
            extras["lcl"] = _squeeze_level(lev) if is_profile else lev
        elif key == "lfc":
            lev = result.lfc
            extras["lfc"] = _squeeze_level(lev) if is_profile else lev
        elif key == "el":
            lev = result.el
            extras["el"] = _squeeze_level(lev) if is_profile else lev
        elif key == "parcel":
            origin = result.origin
            extras["parcel"] = _squeeze_origin(origin) if is_profile else origin
        elif key == "parcel_path":
            path = result.parcel_path
            if vertical_axis != 0:
                path = ParcelPath(
                    zh_agl=np.swapaxes(path.zh_agl, 0, vertical_axis),
                    t=np.swapaxes(path.t, 0, vertical_axis),
                    p=np.swapaxes(path.p, 0, vertical_axis),
                    q=np.swapaxes(path.q, 0, vertical_axis),
                    tv=np.swapaxes(path.tv, 0, vertical_axis),
                    tv_env=np.swapaxes(path.tv_env, 0, vertical_axis),
                    lcl=path.lcl,
                    lfc=path.lfc,
                    el=path.el,
                    origin=path.origin,
                )
            if is_profile:
                path = ParcelPath(
                    zh_agl=path.zh_agl.squeeze(axis=-1),
                    t=path.t.squeeze(axis=-1),
                    p=path.p.squeeze(axis=-1),
                    q=path.q.squeeze(axis=-1),
                    tv=path.tv.squeeze(axis=-1),
                    tv_env=path.tv_env.squeeze(axis=-1),
                    lcl=_squeeze_level(path.lcl),
                    lfc=_squeeze_level(path.lfc),
                    el=_squeeze_level(path.el),
                    origin=_squeeze_origin(path.origin),
                )
            extras["parcel_path"] = path
    return extras


def _run_cape_cin(comp, p, t, q, zh, p_sfc, t_sfc, q_sfc, zh_sfc, *, extra_outputs, vertical_axis, allow_nans):
    """Run a ``_CapeCinComp`` over the input arrays.

    Handles validation of ``extra_outputs``, ``vertical_axis`` reshaping of
    profile inputs/outputs, and surface array coercion. Returns either
    ``(cape, cin)`` or ``(cape, cin, extras)`` depending on ``extra_outputs``.

    When ``p`` is 1-D (a single vertical profile) the function automatically
    expands it to shape ``(nz, 1)`` internally and squeezes the trailing
    horizontal dimension back out of all outputs before returning, so that
    ``cape`` and ``cin`` are 0-D arrays and ``ParcelLevel``/``ParcelOrigin``
    fields are likewise 0-D.  Surface inputs must then be scalar or
    1-element arrays.
    """
    extra_outputs = _validate_extra_outputs(extra_outputs)

    p = np.asarray(p, dtype=float)
    t = np.asarray(t, dtype=float)
    q = np.asarray(q, dtype=float)
    zh = np.asarray(zh, dtype=float)

    p_sfc = np.asarray(p_sfc, dtype=float)
    t_sfc = np.asarray(t_sfc, dtype=float)
    q_sfc = np.asarray(q_sfc, dtype=float)
    zh_sfc = np.asarray(zh_sfc, dtype=float)

    # Validate that all profile arrays share the same shape.
    if not (t.shape == p.shape and q.shape == p.shape and zh.shape == p.shape):
        raise ValueError(
            f"Profile arrays p, t, q, zh must all have the same shape; "
            f"got p={p.shape}, t={t.shape}, q={q.shape}, zh={zh.shape}"
        )

    # Detect a single-profile (1-D) input before any axis manipulation.
    is_profile = p.ndim == 1
    if is_profile:
        if vertical_axis != 0:
            raise ValueError("vertical_axis must be 0 (or omitted) when profile inputs are 1-D")
        for name, arr in [("p_sfc", p_sfc), ("t_sfc", t_sfc), ("q_sfc", q_sfc), ("zh_sfc", zh_sfc)]:
            if arr.ndim > 1 or (arr.ndim == 1 and arr.size != 1):
                raise ValueError(
                    f"When profile inputs are 1-D, surface array '{name}' must be a scalar "
                    f"or 1-element array; got shape {arr.shape}"
                )
        # Expand to (nz, 1) / (1,) so the rest of the code sees a single-column grid.
        p = p[:, None]
        t = t[:, None]
        q = q[:, None]
        zh = zh[:, None]
        p_sfc = p_sfc.reshape(1)
        t_sfc = t_sfc.reshape(1)
        q_sfc = q_sfc.reshape(1)
        zh_sfc = zh_sfc.reshape(1)

    if vertical_axis != 0:
        vertical_axis = _normalise_vertical_axis(vertical_axis, p.ndim)
        p = np.swapaxes(p, 0, vertical_axis)
        t = np.swapaxes(t, 0, vertical_axis)
        q = np.swapaxes(q, 0, vertical_axis)
        zh = np.swapaxes(zh, 0, vertical_axis)

    result = comp._cape_cin(p, zh, t, q, p_sfc, t_sfc, q_sfc, zh_sfc, allow_nans=allow_nans)

    cape = result.cape.squeeze(axis=0) if is_profile else result.cape
    cin = result.cin.squeeze(axis=0) if is_profile else result.cin

    if not extra_outputs:
        return cape, cin

    extras = _assemble_extras(result, extra_outputs, vertical_axis, is_profile=is_profile)
    return cape, cin, extras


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
    extra_outputs=None,
    vertical_axis=0,
    ept_method="bolton43",
    lcl_method="davies",
    allow_nans=True,
):
    r"""Compute CAPE and CIN for a parcel lifted from the surface.

    The parcel properties are taken directly from ``p_sfc``/``t_sfc``/``q_sfc``.

    Parameters
    ----------
    p : np.ndarray
        Pressure (Pa) on pressure levels. The vertical axis must be the first axis
        (axis=0) unless ``vertical_axis`` is set.
    t : np.ndarray
        Temperature (K) on pressure levels, same shape as ``p``.
    q : np.ndarray
        Specific humidity (kg/kg) on pressure levels, same shape as ``p``.
    zh : np.ndarray
        Geopotential height (m) on pressure levels, same shape as ``p``.
    p_sfc : np.ndarray
        Surface pressure (Pa), shape equal to the horizontal dimensions of ``p``.
        The surface is included as an additional level in the computation.
    t_sfc : np.ndarray
        Surface temperature (K), same horizontal shape as ``p_sfc``.
    q_sfc : np.ndarray
        Surface specific humidity (kg/kg), same horizontal shape as ``p_sfc``.
    zh_sfc : np.ndarray
        Surface geopotential height (m), same horizontal shape as ``p_sfc``.
        Used as the height reference: all profile heights are expressed relative
        to ``zh_sfc`` internally.
    extra_outputs : list of str, optional
        Optional diagnostics to compute and return as a third element. Allowed
        keys: ``"lcl"``, ``"lfc"``, ``"el"``, ``"parcel"``, ``"parcel_path"``.
        When ``None`` or empty the function returns only ``(cape, cin)``.
    vertical_axis : int, optional
        Axis of the input arrays that corresponds to the vertical dimension.
        Defaults to ``0``. ``-1`` may also be used to indicate the last axis.
        Surface arrays (``p_sfc``, ``t_sfc``, ``q_sfc``, ``zh_sfc``) have no
        vertical axis and are not affected by this parameter.
    ept_method : str, optional
        Method used to compute equivalent potential temperature. Passed to
        :func:`earthkit.meteo.thermo.array.ept_from_specific_humidity`.
        Defaults to ``"bolton43"``.
    lcl_method : str, optional
        Method used to compute the Lifted Condensation Level. Passed to
        :func:`earthkit.meteo.thermo.array.lcl`. Defaults to ``"davies"``.
    allow_nans : bool, optional
        If ``True``, allows NaNs in the input arrays, and ignores levels where
        NaNs are present in the input arrays for the computation.
        If ``False``, any NaNs in the input arrays will lead to a NaN result
        in the output at the corresponding locations. Defaults to ``True``.

    Returns
    -------
    cape : np.ndarray
        CAPE (J/kg), shape equal to the horizontal dimensions of the input arrays.
    cin : np.ndarray
        CIN (J/kg), shape equal to the horizontal dimensions of the input arrays.
    extras : dict, optional
        Only present when ``extra_outputs`` is non-empty.
    """
    comp = _CapeCinSurface(lcl_method=lcl_method, ept_method=ept_method)
    return _run_cape_cin(
        comp,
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
    layer_depth=5000.0,
    extra_outputs=None,
    vertical_axis=0,
    ept_method="bolton43",
    lcl_method="davies",
    lift_method="emanuel",
    allow_nans=True,
):
    r"""Compute CAPE and CIN for a parcel averaged over a mixed surface layer.

    The parcel temperature and specific humidity are pressure-weighted averages over
    the bottom ``layer_depth`` (Pa) of the column. The parcel is launched from
    the surface pressure.

    Parameters
    ----------
    p : np.ndarray
        Pressure (Pa) on pressure levels. The vertical axis must be the first axis
        (axis=0) unless ``vertical_axis`` is set.
    t : np.ndarray
        Temperature (K) on pressure levels, same shape as ``p``.
    q : np.ndarray
        Specific humidity (kg/kg) on pressure levels, same shape as ``p``.
    zh : np.ndarray
        Geopotential height (m) on pressure levels, same shape as ``p``.
    p_sfc : np.ndarray
        Surface pressure (Pa), shape equal to the horizontal dimensions of ``p``.
        The surface is included as an additional level in the computation.
    t_sfc : np.ndarray
        Surface temperature (K), same horizontal shape as ``p_sfc``.
    q_sfc : np.ndarray
        Surface specific humidity (kg/kg), same horizontal shape as ``p_sfc``.
    zh_sfc : np.ndarray
        Surface geopotential height (m), same horizontal shape as ``p_sfc``.
        Used as the height reference: all profile heights are expressed relative
        to ``zh_sfc`` internally.
    extra_outputs : list of str, optional
        Optional diagnostics to compute and return as a third element. Allowed
        keys: ``"lcl"``, ``"lfc"``, ``"el"``, ``"parcel"``, ``"parcel_path"``.
        When ``None`` or empty the function returns only ``(cape, cin)``.
    vertical_axis : int, optional
        Axis of the input arrays that corresponds to the vertical dimension.
        Defaults to ``0``. ``-1`` may also be used to indicate the last axis.
        Surface arrays (``p_sfc``, ``t_sfc``, ``q_sfc``, ``zh_sfc``) have no
        vertical axis and are not affected by this parameter.
    ept_method : str, optional
        Method used to compute equivalent potential temperature. Passed to
        :func:`earthkit.meteo.thermo.array.ept_from_specific_humidity`.
        Defaults to ``"bolton43"``.
    lcl_method : str, optional
        Method used to compute the Lifted Condensation Level. Passed to
        :func:`earthkit.meteo.thermo.array.lcl`. Defaults to ``"davies"``.
    layer_depth : float, optional
        Depth (Pa) of the layer over which the parcel is averaged. Defaults to
        ``5000`` Pa.
    lift_method : str, optional
        Method used to lift the parcel. Defaults to ``"emanuel"``.

        * ``"emanuel"``: dry adiabatic ascent to the LCL, then pseudo-adiabatic
          ascent along moist adiabats integrated from the lapse rate of Emanuel
          (1994), with saturation over water.
        * ``"ifs"``: the ascent of the IFS CAPE/CIN diagnostics (CUANCAPE2).
          Between two levels the parcel is lifted at constant potential
          temperature and then saturation-adjusted as in the IFS convection
          scheme (CUADJTQ), with saturation over a mixture of water and ice
          between 0 and -23 °C. The condensate falls out at once. Layers
          thicker than 10 hPa are split into equal sub-steps.
    allow_nans : bool, optional
        If ``True``, allows NaNs in the input arrays, and ignores levels where
        NaNs are present in the input arrays for the computation.
        If ``False``, any NaNs in the input arrays will lead to a NaN result
        in the output at the corresponding locations. Defaults to ``True``.

    Returns
    -------
    cape : np.ndarray
        CAPE (J/kg), shape equal to the horizontal dimensions of the input arrays.
    cin : np.ndarray
        CIN (J/kg), shape equal to the horizontal dimensions of the input arrays.
    extras : dict, optional
        Only present when ``extra_outputs`` is non-empty.
    """
    comp = _CapeCinMixed(layer_depth=layer_depth, lcl_method=lcl_method, ept_method=ept_method, lift_method=lift_method)
    return _run_cape_cin(
        comp,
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
    exclude_surface_layer=False,
    max_search_height=3000.0,
    extra_outputs=None,
    vertical_axis=0,
    ept_method="bolton43",
    lcl_method="davies",
    allow_nans=True,
):
    r"""Compute CAPE and CIN for the most-unstable parcel.

    The parcel is selected as the level (within ``[0, max_search_height]`` m
    above the surface) that maximises equivalent potential temperature.

    Parameters
    ----------
    p : np.ndarray
        Pressure (Pa) on pressure levels. The vertical axis must be the first axis
        (axis=0) unless ``vertical_axis`` is set.
    t : np.ndarray
        Temperature (K) on pressure levels, same shape as ``p``.
    q : np.ndarray
        Specific humidity (kg/kg) on pressure levels, same shape as ``p``.
    zh : np.ndarray
        Geopotential height (m) on pressure levels, same shape as ``p``.
    p_sfc : np.ndarray
        Surface pressure (Pa), shape equal to the horizontal dimensions of ``p``.
        The surface is included as an additional level in the computation.
    t_sfc : np.ndarray
        Surface temperature (K), same horizontal shape as ``p_sfc``.
    q_sfc : np.ndarray
        Surface specific humidity (kg/kg), same horizontal shape as ``p_sfc``.
    zh_sfc : np.ndarray
        Surface geopotential height (m), same horizontal shape as ``p_sfc``.
        Used as the height reference: all profile heights are expressed relative
        to ``zh_sfc`` internally.
    extra_outputs : list of str, optional
        Optional diagnostics to compute and return as a third element. Allowed
        keys: ``"lcl"``, ``"lfc"``, ``"el"``, ``"parcel"``, ``"parcel_path"``.
        When ``None`` or empty the function returns only ``(cape, cin)``.
    vertical_axis : int, optional
        Axis of the input arrays that corresponds to the vertical dimension.
        Defaults to ``0``. ``-1`` may also be used to indicate the last axis.
        Surface arrays (``p_sfc``, ``t_sfc``, ``q_sfc``, ``zh_sfc``) have no
        vertical axis and are not affected by this parameter.
    ept_method : str, optional
        Method used to compute equivalent potential temperature. Passed to
        :func:`earthkit.meteo.thermo.array.ept_from_specific_humidity`.
        Defaults to ``"bolton43"``.
    lcl_method : str, optional
        Method used to compute the Lifted Condensation Level. Passed to
        :func:`earthkit.meteo.thermo.array.lcl`. Defaults to ``"davies"``.
    exclude_surface_layer : bool, optional
        If ``True``, the surface parcel (i.e. the level at
        ``zh_agl == 0``) is excluded from the candidate set, so the selected
        parcel always lies above the surface. Defaults to ``False``.
    max_search_height : float, optional
        Upper bound (m above the surface) of the search range for the most
        unstable parcel. Defaults to ``3000`` m.
    allow_nans : bool, optional
        If ``True``, allows NaNs in the input arrays, and ignores levels where
        NaNs are present in the input arrays for the computation.
        If ``False``, any NaNs in the input arrays will lead to a NaN result
        in the output at the corresponding locations. Defaults to ``True``.

    Returns
    -------
    cape : np.ndarray
        CAPE (J/kg), shape equal to the horizontal dimensions of the input arrays.
    cin : np.ndarray
        CIN (J/kg), shape equal to the horizontal dimensions of the input arrays.
    extras : dict, optional
        Only present when ``extra_outputs`` is non-empty.
    """
    comp = _CapeCinMostUnstable(
        exclude_surface_layer=exclude_surface_layer,
        max_search_height=max_search_height,
        lcl_method=lcl_method,
        ept_method=ept_method,
    )
    return _run_cape_cin(
        comp,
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
        allow_nans=allow_nans,
    )
