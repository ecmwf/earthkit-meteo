# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

r"""Array backend for pressure and height on CF parametric vertical levels.

This module evaluates the six CF (Appendix D) atmosphere parametric vertical
coordinate formulas:

- ``atmosphere_ln_pressure_coordinate``: :math:`p = p_0 e^{-lev}`
- ``atmosphere_sigma_coordinate``: :math:`p = p_{top} + \sigma (p_s - p_{top})`
- ``atmosphere_hybrid_sigma_pressure_coordinate``: :math:`p = a p_0 + b p_s`
  (or :math:`p = ap + b p_s`)
- ``atmosphere_hybrid_sigma_ln_pressure_coordinate``:
  :math:`p = p_0 \eta (p_s / p_0)^b`
- ``atmosphere_hybrid_height_coordinate``: :math:`z = a + b\, orog`
- ``atmosphere_sleve_coordinate``: :math:`z = a\, z_{top} + b_1 z_{surf1} + b_2 z_{surf2}`

It provides the array backends of :func:`pressure_on_parametric_levels`,
:func:`height_on_parametric_levels`,
:func:`interpolate_parametric_to_pressure_levels`,
:func:`interpolate_parametric_to_height_levels`,
:func:`geopotential_on_parametric_levels` and
:func:`relative_geopotential_thickness_on_parametric_levels`. Full and half
levels are independent: full levels are evaluated from the full-level terms when
present and are only computed as the mean of the half-level values when no
full-level terms are available.

The counterparts of the hybrid functions (interpolation, geopotential and
geopotential thickness) delegate to the matching hybrid function when the
coordinate is of the form :math:`p = A + B p_s` and the input has half-level
terms only, or the full-level terms are the midpoints of the half-level ones
(see :func:`full_levels_are_midpoints`): the results are then identical to the
hybrid definition. In every other case the generic route is used: the
full-level pressure/height is evaluated with the formula (from the full-level
terms when present) and the interpolation is done with
:func:`interpolate_monotonic`; the layer interfaces (from the half-level terms)
are only used where the hybrid definition needs them (alpha/delta, the
hydrostatic integration).

Input
-----
The coordinate is described either by a mapping of CF formula term names
(e.g. ``"a"``, ``"b"``, ``"ap"``, ``"ps"``, ``"p0"``) to scalar or array values,
or by a :class:`ParametricCoordinate` (the neutral carrier built by the xarray
CF decoder and the GRIB reader). In a plain mapping:

- level-dependent terms at full levels are 1D arrays of length ``NLEV``;
- level-dependent terms at half levels are passed in ``half_terms`` as 1D
  arrays of length ``NLEV + 1`` or as ``(NLEV, 2)`` CF bounds arrays;
- surface terms (``ps``, ``orog``, ``zsurf1``, ``zsurf2``) are arrays without a
  vertical axis (e.g. the 2D surface fields) or scalars;
- scalar terms (``p0``, ``ptop``, ``ztop``) are numbers.

Term names are matched case-insensitively. A term that is not given is taken as
zero; a term needed for a non-zero contribution must be present, otherwise a
``ValueError`` is raised (e.g. ``a`` without ``p0``; ``ps`` is not needed when
``b`` is omitted).

Units
-----
The values of the dimensional terms are converted to SI: Pa for pressure terms
(``ap``, ``ps``, ``p0``, ``ptop``) and m for height terms (``a`` of the hybrid
height coordinate, ``orog``, ``ztop``, ``zsurf1``, ``zsurf2``). Units are passed
as an optional mapping of term name to unit string via the ``units`` keyword or
:attr:`ParametricCoordinate.units` (the keyword takes priority). The unit of a
term applies to both its full- and half-level values. A dimensional term
without units is taken as Pa/m. Incompatible units raise ``ValueError``. The
``t``, ``q`` and ``zs`` arguments are assumed to be in SI units (K, kg/kg,
m2/s2). The xarray CF decoder and the GRIB reader use this mechanism to pass
the units found in the data.

Level order
-----------
The level-dependent terms can be ordered from the top of the atmosphere towards
the surface (the IFS/hybrid convention) or the other way round. The order is
either given explicitly (``level_order`` keyword or
:attr:`ParametricCoordinate.level_order`) or inferred from the evaluated
pressure/height values. Results keep the order of the input.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np
from earthkit.utils.array import array_namespace
from earthkit.utils.units import are_compatible, convert_array
from numpy.typing import ArrayLike

from earthkit.meteo import constants
from earthkit.meteo.vertical.array.vertical import (
    _broadcast_surface,
    _compute_relative_geopotential_thickness_on_hybrid_levels,
    _surface_on_profile,
    geometric_height_from_geopotential,
    geopotential_height_from_geometric_height,
    geopotential_height_from_geopotential,
    interpolate_hybrid_to_height_levels,
    interpolate_hybrid_to_pressure_levels,
    interpolate_monotonic,
    pressure_on_hybrid_levels,
    relative_geopotential_thickness_on_hybrid_levels,
)

__all__ = [
    "ParametricCoordinate",
    "full_levels_are_midpoints",
    "geopotential_on_parametric_levels",
    "height_on_parametric_levels",
    "interpolate_parametric_to_height_levels",
    "interpolate_parametric_to_pressure_levels",
    "pressure_on_parametric_levels",
    "relative_geopotential_thickness_on_parametric_levels",
]

_LN_P = "atmosphere_ln_pressure_coordinate"
_SIGMA = "atmosphere_sigma_coordinate"
_HYBRID_SP = "atmosphere_hybrid_sigma_pressure_coordinate"
_HYBRID_SLP = "atmosphere_hybrid_sigma_ln_pressure_coordinate"
_HYBRID_H = "atmosphere_hybrid_height_coordinate"
_SLEVE = "atmosphere_sleve_coordinate"

_TOP_TO_SURFACE = "top_to_surface"
_SURFACE_TO_TOP = "surface_to_top"

_LEVEL = "level"
_SURFACE = "surface"
_SCALAR = "scalar"

_DIMENSIONLESS = "dimensionless"
_PRESSURE = "pressure"
_LENGTH = "length"

# CF coordinates whose result is a height instead of a pressure.
_HEIGHT_COORDINATES = (_HYBRID_H, _SLEVE)

# CF pressure coordinates that can be written as p = A + B * ps at a given set
# of levels (the form used by the hybrid functions).
_AB_PRESSURE_COORDINATES = (_LN_P, _SIGMA, _HYBRID_SP)


@dataclass(frozen=True)
class _Term:
    """Category and physical kind of a CF formula term."""

    role: str  # "level", "surface" or "scalar"
    kind: str  # "dimensionless", "pressure" or "length"


# CF Appendix D term tables: term name -> (role, physical kind).
_COORDINATES: dict[str, dict[str, _Term]] = {
    _LN_P: {
        "lev": _Term(_LEVEL, _DIMENSIONLESS),
        "p0": _Term(_SCALAR, _PRESSURE),
    },
    _SIGMA: {
        "sigma": _Term(_LEVEL, _DIMENSIONLESS),
        "ps": _Term(_SURFACE, _PRESSURE),
        "ptop": _Term(_SCALAR, _PRESSURE),
    },
    _HYBRID_SP: {
        "a": _Term(_LEVEL, _DIMENSIONLESS),
        "ap": _Term(_LEVEL, _PRESSURE),
        "b": _Term(_LEVEL, _DIMENSIONLESS),
        "ps": _Term(_SURFACE, _PRESSURE),
        "p0": _Term(_SCALAR, _PRESSURE),
    },
    _HYBRID_SLP: {
        "eta": _Term(_LEVEL, _DIMENSIONLESS),
        "b": _Term(_LEVEL, _DIMENSIONLESS),
        "ps": _Term(_SURFACE, _PRESSURE),
        "p0": _Term(_SCALAR, _PRESSURE),
    },
    _HYBRID_H: {
        "a": _Term(_LEVEL, _LENGTH),
        "b": _Term(_LEVEL, _DIMENSIONLESS),
        "orog": _Term(_SURFACE, _LENGTH),
    },
    _SLEVE: {
        "a": _Term(_LEVEL, _DIMENSIONLESS),
        "b1": _Term(_LEVEL, _DIMENSIONLESS),
        "b2": _Term(_LEVEL, _DIMENSIONLESS),
        "ztop": _Term(_SCALAR, _LENGTH),
        "zsurf1": _Term(_SURFACE, _LENGTH),
        "zsurf2": _Term(_SURFACE, _LENGTH),
    },
}

# Surface interface value of every level-dependent term of the linear coordinates.
# Only these coordinates support the opt-in "midpoint" reconstruction of the
# interfaces from the full-level terms (they are linear and the surface value of
# each of their terms is known). A term which is not listed here cannot be
# reconstructed: the terms which are missing from a coordinate are taken as zero
# by the formulas, and are not rebuilt.
_RECON_SURFACE_VALUE: dict[str, dict[str, float]] = {
    _SIGMA: {"sigma": 1.0},
    _HYBRID_SP: {"a": 0.0, "ap": 0.0, "b": 1.0},
    _HYBRID_H: {"a": 0.0, "b": 1.0},
    _SLEVE: {"a": 0.0, "b1": 1.0, "b2": 1.0},
}

_SI_TARGET = {_PRESSURE: "Pa", _LENGTH: "m"}


@dataclass
class ParametricCoordinate:
    r"""Neutral description of a CF parametric vertical coordinate.

    This is the carrier shared between the xarray CF decoder, the GRIB reader
    and the array backend: the decoders resolve the CF ``formula_terms`` (or the
    GRIB level definition) into this structure and pass it as the ``data``
    argument of :func:`pressure_on_parametric_levels` and
    :func:`height_on_parametric_levels`.

    Parameters
    ----------
    standard_name : str
        CF standard_name of the vertical coordinate, e.g.
        ``"atmosphere_hybrid_sigma_pressure_coordinate"``.
    full : mapping
        Level-dependent terms at full levels. Each value is a 1D array of
        length ``NLEV``, in the order given by ``level_order``.
    half : mapping
        Level-dependent terms at half levels. Each value is either a 1D array
        of length ``NLEV + 1`` (interfaces, in the order given by
        ``level_order``) or a CF-style ``(NLEV, 2)`` bounds array whose row
        ``k`` holds the two interfaces of level ``k`` (first element adjacent
        to level ``k-1``, second element adjacent to level ``k+1``).
    surface : mapping
        Surface terms without a vertical axis (``ps``, ``orog``, ``zsurf1``,
        ``zsurf2``): arrays broadcastable to the horizontal grid shape, or
        scalars.
    scalar : mapping
        Scalar terms (``p0``, ``ptop``, ``ztop``): numbers.
    units : mapping
        Units of the dimensional terms: term name -> unit string (e.g.
        ``{"ps": "hPa", "orog": "km"}``). The unit of a term applies to its
        full- and half-level values as well as to its surface/scalar value.
        Missing units are taken as Pa for pressure terms and m for height
        terms. See the module docstring.
    level_order : str or None
        ``"top_to_surface"``, ``"surface_to_top"`` or None (auto-detect from
        the values).

    Notes
    -----
    Term names are matched case-insensitively; it is recommended to store them
    in lower case. A term that is not present is taken as zero.
    """

    standard_name: str
    full: Mapping[str, Any] = field(default_factory=dict)
    half: Mapping[str, Any] = field(default_factory=dict)
    surface: Mapping[str, Any] = field(default_factory=dict)
    scalar: Mapping[str, Any] = field(default_factory=dict)
    units: Mapping[str, str] = field(default_factory=dict)
    level_order: str | None = None


def full_levels_are_midpoints(p_full: ArrayLike, p_half: ArrayLike, rtol: float = 1e-6, atol: float = 0.0) -> bool:
    r"""Check whether full level values are the midpoints of the half level values.

    Returns True when ``p_full[k]`` equals ``(p_half[k] + p_half[k+1]) / 2`` for
    every full level ``k``, within ``rtol`` relative tolerance (the vertical axis
    is the first axis of both arrays). For coordinates that are linear in the
    level-dependent terms (e.g. ``p = A + B * ps``) this is equivalent to the
    full-level terms being the midpoints of the half-level terms.

    The parametric functions use this to decide whether a coordinate can be
    delegated to the hybrid functions, which define the full levels as the
    midpoints of the half levels.

    Parameters
    ----------
    p_full : ArrayLike
        Values at the full levels, shape ``(NLEV, ...)``.
    p_half : ArrayLike
        Values at the half levels, shape ``(NLEV + 1, ...)``.
    rtol : float
        Relative tolerance. Default is 1e-6.
    atol : float
        Absolute tolerance. Default is 0.0.

    Returns
    -------
    bool
        True when the full level values are the midpoints of the half level values.
    """
    xp = array_namespace(p_full, p_half)
    p_full = xp.asarray(p_full)
    p_half = xp.asarray(p_half)

    if p_full.ndim < 1 or p_half.ndim < 1:
        raise ValueError("p_full and p_half must be arrays with the vertical axis first")
    if p_half.shape[0] != p_full.shape[0] + 1:
        raise ValueError(
            f"p_half must have one more level than p_full (NLEV+1 half levels for NLEV full levels). "
            f"Got {p_half.shape[0]} half levels and {p_full.shape[0]} full levels."
        )

    mid = 0.5 * (p_half[:-1, ...] + p_half[1:, ...])
    return bool(xp.allclose(p_full, mid, rtol=rtol, atol=atol))


# --------------------------------------------------------------------------------------
# Internal helpers
# --------------------------------------------------------------------------------------


def _norm_key(name: Any) -> str:
    """Normalise a CF term name: case-insensitive, stripped."""
    return str(name).strip().lower()


def _coordinate_info(standard_name: Any) -> str:
    """Validate the standard_name and return its normalised form."""
    sn = _norm_key(standard_name)
    if sn not in _COORDINATES:
        supported = ", ".join(sorted(_COORDINATES))
        raise ValueError(
            f"Unsupported CF vertical coordinate standard_name '{standard_name}'. "
            f"Supported coordinates are: {supported}."
        )
    return sn


def _is_height_coordinate(sn: str) -> bool:
    return sn in _HEIGHT_COORDINATES


def _parse_inputs(
    data: Mapping[str, Any] | ParametricCoordinate,
    standard_name: str | None,
    terms: Mapping[str, Any] | None,
    half_terms: Mapping[str, Any] | None,
    units: Mapping[str, str] | None,
) -> tuple[str, dict, dict, dict, dict, dict, str | None]:
    """Merge the user input into raw term dictionaries.

    Returns ``(sn, full, half, surface, scalar, units, level_order)``. Values are
    not converted yet; keys are normalised term names.
    """
    full: dict[str, Any] = {}
    half: dict[str, Any] = {}
    surface: dict[str, Any] = {}
    scalar: dict[str, Any] = {}

    if isinstance(data, ParametricCoordinate):
        sn_name = standard_name if standard_name is not None else data.standard_name
        if sn_name is None:
            raise ValueError("standard_name is required when it is not set on the ParametricCoordinate")
        sn = _coordinate_info(sn_name)
        info = _COORDINATES[sn]
        unit_map = {_norm_key(k): v for k, v in data.units.items()}
        order = data.level_order
        _classify(info, data.full, full, half, surface, scalar, level_target=full, origin="the full-level terms")
        _classify(info, data.half, full, half, surface, scalar, level_target=half, origin="the half-level terms")
        _classify(info, data.surface, full, half, surface, scalar, level_target=surface, origin="the surface terms")
        _classify(info, data.scalar, full, half, surface, scalar, level_target=scalar, origin="the scalar terms")
    elif isinstance(data, Mapping):
        if standard_name is None:
            raise ValueError("standard_name is required when data is a mapping of CF formula terms")
        sn = _coordinate_info(standard_name)
        info = _COORDINATES[sn]
        unit_map = {}
        order = None
        _classify(info, data, full, half, surface, scalar, level_target=full, origin="the terms mapping")
    else:
        raise TypeError(
            "data must be a mapping of CF formula term names to values or a ParametricCoordinate, "
            f"got {type(data).__name__}"
        )

    # explicitly passed values take priority
    if terms:
        _classify(info, terms, full, half, surface, scalar, level_target=full, origin="'terms'")
    if half_terms:
        _classify(info, half_terms, full, half, surface, scalar, level_target=half, origin="'half_terms'")
    if units:
        unit_map.update({_norm_key(k): v for k, v in units.items()})

    return sn, full, half, surface, scalar, unit_map, order


def _classify(
    info: dict[str, _Term],
    raw: Mapping[str, Any],
    full: dict,
    half: dict,
    surface: dict,
    scalar: dict,
    *,
    level_target: dict,
    origin: str,
) -> None:
    """Check term names against the coordinate term table and store the values."""
    for name, value in raw.items():
        key = _norm_key(name)
        term = info.get(key)
        if term is None:
            supported = ", ".join(sorted(info))
            raise ValueError(f"Unknown CF formula term '{name}' for this coordinate. Supported terms are: {supported}.")
        if term.role == _LEVEL:
            level_target[key] = value
        elif term.role == _SURFACE:
            if level_target is half:
                raise ValueError(f"Term '{name}' is a surface term and cannot be given in {origin}.")
            surface[key] = value
        else:
            if level_target is half:
                raise ValueError(f"Term '{name}' is a scalar term and cannot be given in {origin}.")
            scalar[key] = value


def _si_factor(name: str, kind: str, unit: str, sn: str) -> float:
    """Multiplicative factor converting a unit to the SI unit of the term kind."""
    target = _SI_TARGET[kind]
    if not are_compatible(unit, target):
        raise ValueError(
            f"Incompatible units '{unit}' for term '{name}' of CF coordinate '{sn}': "
            f"a {kind} unit (e.g. '{target}') is required."
        )
    f1 = float(convert_array(1.0, target, unit, errors="raise"))
    f2 = float(convert_array(2.0, target, unit, errors="raise"))
    if not np.isclose(f2, 2.0 * f1, rtol=1e-9, atol=0.0):
        raise ValueError(
            f"Unit '{unit}' for term '{name}' of CF coordinate '{sn}' requires an offset conversion, "
            "which is not supported. Please provide the values in SI units (Pa or m)."
        )
    return f1


def _to_scalar(value: Any, name: str, sn: str) -> float:
    """Convert a scalar term to a python float."""
    arr = np.asarray(value, dtype=float)
    if arr.size != 1:
        raise ValueError(
            f"The scalar term '{name}' of CF coordinate '{sn}' must be a single number, got {arr.size} values."
        )
    return float(arr.reshape(-1)[0])


@dataclass
class _Ctx:
    """Parsed, unit-converted, level-order-normalised coordinate description."""

    sn: str
    xp: Any
    nlev: int
    top_down: bool
    full: dict[str, Any]  # name -> 1D array of length NLEV, top -> surface
    half: dict[str, Any]  # name -> 1D array of length NLEV+1, top -> surface
    surface: dict[str, Any]  # name -> array broadcast to ``shape``
    scalars: dict[str, float]
    shape: tuple  # horizontal shape of the result (without the vertical axis)
    ndim_s: int


def _prepare(
    data: Mapping[str, Any] | ParametricCoordinate,
    standard_name: str | None,
    terms: Mapping[str, Any] | None,
    half_terms: Mapping[str, Any] | None,
    units: Mapping[str, str] | None,
    level_order: str,
    *,
    flavour: str,
    zs: Any = None,
    extra: tuple = (),
) -> _Ctx:
    """Normalise all inputs: parse terms, convert units, resolve shapes and level order.

    ``flavour`` is "pressure" or "height" and selects the coordinate type check.
    ``extra`` contains additional array-like values used to determine the array
    namespace (e.g. ``t`` and ``q``).
    """
    sn, raw_full, raw_half, raw_surface, raw_scalar, unit_map, order_src = _parse_inputs(
        data, standard_name, terms, half_terms, units
    )

    if flavour == "pressure" and _is_height_coordinate(sn):
        raise ValueError(
            f"The CF coordinate '{sn}' is a height-based coordinate. "
            "Use height_on_parametric_levels() to compute heights on these levels."
        )

    values = [v for d in (raw_full, raw_half, raw_surface, raw_scalar) for v in d.values()]
    values += [v for v in extra if v is not None]
    # for the hybrid height coordinate the orography can also be provided as
    # surface geopotential (zs, in m2/s2) when the "orog" term is missing
    orog_from_zs = flavour == "height" and sn == _HYBRID_H and zs is not None and "orog" not in raw_surface
    if orog_from_zs:
        values.append(zs)
    if not values:
        raise ValueError("At least one CF formula term must be provided")
    xp = array_namespace(*values)

    if orog_from_zs:
        raw_surface = dict(raw_surface)
        raw_surface["orog"] = xp.asarray(zs) / constants.g

    # unit conversion to SI
    info = _COORDINATES[sn]
    present = set(raw_full) | set(raw_half) | set(raw_surface) | set(raw_scalar)
    for name in present:
        unit = unit_map.get(name)
        kind = info[name].kind
        if unit is None or str(unit).strip() == "" or kind == _DIMENSIONLESS:
            continue
        factor = _si_factor(name, kind, str(unit).strip(), sn)
        for d in (raw_full, raw_half, raw_surface, raw_scalar):
            if name in d:
                d[name] = xp.asarray(d[name]) * factor

    # level-dependent terms: validate shapes, convert bounds to interfaces
    full = {k: _as_1d(v, k, xp, "full-level") for k, v in raw_full.items()}
    half = {k: _as_half_level(v, k, xp) for k, v in raw_half.items()}

    nlev = _resolve_nlev(full, half)
    for k, v in full.items():
        if v.shape[0] != nlev:
            raise ValueError(f"The full-level term '{k}' has length {v.shape[0]} but {nlev} full levels are expected.")
    for k, v in half.items():
        if v.shape[0] != nlev + 1:
            raise ValueError(
                f"The half-level term '{k}' has length {v.shape[0]} but {nlev + 1} half levels are expected "
                f"(NLEV + 1 interfaces for {nlev} full levels)."
            )

    # surface terms: broadcast to a common horizontal shape
    surface = {k: xp.asarray(v) for k, v in raw_surface.items()}
    shape: tuple = ()
    if surface:
        b = xp.broadcast_arrays(*surface.values())
        surface = dict(zip(surface.keys(), b))
        shape = tuple(b[0].shape)
    scalars = {k: _to_scalar(v, k, sn) for k, v in raw_scalar.items()}
    ndim_s = len(shape)

    # level order
    order = level_order if level_order != "auto" else (order_src or "auto")
    order = _check_level_order(order)
    if order == "auto":
        basis_src = full if full else half
        basis = _formula(sn, basis_src, surface, scalars, ndim_s, xp)
        top_down = _detect_order(sn, basis, xp)
    else:
        top_down = order == _TOP_TO_SURFACE

    if not top_down:
        full = {k: v[::-1] for k, v in full.items()}
        half = {k: v[::-1] for k, v in half.items()}

    return _Ctx(
        sn=sn,
        xp=xp,
        nlev=nlev,
        top_down=top_down,
        full=full,
        half=half,
        surface=surface,
        scalars=scalars,
        shape=shape,
        ndim_s=ndim_s,
    )


def _as_1d(value: Any, name: str, xp: Any, kind: str) -> Any:
    """Validate a level-dependent term given as a 1D array."""
    a = xp.asarray(value)
    if a.ndim != 1:
        raise ValueError(f"The {kind} term '{name}' must be a 1D array; got an array with {a.ndim} dimension(s).")
    return a


def _as_half_level(value: Any, name: str, xp: Any) -> Any:
    """Validate a half-level term: 1D array of interfaces or (NLEV, 2) bounds."""
    a = xp.asarray(value)
    if a.ndim == 1:
        return a
    if a.ndim == 2 and a.shape[1] == 2:
        # CF bounds: row k holds the two interfaces of full level k; consecutive
        # rows share an interface (bounds[k, 1] == bounds[k+1, 0]).
        return xp.concatenate([a[:1, 0], a[:, 1]])
    raise ValueError(
        f"The half-level term '{name}' must be a 1D array of length NLEV+1 or a (NLEV, 2) bounds array; "
        f"got an array with shape {tuple(a.shape)}."
    )


def _resolve_nlev(full: dict, half: dict) -> int:
    """Determine the number of full levels from the level-dependent terms."""
    candidates: list[int] = [int(v.shape[0]) for v in full.values()]
    candidates += [int(v.shape[0]) - 1 for v in half.values()]
    if not candidates:
        raise ValueError("The number of levels cannot be determined: no level-dependent term was provided.")
    nlev = candidates[0]
    if any(c != nlev for c in candidates):
        raise ValueError(
            f"Cannot determine a consistent number of full levels from the terms: got {sorted(set(candidates))}."
        )
    if nlev < 1:
        raise ValueError("At least one full level is required.")
    return nlev


def _check_level_order(level_order: Any) -> str:
    if level_order in ("auto", None):
        return "auto"
    if level_order not in (_TOP_TO_SURFACE, _SURFACE_TO_TOP):
        raise ValueError(
            f"Unknown level_order '{level_order}'. Allowed values are 'auto', "
            f"'{_TOP_TO_SURFACE}' or '{_SURFACE_TO_TOP}'."
        )
    return level_order


def _detect_order(sn: str, values: Any, xp: Any) -> bool:
    """Infer the level order from evaluated pressure/height values.

    Returns True for top->surface order. Pressures increase towards the
    surface, heights decrease. The horizontal dimensions are averaged out.
    """
    if values.ndim > 1:
        prof = xp.mean(values, axis=tuple(range(1, values.ndim)))
    else:
        prof = values
    first = float(prof[0])
    last = float(prof[-1])
    if first == last:
        return True
    up = last > first
    if _is_height_coordinate(sn):
        # heights increase towards the top of the atmosphere
        return not up
    return up


def _check_output(output: Any, allowed: tuple) -> tuple:
    """Validate the output argument, mirroring the hybrid functions."""
    if isinstance(output, str):
        output = (output,)
    output = tuple(output)
    if not output:
        raise ValueError("At least one output type must be specified.")
    for out in output:
        if out not in allowed:
            raise ValueError(
                f"Unknown output type '{out}'. Allowed values are {' or '.join(repr(a) for a in allowed)}."
            )
    return output


def _need(container: Mapping[str, Any], name: str, sn: str, needed_by: str) -> Any:
    """Fetch a required term or raise a clear error."""
    if name not in container:
        raise ValueError(
            f"The term '{name}' is required for CF coordinate '{sn}' (needed by {needed_by}). "
            "Pass its value in the terms mapping."
        )
    return container[name]


def _formula(sn: str, T: dict, S: Mapping[str, Any], C: Mapping[str, float], ndim_s: int, xp: Any) -> Any:
    """Evaluate the CF formula on a set of level-dependent terms.

    ``T`` holds the level-dependent terms (1D arrays, present terms only), ``S``
    the broadcast surface terms and ``C`` the scalar terms. The result has the
    shape ``(len(T[k]),) + surface_shape``. Missing terms are taken as zero;
    terms needed for a non-zero contribution are required to be present.
    """
    if not T:
        raise ValueError("Cannot evaluate the CF formula: no level-dependent term is available.")

    length = int(next(iter(T.values())).shape[0])

    def lev(name: str) -> Any:
        v = T.get(name)
        if v is None:
            return xp.zeros((length,) + (1,) * ndim_s)
        return xp.reshape(v, (length,) + (1,) * ndim_s)

    def has(name: str) -> bool:
        return name in T

    if sn == _LN_P:
        p0 = _need(C, "p0", sn, "'lev'")
        return p0 * xp.exp(-lev("lev"))

    if sn == _SIGMA:
        ps = _need(S, "ps", sn, "'sigma'") if has("sigma") else 0.0
        ptop = C.get("ptop", 0.0)
        return ptop + lev("sigma") * (ps - ptop)

    if sn == _HYBRID_SP:
        if has("a") and has("ap"):
            raise ValueError(
                f"The terms 'a' and 'ap' are mutually exclusive for CF coordinate '{sn}'. Give only one of them."
            )
        if has("a"):
            pa = lev("a") * _need(C, "p0", sn, "'a'")
        elif has("ap"):
            pa = lev("ap")
        else:
            pa = 0.0
        pb = lev("b") * _need(S, "ps", sn, "'b'") if has("b") else 0.0
        return pa + pb

    if sn == _HYBRID_SLP:
        p0 = _need(C, "p0", sn, "'eta' and/or 'b'")
        eta = lev("eta")
        if has("b"):
            ps = _need(S, "ps", sn, "'b'")
            ratio = xp.power(ps / p0, lev("b"))
        else:
            ratio = 1.0
        return p0 * eta * ratio

    if sn == _HYBRID_H:
        orog = _need(S, "orog", sn, "'b'") if has("b") else 0.0
        return lev("a") + lev("b") * orog

    if sn == _SLEVE:
        z = 0.0
        if has("a"):
            z = z + lev("a") * _need(C, "ztop", sn, "'a'")
        if has("b1"):
            z = z + lev("b1") * _need(S, "zsurf1", sn, "'b1'")
        if has("b2"):
            z = z + lev("b2") * _need(S, "zsurf2", sn, "'b2'")
        return z

    raise ValueError(f"Unsupported CF vertical coordinate '{sn}'.")


def _ab_from_terms(sn: str, T: dict, C: Mapping[str, float], n: int, xp: Any) -> tuple[Any, Any]:
    """Convert a coordinate linear in the level terms to 1D A/B coefficients.

    Returns ``(A, B)`` arrays of length ``n`` in the same (top->surface) order as
    ``T``, such that ``p = A + B * ps``. Only valid for the pressure coordinates
    listed in ``_AB_PRESSURE_COORDINATES``.
    """
    zero = xp.zeros(n)
    if sn == _HYBRID_SP:
        if "a" in T and "ap" in T:
            raise ValueError(
                f"The terms 'a' and 'ap' are mutually exclusive for CF coordinate '{sn}'. Give only one of them."
            )
        if "a" in T:
            A = T["a"] * _need(C, "p0", sn, "'a'")
        elif "ap" in T:
            A = T["ap"]
        else:
            A = zero
        B = T.get("b", zero)
        return A, B
    if sn == _SIGMA:
        s = T.get("sigma", zero)
        ptop = C.get("ptop", 0.0)
        return ptop * (1 - s), s
    if sn == _LN_P:
        p0 = _need(C, "p0", sn, "'lev'")
        return p0 * xp.exp(-T.get("lev", zero)), zero
    raise ValueError(f"The CF coordinate '{sn}' is not of the form p = A + B * ps.")


def _reconstruct_half(sn: str, full: dict, nlev: int, half_levels: str, xp: Any) -> dict:
    """Reconstruct half-level terms from full-level terms (opt-in, linear coordinates).

    Rebuilds each of the level-dependent terms which are present, with the
    surface-upward recurrence ``c_{k-1/2} = 2 c_k - c_{k+1/2}`` starting from the
    known surface interface value of the term, and validates the result (see
    :func:`_validate_reconstruction`). A term whose surface value is not known is
    an error: it is never silently taken as zero.
    """
    if sn not in _RECON_SURFACE_VALUE:
        raise ValueError(
            f"Half-level terms are required for CF coordinate '{sn}' but none were provided, and midpoint "
            "reconstruction is not supported for this coordinate (it is only available for linear coordinates "
            "with a known surface interface). Pass the half-level terms via 'half_terms'."
        )
    if half_levels != "midpoint":
        raise ValueError(
            f"Half-level terms are required for CF coordinate '{sn}' but none were provided. "
            "Pass them via 'half_terms' (1D arrays of length NLEV+1 or (NLEV, 2) bounds arrays) or set "
            "half_levels='midpoint' to reconstruct the interfaces from the full-level terms."
        )
    if not full:
        raise ValueError(
            "half_levels='midpoint' cannot reconstruct the interfaces: no full-level terms were provided "
            "to start the recurrence from."
        )

    known = _RECON_SURFACE_VALUE[sn]
    half = {}
    for name, values in full.items():
        boundary = known.get(name)
        if boundary is None:
            raise ValueError(
                f"The full-level term '{name}' of CF coordinate '{sn}' cannot be reconstructed with "
                "half_levels='midpoint': its value at the surface interface is not known. "
                "Pass the half-level terms via 'half_terms' instead."
            )
        term = xp.asarray(values)
        vals = [0.0] * (nlev + 1)
        vals[nlev] = float(boundary)
        for j in range(nlev - 1, -1, -1):
            vals[j] = 2.0 * float(term[j]) - vals[j + 1]
        _validate_reconstruction(sn, name, boundary, vals)
        half[name] = xp.asarray(vals)
    return half


def _validate_reconstruction(sn: str, name: str, boundary: float, vals: list) -> None:
    """Validate a reconstructed half-level coefficient sequence (top->surface order)."""
    if _COORDINATES[sn][name].kind == _PRESSURE:
        # a hybrid pressure (ap, in Pa): 0 at the surface and ~0 at the top of the
        # atmosphere. Unlike the dimensionless terms it is not monotonic: the IFS
        # A/B coefficients are 0 at both ends of the profile and peak in between.
        # The tolerance is relative to the magnitude of the reconstructed values.
        tol = 1e-6 * max(1.0, max(abs(v) for v in vals))
        if not (-tol <= vals[0] <= tol):
            raise ValueError(
                f"The half-level term '{name}' reconstructed with half_levels='midpoint' for CF coordinate "
                f"'{sn}' is {vals[0]:.6g} Pa at the top of the atmosphere, expected to be approximately 0. "
                "The full-level terms are probably not the midpoints of the level interfaces: "
                "pass explicit 'half_terms' instead."
            )
        if min(vals) < -tol:
            raise ValueError(
                f"The half-level term '{name}' reconstructed with half_levels='midpoint' for CF coordinate "
                f"'{sn}' is negative ({min(vals):.6g} Pa). The full-level terms are probably not the "
                "midpoints of the level interfaces: pass explicit 'half_terms' instead."
            )
        return
    if boundary == 1.0 and not (-1e-6 <= vals[0] <= 1e-6):
        raise ValueError(
            f"The half-level term '{name}' reconstructed with half_levels='midpoint' for CF coordinate "
            f"'{sn}' is {vals[0]:.6g} at the top of the atmosphere, expected to be approximately 0. "
            "The full-level terms are probably not the midpoints of the level interfaces: "
            "pass explicit 'half_terms' instead."
        )
    diffs = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
    if not (all(d >= -1e-9 for d in diffs) or all(d <= 1e-9 for d in diffs)):
        raise ValueError(
            f"The half-level term '{name}' reconstructed with half_levels='midpoint' for CF coordinate "
            f"'{sn}' is not monotonic. The full-level terms are probably not the midpoints of the level "
            "interfaces: pass explicit 'half_terms' instead."
        )


def _alpha_delta_from_half(p_half: Any, alpha_top: str, xp: Any) -> tuple[Any, Any]:
    """Compute alpha and delta from half-level pressures (top->surface), mirroring the hybrid definitions."""
    PRESSURE_TOA = 0.1  # safety when highest pressure level = 0.0
    device = xp.device(p_half)
    nlev = p_half.shape[0] - 1
    new_shape_full = (nlev,) + tuple(p_half.shape[1:])

    alpha_top_value = np.log(2) if alpha_top == "ifs" else 1.0

    delta = xp.zeros(new_shape_full, device=device)
    delta[1:, ...] = xp.log(p_half[2:, ...] / p_half[1:-1, ...])
    if xp.any(p_half[0, ...] <= PRESSURE_TOA):
        delta[0, ...] = xp.log(p_half[1, ...] / PRESSURE_TOA)
    else:
        delta[0, ...] = xp.log(p_half[1, ...] / p_half[0, ...])

    alpha = xp.zeros(new_shape_full, device=device)
    alpha[1:, ...] = 1.0 - p_half[1:-1, ...] / (p_half[2:, ...] - p_half[1:-1, ...]) * delta[1:, ...]
    if xp.any(p_half[0, ...] <= PRESSURE_TOA):
        alpha[0, ...] = alpha_top_value
    else:
        alpha[0, ...] = 1.0 - p_half[0, ...] / (p_half[1, ...] - p_half[0, ...]) * delta[0, ...]

    return alpha, delta


def _finalize(a: Any, top_down: bool, vertical_dim: int, xp: Any) -> Any:
    """Restore the input level order and move the vertical axis to ``vertical_dim``."""
    if not top_down:
        a = xp.flip(a, axis=0)
    if vertical_dim != 0 and a.ndim > 1:
        a = xp.moveaxis(a, 0, vertical_dim)
    return a


def _finalize_result(res: Any, top_down: bool, vertical_dim: int, xp: Any) -> Any:
    if isinstance(res, tuple):
        return tuple(_finalize(a, top_down, vertical_dim, xp) for a in res)
    return _finalize(res, top_down, vertical_dim, xp)


def _height_from_thickness(dphi: Any, zs: Any, h_type: str, h_reference: str, xp: Any) -> Any:
    """Convert a relative geopotential thickness (axis 0 first, top->surface) into a height.

    Mirrors the options of :func:`height_on_hybrid_levels` with the vertical
    axis first.
    """
    if h_reference == "sea":
        z = dphi + _surface_on_profile(zs, dphi.shape, 0, xp)
        if h_type == "geometric":
            return geometric_height_from_geopotential(z)
        return geopotential_height_from_geopotential(z)
    if h_type == "geometric":
        zs_profile = _surface_on_profile(zs, dphi.shape, 0, xp)
        h_surf = geometric_height_from_geopotential(zs_profile)
        z = dphi + zs_profile
        return geometric_height_from_geopotential(z) - h_surf
    return geopotential_height_from_geopotential(dphi)


# --------------------------------------------------------------------------------------
# Public array backends
# --------------------------------------------------------------------------------------


def pressure_on_parametric_levels(
    data: Mapping[str, Any] | ParametricCoordinate,
    standard_name: str | None = None,
    terms: Mapping[str, Any] | None = None,
    half_terms: Mapping[str, Any] | None = None,
    output: Literal["full", "half", "alpha", "delta"] | list | tuple = "full",
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    vertical_dim: int = 0,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    units: Mapping[str, str] | None = None,
    level_order: Literal["auto", "top_to_surface", "surface_to_top"] = "auto",
) -> Any:
    r"""Compute pressure and related parameters on CF parametric vertical levels.

    Evaluates the CF (Appendix D) pressure-based parametric level formulas. The
    supported coordinates are ``atmosphere_ln_pressure_coordinate``,
    ``atmosphere_sigma_coordinate``, ``atmosphere_hybrid_sigma_pressure_coordinate``,
    ``atmosphere_hybrid_sigma_ln_pressure_coordinate`` and, with an error pointing to
    :func:`height_on_parametric_levels`, the two height-based coordinates
    (``atmosphere_hybrid_height_coordinate``, ``atmosphere_sleve_coordinate``).

    Parameters
    ----------
    data : mapping or ParametricCoordinate
        Mapping of CF formula term names (``"a"``, ``"b"``, ``"ap"``, ``"ps"``,
        ``"p0"``, ...) to scalar or array values, or a
        :class:`ParametricCoordinate` carrier. Full-level terms are 1D arrays of
        length ``NLEV``; surface terms (``ps``) are arrays without the vertical
        axis. See the module docstring.
    standard_name : str | None
        CF standard_name of the vertical coordinate. Required unless it is set
        on ``data``.
    terms : mapping | None
        CF terms overriding the values in ``data`` (full-level, surface and
        scalar terms).
    half_terms : mapping | None
        Level-dependent terms at half levels: 1D arrays of length ``NLEV + 1``
        or ``(NLEV, 2)`` CF bounds arrays.
    output : str | list | tuple
        Which outputs to return: "full", "half", "alpha" or "delta", as a single
        string or a list/tuple of strings. Default is "full".
        The outputs are:

        - "full": pressure (Pa) on full levels. Evaluated from the full-level
          terms when present; the mean of the half-level pressures is only used
          when no full-level terms are available.
        - "half": pressure (Pa) on half levels (``NLEV + 1`` interfaces).
        - "delta": logarithm of pressure difference between two adjacent half
          levels, using the same indexing as the full levels.
        - "alpha": alpha parameter defined for layers, using the same indexing
          as the full levels. See :func:`pressure_on_hybrid_levels`.

    half_levels : str
        What to do when half levels are needed but no half-level terms are
        available. "bounds" (default) raises a ValueError; "midpoint"
        reconstructs the interfaces from the full-level terms with the
        surface-upward recurrence ``c_{k-1/2} = 2 c_k - c_{k+1/2}`` (only
        supported for linear coordinates with a known surface interface), with
        validation.
    vertical_dim : int
        Axis corresponding to the vertical coordinate in the output arrays.
        Default is 0 (first axis).
    alpha_top : str
        Method to initialise the alpha parameters at the top of the model
        atmosphere ("ifs" or "arpege"). See :func:`pressure_on_hybrid_levels`.
    units : mapping | None
        Units of the dimensional terms: term name -> unit string (e.g.
        ``{"ps": "hPa"}``). Values are converted to SI (Pa). Missing units are
        taken as Pa for pressure terms. See the module docstring.
    level_order : str
        Order of the level-dependent terms: "top_to_surface", "surface_to_top"
        or "auto" (default: infer from the values). Results keep the input order.

    Returns
    -------
    ArrayLike | tuple[ArrayLike, ...]
        Pressure and/or related parameters on the parametric levels. A single
        array when a single ``output`` type is requested, otherwise a tuple of
        arrays in the order of ``output``. The vertical axis is defined by
        ``vertical_dim``. Half-level outputs have ``NLEV + 1`` levels.

    Raises
    ------
    ValueError
        For unsupported standard_names, unknown or missing terms, incompatible
        units, missing half levels with ``half_levels="bounds"``, failed
        midpoint reconstruction validation, or height-based coordinates.

    See Also
    --------
    height_on_parametric_levels
    pressure_on_hybrid_levels

    Notes
    -----
    The evaluated formulas are listed in the module docstring. When the
    coordinate is of the form :math:`p = A + B p_s` (hybrid sigma pressure,
    sigma or ln-pressure) and the half level terms are available and the full
    level terms are the midpoints of the half level terms (within 1e-6
    relative, see :func:`full_levels_are_midpoints`), the computation is
    delegated to :func:`pressure_on_hybrid_levels`, so results are identical to
    the hybrid definition. Otherwise the formulas are evaluated directly.

    Examples
    --------
    >>> import numpy as np
    >>> from earthkit.meteo.vertical.array import pressure_on_parametric_levels
    >>> sigma = np.array([0.2, 0.7])
    >>> pressure_on_parametric_levels(
    ...     {"sigma": sigma, "ps": 1e5}, standard_name="atmosphere_sigma_coordinate"
    ... )
    array([20000., 70000.])
    """
    out = _check_output(output, ("full", "half", "alpha", "delta"))
    if half_levels not in ("bounds", "midpoint"):
        raise ValueError(f"Unknown half_levels '{half_levels}'. Use 'bounds' or 'midpoint'.")
    if alpha_top not in ["ifs", "arpege"]:
        raise ValueError(f"Unknown method '{alpha_top}' for pressure calculation. Use 'ifs' or 'arpege'.")
    level_order = _check_level_order(level_order)

    ctx = _prepare(
        data,
        standard_name,
        terms,
        half_terms,
        units,
        level_order,
        flavour="pressure",
    )
    sn = ctx.sn

    need_half = ("half" in out) or ("alpha" in out) or ("delta" in out) or ("full" in out and not ctx.full)
    if need_half and not ctx.half:
        ctx.half = _reconstruct_half(sn, ctx.full, ctx.nlev, half_levels, ctx.xp)

    # delegation to the hybrid functions for coordinates of the form p = A + B*ps
    ps = ctx.surface.get("ps")
    if sn in _AB_PRESSURE_COORDINATES and ctx.half and (ps is not None or sn == _LN_P):
        A_h, B_h = _ab_from_terms(sn, ctx.half, ctx.scalars, ctx.nlev + 1, ctx.xp)
        midpoint_consistent = True
        if ctx.full:
            p_full = _formula(sn, ctx.full, ctx.surface, ctx.scalars, ctx.ndim_s, ctx.xp)
            p_half = _formula(sn, ctx.half, ctx.surface, ctx.scalars, ctx.ndim_s, ctx.xp)
            midpoint_consistent = full_levels_are_midpoints(p_full, p_half)
        if midpoint_consistent:
            sp = ps if ps is not None else ctx.xp.asarray(0.0)
            res = pressure_on_hybrid_levels(sp, A_h, B_h, alpha_top=alpha_top, output=out, vertical_dim=0)
            return _finalize_result(res, ctx.top_down, vertical_dim, ctx.xp)

    # generic path: evaluate the formula on the available level terms
    xp = ctx.xp
    p_half = None
    if ctx.half:
        p_half = _formula(sn, ctx.half, ctx.surface, ctx.scalars, ctx.ndim_s, xp)

    values = {}
    if "full" in out:
        if ctx.full:
            values["full"] = _formula(sn, ctx.full, ctx.surface, ctx.scalars, ctx.ndim_s, xp)
        else:
            values["full"] = 0.5 * (p_half[:-1, ...] + p_half[1:, ...])
    if "half" in out:
        values["half"] = p_half
    if "alpha" in out or "delta" in out:
        alpha, delta = _alpha_delta_from_half(p_half, alpha_top, xp)
        values["alpha"] = alpha
        values["delta"] = delta

    res = [_finalize(values[o], ctx.top_down, vertical_dim, xp) for o in out]
    if len(res) == 1:
        return res[0]
    return tuple(res)


def height_on_parametric_levels(
    data: Mapping[str, Any] | ParametricCoordinate,
    standard_name: str | None = None,
    terms: Mapping[str, Any] | None = None,
    half_terms: Mapping[str, Any] | None = None,
    t: Any = None,
    q: Any = None,
    zs: Any = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    output: Literal["full", "half"] | list | tuple = "full",
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    vertical_dim: int = 0,
    units: Mapping[str, str] | None = None,
    level_order: Literal["auto", "top_to_surface", "surface_to_top"] = "auto",
) -> Any:
    r"""Compute height on CF parametric vertical levels.

    For the height-based CF coordinates (``atmosphere_hybrid_height_coordinate``:
    :math:`z = a + b\, orog` and ``atmosphere_sleve_coordinate``:
    :math:`z = a z_{top} + b_1 z_{surf1} + b_2 z_{surf2}`) the height is
    evaluated directly from the formula. The formula gives the altitude above
    the geoid/datum: with ``h_reference="sea"`` that value is returned; with
    ``h_reference="ground"`` the surface altitude (``orog``, or
    ``zsurf1 + zsurf2``) is subtracted. With ``h_type="geopotential"`` the
    absolute heights of the level and of the surface are first converted with
    :func:`geopotential_height_from_geometric_height`, then subtracted.

    For the pressure-based coordinates the height is computed with the same
    hydrostatic integration as :func:`height_on_hybrid_levels`, which requires
    ``t``, ``q``, ``zs`` and the surface pressure ``ps``. Note that the
    hydrostatic path places the full levels at the midpoints of the half
    levels: when full-level terms are present and they are not midpoints of the
    half-level terms a ValueError is raised.

    Parameters
    ----------
    data : mapping or ParametricCoordinate
        Mapping of CF formula term names to scalar or array values, or a
        :class:`ParametricCoordinate` carrier. See the module docstring.
    standard_name : str | None
        CF standard_name of the vertical coordinate. Required unless set on ``data``.
    terms : mapping | None
        CF terms overriding the values in ``data``.
    half_terms : mapping | None
        Level-dependent terms at half levels: 1D arrays of length ``NLEV + 1``
        or ``(NLEV, 2)`` CF bounds arrays.
    t : ArrayLike | None
        Temperature (K) on the parametric full levels, vertical axis at
        ``vertical_dim``. Required for pressure-based coordinates, unused for
        height-based ones.
    q : ArrayLike | None
        Specific humidity (kg/kg) on the parametric full levels, same shape and
        order as ``t``. Required for pressure-based coordinates.
    zs : ArrayLike | None
        Surface geopotential (m2/s2). Required for pressure-based coordinates
        (except ``h_type="geopotential"`` with ``h_reference="ground"``). For
        ``atmosphere_hybrid_height_coordinate`` it is used as the orography
        (``orog = zs / g``, in m) when the ``orog`` term is not given.
    alpha_top : str
        Method to initialise the alpha parameters at the top of the model
        atmosphere ("ifs" or "arpege"), for pressure-based coordinates.
    h_type : str
        "geometric" (default) or "geopotential": type of the returned height (m).
    h_reference : str
        "ground" (default) or "sea": reference level of the height.
    output : str | list | tuple
        "full" (default) or "half", or a list/tuple of these. Half-level heights
        are only available for the height-based coordinates.
    half_levels : str
        "bounds" (default) or "midpoint": behaviour when half levels are needed
        but no half-level terms are given. See
        :func:`pressure_on_parametric_levels`.
    vertical_dim : int
        Axis corresponding to the vertical coordinate in ``t``, ``q`` and in the
        output arrays. Default is 0 (first axis).
    units : mapping | None
        Units of the dimensional terms: term name -> unit string. Height terms
        are converted to m. See the module docstring.
    level_order : str
        Order of the level-dependent terms: "top_to_surface", "surface_to_top"
        or "auto" (default: infer from the values). Results keep the input order.

    Returns
    -------
    ArrayLike | tuple[ArrayLike, ...]
        Height (m) on the parametric levels with respect to ``h_reference``, of
        type ``h_type``. A single array when a single ``output`` type is
        requested, otherwise a tuple. The vertical axis is defined by
        ``vertical_dim``; half-level heights have ``NLEV + 1`` levels.

    Raises
    ------
    ValueError
        For unsupported standard_names, unknown or missing terms, incompatible
        units, missing half levels with ``half_levels="bounds"``, failed
        midpoint reconstruction validation, half-level output for pressure-based
        coordinates, or full-level terms that are not midpoints of the
        half-level terms for pressure-based coordinates.

    See Also
    --------
    pressure_on_parametric_levels
    height_on_hybrid_levels

    Examples
    --------
    >>> import numpy as np
    >>> from earthkit.meteo.vertical.array import height_on_parametric_levels
    >>> a = np.array([1000.0, 500.0])
    >>> b = np.array([0.5, 1.0])
    >>> height_on_parametric_levels(
    ...     {"a": a, "b": b, "orog": 100.0}, standard_name="atmosphere_hybrid_height_coordinate"
    ... )
    array([950., 500.])
    """
    out = _check_output(output, ("full", "half"))
    if half_levels not in ("bounds", "midpoint"):
        raise ValueError(f"Unknown half_levels '{half_levels}'. Use 'bounds' or 'midpoint'.")
    if h_type not in ("geometric", "geopotential"):
        raise ValueError(f"Unknown h_type '{h_type}'. Use 'geometric' or 'geopotential'.")
    if h_reference not in ["sea", "ground"]:
        raise ValueError(f"Unknown '{h_reference=}'. Use 'sea' or 'ground'.")
    if alpha_top not in ["ifs", "arpege"]:
        raise ValueError(f"Unknown method '{alpha_top}' for pressure calculation. Use 'ifs' or 'arpege'.")
    level_order = _check_level_order(level_order)

    ctx = _prepare(
        data,
        standard_name,
        terms,
        half_terms,
        units,
        level_order,
        flavour="height",
        zs=zs,
        extra=(t, q),
    )
    sn = ctx.sn
    xp = ctx.xp

    if _is_height_coordinate(sn):
        # -------- heights from the CF formula --------
        need_half = ("half" in out) or ("full" in out and not ctx.full)
        if need_half and not ctx.half:
            ctx.half = _reconstruct_half(sn, ctx.full, ctx.nlev, half_levels, xp)

        z_half = None
        if ctx.half:
            z_half = _formula(sn, ctx.half, ctx.surface, ctx.scalars, ctx.ndim_s, xp)

        z_surf = None
        if h_reference == "ground":
            z_surf = _surface_height(sn, ctx)

        res = []
        for o in out:
            if o == "full":
                if ctx.full:
                    z = _formula(sn, ctx.full, ctx.surface, ctx.scalars, ctx.ndim_s, xp)
                else:
                    z = 0.5 * (z_half[:-1, ...] + z_half[1:, ...])
            else:
                z = z_half
            h = z
            h_surf = z_surf
            if h_type == "geopotential":
                h = geopotential_height_from_geometric_height(z)
                if h_surf is not None:
                    h_surf = geopotential_height_from_geometric_height(h_surf)
            if h_reference == "ground":
                h = h - _surface_on_profile(h_surf, h.shape, 0, xp)
            res.append(_finalize(h, ctx.top_down, vertical_dim, xp))

        if len(res) == 1:
            return res[0]
        return tuple(res)

    # -------- heights of pressure-based coordinates: hydrostatic integration --------
    if "half" in out:
        raise ValueError(
            f"Heights at half levels are not available for the pressure-based CF coordinate '{sn}': "
            "the hydrostatic integration only defines heights at full levels. Use output='full'."
        )
    if t is None or q is None:
        raise ValueError(
            f"t and q are required to compute the height on the pressure-based CF coordinate '{sn}' "
            "(hydrostatic integration)."
        )
    if zs is None and not (h_type == "geopotential" and h_reference == "ground"):
        raise ValueError(
            "zs (surface geopotential, m2/s2) is required unless h_type='geopotential' and h_reference='ground'."
        )
    if not ctx.half:
        ctx.half = _reconstruct_half(sn, ctx.full, ctx.nlev, half_levels, xp)

    # move the vertical axis of t, q to the front and align it with top->surface order
    tv = xp.moveaxis(xp.asarray(t), vertical_dim, 0)
    qv = xp.moveaxis(xp.asarray(q), vertical_dim, 0)
    if not ctx.top_down:
        tv = xp.flip(tv, axis=0)
        qv = xp.flip(qv, axis=0)
    if tv.shape[0] != ctx.nlev or qv.shape[0] != ctx.nlev:
        raise ValueError(
            f"t and q must contain all the {ctx.nlev} full levels of the vertical coordinate "
            f"(got {tv.shape[0]} and {qv.shape[0]})."
        )

    # the surface pressure and the resulting profiles must cover the horizontal grid of t/q
    _extend_surface_shape(ctx, tv.shape[1:], qv.shape[1:])

    _need(ctx.surface, "ps", sn, "the hydrostatic integration")
    p_half = _formula(sn, ctx.half, ctx.surface, ctx.scalars, ctx.ndim_s, xp)
    if ctx.full:
        p_full = _formula(sn, ctx.full, ctx.surface, ctx.scalars, ctx.ndim_s, xp)
        if not full_levels_are_midpoints(p_full, p_half):
            raise ValueError(
                f"The full-level terms of CF coordinate '{sn}' are not the midpoints of the half-level terms. "
                "The hydrostatic integration of the hybrid definition places the full levels at the midpoints "
                "of the layers, which would misplace the levels. Either omit the full-level terms, or "
                "interpolate from the true full-level pressures with the parametric interpolation functions."
            )

    alpha, delta = _alpha_delta_from_half(p_half, alpha_top, xp)
    dphi = _compute_relative_geopotential_thickness_on_hybrid_levels(tv, qv, alpha, delta, xp)
    h = _height_from_thickness(dphi, zs, h_type, h_reference, xp)
    return _finalize(h, ctx.top_down, vertical_dim, xp)


def _surface_height(sn: str, ctx: _Ctx) -> Any:
    """Surface altitude (m) used as reference by h_reference='ground' for height-based coordinates."""
    if sn == _HYBRID_H:
        return _need(ctx.surface, "orog", sn, "h_reference='ground'")
    # sleve: the surface altitude is zsurf1 + zsurf2
    if "zsurf1" not in ctx.surface and "zsurf2" not in ctx.surface:
        raise ValueError(
            f"The surface altitude is unknown for CF coordinate '{sn}': pass the 'zsurf1'/'zsurf2' terms "
            "to use h_reference='ground'."
        )
    z_surf = 0.0
    for name in ("zsurf1", "zsurf2"):
        if name in ctx.surface:
            z_surf = z_surf + ctx.surface[name]
    return z_surf


def _extend_surface_shape(ctx: _Ctx, *shapes: tuple) -> None:
    """Extend the horizontal broadcast shape of the surface terms to cover ``shapes``."""
    target = tuple(np.broadcast_shapes(ctx.shape, *shapes))
    if target != ctx.shape:
        ctx.surface = {k: ctx.xp.broadcast_to(v, target) for k, v in ctx.surface.items()}
        ctx.shape = target
        ctx.ndim_s = len(target)


# --------------------------------------------------------------------------------------
# Internal helpers shared by the counterparts of the hybrid functions
# --------------------------------------------------------------------------------------


def _check_half_levels(half_levels: Any) -> None:
    if half_levels not in ("bounds", "midpoint"):
        raise ValueError(f"Unknown half_levels '{half_levels}'. Use 'bounds' or 'midpoint'.")


def _check_alpha_top(alpha_top: Any) -> None:
    if alpha_top not in ("ifs", "arpege"):
        raise ValueError(f"Unknown method '{alpha_top}' for pressure calculation. Use 'ifs' or 'arpege'.")


def _align_surface(ctx: _Ctx, shape: tuple) -> None:
    """Set the horizontal shape of the surface terms to the one of the field.

    Mirrors the way the hybrid functions broadcast ``sp``/``zs`` to the horizontal
    shape of the data, so that the evaluated level values can be used as the
    vertical coordinates of the interpolators.
    """
    shape = tuple(shape)
    if ctx.surface:
        ctx.surface = {k: _broadcast_surface(v, shape, ctx.xp) for k, v in ctx.surface.items()}
    ctx.shape = shape
    ctx.ndim_s = len(shape)


def _ensure_half(ctx: _Ctx, half_levels: str) -> None:
    """Make the half-level (interface) terms available, reconstructing them when opted in."""
    if not ctx.half:
        ctx.half = _reconstruct_half(ctx.sn, ctx.full, ctx.nlev, half_levels, ctx.xp)


def _half_pressure(ctx: _Ctx, half_levels: str) -> Any:
    """Pressure (Pa) at the level interfaces: (NLEV + 1, *horizontal shape), top -> surface."""
    _ensure_half(ctx, half_levels)
    return _formula(ctx.sn, ctx.half, ctx.surface, ctx.scalars, ctx.ndim_s, ctx.xp)


def _full_pressure(ctx: _Ctx, half_levels: str, p_half: Any = None) -> Any:
    """Pressure (Pa) at the full levels: (NLEV, *horizontal shape), top -> surface.

    The formula is evaluated with the full-level terms when they are present; only
    when there are none are the levels defined as the midpoints of the interfaces
    (the hybrid definition).
    """
    if ctx.full:
        return _formula(ctx.sn, ctx.full, ctx.surface, ctx.scalars, ctx.ndim_s, ctx.xp)
    if p_half is None:
        p_half = _half_pressure(ctx, half_levels)
    return 0.5 * (p_half[:-1, ...] + p_half[1:, ...])


def _ab_delegation(ctx: _Ctx) -> tuple | None:
    """Half-level A/B coefficients when a call can be delegated to the hybrid functions.

    Only coordinates of the form :math:`p = A + B p_s` can be delegated, and only
    when the input has half-level terms only (no full-level terms), or the
    full-level terms are the midpoints of the half-level ones (within 1e-6
    relative, see :func:`full_levels_are_midpoints`). The non-linear
    ``atmosphere_hybrid_sigma_ln_pressure_coordinate`` is not of this form.

    Returns
    -------
    tuple | None
        ``(A, B, sp)`` with ``A``/``B`` of length ``NLEV + 1``, top -> surface (as
        required by the hybrid functions), or None when the generic route must be used.
    """
    if ctx.sn not in _AB_PRESSURE_COORDINATES or not ctx.half:
        return None
    ps = ctx.surface.get("ps")
    if ps is None and ctx.sn != _LN_P:
        return None
    if ctx.full:
        p_full = _formula(ctx.sn, ctx.full, ctx.surface, ctx.scalars, ctx.ndim_s, ctx.xp)
        p_half = _formula(ctx.sn, ctx.half, ctx.surface, ctx.scalars, ctx.ndim_s, ctx.xp)
        if not full_levels_are_midpoints(p_full, p_half):
            return None
    A, B = _ab_from_terms(ctx.sn, ctx.half, ctx.scalars, ctx.nlev + 1, ctx.xp)
    return A, B, (ps if ps is not None else ctx.xp.asarray(0.0))


def _field_levels(x: Any, ctx: _Ctx, vertical_dim: int, xp: Any, what: str) -> Any:
    """Field with the vertical axis first and in top -> surface order."""
    a = xp.asarray(x)
    if a.ndim < 1:
        raise ValueError(f"{what} must have at least one dimension (the vertical axis)")
    if a.ndim > 1:
        a = xp.moveaxis(a, vertical_dim % a.ndim, 0)
    if not ctx.top_down:
        a = xp.flip(a, axis=0)
    return a


def _target_levels(x: Any, ctx: _Ctx, vertical_dim: int, xp: Any) -> tuple[Any, bool]:
    """Target levels with the vertical axis first.

    A scalar or 1D ``x`` is a list of target levels (not related to the level axis
    of the field), in which case it is returned unchanged and the second element of
    the result is False.
    """
    a = xp.asarray(x)
    if a.ndim < 2:
        return a, False
    a = xp.moveaxis(a, vertical_dim % a.ndim, 0)
    if not ctx.top_down:
        a = xp.flip(a, axis=0)
    return a, True


def _restore_target(a: Any, ctx: _Ctx, vertical_dim: int, carries_levels: bool, xp: Any) -> Any:
    """Restore the input level order and vertical axis position of an interpolation result."""
    if carries_levels:
        return _finalize(a, ctx.top_down, vertical_dim, xp)
    if a.ndim > 1 and vertical_dim != 0:
        a = xp.moveaxis(a, 0, vertical_dim)
    return a


def _subset_drop(ctx: _Ctx, nlev: int, what: str) -> int:
    """Number of top levels to drop when the field holds the bottom subset of the levels."""
    drop = ctx.nlev - int(nlev)
    if drop < 0:
        raise ValueError(
            f"{what} has {nlev} levels but the CF coordinate '{ctx.sn}' only defines {ctx.nlev} full levels."
        )
    return drop


def _interleave(a: Any, b: Any, xp: Any) -> Any:
    """Interleave two arrays along a new axis 0: ``a[0], b[0], a[1], b[1], ...``."""
    n = int(a.shape[0])
    return xp.reshape(xp.stack([a, b], axis=1), (2 * n,) + tuple(a.shape[1:]))


def _relative_thickness_at_levels(p_half: Any, t: Any, q: Any, p_levels: Any, alpha_top: str, xp: Any) -> Any:
    r"""Hydrostatic relative geopotential thickness (m2/s2) at arbitrary level pressures.

    Generalises :func:`_compute_relative_geopotential_thickness_on_hybrid_levels` to
    full-level pressures which are not the midpoints of the ``p_half`` interfaces:
    the layer scheme of the hybrid definition is evaluated at the pressures where the
    data actually sits. The thickness is piecewise linear in the logarithm of the
    pressure between the knots of each layer (upper interface, full level, lower
    interface), which reproduces the hybrid values exactly at the midpoints.

    ``p_half`` (``NLEV + 1``, top -> surface), ``t``/``q`` and ``p_levels`` (``NLEV``)
    must all have the vertical axis first and belong to the same (possibly subset of)
    layers: the temperature of layer ``k`` is ``t[k]``, as in the hybrid definition.
    ``p_levels`` outside the ``[p_half[0], p_half[-1]]`` range yields NaN.
    """
    from earthkit.meteo.thermo.array import specific_gas_constant

    alpha, delta = _alpha_delta_from_half(p_half, alpha_top, xp)
    d = specific_gas_constant(q) * t
    nlev = int(d.shape[0])

    # V[k] = thickness at the lower interface of layer k = sum over the layers below it
    V = xp.zeros_like(d)
    if nlev > 1:
        V[:-1, ...] = xp.flip(xp.cumulative_sum(xp.flip(d[1:, ...] * delta[1:, ...], axis=0), axis=0), axis=0)

    # the upper interface pressure is derived from delta, which keeps the top layer
    # consistent with the PRESSURE_TOA floor used by alpha/delta
    p_up = xp.exp(xp.log(p_half[1:, ...]) - delta)
    p_mid = 0.5 * (p_half[:-1, ...] + p_half[1:, ...])
    knots_p = xp.concatenate([_interleave(p_up, p_mid, xp), p_half[-1:, ...]], axis=0)
    knots_phi = xp.concatenate([_interleave(V + d * delta, V + d * alpha, xp), V[-1:, ...]], axis=0)

    return interpolate_monotonic(
        data=knots_phi, coords=knots_p, target_coords=p_levels, interpolation="log", vertical_dim=0
    )


def _formula_height_at_levels(ctx: _Ctx, half_levels: str, h_type: str, h_reference: str) -> Any:
    """Height (m) at the full levels of a height-based CF coordinate, top -> surface.

    Same options as :func:`height_on_parametric_levels`, for the full levels only.
    All the levels of the coordinate are returned: the caller restricts them to the
    levels where the data sits.
    """
    xp = ctx.xp
    if not ctx.full:
        _ensure_half(ctx, half_levels)
        z_half = _formula(ctx.sn, ctx.half, ctx.surface, ctx.scalars, ctx.ndim_s, xp)
        z = 0.5 * (z_half[:-1, ...] + z_half[1:, ...])
    else:
        z = _formula(ctx.sn, ctx.full, ctx.surface, ctx.scalars, ctx.ndim_s, xp)

    h = z
    if h_reference == "ground":
        h_surf = _surface_height(ctx.sn, ctx)
        if h_type == "geopotential":
            h = geopotential_height_from_geometric_height(z)
            h_surf = geopotential_height_from_geometric_height(h_surf)
        h = h - _surface_on_profile(h_surf, h.shape, 0, xp)
    elif h_type == "geopotential":
        h = geopotential_height_from_geometric_height(z)
    return h


def _hydrostatic_height_at_levels(
    ctx: _Ctx, t: Any, q: Any, zs: Any, half_levels: str, alpha_top: str, h_type: str, h_reference: str, drop: int
) -> Any:
    """Height (m) of the full levels of a pressure-based CF coordinate, top -> surface.

    Hydrostatic integration, as for the hybrid definition, but evaluated at the
    pressures where the data sits (see :func:`_relative_thickness_at_levels`).

    ``t``/``q`` hold the bottom ``NLEV - drop`` levels of the coordinate, as in the
    hybrid functions: the integration uses the layers of those levels only, so the
    result has one height per input level. The caller must not subset it again.
    """
    xp = ctx.xp
    if t is None or q is None:
        raise ValueError(
            f"t and q are required to compute the height on the pressure-based CF coordinate '{ctx.sn}' "
            "(hydrostatic integration)."
        )
    if zs is None and not (h_type == "geopotential" and h_reference == "ground"):
        raise ValueError(
            "zs (surface geopotential, m2/s2) is required unless h_type='geopotential' and h_reference='ground'."
        )
    p_half = _half_pressure(ctx, half_levels)
    _need(ctx.surface, "ps", ctx.sn, "the hydrostatic integration")
    p_levels = _full_pressure(ctx, half_levels, p_half)
    if drop:
        p_half = p_half[drop:, ...]
        p_levels = p_levels[drop:, ...]
    dphi = _relative_thickness_at_levels(p_half, t, q, p_levels, alpha_top, xp)
    return _height_from_thickness(dphi, zs, h_type, h_reference, xp)


def _height_based_error(sn: str, alternative: str) -> ValueError:
    return ValueError(
        f"The CF coordinate '{sn}' is a height-based coordinate: no pressure is associated with its "
        f"levels. {alternative}"
    )


# --------------------------------------------------------------------------------------
# Public array backends of the counterparts of the hybrid functions
# --------------------------------------------------------------------------------------


def interpolate_parametric_to_pressure_levels(
    data: ArrayLike,
    target_p: ArrayLike,
    standard_name: str | None = None,
    terms: Mapping[str, Any] | None = None,
    half_terms: Mapping[str, Any] | None = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: ArrayLike | None = None,
    aux_bottom_p: ArrayLike | None = None,
    aux_top_data: ArrayLike | None = None,
    aux_top_p: ArrayLike | None = None,
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    units: Mapping[str, str] | None = None,
    level_order: Literal["auto", "top_to_surface", "surface_to_top"] = "auto",
    vertical_dim: int = 0,
) -> Any:
    r"""Interpolate data from CF parametric full levels to pressure levels.

    Counterpart of :func:`interpolate_hybrid_to_pressure_levels` for the CF
    (Appendix D) parametric vertical coordinates (see the module docstring). The
    data is interpolated from the pressure of the levels it sits on: the formula
    evaluated with the full-level terms when they are present, and the midpoints of
    the level interfaces only when they are not. Height-based coordinates
    (``atmosphere_hybrid_height_coordinate``, ``atmosphere_sleve_coordinate``) have
    no pressure and raise a ValueError.

    Parameters
    ----------
    data : ArrayLike
        Data to be interpolated, on the parametric full levels. The axis
        corresponding to the vertical coordinate is defined by ``vertical_dim``.
        Must have at least two levels and a contiguous level range including the
        bottom-most level (as in the hybrid functions: the missing levels are the
        top ones).
    target_p : ArrayLike
        Target pressure levels (Pa). A scalar, a 1D array/list of pressure levels,
        or a multidimensional array with its vertical axis at ``vertical_dim`` and
        the other axes matching ``data``.
    standard_name : str | None
        CF standard_name of the vertical coordinate. Required unless it is set on a
        :class:`ParametricCoordinate` passed as ``terms``.
    terms : mapping or ParametricCoordinate | None
        Mapping of CF formula term names (``"sigma"``, ``"b"``, ``"ap"``, ``"ps"``,
        ``"p0"``, ...) to scalar or array values, or a
        :class:`ParametricCoordinate` carrier describing the vertical coordinate of
        ``data``. Required for the array backend; see the module docstring.
    half_terms : mapping | None
        Level-dependent terms at half levels: 1D arrays of length ``NLEV + 1`` or
        ``(NLEV, 2)`` CF bounds arrays. Only needed when ``terms`` has no
        full-level terms (the levels are then the midpoints of the interfaces).
    alpha_top : str
        Method to initialise the alpha parameters at the top of the model
        atmosphere ("ifs" or "arpege"). Only used when the call is delegated to
        :func:`interpolate_hybrid_to_pressure_levels`.
    interpolation : str
        "linear" (default), "log" or "nearest": interpolation mode in pressure.
        See :func:`interpolate_monotonic`.
    aux_bottom_data : ArrayLike | None
        Auxiliary data for interpolation to targets below the bottom data level and
        above ``aux_bottom_p``. Can be a scalar or must have the same shape as a
        single level of ``data``.
    aux_bottom_p : ArrayLike | None
        Pressures (Pa) of ``aux_bottom_data``.
    aux_top_data : ArrayLike | None
        Auxiliary data for interpolation to targets above the top data level and
        below ``aux_top_p``.
    aux_top_p : ArrayLike | None
        Pressures (Pa) of ``aux_top_data``.
    half_levels : str
        "bounds" (default) or "midpoint": behaviour when the level interfaces are
        needed but no half-level terms are given. See
        :func:`pressure_on_parametric_levels`.
    units : mapping | None
        Units of the dimensional CF terms: term name -> unit string. See the module
        docstring.
    level_order : str
        Order of the level-dependent terms: "top_to_surface", "surface_to_top" or
        "auto" (default: infer from the values). ``data`` must be in the same order.
    vertical_dim : int
        Axis corresponding to the vertical coordinate in ``data``, in a
        multidimensional ``target_p`` and in the output. Default is 0 (first axis).

    Returns
    -------
    ArrayLike
        Data interpolated to the pressure levels of ``target_p``. The axis
        corresponding to the vertical coordinate is defined by ``vertical_dim``.
        Target pressures outside the pressure range of the levels are set to NaN
        unless covered by the ``aux_*`` arguments.

    Raises
    ------
    ValueError
        For height-based coordinates, or for the errors of
        :func:`pressure_on_parametric_levels` (unknown/missing terms, incompatible
        units, missing interfaces).

    See Also
    --------
    interpolate_parametric_to_height_levels
    interpolate_hybrid_to_pressure_levels
    pressure_on_parametric_levels

    Notes
    -----
    Coordinates of the form :math:`p = A + B p_s` whose input has half-level terms
    only, or whose full-level terms are the midpoints of the half-level ones, are
    delegated to :func:`interpolate_hybrid_to_pressure_levels`, so the results are
    identical to the hybrid definition. All other coordinates (including
    ``atmosphere_hybrid_sigma_ln_pressure_coordinate`` and coordinates whose
    full-level terms are *not* midpoints) take the generic route:
    :func:`interpolate_monotonic` from the formula-evaluated full-level pressures.

    Examples
    --------
    >>> import numpy as np
    >>> from earthkit.meteo.vertical.array import interpolate_parametric_to_pressure_levels
    >>> data = np.array([1.0, 2.0])
    >>> interpolate_parametric_to_pressure_levels(
    ...     data,
    ...     [30000.0],
    ...     standard_name="atmosphere_sigma_coordinate",
    ...     terms={"sigma": [0.2, 0.7], "ps": 1e5},
    ... )
    array([1.2])
    """
    _check_half_levels(half_levels)
    _check_alpha_top(alpha_top)
    level_order = _check_level_order(level_order)

    # the field is the first argument, the coordinate is carried by 'terms': a
    # mapping of CF formula terms or a ParametricCoordinate, which is the data
    # argument of the array engine. flavour="height" accepts both coordinate types,
    # the check below restricts it to the pressure-based ones.
    ctx = _prepare(
        terms if terms is not None else {},
        standard_name,
        None,
        half_terms,
        units,
        level_order,
        flavour="height",
        extra=(data, target_p),
    )
    if _is_height_coordinate(ctx.sn):
        raise _height_based_error(
            ctx.sn,
            "Use interpolate_parametric_to_height_levels() to interpolate data from these levels, or "
            "height_on_parametric_levels() to compute the height of the levels.",
        )
    xp = ctx.xp

    field = _field_levels(data, ctx, vertical_dim, xp, "data")
    _align_surface(ctx, tuple(field.shape[1:]))
    target, target_levels = _target_levels(target_p, ctx, vertical_dim, xp)
    drop = _subset_drop(ctx, field.shape[0], "data")

    ab = _ab_delegation(ctx)
    if ab is not None:
        A, B, sp = ab
        res = interpolate_hybrid_to_pressure_levels(
            field,
            target,
            sp,
            A,
            B,
            alpha_top=alpha_top,
            interpolation=interpolation,
            aux_bottom_data=aux_bottom_data,
            aux_bottom_p=aux_bottom_p,
            aux_top_data=aux_top_data,
            aux_top_p=aux_top_p,
            vertical_dim=0,
        )
        return _restore_target(res, ctx, vertical_dim, target_levels, xp)

    p = _full_pressure(ctx, half_levels)
    if drop:
        p = p[drop:, ...]

    res = interpolate_monotonic(
        data=field,
        coords=p,
        target_coords=target,
        interpolation=interpolation,
        aux_min_level_data=aux_top_data,
        aux_min_level_coord=aux_top_p,
        aux_max_level_data=aux_bottom_data,
        aux_max_level_coord=aux_bottom_p,
        vertical_dim=0,
    )
    return _restore_target(res, ctx, vertical_dim, target_levels, xp)


def interpolate_parametric_to_height_levels(
    data: ArrayLike,
    target_h: ArrayLike,
    standard_name: str | None = None,
    terms: Mapping[str, Any] | None = None,
    half_terms: Mapping[str, Any] | None = None,
    t: ArrayLike | None = None,
    q: ArrayLike | None = None,
    zs: ArrayLike | None = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: ArrayLike | None = None,
    aux_bottom_h: ArrayLike | None = None,
    aux_top_data: ArrayLike | None = None,
    aux_top_h: ArrayLike | None = None,
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    units: Mapping[str, str] | None = None,
    level_order: Literal["auto", "top_to_surface", "surface_to_top"] = "auto",
    vertical_dim: int = 0,
) -> Any:
    r"""Interpolate data from CF parametric full levels to height levels.

    Counterpart of :func:`interpolate_hybrid_to_height_levels` for the CF
    (Appendix D) parametric vertical coordinates (see the module docstring).

    For the height-based coordinates (``atmosphere_hybrid_height_coordinate``,
    ``atmosphere_sleve_coordinate``) the height of the levels comes from the
    formula, exactly as in :func:`height_on_parametric_levels`, and ``t`` and ``q``
    are not used. For the pressure-based coordinates the height comes from the same
    hydrostatic integration as :func:`height_on_hybrid_levels`, which requires
    ``t``, ``q`` and (unless ``h_type="geopotential"`` with
    ``h_reference="ground"``) ``zs``.

    Parameters
    ----------
    data : ArrayLike
        Data to be interpolated, on the parametric full levels. The vertical axis is
        defined by ``vertical_dim``. Must have at least two levels and a contiguous
        level range including the bottom-most level.
    target_h : ArrayLike
        Target height levels (m), of type ``h_type`` and with respect to
        ``h_reference``. A scalar, a 1D array/list of heights, or a
        multidimensional array with its vertical axis at ``vertical_dim`` and the
        other axes matching ``data``. Unlike the pressure counterpart it cannot be
        omitted: the heights of the coordinate levels are not an implicit target.
    standard_name : str | None
        CF standard_name of the vertical coordinate. Required unless it is set on a
        :class:`ParametricCoordinate` passed as ``terms``.
    terms : mapping or ParametricCoordinate | None
        Mapping of CF formula term names to scalar or array values, or a
        :class:`ParametricCoordinate` carrier describing the vertical coordinate of
        ``data``. Required for the array backend; see the module docstring.
    half_terms : mapping | None
        Level-dependent terms at half levels: 1D arrays of length ``NLEV + 1`` or
        ``(NLEV, 2)`` CF bounds arrays. Required for the pressure-based coordinates
        (they define the layers of the hydrostatic integration) and for the
        height-based ones without full-level terms.
    t : ArrayLike | None
        Temperature (K) on the same parametric full levels as ``data``. Required
        for the pressure-based coordinates, unused for the height-based ones.
    q : ArrayLike | None
        Specific humidity (kg/kg) on the same levels as ``t``. Required for the
        pressure-based coordinates.
    zs : ArrayLike | None
        Surface geopotential (m2/s2). Required for the pressure-based coordinates
        (except ``h_type="geopotential"`` with ``h_reference="ground"``). For
        ``atmosphere_hybrid_height_coordinate`` it is used as the orography
        (``orog = zs / g``) when the ``orog`` term is not given.
    alpha_top : str
        Method to initialise the alpha parameters at the top of the model
        atmosphere ("ifs" or "arpege"), for the pressure-based coordinates.
    h_type : str
        "geometric" (default) or "geopotential": type of the heights (m).
    h_reference : str
        "ground" (default) or "sea": reference level of the heights.
    interpolation : str
        "linear" (default), "log" or "nearest": interpolation mode in height.
        See :func:`interpolate_monotonic`.
    aux_bottom_data : ArrayLike | None
        Auxiliary data for interpolation to heights below the bottom data level and
        above ``aux_bottom_h``. Can be a scalar or must have the same shape as a
        single level of ``data``.
    aux_bottom_h : ArrayLike | None
        Heights (m) of ``aux_bottom_data``.
    aux_top_data : ArrayLike | None
        Auxiliary data for interpolation to heights above the top data level and
        below ``aux_top_h``.
    aux_top_h : ArrayLike | None
        Heights (m) of ``aux_top_data``.
    half_levels : str
        "bounds" (default) or "midpoint": behaviour when the level interfaces are
        needed but no half-level terms are given. See
        :func:`pressure_on_parametric_levels`.
    units : mapping | None
        Units of the dimensional CF terms: term name -> unit string. See the module
        docstring.
    level_order : str
        Order of the level-dependent terms and of ``data``: "top_to_surface",
        "surface_to_top" or "auto" (default: infer from the values).
    vertical_dim : int
        Axis corresponding to the vertical coordinate in ``data``, ``t``, ``q``, in
        a multidimensional ``target_h`` and in the output. Default is 0 (first axis).

    Returns
    -------
    ArrayLike
        Data interpolated to the height levels of ``target_h``. The axis
        corresponding to the vertical coordinate is defined by ``vertical_dim``.
        Target heights outside the height range of the levels are set to NaN unless
        covered by the ``aux_*`` arguments.

    Raises
    ------
    ValueError
        For missing ``t``/``q``/``zs`` on a pressure-based coordinate, or for the
        errors of :func:`height_on_parametric_levels` (unknown/missing terms,
        incompatible units, missing interfaces).

    See Also
    --------
    interpolate_parametric_to_pressure_levels
    interpolate_hybrid_to_height_levels
    height_on_parametric_levels

    Notes
    -----
    A pressure-based coordinate of the form :math:`p = A + B p_s` whose input has
    half-level terms only, or whose full-level terms are the midpoints of the
    half-level ones, is delegated to :func:`interpolate_hybrid_to_height_levels`,
    so the results are identical to the hybrid definition. Otherwise the heights of
    the levels where the data sits are computed with the same hydrostatic
    integration, evaluated at the formula pressures of the data levels: the
    geopotential thickness is taken to vary linearly in the logarithm of the
    pressure between the knots of the layer scheme (layer interface, hybrid full
    level, layer interface), which reproduces the hybrid heights exactly at the
    midpoints.

    Examples
    --------
    >>> import numpy as np
    >>> from earthkit.meteo.vertical.array import interpolate_parametric_to_height_levels
    >>> data = np.array([1.0, 2.0])
    >>> h = interpolate_parametric_to_height_levels(
    ...     data,
    ...     [2000.0],
    ...     standard_name="atmosphere_hybrid_height_coordinate",
    ...     terms={"a": [4000.0, 2000.0], "b": [0.5, 0.9], "orog": 100.0},
    ... )
    """
    _check_half_levels(half_levels)
    _check_alpha_top(alpha_top)
    if h_type not in ("geometric", "geopotential"):
        raise ValueError(f"Unknown h_type '{h_type}'. Use 'geometric' or 'geopotential'.")
    if h_reference not in ["sea", "ground"]:
        raise ValueError(f"Unknown '{h_reference=}'. Use 'sea' or 'ground'.")
    level_order = _check_level_order(level_order)
    if target_h is None:
        raise ValueError(
            "The target height levels (target_h) are required: they cannot be inferred from the vertical "
            "coordinate, as interpolate_hybrid_to_height_levels also requires them."
        )

    # the field is the first argument, the coordinate is carried by 'terms' (a
    # mapping of CF formula terms or a ParametricCoordinate), which is the data
    # argument of the array engine.
    ctx = _prepare(
        terms if terms is not None else {},
        standard_name,
        None,
        half_terms,
        units,
        level_order,
        flavour="height",
        zs=zs,
        extra=(data, target_h, t, q),
    )
    xp = ctx.xp

    field = _field_levels(data, ctx, vertical_dim, xp, "data")
    _align_surface(ctx, tuple(field.shape[1:]))
    target, target_levels = _target_levels(target_h, ctx, vertical_dim, xp)
    drop = _subset_drop(ctx, field.shape[0], "data")

    if _is_height_coordinate(ctx.sn):
        # -------- height-based coordinates: the heights come from the formula --------
        # the formula describes all the levels of the coordinate: the subset is applied here
        h = _formula_height_at_levels(ctx, half_levels, h_type, h_reference)
        if drop:
            h = h[drop:, ...]
    else:
        # -------- pressure-based coordinates: hydrostatic integration --------
        if t is None or q is None:
            raise ValueError(
                f"t and q are required to compute the height on the pressure-based CF coordinate '{ctx.sn}' "
                "(hydrostatic integration)."
            )
        if zs is None and not (h_type == "geopotential" and h_reference == "ground"):
            raise ValueError(
                "zs (surface geopotential, m2/s2) is required unless h_type='geopotential' and h_reference='ground'."
            )
        tv = _field_levels(t, ctx, vertical_dim, xp, "t")
        qv = _field_levels(q, ctx, vertical_dim, xp, "q")
        if tv.shape[0] != field.shape[0] or qv.shape[0] != field.shape[0]:
            raise ValueError(
                f"t and q must have the same number of levels as data ({field.shape[0]}): "
                f"got {tv.shape[0]} and {qv.shape[0]}."
            )
        _ensure_half(ctx, half_levels)

        ab = _ab_delegation(ctx)
        if ab is not None:
            A, B, sp = ab
            res = interpolate_hybrid_to_height_levels(
                field,
                target,
                tv,
                qv,
                zs,
                sp,
                A,
                B,
                alpha_top=alpha_top,
                h_type=h_type,
                h_reference=h_reference,
                interpolation=interpolation,
                aux_bottom_data=aux_bottom_data,
                aux_bottom_h=aux_bottom_h,
                aux_top_data=aux_top_data,
                aux_top_h=aux_top_h,
                vertical_dim=0,
            )
            return _restore_target(res, ctx, vertical_dim, target_levels, xp)

        # the integration is already restricted to the layers where the data sits:
        # h has the levels of field, the subset must not be applied again
        h = _hydrostatic_height_at_levels(ctx, tv, qv, zs, half_levels, alpha_top, h_type, h_reference, drop)

    res = interpolate_monotonic(
        data=field,
        coords=h,
        target_coords=target,
        interpolation=interpolation,
        aux_min_level_data=aux_bottom_data,
        aux_min_level_coord=aux_bottom_h,
        aux_max_level_data=aux_top_data,
        aux_max_level_coord=aux_top_h,
        vertical_dim=0,
    )
    return _restore_target(res, ctx, vertical_dim, target_levels, xp)


def relative_geopotential_thickness_on_parametric_levels(
    t: ArrayLike,
    q: ArrayLike,
    standard_name: str | None = None,
    terms: Mapping[str, Any] | None = None,
    half_terms: Mapping[str, Any] | None = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    units: Mapping[str, str] | None = None,
    level_order: Literal["auto", "top_to_surface", "surface_to_top"] = "auto",
    vertical_dim: int = 0,
) -> Any:
    r"""Compute the geopotential thickness between the surface and CF parametric full levels.

    Counterpart of :func:`relative_geopotential_thickness_on_hybrid_levels` for the
    CF (Appendix D) pressure-based parametric vertical coordinates (see the module
    docstring). Height-based coordinates raise a ValueError.

    Parameters
    ----------
    t : ArrayLike
        Temperature (K) on the parametric full levels. The vertical axis is defined
        by ``vertical_dim``. A contiguous level range including the bottom-most
        level is allowed, as in the hybrid functions.
    q : ArrayLike
        Specific humidity (kg/kg). Must have the same shape, level range and order
        as ``t``.
    standard_name : str | None
        CF standard_name of the vertical coordinate. Required unless it is set on a
        :class:`ParametricCoordinate` passed as ``terms``.
    terms : mapping or ParametricCoordinate | None
        Mapping of CF formula term names to values (or a
        :class:`ParametricCoordinate` carrier): the surface pressure ``ps`` and the
        level-dependent terms, see the module docstring. Required for the array
        backend.
    half_terms : mapping | None
        Level-dependent terms at half levels: 1D arrays of length ``NLEV + 1`` or
        ``(NLEV, 2)`` CF bounds arrays. They define the layers of the integration.
    alpha_top : str
        Method to initialise the alpha parameters at the top of the model
        atmosphere ("ifs" or "arpege"). See :func:`pressure_on_hybrid_levels`.
    half_levels : str
        "bounds" (default) or "midpoint": behaviour when no half-level terms are
        given. See :func:`pressure_on_parametric_levels`.
    units : mapping | None
        Units of the dimensional CF terms: term name -> unit string. See the module
        docstring.
    level_order : str
        Order of the level-dependent terms and of ``t``/``q``: "top_to_surface",
        "surface_to_top" or "auto" (default: infer from the values).
    vertical_dim : int
        Axis corresponding to the vertical coordinate in ``t``, ``q`` and in the
        output. Default is 0 (first axis).

    Returns
    -------
    ArrayLike
        Geopotential thickness (m2/s2) between the surface and the parametric full
        levels. The axis corresponding to the vertical coordinate is defined by
        ``vertical_dim``.

    Raises
    ------
    ValueError
        For height-based coordinates, for missing interfaces that cannot be
        reconstructed, or when a full level pressure falls outside the range
        covered by the layers (the corresponding value is NaN).

    See Also
    --------
    geopotential_on_parametric_levels
    relative_geopotential_thickness_on_hybrid_levels
    pressure_on_parametric_levels

    Notes
    -----
    A coordinate of the form :math:`p = A + B p_s` whose input has half-level terms
    only, or whose full-level terms are the midpoints of the half-level ones, is
    delegated to :func:`relative_geopotential_thickness_on_hybrid_levels`, so the
    results are identical to the hybrid definition. Otherwise the layer scheme of
    the hybrid definition is evaluated at the formula pressures of the levels where
    ``t`` and ``q`` sit (see :func:`_relative_thickness_at_levels`), which
    reproduces the hybrid values exactly at the midpoints.

    Examples
    --------
    >>> import numpy as np
    >>> from earthkit.meteo.vertical.array import relative_geopotential_thickness_on_parametric_levels
    >>> dphi = relative_geopotential_thickness_on_parametric_levels(
    ...     np.array([280.0, 260.0]),
    ...     np.array([1e-3, 5e-4]),
    ...     standard_name="atmosphere_sigma_coordinate",
    ...     terms={"sigma": [0.2, 0.7], "ps": 1e5},
    ...     half_terms={"sigma": [0.0, 0.5, 1.0]},
    ... )
    """
    _check_half_levels(half_levels)
    _check_alpha_top(alpha_top)
    level_order = _check_level_order(level_order)

    if t is None or q is None:
        raise ValueError("t and q are required to compute the geopotential thickness on parametric levels")

    # for the array backend the coordinate is carried by 'terms': a mapping of CF
    # formula terms or a ParametricCoordinate, which is the data argument of the
    # array engine. flavour="height" accepts both coordinate types, the check below
    # restricts it to the pressure-based ones.
    ctx = _prepare(
        terms if terms is not None else {},
        standard_name,
        None,
        half_terms,
        units,
        level_order,
        flavour="height",
        extra=(t, q),
    )
    if _is_height_coordinate(ctx.sn):
        raise _height_based_error(
            ctx.sn,
            "The geopotential thickness is defined by the hydrostatic integration of the pressure. "
            "Use height_on_parametric_levels() for these levels, or interpolate_parametric_to_height_levels() "
            "to interpolate data onto height levels.",
        )
    xp = ctx.xp

    tv = _field_levels(t, ctx, vertical_dim, xp, "t")
    qv = _field_levels(q, ctx, vertical_dim, xp, "q")
    if tv.shape != qv.shape:
        raise ValueError(f"t and q must have the same shape: got {tuple(tv.shape)} and {tuple(qv.shape)}.")
    _align_surface(ctx, tuple(tv.shape[1:]))
    drop = _subset_drop(ctx, tv.shape[0], "t")

    _ensure_half(ctx, half_levels)

    ab = _ab_delegation(ctx)
    if ab is not None:
        A, B, sp = ab
        dphi = relative_geopotential_thickness_on_hybrid_levels(tv, qv, sp, A, B, alpha_top=alpha_top, vertical_dim=0)
        return _finalize(dphi, ctx.top_down, vertical_dim, xp)

    p_half = _formula(ctx.sn, ctx.half, ctx.surface, ctx.scalars, ctx.ndim_s, xp)
    p_levels = _full_pressure(ctx, half_levels, p_half)
    if drop:
        p_half = p_half[drop:, ...]
        p_levels = p_levels[drop:, ...]
    dphi = _relative_thickness_at_levels(p_half, tv, qv, p_levels, alpha_top, xp)
    return _finalize(dphi, ctx.top_down, vertical_dim, xp)


def geopotential_on_parametric_levels(
    t: ArrayLike,
    q: ArrayLike,
    zs: ArrayLike,
    standard_name: str | None = None,
    terms: Mapping[str, Any] | None = None,
    half_terms: Mapping[str, Any] | None = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    units: Mapping[str, str] | None = None,
    level_order: Literal["auto", "top_to_surface", "surface_to_top"] = "auto",
    vertical_dim: int = 0,
) -> Any:
    r"""Compute the geopotential on CF parametric full levels.

    Counterpart of :func:`geopotential_on_hybrid_levels` for the CF (Appendix D)
    pressure-based parametric vertical coordinates (see the module docstring): the
    geopotential is the relative geopotential thickness plus the surface
    geopotential. Height-based coordinates raise a ValueError.

    Parameters
    ----------
    t : ArrayLike
        Temperature (K) on the parametric full levels. See
        :func:`relative_geopotential_thickness_on_parametric_levels`.
    q : ArrayLike
        Specific humidity (kg/kg), same shape and level order as ``t``.
    zs : ArrayLike
        Surface geopotential (m2/s2).
    standard_name : str | None
        CF standard_name of the vertical coordinate. Required unless it is set on a
        :class:`ParametricCoordinate` passed as ``terms``.
    terms : mapping | None
        Mapping of CF formula term names to values (or a
        :class:`ParametricCoordinate`), including the surface pressure ``ps``.
        Required for the array backend.
    half_terms : mapping | None
        Level-dependent terms at half levels (the layers of the integration).
    alpha_top : str
        "ifs" (default) or "arpege": method to initialise the alpha parameters at
        the top of the model atmosphere.
    half_levels : str
        "bounds" (default) or "midpoint": behaviour when no half-level terms are
        given. See :func:`pressure_on_parametric_levels`.
    units : mapping | None
        Units of the dimensional CF terms: term name -> unit string.
    level_order : str
        "top_to_surface", "surface_to_top" or "auto" (default) order of the levels.
    vertical_dim : int
        Axis corresponding to the vertical coordinate in ``t``, ``q`` and in the
        output. Default is 0 (first axis).

    Returns
    -------
    ArrayLike
        Geopotential (m2/s2) on the parametric full levels. The axis corresponding
        to the vertical coordinate is defined by ``vertical_dim``.

    See Also
    --------
    relative_geopotential_thickness_on_parametric_levels
    geopotential_on_hybrid_levels

    Notes
    -----
    The delegation rule of :func:`relative_geopotential_thickness_on_parametric_levels`
    applies, then the surface geopotential ``zs`` is added, exactly as in
    :func:`geopotential_on_hybrid_levels`.

    Examples
    --------
    >>> import numpy as np
    >>> from earthkit.meteo.vertical.array import geopotential_on_parametric_levels
    >>> z = geopotential_on_parametric_levels(
    ...     np.array([280.0, 260.0]),
    ...     np.array([1e-3, 5e-4]),
    ...     100.0,
    ...     standard_name="atmosphere_sigma_coordinate",
    ...     terms={"sigma": [0.2, 0.7], "ps": 1e5},
    ...     half_terms={"sigma": [0.0, 0.5, 1.0]},
    ... )
    """
    dphi = relative_geopotential_thickness_on_parametric_levels(
        t,
        q,
        standard_name=standard_name,
        terms=terms,
        half_terms=half_terms,
        alpha_top=alpha_top,
        half_levels=half_levels,
        units=units,
        level_order=level_order,
        vertical_dim=vertical_dim,
    )
    xp = array_namespace(dphi, zs)
    return dphi + _surface_on_profile(zs, dphi.shape, vertical_dim, xp)
