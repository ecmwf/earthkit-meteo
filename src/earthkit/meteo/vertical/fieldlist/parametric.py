# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges or immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

r"""FieldList backends for pressure and height on parametric vertical levels (GRIB).

These functions compute pressure and height on fields sitting on GRIB parametric
level types: "hybrid" (105/109), "hybridPressure" (119), "sigma" (GRIB2 104 / GRIB1 107),
"hybridHeight" (118) and "generalVerticalLayer" (150, DWD ICON). The level definition is
read from the raw metadata (see
:func:`~earthkit.meteo.utils.fieldlist.parametric_level_info_from_fieldlist`) and mapped to
the CF parametric coordinate the level type implements; the computation is then done by the
array backends in :mod:`earthkit.meteo.vertical.array.parametric`:

- hybrid (105/109) and hybridPressure (119): :math:`p = ap + b\, ps` with the half-level
  ``ap``/``b`` coefficients from ``pv`` (delegated to the hybrid functions by the array backend);
- sigma (GRIB2 104 / GRIB1 107): :math:`p = ptop + \sigma (ps - ptop)` with the full-level ``sigma``
  from the scaled level value and ``ptop = 0``; the interfaces are not in the metadata, they
  need ``half_terms`` or ``half_levels="midpoint"``;
- hybridHeight (118): :math:`z = a + b\, orog` with the half-level ``a``/``b`` from ``pv``;
- generalVerticalLayer (150): no formula: the heights of the layers are computed from the
  interface heights of the HHL fields passed as ``terms={"hhl": ...}`` (full level = mean of
  the two bounding interfaces). Their pressure is not defined: ICON writes pressure (P) directly.

Like the other FieldList functions the inputs can hold any number of horizontal columns:
``data`` is split into columns (fields differing only in their vertical level) and each column
is computed separately. The surface pressure is read from the ``sp``/``lnsp`` fields found in
``data`` or given in ``terms={"ps": ...}``, the orography of a "hybridHeight" column from the
``orog`` or surface ``z`` field in ``data``, from ``terms={"orog": ...}`` or from ``zs``.

The level type, levels and output parameters follow the existing hybrid FieldList functions:
the output fields keep the level type and levels of the input column and carry the
``pres``/``pres_half``/``hybrid_delta``/``hybrid_alpha``/height parameters with their units.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Literal

import numpy as np
from earthkit.data import Field, FieldList  # type: ignore[import]
from numpy.typing import ArrayLike

from earthkit.meteo import constants
from earthkit.meteo.utils.fieldlist import (
    CF_HYBRID_HEIGHT,
    CF_HYBRID_SIGMA_PRESSURE,
    CF_SIGMA,
    ParametricLevelInfo,
    _grib_level_type,
    parametric_level_info_from_fieldlist,
)

from .. import array
from ..array.parametric import _COORDINATES, ParametricCoordinate, _classify
from .columns import _group_fields, match_columns, split_columns
from .multicolumn import collect, column_fieldlist, iter_columns
from .vertical import _check_aux_pair, _check_fields, _check_target, _TargetValues

__all__ = [
    "geopotential_on_parametric_levels",
    "height_on_parametric_levels",
    "interpolate_parametric_to_height_levels",
    "interpolate_parametric_to_pressure_levels",
    "pressure_on_parametric_levels",
    "relative_geopotential_thickness_on_parametric_levels",
]

_PRESSURE_PARAMS = {
    "full": "pressure_full_level",
    "half": "pressure_half_level",
    "delta": "hybrid_delta",
    "alpha": "hybrid_alpha",
}

# there are no specific parameters for the geopotential height above the ground/sea
_HEIGHT_PARAMS = {
    ("geopotential", "ground"): "geopotential_height",
    ("geopotential", "sea"): "geopotential_height",
    ("geometric", "ground"): "geometric_height_above_ground",
    ("geometric", "sea"): "geometric_height_above_sea",
}

# CF coordinates whose pressure needs the surface pressure term
_PS_COORDINATES = (CF_HYBRID_SIGMA_PRESSURE, CF_SIGMA)

_HHL = "generalVerticalLayer"


def _field_list(fields: list[Field]) -> FieldList | None:
    """A FieldList built from ``fields``, None when there is no field."""
    return FieldList.from_fields(fields) if fields else None


def _require_profiles(profiles: FieldList | None, name: str = "data") -> FieldList:
    """A profile FieldList, raising when the input only held surface fields."""
    if profiles is None:
        raise ValueError(
            f'"{name}" must contain fields on parametric levels: only surface (sp, lnsp, orog, z) fields were '
            "found. The parametric functions compute the levels the data sits on."
        )
    return profiles


def _single_per_identity(fields: list[Field], column_keys: list[str] | None) -> bool:
    """Whether the fields make up one single-level field for each of their metadata identities."""
    _, _, groups = _group_fields(FieldList.from_fields(fields), "z", column_keys)
    return all(len(group.indices) == 1 for group in groups)


def _surface_pressure(fields: list[Field]) -> FieldList | None:
    """A FieldList of surface pressure fields (Pa) built from sp/lnsp candidates.

    When the list holds both sp and lnsp fields the sp fields are used; a list of lnsp fields
    is converted to pressure (``sp = exp(lnsp)``).
    """
    if any(f.get("parameter.variable") == "sp" for f in fields):
        fields = [f for f in fields if f.get("parameter.variable") == "sp"]
    elif any(f.get("parameter.variable") == "lnsp" for f in fields):
        fields = [
            f.set(values=np.exp(f.to_numpy(copy=False))) if f.get("parameter.variable") == "lnsp" else f for f in fields
        ]
    return _field_list(fields)


def _as_surface_pressure(ps: Any) -> Any:
    """The ps term: a Field/FieldList of sp/lnsp candidates converted to pressure, else unchanged."""
    if isinstance(ps, Field):
        return _surface_pressure([ps])
    if isinstance(ps, FieldList):
        return _surface_pressure(list(ps))
    return ps


def _resolve_ps(term_inputs: dict, ps_in_data: FieldList | None) -> FieldList | Any | None:
    """The surface pressure term: the ps given in terms (fields converted), else the one in the data.

    The fields found in the data have already been converted by :func:`_split_inputs`; the conversion
    must not be applied to them a second time (the values of a converted lnsp field still read as
    "lnsp" in the metadata).
    """
    if term_inputs.get("ps") is not None:
        return _as_surface_pressure(term_inputs["ps"])
    return ps_in_data


def _as_horizontal(value: Any, shape: tuple) -> Any:
    """A scalar surface term (number or 0-d array) broadcast to the horizontal shape of a column."""
    if np.ndim(value) == 0:
        return np.full(shape, float(value))
    return value


def _split_inputs(
    data: FieldList | Field, column_keys: list[str] | None, name: str = "data"
) -> tuple[FieldList, Any, Any, Any]:
    """Split ``data`` into the parametric profile fields and the surface fields found in it.

    Returns ``(profiles, ps, orog, zs)``: ``profiles`` is a FieldList with the fields which are not
    surface pressure/orography/geopotential fields (they must be on parametric levels), the others
    are FieldLists of the detected single-level fields or None. A "z" field is only taken as the
    surface geopotential when it is single-level: a "z" profile stays in ``profiles``.
    """
    fields = [data] if isinstance(data, Field) else list(data)
    profiles: list[Field] = []
    sp: list[Field] = []
    orog: list[Field] = []
    z: list[Field] = []
    for field in fields:
        variable = field.get("parameter.variable")
        if variable in ("sp", "lnsp"):
            sp.append(field)
        elif variable == "orog":
            orog.append(field)
        elif variable == "z":
            z.append(field)
        else:
            profiles.append(field)

    zs: list[Field] = []
    if z:
        if _single_per_identity(z, column_keys):
            zs = z
        else:
            profiles.extend(z)

    return _require_profiles(_field_list(profiles), name), _surface_pressure(sp), _field_list(orog), _field_list(zs)


def _orog_from_zs(zs: Any) -> Any:
    """The orography term (m) from a surface geopotential input (m2/s2)."""
    if isinstance(zs, Field):
        zs = FieldList.from_fields([zs])
    if isinstance(zs, FieldList):
        return FieldList.from_fields([f.set(values=f.to_numpy(copy=False) / constants.g) for f in zs])
    if isinstance(zs, (int, float, np.ndarray)):
        return zs / constants.g
    return zs


def _split_terms(terms: Mapping[str, Any] | None) -> tuple[dict, dict]:
    """Split a terms mapping into the per-column (Field/FieldList/number) and plain term inputs."""
    term_inputs: dict[str, Any] = {}
    plain_terms: dict[str, Any] = {}
    for key, value in (terms or {}).items():
        if value is None:
            continue
        if isinstance(value, (Field, FieldList)) or str(key).strip().lower() in ("ps", "orog", "hhl"):
            term_inputs[str(key).strip().lower()] = value
        else:
            plain_terms[key] = value
    return term_inputs, plain_terms


def _resolve_term(name: str, term_inputs: dict, auto: Any) -> Any:
    """The value of a per-column term input, overriding the fields found in the data."""
    if term_inputs.get(name) is not None:
        return term_inputs[name]
    return auto


def _general_vertical_error(info: ParametricLevelInfo, what: str) -> ValueError:
    """Error for the generalVertical* level types in a pressure-based function."""
    if info.level_type == "generalVertical":
        return ValueError(
            f'"{what}" on "generalVertical" levels are the layer interfaces, not the layers: pass the data on '
            """"generalVerticalLayer" levels and the interface heights as terms={"hhl": ...}. """
            "The pressure of these levels cannot be computed: ICON also writes pressure (P) directly."
        )
    return ValueError(
        f"The pressure of {what} on GRIB '{info.level_type}' levels cannot be computed: this level type has "
        "no coefficients in the metadata and only defines heights (from the interface HHL fields, see "
        """height_on_parametric_levels(data, terms={"hhl": ...})). ICON also writes pressure (P) directly."""
    )


def _check_parametric(info: ParametricLevelInfo | None, what: str) -> ParametricLevelInfo:
    """The level information of a column, raising when it is not on a parametric GRIB level type."""
    if info is None:
        raise ValueError(
            f'"{what}" must hold fields on parametric GRIB levels (one of: hybrid, hybridPressure, sigma, '
            "sigma, hybridHeight, generalVerticalLayer). Use the interpolate_to_pressure_levels or "
            "interpolate_to_height_levels functions for data on pressure or height levels."
        )
    return info


def _check_pressure_based(info: ParametricLevelInfo, standard_name: str | None, what: str) -> None:
    """Raise when the levels of a column are height-based, in a function needing their pressure."""
    if (standard_name or info.standard_name) == CF_HYBRID_HEIGHT:
        raise ValueError(
            f'The "{info.level_type}" levels of "{what}" are height-based (z = a + b orog): no pressure is '
            "associated with them. Use height_on_parametric_levels for the heights of these levels and "
            "interpolate_parametric_to_height_levels to interpolate to height levels."
        )


def _column_coordinate(
    info: ParametricLevelInfo,
    singles: dict[str, Any],
    extra_terms: Mapping[str, Any] | None,
    shape: tuple,
) -> ParametricCoordinate:
    """A fresh ParametricCoordinate for one column: the level terms of the metadata + the surface terms.

    ``extra_terms`` are the plain CF terms given by the caller: they are merged into the
    coordinate afterwards (overriding these values), so a term provided that way (e.g. ``ps``)
    does not need to be in ``singles``. Scalar surface terms are broadcast to the horizontal
    ``shape`` of the column so that the level values have it too.
    """
    coord = info.coordinate
    surface = dict(coord.surface)
    extra_terms = extra_terms or {}
    if info.standard_name in _PS_COORDINATES:
        ps = singles.get("ps")
        if ps is not None:
            surface["ps"] = _as_horizontal(ps, shape)
        elif "ps" not in extra_terms:
            raise ValueError(
                f"The surface pressure of the {info.level_type} levels is unknown: pass an sp (or lnsp) "
                'field in "data", as terms={"ps": FieldList|Field|number}.'
            )
    elif info.standard_name == CF_HYBRID_HEIGHT:
        orog = singles.get("orog")
        if orog is not None:
            surface["orog"] = _as_horizontal(orog, shape)
        elif "orog" not in extra_terms:
            raise ValueError(
                "The orography of the hybridHeight levels is unknown: pass an orog or surface z field in "
                '"data", as terms={"orog": FieldList|Field|number} or as the zs argument (the orography is '
                "then zs / g)."
            )
    return ParametricCoordinate(
        standard_name=coord.standard_name,
        full=dict(coord.full),
        half=dict(coord.half),
        surface=surface,
        scalar=dict(coord.scalar),
        units=dict(coord.units),
        level_order=coord.level_order,
    )


def _merge_terms(
    coord: ParametricCoordinate, plain_terms: Mapping[str, Any] | None, plain_half_terms: Mapping[str, Any] | None
) -> ParametricCoordinate:
    """Merge plain term mappings into the coordinate (for the functions which have no terms slot)."""
    if plain_terms:
        _classify(
            _COORDINATES[coord.standard_name],
            plain_terms,
            coord.full,
            coord.half,
            coord.surface,
            coord.scalar,
            level_target=coord.full,
            origin="terms",
        )
    if plain_half_terms:
        _classify(
            _COORDINATES[coord.standard_name],
            plain_half_terms,
            coord.full,
            coord.half,
            coord.surface,
            coord.scalar,
            level_target=coord.half,
            origin="half_terms",
        )
    return coord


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


def _half_levels(info: ParametricLevelInfo) -> np.ndarray:
    """The level numbers of the layer interfaces enclosing the column (for the "half" output)."""
    if info.top is not None:  # generalVertical*: the interface numbers of the metadata
        return np.concatenate([info.top, info.bottom[-1:]])
    levels = info.levels
    if np.all(levels == np.floor(levels)):
        first, last = int(levels[0]), int(levels[-1])
        if last - first + 1 == len(levels):
            return np.arange(first - 1, last + 1, dtype=float)
    return np.arange(len(levels) + 1, dtype=float)


def _height_from_hhl(hhl: np.ndarray, h_type: str, h_reference: str) -> dict:
    """Heights (m) of a generalVerticalLayer column from its interface heights (m, above sea level).

    ``hhl`` holds the interface values with the vertical axis first (nlev + 1 levels, top ->
    surface). The surface altitude used by ``h_reference="ground"`` is the bottom interface. With
    ``h_type="geometric"`` the heights are returned as they are, with "geopotential" the absolute
    heights are converted to geopotential height before the surface is subtracted.
    """
    surface = hhl[-1]
    if h_reference == "ground" and h_type == "geopotential":
        surface = array.geopotential_height_from_geometric_height(surface)

    res = {}
    for name, z in (("full", 0.5 * (hhl[:-1] + hhl[1:])), ("half", hhl)):
        h = z
        if h_type == "geopotential":
            h = array.geopotential_height_from_geometric_height(h)
        if h_reference == "ground":
            h = h - surface
        res[name] = h
    return res


def _hhl_values(hhl_matched: Any, hhl: Any, col: Any) -> Any:
    """The matched interface height values of a generalVerticalLayer column."""
    values = hhl_matched[col.index] if hhl_matched is not None else hhl
    if not isinstance(values, np.ndarray):
        raise ValueError(
            """The heights of the generalVerticalLayer levels are unknown: pass the interface height fields """
            """(e.g. the ICON HHL fields) as terms={"hhl": FieldList}."""
        )
    nlev = len(col.levels)
    if values.shape[0] != nlev + 1:
        raise ValueError(
            f'"hhl" must hold the {nlev + 1} interfaces enclosing the {nlev} levels of a column: '
            f"found {values.shape[0]} levels."
        )
    return values


def _check_contiguous(info: ParametricLevelInfo) -> None:
    """Check that the layers of a generalVerticalLayer column are contiguous."""
    if len(info.top) > 1 and not np.all(np.diff(info.top) == 1):
        raise ValueError(
            "The generalVerticalLayer levels of a column must be contiguous: the heights are computed "
            f"from the {len(info.top) + 1} enclosing interfaces. Found levels {tuple(info.levels)}."
        )


def pressure_on_parametric_levels(
    data: FieldList | Field,
    standard_name: str | None = None,
    terms: Mapping[str, Any] | None = None,
    half_terms: Mapping[str, Any] | None = None,
    output: Literal["full", "half", "delta", "alpha"] | list | tuple = "full",
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    column_keys: list[str] | None = None,
) -> FieldList | tuple[FieldList, ...]:
    r"""Compute pressure and related parameters on parametric (GRIB) levels.

    ``data`` can hold many horizontal columns (any mix of base times, steps, ensemble members,
    ...), each of them is computed separately. A column is the set of fields that differ only
    in their vertical level, one field for each level. The level definition is read from the
    raw GRIB metadata of the fields: "hybrid" (105/109) and "hybridPressure" (119) from ``NV``
    and ``pv``, "sigma" (GRIB2 104 / GRIB1 107) from the scaled level value (which is the
    sigma, not the rounded ``level``), "hybridHeight" (118) from ``pv``. The pressure of the
    "generalVerticalLayer" (150) levels is not defined.

    Parameters
    ----------
    data: FieldList|Field
        Data on the parametric levels: one field for each full level of every column. It can
        also hold the surface pressure field(s): ``sp`` (Pa) or ``lnsp`` (the surface pressure
        is then ``exp(lnsp)``), used unless the ``ps`` term is given.
    standard_name: str|None
        CF standard_name of the vertical coordinate, overriding the one the GRIB level type is
        mapped to. When None (default) the mapping of the metadata is used.
    terms: mapping|None
        The CF formula terms completing the level definition. The ``ps`` term is required by the
        pressure-based coordinates: a Field or FieldList of surface pressure fields (one per
        column, or a single one for all the columns) or a number, which overrides the surface
        pressure found in the data.
    half_terms: mapping|None
        Level-dependent terms at half levels (1D arrays of length NLEV + 1 or (NLEV, 2) bounds
        arrays), overriding the ``pv`` coefficients of the metadata.
    output: str|list|tuple
        Which outputs to return: "full", "half", "delta" and/or "alpha" (see
        :func:`earthkit.meteo.vertical.array.pressure_on_hybrid_levels`). Default is "full".
    half_levels: {"bounds", "midpoint"}
        What to do when half levels are needed (the "half", "delta" and "alpha" outputs) but the
        metadata has none (the GRIB sigma levels): "bounds" (default) raises a ValueError,
        "midpoint" reconstructs the interfaces from the full-level terms.
    column_keys: list of str|None
        Metadata keys identifying a column, as in the other FieldList functions. Vertical keys
        are not allowed. When None (default) the automatic identity is used.

    Returns
    -------
    FieldList|tuple[FieldList, ...]
        Pressure (Pa) and/or related parameters on the parametric levels, one FieldList per
        requested output type (a single FieldList when only one is requested). The fields of a
        column keep the level type and the levels of the input ("half" uses the numbers of the
        enclosing interfaces); the metadata is copied from the first (lowest level) field of the
        column and the parameter is pres, pres_half, hybrid_delta or hybrid_alpha.

    Raises
    ------
    ValueError
        If an input is not valid, if a column is not on a parametric GRIB level type, if the
        surface pressure is unknown, for the height-based "hybridHeight" levels (use
        :func:`height_on_parametric_levels`) and for the "generalVerticalLayer" levels.

    See Also
    --------
    earthkit.meteo.vertical.array.pressure_on_parametric_levels
    pressure_on_hybrid_levels
    """
    _check_fields(data=data)
    out = _check_output(output, ("full", "half", "delta", "alpha"))
    term_inputs, plain_terms = _split_terms(terms)
    profiles, ps_in_data, _, _ = _split_inputs(data, column_keys)
    ps = _resolve_ps(term_inputs, ps_in_data)

    results: list[list[FieldList]] = [[] for _ in out]
    for col in iter_columns(profiles, "data", column_keys, singles={"ps": ps}):
        info = _check_parametric(parametric_level_info_from_fieldlist(col.fields), "data")
        if info.standard_name is None:
            raise _general_vertical_error(info, "data")
        _check_pressure_based(info, standard_name, "data")
        coord = _column_coordinate(info, {"ps": col.singles["ps"]}, plain_terms, tuple(col.data.shape[1:]))
        res = array.pressure_on_parametric_levels(
            coord,
            standard_name=standard_name,
            terms=plain_terms or None,
            half_terms=half_terms,
            output=list(out),
            half_levels=half_levels,
        )
        if len(out) == 1:
            res = [res]
        for i, key in enumerate(out):
            levels = _half_levels(info) if key == "half" else col.levels
            results[i].append(
                column_fieldlist(
                    res[i],
                    col,
                    vertical={"level_type": info.level_type},
                    levels=levels,
                    param_name=_PRESSURE_PARAMS[key],
                )
            )

    if len(results) == 1:
        return collect(results[0])
    return tuple(collect(r) for r in results)


def height_on_parametric_levels(
    data: FieldList | Field,
    standard_name: str | None = None,
    terms: Mapping[str, Any] | None = None,
    half_terms: Mapping[str, Any] | None = None,
    t: FieldList | Field | None = None,
    q: FieldList | Field | None = None,
    zs: FieldList | Field | None = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    output: Literal["full", "half"] | list | tuple = "full",
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    column_keys: list[str] | None = None,
) -> FieldList | tuple[FieldList, ...]:
    r"""Compute the height on parametric (GRIB) levels.

    For the height-based "hybridHeight" (118) levels the height is evaluated from the CF
    formula :math:`z = a + b\, orog` with the ``pv`` coefficients of the metadata and the
    orography. The height of the "generalVerticalLayer" (150, ICON) levels is computed from the
    layer interface heights (HHL) passed as ``terms={"hhl": ...}``: full level ``k`` is at the
    mean of its two interfaces, half levels are the interfaces. For the pressure-based level
    types (hybrid, hybridPressure, sigma) the height is computed with the hydrostatic
    integration of :func:`height_on_hybrid_levels`, which needs ``t``, ``q``, ``zs`` and the
    surface pressure.

    ``data`` can hold many horizontal columns, each of them computed separately (as in the
    other FieldList functions, see the module docstring).

    Parameters
    ----------
    data: FieldList|Field
        Data on the parametric levels: one field for each full level of every column. For the
        pressure-based coordinates it is normally the temperature and it also provides ``t``
        when ``t`` is None. It can hold the surface pressure (``sp``/``lnsp``), orography
        (``orog``) and surface geopotential (``z``) fields used by the computation.
    standard_name: str|None
        CF standard_name of the vertical coordinate, overriding the one the GRIB level type is
        mapped to.
    terms: mapping|None
        The CF formula terms completing the level definition: ``ps`` and ``orog`` as a Field,
        FieldList or number (see :func:`pressure_on_parametric_levels`); for the
        "generalVerticalLayer" levels the interface height fields as ``hhl``: a FieldList
        holding one interface column of NLEV + 1 fields (levels sorted by their order matching
        the layers) for each column of ``data``, matched like a coordinate.
    half_terms: mapping|None
        Level-dependent terms at half levels, overriding the metadata.
    t: FieldList|Field|None
        Temperature (K) on the same levels as ``data``, when ``data`` is not the temperature.
        Only needed for the pressure-based coordinates.
    q: FieldList|Field|None
        Specific humidity (kg/kg) on the same levels as ``t``. Only needed for the
        pressure-based coordinates.
    zs: FieldList|Field|None
        Surface geopotential (m2/s2) for the hydrostatic integration. When None (default) the
        surface ``z`` field found in ``data`` is used; for "hybridHeight" levels ``zs / g`` is
        used as the orography when no orography field is given.
    alpha_top: {"ifs", "arpege"}
        Alpha initialisation at the top of the model atmosphere (pressure-based coordinates).
    h_type: {"geometric", "geopotential"}
        Type of the returned height (m).
    h_reference: {"ground", "sea"}
        Reference level of the returned height: the surface altitude (the orography, the bottom
        interface for "generalVerticalLayer", or ``zs / g``) is subtracted when "ground".
    output: str|list|tuple
        "full" and/or "half". Half levels are only defined for the height-based coordinates
        ("hybridHeight" and "generalVerticalLayer").
    half_levels: {"bounds", "midpoint"}
        Behaviour when interfaces are needed but the metadata has none (the GRIB sigma levels).
    column_keys: list of str|None
        Metadata keys identifying a column. Vertical keys are not allowed.

    Returns
    -------
    FieldList|tuple[FieldList, ...]
        Height (m) on the parametric levels, one FieldList per requested output type (a single
        FieldList when only one is requested). The fields keep the level type and levels of the
        column and carry the geometric height (h) or geopotential height parameter.

    Raises
    ------
    ValueError
        If an input is not valid, if a required surface field (sp, orog, zs, hhl) is missing or
        if ``data`` is on "generalVertical" (interface) levels.

    See Also
    --------
    earthkit.meteo.vertical.array.height_on_parametric_levels
    height_on_hybrid_levels
    """
    _check_fields(data=data)
    _check_optional_fields(t=t, q=q, zs=zs)
    out = _check_output(output, ("full", "half"))
    if (h_type, h_reference) not in _HEIGHT_PARAMS:
        raise ValueError(
            f"Unknown {h_type=} or {h_reference=}. Use 'geometric' or 'geopotential' for h_type "
            "and 'ground' or 'sea' for h_reference."
        )
    param_name = _HEIGHT_PARAMS[(h_type, h_reference)]

    term_inputs, plain_terms = _split_terms(terms)
    hhl = term_inputs.get("hhl")
    if hhl is not None and not isinstance(hhl, (Field, FieldList)):
        raise ValueError('"hhl" must be a Field or a FieldList of interface height fields.')

    profiles, ps_in_data, orog_in_data, zs_in_data = _split_inputs(data, column_keys)
    ps = _resolve_ps(term_inputs, ps_in_data)
    orog = _resolve_term("orog", term_inputs, orog_in_data)
    if zs is None:
        zs = zs_in_data
    if orog is None and zs is not None:
        orog = _orog_from_zs(zs)

    profiles_inputs = {} if t is None else {"t": t}
    if q is not None:
        profiles_inputs["q"] = q
    singles = {"ps": ps, "orog": orog, "zs": zs}

    hhl_matched = _match_hhl(profiles, hhl, column_keys) if hhl is not None and _profiles_are_hhl(profiles) else None

    results: list[list[FieldList]] = [[] for _ in out]
    for col in iter_columns(profiles, "data", column_keys, profiles=profiles_inputs, singles=singles):
        info = _check_parametric(parametric_level_info_from_fieldlist(col.fields), "data")

        if info.level_type == _HHL:
            _check_contiguous(info)
            heights = _height_from_hhl(_hhl_values(hhl_matched, hhl, col), h_type, h_reference)
            for i, key in enumerate(out):
                levels = _half_levels(info) if key == "half" else col.levels
                results[i].append(
                    column_fieldlist(
                        heights[key],
                        col,
                        vertical={"level_type": info.level_type},
                        levels=levels,
                        param_name=param_name,
                    )
                )
            continue

        if info.standard_name is None:
            raise _general_vertical_error(info, "data")

        coord = _column_coordinate(
            info,
            {"ps": col.singles["ps"], "orog": col.singles["orog"], "zs": col.singles["zs"]},
            plain_terms,
            tuple(col.data.shape[1:]),
        )
        t_values = col.profiles["t"] if t is not None else col.data
        res = array.height_on_parametric_levels(
            coord,
            standard_name=standard_name,
            terms=plain_terms or None,
            half_terms=half_terms,
            t=t_values,
            q=col.profiles.get("q"),
            zs=col.singles["zs"],
            alpha_top=alpha_top,
            h_type=h_type,
            h_reference=h_reference,
            output=list(out),
            half_levels=half_levels,
        )
        if len(out) == 1:
            res = [res]
        for i, key in enumerate(out):
            levels = _half_levels(info) if key == "half" else col.levels
            results[i].append(
                column_fieldlist(
                    res[i],
                    col,
                    vertical={"level_type": info.level_type},
                    levels=levels,
                    param_name=param_name,
                )
            )

    if len(results) == 1:
        return collect(results[0])
    return tuple(collect(r) for r in results)


def _check_optional_fields(**inputs: Any) -> None:
    """Check that the optional Field inputs are Fields or FieldLists when they are given."""
    for name, value in inputs.items():
        if value is not None:
            _check_fields(**{name: value})


def _profiles_are_hhl(profiles: Any) -> bool:
    """Whether the first profile field is on generalVerticalLayer levels (the ICON case)."""
    if not len(profiles):
        return False
    return _grib_level_type(profiles[0]) == _HHL


def _match_hhl(profiles: Any, hhl: Any, column_keys: list[str] | None) -> Any:
    """Match the interface height columns with the data columns (matched by order)."""
    columns = split_columns(profiles, "data", column_keys)
    return match_columns(columns, hhl, "hhl", column_keys, interfaces=True)


def interpolate_parametric_to_pressure_levels(
    data: FieldList,
    target_p: ArrayLike | FieldList | Field,
    standard_name: str | None = None,
    terms: Mapping[str, Any] | None = None,
    half_terms: Mapping[str, Any] | None = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: float | FieldList | Field | None = None,
    aux_bottom_p: float | FieldList | Field | None = None,
    aux_top_data: float | FieldList | Field | None = None,
    aux_top_p: float | FieldList | Field | None = None,
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    column_keys: list[str] | None = None,
) -> FieldList:
    r"""Interpolate data from parametric full levels to pressure levels.

    Counterpart of :func:`interpolate_hybrid_to_pressure_levels` for the parametric GRIB level
    types (see :func:`pressure_on_parametric_levels`). The pressure of the full levels is
    evaluated from the level definition of the metadata: hybrid and hybridPressure (which are
    delegated to the hybrid functions), sigma. The height-based "hybridHeight" levels and the
    "generalVerticalLayer" levels have no pressure: they raise a ValueError.

    Parameters
    ----------
    data: FieldList
        Data to be interpolated, on the parametric full levels: one field for each level of
        every column. Can hold the ``sp``/``lnsp`` surface pressure field(s).
    target_p: ArrayLike|FieldList|Field
        Target pressure(s) (Pa), as in :func:`interpolate_hybrid_to_pressure_levels`.
    standard_name: str|None
        CF standard_name of the vertical coordinate, overriding the one the GRIB level type is
        mapped to.
    terms: mapping|None
        The ``ps`` term (Field, FieldList or number) and any term overriding the
        metadata, as in :func:`pressure_on_parametric_levels`.
    half_terms: mapping|None
        Level-dependent terms at half levels, overriding the metadata.
    alpha_top: {"ifs", "arpege"}
        Alpha initialisation at the top of the model atmosphere.
    interpolation: {"linear", "log", "nearest"}
        Interpolation mode in pressure.
    aux_bottom_data: float|FieldList|Field|None
        Auxiliary data for targets below the bottom data level.
    aux_bottom_p: float|FieldList|Field|None
        Pressure(s) (Pa) of ``aux_bottom_data``.
    aux_top_data: float|FieldList|Field|None
        Auxiliary data for targets above the top data level.
    aux_top_p: float|FieldList|Field|None
        Pressure(s) (Pa) of ``aux_top_data``.
    half_levels: {"bounds", "midpoint"}
        Behaviour when interfaces are needed but the metadata has none.
    column_keys: list of str|None
        Metadata keys identifying a column. Vertical keys are not allowed.

    Returns
    -------
    FieldList
        Data interpolated to the target pressure levels, the fields of a column in the order of
        its targets, on pressure levels, with the metadata of the first (lowest level) field of
        the column.

    Raises
    ------
    ValueError
        If an input is not valid, if the surface pressure is unknown, for the "hybridHeight"
        and "generalVerticalLayer" level types.

    See Also
    --------
    earthkit.meteo.vertical.array.interpolate_parametric_to_pressure_levels
    interpolate_hybrid_to_pressure_levels
    """
    _check_fields(data=data)
    _check_aux_pair("aux_bottom_data", aux_bottom_data, "aux_bottom_p", aux_bottom_p)
    _check_aux_pair("aux_top_data", aux_top_data, "aux_top_p", aux_top_p)
    target_p = _check_target(target_p, "target_p")

    term_inputs, plain_terms = _split_terms(terms)
    profiles, ps_in_data, _, _ = _split_inputs(data, column_keys)
    ps = _resolve_ps(term_inputs, ps_in_data)

    aux = {
        "aux_bottom_data": aux_bottom_data,
        "aux_bottom_p": aux_bottom_p,
        "aux_top_data": aux_top_data,
        "aux_top_p": aux_top_p,
    }

    targets = _TargetValues()
    results = []
    for col in iter_columns(profiles, "data", column_keys, singles={"ps": ps, **aux}, targets={"target_p": target_p}):
        info = _check_parametric(parametric_level_info_from_fieldlist(col.fields), "data")
        if info.standard_name is None:
            raise _general_vertical_error(info, "data")
        _check_pressure_based(info, standard_name, "data")
        coord = _column_coordinate(info, {"ps": col.singles["ps"]}, plain_terms, tuple(col.data.shape[1:]))
        coord = _merge_terms(coord, plain_terms, half_terms)
        target_values, target_levels = targets.get(col.targets["target_p"])
        res = array.interpolate_parametric_to_pressure_levels(
            col.data,
            target_values,
            standard_name=standard_name,
            terms=coord,
            alpha_top=alpha_top,
            interpolation=interpolation,
            **{key: col.singles[key] for key in aux},
            half_levels=half_levels,
        )
        results.append(column_fieldlist(res, col, vertical={"level_type": "pressure"}, levels=target_levels))

    return collect(results)


def interpolate_parametric_to_height_levels(
    data: FieldList,
    target_h: ArrayLike | FieldList | Field,
    standard_name: str | None = None,
    terms: Mapping[str, Any] | None = None,
    half_terms: Mapping[str, Any] | None = None,
    t: FieldList | Field | None = None,
    q: FieldList | Field | None = None,
    zs: FieldList | Field | None = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: float | FieldList | Field | None = None,
    aux_bottom_h: float | FieldList | Field | None = None,
    aux_top_data: float | FieldList | Field | None = None,
    aux_top_h: float | FieldList | Field | None = None,
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    column_keys: list[str] | None = None,
) -> FieldList:
    r"""Interpolate data from parametric full levels to height levels.

    Counterpart of :func:`interpolate_hybrid_to_height_levels` for the parametric GRIB level
    types. The height of the levels comes from :func:`height_on_parametric_levels`: the
    :math:`z = a + b\, orog` formula for "hybridHeight", the interface (HHL) heights for
    "generalVerticalLayer" and the hydrostatic integration for the pressure-based level types
    (which needs ``t``, ``q``, ``zs`` and the surface pressure).

    Parameters
    ----------
    data: FieldList
        Data to be interpolated, on the parametric full levels. Can hold the ``sp``/``lnsp``,
        ``orog`` and surface ``z`` fields.
    target_h: ArrayLike|FieldList|Field
        Target height(s) (m), as in :func:`interpolate_hybrid_to_height_levels`. The type and
        reference of the height are defined by ``h_type`` and ``h_reference``.
    standard_name: str|None
        CF standard_name of the vertical coordinate, overriding the one the GRIB level type is
        mapped to.
    terms: mapping|None
        The ``ps``/``orog`` terms and any term overriding the metadata; the ``hhl`` interface
        fields for the "generalVerticalLayer" levels (see :func:`height_on_parametric_levels`).
    half_terms: mapping|None
        Level-dependent terms at half levels, overriding the metadata.
    t: FieldList|Field|None
        Temperature (K) on the same levels as ``data``, when ``data`` is not the temperature.
        Only needed for the pressure-based level types.
    q: FieldList|Field|None
        Specific humidity (kg/kg) on the same levels as ``t``. Only needed for the
        pressure-based level types.
    zs: FieldList|Field|None
        Surface geopotential (m2/s2). When None (default) the surface ``z`` field found in
        ``data`` is used.
    alpha_top: {"ifs", "arpege"}
        Alpha initialisation at the top of the model atmosphere.
    h_type: {"geometric", "geopotential"}
        Type of the heights the data is interpolated from and to.
    h_reference: {"ground", "sea"}
        Reference level of the heights.
    interpolation: {"linear", "log", "nearest"}
        Interpolation mode in height.
    aux_bottom_data: float|FieldList|Field|None
        Auxiliary data for targets below the bottom data level.
    aux_bottom_h: float|FieldList|Field|None
        Height(s) (m) of ``aux_bottom_data``.
    aux_top_data: float|FieldList|Field|None
        Auxiliary data for targets above the top data level.
    aux_top_h: float|FieldList|Field|None
        Height(s) (m) of ``aux_top_data``.
    half_levels: {"bounds", "midpoint"}
        Behaviour when interfaces are needed but the metadata has none.
    column_keys: list of str|None
        Metadata keys identifying a column. Vertical keys are not allowed.

    Returns
    -------
    FieldList
        Data interpolated to the target height levels, the fields of a column in the order of
        its targets, on height above ground level (``h_reference`` is "ground") or above mean
        sea level, with the metadata of the first (lowest level) field of the column.

    Raises
    ------
    ValueError
        If an input is not valid, if a surface field needed by the computation is missing or if
        ``data`` is on "generalVertical" (interface) levels.

    See Also
    --------
    earthkit.meteo.vertical.array.interpolate_parametric_to_height_levels
    interpolate_hybrid_to_height_levels
    height_on_parametric_levels
    """
    _check_fields(data=data)
    _check_optional_fields(t=t, q=q, zs=zs)
    _check_aux_pair("aux_bottom_data", aux_bottom_data, "aux_bottom_h", aux_bottom_h)
    _check_aux_pair("aux_top_data", aux_top_data, "aux_top_h", aux_top_h)
    if (h_type, h_reference) not in _HEIGHT_PARAMS:
        raise ValueError(
            f"Unknown {h_type=} or {h_reference=}. Use 'geometric' or 'geopotential' for h_type "
            "and 'ground' or 'sea' for h_reference."
        )
    target_h = _check_target(target_h, "target_h")

    term_inputs, plain_terms = _split_terms(terms)
    hhl = term_inputs.get("hhl")
    if hhl is not None and not isinstance(hhl, (Field, FieldList)):
        raise ValueError('"hhl" must be a Field or a FieldList of interface height fields.')

    profiles, ps_in_data, orog_in_data, zs_in_data = _split_inputs(data, column_keys)
    ps = _resolve_ps(term_inputs, ps_in_data)
    orog = _resolve_term("orog", term_inputs, orog_in_data)
    if zs is None:
        zs = zs_in_data
    if orog is None and zs is not None:
        orog = _orog_from_zs(zs)

    profiles_inputs = {} if t is None else {"t": t}
    if q is not None:
        profiles_inputs["q"] = q
    aux = {
        "aux_bottom_data": aux_bottom_data,
        "aux_bottom_h": aux_bottom_h,
        "aux_top_data": aux_top_data,
        "aux_top_h": aux_top_h,
    }
    singles = {"ps": ps, "orog": orog, "zs": zs, **aux}

    hhl_matched = _match_hhl(profiles, hhl, column_keys) if hhl is not None and _profiles_are_hhl(profiles) else None

    if h_reference == "ground":
        vertical = {"level_type": "height_above_ground_level"}
    else:
        vertical = {"level_type": "height_above_mean_sea_level"}

    targets = _TargetValues()
    results = []
    for col in iter_columns(
        profiles, "data", column_keys, profiles=profiles_inputs, singles=singles, targets={"target_h": target_h}
    ):
        info = _check_parametric(parametric_level_info_from_fieldlist(col.fields), "data")
        target_values, target_levels = targets.get(col.targets["target_h"])

        if info.level_type == _HHL:
            _check_contiguous(info)
            h = _height_from_hhl(_hhl_values(hhl_matched, hhl, col), h_type, h_reference)["full"]
            res = array.interpolate_monotonic(
                data=col.data,
                coords=h,
                target_coords=target_values,
                interpolation=interpolation,
                aux_min_level_data=col.singles["aux_bottom_data"],
                aux_min_level_coord=col.singles["aux_bottom_h"],
                aux_max_level_data=col.singles["aux_top_data"],
                aux_max_level_coord=col.singles["aux_top_h"],
            )
            results.append(column_fieldlist(res, col, vertical=vertical, levels=target_levels))
            continue

        if info.standard_name is None:
            raise _general_vertical_error(info, "data")

        coord = _column_coordinate(
            info,
            {"ps": col.singles["ps"], "orog": col.singles["orog"], "zs": col.singles["zs"]},
            plain_terms,
            tuple(col.data.shape[1:]),
        )
        coord = _merge_terms(coord, plain_terms, half_terms)
        t_values = col.profiles["t"] if t is not None else col.data
        res = array.interpolate_parametric_to_height_levels(
            col.data,
            target_values,
            standard_name=standard_name,
            terms=coord,
            t=t_values,
            q=col.profiles.get("q"),
            zs=col.singles["zs"],
            alpha_top=alpha_top,
            h_type=h_type,
            h_reference=h_reference,
            interpolation=interpolation,
            **{key: col.singles[key] for key in aux},
            half_levels=half_levels,
        )
        results.append(column_fieldlist(res, col, vertical=vertical, levels=target_levels))

    return collect(results)


def relative_geopotential_thickness_on_parametric_levels(
    t: FieldList,
    q: FieldList,
    standard_name: str | None = None,
    terms: Mapping[str, Any] | None = None,
    half_terms: Mapping[str, Any] | None = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    column_keys: list[str] | None = None,
) -> FieldList:
    r"""Compute the geopotential thickness between the surface and parametric full levels.

    Counterpart of :func:`relative_geopotential_thickness_on_hybrid_levels` for the parametric
    GRIB level types. The pressure at the layer interfaces is evaluated from the level
    definition of the metadata (hybrid, hybridPressure, sigma); the height-based "hybridHeight"
    and the "generalVerticalLayer" levels raise a ValueError.

    Parameters
    ----------
    t: FieldList
        Temperature (K) on the parametric full levels: one field for each level of every
        column. Can hold the ``sp``/``lnsp`` surface pressure field(s).
    q: FieldList
        Specific humidity (kg/kg). Must have the same columns and levels as ``t``.
    standard_name: str|None
        CF standard_name of the vertical coordinate, overriding the one the GRIB level type is
        mapped to.
    terms: mapping|None
        The ``ps`` term and any term overriding the metadata.
    half_terms: mapping|None
        Level-dependent terms at half levels, overriding the metadata.
    alpha_top: {"ifs", "arpege"}
        Alpha initialisation at the top of the model atmosphere.
    half_levels: {"bounds", "midpoint"}
        Behaviour when interfaces are needed but the metadata has none (the GRIB sigma levels).
    column_keys: list of str|None
        Metadata keys identifying a column. Vertical keys are not allowed.

    Returns
    -------
    FieldList
        Geopotential thickness (m2/s2) between the surface and the parametric full levels, on
        the levels of the columns, with the rel_geopot_thick parameter.

    Raises
    ------
    ValueError
        If an input is not valid, if the surface pressure is unknown or for the height-based
        level types.

    See Also
    --------
    earthkit.meteo.vertical.array.relative_geopotential_thickness_on_parametric_levels
    relative_geopotential_thickness_on_hybrid_levels
    pressure_on_parametric_levels
    """
    _check_fields(t=t, q=q)

    term_inputs, plain_terms = _split_terms(terms)
    profiles, ps_in_data, _, _ = _split_inputs(t, column_keys, name="t")
    ps = _resolve_ps(term_inputs, ps_in_data)

    results = []
    for col in iter_columns(profiles, "t", column_keys, profiles={"q": q}, singles={"ps": ps}):
        info = _check_parametric(parametric_level_info_from_fieldlist(col.fields), "t")
        if info.standard_name is None:
            raise _general_vertical_error(info, "t")
        _check_pressure_based(info, standard_name, "t")
        coord = _column_coordinate(info, {"ps": col.singles["ps"]}, plain_terms, tuple(col.data.shape[1:]))
        coord = _merge_terms(coord, plain_terms, half_terms)
        res = array.relative_geopotential_thickness_on_parametric_levels(
            col.data,
            col.profiles["q"],
            standard_name=standard_name,
            terms=coord,
            alpha_top=alpha_top,
            half_levels=half_levels,
        )
        results.append(
            column_fieldlist(
                res,
                col,
                vertical={"level_type": info.level_type},
                levels=col.levels,
                param_name="relative_geopotential_thickness",
            )
        )

    return collect(results)


def geopotential_on_parametric_levels(
    t: FieldList,
    q: FieldList,
    zs: FieldList | Field | None = None,
    standard_name: str | None = None,
    terms: Mapping[str, Any] | None = None,
    half_terms: Mapping[str, Any] | None = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    column_keys: list[str] | None = None,
) -> FieldList:
    r"""Compute the geopotential on parametric (GRIB) full levels.

    Counterpart of :func:`geopotential_on_hybrid_levels` for the parametric GRIB level types:
    the geopotential is the relative geopotential thickness plus the surface geopotential. The
    height-based "hybridHeight" and the "generalVerticalLayer" levels raise a ValueError.

    Parameters
    ----------
    t: FieldList
        Temperature (K) on the parametric full levels. Can hold the ``sp``/``lnsp`` surface
        pressure field(s) and the surface ``z`` field.
    q: FieldList
        Specific humidity (kg/kg). Must have the same columns and levels as ``t``.
    zs: FieldList|Field|None
        Surface geopotential (m2/s2). When None (default) the surface ``z`` field found in
        ``t`` is used.
    standard_name: str|None
        CF standard_name of the vertical coordinate, overriding the one the GRIB level type is
        mapped to.
    terms: mapping|None
        The ``ps`` term and any term overriding the metadata.
    half_terms: mapping|None
        Level-dependent terms at half levels, overriding the metadata.
    alpha_top: {"ifs", "arpege"}
        Alpha initialisation at the top of the model atmosphere.
    half_levels: {"bounds", "midpoint"}
        Behaviour when interfaces are needed but the metadata has none (the GRIB sigma levels).
    column_keys: list of str|None
        Metadata keys identifying a column. Vertical keys are not allowed.

    Returns
    -------
    FieldList
        Geopotential (m2/s2) on the parametric full levels, on the levels of the columns, with
        the geopotential (z) parameter.

    Raises
    ------
    ValueError
        If an input is not valid, if the surface pressure or geopotential is missing or for the
        height-based level types.

    See Also
    --------
    earthkit.meteo.vertical.array.geopotential_on_parametric_levels
    geopotential_on_hybrid_levels
    relative_geopotential_thickness_on_parametric_levels
    """
    _check_fields(t=t, q=q)
    _check_optional_fields(zs=zs)

    term_inputs, plain_terms = _split_terms(terms)
    profiles, ps_in_data, _, zs_in_data = _split_inputs(t, column_keys, name="t")
    ps = _resolve_ps(term_inputs, ps_in_data)
    if zs is None:
        zs = zs_in_data
    if zs is None:
        raise ValueError(
            'The surface geopotential is unknown: pass it as the "zs" argument or include the surface "z" field in "t".'
        )

    results = []
    for col in iter_columns(profiles, "t", column_keys, profiles={"q": q}, singles={"ps": ps, "zs": zs}):
        info = _check_parametric(parametric_level_info_from_fieldlist(col.fields), "t")
        if info.standard_name is None:
            raise _general_vertical_error(info, "t")
        _check_pressure_based(info, standard_name, "t")
        coord = _column_coordinate(info, {"ps": col.singles["ps"]}, plain_terms, tuple(col.data.shape[1:]))
        coord = _merge_terms(coord, plain_terms, half_terms)
        res = array.geopotential_on_parametric_levels(
            col.data,
            col.profiles["q"],
            col.singles["zs"],
            standard_name=standard_name,
            terms=coord,
            alpha_top=alpha_top,
            half_levels=half_levels,
        )
        results.append(
            column_fieldlist(
                res,
                col,
                vertical={"level_type": info.level_type},
                levels=col.levels,
                param_name="geopotential",
            )
        )

    return collect(results)
