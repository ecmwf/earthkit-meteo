# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

r"""Parametric vertical levels (CF Appendix D) for xarray objects.

Thin wrappers around the functions of :mod:`earthkit.meteo.vertical.array.parametric`,
which do the computation. The CF metadata of the vertical coordinate is read with
:mod:`earthkit.meteo.vertical.xarray._cf`: open the file with
``xr.open_dataset(f, decode_coords="all")`` so that the formula terms are attached to the
data variables. Dask arrays are computed lazily.

The vertical coordinate is described by its *carrier*: the xarray object the CF
``formula_terms`` are read from.

- :func:`pressure_on_parametric_levels` and :func:`height_on_parametric_levels` compute the
  levels themselves, so the carrier is ``data``: a Dataset (which carries the terms at the
  full *and* at the half levels) or a DataArray (which only carries the terms at the full
  levels, see :mod:`earthkit.meteo.vertical.xarray._cf`).
- The counterparts compute on a field: :func:`interpolate_parametric_to_pressure_levels`,
  :func:`interpolate_parametric_to_height_levels`,
  :func:`geopotential_on_parametric_levels` and
  :func:`relative_geopotential_thickness_on_parametric_levels` take the field first, and
  read the coordinate from ``terms`` when it is an xarray object or a
  :class:`~earthkit.meteo.vertical.array.ParametricCoordinate`, and from the field itself
  otherwise. Pass the Dataset as ``terms`` to compute with its half-level terms:
  ``interpolate_parametric_to_pressure_levels(ds.t, target, terms=ds)``.

``terms`` and ``half_terms`` given as mappings override the terms of the carrier, term by
term: explicitly passed values always take priority. The terms of the carrier are converted
to SI with the units it declares for them *before* the overrides are merged, so that an
override never changes how the terms it does not name are interpreted: the unit of an
overridden term is the one its value brings, i.e. a value which is not a DataArray is taken
as SI (Pa or m), and a DataArray with a ``units`` attribute is converted from that unit.
The surface terms (``ps``,
``orog``, ``zsurf1``, ``zsurf2``) must be numbers or DataArrays whose dimensions are
dimensions of the data: they are broadcast over it, matched by dimension name, so their
dimension order does not need to be the one of the data.

The results keep the layout of the data they are computed on. The level functions have no
field to follow: their outputs have the vertical dimension first, ``vertical_dim`` (by
default the vertical dimension of the CF coordinate) for the full-level ones and
``f"{vertical_dim}_half"`` for the half-level ones, labelled with the values of the
coordinate, or else with the index of the level.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, replace
from typing import Any, Literal, Sequence

import numpy as np

try:
    import xarray as xr
except ImportError as e:
    raise RuntimeError("vertical.xarray.parametric requires xarray") from e

from earthkit.utils.units import are_compatible, convert_array

from earthkit.meteo.utils.decorators import xarray_ufunc

from .. import array
from ..array import parametric as _par
from ..array.parametric import ParametricCoordinate
from . import _cf
from ._wrap import Arg, apply_vertical, check_vertical_dim, levels_arg, profile_arg, single_level_args, temporary_dim
from .hybrid import _HEIGHT_PARAMS, _PRESSURE_PARAMS, _check_alpha_top, _set_param
from .interpolation import _check_height, _paired_aux

__all__ = [
    "pressure_on_parametric_levels",
    "height_on_parametric_levels",
    "interpolate_parametric_to_pressure_levels",
    "interpolate_parametric_to_height_levels",
    "relative_geopotential_thickness_on_parametric_levels",
    "geopotential_on_parametric_levels",
]

# The CF coordinates whose levels are heights, and the outputs each level function accepts.
_HEIGHT_COORDINATES = ("atmosphere_hybrid_height_coordinate", "atmosphere_sleve_coordinate")
_PRESSURE_OUTPUTS = ("full", "half", "alpha", "delta")
_HEIGHT_OUTPUTS = ("full", "half")

# The keyword a surface term of the coordinate is passed to the array function with: the
# terms of the coordinate are inputs of the block, like "sp" is for the hybrid functions.
_TERM = "cf_"

# Values to run an array function on one made-up column: they raise its argument errors
# eagerly (also for dask input) and give the data type of the result, which dask needs. The
# level terms are the real ones; see :func:`_probe`.
_PROBE_KIND = {"pressure": 1e5, "length": 100.0, "dimensionless": 0.5}
_PROBE_ARG = {
    "data": 1.0,
    "t": 250.0,
    "q": 1e-3,
    "zs": 0.0,
    "target_p": 5e4,
    "target_h": 1000.0,
    "aux_bottom_data": 1.0,
    "aux_bottom_p": 6e4,
    "aux_bottom_h": 100.0,
    "aux_top_data": 1.0,
    "aux_top_p": 1e4,
    "aux_top_h": 10000.0,
}


# --------------------------------------------------------------------------------------
# The coordinate, as the array functions want it
# --------------------------------------------------------------------------------------


@dataclass
class _Coordinate:
    """The CF terms of a parametric vertical coordinate, split the way the array backend wants them.

    ``surface`` holds the surface terms: a :class:`xarray.DataArray` with dimensions is
    computed at every point (its block keyword is the term name with the :data:`_TERM`
    prefix), any other value is the same for every point. The level terms are 1D arrays, in
    the order of the levels of the data; the level interfaces may also be ``(NLEV, 2)`` CF
    bounds arrays, which the array backend turns into ``NLEV + 1`` interfaces. ``units``
    holds the unit declared for each term by the carrier: the coordinate which
    :func:`_coordinate` computes on has none left, its terms are all SI (see
    :func:`_si_coordinate`).
    """

    standard_name: str
    vertical_dim: str | None
    nlev: int
    full: dict[str, np.ndarray]
    half: dict[str, np.ndarray]
    surface: dict[str, Any]
    scalar: dict[str, Any]
    units: dict[str, str]

    def fields(self) -> dict[str, xr.DataArray]:
        """The surface terms which are fields, i.e. the ones computed at every point."""
        return {k: v for k, v in self.surface.items() if isinstance(v, xr.DataArray) and v.dims}

    def carrier(self, blocks: Mapping[str, Any]) -> ParametricCoordinate:
        """The :class:`ParametricCoordinate` of one point, with ``blocks`` as surface terms."""
        surface = {k: v for k, v in self.surface.items() if k not in blocks}
        surface.update(blocks)
        return ParametricCoordinate(
            standard_name=self.standard_name,
            full=self.full,
            half=self.half,
            surface=surface,
            scalar=self.scalar,
            units=self.units,
        )


def _term_info(standard_name: str, term: str) -> _par._Term:
    """The CF role and the physical kind of a formula term of a coordinate."""
    table = _par._COORDINATES.get(_par._coordinate_info(standard_name))
    info = table.get(str(term).strip().lower())
    if info is None:
        supported = ", ".join(sorted(table))
        raise ValueError(
            f"Unknown CF formula term '{term}' for the coordinate '{standard_name}'. Supported terms are: {supported}."
        )
    return info


def _role(standard_name: str, term: str) -> str:
    """The CF role ("level", "surface" or "scalar") of a formula term of a coordinate."""
    return _term_info(standard_name, term).role


def _si_factor(standard_name: str, term: str, kind: str, unit: str) -> float:
    """Multiplicative factor converting a unit to the SI unit of the physical kind of a term.

    The same check as in :mod:`earthkit.meteo.vertical.array.parametric`: a unit which does
    not measure the kind the CF formula promises, or which needs an offset, is refused.
    """
    target = _par._SI_TARGET[kind]
    if not are_compatible(unit, target):
        raise ValueError(
            f"Incompatible units '{unit}' for the term '{term}' of the coordinate '{standard_name}': "
            f"a {kind} unit (e.g. '{target}') is required."
        )
    f1 = float(convert_array(1.0, target, unit, errors="raise"))
    f2 = float(convert_array(2.0, target, unit, errors="raise"))
    if not np.isclose(f2, 2.0 * f1, rtol=1e-9, atol=0.0):
        raise ValueError(
            f"Unit '{unit}' for the term '{term}' of the coordinate '{standard_name}' requires an offset "
            "conversion, which is not supported. Please provide the values in SI units (Pa or m)."
        )
    return f1


def _to_si(standard_name: str, term: str, value: Any, unit: Any) -> Any:
    """The values of a term, converted to SI (Pa or m) with the unit they declare.

    A dimensionless term, or one without units, is returned unchanged: a missing unit is SI.
    The values of a :class:`xarray.DataArray` keep their dimensions, which the surface terms
    need; any other value becomes a float array.
    """
    kind = _term_info(standard_name, term).kind
    unit = None if unit is None else str(unit).strip()
    if not unit or kind == _par._DIMENSIONLESS:
        return value
    factor = _si_factor(standard_name, term, kind, unit)
    if isinstance(value, xr.DataArray):
        return value.copy(data=value.data * factor)
    return np.asarray(value, dtype=float) * factor


def _si_coordinate(coordinate: _Coordinate) -> _Coordinate:
    """A coordinate with every term converted to SI with its own unit, and no unit left.

    The full, half, surface and scalar terms are converted *before* the ``terms`` and
    ``half_terms`` overrides are merged: each term keeps the interpretation its carrier gave
    it, whatever the overrides do to the other terms of the same name.
    """
    if not coordinate.units:
        return coordinate
    sn = coordinate.standard_name
    units = {_par._norm_key(k): v for k, v in coordinate.units.items()}

    def convert(group: dict[str, Any]) -> dict[str, Any]:
        return {name: _to_si(sn, name, value, units.get(_par._norm_key(name))) for name, value in group.items()}

    return replace(
        coordinate,
        full=convert(coordinate.full),
        half=convert(coordinate.half),
        surface=convert(coordinate.surface),
        scalar=convert(coordinate.scalar),
        units={},
    )


def _override_value(standard_name: str, term: str, value: Any) -> Any:
    """A term given as an override: SI, unless it is a DataArray which declares its unit."""
    unit = _cf._meta(value, "units") if isinstance(value, xr.DataArray) else None
    return _to_si(standard_name, term, value, unit)


def _as_level(name: str, value: Any) -> np.ndarray:
    """A level-dependent term override, as a 1D float array."""
    values = np.asarray(value.values if isinstance(value, xr.DataArray) else value, dtype=float)
    if values.ndim != 1:
        raise ValueError(f"The level term '{name}' must be a 1D array; got shape {values.shape}.")
    return values


def _from_cf(obj: Any, *, align: Any = None, standard_name: str | None = None) -> _Coordinate:
    """Read the parametric vertical coordinate carried by an xarray object."""
    parsed = _cf._parse(obj, align=align, standard_name=standard_name)
    if parsed is None:
        raise ValueError(
            f"The {_cf._kind(obj)} does not carry a CF parametric vertical coordinate: pass the terms of the "
            "coordinate with the 'terms' argument, or use data with one of the vertical coordinates "
            f'{", ".join(_cf.STANDARD_NAMES)}. Open the file with xr.open_dataset(f, decode_coords="all") to '
            "attach the formula terms to the data."
        )
    sn = parsed.standard_name
    surface, scalar = {}, {}
    for term, var in parsed.other.items():
        if _role(sn, term) == _par._SURFACE:
            surface[term] = var
        else:
            scalar[term] = var.data
    return _Coordinate(
        standard_name=sn,
        vertical_dim=parsed.vertical_dim,
        nlev=parsed.nlev,
        full=parsed.level_values("full") or {},
        half=parsed.level_values("half") or {},
        surface=surface,
        scalar=scalar,
        units=dict(parsed.units),
    )


def _from_carrier(carrier: ParametricCoordinate, *, vertical_dim: str | None) -> _Coordinate:
    """Turn a :class:`ParametricCoordinate` (the neutral carrier) into a :class:`_Coordinate`."""
    sn = _par._coordinate_info(carrier.standard_name)
    for group in (carrier.full, carrier.half, carrier.surface, carrier.scalar):
        for term in group:
            _role(sn, term)
    full = {k: np.asarray(v, dtype=float) for k, v in carrier.full.items()}
    # the interfaces may be given as (NLEV, 2) CF bounds arrays: the array backend turns them
    # into NLEV + 1 interfaces, and the number of levels is read from the 1D arrays
    half = {k: _par._as_half_level(np.asarray(v, dtype=float), k, np) for k, v in carrier.half.items()}
    return _Coordinate(
        standard_name=sn,
        vertical_dim=vertical_dim,
        nlev=_par._resolve_nlev(full, half),
        full=full,
        half=half,
        surface={
            k: (v if isinstance(v, xr.DataArray) else np.asarray(v, dtype=float)) for k, v in carrier.surface.items()
        },
        scalar={k: (v.data if isinstance(v, xr.DataArray) else v) for k, v in carrier.scalar.items()},
        units=dict(carrier.units),
    )


def _merge(coordinate: _Coordinate, terms: Any, half_terms: Any) -> _Coordinate:
    """Apply the ``terms`` and ``half_terms`` arguments to a coordinate read from the data.

    An xarray object or a :class:`ParametricCoordinate` given as ``terms`` is the carrier of
    the coordinate and replaces the one of ``data``; a mapping overrides the terms it names.
    The terms of the carrier are first converted to SI with the units it declares for them
    (see :func:`_si_coordinate`), so that an override cannot change how the terms it does not
    name are interpreted: an override which is not a DataArray is taken as SI, and a
    DataArray which declares a unit is converted with it (see :func:`_override_value`). The
    resulting coordinate is all SI and its units mapping is empty.
    """
    if isinstance(terms, (xr.Dataset, xr.DataArray)):
        return _merge(_from_cf(terms), None, half_terms)
    if isinstance(terms, ParametricCoordinate):
        return _merge(_from_carrier(terms, vertical_dim=coordinate.vertical_dim), None, half_terms)

    coordinate = _si_coordinate(coordinate)
    if terms is None and half_terms is None:
        return coordinate

    sn = coordinate.standard_name
    full, half, surface, scalar = (
        dict(coordinate.full),
        dict(coordinate.half),
        dict(coordinate.surface),
        dict(coordinate.scalar),
    )
    for name, value in (terms or {}).items():
        role = _role(sn, name)
        value = _override_value(sn, name, value)
        if role == _par._LEVEL:
            full[name] = _as_level(name, value)
        elif role == _par._SURFACE:
            surface[name] = value if isinstance(value, xr.DataArray) else np.asarray(value, dtype=float)
        else:
            scalar[name] = np.asarray(value.data if isinstance(value, xr.DataArray) else value, dtype=float)
    for name, value in (half_terms or {}).items():
        if _role(sn, name) != _par._LEVEL:
            raise ValueError(f"Term '{name}' is not a level-dependent term and cannot be given in 'half_terms'.")
        value = _override_value(sn, name, value)
        half[name] = np.asarray(value.values if isinstance(value, xr.DataArray) else value, dtype=float)
    # coordinate.units is empty since the conversion above: the merged coordinate is all SI
    return replace(coordinate, full=full, half=half, surface=surface, scalar=scalar)


def _coordinate(data: Any, *, terms: Any, half_terms: Any, align: Any, standard_name: str | None) -> _Coordinate:
    """The coordinate to compute on: read from the carrier, with the overrides applied.

    The carrier is ``data``, unless ``terms`` is itself a carrier: an xarray object (a Dataset
    or a DataArray, which is a mapping too) or a :class:`ParametricCoordinate` carries the
    coordinate instead of the data, which then only gives the layout of the result and the name
    of its vertical dimension.
    """
    if isinstance(terms, ParametricCoordinate):
        # the neutral carrier has no dimension names: the data only gives the vertical one
        parsed = _cf._parse(data, align=None)
        vertical_dim = None if parsed is None else parsed.vertical_dim
        return _merge(_from_carrier(terms, vertical_dim=vertical_dim), None, half_terms)
    if isinstance(terms, (xr.Dataset, xr.DataArray)):
        return _merge(_from_cf(terms, align=align, standard_name=standard_name), None, half_terms)
    return _merge(_from_cf(data, align=align, standard_name=standard_name), terms, half_terms)


def _surface_args(coordinate: _Coordinate, template: xr.DataArray, vertical_dim: str) -> tuple[list[Arg], dict]:
    """The :class:`Arg` of the surface terms which are fields, and the ones of the fixed ones.

    A surface term given as a plain array with dimensions is wrapped into a DataArray with the
    dimensions of ``template``: all of them when it has the shape of the data, else its trailing
    ones, the way the array backend broadcasts a plain array.
    """
    dims = tuple(d for d in template.dims if d != vertical_dim)
    shape = tuple(template.sizes[d] for d in dims)
    surface = {}
    for name, value in coordinate.surface.items():
        if isinstance(value, xr.DataArray) or np.ndim(value) == 0:
            surface[name] = value
            continue
        got, values = np.shape(value), np.asarray(value, dtype=float)
        if got == shape:
            surface[name] = xr.DataArray(values, dims=dims)
        elif 0 < len(got) <= len(shape) and shape[-len(got) :] == got:
            surface[name] = xr.DataArray(values, dims=dims[-len(got) :])
        else:
            raise ValueError(
                f'The surface term "{name}" is an array of shape {got}: pass it as an '
                f"xarray.DataArray to give its dimensions. The data has the dimensions {dims}."
            )
    return single_level_args(template, vertical_dim, **{_TERM + k: v for k, v in surface.items()})


# --------------------------------------------------------------------------------------
# Calling an array function on the blocks of the data
# --------------------------------------------------------------------------------------


def _parametric_block(*, array_func, coordinate: _Coordinate, carrier: str, fixed: dict, vertical_dim, **blocks):
    """Call the array function ``array_func`` on one block, with the coordinate of that point.

    The surface terms of the coordinate are the ``cf_<term>`` keywords: their value at the
    point of the block replaces the ones of ``coordinate``. Any other block (the field, the
    profiles, the target levels, ``zs``) is passed to ``func`` under its own keyword.
    """
    terms = {name.removeprefix(_TERM): value for name, value in blocks.items() if name.startswith(_TERM)}
    for name in terms:
        blocks.pop(_TERM + name)
    return array_func(**{carrier: coordinate.carrier(terms)}, **fixed, **blocks, vertical_dim=vertical_dim)


def _levels_block(*values, names, **kwargs):
    """Block function of a level output: the positional values are named by ``names``."""
    return _parametric_block(**dict(zip(names, values)), **kwargs)


def _probe(func, coordinate: _Coordinate, carrier: str, fixed: dict, extra: dict, inputs: dict) -> list:
    """Run the array function on one made-up column, and return the data type(s) of its result.

    ``inputs`` gives the shape of every block input: the surface terms of the coordinate are
    made up from the value of their CF kind, the other ones from :data:`_PROBE_ARG`, and the
    ones of ``extra`` are the real values. The level terms are the real ones of the
    coordinate, so that the number of levels and the formula it defines are checked.
    """
    blocks = {}
    for name, shape in inputs.items():
        if name.startswith(_TERM):
            kind = _par._COORDINATES[coordinate.standard_name][name.removeprefix(_TERM)].kind
            blocks[name] = np.full(shape, _PROBE_KIND[kind], dtype=float)
        else:
            blocks[name] = np.full(shape, _PROBE_ARG[name], dtype=float)
    blocks.update(extra)
    with np.errstate(all="ignore"):
        res = _parametric_block(
            array_func=func, coordinate=coordinate, carrier=carrier, fixed=fixed, vertical_dim=-1, **blocks
        )
    return [np.asarray(x).dtype for x in res] if isinstance(res, tuple) else [res.dtype]


def _levels_template(coordinate: _Coordinate, *fields: Any) -> xr.DataArray:
    """The DataArray which gives the dimensions of a level output: a surface term, or zs.

    A coordinate without a surface field (the ln-pressure one) has no dimension to follow:
    the output is then the 1D profile of the levels.
    """
    for value in (*coordinate.fields().values(), *fields):
        if isinstance(value, xr.DataArray) and value.dims:
            return value
        if isinstance(value, xr.Dataset):
            # the layout of the terms of a neutral carrier: they have no dimension names
            for name in value.data_vars:
                if value[name].dims:
                    return value[name]
    return xr.DataArray(np.float64(0.0))


def _level_labels(coordinate: _Coordinate, obj: Any, vertical_dim: str | None = None) -> np.ndarray:
    """The values of the vertical dimension of the data, or else the index of the levels.

    ``vertical_dim`` is the name to look for: the one of the output for a level function, where
    the values of the CF coordinate label the levels even when the output dimension is renamed.
    """
    coords = obj.coords if isinstance(obj, (xr.Dataset, xr.DataArray)) else {}
    name = coordinate.vertical_dim if vertical_dim is None else vertical_dim
    values = coords.get(name) if name else None
    if values is None or len(values) != coordinate.nlev:
        return np.arange(coordinate.nlev)
    return np.asarray(values.values)


def _on_levels(
    func,
    coordinate: _Coordinate,
    *,
    singles: list[Arg],
    fixed: dict,
    extra: dict,
    vertical_dim: str,
    outputs: tuple,
    labels: np.ndarray,
    params: dict,
) -> xr.DataArray | tuple:
    """Compute the levels of the coordinate: the surface terms are inputs, the levels are outputs.

    The vertical dimension of the result is the first one, and takes the name
    ``vertical_dim``, or ``f"{vertical_dim}_half"`` for the half levels: the surface terms
    have no vertical dimension, so the dimensions of the data are the ones after it.
    """
    half_dim = f"{vertical_dim}_half"
    dims = {"full": vertical_dim, "alpha": vertical_dim, "delta": vertical_dim, "half": half_dim}
    sizes = {vertical_dim: coordinate.nlev, half_dim: coordinate.nlev + 1}
    out_dims = [dims[o] for o in outputs]
    arrays = [a.data for a in singles] or [xr.DataArray(np.float64(0.0))]
    names = tuple(a.name for a in singles)
    clash = sorted({d for da in arrays for d in da.dims} & set(out_dims))
    if clash:
        raise ValueError(f"The inputs of the computation must not have the vertical dimension(s) {clash}.")

    dtypes = _probe(func, coordinate, "data", fixed, extra, dict.fromkeys(names, ()))
    res = xarray_ufunc(
        _levels_block,
        *arrays,
        xarray_ufunc_kwargs={
            "xarray_apply_ufunc_kwargs": {
                "input_core_dims": [[]] * len(arrays),
                "output_core_dims": [[d] for d in out_dims],
                "output_dtypes": dtypes,
                "dask_gufunc_kwargs": {"output_sizes": {d: sizes[d] for d in set(out_dims)}},
            }
        },
        array_func=func,
        coordinate=coordinate,
        carrier="data",
        fixed=fixed,
        names=names,
        vertical_dim=-1,
        **extra,
    )
    res = res if isinstance(res, tuple) else (res,)
    out = []
    for name, da in zip(outputs, res):
        kind = "half" if name == "half" else "full"
        values = np.arange(coordinate.nlev + 1) if kind == "half" else labels
        da = da.assign_coords({dims[kind]: values})
        da = da.transpose(dims[kind], ...)
        out.append(_set_param(da, params[name]))
    return out[0] if len(out) == 1 else tuple(out)


def _on_field(
    func,
    coordinate: _Coordinate,
    template: xr.DataArray,
    args: list[Arg],
    *,
    fixed: dict,
    vertical_dim: str,
    out_dim: str,
    out_size: int,
    out_labels: np.ndarray,
    param: str | None,
    carrier: str = "terms",
) -> xr.DataArray:
    """Apply the array function ``func`` to a field, keeping its layout, on the given inputs.

    ``carrier`` is the keyword the coordinate is passed to ``func`` with: the counterparts
    take the field as ``data`` and the coordinate as ``terms``, while
    :func:`earthkit.meteo.vertical.array.height_on_parametric_levels` takes the coordinate
    as ``data``.
    """
    surface, extra = _surface_args(coordinate, template, vertical_dim)
    args = [*args, *surface]
    nlev = template.sizes[vertical_dim]
    inputs = {
        a.name: (() if a.core_dim is None else (nlev,) if a.core_dim == vertical_dim else (out_size,)) for a in args
    }
    dtypes = _probe(func, coordinate, carrier, fixed, extra, inputs)
    res = apply_vertical(
        _parametric_block,
        args,
        vertical_dim=vertical_dim,
        out_dim=out_dim,
        out_size=out_size,
        out_labels=out_labels,
        dtype=dtypes[0],
        fixed={"array_func": func, "coordinate": coordinate, "carrier": carrier, "fixed": fixed, **extra},
    )
    return res if param is None else _set_param(res, param)


def _vertical_dim(coordinate: _Coordinate, vertical_dim: str | None) -> str:
    """The vertical dimension: the one which was asked for, or the one of the CF coordinate."""
    if vertical_dim is not None:
        return vertical_dim
    if coordinate.vertical_dim is None:
        raise ValueError('"vertical_dim" must be given: the data does not define one.')
    return coordinate.vertical_dim


def _check_terms(terms: Any, half_terms: Any) -> None:
    """Check the type of the ``terms`` and ``half_terms`` arguments."""
    if terms is not None and not isinstance(terms, (Mapping, ParametricCoordinate, xr.Dataset, xr.DataArray)):
        raise TypeError(
            '"terms" must be a mapping of CF formula term names to values, a ParametricCoordinate or an '
            f"xarray object carrying the coordinate. Found {type(terms)}."
        )
    if half_terms is not None and not isinstance(half_terms, Mapping):
        raise TypeError(f'"half_terms" must be a mapping of CF formula term names to values. Found {type(half_terms)}.')


def _check_levels(coordinate: _Coordinate, obj: xr.DataArray, vertical_dim: str, name: str) -> int:
    """The number of levels of ``obj``, which may be a subset of the ones of the coordinate."""
    nlev = obj.sizes[vertical_dim]
    if nlev > coordinate.nlev:
        raise ValueError(
            f'"{name}" has {nlev} levels along "{vertical_dim}", but the CF coordinate '
            f"'{coordinate.standard_name}' only defines {coordinate.nlev}."
        )
    return nlev


# --------------------------------------------------------------------------------------
# The pressure and the height on the levels of the coordinate
# --------------------------------------------------------------------------------------


def pressure_on_parametric_levels(
    data: xr.Dataset | xr.DataArray,
    standard_name: str | None = None,
    terms: Any = None,
    half_terms: Mapping[str, Any] | None = None,
    output: Literal["full", "half", "alpha", "delta"] | list | tuple = "full",
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    vertical_dim: str | None = None,
) -> xr.DataArray | tuple:
    r"""Compute pressure and related parameters on CF parametric vertical levels.

    A thin wrapper around :func:`earthkit.meteo.vertical.array.pressure_on_parametric_levels`,
    which does the computation (see there for the formulas, the terms and the options). The
    terms of the coordinate are read from the CF metadata of ``data`` (see
    :mod:`earthkit.meteo.vertical.xarray._cf`) and the surface terms are evaluated at every
    point: the pressure of a level is a field, unless the coordinate has no surface term.

    Parameters
    ----------
    data : xarray.Dataset | xarray.DataArray
        Data with a parametric CF vertical coordinate, e.g. ``xr.open_dataset(f,
        decode_coords="all")``. A Dataset carries the terms at the full and at the half
        levels; a DataArray only the ones at the full levels, so the outputs which need the
        level interfaces ("half", "alpha" and "delta") require ``half_terms`` or
        ``half_levels="midpoint"``.
    standard_name : str, optional
        CF standard_name of the vertical coordinate, when ``data`` carries several of them.
    terms : mapping, xarray object or ParametricCoordinate, optional
        Terms overriding the ones read from ``data``, term by term. An xarray object or a
        :class:`~earthkit.meteo.vertical.array.ParametricCoordinate` replaces the coordinate
        of ``data`` entirely.
    half_terms : mapping, optional
        Level-dependent terms at half levels: 1D arrays of length ``NLEV + 1``, or
        ``(NLEV, 2)`` CF bounds arrays.
    output : str | list | tuple
        The outputs to return: "full", "half", "alpha" or "delta", as a single name or a
        list/tuple of names. Default is "full". See the array function.
    half_levels : {"bounds", "midpoint"}
        What to do when the level interfaces are needed and the data does not define them:
        "bounds" (default) raises a ValueError, "midpoint" reconstructs them from the
        full-level terms.
    alpha_top : {"ifs", "arpege"}
        Initialisation of the alpha parameter at the top of the model atmosphere.
    vertical_dim : str, optional
        Name of the vertical dimension of the full-level outputs. Defaults to the vertical
        dimension of the CF coordinate. The "half" output has the dimension
        ``f"{vertical_dim}_half"``, since it has one level more.

    Returns
    -------
    xarray.DataArray | tuple
        One DataArray per requested output, in the order of ``output``. The vertical
        dimension comes first, followed by the dimensions of the surface terms of the
        coordinate. Each result is named and described by the parameter of the FieldList
        version of this function, as in :func:`pressure_on_hybrid_levels`: "pres" and
        "pres_half" (both with the "standard_name" "air_pressure"), "hybrid_delta" and
        "hybrid_alpha".

    Raises
    ------
    ValueError
        When ``data`` carries no parametric CF vertical coordinate and ``terms`` does not
        give one, when it carries several and ``standard_name`` does not select one, when
        the coordinate is a height-based one (use :func:`height_on_parametric_levels`) or
        when the level interfaces are needed and are not available.

    See Also
    --------
    earthkit.meteo.vertical.array.pressure_on_parametric_levels
    height_on_parametric_levels
    """
    _check_terms(terms, half_terms)
    _check_alpha_top(alpha_top)
    coordinate = _coordinate(data, terms=terms, half_terms=half_terms, align=None, standard_name=standard_name)
    if coordinate.standard_name in _HEIGHT_COORDINATES:
        raise ValueError(
            f"The CF coordinate '{coordinate.standard_name}' is a height-based coordinate. "
            "Use height_on_parametric_levels() to compute heights on these levels."
        )
    vertical_dim = _vertical_dim(coordinate, vertical_dim)
    outputs = _par._check_output(output, _PRESSURE_OUTPUTS)
    singles, extra = _surface_args(coordinate, _levels_template(coordinate, data), vertical_dim)
    return _on_levels(
        array.pressure_on_parametric_levels,
        coordinate,
        singles=singles,
        fixed={"half_levels": half_levels, "alpha_top": alpha_top, "output": outputs},
        extra=extra,
        vertical_dim=vertical_dim,
        outputs=outputs,
        labels=_level_labels(coordinate, data),
        params=_PRESSURE_PARAMS,
    )


def height_on_parametric_levels(
    data: xr.Dataset | xr.DataArray,
    standard_name: str | None = None,
    terms: Any = None,
    half_terms: Mapping[str, Any] | None = None,
    t: xr.DataArray | None = None,
    q: xr.DataArray | None = None,
    zs: xr.DataArray | float | None = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    output: Literal["full", "half"] | list | tuple = "full",
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    vertical_dim: str | None = None,
) -> xr.DataArray | tuple:
    r"""Compute height on CF parametric vertical levels.

    A thin wrapper around :func:`earthkit.meteo.vertical.array.height_on_parametric_levels`,
    which does the computation (see there for the formulas, the terms and the options).

    For a height-based coordinate (``atmosphere_hybrid_height_coordinate``,
    ``atmosphere_sleve_coordinate``) the height comes from the formula of the coordinate and
    the result has the dimensions of its surface terms. For a pressure-based one it comes
    from the same hydrostatic integration as :func:`height_on_hybrid_levels`, which needs
    ``t``, ``q`` and ``zs``: the result then has the layout of ``t``.

    Parameters
    ----------
    data : xarray.Dataset | xarray.DataArray
        Data with a parametric CF vertical coordinate. See
        :func:`pressure_on_parametric_levels`: a pressure-based coordinate is integrated
        between the level interfaces, so on a DataArray it needs ``half_terms`` or
        ``half_levels="midpoint"``.
    standard_name : str, optional
        CF standard_name of the vertical coordinate, when ``data`` carries several of them.
    terms : mapping, xarray object or ParametricCoordinate, optional
        Terms overriding the ones read from ``data``, term by term.
    half_terms : mapping, optional
        Level-dependent terms at half levels.
    t : xarray.DataArray, optional
        Temperature (K) on the parametric full levels. Required for a pressure-based
        coordinate, unused for a height-based one.
    q : xarray.DataArray, optional
        Specific humidity (kg/kg) on the same levels as ``t``. Required for a pressure-based
        coordinate.
    zs : xarray.DataArray or float, optional
        Surface geopotential (m2/s2): a number or a DataArray without ``vertical_dim`` whose
        dimensions are dimensions of ``t``. Required for a pressure-based coordinate unless
        ``h_type`` is "geopotential" and ``h_reference`` is "ground"; for the
        ``atmosphere_hybrid_height_coordinate`` it is used as the orography when the
        ``orog`` term is not defined.
    alpha_top : {"ifs", "arpege"}
        Initialisation of the alpha parameter at the top of the model atmosphere.
    h_type : {"geometric", "geopotential"}
        Type of height to compute (m).
    h_reference : {"ground", "sea"}
        Reference level of the height.
    output : str | list | tuple
        "full" (default) or "half", or a list/tuple of them. The height at the level
        interfaces is only defined for a height-based coordinate.
    half_levels : {"bounds", "midpoint"}
        What to do when the level interfaces are needed and the data does not define them.
    vertical_dim : str, optional
        Name of the vertical dimension. Defaults to the vertical dimension of the CF
        coordinate, or of ``t`` for a pressure-based coordinate.

    Returns
    -------
    xarray.DataArray | tuple
        One DataArray per requested output, in the order of ``output``, named and described
        by the parameter of the FieldList version of this function ("h" or "gh"), as in
        :func:`earthkit.meteo.vertical.xarray.height_on_hybrid_levels`. For a height-based
        coordinate the vertical dimension (``vertical_dim``, or ``f"{vertical_dim}_half"``
        for "half") comes first, followed by the dimensions of the surface terms; for a
        pressure-based one the layout is the one of ``t``.

    See Also
    --------
    earthkit.meteo.vertical.array.height_on_parametric_levels
    pressure_on_parametric_levels
    """
    _check_terms(terms, half_terms)
    _check_alpha_top(alpha_top)
    _check_height(h_type, h_reference)
    coordinate = _coordinate(data, terms=terms, half_terms=half_terms, align=t, standard_name=standard_name)
    vertical_dim = _vertical_dim(coordinate, vertical_dim)
    outputs = _par._check_output(output, _HEIGHT_OUTPUTS)
    fixed = {"alpha_top": alpha_top, "h_type": h_type, "h_reference": h_reference, "half_levels": half_levels}
    params = dict.fromkeys(outputs, _HEIGHT_PARAMS[(h_type, h_reference)])

    if coordinate.standard_name in _HEIGHT_COORDINATES:
        template = _levels_template(coordinate, zs, data)
        surface, extra = _surface_args(coordinate, template, vertical_dim)
        singles, fixed_zs = single_level_args(template, vertical_dim, zs=zs)
        return _on_levels(
            array.height_on_parametric_levels,
            coordinate,
            singles=[*surface, *singles],
            fixed={**fixed, **fixed_zs, "output": outputs},
            extra=extra,
            vertical_dim=vertical_dim,
            outputs=outputs,
            labels=_level_labels(coordinate, data),
            params=params,
        )

    # a pressure-based coordinate: the hydrostatic integration, on the layout of t
    if zs is None and not (h_type == "geopotential" and h_reference == "ground"):
        raise ValueError('"zs" must be provided unless "h_type" is "geopotential" and "h_reference" is "ground".')
    for name, value in (("t", t), ("q", q)):
        if not isinstance(value, xr.DataArray):
            raise TypeError(
                f'"{name}" must be an xarray.DataArray: the height of a pressure-based coordinate comes '
                "from the hydrostatic integration between the level interfaces."
            )
    check_vertical_dim(t, vertical_dim)
    nlev = _check_levels(coordinate, t, vertical_dim, "t")
    singles, fixed_zs = single_level_args(t, vertical_dim, zs=zs)
    return _on_field(
        array.height_on_parametric_levels,
        coordinate,
        t,
        [Arg("t", t, vertical_dim), profile_arg("q", q, t, vertical_dim), *singles],
        fixed={**fixed, **fixed_zs, "output": outputs},
        vertical_dim=vertical_dim,
        out_dim=temporary_dim(t, vertical_dim),
        out_size=nlev,
        out_labels=_level_labels(coordinate, t, vertical_dim),
        param=_HEIGHT_PARAMS[(h_type, h_reference)],
        carrier="data",
    )


# --------------------------------------------------------------------------------------
# The interpolation counterparts
# --------------------------------------------------------------------------------------


def interpolate_parametric_to_pressure_levels(
    data: xr.DataArray,
    target_p: Sequence[float] | xr.DataArray,
    standard_name: str | None = None,
    terms: Any = None,
    half_terms: Mapping[str, Any] | None = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: xr.DataArray | float | None = None,
    aux_bottom_p: xr.DataArray | float | None = None,
    aux_top_data: xr.DataArray | float | None = None,
    aux_top_p: xr.DataArray | float | None = None,
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    vertical_dim: str | None = None,
) -> xr.DataArray:
    """Interpolate data from CF parametric full levels to pressure levels.

    A thin wrapper around
    :func:`earthkit.meteo.vertical.array.interpolate_parametric_to_pressure_levels`, which
    does the computation (see there for the details). The data is interpolated from the
    pressure of the levels it sits on: the formula of the CF coordinate it carries, evaluated
    at its full levels.

    Parameters
    ----------
    data : xarray.DataArray
        Data to be interpolated, on the parametric full levels. A contiguous subset of the
        levels of the coordinate, including the bottom-most one, is allowed.
    target_p : sequence of float or xarray.DataArray
        Target pressure levels (Pa): a number, a list or a 1D array, or a DataArray with the
        dimension ``vertical_dim`` holding the target levels. See
        :func:`earthkit.meteo.vertical.xarray.interpolate_hybrid_to_pressure_levels`.
    standard_name : str, optional
        CF standard_name of the vertical coordinate, when the carrier carries several.
    terms : mapping, xarray object or ParametricCoordinate, optional
        Terms overriding the ones of the carrier, term by term; an xarray object or a
        :class:`~earthkit.meteo.vertical.array.ParametricCoordinate` is the carrier of the
        coordinate, instead of ``data``. Pass the Dataset to compute with its half-level
        terms.
    half_terms : mapping, optional
        Level-dependent terms at half levels.
    alpha_top : {"ifs", "arpege"}
        Initialisation of the alpha parameter at the top of the model atmosphere.
    interpolation : {"linear", "log", "nearest"}
        Interpolation mode.
    aux_bottom_data : xarray.DataArray or float, optional
        Auxiliary data for the levels below the bottom one, with ``aux_bottom_p``.
    aux_bottom_p : xarray.DataArray or float, optional
        Pressures (Pa) of ``aux_bottom_data``.
    aux_top_data : xarray.DataArray or float, optional
        Auxiliary data for the levels above the top one, with ``aux_top_p``.
    aux_top_p : xarray.DataArray or float, optional
        Pressures (Pa) of ``aux_top_data``.
    half_levels : {"bounds", "midpoint"}
        What to do when the level interfaces are needed and the carrier does not define them.
    vertical_dim : str, optional
        Name of the vertical dimension. Defaults to the vertical dimension of the CF
        coordinate.

    Returns
    -------
    xarray.DataArray
        Data on the target pressure levels, with the layout, the name and the attributes of
        ``data``; ``vertical_dim`` keeps its position, is labelled with the target levels and
        has the size of their number. The values are NaN where the interpolation is not
        possible.

    See Also
    --------
    earthkit.meteo.vertical.array.interpolate_parametric_to_pressure_levels
    interpolate_hybrid_to_pressure_levels
    """
    _check_terms(terms, half_terms)
    _check_alpha_top(alpha_top)
    _paired_aux(
        aux_bottom_data=aux_bottom_data, aux_bottom_p=aux_bottom_p, aux_top_data=aux_top_data, aux_top_p=aux_top_p
    )
    coordinate = _coordinate(data, terms=terms, half_terms=half_terms, align=data, standard_name=standard_name)
    vertical_dim = _vertical_dim(coordinate, vertical_dim)
    check_vertical_dim(data, vertical_dim)
    # the data may miss levels at the top of the atmosphere: the number is not used, only checked
    _check_levels(coordinate, data, vertical_dim, "data")

    out_dim = temporary_dim(data, vertical_dim)
    target, labels = levels_arg("target_p", target_p, data, vertical_dim, out_dim)
    singles, extra = single_level_args(
        data,
        vertical_dim,
        aux_bottom_data=aux_bottom_data,
        aux_bottom_p=aux_bottom_p,
        aux_top_data=aux_top_data,
        aux_top_p=aux_top_p,
    )
    return _on_field(
        array.interpolate_parametric_to_pressure_levels,
        coordinate,
        data,
        [Arg("data", data, vertical_dim), target, *singles],
        fixed={"alpha_top": alpha_top, "interpolation": interpolation, "half_levels": half_levels, **extra},
        vertical_dim=vertical_dim,
        out_dim=out_dim,
        out_size=len(labels),
        out_labels=labels,
        param=None,
    )


def interpolate_parametric_to_height_levels(
    data: xr.DataArray,
    target_h: Sequence[float] | xr.DataArray,
    standard_name: str | None = None,
    terms: Any = None,
    half_terms: Mapping[str, Any] | None = None,
    t: xr.DataArray | None = None,
    q: xr.DataArray | None = None,
    zs: xr.DataArray | float | None = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: xr.DataArray | float | None = None,
    aux_bottom_h: xr.DataArray | float | None = None,
    aux_top_data: xr.DataArray | float | None = None,
    aux_top_h: xr.DataArray | float | None = None,
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    vertical_dim: str | None = None,
) -> xr.DataArray:
    """Interpolate data from CF parametric full levels to height levels.

    A thin wrapper around
    :func:`earthkit.meteo.vertical.array.interpolate_parametric_to_height_levels`, which does
    the computation (see there for the details). For a height-based coordinate the height of
    the levels comes from the formula of the coordinate; for a pressure-based one it comes
    from the hydrostatic integration, which needs ``t``, ``q`` and ``zs``.

    Parameters
    ----------
    data : xarray.DataArray
        Data to be interpolated, on the parametric full levels.
    target_h : sequence of float or xarray.DataArray
        Target height levels (m), of type ``h_type`` and with respect to ``h_reference``.
        Unlike the target of :func:`interpolate_parametric_to_pressure_levels` it cannot be
        omitted.
    standard_name : str, optional
        CF standard_name of the vertical coordinate, when the carrier carries several.
    terms : mapping, xarray object or ParametricCoordinate, optional
        Terms overriding the ones of the carrier; an xarray object is the carrier.
    half_terms : mapping, optional
        Level-dependent terms at half levels.
    t : xarray.DataArray, optional
        Temperature (K) on the same levels as ``data``. Required for a pressure-based
        coordinate.
    q : xarray.DataArray, optional
        Specific humidity (kg/kg) on the same levels as ``t``. Required for a pressure-based
        coordinate.
    zs : xarray.DataArray or float, optional
        Surface geopotential (m2/s2). See :func:`height_on_parametric_levels`.
    alpha_top : {"ifs", "arpege"}
        Initialisation of the alpha parameter at the top of the model atmosphere.
    h_type : {"geometric", "geopotential"}
        Type of height.
    h_reference : {"ground", "sea"}
        Reference level of the height.
    interpolation : {"linear", "log", "nearest"}
        Interpolation mode.
    aux_bottom_data : xarray.DataArray or float, optional
        Auxiliary data for the levels below the bottom one, with ``aux_bottom_h``.
    aux_bottom_h : xarray.DataArray or float, optional
        Heights (m) of ``aux_bottom_data``.
    aux_top_data : xarray.DataArray or float, optional
        Auxiliary data for the levels above the top one, with ``aux_top_h``.
    aux_top_h : xarray.DataArray or float, optional
        Heights (m) of ``aux_top_data``.
    half_levels : {"bounds", "midpoint"}
        What to do when the level interfaces are needed and the carrier does not define them.
    vertical_dim : str, optional
        Name of the vertical dimension. Defaults to the vertical dimension of the CF
        coordinate.

    Returns
    -------
    xarray.DataArray
        Data on the target height levels, labelled in m. See
        :func:`interpolate_parametric_to_pressure_levels`.

    See Also
    --------
    earthkit.meteo.vertical.array.interpolate_parametric_to_height_levels
    interpolate_hybrid_to_height_levels
    """
    _check_terms(terms, half_terms)
    _check_alpha_top(alpha_top)
    _check_height(h_type, h_reference)
    _paired_aux(
        aux_bottom_data=aux_bottom_data, aux_bottom_h=aux_bottom_h, aux_top_data=aux_top_data, aux_top_h=aux_top_h
    )
    coordinate = _coordinate(data, terms=terms, half_terms=half_terms, align=data, standard_name=standard_name)
    height_based = coordinate.standard_name in _HEIGHT_COORDINATES
    if not height_based:
        for name, value in (("t", t), ("q", q)):
            if not isinstance(value, xr.DataArray):
                raise TypeError(
                    f'"{name}" must be an xarray.DataArray: the height of a pressure-based coordinate comes '
                    "from the hydrostatic integration between the level interfaces."
                )
        # for a height-based coordinate the orography of the coordinate is the surface, so zs is optional
        if zs is None and not (h_type == "geopotential" and h_reference == "ground"):
            raise ValueError('"zs" must be provided unless "h_type" is "geopotential" and "h_reference" is "ground".')

    vertical_dim = _vertical_dim(coordinate, vertical_dim)
    check_vertical_dim(data, vertical_dim)
    _check_levels(coordinate, data, vertical_dim, "data")
    out_dim = temporary_dim(data, vertical_dim)
    target, labels = levels_arg("target_h", target_h, data, vertical_dim, out_dim)
    singles, extra = single_level_args(
        data,
        vertical_dim,
        zs=zs,
        aux_bottom_data=aux_bottom_data,
        aux_bottom_h=aux_bottom_h,
        aux_top_data=aux_top_data,
        aux_top_h=aux_top_h,
    )
    args = [Arg("data", data, vertical_dim), target]
    if not height_based:
        args += [profile_arg("t", t, data, vertical_dim), profile_arg("q", q, data, vertical_dim)]
    return _on_field(
        array.interpolate_parametric_to_height_levels,
        coordinate,
        data,
        [*args, *singles],
        fixed={
            "alpha_top": alpha_top,
            "h_type": h_type,
            "h_reference": h_reference,
            "interpolation": interpolation,
            "half_levels": half_levels,
            **extra,
        },
        vertical_dim=vertical_dim,
        out_dim=out_dim,
        out_size=len(labels),
        out_labels=labels,
        param=None,
    )


# --------------------------------------------------------------------------------------
# Geopotential thickness and geopotential
# --------------------------------------------------------------------------------------


def relative_geopotential_thickness_on_parametric_levels(
    t: xr.DataArray,
    q: xr.DataArray,
    standard_name: str | None = None,
    terms: Any = None,
    half_terms: Mapping[str, Any] | None = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    vertical_dim: str | None = None,
) -> xr.DataArray:
    """Compute the geopotential thickness between the surface and CF parametric full levels.

    A thin wrapper around
    :func:`earthkit.meteo.vertical.array.relative_geopotential_thickness_on_parametric_levels`,
    which does the computation (see there for the details).

    Parameters
    ----------
    t : xarray.DataArray
        Temperature (K) on the parametric full levels, carrying the CF vertical coordinate.
    q : xarray.DataArray
        Specific humidity (kg/kg) on the same levels as ``t``.
    standard_name : str, optional
        CF standard_name of the vertical coordinate, when the carrier carries several.
    terms : mapping, xarray object or ParametricCoordinate, optional
        Terms overriding the ones of the carrier; an xarray object is the carrier of the
        coordinate, instead of ``t``.
    half_terms : mapping, optional
        Level-dependent terms at half levels: they define the layers of the integration.
    alpha_top : {"ifs", "arpege"}
        Initialisation of the alpha parameter at the top of the model atmosphere.
    half_levels : {"bounds", "midpoint"}
        What to do when the level interfaces are needed and the carrier does not define them.
    vertical_dim : str, optional
        Name of the vertical dimension. Defaults to the vertical dimension of the CF
        coordinate.

    Returns
    -------
    xarray.DataArray
        Geopotential thickness (m2/s2) between the surface and the parametric full levels,
        with the layout of ``t``, named "rel_geopot_thick" as in
        :func:`earthkit.meteo.vertical.xarray.relative_geopotential_thickness_on_hybrid_levels`.

    Raises
    ------
    ValueError
        When the coordinate is a height-based one: the thickness is only defined for a
        pressure-based coordinate.

    See Also
    --------
    earthkit.meteo.vertical.array.relative_geopotential_thickness_on_parametric_levels
    geopotential_on_parametric_levels
    """
    _check_terms(terms, half_terms)
    _check_alpha_top(alpha_top)
    coordinate = _coordinate(t, terms=terms, half_terms=half_terms, align=t, standard_name=standard_name)
    vertical_dim = _vertical_dim(coordinate, vertical_dim)
    check_vertical_dim(t, vertical_dim)
    nlev = _check_levels(coordinate, t, vertical_dim, "t")
    return _on_field(
        array.relative_geopotential_thickness_on_parametric_levels,
        coordinate,
        t,
        [Arg("t", t, vertical_dim), profile_arg("q", q, t, vertical_dim)],
        fixed={"alpha_top": alpha_top, "half_levels": half_levels},
        vertical_dim=vertical_dim,
        out_dim=temporary_dim(t, vertical_dim),
        out_size=nlev,
        out_labels=_level_labels(coordinate, t, vertical_dim),
        param="relative_geopotential_thickness",
    )


def geopotential_on_parametric_levels(
    t: xr.DataArray,
    q: xr.DataArray,
    zs: xr.DataArray | float,
    standard_name: str | None = None,
    terms: Any = None,
    half_terms: Mapping[str, Any] | None = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    half_levels: Literal["bounds", "midpoint"] = "bounds",
    vertical_dim: str | None = None,
) -> xr.DataArray:
    """Compute the geopotential on CF parametric full levels.

    A thin wrapper around
    :func:`earthkit.meteo.vertical.array.geopotential_on_parametric_levels`, which does the
    computation (see there for the details): the geopotential is the relative geopotential
    thickness plus the surface geopotential.

    Parameters
    ----------
    t : xarray.DataArray
        Temperature (K) on the parametric full levels, carrying the CF vertical coordinate.
    q : xarray.DataArray
        Specific humidity (kg/kg) on the same levels as ``t``.
    zs : xarray.DataArray or float
        Surface geopotential (m2/s2): a number or a DataArray without ``vertical_dim`` whose
        dimensions are dimensions of ``t``.
    standard_name : str, optional
        CF standard_name of the vertical coordinate, when the carrier carries several.
    terms : mapping, xarray object or ParametricCoordinate, optional
        Terms overriding the ones of the carrier; an xarray object is the carrier.
    half_terms : mapping, optional
        Level-dependent terms at half levels.
    alpha_top : {"ifs", "arpege"}
        Initialisation of the alpha parameter at the top of the model atmosphere.
    half_levels : {"bounds", "midpoint"}
        What to do when the level interfaces are needed and the carrier does not define them.
    vertical_dim : str, optional
        Name of the vertical dimension. Defaults to the vertical dimension of the CF
        coordinate.

    Returns
    -------
    xarray.DataArray
        Geopotential (m2/s2) on the parametric full levels, with the layout of ``t``, named
        "z" as in :func:`earthkit.meteo.vertical.xarray.geopotential_on_hybrid_levels`.

    See Also
    --------
    earthkit.meteo.vertical.array.geopotential_on_parametric_levels
    relative_geopotential_thickness_on_parametric_levels
    """
    _check_terms(terms, half_terms)
    _check_alpha_top(alpha_top)
    coordinate = _coordinate(t, terms=terms, half_terms=half_terms, align=t, standard_name=standard_name)
    vertical_dim = _vertical_dim(coordinate, vertical_dim)
    check_vertical_dim(t, vertical_dim)
    nlev = _check_levels(coordinate, t, vertical_dim, "t")
    singles, extra = single_level_args(t, vertical_dim, zs=zs)
    return _on_field(
        array.geopotential_on_parametric_levels,
        coordinate,
        t,
        [Arg("t", t, vertical_dim), profile_arg("q", q, t, vertical_dim), *singles],
        fixed={"alpha_top": alpha_top, "half_levels": half_levels, **extra},
        vertical_dim=vertical_dim,
        out_dim=temporary_dim(t, vertical_dim),
        out_size=nlev,
        out_labels=_level_labels(coordinate, t, vertical_dim),
        param="geopotential",
    )
