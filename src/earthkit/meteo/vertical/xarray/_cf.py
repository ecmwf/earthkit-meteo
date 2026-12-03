# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

r"""Read the CF (Appendix D) metadata of a parametric vertical coordinate.

In netCDF an atmosphere parametric vertical coordinate is a variable with one of the
:data:`STANDARD_NAMES` below and a ``formula_terms`` attribute mapping the keywords of
the CF formula to variable names, e.g.::

    hybrid:standard_name = "atmosphere_hybrid_sigma_pressure_coordinate"
    hybrid:formula_terms = "ap: ap b: b ps: ps p0: p0"

The values at the half levels (the layer interfaces) are either named by a
``formula_terms`` attribute of the bounds variable (CF 7.1.4, "strict")::

    hybrid_bnds:formula_terms = "ap: ap_bnds b: b_bnds ps: ps p0: p0"

or, in the less restrictive form still written by the IFS and the UM, by a ``bounds``
attribute of each level-dependent term variable ("lenient")::

    ap:bounds = "ap_bnds"     b:bounds = "b_bnds"

Both forms are read here, together with the units of the terms. xarray moves the
``formula_terms`` and ``bounds`` attributes from ``attrs`` to ``encoding`` when it
decodes the coordinates of a file, so both are looked up in both places: open the file
with ``xr.open_dataset(f, decode_coords="all")`` to attach the full-level terms to the
data variables.

:func:`decode` returns the neutral :class:`ParametricCoordinate` evaluated by
:mod:`earthkit.meteo.vertical.array.parametric`. :func:`hybrid_coefficients` and
:func:`auto_coefficients` return the hybrid A/B coefficients, and
:func:`surface_pressure` the ``ps`` term, used by the xarray hybrid functions when
they are not passed.

The functions of this module only read metadata: they never interpolate nor
reconstruct the level interfaces, and they do not change the order of the levels. The
hybrid functions define the full levels as the midpoints of the half levels, so
:func:`hybrid_coefficients` refuses a coordinate whose full levels are not the
midpoints of its bounds (see
:func:`earthkit.meteo.vertical.array.full_levels_are_midpoints`) and one whose levels
are ordered from the surface to the top of the atmosphere, and points to the parametric
functions instead.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

import numpy as np

try:
    import xarray as xr
except ImportError as e:
    raise RuntimeError("vertical.xarray._cf requires xarray") from e

from earthkit.utils.units import are_compatible, convert_array

from ..array import ParametricCoordinate, full_levels_are_midpoints

__all__ = [
    "STANDARD_NAMES",
    "HybridCoefficients",
    "auto_coefficients",
    "decode",
    "find_coordinate",
    "hybrid_coefficients",
    "surface_pressure",
]

_LN_P = "atmosphere_ln_pressure_coordinate"
_SIGMA = "atmosphere_sigma_coordinate"
_HYBRID_SP = "atmosphere_hybrid_sigma_pressure_coordinate"
_HYBRID_SLP = "atmosphere_hybrid_sigma_ln_pressure_coordinate"
_HYBRID_H = "atmosphere_hybrid_height_coordinate"
_SLEVE = "atmosphere_sleve_coordinate"

#: The CF standard_names of the atmosphere parametric vertical coordinates.
STANDARD_NAMES = (_LN_P, _SIGMA, _HYBRID_SP, _HYBRID_SLP, _HYBRID_H, _SLEVE)

# The coordinates that can be written as p = A + B * ps, and whose A/B can therefore be
# read by the hybrid functions. The same set as in the array parametric module.
_AB_COORDINATES = (_LN_P, _SIGMA, _HYBRID_SP)

# The term that CF Appendix D names in the error messages of the hybrid functions.
_PARAMETRIC = "pressure_on_parametric_levels() / height_on_parametric_levels()"

# "keyword: variable" pairs of a formula_terms attribute; the keyword is lower-cased.
_TERM_PATTERN = re.compile(r"([^\s:]+)\s*:\s*([^\s:]+)")


def _meta(obj: Any, key: str) -> Any:
    """A CF attribute of ``obj``, looked up in ``attrs`` and then in ``encoding``.

    ``encoding`` is where xarray leaves the attributes it has decoded, e.g. the
    ``formula_terms`` and ``bounds`` of a coordinate opened with
    ``decode_coords="all"``.
    """
    if obj is None:
        return None
    for source in (getattr(obj, "attrs", None), getattr(obj, "encoding", None)):
        value = source.get(key) if hasattr(source, "get") else None
        if value is not None:
            return value
    return None


def _standard_name(obj: Any) -> str | None:
    """The lower-case CF standard_name of ``obj``, or None."""
    name = _meta(obj, "standard_name")
    return str(name).strip().lower() if name is not None else None


def _term_refs(obj: Any) -> dict[str, str]:
    """The ``formula_terms`` attribute of ``obj`` as {lower-case keyword: variable name}."""
    text = _meta(obj, "formula_terms")
    if text is None:
        return {}
    return {keyword.lower(): name for keyword, name in _TERM_PATTERN.findall(str(text))}


def _kind(obj: Any) -> str:
    return "Dataset" if isinstance(obj, xr.Dataset) else "DataArray"


def _variables(obj: Any) -> dict[str, Any]:
    """The variables a ``formula_terms`` attribute of ``obj`` can refer to."""
    if isinstance(obj, xr.Dataset):
        variables = dict(obj.coords)
        variables.update(dict(obj.data_vars))
        return variables
    if isinstance(obj, xr.DataArray):
        variables = dict(obj.coords)
        if obj.name is not None:
            variables.setdefault(obj.name, obj)
        return variables
    raise TypeError(f'"data" must be an xarray.Dataset or an xarray.DataArray. Found {type(obj)}.')


def find_coordinate(obj: Any, standard_name: str | None = None) -> tuple[str, Any, str] | None:
    """Find the parametric vertical coordinate carried by ``obj``.

    Parameters
    ----------
    obj : xarray.Dataset | xarray.DataArray
        For a DataArray the coordinate is looked for in its coordinates (which is what
        ``xr.open_dataset(f, decode_coords="all")`` fills in); for a Dataset in all its
        variables.
    standard_name : str, optional
        Only consider the coordinate with this CF standard_name.

    Returns
    -------
    tuple (name, variable, standard_name) or None
        None when ``obj`` carries no parametric vertical coordinate.

    Raises
    ------
    ValueError
        When ``standard_name`` is not supported, or when ``obj`` carries several
        parametric vertical coordinates and ``standard_name`` does not select one.
    """
    supported = ", ".join(STANDARD_NAMES)
    if standard_name is not None:
        wanted = str(standard_name).strip().lower()
        if wanted not in STANDARD_NAMES:
            raise ValueError(
                f"Unsupported CF vertical coordinate standard_name '{standard_name}'. Supported are {supported}."
            )
    else:
        wanted = None

    found = [(name, var, sn) for name, var in _variables(obj).items() if (sn := _standard_name(var)) in STANDARD_NAMES]
    if wanted is not None:
        found = [item for item in found if item[2] == wanted]
    if not found:
        return None
    if len(found) > 1:
        names = ", ".join(sorted(name for name, _, _ in found))
        raise ValueError(
            f"The {_kind(obj)} carries several parametric CF vertical coordinates: {names}. "
            "Pass standard_name to select one of them."
        )
    name, var, sn = found[0]
    return name, var, sn


@dataclass
class _Parsed:
    """The resolved CF metadata of one parametric vertical coordinate.

    The terms are kept as xarray variables: the values are only loaded, in the order of
    the dimensions, when they are used.
    """

    standard_name: str
    coord_name: str
    vertical_dim: str
    nlev: int
    data_dims: tuple = ()
    obj_kind: str = "DataArray"
    full: dict[str, Any] = field(default_factory=dict)  # term -> variable at full levels
    half: dict[str, Any] = field(default_factory=dict)  # term -> variable at half levels
    other: dict[str, Any] = field(default_factory=dict)  # term -> surface or scalar variable
    units: dict[str, str] = field(default_factory=dict)  # term -> unit of the data

    def __str__(self) -> str:  # for the error messages
        return f"CF vertical coordinate '{self.coord_name}' ({self.standard_name})"

    # ------------------------------------------------------------------ values

    def _reordered(self, var: Any, order: tuple, term: str) -> Any:
        """``var`` with its dimensions in the order of the ones of ``order`` it has."""
        dims = [d for d in order if d in var.dims]
        if len(dims) != var.ndim:
            unknown = [d for d in var.dims if d not in order]
            raise ValueError(
                f"The term '{term}' of the {self} has the dimensions {tuple(var.dims)}: "
                f"{unknown} is not a dimension of the data {self.data_dims}."
            )
        return var.transpose(*dims) if dims else var

    def surface_dims(self) -> tuple:
        """The dimensions of a surface term, in the order of the data."""
        if not self.data_dims:
            return ()
        return tuple(d for d in self.data_dims if d != self.vertical_dim)

    def values(self, var: Any, term: str) -> Any:
        """The array of a term variable, in a dimension order the array functions accept."""
        if self.vertical_dim in var.dims:
            order = (self.vertical_dim,) + tuple(d for d in var.dims if d != self.vertical_dim)
        elif term in self.half and var.ndim == 1:
            return var.data  # the interfaces, along their own dimension
        else:
            order = self.surface_dims() or var.dims
        return self._reordered(var, order, term).data

    # ------------------------------------------------------------- level terms

    def level_values(self, which: str) -> dict[str, np.ndarray] | None:
        """The float64 level-dependent terms at "full" or "half" levels, or None.

        The ``(NLEV, 2)`` CF bounds arrays of the half-level terms are turned into the
        ``NLEV + 1`` interfaces, in the order of the levels: row ``k`` of a bounds array
        holds the interface facing level ``k-1`` first and the one facing ``k+1`` second.
        """
        variables = self.full if which == "full" else self.half
        if not variables:
            return None
        expected = self.nlev if which == "full" else self.nlev + 1
        terms = {}
        for term, var in variables.items():
            values = np.asarray(self.values(var, term), dtype=float)
            if values.ndim == 2:
                if values.shape[1] != 2:
                    raise ValueError(
                        f"The half-level term '{term}' of the {self} has shape {values.shape}: "
                        "a bounds array must be (NLEV, 2)."
                    )
                values = np.concatenate([values[:1, 0], values[:, 1]])
            if values.ndim != 1 or values.shape[0] != expected:
                got = None if values.ndim != 1 else values.shape[0]
                raise ValueError(
                    f"The {which}-level term '{term}' of the {self} has {got} value(s), {expected} "
                    f"({'NLEV' if which == 'full' else 'NLEV + 1'}) are expected for the {self.nlev} levels "
                    f"of the dimension '{self.vertical_dim}'."
                )
            terms[term] = values
        return terms

    # --------------------------------------------------------- pressure conversion

    def units_of(self, term: str) -> str | None:
        unit = self.units.get(term)
        return str(unit).strip() if unit is not None and str(unit).strip() else None

    def to_pa(self, values: Any, term: str) -> Any:
        """Pressure ``values`` converted to Pa with the unit declared for ``term``.

        A term without units is taken as Pa (the CF canonical unit, e.g. the ``p0`` of
        the IFS output), and the values are returned unchanged.
        """
        unit = self.units_of(term)
        if unit is None:
            return values
        if not are_compatible(unit, "Pa"):
            raise ValueError(
                f"Incompatible units '{unit}' for the term '{term}' of the {self}: "
                "a pressure unit (e.g. 'Pa') is required."
            )
        converted = convert_array(np.asarray(values, dtype=float), "Pa", unit, errors="raise")
        return np.asarray(converted, dtype=float)

    def scalar_pa(self, term: str, needed_by: str) -> float:
        """The value in Pa of a scalar pressure term (``p0``, ``ptop``)."""
        var = self.other.get(term)
        if var is None:
            raise ValueError(
                f"The term '{term}' is required by '{needed_by}' of the {self} but is not in its formula_terms."
            )
        values = np.asarray(var.data, dtype=float)
        if values.size != 1:
            raise ValueError(
                f"The scalar term '{term}' of the {self} must be a single number, got {values.size} values."
            )
        return float(np.asarray(self.to_pa(values, term), dtype=float).reshape(-1)[0])

    # ---------------------------------------------------------------------- A / B

    def ab(self, which: str) -> tuple[np.ndarray, np.ndarray] | None:
        """The hybrid ``A``/``B`` coefficients of the coordinate at "full" or "half" levels.

        ``p = A + B * ps``, in the order of the levels of the data. None when the
        coordinate has no level-dependent term at these levels. The same conversion as
        in the array parametric module: a term omitted from the formula terms is zero.
        """
        terms = self.level_values(which)
        if terms is None:
            return None
        n = self.nlev if which == "full" else self.nlev + 1
        zero = np.zeros(n)
        sn = self.standard_name

        if sn == _HYBRID_SP:
            if "a" in terms and "ap" in terms:
                raise ValueError(
                    f"The terms 'a' and 'ap' are mutually exclusive for the {self}. Give only one of them."
                )
            if "a" in terms:
                A = terms["a"] * self.scalar_pa("p0", "'a'")
            elif "ap" in terms:
                A = np.asarray(self.to_pa(terms["ap"], "ap"), dtype=float)
            else:
                A = zero
            B = terms["b"] if "b" in terms else zero
        elif sn == _SIGMA:
            sigma = terms["sigma"] if "sigma" in terms else zero
            ptop = self.scalar_pa("ptop", "'sigma'") if "ptop" in self.other else 0.0
            A, B = ptop * (1.0 - sigma), sigma
        elif sn == _LN_P:
            lev = terms["lev"] if "lev" in terms else zero
            A, B = self.scalar_pa("p0", "'lev'") * np.exp(-lev), zero
        else:
            raise ValueError(f"The CF vertical coordinate '{sn}' is not of the form p = A + B * ps.")
        return np.asarray(A, dtype=float), np.asarray(B, dtype=float)

    # --------------------------------------------------------------- neutral carrier

    def parametric_coordinate(self) -> ParametricCoordinate:
        """The :class:`ParametricCoordinate` of the parsed coordinate."""
        full = {term: self.values(var, term) for term, var in self.full.items()}
        half = {term: self.values(var, term) for term, var in self.half.items()}
        surface = {term: self.values(var, term) for term, var in self.other.items() if var.ndim}
        scalar = {term: var.data for term, var in self.other.items() if not var.ndim}
        return ParametricCoordinate(
            standard_name=self.standard_name,
            full=full,
            half=half,
            surface=surface,
            scalar=scalar,
            units=dict(self.units),
            level_order=None,  # detected by the array backend, from the values
        )


def _data_dims(obj: Any, coord: Any, align: Any) -> tuple:
    """The dimension order the terms are aligned with: the one of the data variable."""
    if align is not None:
        return tuple(align.dims if isinstance(align, xr.DataArray) else tuple(align))
    if isinstance(obj, xr.DataArray):
        return obj.dims
    for name in obj.data_vars:
        if coord.dims[0] in obj[name].dims:
            return obj[name].dims
    return tuple(obj.dims)


def _half_refs(coord: Any, variables: dict) -> dict[str, str]:
    """{keyword: variable name} of the half-level values, of the strict or the lenient form."""
    refs: dict[str, str] = {}
    bounds = _meta(coord, "bounds")
    bounds_var = variables.get(str(bounds)) if bounds is not None else None
    if bounds_var is not None:
        refs.update(_term_refs(bounds_var))  # CF 7.1.4: the bounds variable has its own formula_terms
    for keyword, name in _term_refs(coord).items():
        if keyword in refs:
            continue
        own = _meta(variables.get(name), "bounds")  # lenient: a bounds attribute on the term itself
        if own is not None and str(own) in variables:
            refs[keyword] = str(own)
    return refs


def _resolve(variables: dict, name: str, keyword: str, parsed: _Parsed) -> Any:
    """The variable a formula term refers to, or a ValueError naming it."""
    var = variables.get(name)
    if var is None:
        hint = ""
        if parsed.obj_kind == "DataArray":
            hint = (
                ' Open the file with xr.open_dataset(f, decode_coords="all") to attach the formula terms to the data.'
            )
        raise ValueError(
            f"The formula term '{keyword}' of the {parsed} refers to the variable '{name}' "
            f"which is not in the {parsed.obj_kind}.{hint}"
        )
    return var


def _parse(obj: Any, *, align: Any = None, standard_name: str | None = None) -> _Parsed | None:
    """Read the CF metadata of the parametric vertical coordinate of ``obj``.

    ``align`` is a DataArray or a tuple of dimension names: the horizontal dimensions of
    the surface terms are put in that order, so that terms transposed with respect to the
    data (e.g. the ``orog`` of the UM output) are broadcast correctly.
    """
    found = find_coordinate(obj, standard_name)
    if found is None:
        return None
    coord_name, coord, sn = found
    if coord.ndim != 1:
        raise ValueError(
            f"The {sn} variable '{coord_name}' has {coord.ndim} dimensions {tuple(coord.dims)}: "
            "only a 1D parametric vertical coordinate is supported."
        )
    parsed = _Parsed(
        standard_name=sn,
        coord_name=coord_name,
        vertical_dim=coord.dims[0],
        nlev=coord.sizes[coord.dims[0]],
        data_dims=_data_dims(obj, coord, align),
        obj_kind=_kind(obj),
    )

    refs = _term_refs(coord)
    if not refs:
        raise ValueError(
            f"The {parsed} has no formula_terms attribute: its formula terms cannot be read. "
            f"Pass the terms explicitly, or use {_PARAMETRIC} with the terms."
        )
    variables = _variables(obj)
    for keyword, name in refs.items():
        var = _resolve(variables, name, keyword, parsed)
        if parsed.vertical_dim in var.dims:
            if var.ndim != 1:
                raise ValueError(
                    f"The term '{keyword}' of the {parsed} is level-dependent and must be 1D: "
                    f"found the dimensions {tuple(var.dims)} of '{name}'."
                )
            if var.sizes[parsed.vertical_dim] != parsed.nlev:
                raise ValueError(
                    f"The term '{keyword}' of the {parsed} has {var.sizes[parsed.vertical_dim]} values along "
                    f"'{parsed.vertical_dim}', the coordinate '{coord_name}' has {parsed.nlev}."
                )
            parsed.full[keyword] = var
        else:
            parsed.other[keyword] = var
        unit = _meta(var, "units")
        if unit is not None and str(unit).strip():
            parsed.units[keyword] = str(unit).strip()

    for keyword, name in _half_refs(coord, variables).items():
        var = _resolve(variables, name, keyword, parsed)
        if parsed.vertical_dim in var.dims:
            if var.ndim > 2:
                raise ValueError(
                    f"The half-level term '{keyword}' of the {parsed} must be a (NLEV, 2) bounds array or "
                    f"a 1D array of interfaces: found the dimensions {tuple(var.dims)} of '{name}'."
                )
            parsed.half[keyword] = var
        elif var.ndim == 1 and var.size == parsed.nlev + 1:
            parsed.half[keyword] = var  # the interfaces along their own dimension
        # anything else (ps, p0, ...) is not level-dependent: it has no half-level values
        if keyword not in parsed.units:
            unit = _meta(var, "units")
            if unit is not None and str(unit).strip():
                parsed.units[keyword] = str(unit).strip()
    return parsed


def decode(obj: Any, *, align: Any = None, standard_name: str | None = None) -> ParametricCoordinate | None:
    """Turn the CF metadata of the parametric vertical coordinate of ``obj`` into terms.

    Parameters
    ----------
    obj : xarray.Dataset | xarray.DataArray
        Data with a parametric CF vertical coordinate. A Dataset carries the terms at
        the full and at the half levels; a DataArray opened with
        ``decode_coords="all"`` only carries the full-level ones (and ``ps``).
    align : xarray.DataArray | tuple of str, optional
        Put the dimensions of the surface terms in the order of these dimensions.
        Defaults to the dimensions of ``obj`` (a DataArray) or of the first data variable
        of ``obj`` defined on the vertical dimension.
    standard_name : str, optional
        Only consider the coordinate with this CF standard_name.

    Returns
    -------
    earthkit.meteo.vertical.array.ParametricCoordinate or None
        None when ``obj`` carries no parametric vertical coordinate. The values are not
        converted: :attr:`ParametricCoordinate.units` holds the unit of each term and the
        array backend converts it to SI. ``level_order`` is left to None: the array
        backend detects it from the values.

    Raises
    ------
    ValueError
        When a parametric vertical coordinate is found but its formula terms cannot be
        read: an unsupported (non 1D) coordinate, no ``formula_terms`` attribute, a term
        referring to a variable which is not in the data, or a term with dimensions which
        are not the ones of the data.
    """
    parsed = _parse(obj, align=align, standard_name=standard_name)
    return None if parsed is None else parsed.parametric_coordinate()


def surface_pressure(obj: Any) -> Any | None:
    """The surface pressure (``ps``) term of the parametric coordinate of ``obj``, in Pa.

    Returns
    -------
    xarray.DataArray or None
        The ``ps`` term of the CF coordinate, its values converted to Pa when the file
        declares another pressure unit, or None when ``obj`` carries no parametric
        vertical coordinate with a ``ps`` term.
    """
    parsed = _parse(obj)
    if parsed is None:
        return None
    var = parsed.other.get("ps")
    if var is None:
        return None
    values = parsed.to_pa(parsed.values(var, "ps"), "ps")
    attrs = dict(var.attrs)
    attrs["units"] = "Pa"
    return xr.DataArray(values, dims=var.dims, coords=var.coords, name=var.name, attrs=attrs)


@dataclass(frozen=True)
class HybridCoefficients:
    """The hybrid A/B coefficients of a parametric CF vertical coordinate.

    ``A`` is in Pa and ``B`` is dimensionless; both are 1D, ordered from the top of the
    atmosphere to the surface, as the hybrid functions expect. ``A``/``B`` are the values
    at the half levels and ``A_full``/``B_full`` the ones at the full levels: the half-level
    pair is only set when ``obj`` carries the level interfaces (a Dataset), the full-level
    one whenever it carries the terms of the levels (always).
    """

    standard_name: str
    coord_name: str
    vertical_dim: str
    A: np.ndarray | None = None
    B: np.ndarray | None = None
    A_full: np.ndarray | None = None
    B_full: np.ndarray | None = None

    @property
    def has_half_levels(self) -> bool:
        """Whether the level interfaces are defined by the coordinate."""
        return self.A is not None


def _not_linear(parsed: _Parsed) -> ValueError:
    supported = ", ".join(_AB_COORDINATES)
    return ValueError(
        f"The {parsed} cannot be used by the hybrid functions: they only support a coordinate of the "
        f"form p = A + B * ps ({supported}), and its hybrid A/B coefficients at the half levels. "
        f"Use {_PARAMETRIC} instead, which evaluates the CF formula of the coordinate."
    )


def _no_half_levels(parsed: _Parsed) -> ValueError:
    return ValueError(
        f"The {parsed} only defines its terms at the full levels: an xarray.DataArray cannot carry the "
        "(level, bounds) variables of the half levels, which the hybrid functions need. Pass the A and B "
        "coefficients explicitly, or use pressure_on_parametric_levels(ds) / height_on_parametric_levels(ds, ...) "
        "on the xarray.Dataset, which reads the full-level terms."
    )


def _not_midpoints(parsed: _Parsed, term: str) -> ValueError:
    return ValueError(
        f"The full levels of the {parsed} are not the midpoints of its half levels (the term '{term}' "
        "differs by more than 1e-6 relatively). The hybrid functions define the full levels as the "
        "midpoints of the half levels and would place them at the wrong pressure. Use "
        f"pressure_on_parametric_levels(ds) / height_on_parametric_levels(ds, ...), which evaluates the "
        f"CF formula at the full levels, or pass the A and B coefficients of a coordinate whose full "
        "levels are its midpoints."
    )


def _surface_to_top(parsed: _Parsed) -> ValueError:
    return ValueError(
        f"The {parsed} is ordered from the surface to the top of the atmosphere, while the hybrid "
        "functions expect the levels in ascending order with respect to the model level number, from the "
        f"top of the atmosphere to the surface. Use {_PARAMETRIC}, which keeps the order of the data, or "
        "reverse the levels and pass the A and B coefficients."
    )


def hybrid_coefficients(
    obj: Any, *, standard_name: str | None = None, need_half: bool = True
) -> HybridCoefficients | None:
    """Read the hybrid A/B coefficients of the parametric CF coordinate of ``obj``.

    The coefficients are the ones of ``p = A + B * ps``, in SI units and ordered from the
    top of the atmosphere to the surface, as :func:`pressure_on_hybrid_levels` expects.

    Parameters
    ----------
    obj : xarray.Dataset | xarray.DataArray
        Data with a parametric CF vertical coordinate. A Dataset gives the coefficients at
        the half levels (from the bounds of the coordinate); a DataArray opened with
        ``decode_coords="all"`` only gives the ones at the full levels.
    standard_name : str, optional
        Only consider the coordinate with this CF standard_name.
    need_half : bool
        When True (default) the coefficients at the half levels are required, and a
        coordinate which only defines its full levels raises a ValueError.

    Returns
    -------
    HybridCoefficients or None
        None when ``obj`` carries no parametric vertical coordinate.

    Raises
    ------
    ValueError
        When the coordinate cannot be used by the hybrid functions: it is not of the form
        ``p = A + B * ps``, or it has no half levels while ``need_half`` is set, or its
        full levels are not the midpoints of its half levels, or its levels are ordered
        from the surface to the top of the atmosphere. Also when its formula terms cannot
        be read, see :func:`_parse`.
    """
    parsed = _parse(obj, standard_name=standard_name)
    if parsed is None:
        return None
    if parsed.standard_name not in _AB_COORDINATES:
        raise _not_linear(parsed)

    half = parsed.ab("half")
    full = parsed.ab("full")
    if half is None and (need_half or full is None):
        raise _no_half_levels(parsed)

    # the hybrid functions want the levels from the top of the atmosphere to the surface:
    # for these coordinates B increases, and with a constant B so does the pressure A
    A, B = half if half is not None else full
    if not np.allclose(B, B[0]):
        top_down = B[-1] > B[0]
    else:
        top_down = A[-1] > A[0]
    if not top_down:
        raise _surface_to_top(parsed)

    if half is not None and full is not None:
        for term, values in (("A", (full[0], half[0])), ("B", (full[1], half[1]))):
            if not full_levels_are_midpoints(values[0], values[1]):
                raise _not_midpoints(parsed, term)

    return HybridCoefficients(
        standard_name=parsed.standard_name,
        coord_name=parsed.coord_name,
        vertical_dim=parsed.vertical_dim,
        A=half[0] if half is not None else None,
        B=half[1] if half is not None else None,
        A_full=full[0] if full is not None else None,
        B_full=full[1] if full is not None else None,
    )


def auto_coefficients(
    obj: Any, A: Any, B: Any, *, vertical_dim: str | None = None, allow_full: bool = False
) -> tuple[Any, Any, str | None, bool]:
    """Fill in the hybrid coefficients which were not passed, from the CF metadata of ``obj``.

    Only the coefficients which are None are read from the data: explicitly passed values
    take priority. ``obj`` is the xarray object which carries the CF coordinate: the
    surface pressure for :func:`pressure_on_hybrid_levels`, the field or the profile of the
    other functions.

    Parameters
    ----------
    obj : xarray.Dataset | xarray.DataArray | number
        Data to read the metadata of; anything without CF metadata leaves the arguments
        unchanged.
    A, B
        The coefficients passed by the caller, possibly None.
    vertical_dim : str, optional
        The vertical dimension requested by the caller. When it is not a dimension of
        ``obj`` while the CF coordinate's one is, the CF coordinate's one is returned.
    allow_full : bool
        Also accept the coefficients at the full levels, for a computation which only
        needs the pressure at the full levels. By default a coordinate without half
        levels raises a ValueError.

    Returns
    -------
    tuple (A, B, vertical_dim, full_levels)
        The coefficients to use, the vertical dimension to use and whether the
        coefficients are the ones of the full levels rather than the half levels.
    """
    if A is not None and B is not None:
        return A, B, vertical_dim, False
    if not isinstance(obj, (xr.Dataset, xr.DataArray)):
        return A, B, vertical_dim, False

    cf = hybrid_coefficients(obj, need_half=not allow_full)
    if cf is None:
        return A, B, vertical_dim, False

    full = not cf.has_half_levels
    coefficients = (cf.A_full, cf.B_full) if full else (cf.A, cf.B)
    if A is None:
        A = coefficients[0]
    if B is None:
        B = coefficients[1]
    if vertical_dim is not None and vertical_dim not in obj.dims and cf.vertical_dim in obj.dims:
        vertical_dim = cf.vertical_dim
    return A, B, vertical_dim, full
