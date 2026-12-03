# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

"""Computations on hybrid (IFS model) levels for xarray objects.

Thin wrappers around the functions of :mod:`earthkit.meteo.vertical.array`, which do the
computation. Dask arrays are computed lazily.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np

try:
    import xarray as xr
except ImportError as e:
    raise RuntimeError("vertical.xarray.hybrid requires xarray") from e

from earthkit.utils.parameters import PARAMS

from earthkit.meteo.utils.decorators import xarray_ufunc

from .. import array
from . import _cf
from ._wrap import Arg, apply_vertical, check_vertical_dim, profile_arg, single_level_args, temporary_dim

__all__ = [
    "pressure_on_hybrid_levels",
    "relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta",
    "relative_geopotential_thickness_on_hybrid_levels",
    "geopotential_on_hybrid_levels",
    "height_on_hybrid_levels",
]

_ALPHA_TOP = ("ifs", "arpege")
_OUTPUTS = ("full", "half", "delta", "alpha")

# name of the PARAMS (earthkit-utils parameter database) parameter of each output of pressure_on_hybrid_levels
_PRESSURE_PARAMS = {
    "full": "pressure_full_level",
    "half": "pressure_half_level",
    "delta": "hybrid_delta",
    "alpha": "hybrid_alpha",
}

# name of the PARAMS parameter of height_on_hybrid_levels, as in the FieldList version
_HEIGHT_PARAMS = {
    ("geopotential", "ground"): "geopotential_height",
    ("geopotential", "sea"): "geopotential_height",
    ("geometric", "ground"): "geometric_height_above_ground",
    ("geometric", "sea"): "geometric_height_above_sea",
}

# realistic values of the inputs used to probe the array functions, see :func:`_probe`
_PROBE_VALUES = {"t": 250.0, "q": 1e-3, "alpha": 1.0, "delta": 1e-2, "sp": 1e5, "zs": 0.0}


def _set_param(da: xr.DataArray, param: str) -> xr.DataArray:
    """Name ``da`` and set its metadata from the parameter ``param`` of ``PARAMS``.

    The name and the "long_name", "standard_name" and "units" attributes are the ones of the
    parameter, with the undefined values left out. The other attributes are dropped, since
    they describe the input and not the result.
    """
    name, metadata = PARAMS.xarray_variable_and_metadata(param)
    da.name = name
    da.attrs = {k: v for k, v in metadata.items() if v is not None}
    return da


def _coefficients(A: Any, B: Any) -> tuple[np.ndarray, np.ndarray]:
    """Check the A and B coefficients and return them as 1D numpy arrays."""
    if A is None or B is None:
        raise ValueError('"A" and "B" coefficients must be provided.')
    out = []
    for name, x in (("A", A), ("B", B)):
        x = np.asarray(x.values if isinstance(x, xr.DataArray) else x, dtype=float)
        if x.ndim != 1:
            raise ValueError(f'"{name}" must be 1D. Found an array of shape {x.shape}.')
        out.append(x)
    if out[0].shape != out[1].shape:
        raise ValueError(f'"A" and "B" must have the same size. Found {out[0].size} and {out[1].size}.')
    if out[0].size < 2:
        raise ValueError(f'"A" and "B" must have at least two half-levels. Found {out[0].size}.')
    return out[0], out[1]


def _cf_coefficients(obj: Any, vertical_dim: str, A: Any, B: Any) -> tuple[Any, Any, str]:
    """Read the half-level A and B coefficients of a CF coordinate, and fix the vertical dimension.

    ``obj`` is the profile the function computes on (``t`` or ``data``): when it carries a
    parametric CF vertical coordinate whose hybrid coefficients can be read, the ones which
    were not passed are taken from it. Explicitly passed coefficients take priority, and
    nothing is read when both are given. ``vertical_dim`` is replaced by the name of the
    vertical dimension of the CF coordinate when it is not a dimension of ``obj``.
    """
    A, B, vertical_dim, _ = _cf.auto_coefficients(obj, A, B, vertical_dim=vertical_dim)
    return A, B, vertical_dim


def _cf_carrier(ds: xr.Dataset, A: Any, B: Any) -> tuple[Any, Any, Any]:
    """Surface pressure and half-level coefficients read from a Dataset passed as "sp".

    An :class:`xarray.Dataset` given in place of ``sp`` is a carrier of the CF metadata of a
    parametric vertical coordinate: the surface pressure comes from its ``ps`` formula term
    and the half-level ``A`` and ``B`` coefficients from the bounds of its coordinate.
    Explicitly passed coefficients take priority.
    """
    A, B, _ = _cf_coefficients(ds, None, A, B)
    if A is None or B is None:
        _coefficients(A, B)  # there was no CF coordinate to read from: the standard error
    sp = _cf.surface_pressure(ds)
    if sp is None:
        raise ValueError(
            '"sp" must be a number or an xarray.DataArray, or an xarray.Dataset carrying a parametric '
            "CF vertical coordinate with a surface pressure term (ps): no surface pressure was found."
        )
    return sp, A, B


def _check_alpha_top(alpha_top: str) -> None:
    if alpha_top not in _ALPHA_TOP:
        raise ValueError(f"Unknown {alpha_top=}. Use 'ifs' or 'arpege'.")


def _probe(block_func, args: list[Arg], fixed: dict[str, Any], nlev: int) -> np.dtype:
    """Run the array function on a tiny profile and return the data type of its result.

    This raises the errors of the array function (e.g. inconsistent number of levels, unknown
    options) eagerly, also for dask input, and gives the data type of the result needed by
    dask. The input values are realistic for the atmosphere; the floating point warnings the
    array function may raise on such made-up values are not relevant and are ignored.
    """
    kwargs = dict(fixed)
    for a in args:
        shape = (nlev,) if a.core_dim is not None else ()
        kwargs[a.name] = np.full(shape, _PROBE_VALUES[a.name], dtype=a.data.dtype)
    with np.errstate(all="ignore"):
        return np.asarray(block_func(**kwargs, vertical_dim=-1)).dtype


def _profile_args(t: xr.DataArray, vertical_dim: str, **profiles: xr.DataArray) -> list[Arg]:
    """Return the :class:`Arg` of ``t`` followed by the ones of the other profiles."""
    return [Arg("t", t, vertical_dim)] + [profile_arg(name, da, t, vertical_dim) for name, da in profiles.items()]


def _surface_args(t: xr.DataArray, vertical_dim: str, **fields: Any) -> tuple[list[Arg], dict[str, Any]]:
    """Return the :class:`Arg` and the fixed keywords of the surface fields.

    Each field must be given (not None), as a number or a DataArray without ``vertical_dim``.
    """
    for name, value in fields.items():
        if value is None:
            raise ValueError(f'"{name}" must be provided.')
    return single_level_args(t, vertical_dim, **fields)


def _run(
    func,
    args: list[Arg],
    t: xr.DataArray,
    vertical_dim: str,
    param: str,
    fixed: dict[str, Any],
) -> xr.DataArray:
    """Apply the array function ``func`` on the profile ``t``, keeping its layout.

    The array function is called on the blocks of the inputs with the vertical axis last
    (``vertical_dim=-1``), the profiles and the surface fields being broadcast to the shape
    of ``t`` by :func:`apply_vertical`.
    """
    nlev = t.sizes[vertical_dim]
    dtype = _probe(func, args, fixed, nlev)

    labels = t[vertical_dim].values if vertical_dim in t.coords else None
    res = apply_vertical(
        func,
        args,
        vertical_dim=vertical_dim,
        out_dim=temporary_dim(t, vertical_dim),
        out_size=nlev,
        out_labels=labels,
        dtype=dtype,
        fixed=fixed,
    )
    return _set_param(res, param)


def _pressure_block(sp, *, A, B, levels, alpha_top, output, vertical_dim):
    """Block function of :func:`pressure_on_hybrid_levels`: an array, or a tuple for several outputs."""
    return array.pressure_on_hybrid_levels(
        sp, A, B, levels=levels, alpha_top=alpha_top, output=output, vertical_dim=vertical_dim
    )


def pressure_on_hybrid_levels(
    sp: xr.DataArray | float,
    A: Any,
    B: Any,
    levels: Any = None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    output: Literal["full", "half", "delta", "alpha", "level"] | list | tuple = "full",
    vertical_dim: str = "z",
) -> xr.DataArray | dict | tuple:
    r"""Compute pressure and related parameters on hybrid (IFS model) levels.

    A thin wrapper around :func:`earthkit.meteo.vertical.array.pressure_on_hybrid_levels`,
    which does the computation (see there for the details).

    *New in version 1.4.0*

    Parameters
    ----------
    sp : xarray.DataArray or float
        Surface pressure (Pa). It must not have the dimensions ``vertical_dim`` and
        ``f"{vertical_dim}_half"``. An :class:`xarray.Dataset` is also accepted, as a
        carrier of the CF metadata of a parametric vertical coordinate: the surface
        pressure is then the ``ps`` formula term of the coordinate and the A and B
        coefficients, when passed as None, are read from it (see
        :mod:`earthkit.meteo.vertical.xarray._cf`).
    A : list, numpy.ndarray or xarray.DataArray
        A-coefficients defining the hybrid levels: a 1D array with the values of all the
        half-levels in ascending order with respect to the model level number (from the top of
        the atmosphere toward the surface). If the total number of (full) model levels is
        :math:`NLEV`, ``A`` must contain :math:`NLEV+1` values. Required, unless they can be
        read from the CF metadata of a Dataset passed as ``sp``. Explicitly passed
        coefficients always take priority over the ones of the data.
    B : list, numpy.ndarray or xarray.DataArray
        B-coefficients defining the hybrid levels, with the same size and order as ``A``.
        Required, unless read from the CF metadata of a Dataset passed as ``sp``.
    levels : array-like, optional
        The hybrid levels to return: a contiguous range of level numbers in either ascending or
        descending order. Model level numbering starts at 1 at the top of the atmosphere. If
        None (default), all the levels are returned in the order of ``A`` and ``B``. When only
        half-levels are requested in ``output``, ``levels`` are half-level numbers (0 is the
        top of the atmosphere). See the array function for the details.
    alpha_top : {"ifs", "arpege"}
        Initialisation of the alpha parameter on the top of the model atmosphere.
    output : {"full", "half", "delta", "alpha", "level"} or list or tuple
        The outputs to return: a single name or a list/tuple of names (see
        :func:`earthkit.meteo.vertical.array.pressure_on_hybrid_levels`). Default is "full".
    vertical_dim : str
        Name of the vertical dimension of the full-level outputs ("full", "delta" and "alpha").
        The half-level output has the dimension ``f"{vertical_dim}_half"``, since it has one level
        more.

    Returns
    -------
    xarray.DataArray or dict or tuple
        When a single output is requested a DataArray is returned, otherwise a tuple with one item
        for each requested output in the requested order.

        - "full", "delta" and "alpha": DataArray with the dimension ``vertical_dim`` and the
          model full-level numbers as its coordinate.
        - "half": DataArray with the dimension ``f"{vertical_dim}_half"`` and the half-level
          numbers as its coordinate.
        - "level": dict with the keys "full" and "half" (as in the array function). The values are
          1D integer DataArrays holding the full- and the half-level numbers on the dimensions
          ``vertical_dim`` and ``f"{vertical_dim}_half"``, which are also their coordinates. It
          cannot be requested on its own.

        As ``sp`` has no vertical dimension, the vertical dimension is the first dimension of the
        results, followed by the dimensions of ``sp``. Each result is named and described by
        the parameter of the FieldList version of this function ("pres", "pres_half",
        "hybrid_delta" and "hybrid_alpha"): its attributes are "long_name", "units" and
        "standard_name" (when it is defined). The coordinates of ``sp`` are kept.

    See Also
    --------
    earthkit.meteo.vertical.array.pressure_on_hybrid_levels
    relative_geopotential_thickness_on_hybrid_levels
    """
    if isinstance(sp, xr.Dataset):
        sp, A, B = _cf_carrier(sp, A, B)

    if not isinstance(sp, xr.DataArray):
        if np.ndim(sp) != 0 or isinstance(sp, (str, bytes)):
            raise TypeError(f'"sp" must be a number or an xarray.DataArray. Found {type(sp)}.')
        sp = xr.DataArray(np.asarray(sp, dtype=float))

    half_dim = f"{vertical_dim}_half"
    clash = [d for d in (vertical_dim, half_dim) if d in sp.dims]
    if clash:
        raise ValueError(f'"sp" must not have the dimension(s) {clash}. Found dimensions {sp.dims}.')

    _check_alpha_top(alpha_top)
    A, B = _coefficients(A, B)
    if levels is not None:
        levels = np.asarray(levels.values if isinstance(levels, xr.DataArray) else levels, dtype=int)

    output = (output,) if isinstance(output, str) else tuple(output)
    if not output:
        raise ValueError("At least one output type must be specified.")
    requested = tuple(o for o in output if o != "level")

    # run the array function on one point: it checks the arguments, gives the level numbers
    # and the data types. "level" is always requested to get the sizes of the dimensions.
    probe_output = output if "level" in output else (*output, "level")
    probe = array.pressure_on_hybrid_levels(
        np.asarray(_PROBE_VALUES["sp"], dtype=sp.dtype),
        A,
        B,
        levels=levels,
        alpha_top=alpha_top,
        output=probe_output,
    )
    level_numbers = {k: np.asarray(v) for k, v in next(x for x in probe if isinstance(x, dict)).items()}
    values = [x for x in probe if not isinstance(x, dict)]
    dtypes = [np.asarray(x).dtype for x in values[: len(requested)]]

    dims = {"full": vertical_dim, "half": half_dim}
    # the dimension and the level numbers of the outputs
    kinds = ["half" if o == "half" else "full" for o in requested]
    core_dims = [[dims[k]] for k in kinds]
    sizes = {dims[k]: len(level_numbers[k]) for k in set(kinds)}

    results = []
    if requested:
        res = xarray_ufunc(
            _pressure_block,
            sp,
            xarray_ufunc_kwargs={
                "xarray_apply_ufunc_kwargs": {
                    "input_core_dims": [[]],
                    "output_core_dims": core_dims,
                    "output_dtypes": dtypes,
                    "dask_gufunc_kwargs": {"output_sizes": sizes},
                }
            },
            A=A,
            B=B,
            levels=levels,
            alpha_top=alpha_top,
            output=requested,
            vertical_dim=-1,
        )
        res = res if isinstance(res, tuple) else (res,)
        for name, kind, da in zip(requested, kinds, res):
            da = da.assign_coords({dims[kind]: level_numbers[kind]})
            da = da.transpose(dims[kind], ...)
            results.append(_set_param(da, _PRESSURE_PARAMS[name]))

    it = iter(results)
    out = []
    for o in output:
        if o == "level":
            out.append({
                k: xr.DataArray(level_numbers[k], dims=[dims[k]], coords={dims[k]: level_numbers[k]}, name="level")
                for k in ("full", "half")
            })
        else:
            out.append(next(it))

    return out[0] if len(out) == 1 else tuple(out)


def relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta(
    t: xr.DataArray,
    q: xr.DataArray,
    alpha: xr.DataArray,
    delta: xr.DataArray,
    vertical_dim: str = "z",
) -> xr.DataArray:
    """Compute the geopotential thickness between the surface and hybrid full-levels (IFS model levels).

    A thin wrapper around
    :func:`earthkit.meteo.vertical.array.relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta`,
    which does the computation (see there for the details).

    *New in version 1.4.0*

    Parameters
    ----------
    t : xarray.DataArray
        Temperature on hybrid full-levels (K). Must have the dimension ``vertical_dim``, with the
        levels in ascending order with respect to the model level number. Not all the levels must
        be present, but a contiguous level range including the bottom-most level must be used.
    q : xarray.DataArray
        Specific humidity on hybrid full-levels (kg/kg). Must have the dimension ``vertical_dim``
        with the same levels as ``t``. Its other dimensions must be dimensions of ``t`` (the
        missing ones are broadcast). Its ``vertical_dim`` coordinate is ignored: the levels are
        matched with the ones of ``t`` by position.
    alpha : xarray.DataArray
        Alpha term of the pressure calculations computed with
        :func:`pressure_on_hybrid_levels`. Same requirements as ``q``.
    delta : xarray.DataArray
        Delta term of the pressure calculations computed with
        :func:`pressure_on_hybrid_levels`. Same requirements as ``q``.
    vertical_dim : str
        Name of the vertical dimension.

    Returns
    -------
    xarray.DataArray
        Geopotential thickness (m2/s2) between the surface and the hybrid full-levels, with the
        layout of ``t``: the dimension order and the non-vertical coordinates are kept, the
        vertical coordinate is the one of ``t``. It is named "rel_geopot_thick", with the
        "long_name" and "units" attributes of that parameter.

    See Also
    --------
    pressure_on_hybrid_levels
    relative_geopotential_thickness_on_hybrid_levels
    """
    check_vertical_dim(t, vertical_dim)
    args = _profile_args(t, vertical_dim, q=q, alpha=alpha, delta=delta)
    return _run(
        array.relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta,
        args,
        t,
        vertical_dim,
        "relative_geopotential_thickness",
        {},
    )


def relative_geopotential_thickness_on_hybrid_levels(
    t: xr.DataArray,
    q: xr.DataArray,
    sp: xr.DataArray | float,
    A: Any,
    B: Any,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    vertical_dim: str = "z",
) -> xr.DataArray:
    """Compute the geopotential thickness between the surface and hybrid full-levels (IFS model levels).

    A thin wrapper around
    :func:`earthkit.meteo.vertical.array.relative_geopotential_thickness_on_hybrid_levels`,
    which does the computation (see there for the details).

    *New in version 1.4.0*

    Parameters
    ----------
    t : xarray.DataArray
        Temperature on hybrid full-levels (K). Must have the dimension ``vertical_dim``, with the
        levels in ascending order with respect to the model level number. Not all the levels must
        be present, but a contiguous level range including the bottom-most level must be used:
        the levels are matched with the last ones of ``A`` and ``B``.
    q : xarray.DataArray
        Specific humidity on hybrid full-levels (kg/kg). Must have the dimension ``vertical_dim``
        with the same levels as ``t``. Its other dimensions must be dimensions of ``t`` (the
        missing ones are broadcast). Its ``vertical_dim`` coordinate is ignored: the levels are
        matched with the ones of ``t`` by position.
    sp : xarray.DataArray or float
        Surface pressure (Pa). A number or a DataArray without ``vertical_dim`` whose dimensions
        are dimensions of ``t``, which is broadcast over the data.
    A : list, numpy.ndarray or xarray.DataArray
        A-coefficients defining the hybrid levels: a 1D array with the values of all the
        half-levels in ascending order with respect to the model level number. Required,
        unless they can be read from the CF metadata of ``t``: a parametric vertical
        coordinate which does not define its half levels (an xarray.DataArray opened with
        ``decode_coords="all"`` never does) raises a ValueError pointing to
        :func:`pressure_on_parametric_levels` and :func:`height_on_parametric_levels`.
        Explicitly passed coefficients always take priority over the ones of the data.
    B : list, numpy.ndarray or xarray.DataArray
        B-coefficients defining the hybrid levels, with the same size and order as ``A``.
        Required, unless read from the CF metadata of ``t``.
    alpha_top : {"ifs", "arpege"}
        Initialisation of the alpha parameter on the top of the model atmosphere, see
        :func:`pressure_on_hybrid_levels`.
    vertical_dim : str
        Name of the vertical dimension.

    Returns
    -------
    xarray.DataArray
        Geopotential thickness (m2/s2) between the surface and the hybrid full-levels, with the
        layout of ``t``: the dimension order and the non-vertical coordinates are kept, the
        vertical coordinate is the one of ``t``. It is named "rel_geopot_thick", with the
        "long_name" and "units" attributes of that parameter.

    See Also
    --------
    pressure_on_hybrid_levels
    relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta
    """
    A, B, vertical_dim = _cf_coefficients(t, vertical_dim, A, B)
    check_vertical_dim(t, vertical_dim)
    _check_alpha_top(alpha_top)
    A, B = _coefficients(A, B)
    args = _profile_args(t, vertical_dim, q=q)
    surface, fixed = _surface_args(t, vertical_dim, sp=sp)
    return _run(
        array.relative_geopotential_thickness_on_hybrid_levels,
        args + surface,
        t,
        vertical_dim,
        "relative_geopotential_thickness",
        {"A": A, "B": B, "alpha_top": alpha_top, **fixed},
    )


def geopotential_on_hybrid_levels(
    t: xr.DataArray,
    q: xr.DataArray,
    zs: xr.DataArray | float,
    sp: xr.DataArray | float,
    A: Any,
    B: Any,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    vertical_dim: str = "z",
) -> xr.DataArray:
    """Compute the geopotential on hybrid (IFS model) full-levels.

    A thin wrapper around :func:`earthkit.meteo.vertical.array.geopotential_on_hybrid_levels`,
    which does the computation (see there for the details).

    *New in version 1.4.0*

    Parameters
    ----------
    t : xarray.DataArray
        Temperature on hybrid full-levels (K). Must have the dimension ``vertical_dim``, with the
        levels in ascending order with respect to the model level number. Not all the levels must
        be present, but a contiguous level range including the bottom-most level must be used:
        the levels are matched with the last ones of ``A`` and ``B``.
    q : xarray.DataArray
        Specific humidity on hybrid full-levels (kg/kg). Must have the dimension ``vertical_dim``
        with the same levels as ``t``. Its other dimensions must be dimensions of ``t`` (the
        missing ones are broadcast). Its ``vertical_dim`` coordinate is ignored: the levels are
        matched with the ones of ``t`` by position.
    zs : xarray.DataArray or float
        Surface geopotential (m2/s2). A number or a DataArray without ``vertical_dim`` whose
        dimensions are dimensions of ``t``, which is broadcast over the data.
    sp : xarray.DataArray or float
        Surface pressure (Pa). Same requirements as ``zs``.
    A : list, numpy.ndarray or xarray.DataArray
        A-coefficients defining the hybrid levels: a 1D array with the values of all the
        half-levels in ascending order with respect to the model level number. Required,
        unless they can be read from the CF metadata of ``t``: a parametric vertical
        coordinate which does not define its half levels (an xarray.DataArray opened with
        ``decode_coords="all"`` never does) raises a ValueError pointing to
        :func:`pressure_on_parametric_levels` and :func:`height_on_parametric_levels`.
        Explicitly passed coefficients always take priority over the ones of the data.
    B : list, numpy.ndarray or xarray.DataArray
        B-coefficients defining the hybrid levels, with the same size and order as ``A``.
        Required, unless read from the CF metadata of ``t``.
    alpha_top : {"ifs", "arpege"}
        Initialisation of the alpha parameter on the top of the model atmosphere, see
        :func:`pressure_on_hybrid_levels`.
    vertical_dim : str
        Name of the vertical dimension.

    Returns
    -------
    xarray.DataArray
        Geopotential (m2/s2) on the hybrid full-levels, with the layout of ``t``: the dimension
        order and the non-vertical coordinates are kept, the vertical coordinate is the one of
        ``t``. It is named "z", with the "long_name", "standard_name" and "units" attributes
        of the geopotential parameter.

    See Also
    --------
    pressure_on_hybrid_levels
    relative_geopotential_thickness_on_hybrid_levels
    """
    A, B, vertical_dim = _cf_coefficients(t, vertical_dim, A, B)
    check_vertical_dim(t, vertical_dim)
    _check_alpha_top(alpha_top)
    A, B = _coefficients(A, B)
    args = _profile_args(t, vertical_dim, q=q)
    surface, fixed = _surface_args(t, vertical_dim, zs=zs, sp=sp)
    return _run(
        array.geopotential_on_hybrid_levels,
        args + surface,
        t,
        vertical_dim,
        "geopotential",
        {"A": A, "B": B, "alpha_top": alpha_top, **fixed},
    )


def height_on_hybrid_levels(
    t: xr.DataArray,
    q: xr.DataArray,
    zs: xr.DataArray | float | None,
    sp: xr.DataArray | float,
    A: Any,
    B: Any,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    vertical_dim: str = "z",
) -> xr.DataArray:
    """Compute the height on hybrid (IFS model) full-levels.

    A thin wrapper around :func:`earthkit.meteo.vertical.array.height_on_hybrid_levels`,
    which does the computation (see there for the details).

    *New in version 1.4.0*

    Parameters
    ----------
    t : xarray.DataArray
        Temperature on hybrid full-levels (K). Must have the dimension ``vertical_dim``, with the
        levels in ascending order with respect to the model level number. Not all the levels must
        be present, but a contiguous level range including the bottom-most level must be used:
        the levels are matched with the last ones of ``A`` and ``B``.
    q : xarray.DataArray
        Specific humidity on hybrid full-levels (kg/kg). Must have the dimension ``vertical_dim``
        with the same levels as ``t``. Its other dimensions must be dimensions of ``t`` (the
        missing ones are broadcast). Its ``vertical_dim`` coordinate is ignored: the levels are
        matched with the ones of ``t`` by position.
    zs : xarray.DataArray or float or None
        Surface geopotential (m2/s2). A number or a DataArray without ``vertical_dim`` whose
        dimensions are dimensions of ``t``, which is broadcast over the data. It is not used,
        and can be None, when ``h_type`` is "geopotential" and ``h_reference`` is "ground".
    sp : xarray.DataArray or float
        Surface pressure (Pa). A number or a DataArray without ``vertical_dim`` whose dimensions
        are dimensions of ``t``.
    A : list, numpy.ndarray or xarray.DataArray
        A-coefficients defining the hybrid levels: a 1D array with the values of all the
        half-levels in ascending order with respect to the model level number. Required,
        unless they can be read from the CF metadata of ``t``: a parametric vertical
        coordinate which does not define its half levels (an xarray.DataArray opened with
        ``decode_coords="all"`` never does) raises a ValueError pointing to
        :func:`pressure_on_parametric_levels` and :func:`height_on_parametric_levels`.
        Explicitly passed coefficients always take priority over the ones of the data.
    B : list, numpy.ndarray or xarray.DataArray
        B-coefficients defining the hybrid levels, with the same size and order as ``A``.
        Required, unless read from the CF metadata of ``t``.
    alpha_top : {"ifs", "arpege"}
        Initialisation of the alpha parameter on the top of the model atmosphere, see
        :func:`pressure_on_hybrid_levels`.
    h_type : {"geometric", "geopotential"}
        Type of height to compute: "geometric" or "geopotential" height (m).
    h_reference : {"ground", "sea"}
        Reference of the height: the ground (surface) or the sea level.
    vertical_dim : str
        Name of the vertical dimension.

    Returns
    -------
    xarray.DataArray
        Height (m) of the hybrid full-levels with respect to ``h_reference``, with the layout of
        ``t``: the dimension order and the non-vertical coordinates are kept, the vertical
        coordinate is the one of ``t``. Its name and its "long_name", "standard_name" and
        "units" attributes are the ones of the parameter in the FieldList version of this
        function: "h" for ``h_type="geometric"`` (with a "long_name" and a "standard_name"
        depending on ``h_reference``) and "gh" for ``h_type="geopotential"``.

    See Also
    --------
    pressure_on_hybrid_levels
    geopotential_on_hybrid_levels
    relative_geopotential_thickness_on_hybrid_levels
    """
    if (h_type, h_reference) not in _HEIGHT_PARAMS:
        raise ValueError(
            f"Unknown {h_type=} or {h_reference=}. Use 'geometric' or 'geopotential' for h_type "
            "and 'ground' or 'sea' for h_reference."
        )
    A, B, vertical_dim = _cf_coefficients(t, vertical_dim, A, B)
    check_vertical_dim(t, vertical_dim)
    _check_alpha_top(alpha_top)
    A, B = _coefficients(A, B)
    args = _profile_args(t, vertical_dim, q=q)
    # zs is not used by the array function for the geopotential height above the ground
    if zs is None and (h_type, h_reference) == ("geopotential", "ground"):
        surface, fixed = _surface_args(t, vertical_dim, sp=sp)
        fixed["zs"] = None
    else:
        surface, fixed = _surface_args(t, vertical_dim, zs=zs, sp=sp)
    return _run(
        array.height_on_hybrid_levels,
        args + surface,
        t,
        vertical_dim,
        _HEIGHT_PARAMS[(h_type, h_reference)],
        {"A": A, "B": B, "alpha_top": alpha_top, "h_type": h_type, "h_reference": h_reference, **fixed},
    )
