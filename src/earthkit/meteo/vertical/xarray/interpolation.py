from __future__ import annotations

from typing import Literal, Sequence

import numpy as np

try:
    import xarray as xr
except ImportError as e:
    raise RuntimeError("vertical.xarray.interpolation requires xarray") from e

from .. import array
from ..array.interpolation import _PRESSURE_UNITS, _THETA_UNITS
from . import _cf
from ._wrap import Arg, apply_vertical, check_vertical_dim, levels_arg, profile_arg, single_level_args, temporary_dim

__all__ = [
    "interpolate_monotonic",
    "interpolate_to_pressure_levels",
    "interpolate_sleve_to_coord_levels",
    "interpolate_sleve_to_theta_levels",
    "interpolate_hybrid_to_pressure_levels",
    "interpolate_hybrid_to_height_levels",
    "interpolate_pressure_to_height_levels",
]


def _float_dtype(data: xr.DataArray) -> np.dtype:
    """Data type of the SLEVE results: the one of ``data`` when floating point, else float64."""
    return data.dtype if np.issubdtype(data.dtype, np.floating) else np.dtype("float64")


def _validate(func, *args) -> None:
    """Run the array function ``func`` on a minimal input to raise its argument errors eagerly.

    The array function checks its arguments (units, ranges, modes) on every block, which with
    dask would only raise when the result is computed.
    """
    func(np.array([0.0, 1.0]), *args)


def _paired(**aux):
    """Check that each auxiliary level has both its data and its coordinate."""
    for kind in ("min", "max"):
        given = [aux[f"aux_{kind}_level_{what}"] is not None for what in ("data", "coord")]
        if given[0] != given[1]:
            raise ValueError(f'"aux_{kind}_level_data" and "aux_{kind}_level_coord" must be given together.')


def interpolate_monotonic(
    data: xr.DataArray,
    coords: xr.DataArray,
    target_coords: Sequence[float] | xr.DataArray,
    coord_type: str | None = None,
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    vertical_dim: str = "z",
    aux_min_level_data: xr.DataArray | float | None = None,
    aux_min_level_coord: xr.DataArray | float | None = None,
    aux_max_level_data: xr.DataArray | float | None = None,
    aux_max_level_coord: xr.DataArray | float | None = None,
) -> xr.DataArray:
    """Interpolate a field to isolevels of a monotonic target field.

    A thin wrapper around :func:`earthkit.meteo.vertical.array.interpolate_monotonic`, which
    does the computation (see there for the details). Dask arrays are computed lazily.

    Parameters
    ----------
    data : xarray.DataArray
        field to interpolate
    coords : xarray.DataArray
        target coordinate field data on the same levels as data. Must have the dimension
        ``vertical_dim`` and be monotonic along it. Its other dimensions must be dimensions of
        ``data``, the missing ones are broadcast. Its ``vertical_dim`` coordinate is ignored:
        the levels are matched with the ones of ``data`` by position.
    target_coords : sequence of float or xarray.DataArray
        target coordinate levels: a number, a list or a 1D array, or a DataArray with the
        dimension ``vertical_dim`` holding the target levels, whose other dimensions must be
        dimensions of ``data`` (the levels then vary over them). The ``vertical_dim``
        coordinate of the DataArray (or else its index 0..n-1) labels the output levels. A
        plain array with more than one dimension is not accepted.
    coord_type : str, optional
        type of level of the output. Currently unused.
        Intended for future use in the output metadata.
    interpolation : str
        interpolation algorithm, one of {"linear", "log", "nearest"}
    vertical_dim : str
        name of the vertical dimension
    aux_min_level_data : xarray.DataArray or float, optional
        auxiliary data for the levels below the minimum level of ``coords``, see the array
        function. A number or a DataArray without ``vertical_dim`` whose dimensions are
        dimensions of ``data``.
    aux_min_level_coord : xarray.DataArray or float, optional
        coordinates of ``aux_min_level_data``. Must be given together with it.
    aux_max_level_data : xarray.DataArray or float, optional
        auxiliary data for the levels above the maximum level of ``coords``.
    aux_max_level_coord : xarray.DataArray or float, optional
        coordinates of ``aux_max_level_data``. Must be given together with it.

    Returns
    -------
    field_on_target : xarray.DataArray
        field on target (i.e., pressure) coordinates. ``vertical_dim`` stays at its position and
        has the size of the number of targets. Its coordinate holds the target levels. The name,
        attributes and the coordinates not depending on ``vertical_dim`` are the ones of
        ``data``. The values are NaN where the interpolation is not possible; for "nearest" the
        value of the closest end level is used outside the coordinate range.

    """
    check_vertical_dim(data, vertical_dim)
    _validate(array.interpolate_monotonic, np.array([2.0, 1.0]), [1.5], interpolation)
    _paired(
        aux_min_level_data=aux_min_level_data,
        aux_min_level_coord=aux_min_level_coord,
        aux_max_level_data=aux_max_level_data,
        aux_max_level_coord=aux_max_level_coord,
    )

    out_dim = temporary_dim(data, vertical_dim)
    target, labels = levels_arg("target_coords", target_coords, data, vertical_dim, out_dim)
    aux, fixed = single_level_args(
        data,
        vertical_dim,
        aux_min_level_data=aux_min_level_data,
        aux_min_level_coord=aux_min_level_coord,
        aux_max_level_data=aux_max_level_data,
        aux_max_level_coord=aux_max_level_coord,
    )

    return apply_vertical(
        array.interpolate_monotonic,
        [
            Arg("data", data, vertical_dim),
            profile_arg("coords", coords, data, vertical_dim),
            target,
            *aux,
        ],
        vertical_dim=vertical_dim,
        out_dim=out_dim,
        out_labels=labels,
        fixed={"interpolation": interpolation, **fixed},
    )


def interpolate_to_pressure_levels(
    data: xr.DataArray,
    p: xr.DataArray,
    target_p: Sequence[float],
    target_p_units: Literal["Pa", "hPa"] = "Pa",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    vertical_dim: str = "z",
    aux_min_level_data: xr.DataArray | float | None = None,
    aux_min_level_coord: xr.DataArray | float | None = None,
    aux_max_level_data: xr.DataArray | float | None = None,
    aux_max_level_coord: xr.DataArray | float | None = None,
) -> xr.DataArray:
    """Interpolate a field to pressure coordinates.

    Example for vertical interpolation to isosurfaces of a pressure field,
    which is strictly monotonically decreasing with height.

    A thin wrapper around :func:`earthkit.meteo.vertical.array.interpolate_to_pressure_levels`,
    which does the computation (see there for the details). Dask arrays are computed lazily.

    Parameters
    ----------
    data : xarray.DataArray
        field to interpolate
    p : xarray.DataArray
        pressure field in Pa. See ``coords`` of :func:`interpolate_monotonic`.
    target_p : list of float
        pressure target coordinate values in the range [1, 120000] Pa. They are sorted in
        ascending order.
    target_p_units : str
        pressure target coordinate units
    interpolation : str
        interpolation algorithm, one of {"linear", "log", "nearest"}
    vertical_dim : str
        name of the vertical dimension
    aux_min_level_data : xarray.DataArray or float, optional
        see :func:`interpolate_monotonic`
    aux_min_level_coord : xarray.DataArray or float, optional
        pressure (Pa) of ``aux_min_level_data``
    aux_max_level_data : xarray.DataArray or float, optional
        see :func:`interpolate_monotonic`
    aux_max_level_coord : xarray.DataArray or float, optional
        pressure (Pa) of ``aux_max_level_data``

    Returns
    -------
    field_on_target : xarray.DataArray
        field on target (i.e., pressure) coordinates, labelled in Pa. See
        :func:`interpolate_monotonic`.

    """
    check_vertical_dim(data, vertical_dim)
    values = np.atleast_1d(np.asarray(target_p))
    if values.ndim != 1:
        raise ValueError(f'"target_p" must be a number or a 1D sequence. Found an array of shape {values.shape}.')
    # raises the errors of the array function for the units, the range and the interpolation
    _validate(array.interpolate_to_pressure_levels, np.array([2.0, 1.0]), values, target_p_units, interpolation)
    _paired(
        aux_min_level_data=aux_min_level_data,
        aux_min_level_coord=aux_min_level_coord,
        aux_max_level_data=aux_max_level_data,
        aux_max_level_coord=aux_max_level_coord,
    )

    values = np.sort(values)
    labels = values * _PRESSURE_UNITS[target_p_units]

    out_dim = temporary_dim(data, vertical_dim)
    target, _ = levels_arg("target_p", values, data, vertical_dim, out_dim)
    aux, fixed = single_level_args(
        data,
        vertical_dim,
        aux_min_level_data=aux_min_level_data,
        aux_min_level_coord=aux_min_level_coord,
        aux_max_level_data=aux_max_level_data,
        aux_max_level_coord=aux_max_level_coord,
    )

    return apply_vertical(
        array.interpolate_to_pressure_levels,
        [
            Arg("data", data, vertical_dim),
            profile_arg("p", p, data, vertical_dim),
            target,
            *aux,
        ],
        vertical_dim=vertical_dim,
        out_dim=out_dim,
        out_labels=labels,
        fixed={"target_p_units": target_p_units, "interpolation": interpolation, **fixed},
    )


def interpolate_sleve_to_coord_levels(
    data: xr.DataArray,
    h: xr.DataArray,
    coord: xr.DataArray,
    target_coords: Sequence[float],
    coord_type: str | None = None,
    folding_mode: Literal["low_fold", "high_fold", "undef_fold"] = "undef_fold",
    vertical_dim: str = "z",
) -> xr.DataArray:
    """Interpolate a field from sleve levels to coordinates w.r.t. an arbitrary field.

    A thin wrapper around :func:`earthkit.meteo.vertical.array.interpolate_sleve_to_coord_levels`,
    which does the computation (see there for the details). Dask arrays are computed lazily.

    Parameters
    ----------
    data : xarray.DataArray
        field to interpolate (e.g. on model levels)
    h : xarray.DataArray
        height on same levels as data field. Its dimensions must be dimensions of ``data``, the
        missing ones are broadcast. The ``vertical_dim`` coordinate is ignored: the levels
        are matched with the ones of ``data`` by position.
    coord : xarray.DataArray
        target field on same levels as data field. See ``h``.
    target_coords : sequence of float
        target coordinate values: a number, a list or a 1D array (or a 1D DataArray with the
        dimension ``vertical_dim``, whose coordinate labels the output levels).
    coord_type : str, optional
        type of level of the output. Currently unused.
        Intended for future use in the output metadata.
    folding_mode : str
        handle when the target is observed multiple times in a column,
        one of {"low_fold", "high_fold", "undef_fold"}
    vertical_dim : str
        name of the vertical dimension

    Returns
    -------
    xarray.DataArray
        field on target coordinates. ``vertical_dim`` stays at its position and has the size of
        the number of targets. Its coordinate holds the target values. The name, attributes and
        the coordinates not depending on ``vertical_dim`` are the ones of ``data``.

    """
    check_vertical_dim(data, vertical_dim)
    # raises the errors of the array function for the folding mode
    _validate(array.interpolate_sleve_to_coord_levels, np.array([0.0, 1.0]), np.array([0.0, 1.0]), [0.5], folding_mode)

    out_dim = temporary_dim(data, vertical_dim)
    target, labels = levels_arg("target_coords", target_coords, data, vertical_dim, out_dim, nd=False)

    return apply_vertical(
        array.interpolate_sleve_to_coord_levels,
        [
            Arg("data", data, vertical_dim),
            profile_arg("h", h, data, vertical_dim),
            profile_arg("coord", coord, data, vertical_dim),
            target,
        ],
        vertical_dim=vertical_dim,
        out_dim=out_dim,
        out_labels=labels,
        dtype=_float_dtype(data),
        fixed={"folding_mode": folding_mode},
    )


def interpolate_sleve_to_theta_levels(
    data: xr.DataArray,
    h: xr.DataArray,
    theta: xr.DataArray,
    target_theta: Sequence[float],
    target_t_units: Literal["K", "cK"] = "K",
    folding_mode: Literal["low_fold", "high_fold", "undef_fold"] = "undef_fold",
    vertical_dim: str = "z",
) -> xr.DataArray:
    """Interpolate a field from sleve levels to potential temperature coordinates.

    A thin wrapper around :func:`earthkit.meteo.vertical.array.interpolate_sleve_to_theta_levels`,
    which does the computation (see there for the details). Dask arrays are computed lazily.

    Parameters
    ----------
    data : xarray.DataArray
        field to interpolate
    h : xarray.DataArray
        height. See :func:`interpolate_sleve_to_coord_levels`.
    theta : xarray.DataArray
        potential temperature theta in K
    target_theta : list of float
        target coordinate values in the range [1, 1000] K
    target_t_units : str
        target coordinate units, one of {"K", "cK"}
    folding_mode : str
        handle when the target is observed multiple times in a column,
        one of {"low_fold", "high_fold", "undef_fold"}
    vertical_dim : str
        name of the vertical dimension

    Returns
    -------
    xarray.DataArray
        field on target (i.e., theta) coordinates, labelled in K. See
        :func:`interpolate_sleve_to_coord_levels`.

    """
    check_vertical_dim(data, vertical_dim)
    values = np.atleast_1d(np.asarray(target_theta))
    if values.ndim != 1:
        raise ValueError(f'"target_theta" must be a number or a 1D sequence. Found an array of shape {values.shape}.')
    # raises the errors of the array function for the units, the range and the folding mode
    _validate(
        array.interpolate_sleve_to_theta_levels,
        np.array([0.0, 1.0]),
        np.array([1.0, 2.0]),
        values,
        target_t_units,
        folding_mode,
    )

    labels = values * _THETA_UNITS[target_t_units]

    out_dim = temporary_dim(data, vertical_dim)
    target, _ = levels_arg("target_theta", values, data, vertical_dim, out_dim)

    return apply_vertical(
        array.interpolate_sleve_to_theta_levels,
        [
            Arg("data", data, vertical_dim),
            profile_arg("h", h, data, vertical_dim),
            profile_arg("theta", theta, data, vertical_dim),
            target,
        ],
        vertical_dim=vertical_dim,
        out_dim=out_dim,
        out_labels=labels,
        dtype=_float_dtype(data),
        fixed={"target_t_units": target_t_units, "folding_mode": folding_mode},
    )


def _no_coefficients_error() -> ValueError:
    return ValueError(
        '"A" and "B" must be provided: they are not read from the data, unless it has a parametric CF '
        'vertical coordinate. See the "pressure_on_parametric_levels" and "height_on_parametric_levels" '
        "functions for parametric coordinates."
    )


def _hybrid_coefficients(data: xr.DataArray, vertical_dim: str, A, B) -> tuple[np.ndarray, np.ndarray]:
    """Return the hybrid coefficients ``A`` and ``B`` as 1D arrays after checking them against ``data``."""
    if A is None or B is None:
        raise _no_coefficients_error()
    A = np.asarray(A)
    B = np.asarray(B)
    if A.ndim != 1 or B.ndim != 1:
        raise ValueError(f'"A" and "B" must be 1D. Found shapes {A.shape} and {B.shape}.')
    if A.shape != B.shape:
        raise ValueError(f'"A" and "B" must have the same length. Found len(A)={len(A)}, len(B)={len(B)}.')
    nlev = len(A) - 1
    if data.sizes[vertical_dim] > nlev:
        raise ValueError(
            f'"data" has {data.sizes[vertical_dim]} levels along "{vertical_dim}", but "A" and "B" define only '
            f"{nlev} hybrid full-levels."
        )
    return A, B


def _full_level_coefficients(data: xr.DataArray, vertical_dim: str, A, B) -> tuple[np.ndarray, np.ndarray]:
    """Return the coefficients at the full levels, subset to the levels of ``data``.

    ``A`` and ``B`` are the hybrid coefficients of the CF formula evaluated at the full
    levels of the coordinate. As in :func:`_hybrid_coefficients`, ``data`` may hold a
    contiguous range of levels including the bottom-most one, which is matched with the
    last ones of the coordinate.
    """
    if A is None or B is None:
        raise _no_coefficients_error()
    A = np.asarray(A, dtype=float)
    B = np.asarray(B, dtype=float)
    if A.ndim != 1 or B.ndim != 1:
        raise ValueError(f'"A" and "B" must be 1D. Found shapes {A.shape} and {B.shape}.')
    if A.shape != B.shape:
        raise ValueError(f'"A" and "B" must have the same length. Found len(A)={len(A)}, len(B)={len(B)}.')
    nlev = data.sizes[vertical_dim]
    if nlev > len(A):
        raise ValueError(
            f'"data" has {nlev} levels along "{vertical_dim}", but the CF vertical coordinate only defines '
            f"{len(A)} full-levels."
        )
    return A[-nlev:], B[-nlev:]


def _full_levels_block(
    data,
    target_p,
    *,
    sp,
    A,
    B,
    interpolation,
    vertical_dim,
    aux_bottom_data=None,
    aux_bottom_p=None,
    aux_top_data=None,
    aux_top_p=None,
):
    """Block function of :func:`interpolate_hybrid_to_pressure_levels` with coefficients at the full levels.

    The pressure the data is interpolated from is ``A + B * sp``, the CF formula of the
    coordinate evaluated at its full levels, and not the midpoint of the half levels as in
    :func:`earthkit.meteo.vertical.array.interpolate_hybrid_to_pressure_levels`.
    """
    shape = (1,) * (data.ndim - 1) + (len(A),)
    p = A.reshape(shape) + B.reshape(shape) * np.asarray(sp)[..., None]
    return array.interpolate_monotonic(
        data=data,
        coords=p,
        target_coords=target_p,
        interpolation=interpolation,
        aux_min_level_data=aux_top_data,
        aux_min_level_coord=aux_top_p,
        aux_max_level_data=aux_bottom_data,
        aux_max_level_coord=aux_bottom_p,
        vertical_dim=vertical_dim,
    )


def _paired_aux(**aux) -> None:
    """Check that each auxiliary level (``aux_<level>_data`` and ``aux_<level>_<coord>``) is given completely."""
    for level in ("bottom", "top"):
        names = [n for n in aux if n.startswith(f"aux_{level}_")]
        given = [aux[n] is not None for n in names]
        if any(given) and not all(given):
            raise ValueError(f"{' and '.join(repr(n) for n in names)} must be given together.")


def _check_height(h_type: str, h_reference: str) -> None:
    if h_type not in ("geometric", "geopotential"):
        raise ValueError(f"Unknown {h_type=}. Use 'geometric' or 'geopotential'.")
    if h_reference not in ("ground", "sea"):
        raise ValueError(f"Unknown {h_reference=}. Use 'sea' or 'ground'.")


def interpolate_hybrid_to_pressure_levels(
    data: xr.DataArray,
    target_p: Sequence[float] | xr.DataArray,
    sp: xr.DataArray | float,
    A: Sequence[float] | np.ndarray | xr.DataArray | None,
    B: Sequence[float] | np.ndarray | xr.DataArray | None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: xr.DataArray | float | None = None,
    aux_bottom_p: xr.DataArray | float | None = None,
    aux_top_data: xr.DataArray | float | None = None,
    aux_top_p: xr.DataArray | float | None = None,
    vertical_dim: str = "z",
) -> xr.DataArray:
    """Interpolate data from hybrid full-levels (IFS model levels) to pressure levels.

    A thin wrapper around :func:`earthkit.meteo.vertical.array.interpolate_hybrid_to_pressure_levels`,
    which does the computation (see there for the details). Dask arrays are computed lazily.

    When ``A`` or ``B`` is None and ``data`` has a parametric CF vertical coordinate, the
    missing coefficients are read from its metadata (see :mod:`earthkit.meteo.vertical.xarray._cf`).
    The coordinate must be of the form ``p = A + B * ps`` and have its levels ordered from the
    top of the atmosphere to the surface. When it only defines its terms at the full levels
    (a DataArray cannot carry the half-level variables), the interpolation is made from the
    pressure ``A + B * ps`` at those full levels instead of the hybrid midpoints.

    Parameters
    ----------
    data : xarray.DataArray
        Data to be interpolated. Must have the dimension ``vertical_dim`` with the hybrid
        full-levels in ascending order with respect to the model level number. A contiguous
        subset of levels including the bottom-most one is allowed.
    target_p : sequence of float or xarray.DataArray
        Target pressure levels (Pa): a number, a list or a 1D array, or a DataArray with the
        dimension ``vertical_dim`` holding the target levels, whose other dimensions must be
        dimensions of ``data`` (the levels then vary over them). The ``vertical_dim``
        coordinate of the DataArray (or else its index 0..n-1) labels the output levels. A plain
        array with more than one dimension is not accepted.
    sp : xarray.DataArray or float
        Surface pressure (Pa). A number or a DataArray without ``vertical_dim`` whose dimensions
        are dimensions of ``data``.
    A : list, numpy.ndarray or xarray.DataArray or None
        A-coefficients defining the hybrid levels (Pa, 1D). Must contain all the half-levels
        in ascending order with respect to the model level number. Required, unless they can
        be read from the CF metadata of ``data``. Explicitly passed coefficients always take
        priority over the ones of the data. Pass None to read it from the data.
    B : list, numpy.ndarray or xarray.DataArray or None
        B-coefficients defining the hybrid levels (dimensionless, 1D). Must have the same
        size as ``A``. Required, unless read from the CF metadata of ``data``.
    alpha_top : {"ifs", "arpege"}, default="ifs"
        Option to initialise the alpha parameters on the top of the model atmosphere. See
        :func:`earthkit.meteo.vertical.array.pressure_on_hybrid_levels`. Unused when the
        coefficients are read at the full levels of the CF coordinate.
    interpolation : {"linear", "log", "nearest"}, default="linear"
        Interpolation mode.
    aux_bottom_data : xarray.DataArray or float, optional
        Auxiliary data for interpolation to targets below the bottom hybrid full-level and above
        ``aux_bottom_p``. A number or a DataArray without ``vertical_dim`` whose dimensions are
        dimensions of ``data``. Must be given together with ``aux_bottom_p``.
    aux_bottom_p : xarray.DataArray or float, optional
        Pressures (Pa) of ``aux_bottom_data``.
    aux_top_data : xarray.DataArray or float, optional
        Auxiliary data for interpolation to targets above the top hybrid full-level and below
        ``aux_top_p``. Must be given together with ``aux_top_p``.
    aux_top_p : xarray.DataArray or float, optional
        Pressures (Pa) of ``aux_top_data``.
    vertical_dim : str
        Name of the vertical dimension. When it is not a dimension of ``data`` while the CF
        coordinate read from it has one, the dimension of the coordinate is used.

    Returns
    -------
    xarray.DataArray
        Data on the target pressure levels. ``vertical_dim`` stays at its position and has the
        size of the number of targets. Its coordinate holds the target levels (Pa). The name,
        attributes and the coordinates not depending on ``vertical_dim`` are the ones of ``data``.
        The values are NaN where the interpolation is not possible.

    Raises
    ------
    ValueError
        If ``A`` or ``B`` is missing and cannot be read from the data, they are not 1D or of
        different length, or ``data`` has more levels than they define. Also when the CF
        coordinate of the data cannot be used by the hybrid functions.

    """
    A, B, vertical_dim, full_levels = _cf.auto_coefficients(data, A, B, vertical_dim=vertical_dim, allow_full=True)
    check_vertical_dim(data, vertical_dim)
    if full_levels:
        A, B = _full_level_coefficients(data, vertical_dim, A, B)
    else:
        A, B = _hybrid_coefficients(data, vertical_dim, A, B)
    _validate(array.interpolate_monotonic, np.array([2.0, 1.0]), [1.5], interpolation)
    _paired_aux(
        aux_bottom_data=aux_bottom_data, aux_bottom_p=aux_bottom_p, aux_top_data=aux_top_data, aux_top_p=aux_top_p
    )

    out_dim = temporary_dim(data, vertical_dim)
    target, labels = levels_arg("target_p", target_p, data, vertical_dim, out_dim)
    singles, fixed = single_level_args(
        data,
        vertical_dim,
        sp=sp,
        aux_bottom_data=aux_bottom_data,
        aux_bottom_p=aux_bottom_p,
        aux_top_data=aux_top_data,
        aux_top_p=aux_top_p,
    )

    if full_levels:
        # the coefficients only define the pressure at the full levels: interpolate from that,
        # there is no half level to reconstruct the midpoints from
        block_func = _full_levels_block
        extra = {}
    else:
        block_func = array.interpolate_hybrid_to_pressure_levels
        extra = {"alpha_top": alpha_top}

    return apply_vertical(
        block_func,
        [Arg("data", data, vertical_dim), target, *singles],
        vertical_dim=vertical_dim,
        out_dim=out_dim,
        out_labels=labels,
        dtype=_float_dtype(data),
        fixed={"A": A, "B": B, "interpolation": interpolation, **extra, **fixed},
    )


def interpolate_hybrid_to_height_levels(
    data: xr.DataArray,
    target_h: Sequence[float] | xr.DataArray,
    t: xr.DataArray,
    q: xr.DataArray,
    zs: xr.DataArray | float | None,
    sp: xr.DataArray | float,
    A: Sequence[float] | np.ndarray | xr.DataArray | None,
    B: Sequence[float] | np.ndarray | xr.DataArray | None,
    alpha_top: Literal["ifs", "arpege"] = "ifs",
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: xr.DataArray | float | None = None,
    aux_bottom_h: xr.DataArray | float | None = None,
    aux_top_data: xr.DataArray | float | None = None,
    aux_top_h: xr.DataArray | float | None = None,
    vertical_dim: str = "z",
) -> xr.DataArray:
    """Interpolate data from hybrid full-levels (IFS model levels) to height levels.

    A thin wrapper around :func:`earthkit.meteo.vertical.array.interpolate_hybrid_to_height_levels`,
    which does the computation (see there for the details). Dask arrays are computed lazily.

    When ``A`` or ``B`` is None and ``data`` has a parametric CF vertical coordinate, the
    missing coefficients are read from its metadata, as in
    :func:`interpolate_hybrid_to_pressure_levels`. Only the half-level coefficients can be
    used here: the computation needs the pressure at the level interfaces.

    Parameters
    ----------
    data : xarray.DataArray
        Data to be interpolated. See :func:`interpolate_hybrid_to_pressure_levels`.
    target_h : sequence of float or xarray.DataArray
        Target height levels (m): a number, a list or a 1D array, or a DataArray with the
        dimension ``vertical_dim`` holding the target levels. See ``target_p`` of
        :func:`interpolate_hybrid_to_pressure_levels`. The type of the height and the
        reference level are defined by ``h_type`` and ``h_reference``.
    t : xarray.DataArray
        Temperature on hybrid full-levels (K). Must have the dimension ``vertical_dim`` with the
        same level range and order as ``data``. Its other dimensions must be dimensions of
        ``data``, the missing ones are broadcast. The ``vertical_dim`` coordinate is ignored:
        the levels are matched with the ones of ``data`` by position.
    q : xarray.DataArray
        Specific humidity on hybrid full-levels (kg/kg). See ``t``.
    zs : xarray.DataArray or float or None
        Surface geopotential (m2/s2): a number or a DataArray without ``vertical_dim`` whose
        dimensions are dimensions of ``data``. Not used (and can be None) when ``h_type`` is
        "geopotential" and ``h_reference`` is "ground".
    sp : xarray.DataArray or float
        Surface pressure (Pa). See ``zs``.
    A : list, numpy.ndarray or xarray.DataArray or None
        A-coefficients defining the hybrid levels (Pa, 1D). Required, unless they can be read
        from the CF metadata of ``data``, see :func:`interpolate_hybrid_to_pressure_levels`.
        Only the half-level coefficients are read: a coordinate which defines its terms at the
        full levels alone raises a ValueError.
    B : list, numpy.ndarray or xarray.DataArray or None
        B-coefficients defining the hybrid levels (dimensionless, 1D). Same as ``A``.
    alpha_top : {"ifs", "arpege"}, default="ifs"
        Option to initialise the alpha parameters on the top of the model atmosphere. See
        :func:`earthkit.meteo.vertical.array.pressure_on_hybrid_levels`.
    h_type : {"geometric", "geopotential"}, default="geometric"
        Type of height.
    h_reference : {"ground", "sea"}, default="ground"
        Reference level of the height: the ground/surface level or the sea level.
    interpolation : {"linear", "log", "nearest"}, default="linear"
        Interpolation mode.
    aux_bottom_data : xarray.DataArray or float, optional
        Auxiliary data for interpolation to heights between the bottom hybrid full-level and
        ``aux_bottom_h``. A number or a DataArray without ``vertical_dim`` whose dimensions are
        dimensions of ``data``. Must be given together with ``aux_bottom_h``.
    aux_bottom_h : xarray.DataArray or float, optional
        Heights (m) of ``aux_bottom_data``, in the type and reference defined by ``h_type`` and
        ``h_reference``.
    aux_top_data : xarray.DataArray or float, optional
        Auxiliary data for interpolation to heights above the top hybrid full-level and below
        ``aux_top_h``. Must be given together with ``aux_top_h``.
    aux_top_h : xarray.DataArray or float, optional
        Heights (m) of ``aux_top_data``.
    vertical_dim : str
        Name of the vertical dimension.

    Returns
    -------
    xarray.DataArray
        Data on the target height levels, labelled in m. See
        :func:`interpolate_hybrid_to_pressure_levels`.

    Raises
    ------
    ValueError
        If ``A`` or ``B`` is missing and cannot be read from the data, they are not 1D or of
        different length, or ``data`` has more levels than they define; if ``zs`` is None while
        it is needed. Also when the CF coordinate of the data cannot be used by the hybrid
        functions.

    """
    A, B, vertical_dim, _ = _cf.auto_coefficients(data, A, B, vertical_dim=vertical_dim)
    check_vertical_dim(data, vertical_dim)
    A, B = _hybrid_coefficients(data, vertical_dim, A, B)
    _check_height(h_type, h_reference)
    if zs is None and not (h_type == "geopotential" and h_reference == "ground"):
        raise ValueError('"zs" must be provided unless "h_type" is "geopotential" and "h_reference" is "ground".')
    _validate(array.interpolate_monotonic, np.array([2.0, 1.0]), [1.5], interpolation)
    _paired_aux(
        aux_bottom_data=aux_bottom_data, aux_bottom_h=aux_bottom_h, aux_top_data=aux_top_data, aux_top_h=aux_top_h
    )

    out_dim = temporary_dim(data, vertical_dim)
    target, labels = levels_arg("target_h", target_h, data, vertical_dim, out_dim)
    singles, fixed = single_level_args(
        data,
        vertical_dim,
        zs=zs,
        sp=sp,
        aux_bottom_data=aux_bottom_data,
        aux_bottom_h=aux_bottom_h,
        aux_top_data=aux_top_data,
        aux_top_h=aux_top_h,
    )
    fixed.setdefault("zs", None)

    return apply_vertical(
        array.interpolate_hybrid_to_height_levels,
        [
            Arg("data", data, vertical_dim),
            target,
            profile_arg("t", t, data, vertical_dim),
            profile_arg("q", q, data, vertical_dim),
            *singles,
        ],
        vertical_dim=vertical_dim,
        out_dim=out_dim,
        out_labels=labels,
        dtype=_float_dtype(data),
        fixed={
            "A": A,
            "B": B,
            "alpha_top": alpha_top,
            "h_type": h_type,
            "h_reference": h_reference,
            "interpolation": interpolation,
            **fixed,
        },
    )


def interpolate_pressure_to_height_levels(
    data: xr.DataArray,
    target_h: Sequence[float] | xr.DataArray,
    z: xr.DataArray,
    zs: xr.DataArray | float | None = None,
    h_type: Literal["geometric", "geopotential"] = "geometric",
    h_reference: Literal["ground", "sea"] = "ground",
    interpolation: Literal["linear", "log", "nearest"] = "linear",
    aux_bottom_data: xr.DataArray | float | None = None,
    aux_bottom_h: xr.DataArray | float | None = None,
    aux_top_data: xr.DataArray | float | None = None,
    aux_top_h: xr.DataArray | float | None = None,
    vertical_dim: str = "z",
) -> xr.DataArray:
    """Interpolate data from pressure levels to height levels.

    A thin wrapper around :func:`earthkit.meteo.vertical.array.interpolate_pressure_to_height_levels`,
    which does the computation (see there for the details). Dask arrays are computed lazily.

    Parameters
    ----------
    data : xarray.DataArray
        Data to be interpolated. Must have the dimension ``vertical_dim`` with the pressure
        levels ordered monotonically (ascending or descending) with respect to pressure.
    target_h : sequence of float or xarray.DataArray
        Target height levels (m): a number, a list or a 1D array, or a DataArray with the
        dimension ``vertical_dim`` holding the target levels, whose other dimensions must be
        dimensions of ``data`` (the levels then vary over them). The ``vertical_dim``
        coordinate of the DataArray (or else its index 0..n-1) labels the output levels. A plain
        array with more than one dimension is not accepted. The type of the height and the
        reference level are defined by ``h_type`` and ``h_reference``.
    z : xarray.DataArray
        Geopotential (m2/s2) on the same pressure levels as ``data``. Its other dimensions must
        be dimensions of ``data``, the missing ones are broadcast. The ``vertical_dim``
        coordinate is ignored: the levels are matched with the ones of ``data`` by position.
    zs : xarray.DataArray or float, optional
        Surface geopotential (m2/s2): a number or a DataArray without ``vertical_dim`` whose
        dimensions are dimensions of ``data``. Required when ``h_reference`` is "ground".
    h_type : {"geometric", "geopotential"}, default="geometric"
        Type of height.
    h_reference : {"ground", "sea"}, default="ground"
        Reference level of the height: the ground/surface level or the sea level.
    interpolation : {"linear", "log", "nearest"}, default="linear"
        Interpolation mode.
    aux_bottom_data : xarray.DataArray or float, optional
        Auxiliary data for interpolation to heights between the bottom pressure level and
        ``aux_bottom_h``. A number or a DataArray without ``vertical_dim`` whose dimensions are
        dimensions of ``data``. Must be given together with ``aux_bottom_h``.
    aux_bottom_h : xarray.DataArray or float, optional
        Heights (m) of ``aux_bottom_data``, in the type and reference defined by ``h_type`` and
        ``h_reference``.
    aux_top_data : xarray.DataArray or float, optional
        Auxiliary data for interpolation to heights between the top pressure level and
        ``aux_top_h``. Must be given together with ``aux_top_h``.
    aux_top_h : xarray.DataArray or float, optional
        Heights (m) of ``aux_top_data``.
    vertical_dim : str
        Name of the vertical dimension.

    Returns
    -------
    xarray.DataArray
        Data on the target height levels, labelled in m. ``vertical_dim`` stays at its position
        and has the size of the number of targets. The name, attributes and the coordinates not
        depending on ``vertical_dim`` are the ones of ``data``. The values are NaN where the
        interpolation is not possible.

    Raises
    ------
    ValueError
        If ``zs`` is None while ``h_reference`` is "ground".

    """
    check_vertical_dim(data, vertical_dim)
    _check_height(h_type, h_reference)
    if zs is None and h_reference == "ground":
        raise ValueError('"zs" must be provided when "h_reference" is "ground".')
    _validate(array.interpolate_monotonic, np.array([2.0, 1.0]), [1.5], interpolation)
    _paired_aux(
        aux_bottom_data=aux_bottom_data, aux_bottom_h=aux_bottom_h, aux_top_data=aux_top_data, aux_top_h=aux_top_h
    )

    out_dim = temporary_dim(data, vertical_dim)
    target, labels = levels_arg("target_h", target_h, data, vertical_dim, out_dim)
    singles, fixed = single_level_args(
        data,
        vertical_dim,
        zs=zs,
        aux_bottom_data=aux_bottom_data,
        aux_bottom_h=aux_bottom_h,
        aux_top_data=aux_top_data,
        aux_top_h=aux_top_h,
    )

    return apply_vertical(
        array.interpolate_pressure_to_height_levels,
        [Arg("data", data, vertical_dim), target, profile_arg("z", z, data, vertical_dim), *singles],
        vertical_dim=vertical_dim,
        out_dim=out_dim,
        out_labels=labels,
        dtype=_float_dtype(data),
        fixed={"h_type": h_type, "h_reference": h_reference, "interpolation": interpolation, **fixed},
    )
