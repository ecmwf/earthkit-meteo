from __future__ import annotations

from typing import Literal, Sequence

import numpy as np
from earthkit.utils.array import array_namespace

try:
    import xarray as xr
except ImportError as e:
    raise RuntimeError("vertical.xarray.interpolation requires xarray") from e

from .. import array
from .._units import _HEIGHT_UNITS, _PRESSURE_UNITS, _THETA_UNITS, _to_si
from ._wrap import Arg, apply_vertical, check_vertical_dim, levels_arg, profile_arg, single_level_args, temporary_dim

_NOT_MONOTONIC = "target data is not monotonic in the vertical dimension"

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
    """Data type of the interpolation results: the one of ``data`` when floating point, else float64.

    The array functions compute integer and bool data in float64; with dask the result must
    declare that data type, not the integer one of the data.
    """
    return data.dtype if np.issubdtype(data.dtype, np.floating) else np.dtype("float64")


def _convert(coord, name: str, units: dict) -> xr.DataArray:
    """Convert the pressure/height input ``coord`` to SI units with its ``units`` attribute.

    ``units`` is the mapping of the supported units to their conversion factors (see
    :mod:`earthkit.meteo.vertical._units`). A missing attribute means the SI unit. An
    unsupported unit raises a ValueError, as for the vertical integrals. Non-DataArray
    inputs (None, a number, an array) have no attribute and are returned unchanged.
    """
    return _to_si(coord, name, units) if isinstance(coord, xr.DataArray) else coord


def _monotonic_dtype(data: xr.DataArray) -> np.dtype:
    """Data type of the monotonic interpolation results: float64 for integer and bool data, else the one of ``data``.

    The array function ``interpolate_monotonic`` computes integer and bool data in float64 and
    keeps every other data type (float and complex).
    """
    if np.issubdtype(data.dtype, np.integer) or np.issubdtype(data.dtype, np.bool_):
        return np.dtype("float64")
    return data.dtype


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


def _first_column(coord):
    """Return the column of ``coord`` along its last axis, at the zero index of the other axes (a view)."""
    return coord[(0,) * (coord.ndim - 1) + (slice(None),)]


def _collapse(coord):
    """Return the only column of ``coord`` when all its columns are the same, else ``coord``.

    :func:`earthkit.meteo.vertical.xarray._wrap.apply_vertical` broadcasts the vertical coordinate
    to the shape of the data. When it varies only along the vertical dimension the axes it is
    broadcast over have stride 0: every column is the first one and the monotonicity check can be
    done on that one column instead of on the whole block.
    """
    strides = getattr(coord, "strides", None)
    if isinstance(strides, tuple) and coord.ndim > 1 and all(s == 0 for s in strides[:-1]):
        return _first_column(coord)
    return coord


def _column_direction(column, xp) -> int:
    """Return the direction of the finite values of ``column``: 1, -1, or 0 when they give no hint.

    Without a hint means that the column has less than two finite values or that its first and
    last finite value are the same, which no strictly monotonic column can do.
    """
    values = column[xp.isfinite(column)]
    if len(values) < 2:
        return 0
    if bool(values[-1] > values[0]):
        return 1
    if bool(values[-1] < values[0]):
        return -1
    return 0


def _exact_dtype(dtype, xp) -> bool:
    """Whether ``dtype`` holds whole numbers: a signed or unsigned integer, or a bool."""
    return bool(xp.issubdtype(dtype, xp.integer) or xp.issubdtype(dtype, xp.bool_))


def _integer_monotonic(coord, xp) -> bool:
    """Whether ``coord`` of integer or bool data type is strictly monotonic in a shared direction.

    ``coord`` has the vertical axis last. Such a coordinate has no NaN and no infinite value, so
    every value is compared, and the direction is read from the ends of the first column as for a
    floating point one: equal ends give no direction, which no strictly monotonic column can do.

    The neighbours of each column are compared on their own values, and not on their differences
    as the floating point paths do: a difference overflows for the signed types and wraps around
    for the unsigned ones, and a cast to float64, needed by the differences of infinities, would
    make two consecutive 64-bit integers above 2**53 equal.
    """
    column = _first_column(coord)
    if bool(column[-1] == column[0]):
        return False
    if bool(column[-1] > column[0]):
        return bool(xp.all(coord[..., 1:] > coord[..., :-1]))
    return bool(xp.all(coord[..., :-1] > coord[..., 1:]))


def _point_major(coord) -> bool:
    """Whether ``coord`` is laid out point after point, the differences of its last axis being
    the differences of one pass over its whole buffer (the layout of the dask chunks, and of a
    single collapsed column).
    """
    flags = getattr(coord, "flags", None)
    return flags is not None and bool(flags["C_CONTIGUOUS"])


def _flat_verdict(coord, xp, direction: int):
    """Judge ``coord`` on the differences of its whole buffer: True (passes), False (fails) or None.

    The block must be point-major (:func:`_point_major`); the differences of its last axis then
    come out of one pass over the buffer, about twice as fast as one difference run per column.
    The last level of a column is followed in the buffer by the first level of the next column,
    not by its own next level: those differences get a value no column of this direction can
    have, so that they neither pass nor fail the test, and every non-finite value keeps a
    difference of its own that is not one of those.

    True means that all the remaining differences go the way of ``direction`` with a strict sign:
    a column then is monotonic, and a non-finite value could only have hidden a difference of the
    neutral extreme at its column's end, where the finite values keep their order. False means
    that one such difference is finite and goes against ``direction``, between two finite values:
    the block fails. None means that a non-finite difference is in the way: only the scan of
    :func:`_scanned_monotonic`, which compares the values and not their differences, can tell.
    """
    nlev = coord.shape[-1]
    # subtracting two infinite values warns, and such a difference only tells that a value is
    # not finite, which the scan then leaves out
    with np.errstate(invalid="ignore", over="ignore"):
        diff = xp.diff(coord.reshape(-1))
    # the cross-column differences, which no column of this direction can give
    diff[nlev - 1 :: nlev] = direction * xp.inf
    edge = xp.max(diff) if direction < 0 else xp.min(diff)
    if bool(edge * direction > 0.0):
        return True
    if bool(xp.isfinite(edge)):
        return False
    return None


_SCAN_TILE = 128  # columns per tile of the transpose copy of _scan_columns


def _scan_columns(coord, xp):
    """The columns of ``coord`` as the rows of a 2D array whose level vectors are contiguous.

    ``coord`` has the vertical axis last, so a row here is one level of all the columns, which is
    the vector the scans step through. For a block laid out level after level (F-contiguous, as
    xarray hands its numpy blocks over) this is the free transpose view, for a collapsed 1D block
    it is that block as one column, and for a 2D block laid out point after point (C-contiguous,
    as dask materialises its chunks) the view is made contiguous one tile of columns at a time:
    that costs a copy of the block which cache blocking keeps to its own read and write, and it
    spares every later step its strided re-reads of the whole block. A block keeps the horizontal
    dimensions of the data, so it also arrives with more than two of them (e.g. ("level", "x",
    "z")): its transpose is then none of the cases above and is copied whole, correctly if not
    quickly.
    """
    columns = xp.moveaxis(coord, -1, 0)
    if columns.ndim == 1:
        return columns.reshape(columns.shape[0], 1)
    flags = getattr(columns, "flags", None)
    if flags is not None and flags["C_CONTIGUOUS"]:
        return columns.reshape(columns.shape[0], -1)
    if columns.ndim == 2:
        nlev, ncol = columns.shape
        out = xp.empty((nlev, ncol), dtype=columns.dtype)
        for j in range(0, ncol, _SCAN_TILE):
            xp.copyto(out[:, j : j + _SCAN_TILE], columns[:, j : j + _SCAN_TILE])
        return out
    return xp.ascontiguousarray(columns).reshape(columns.shape[0], -1)


def _fast_scan(columns, xp, direction: int) -> bool:
    """Return True when the scan of the rule finds no break, except that infinities can make it.

    ``columns`` has one row per level and its level vectors contiguous; it is scanned as a loop
    over its rows, every step a vector operation over the columns, which numpy's accumulate along
    an axis does one element at a time and so costs about ten times more. The running extreme in
    ``run`` starts at the neutral value of the direction and takes the finite values as they come:
    every comparison against NaN is False and ``fmax``/``fmin`` ignore a NaN operand, so a NaN
    level can neither break the scan nor move the running extreme, exactly as the rule wants. An
    infinite value in a column does break it where the rule passes it by: it fires the comparison
    against itself or it carries the running extreme past every finite value after it, so a False
    here is only sure on columns without infinities and otherwise needs :func:`_careful_scan`. A
    True is sure whatever the columns hold.
    """
    run = xp.full(columns.shape[1], -xp.inf if direction > 0 else xp.inf)
    broken = xp.empty(columns.shape[1], dtype=bool)
    strict = xp.less_equal if direction > 0 else xp.greater_equal
    merge = xp.fmax if direction > 0 else xp.fmin
    for i in range(columns.shape[0]):
        level = columns[i]
        strict(level, run, out=broken)
        if bool(broken.any()):
            return False
        merge(run, level, out=run)
    return True


def _careful_scan(columns, xp, direction: int) -> bool:
    """Return True when every column of ``columns`` is strictly monotonic in ``direction``.

    The exact scan of the rule, the fallback of :func:`_fast_scan` for the break that an infinite
    value can fake: each level is copied and its non-finite values replaced by the neutral extreme
    of the direction, where they cannot break the comparison and cannot move the running extreme,
    and the positions that were finite are the only ones the comparison may answer for.
    """
    neutral = -xp.inf if direction > 0 else xp.inf
    strict = xp.less_equal if direction > 0 else xp.greater_equal
    merge = xp.maximum if direction > 0 else xp.minimum
    run = xp.full(columns.shape[1], neutral)
    level = xp.empty(columns.shape[1], dtype=columns.dtype)
    finite = xp.empty(columns.shape[1], dtype=bool)
    not_finite = xp.empty(columns.shape[1], dtype=bool)
    broken = xp.empty(columns.shape[1], dtype=bool)
    for i in range(columns.shape[0]):
        xp.copyto(level, columns[i])
        xp.isfinite(level, out=finite)
        xp.logical_not(finite, out=not_finite)
        xp.copyto(level, neutral, where=not_finite)
        strict(level, run, out=broken)
        xp.logical_and(broken, finite, out=broken)
        if bool(broken.any()):
            return False
        merge(level, run, out=run)
    return True


def _scanned_monotonic(coord, xp, direction: int) -> bool:
    """Return True when every column of ``coord`` is strictly monotonic in ``direction``.

    ``coord`` has the vertical axis last and the non-finite values are left out, so a level is
    compared with the extreme of the finite levels before it along the vertical axis: its running
    maximum when the column increases (``direction`` 1) and its running minimum when it decreases
    (-1). A level that does not go beyond that extreme breaks the strict monotonicity, and so does
    a level equal to it, also when the two are separated by NaN. A column with less than two finite
    values has nothing to break and is monotonic in both directions.

    The scan runs over the levels of :func:`_scan_columns` as the loop of :func:`_fast_scan`, and
    only when that sees a break, again as the loop of :func:`_careful_scan` which leaves the
    infinite values out too.
    """
    columns = _scan_columns(coord, xp)
    if _fast_scan(columns, xp, direction):
        return True
    return _careful_scan(columns, xp, direction)


def _check_monotonic(coord) -> None:
    """Raise when the vertical coordinate of a block is not strictly monotonic in a shared direction.

    ``coord`` has the vertical axis last, as the blocks given to the array functions. Only the
    finite values of a column are compared with each other, also when NaN or infinite values are
    in between them, and the comparison is strict: two equal values in a column are not monotonic.
    All the columns of the block must go the same way; a column with less than two finite values
    goes both ways, so it neither decides the direction nor fails.

    A coordinate of integer or bool data type is checked on the neighbouring values themselves, by
    :func:`_integer_monotonic`: its values have no non-finite value, but they are not exact as
    float64 above 2**53 and their differences overflow or wrap around.

    The differences along the vertical axis decide the check on their own when every coordinate
    value is finite, which is the usual case: a column then is monotonic exactly when all its
    differences have the same strict sign, and the sign of the first usable column tells which one
    to look for. :func:`_flat_verdict` takes those differences for a point-major block, for which
    they come out of a single pass over its whole buffer; the ones along the last axis decide the
    check for the other blocks. A verdict that a non-finite value gets in the way, and a block
    whose columns give no hint of a direction, lead to :func:`_scanned_monotonic`, which is
    slower: it steps over the levels of a contiguous view of the block, one vectorised comparison
    and merge per level, because numpy's own accumulate along an axis walks it one element at a
    time.
    """
    xp = array_namespace(coord)
    coord = _collapse(coord)
    if coord.shape[-1] < 2:
        return  # nothing to compare: the array function raises for a single level
    if not xp.issubdtype(coord.dtype, xp.floating):
        if _exact_dtype(coord.dtype, xp):
            if not _integer_monotonic(coord, xp):
                raise ValueError(_NOT_MONOTONIC)
            return
        # the other data types (e.g. datetime64) are counted in units that float64 can hold
        coord = xp.asarray(coord, dtype="float64")  # their differences can overflow

    # the direction all the columns of a valid block go, read from the first one that can give it
    direction = _column_direction(_first_column(coord), xp)
    if direction and _point_major(coord):
        # the differences of the whole buffer, with the few values a non-finite one can hide
        verdict = _flat_verdict(coord, xp, direction)
        if verdict is True:
            return
        if verdict is None and _scanned_monotonic(coord, xp, direction):
            return
        raise ValueError(_NOT_MONOTONIC)

    # subtracting the infinite values warns, and their difference only tells that a value is not
    # finite, which the scan below then leaves out
    with np.errstate(invalid="ignore", over="ignore"):
        diff = xp.diff(coord, axis=-1)
    # the differences going that way everywhere, with a strict sign, also means that none of them
    # is NaN or infinite: a column of finite values only, with the neighbours to compare
    if direction < 0 and bool(xp.max(diff) < 0.0):
        return
    if direction > 0 and bool(xp.min(diff) > 0.0):
        return

    if bool(xp.isfinite(xp.min(diff))) and bool(xp.isfinite(xp.max(diff))):
        # every coordinate value is finite, so the two tests above already cover the whole rule
        raise ValueError(_NOT_MONOTONIC)

    if direction == 0:
        monotonic = _scanned_monotonic(coord, xp, 1) or _scanned_monotonic(coord, xp, -1)
    else:
        monotonic = _scanned_monotonic(coord, xp, direction)
    if not monotonic:
        raise ValueError(_NOT_MONOTONIC)


def _with_monotonic_check(block_func, coord_name: str):
    """Return ``block_func`` checking the strict monotonicity of its vertical coordinate ``coord_name``.

    The coordinate is checked on every block the array function is called with, so a computation
    with dask arrays stays lazy and raises when it is computed. With numpy the whole call is one
    block, which raises in the call itself. The callers leave ``block_func`` unwrapped when their
    ``check_monotonic`` argument is False, so that the check costs nothing.
    """

    def wrapper(**kwargs):
        _check_monotonic(kwargs[coord_name])
        return block_func(**kwargs)

    return wrapper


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
    *,
    check_monotonic: bool = True,
) -> xr.DataArray:
    """Interpolate a field to isolevels of a monotonic target field.

    A thin wrapper around :func:`earthkit.meteo.vertical.array.interpolate_monotonic`, which
    does the computation (see there for the details). Dask arrays are computed lazily.

    Parameters
    ----------
    data : xarray.DataArray
        field to interpolate
    coords : xarray.DataArray
        target coordinate field data on the same levels as data. It is an arbitrary field: its
        "units" attribute is not used. Must have the dimension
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
    check_monotonic : bool
        whether to check that ``coords`` is strictly monotonic along ``vertical_dim`` before
        interpolating each block. Set it to False to skip the check and its cost when the
        coordinate is known to be monotonic: the check does not run at all then. The check
        usually adds a few percent to the run time, and more when ``coords`` contains NaN values
        or the input is a dask array.

    Returns
    -------
    field_on_target : xarray.DataArray
        field on target (i.e., pressure) coordinates. ``vertical_dim`` stays at its position and
        has the size of the number of targets. Its coordinate holds the target levels. The name,
        attributes and the coordinates not depending on ``vertical_dim`` are the ones of
        ``data``. The values are NaN where the interpolation is not possible; for "nearest" the
        value of the closest end level is used outside the coordinate range. Integer and bool
        ``data`` gives a float64 result.

    Raises
    ------
    ValueError
        If ``coords`` is not strictly monotonic along ``vertical_dim`` in every column of the
        block that is computed, ignoring its non-finite values, unless ``check_monotonic`` is
        False. All the columns of a block must go the same way, so individually monotonic columns
        going in opposite directions raise; with numpy the whole call is one block, so this is the
        whole array. The check runs on every block, so with dask the error comes when the result is
        computed.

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

    block_func = array.interpolate_monotonic
    if check_monotonic:
        block_func = _with_monotonic_check(block_func, "coords")

    return apply_vertical(
        block_func,
        [
            Arg("data", data, vertical_dim),
            profile_arg("coords", coords, data, vertical_dim),
            target,
            *aux,
        ],
        vertical_dim=vertical_dim,
        out_dim=out_dim,
        out_labels=labels,
        dtype=_monotonic_dtype(data),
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
    *,
    check_monotonic: bool = True,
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
        pressure field in Pa. Its ``units`` attribute may be "Pa" (default) or "hPa"; any
        other unit raises a ValueError. See ``coords`` of :func:`interpolate_monotonic`.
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
        pressure (Pa) of ``aux_min_level_data``. A DataArray may have a "units" attribute
        ("Pa" or "hPa", any other unit raises a ValueError).
    aux_max_level_data : xarray.DataArray or float, optional
        see :func:`interpolate_monotonic`
    aux_max_level_coord : xarray.DataArray or float, optional
        pressure (Pa) of ``aux_max_level_data``. A DataArray may have a "units" attribute
        ("Pa" or "hPa", any other unit raises a ValueError).
    check_monotonic : bool
        whether to check that ``p`` is strictly monotonic along ``vertical_dim`` before
        interpolating each block. See :func:`interpolate_monotonic`.

    Returns
    -------
    field_on_target : xarray.DataArray
        field on target (i.e., pressure) coordinates, labelled in Pa. See
        :func:`interpolate_monotonic`.

    Raises
    ------
    ValueError
        If ``check_monotonic`` is True and ``p`` is not strictly monotonic along ``vertical_dim``
        in every column of the block that is computed, ignoring its non-finite values. All the
        columns of a block must go the same way, so individually monotonic columns going in
        opposite directions raise; with numpy the whole call is one block, so this is the whole
        array. See :func:`interpolate_monotonic`.
    ValueError
        If the "units" attribute of ``p`` or of an auxiliary pressure coordinate is unsupported.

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
    p = _convert(p, "p", _PRESSURE_UNITS)
    aux_min_level_coord = _convert(aux_min_level_coord, "aux_min_level_coord", _PRESSURE_UNITS)
    aux_max_level_coord = _convert(aux_max_level_coord, "aux_max_level_coord", _PRESSURE_UNITS)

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

    block_func = array.interpolate_to_pressure_levels
    if check_monotonic:
        block_func = _with_monotonic_check(block_func, "p")

    return apply_vertical(
        block_func,
        [
            Arg("data", data, vertical_dim),
            profile_arg("p", p, data, vertical_dim),
            target,
            *aux,
        ],
        vertical_dim=vertical_dim,
        out_dim=out_dim,
        out_labels=labels,
        dtype=_monotonic_dtype(data),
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
        geometric height (m) on same levels as data field. Its ``units`` attribute may be "m"
        (default) or "km"; any other unit raises a ValueError. Its dimensions must be dimensions
        of ``data``, the missing ones are broadcast. The ``vertical_dim`` coordinate is ignored:
        the levels are matched with the ones of ``data`` by position.
    coord : xarray.DataArray
        target field on same levels as data field. See ``h``. It is an arbitrary field: its
        "units" attribute is not used.
    target_coords : sequence of float
        target coordinate values: a number, a list or a 1D array (or a 1D DataArray with the
        dimension ``vertical_dim``, whose coordinate labels the output levels). They are in the
        unit of ``coord``.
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
    h = _convert(h, "h", _HEIGHT_UNITS)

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
        geometric height (m), converted from its "units" attribute ("m" or "km", any other unit
        raises a ValueError). See :func:`interpolate_sleve_to_coord_levels`.
    theta : xarray.DataArray
        potential temperature theta in K. Its "units" attribute is not used.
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
    h = _convert(h, "h", _HEIGHT_UNITS)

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


def _hybrid_coefficients(data: xr.DataArray, vertical_dim: str, A, B) -> tuple[np.ndarray, np.ndarray]:
    """Return the hybrid coefficients ``A`` and ``B`` as 1D arrays after checking them against ``data``."""
    if A is None or B is None:
        raise ValueError('"A" and "B" must be provided: they are not read from the data.')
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
    A: Sequence[float] | np.ndarray | xr.DataArray,
    B: Sequence[float] | np.ndarray | xr.DataArray,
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
        are dimensions of ``data``. The "units" attribute of the DataArray may be "Pa" (default)
        or "hPa"; any other unit raises a ValueError.
    A : list, numpy.ndarray or xarray.DataArray
        A-coefficients defining the hybrid levels (1D). Must contain all the half-levels in
        ascending order with respect to the model level number. Required, since they are
        not read from the data.
    B : list, numpy.ndarray or xarray.DataArray
        B-coefficients defining the hybrid levels (1D). Must have the same size as ``A``.
    alpha_top : {"ifs", "arpege"}, default="ifs"
        Option to initialise the alpha parameters on the top of the model atmosphere. See
        :func:`earthkit.meteo.vertical.array.pressure_on_hybrid_levels`.
    interpolation : {"linear", "log", "nearest"}, default="linear"
        Interpolation mode.
    aux_bottom_data : xarray.DataArray or float, optional
        Auxiliary data for interpolation to targets below the bottom hybrid full-level and above
        ``aux_bottom_p``. A number or a DataArray without ``vertical_dim`` whose dimensions are
        dimensions of ``data``. Must be given together with ``aux_bottom_p``.
    aux_bottom_p : xarray.DataArray or float, optional
        Pressures (Pa) of ``aux_bottom_data``. The "units" attribute of a DataArray may be "Pa"
        (default) or "hPa"; any other unit raises a ValueError.
    aux_top_data : xarray.DataArray or float, optional
        Auxiliary data for interpolation to targets above the top hybrid full-level and below
        ``aux_top_p``. Must be given together with ``aux_top_p``.
    aux_top_p : xarray.DataArray or float, optional
        Pressures (Pa) of ``aux_top_data``. As ``aux_bottom_p``.
    vertical_dim : str
        Name of the vertical dimension.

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
        If ``A`` or ``B`` is missing, they are not 1D or of different length, or ``data`` has
        more levels than they define.
    ValueError
        If the "units" attribute of ``sp`` or of an auxiliary pressure is unsupported.

    """
    check_vertical_dim(data, vertical_dim)
    A, B = _hybrid_coefficients(data, vertical_dim, A, B)
    _validate(array.interpolate_monotonic, np.array([2.0, 1.0]), [1.5], interpolation)
    _paired_aux(
        aux_bottom_data=aux_bottom_data, aux_bottom_p=aux_bottom_p, aux_top_data=aux_top_data, aux_top_p=aux_top_p
    )
    sp = _convert(sp, "sp", _PRESSURE_UNITS)
    aux_bottom_p = _convert(aux_bottom_p, "aux_bottom_p", _PRESSURE_UNITS)
    aux_top_p = _convert(aux_top_p, "aux_top_p", _PRESSURE_UNITS)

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

    return apply_vertical(
        array.interpolate_hybrid_to_pressure_levels,
        [Arg("data", data, vertical_dim), target, *singles],
        vertical_dim=vertical_dim,
        out_dim=out_dim,
        out_labels=labels,
        dtype=_float_dtype(data),
        fixed={"A": A, "B": B, "alpha_top": alpha_top, "interpolation": interpolation, **fixed},
    )


def interpolate_hybrid_to_height_levels(
    data: xr.DataArray,
    target_h: Sequence[float] | xr.DataArray,
    t: xr.DataArray,
    q: xr.DataArray,
    zs: xr.DataArray | float | None,
    sp: xr.DataArray | float,
    A: Sequence[float] | np.ndarray | xr.DataArray,
    B: Sequence[float] | np.ndarray | xr.DataArray,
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
        Surface geopotential (m^2/s^2): a number or a DataArray without ``vertical_dim`` whose
        dimensions are dimensions of ``data``. Not used (and can be None) when ``h_type`` is
        "geopotential" and ``h_reference`` is "ground". Its "units" attribute is not used.
    sp : xarray.DataArray or float
        Surface pressure (Pa). The "units" attribute of the DataArray may be "Pa" (default) or
        "hPa"; any other unit raises a ValueError. See ``zs``.
    A : list, numpy.ndarray or xarray.DataArray
        A-coefficients defining the hybrid levels (1D), required. See
        :func:`interpolate_hybrid_to_pressure_levels`.
    B : list, numpy.ndarray or xarray.DataArray
        B-coefficients defining the hybrid levels (1D), required.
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
        If ``A`` or ``B`` is missing, they are not 1D or of different length, or ``data`` has
        more levels than they define; if ``zs`` is None while it is needed; if the "units"
        attribute of ``sp`` is unsupported.

    """
    check_vertical_dim(data, vertical_dim)
    A, B = _hybrid_coefficients(data, vertical_dim, A, B)
    _check_height(h_type, h_reference)
    if zs is None and not (h_type == "geopotential" and h_reference == "ground"):
        raise ValueError('"zs" must be provided unless "h_type" is "geopotential" and "h_reference" is "ground".')
    _validate(array.interpolate_monotonic, np.array([2.0, 1.0]), [1.5], interpolation)
    _paired_aux(
        aux_bottom_data=aux_bottom_data, aux_bottom_h=aux_bottom_h, aux_top_data=aux_top_data, aux_top_h=aux_top_h
    )
    sp = _convert(sp, "sp", _PRESSURE_UNITS)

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
        Geopotential (m^2/s^2) on the same pressure levels as ``data``. Its "units" attribute is
        not used. Its other dimensions must be dimensions of ``data``, the missing ones are
        broadcast. The ``vertical_dim`` coordinate is ignored: the levels are matched with the
        ones of ``data`` by position.
    zs : xarray.DataArray or float, optional
        Surface geopotential (m^2/s^2): a number or a DataArray without ``vertical_dim`` whose
        dimensions are dimensions of ``data``. Required when ``h_reference`` is "ground". Its
        "units" attribute is not used.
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
