# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

"""Private helpers to wrap the array vertical functions with :func:`xarray_ufunc`.

The array functions work on one block of the data with the vertical axis last
(``vertical_dim=-1``). The helpers here prepare the xarray inputs, call the array function on
the blocks with :func:`earthkit.meteo.utils.decorators.xarray_ufunc` (so dask arrays stay
lazy) and restore the layout of the result:

- :func:`check_vertical_dim`, :func:`profile_arg`, :func:`single_level_args` and
  :func:`levels_arg` validate the inputs and build the :class:`Arg` objects passed to
  :func:`apply_vertical`. Inputs are matched with the data by dimension name, and their
  vertical values are matched by position, so their ``vertical_dim`` coordinate is dropped.
- :func:`apply_vertical` calls the array function. The blocks have the vertical axis last and
  the array function is always called with ``vertical_dim=-1``: no wrapper moves axes. The
  profiles (:func:`profile_arg`) and the surface fields (:func:`single_level_args`) are
  broadcast to the shape of the data block, so they may lack some of its horizontal
  dimensions. The output vertical dimension (a new
  dimension of any size) is computed under a temporary name (see :func:`temporary_dim`),
  renamed to the requested name, labelled with the given coordinate and transposed to the
  position of the vertical dimension of the data. The name, the attributes and the
  coordinates of the data that do not depend on the vertical dimension are kept.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Sequence

import numpy as np
import xarray as xr
from earthkit.utils.array import array_namespace

from earthkit.meteo.utils.decorators import xarray_ufunc

__all__ = [
    "Arg",
    "apply_vertical",
    "check_vertical_dim",
    "levels_arg",
    "profile_arg",
    "single_level_args",
    "temporary_dim",
]


@dataclass(frozen=True)
class Arg:
    """An input of an array function, called with the keyword ``name``.

    ``core_dim`` is the dimension of ``data`` that is the last axis of the block passed to the
    array function (e.g. the vertical dimension), None if it has no such dimension (surface fields).
    ``full`` tells that the block is broadcast to the whole shape of the first input (the data),
    whatever its dimensions: the profiles that are matched with the data level by level.
    """

    name: str
    data: xr.DataArray
    core_dim: str | None = None
    full: bool = False


def check_vertical_dim(data: xr.DataArray, vertical_dim: str) -> None:
    """Check that ``data`` is a DataArray with the dimension ``vertical_dim``."""
    if not isinstance(data, xr.DataArray):
        raise TypeError(f'"data" must be an xarray.DataArray. Found {type(data)}.')
    if vertical_dim not in data.dims:
        raise ValueError(f'Vertical dimension "{vertical_dim}" is not in the dimensions of "data": {data.dims}.')


def temporary_dim(template: xr.DataArray, base: str) -> str:
    """Return a dimension name derived from ``base`` that is not a dimension of ``template``.

    It names the output vertical dimension during the computation, so that it does not clash
    with the input dimension of the same size or the coordinates it carries.
    """
    name = f"_{base}_levels"
    while name in template.dims:
        name = f"_{name}"
    return name


def _bare(da: xr.DataArray, vertical_dim: str) -> xr.DataArray:
    """Drop the coordinates of ``da`` that are not dimension coordinates and its vertical one.

    What is left is matched exactly by label with the dimension coordinates of the data.
    """
    return da.drop_vars([c for c in da.coords if c not in da.dims or c == vertical_dim])


def _check_dims(name: str, da: xr.DataArray, template: xr.DataArray) -> None:
    if not isinstance(da, xr.DataArray):
        raise TypeError(f'"{name}" must be an xarray.DataArray. Found {type(da)}.')
    outside = [d for d in da.dims if d not in template.dims]
    if outside:
        raise ValueError(
            f'The dimensions of "{name}" must be dimensions of "data". '
            f'Found {da.dims} for "{name}" and {template.dims} for "data": {outside} not in "data".'
        )


def profile_arg(name: str, da: xr.DataArray, template: xr.DataArray, vertical_dim: str) -> Arg:
    """Build the :class:`Arg` of a profile input, e.g. the coordinate of the interpolation.

    ``da`` must have the dimension ``vertical_dim`` with the size of the one of ``template``.
    Its other dimensions must be dimensions of ``template``: the missing ones are broadcast.
    """
    _check_dims(name, da, template)
    if vertical_dim not in da.dims:
        raise ValueError(f'"{name}" must have the vertical dimension "{vertical_dim}". Found dimensions {da.dims}.')
    if da.sizes[vertical_dim] != template.sizes[vertical_dim]:
        raise ValueError(
            f'"{name}" has {da.sizes[vertical_dim]} value(s) along the vertical dimension "{vertical_dim}", '
            f'but "data" has {template.sizes[vertical_dim]} level(s).'
        )
    return Arg(name, _bare(da, vertical_dim), vertical_dim, full=True)


def single_level_args(template: xr.DataArray, vertical_dim: str, **values: Any) -> tuple[list[Arg], dict[str, Any]]:
    """Split single-level inputs into the :class:`Arg` objects and the fixed keyword arguments.

    ``values`` maps the keywords of the array function to None (not given), a number (passed
    unchanged) or a DataArray without ``vertical_dim`` whose dimensions are dimensions of
    ``template`` (broadcast over the data). Anything else raises a TypeError.
    """
    args = []
    fixed = {}
    for name, value in values.items():
        if value is None:
            continue
        if isinstance(value, xr.DataArray):
            _check_dims(name, value, template)
            if vertical_dim in value.dims:
                raise ValueError(f'"{name}" must not have the vertical dimension "{vertical_dim}".')
            args.append(Arg(name, _bare(value, vertical_dim), None))
        elif np.ndim(value) == 0 and not isinstance(value, (str, bytes)):
            fixed[name] = value
        else:
            raise TypeError(f'"{name}" must be a number or an xarray.DataArray. Found {type(value)}.')
    return args, fixed


def levels_arg(
    name: str,
    target: Any,
    template: xr.DataArray,
    vertical_dim: str,
    out_dim: str,
    *,
    nd: bool = True,
) -> tuple[Arg, np.ndarray]:
    """Build the :class:`Arg` of the target levels and the labels of the output levels.

    ``target`` is a scalar, a list or a 1D array of levels (the labels are the values) or a
    DataArray with the dimension ``vertical_dim`` holding the levels. The other dimensions of a
    DataArray must be dimensions of ``template`` (the levels vary over them) and are only
    accepted with ``nd=True``. Its ``vertical_dim`` coordinate (or else the index 0..n-1) gives
    the labels. A plain array with more than one dimension is rejected, since its dimensions
    cannot be matched with the data. The levels are the dimension ``out_dim`` of the argument.
    """
    if isinstance(target, xr.DataArray):
        _check_dims(name, target, template)
        if vertical_dim not in target.dims:
            raise ValueError(
                f'"{name}" must have the dimension "{vertical_dim}" holding the target levels. Found {target.dims}.'
            )
        if not nd and target.ndim != 1:
            raise ValueError(f'"{name}" must be 1D. Found dimensions {target.dims}.')
        if vertical_dim in target.coords:
            labels = np.asarray(target[vertical_dim].values)
        else:
            labels = np.arange(target.sizes[vertical_dim])
        da = _bare(target, vertical_dim).rename({vertical_dim: out_dim})
        return Arg(name, da, out_dim), labels

    values = np.asarray(target)
    if values.ndim > 1:
        raise ValueError(
            f'"{name}" must be a number, a list, a 1D array or an xarray.DataArray with the dimension '
            f'"{vertical_dim}". Found an array of shape {values.shape}: wrap it into a DataArray to give the '
            "dimensions of the target levels."
        )
    values = np.atleast_1d(values)
    return Arg(name, xr.DataArray(values, dims=[out_dim]), out_dim), values


def _expand(x, shape):
    """Return ``x`` as a view of ``shape`` adding the missing leading axes."""
    xp = array_namespace(x)
    extra = len(shape) - x.ndim
    if extra > 0:
        x = xp.reshape(x, (1,) * extra + tuple(x.shape))
    return xp.broadcast_to(x, tuple(shape))


def _run_block(*blocks, block_func, names, has_core, full, fixed):
    """Call the array function ``block_func`` on the blocks of the inputs.

    The first block is the reference: its axes (without the last one when it has a core
    dimension) are the ones of the loop dimensions. xarray inserts the missing dimensions of
    the other blocks only between existing ones: the others are added here and the blocks are
    broadcast to the loop shape. The profiles (``full``) are always broadcast to the shape of
    the first block, also when they are 1D, so that the array function sees them with the
    same shape as the data. Any other 1D block with a core dimension (e.g. the target levels)
    is passed as it is, since the array functions accept it.
    """
    ref = blocks[0]
    loop_shape = tuple(ref.shape[:-1]) if has_core[0] else tuple(ref.shape)

    kwargs = dict(fixed)
    for name, core, is_full, x in zip(names, has_core, full, blocks):
        if not core:
            x = _expand(x, loop_shape)
        elif is_full or x.ndim > 1:
            x = _expand(x, loop_shape + (x.shape[-1],))
        kwargs[name] = x

    return block_func(**kwargs, vertical_dim=-1)


def apply_vertical(
    block_func: Callable[..., Any],
    args: Sequence[Arg],
    *,
    vertical_dim: str,
    out_dim: str,
    out_size: int | None = None,
    out_labels: Any = None,
    out_name: str | None = None,
    dtype: Any = None,
    fixed: dict[str, Any] | None = None,
) -> xr.DataArray:
    """Apply the array function ``block_func`` to the blocks of ``args``.

    Parameters
    ----------
    block_func : callable
        Array function called with the blocks as keyword arguments (``Arg.name``), the entries
        of ``fixed`` and ``vertical_dim=-1``. The core dimension is the last axis of the blocks
        and the vertical axis of the result.
    args : sequence of Arg
        Inputs. The first is the data, which defines the name, the attributes, the coordinates
        and the dimension order of the result. The dimensions of all inputs must be dimensions
        of the data. A core dimension of the data (e.g. ``vertical_dim``) is dropped from the
        result and replaced by the output dimension ``out_dim``.
    vertical_dim : str
        Dimension of the data whose position the output dimension takes.
    out_dim : str
        Name of the output dimension of the computation, which must not be a dimension of the data
        (see :func:`temporary_dim`). The target levels :class:`Arg` shares it as its core dimension.
    out_size : int, optional
        Size of ``out_dim`` (needed by dask). Defaults to the size of the core dimension
        ``out_dim`` of the input that has it (the target levels).
    out_labels : array-like, optional
        Coordinate values of the output dimension.
    out_name : str, optional
        Final name of the output dimension. Defaults to ``vertical_dim``.
    dtype : numpy.dtype, optional
        Data type of the result, needed by dask. Defaults to the one of the data.
    fixed : dict, optional
        Other keyword arguments of ``block_func``.

    Returns
    -------
    xarray.DataArray
        The dimensions of the data with ``vertical_dim`` renamed to ``out_name`` and of size
        ``out_size``. A dask result is lazy.
    """
    template = args[0].data
    out_name = vertical_dim if out_name is None else out_name
    dtype = template.dtype if dtype is None else dtype
    if out_size is None:
        out_size = next(a.data.sizes[out_dim] for a in args if a.core_dim == out_dim)

    result = xarray_ufunc(
        _run_block,
        *[a.data for a in args],
        xarray_ufunc_kwargs={
            "xarray_apply_ufunc_kwargs": {
                "input_core_dims": [[a.core_dim] if a.core_dim else [] for a in args],
                "output_core_dims": [[out_dim]],
                "output_dtypes": [dtype],
                # dask needs a single chunk along the core dimensions
                "dask_gufunc_kwargs": {"allow_rechunk": True, "output_sizes": {out_dim: out_size}},
            }
        },
        block_func=block_func,
        names=tuple(a.name for a in args),
        has_core=tuple(a.core_dim is not None for a in args),
        full=tuple(a.full for a in args),
        fixed=dict(fixed or {}),
    )

    # coordinates that are not the ones of the data (e.g. the dimension coordinates of other inputs)
    result = result.drop_vars([c for c in result.coords if c not in template.coords])
    result = result.rename({out_dim: out_name})
    if out_labels is not None:
        result = result.assign_coords({out_name: np.asarray(out_labels)})

    order = [out_name if d == vertical_dim else d for d in template.dims]
    result = result.transpose(*order)
    result.name = template.name
    result.attrs = dict(template.attrs)
    return result
