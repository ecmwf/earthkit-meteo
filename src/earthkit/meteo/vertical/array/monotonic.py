# (C) Copyright 2021 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.

from __future__ import annotations

from earthkit.utils.array import array_namespace
from numpy.typing import ArrayLike


def _as_float(xp, x):
    """Return the array ``x`` with integer and bool values as float64.

    Interpolation does arithmetic on the coordinates and the targets (differences,
    absolute values, logarithms) and unsigned integer values wrap around in the
    differences. The generic array namespace also computes isclose(a, b) as
    abs(a - b) <= atol + rtol * abs(b), where the subtraction wraps around too, unlike
    numpy's version which promotes to float. The data is assigned into the output and
    set to nan where a target cannot be interpolated, which would truncate integer
    values or raise when assigning nan to them. Therefore integer and bool values are
    converted to float64 in the data, the coordinates and the targets alike (the same
    policy as the SLEVE interpolation); every other dtype (float, complex) is kept as
    it is.
    """
    x = xp.asarray(x)
    if bool(xp.isdtype(x.dtype, ("integral", "bool"))):
        x = xp.astype(x, xp.float64)
    return x


def _flip_to_descending(coord, xp):
    """Return True when the levels of ``coord`` have to be flipped to make them descend.

    ``coord`` already has the vertical axis in the first position. The direction is read
    from the first column (the first element along the trailing dimensions) that has at
    least two finite coordinate values, so NaN values at the ends of a column cannot hide
    the direction of the other columns. When no column has two finite values the end
    values of the first column are compared instead; this comparison is False when one of
    them is NaN, leaving the order untouched.

    Only the first column is looked at when it is usable, which is the usual case and
    costs a few operations on a single level column. Scanning the whole coordinate array
    is vectorised and happens when the first column cannot give the direction.
    """
    nlev = coord.shape[0]

    # the first column: a view, the whole 1D coord when coord is 1D
    column = coord[(slice(None),) + (0,) * (coord.ndim - 1)]
    finite = xp.isfinite(column)
    if int(xp.sum(finite, axis=0)) >= 2:
        i_first = int(xp.argmax(finite, axis=0))
        i_last = nlev - 1 - int(xp.argmax(xp.flip(finite, axis=0), axis=0))
        return bool(column[i_last] > column[i_first])

    if coord.ndim > 1:
        # the first column has less than two finite values: find the first usable one
        finite = xp.isfinite(coord)
        usable = xp.sum(finite, axis=0) >= 2
        if bool(xp.any(usable)):
            i_first = xp.expand_dims(xp.argmax(finite, axis=0), axis=0)
            i_last = xp.expand_dims(nlev - 1 - xp.argmax(xp.flip(finite, axis=0), axis=0), axis=0)
            ascending = xp.take_along_axis(coord, i_last, axis=0) > xp.take_along_axis(coord, i_first, axis=0)
            i_col = int(xp.argmax(xp.reshape(usable, (-1,)), axis=0))
            return bool(xp.reshape(ascending, (-1,))[i_col])

    # no column has at least two finite values
    first = (0,) * coord.ndim
    last = (-1,) + (0,) * (coord.ndim - 1)
    return bool(coord[first] < coord[last])


class AuxBottomLayer:
    def __init__(self, aux_data, aux_coord, data, coord, xp):
        aux_data = xp.atleast_1d(aux_data)
        aux_coord = xp.atleast_1d(aux_coord)

        if aux_coord.shape != coord.shape:
            aux_coord = xp.broadcast_to(aux_coord, coord.shape)
        if aux_coord.shape != data.shape:
            aux_coord = xp.broadcast_to(aux_coord, data.shape)
        if aux_data.shape != data.shape:
            aux_data = xp.broadcast_to(aux_data, data.shape)

        mask = aux_coord > coord
        self.coord = xp.where(mask, aux_coord, coord)
        self.data = xp.where(mask, aux_data, data)


class AuxTopLayer:
    def __init__(self, aux_data, aux_coord, data, coord, xp):
        aux_data = xp.atleast_1d(aux_data)
        aux_coord = xp.atleast_1d(aux_coord)

        if aux_coord.shape != coord.shape:
            aux_coord = xp.broadcast_to(aux_coord, coord.shape)
        if aux_coord.shape != data.shape:
            aux_coord = xp.broadcast_to(aux_coord, data.shape)
        if aux_data.shape != data.shape:
            aux_data = xp.broadcast_to(aux_data, data.shape)

        mask = aux_coord < coord
        self.coord = xp.where(mask, aux_coord, coord)
        self.data = xp.where(mask, aux_data, data)


class MonotonicInterpolator:
    def __call__(
        self,
        data: ArrayLike,
        coord: ArrayLike | list | tuple | float | int,
        target_coord: ArrayLike | list | tuple | float | int,
        interpolation: str = "linear",
        aux_min_level_data: ArrayLike | None = None,
        aux_min_level_coord: ArrayLike | None = None,
        aux_max_level_data: ArrayLike | None = None,
        aux_max_level_coord: ArrayLike | None = None,
        vertical_dim: int = 0,
    ):

        if interpolation not in ["linear", "log", "nearest"]:
            raise ValueError(
                f"Unknown interpolation method '{interpolation}'. Supported methods are 'linear', 'log' and 'nearest'."
            )

        xp = array_namespace(data, coord)
        target_coord = xp.atleast_1d(target_coord)
        coord = xp.atleast_1d(coord)

        # integer (e.g. unsigned) data, coordinates and targets would wrap around in
        # the differences used by _factor() and by the generic implementation of
        # isclose(), integer data would be truncated by the assignments into the
        # output and could not hold nan: they are all converted to float64
        data = _as_float(xp, data)
        coord = _as_float(xp, coord)
        target_coord = _as_float(xp, target_coord)
        if aux_min_level_coord is not None:
            aux_min_level_coord = _as_float(xp, aux_min_level_coord)
        if aux_max_level_coord is not None:
            aux_max_level_coord = _as_float(xp, aux_max_level_coord)

        # move the vertical axis to the first position for easier processing
        if vertical_dim != 0:
            if data.ndim > 1:
                data = xp.moveaxis(data, vertical_dim, 0)
            if coord.ndim > 1:
                coord = xp.moveaxis(coord, vertical_dim, 0)
            if target_coord.ndim > 1:
                target_coord = xp.moveaxis(target_coord, vertical_dim, 0)

        # Ensure levels are in descending order with respect to the values in the first
        # dimension of coord
        if _flip_to_descending(coord, xp):
            coord = xp.flip(coord, axis=0)
            data = xp.flip(data, axis=0)

        nlev = data.shape[0]
        if nlev < 2:
            raise ValueError("At least two levels are required for interpolation.")

        if data.shape[0] != coord.shape[0]:
            raise ValueError(
                "The first dimension of data and that of coord must match! "
                f"{data.shape=} {coord.shape=} {data.shape[0]} != "
                f"{coord.shape[0]}"
            )

        if coord.ndim >= 2 and coord.shape[0] == nlev and all(s == 1 for s in coord.shape[1:]):
            # coord varying only in the vertical, e.g. shape (nlev, 1, 1) -> (nlev,)
            coord = xp.reshape(coord, (nlev,))
        elif coord.ndim >= 2 and coord.shape != data.shape:
            # coord is not data-shaped but may broadcast against data (vertical axis is first
            # at this point, any missing axes are added right after the vertical one)
            if coord.ndim < data.ndim:
                coord = xp.reshape(
                    coord,
                    (nlev,) + (1,) * (data.ndim - coord.ndim) + tuple(coord.shape[1:]),
                )
            try:
                coord = xp.broadcast_to(coord, data.shape)
            except (ValueError, RuntimeError) as e:
                raise ValueError(
                    "When values and p have different shapes, p must be a scalar "
                    f"or a 1D array, or must be broadcastable to data. {data.shape=} {coord.shape=}"
                ) from e

        if target_coord.ndim >= 2 and all(s == 1 for s in target_coord.shape[1:]):
            # target varying only in the vertical, e.g. shape (ntarget, 1, 1) -> (ntarget,)
            target_coord = xp.reshape(target_coord, (target_coord.shape[0],))

        self.data_is_scalar = data[0].ndim == 0
        self.coord_is_scalar = coord[0].ndim == 0
        self.target_is_scalar = target_coord[0].ndim == 0

        same_shape = data.shape == coord.shape
        if same_shape:
            if self.data_is_scalar and not self.target_is_scalar:
                raise ValueError("If values and p have the same shape, they cannot both be scalars.")
            if not self.data_is_scalar and not self.target_is_scalar and data.shape[1:] != target_coord.shape[1:]:
                raise ValueError(
                    "When values and target_p have different shapes, target_p must be a scalar or a 1D array."
                )

        if not same_shape and coord.ndim != 1:
            raise ValueError(
                "When values and p have different shapes, p must be a scalar "
                f"or a 1D array. {data.shape=} {coord.shape=} {coord.ndim}"
            )

        # initialize the output array (the data is float after the conversion above)
        device = xp.device(data)
        res = xp.empty((len(target_coord),) + data.shape[1:], dtype=data.dtype, device=device)

        if same_shape:
            if self.data_is_scalar:
                data = xp.broadcast_to(data, (1, nlev)).T
                coord = xp.broadcast_to(coord, (1, nlev)).T
            else:
                assert not self.data_is_scalar
                assert not self.coord_is_scalar
        else:
            assert self.coord_is_scalar
            # print(f"scalar_info.target: {scalar_info.target}")
            # if scalar_info.target:
            #     return _to_level_1(
            #         data, coord, nlev, target_coord, interpolation,
            #         scalar_info, xp, res, aux_bottom, aux_top
            #     )
            # else:
            #     coord = xp.broadcast_to(coord, (nlev,) + data.shape[1:]).T

            has_aux = (aux_max_level_coord is not None and aux_max_level_data is not None) or (
                aux_min_level_coord is not None and aux_min_level_data is not None
            )

            # the aux layers are only handled when coord has the same shape as data
            if not self.target_is_scalar or (has_aux and data.ndim > 1):
                coord = xp.broadcast_to(
                    xp.reshape(coord, (nlev,) + (1,) * (data.ndim - 1)),
                    (nlev,) + data.shape[1:],
                )

        # assert data.shape == coord.shape, f"{data.shape=} != {coord.shape=}"

        # reevaluate shape after possible broadcasting
        same_shape = data.shape == coord.shape

        aux_bottom = None
        aux_top = None
        if aux_max_level_coord is not None and aux_max_level_data is not None:
            aux_bottom = AuxBottomLayer(aux_max_level_data, aux_max_level_coord, data[0], coord[0], xp)

        if aux_min_level_coord is not None and aux_min_level_data is not None:
            aux_top = AuxTopLayer(aux_min_level_data, aux_min_level_coord, data[-1], coord[-1], xp)

        self.xp = xp
        self.device = device
        self.data = data
        self.coord = coord
        self.target_coord = target_coord
        self.interpolation = interpolation
        self.aux_bottom = aux_bottom
        self.aux_top = aux_top
        self.nlev = nlev

        if same_shape or not self.target_is_scalar:
            self.compute(res)
        else:
            self.simple_compute(res)

        # move back the vertical axis to the original position
        if vertical_dim != 0 and res.ndim > 1:
            res = xp.moveaxis(res, 0, vertical_dim)

        return res

    # values and p have the same shape
    def compute(self, res):
        xp = self.xp

        # The coordinate levels must be ordered in descending order with respect to the
        # first dimension. So index 0 has the highest coordinate values, index -1 the lowest,
        # as if it were pressure levels in the atmosphere. The algorithm below agnostic to the
        # actual meaning of the coordinate in the real atmosphere. The terms "top" and "bottom"
        # are used with respect to this coordinate ordering in mind and not related to actual
        # vertical position in the atmosphere. Of course, if the  coordinate is pressure these
        # two definitions coincide.
        for target_idx, tc in enumerate(self.target_coord):
            # find the level below the target
            idx_bottom = (self.coord > tc).sum(0)
            idx_bottom = xp.atleast_1d(idx_bottom)

            # print(f"tc: {tc} i_top: {i_top}")
            # initialise the output array
            r = xp.empty(idx_bottom.shape, dtype=res.dtype, device=self.device)

            # mask when the target is below the lowest level
            mask_bottom = idx_bottom == 0

            # mask when the target is above the highest level
            mask_top = idx_bottom == self.nlev

            # mask when the target is in the coordinate range
            mask_mid = ~(mask_bottom | mask_top)

            if xp.any(mask_bottom):
                self._compute_bottom(mask_bottom, r, tc)

            if xp.any(mask_top):
                self._compute_top(mask_top, r, tc)

            if xp.any(mask_mid):
                self._compute_mid(idx_bottom, mask_mid, r, tc)

            if self.data_is_scalar:
                r = r[0]

            res[target_idx] = r

        return res

    def _compute_bottom(self, mask, r, tc):
        xp = self.xp
        if xp.any(mask):
            if self.aux_bottom is None:
                if self.interpolation == "nearest":
                    r[mask] = self.data[0][mask]
                else:
                    r[mask] = xp.nan
                    m = mask & (xp.isclose(self.coord[0], tc))
                    r[m] = self.data[0][m]
            else:
                r[mask] = xp.nan
                aux_mask = mask & (self.aux_bottom.coord > self.coord[0]) & (self.aux_bottom.coord >= tc)
                if xp.any(aux_mask):
                    d_top = self.data[0][aux_mask]
                    d_bottom = self.aux_bottom.data[aux_mask]
                    c_top = self.coord[0][aux_mask]
                    c_bottom = self.aux_bottom.coord[aux_mask]

                    if not self.target_is_scalar:
                        tc = tc[aux_mask]

                    factor = self._factor(c_top, c_bottom, tc, self.interpolation, xp)
                    r[aux_mask] = (1.0 - factor) * d_bottom + factor * d_top

    def _compute_top(self, mask, r, tc):
        xp = self.xp
        if xp.any(mask):
            if self.aux_top is None:
                if self.interpolation == "nearest":
                    r[mask] = self.data[-1][mask]
                else:
                    r[mask] = xp.nan
                    m = mask & (xp.isclose(self.coord[-1], tc))
                    r[m] = self.data[-1][m]
            else:
                # print("Using aux top layer")
                r[mask] = xp.nan
                # print("aux top coord:", self.aux_top.coord, "self.coord[-1]:", self.coord[-1])
                aux_mask = mask & (self.aux_top.coord < self.coord[-1]) & (self.aux_top.coord <= tc)
                if xp.any(aux_mask):
                    d_top = self.aux_top.data[aux_mask]
                    d_bottom = self.data[-1][aux_mask]
                    c_top = self.aux_top.coord[aux_mask]
                    c_bottom = self.coord[-1][aux_mask]
                    # print(
                    #     f"tc: {tc} c_top: {c_top} c_bottom: {c_bottom} "
                    #     f"d_top: {d_top} d_bottom: {d_bottom}"
                    # )

                    if not self.target_is_scalar:
                        tc = tc[aux_mask]

                    factor = self._factor(c_top, c_bottom, tc, self.interpolation, xp)
                    r[aux_mask] = (1.0 - factor) * d_bottom + factor * d_top

    def _compute_mid(self, idx_bottom, mask, r, tc):
        xp = self.xp
        i_lev = idx_bottom
        indices = xp.indices(i_lev.shape)
        masked_indices = tuple(dim[mask] for dim in indices)
        top = (idx_bottom[mask],) + masked_indices
        bottom = (idx_bottom[mask] - 1,) + masked_indices
        c_top = self.coord[top]
        c_bottom = self.coord[bottom]
        d_top = self.data[top]
        d_bottom = self.data[bottom]

        # print(f"tc: {tc} c_top: {c_top} c_bottom: {c_bottom} f_top: {f_top} f_bottom: {f_bottom}")

        if not self.target_is_scalar:
            tc = tc[mask]

        factor = self._factor(c_top, c_bottom, tc, self.interpolation, xp)
        r[mask] = (1.0 - factor) * d_bottom + factor * d_top

    # data and coord have a different shape, data is 1D and target is 1D
    # TODO: review if it is needed or can be covered by compute
    def simple_compute(self, res):
        xp = self.xp

        # The coordinate levels must be ordered in descending order with respect to the
        # first dimension. So index 0 has the highest coordinate values, index -1 the lowest,
        # as if it were pressure levels in the atmosphere. The algorithm below agnostic to the
        # actual meaning of the coordinate in the real atmosphere. The terms "top" and "bottom"
        # are used with respect to this coordinate ordering in mind and not related to actual
        # vertical position in the atmosphere. Of course, if the  coordinate is pressure these
        # two definitions coincide.

        # initialize the output array
        # res = xp.empty((len(target_coord),) + data.shape[1:], dtype=data.dtype)

        # print("src_coord", src_coord, compare)

        # p on a level is a number
        for target_idx, tc in enumerate(self.target_coord):
            # initialise the output array
            r = xp.empty(self.data.shape[1:], dtype=res.dtype, device=self.device)
            r = xp.atleast_1d(r)

            # find the level below the target
            idx_bottom = (self.coord > tc).sum(0)

            # print(f"tc: {tc} i_top: {i_top}", src_coord[0])
            if idx_bottom == 0:
                if self.interpolation == "nearest":
                    r = self.data[0]
                else:
                    if xp.isclose(self.coord[0], tc):
                        r = self.data[0]
                        # print(f"tc: {tc} r: {r}")
                    else:
                        r.fill(xp.nan)

            elif idx_bottom == self.nlev:
                if self.interpolation == "nearest":
                    r = self.data[-1]
                else:
                    if xp.isclose(self.coord[-1], tc):
                        r = self.data[-1]
                    else:
                        r.fill(xp.nan)
            else:
                top = idx_bottom
                bottom = idx_bottom - 1

                c_top = self.coord[top]
                c_bottom = self.coord[bottom]

                d_top = self.data[top]
                d_bottom = self.data[bottom]

                factor = self._factor(c_top, c_bottom, tc, self.interpolation, xp)
                r = (1.0 - factor) * d_bottom + factor * d_top

            res[target_idx] = r

        return res

    @staticmethod
    def _factor(c_top, c_bottom, tc, interpolation, xp):
        if interpolation == "linear":
            factor = (tc - c_bottom) / (c_top - c_bottom)
        elif interpolation == "log":
            factor = (xp.log(tc) - xp.log(c_bottom)) / (xp.log(c_top) - xp.log(c_bottom))
        elif interpolation == "nearest":
            dist_top = xp.abs(c_top - tc)
            dist_bottom = xp.abs(c_bottom - tc)
            factor = xp.where(dist_top < dist_bottom, 1.0, 0.0)
        return factor
