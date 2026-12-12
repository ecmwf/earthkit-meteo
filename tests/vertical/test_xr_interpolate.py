# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

"""Tests of the xarray interpolate_hybrid_to_pressure_levels, interpolate_hybrid_to_height_levels
and interpolate_pressure_to_height_levels.

The cases of ``test_array_interpolate.py`` are reused, and the results are compared with the
ones of the array functions.
"""

import os
import sys
from importlib import import_module

import numpy as np
import pytest
from numpy.testing import assert_allclose

import earthkit.meteo.vertical.array as varray
from earthkit.meteo.utils.testing import NO_XARRAY

pytestmark = pytest.mark.skipif(NO_XARRAY, reason="xarray is not installed")

if not NO_XARRAY:
    import xarray as xr

    import earthkit.meteo.vertical.xarray as vxr

sys.path.insert(0, os.path.dirname(__file__))
DATA_HYBRID_H = import_module("_hybrid_height_data")
DATA_PL = import_module("_pl_data")
ARRAY_TESTS = import_module("test_array_interpolate")

A_IFS, B_IFS = varray.hybrid_level_parameters(137, model="ifs")

NLEV = 137
CELLS = [10, 20]


def _cases(func):
    """Return the ``(_kwargs, expected_values)`` parameters of the array test ``func``."""
    for mark in func.pytestmark:
        if mark.name == "parametrize" and mark.args[0] == "_kwargs,expected_values":
            return mark.args[1]
    raise AssertionError(f"no cases found in {func}")


def _levels(part):
    return np.arange(1, NLEV + 1)[part if part is not None else slice(None)]


def _profile(values, levels, dims, name=None, attrs=None):
    """DataArray from ``values`` with the dimensions ``("z", "cell")``, transposed to ``dims``."""
    da = xr.DataArray(
        np.asarray(values),
        dims=("z", "cell"),
        coords={"z": levels, "cell": CELLS, "lat": ("cell", [45.0, 46.0])},
        name=name,
        attrs=attrs or {},
    )
    return da.transpose(*dims)


def _surface(values, name=None):
    return xr.DataArray(
        np.asarray(values), dims=("cell",), coords={"cell": CELLS, "lat": ("cell", [45.0, 46.0])}, name=name
    )


def _aux(kwargs):
    """Aux lists as DataArrays over the cells, numbers unchanged (for xarray); arrays (for array code)."""
    xr_kwargs = {}
    np_kwargs = {}
    for k, v in kwargs.items():
        if k.startswith("aux_") and isinstance(v, list):
            xr_kwargs[k] = _surface(v)
            np_kwargs[k] = np.asarray(v)
        else:
            xr_kwargs[k] = v
            np_kwargs[k] = v
    return xr_kwargs, np_kwargs


def _check_layout(res, ref_dims, targets, template):
    """Check the A1 output layout against the input ``template``."""
    assert res.dims == ref_dims
    assert res.sizes["z"] == len(targets)
    assert_allclose(res["z"].values, targets)
    assert res.name == template.name
    assert res.attrs == template.attrs
    # the non-vertical coordinates are kept
    assert_allclose(res["lat"].values, template["lat"].values)
    assert list(res["cell"].values) == CELLS


def _compare(res, expected, ref, *, rtol=1e-6, atol=1e-8):
    """Compare a result with ``(z, cell)`` dims with the expected values and the array result."""
    res = res.transpose("z", "cell").values
    ref = np.asarray(ref)
    assert res.shape == ref.shape
    assert_allclose(res, ref, rtol=1e-12, atol=1e-12, equal_nan=True)
    assert_allclose(res, np.reshape(expected, res.shape), rtol=rtol, atol=atol, equal_nan=True)


LAYOUTS = [("z", "cell"), ("cell", "z")]


# ---------------------------------------------------------------------------
# cases of test_array_interpolate.py
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("dims", LAYOUTS)
@pytest.mark.parametrize("part", [None, slice(-50, None)])
@pytest.mark.parametrize(
    "_kwargs,expected_values", _cases(ARRAY_TESTS.test_array_interpolate_hybrid_to_pressure_levels)
)
def test_xr_interpolate_hybrid_to_pressure_levels(_kwargs, expected_values, part, dims):
    levels = _levels(part)
    t_np = np.asarray(DATA_HYBRID_H.t)[part if part is not None else slice(None)]
    t = _profile(t_np, levels, dims, name="t", attrs={"units": "K"})
    sp = _surface(DATA_HYBRID_H.p_surf)

    kwargs = dict(_kwargs)
    target_p = kwargs.pop("target_p")
    xr_aux, np_aux = _aux(kwargs)

    res = vxr.interpolate_hybrid_to_pressure_levels(t, target_p, sp, A_IFS.tolist(), B_IFS.tolist(), **xr_aux)
    ref = varray.interpolate_hybrid_to_pressure_levels(t_np, target_p, sp.values, A_IFS, B_IFS, **np_aux)

    _check_layout(res, dims, target_p, t)
    _compare(res, expected_values, ref)


@pytest.mark.parametrize("dims", LAYOUTS)
@pytest.mark.parametrize("part", [None, slice(-50, None)])
@pytest.mark.parametrize("_kwargs,expected_values", _cases(ARRAY_TESTS.test_array_interpolate_hybrid_to_height_levels))
def test_xr_interpolate_hybrid_to_height_levels(_kwargs, expected_values, part, dims):
    levels = _levels(part)
    sel = part if part is not None else slice(None)
    t_np = np.asarray(DATA_HYBRID_H.t)[sel]
    q_np = np.asarray(DATA_HYBRID_H.q)[sel]
    t = _profile(t_np, levels, dims, name="t", attrs={"units": "K"})
    q = _profile(q_np, levels, dims, name="q")
    sp = _surface(DATA_HYBRID_H.p_surf)
    zs = _surface(DATA_HYBRID_H.z_surf)

    kwargs = dict(_kwargs)
    target_h = kwargs.pop("target_h")
    xr_aux, np_aux = _aux(kwargs)

    # the data is the temperature
    res = vxr.interpolate_hybrid_to_height_levels(t, target_h, t, q, zs, sp, A_IFS, B_IFS, **xr_aux)
    ref = varray.interpolate_hybrid_to_height_levels(
        t_np, target_h, t_np, q_np, zs.values, sp.values, A_IFS, B_IFS, **np_aux
    )

    _check_layout(res, dims, target_h, t)
    _compare(res, expected_values, ref)


@pytest.mark.parametrize("dims", LAYOUTS)
@pytest.mark.parametrize(
    "_kwargs,expected_values", _cases(ARRAY_TESTS.test_array_interpolate_pressure_to_height_levels)
)
def test_xr_interpolate_pressure_to_height_levels(_kwargs, expected_values, dims):
    levels = np.asarray(DATA_PL.p) / 100.0
    t_np = np.asarray(DATA_PL.t)
    z_np = np.asarray(DATA_PL.z)
    t = _profile(t_np, levels, dims, name="t", attrs={"units": "K"})
    z = _profile(z_np, levels, dims, name="z")
    zs = _surface(DATA_PL.z_surf)

    kwargs = dict(_kwargs)
    target_h = kwargs.pop("target_h")
    xr_aux, np_aux = _aux(kwargs)

    res = vxr.interpolate_pressure_to_height_levels(t, target_h, z, zs, **xr_aux)
    ref = varray.interpolate_pressure_to_height_levels(t_np, target_h, z_np, zs.values, **np_aux)

    _check_layout(res, dims, target_h, t)
    _compare(res, expected_values, ref)


def test_xr_exported():
    for name in (
        "interpolate_hybrid_to_pressure_levels",
        "interpolate_hybrid_to_height_levels",
        "interpolate_pressure_to_height_levels",
    ):
        assert callable(getattr(vxr, name))


# ---------------------------------------------------------------------------
# 3D data: two horizontal dimensions, vertical dimension position, aux and targets as DataArrays
# ---------------------------------------------------------------------------

NY, NX = 2, 3
_SCALE = 1.0 + 0.01 * np.arange(NX)


def _hybrid_3d(name_z="z"):
    """Hybrid data on the dims (z, y, x) and the matching numpy arrays."""
    t = np.asarray(DATA_HYBRID_H.t)[:, :, None] * _SCALE
    q = np.asarray(DATA_HYBRID_H.q)[:, :, None] * _SCALE
    sp = np.asarray(DATA_HYBRID_H.p_surf)[:, None] * _SCALE
    zs = np.asarray(DATA_HYBRID_H.z_surf)[:, None] * _SCALE
    coords = {name_z: np.arange(1, NLEV + 1), "y": [0, 1], "x": [5, 6, 7]}
    hcoords = {"y": [0, 1], "x": [5, 6, 7]}
    arrays = {"t": t, "q": q, "sp": sp, "zs": zs}
    das = {
        "t": xr.DataArray(t, dims=(name_z, "y", "x"), coords=coords, name="t", attrs={"units": "K"}),
        "q": xr.DataArray(q, dims=(name_z, "y", "x"), coords=coords, name="q"),
        "sp": xr.DataArray(sp, dims=("y", "x"), coords=hcoords),
        "zs": xr.DataArray(zs, dims=("y", "x"), coords=hcoords),
    }
    return das, arrays


def _pl_3d(name_z="z"):
    t = np.asarray(DATA_PL.t)[:, :, None] * _SCALE
    z = np.asarray(DATA_PL.z)[:, :, None] * _SCALE
    zs = np.asarray(DATA_PL.z_surf)[:, None] * _SCALE
    coords = {name_z: np.asarray(DATA_PL.p) / 100.0, "y": [0, 1], "x": [5, 6, 7]}
    das = {
        "t": xr.DataArray(t, dims=(name_z, "y", "x"), coords=coords, name="t"),
        "z": xr.DataArray(z, dims=(name_z, "y", "x"), coords=coords),
        "zs": xr.DataArray(zs, dims=("y", "x"), coords={"y": [0, 1], "x": [5, 6, 7]}),
    }
    return das, {"t": t, "z": z, "zs": zs}


def _move_vertical(da, pos, vdim="z"):
    dims = [d for d in da.dims if d != vdim]
    dims.insert(pos, vdim)
    return da.transpose(*dims)


def _check_3d(res, ref, pos, targets, vdim="z"):
    """``res`` has the vertical dim at ``pos`` and equals ``ref`` (dims (vdim, y, x))."""
    dims = ["y", "x"]
    dims.insert(pos, vdim)
    assert res.dims == tuple(dims)
    assert_allclose(res[vdim].values, targets)
    out = res.transpose(vdim, "y", "x").values
    assert out.shape == ref.shape
    assert_allclose(out, ref, rtol=1e-12, atol=1e-12, equal_nan=True)


@pytest.mark.parametrize("pos", [0, 1, 2])
@pytest.mark.parametrize("vdim", ["z", "level"])
@pytest.mark.parametrize("interpolation", ["linear", "log", "nearest"])
def test_xr_hybrid_to_pressure_3d(pos, vdim, interpolation):
    das, arrays = _hybrid_3d(vdim)
    targets = [85000.0, 50000.0, 95100.0]
    aux_p = np.full((NY, NX), 95200.0)
    aux_d = arrays["t"][-1] + 1.0

    ref = varray.interpolate_hybrid_to_pressure_levels(
        arrays["t"],
        targets,
        arrays["sp"],
        A_IFS,
        B_IFS,
        aux_bottom_data=aux_d,
        aux_bottom_p=aux_p,
        interpolation=interpolation,
    )
    t = _move_vertical(das["t"], pos, vdim)
    res = vxr.interpolate_hybrid_to_pressure_levels(
        t,
        targets,
        das["sp"],
        A_IFS,
        B_IFS,
        aux_bottom_data=xr.DataArray(aux_d, dims=("y", "x")),
        aux_bottom_p=aux_p[0, 0].item(),  # a number
        interpolation=interpolation,
        vertical_dim=vdim,
    )
    # the aux pressure is the same everywhere
    _check_3d(res, ref, pos, targets, vdim)
    assert res.name == "t"
    assert res.attrs == {"units": "K"}
    assert_allclose(res["x"].values, [5, 6, 7])


@pytest.mark.parametrize("pos", [0, 1, 2])
@pytest.mark.parametrize(
    "h_type, h_reference, interpolation",
    [("geometric", "sea", "linear"), ("geopotential", "sea", "linear"), ("geometric", "ground", "nearest")],
)
def test_xr_hybrid_to_height_3d(pos, h_type, h_reference, interpolation):
    das, arrays = _hybrid_3d()
    targets = [1000.0, 5000.0, 5.0]
    kwargs = dict(h_type=h_type, h_reference=h_reference, interpolation=interpolation)

    ref = varray.interpolate_hybrid_to_height_levels(
        arrays["t"],
        targets,
        arrays["t"],
        arrays["q"],
        arrays["zs"],
        arrays["sp"],
        A_IFS,
        B_IFS,
        aux_bottom_h=0.0,
        aux_bottom_data=300.0,
        **kwargs,
    )
    # the data, t and q have the vertical dimension at different positions
    res = vxr.interpolate_hybrid_to_height_levels(
        _move_vertical(das["t"], pos),
        targets,
        _move_vertical(das["t"], 0),
        _move_vertical(das["q"], 2),
        das["zs"],
        das["sp"],
        A_IFS,
        B_IFS,
        aux_bottom_h=0.0,
        aux_bottom_data=300.0,
        **kwargs,
    )
    _check_3d(res, ref, pos, targets)


@pytest.mark.parametrize("pos", [0, 1, 2])
def test_xr_hybrid_to_height_3d_geopotential_ground_without_zs(pos):
    das, arrays = _hybrid_3d()
    targets = [1000.0, 5000.0]
    ref = varray.interpolate_hybrid_to_height_levels(
        arrays["t"],
        targets,
        arrays["t"],
        arrays["q"],
        arrays["zs"],
        arrays["sp"],
        A_IFS,
        B_IFS,
        h_type="geopotential",
        h_reference="ground",
    )
    res = vxr.interpolate_hybrid_to_height_levels(
        _move_vertical(das["t"], pos),
        targets,
        _move_vertical(das["t"], pos),
        _move_vertical(das["q"], pos),
        None,
        das["sp"],
        A_IFS,
        B_IFS,
        h_type="geopotential",
        h_reference="ground",
    )
    _check_3d(res, ref, pos, targets)


@pytest.mark.parametrize("pos", [0, 1, 2])
@pytest.mark.parametrize("h_type, h_reference", [("geometric", "ground"), ("geopotential", "sea")])
def test_xr_pressure_to_height_3d(pos, h_type, h_reference):
    das, arrays = _pl_3d()
    targets = [1000.0, 5000.0, 2.0]
    kwargs = dict(h_type=h_type, h_reference=h_reference)
    aux_d = arrays["t"][-1] + 2.0

    ref = varray.interpolate_pressure_to_height_levels(
        arrays["t"],
        targets,
        arrays["z"],
        arrays["zs"],
        aux_bottom_h=0.0,
        aux_bottom_data=aux_d,
        **kwargs,
    )
    res = vxr.interpolate_pressure_to_height_levels(
        _move_vertical(das["t"], pos),
        targets,
        _move_vertical(das["z"], pos),
        das["zs"],
        aux_bottom_h=xr.DataArray(np.zeros((NY, NX)), dims=("y", "x")),
        aux_bottom_data=xr.DataArray(aux_d, dims=("y", "x")),
        **kwargs,
    )
    _check_3d(res, ref, pos, targets)


def test_xr_pressure_to_height_ground_scalar_zs_and_1d_data():
    # scalar surface geopotential, profile on a single column
    t = np.asarray(DATA_PL.t)[:, 0]
    z = np.asarray(DATA_PL.z)[:, 0]
    zs = float(np.asarray(DATA_PL.z_surf)[0])
    ref = varray.interpolate_pressure_to_height_levels(t, [1000.0, 5000.0], z, zs)
    res = vxr.interpolate_pressure_to_height_levels(
        xr.DataArray(t, dims=("z",)), [1000.0, 5000.0], xr.DataArray(z, dims=("z",)), zs
    )
    assert res.dims == ("z",)
    assert_allclose(res.values, ref, equal_nan=True)
    assert_allclose(res["z"].values, [1000.0, 5000.0])


def test_xr_hybrid_to_pressure_scalar_target_and_sp_number():
    t = np.asarray(DATA_HYBRID_H.t)[:, 0]
    sp = float(np.asarray(DATA_HYBRID_H.p_surf)[0])
    ref = varray.interpolate_hybrid_to_pressure_levels(t, 85000.0, sp, A_IFS, B_IFS)
    res = vxr.interpolate_hybrid_to_pressure_levels(xr.DataArray(t, dims=("z",)), 85000.0, sp, A_IFS, B_IFS)
    assert res.dims == ("z",)
    assert res.sizes["z"] == 1
    assert_allclose(res.values, np.reshape(ref, (1,)))
    assert_allclose(res["z"].values, [85000.0])


def test_xr_hybrid_to_height_sp_zs_numbers_on_nd_data():
    das, arrays = _hybrid_3d()
    sp, zs = 100000.0, 50.0
    # the array code needs surface fields with the shape of the horizontal dimensions
    shape = arrays["sp"].shape
    ref = varray.interpolate_hybrid_to_height_levels(
        arrays["t"], [1000.0, 5000.0], arrays["t"], arrays["q"], np.full(shape, zs), np.full(shape, sp), A_IFS, B_IFS
    )
    res = vxr.interpolate_hybrid_to_height_levels(das["t"], [1000.0, 5000.0], das["t"], das["q"], zs, sp, A_IFS, B_IFS)
    _check_3d(res, ref, 0, [1000.0, 5000.0])


def test_xr_hybrid_to_pressure_target_dataarray():
    """Targets that vary over the horizontal dimensions."""
    das, arrays = _hybrid_3d()
    tp = np.stack([np.stack([[85000.0 + 100.0 * (i + j) for j in range(NX)] for i in range(NY)])] * 2)
    tp[1] = 60000.0
    target = xr.DataArray(
        tp, dims=("z", "y", "x"), coords={"z": [850, 600], "y": [0, 1], "x": [5, 6, 7]}, name="target"
    )

    ref = varray.interpolate_hybrid_to_pressure_levels(arrays["t"], tp, arrays["sp"], A_IFS, B_IFS)
    res = vxr.interpolate_hybrid_to_pressure_levels(das["t"], target, das["sp"], A_IFS, B_IFS)
    assert res.dims == ("z", "y", "x")
    # the coordinate of the target labels the output levels
    assert list(res["z"].values) == [850, 600]
    assert_allclose(res.values, ref, rtol=1e-12, equal_nan=True)

    # vertical dim of the data not first
    res = vxr.interpolate_hybrid_to_pressure_levels(_move_vertical(das["t"], 2), target, das["sp"], A_IFS, B_IFS)
    assert res.dims == ("y", "x", "z")
    assert_allclose(res.transpose("z", "y", "x").values, ref, rtol=1e-12, equal_nan=True)


def test_xr_hybrid_to_height_target_dataarray_without_coord():
    das, arrays = _hybrid_3d()
    th = np.full((2, NY, NX), 1000.0)
    th[1] = 3000.0
    target = xr.DataArray(th, dims=("z", "y", "x"))
    ref = varray.interpolate_hybrid_to_height_levels(
        arrays["t"], th, arrays["t"], arrays["q"], arrays["zs"], arrays["sp"], A_IFS, B_IFS
    )
    res = vxr.interpolate_hybrid_to_height_levels(
        das["t"], target, das["t"], das["q"], das["zs"], das["sp"], A_IFS, B_IFS
    )
    assert list(res["z"].values) == [0, 1]
    assert_allclose(res.values, ref, rtol=1e-12, equal_nan=True)


def test_xr_pressure_to_height_target_dataarray():
    das, arrays = _pl_3d()
    th = np.full((2, NY, NX), 1000.0)
    th[1] = 3000.0
    target = xr.DataArray(th, dims=("z", "y", "x"), coords={"z": [1, 3]})
    ref = varray.interpolate_pressure_to_height_levels(arrays["t"], th, arrays["z"], arrays["zs"])
    res = vxr.interpolate_pressure_to_height_levels(das["t"], target, das["z"], das["zs"])
    assert list(res["z"].values) == [1, 3]
    assert_allclose(res.values, ref, rtol=1e-12, equal_nan=True)


def test_xr_nd_numpy_target_rejected():
    das, _ = _hybrid_3d()
    with pytest.raises(ValueError, match="wrap it into a DataArray"):
        vxr.interpolate_hybrid_to_pressure_levels(das["t"], np.ones((2, NY, NX)), das["sp"], A_IFS, B_IFS)


def test_xr_ab_as_dataarray():
    das, arrays = _hybrid_3d()
    A = xr.DataArray(A_IFS, dims=("half_level",))
    B = xr.DataArray(B_IFS, dims=("half_level",))
    ref = varray.interpolate_hybrid_to_pressure_levels(arrays["t"], [85000.0], arrays["sp"], A_IFS, B_IFS)
    res = vxr.interpolate_hybrid_to_pressure_levels(das["t"], [85000.0], das["sp"], A, B)
    assert_allclose(res.values, ref, rtol=1e-12, equal_nan=True)


# ---------------------------------------------------------------------------
# partners without the horizontal dimensions (1D profiles), eager and dask
# ---------------------------------------------------------------------------


def _maybe_chunk(da, chunked, **chunks):
    if not chunked:
        return da
    pytest.importorskip("dask.array")
    return da.chunk({d: c for d, c in chunks.items() if d in da.dims})


def _same(res, expected, chunked):
    assert res.dims == expected.dims
    assert chunked == (res.chunks is not None)
    xr.testing.assert_allclose(res.compute(), expected)


@pytest.mark.parametrize("chunked", [False, True], ids=["eager", "dask"])
@pytest.mark.parametrize("dims", [("x", "z"), ("z", "x"), ("y", "x", "z")])
@pytest.mark.parametrize("zs_kind", ["number", "zero", "dataarray"])
def test_xr_pressure_to_height_1d_z_equals_broadcast(dims, zs_kind, chunked):
    das, _ = _pl_3d()
    horizontal = [d for d in dims if d != "z"]
    t = das["t"].isel(y=0, drop=True).transpose(*dims) if len(dims) == 2 else das["t"].transpose(*dims)
    z1 = das["z"].isel(y=0, x=0, drop=True)
    assert z1.dims == ("z",)
    zs_da = das["zs"].isel(y=0, drop=True) if len(dims) == 2 else das["zs"]
    zs = {"number": 100.0, "zero": 0, "dataarray": zs_da}[zs_kind]

    expected = vxr.interpolate_pressure_to_height_levels(
        t, [1000.0, 5000.0], z1.broadcast_like(t), zs, aux_bottom_h=0.0, aux_bottom_data=1.0
    )
    res = vxr.interpolate_pressure_to_height_levels(
        _maybe_chunk(t, chunked, x=1, y=1),
        [1000.0, 5000.0],
        _maybe_chunk(z1, chunked),
        _maybe_chunk(zs, chunked, x=1, y=1) if isinstance(zs, xr.DataArray) else zs,
        aux_bottom_h=0.0,
        aux_bottom_data=1.0,
    )
    _same(res, expected, chunked)

    # the result is the one of the array function
    zs_ref = zs.transpose(*horizontal).values if isinstance(zs, xr.DataArray) else zs
    ref = varray.interpolate_pressure_to_height_levels(
        t.values,
        [1000.0, 5000.0],
        z1.broadcast_like(t).transpose(*dims).values,
        zs_ref,
        aux_bottom_h=0.0,
        aux_bottom_data=1.0,
        vertical_dim=t.dims.index("z"),
    )
    assert_allclose(res.compute().values, ref, rtol=1e-12, equal_nan=True)


@pytest.mark.parametrize("chunked", [False, True], ids=["eager", "dask"])
@pytest.mark.parametrize("pos", [0, 2])
@pytest.mark.parametrize("partners", ["t", "q", "t_q"])
def test_xr_hybrid_to_height_1d_t_q_equal_broadcast(partners, pos, chunked):
    das, _ = _hybrid_3d()
    data = _move_vertical(das["t"], pos)
    t, q = das["t"], das["q"]
    t1, q1 = (x.isel(y=0, x=0, drop=True) for x in (t, q))
    assert t1.dims == ("z",)
    one = partners.split("_")
    t_in = t1 if "t" in one else t
    q_in = q1 if "q" in one else q
    kwargs = dict(aux_bottom_h=0.0, aux_bottom_data=300.0)
    targets = [1000.0, 5000.0, 5.0]

    expected = vxr.interpolate_hybrid_to_height_levels(
        data,
        targets,
        t_in.broadcast_like(t),
        q_in.broadcast_like(q),
        das["zs"],
        das["sp"],
        A_IFS,
        B_IFS,
        **kwargs,
    )
    res = vxr.interpolate_hybrid_to_height_levels(
        _maybe_chunk(data, chunked, y=1, x=1),
        targets,
        _maybe_chunk(t_in, chunked, y=1),
        _maybe_chunk(q_in, chunked, x=1),
        _maybe_chunk(das["zs"], chunked, y=1),
        _maybe_chunk(das["sp"], chunked, x=1),
        A_IFS,
        B_IFS,
        **kwargs,
    )
    _same(res, expected, chunked)


@pytest.mark.parametrize("chunked", [False, True], ids=["eager", "dask"])
def test_xr_hybrid_to_height_1d_data_t_q_with_numbers(chunked):
    """The profiles of a single column with surface fields as numbers."""
    t = np.asarray(DATA_HYBRID_H.t)[:, 0]
    q = np.asarray(DATA_HYBRID_H.q)[:, 0]
    sp = float(np.asarray(DATA_HYBRID_H.p_surf)[0])
    zs = float(np.asarray(DATA_HYBRID_H.z_surf)[0])
    ref = varray.interpolate_hybrid_to_height_levels(t, [1000.0, 5000.0], t, q, zs, sp, A_IFS, B_IFS)
    res = vxr.interpolate_hybrid_to_height_levels(
        _maybe_chunk(xr.DataArray(t, dims=("z",)), chunked),
        [1000.0, 5000.0],
        _maybe_chunk(xr.DataArray(t, dims=("z",)), chunked),
        _maybe_chunk(xr.DataArray(q, dims=("z",)), chunked),
        zs,
        sp,
        A_IFS,
        B_IFS,
    )
    assert_allclose(res.compute().values, ref, rtol=1e-12, equal_nan=True)


@pytest.mark.parametrize("chunked", [False, True], ids=["eager", "dask"])
def test_xr_hybrid_to_pressure_1d_sp_broadcast(chunked):
    """The surface pressure on one of the horizontal dimensions only."""
    das, arrays = _hybrid_3d()
    sp_x = das["sp"].isel(y=0, drop=True)
    expected = vxr.interpolate_hybrid_to_pressure_levels(
        das["t"], [85000.0], sp_x.broadcast_like(das["sp"]), A_IFS, B_IFS
    )
    res = vxr.interpolate_hybrid_to_pressure_levels(
        _maybe_chunk(das["t"], chunked, y=1), [85000.0], _maybe_chunk(sp_x, chunked), A_IFS, B_IFS
    )
    _same(res, expected, chunked)


# ---------------------------------------------------------------------------
# dask
# ---------------------------------------------------------------------------


def _chunk(das, **chunks):
    return {k: v.chunk({d: c for d, c in chunks.items() if d in v.dims}) if v.ndim else v for k, v in das.items()}


@pytest.mark.parametrize("chunks", [{"y": 1}, {"y": 1, "x": 2}, {"z": 40, "x": 1}])
def test_xr_hybrid_to_pressure_dask(chunks):
    da = pytest.importorskip("dask.array")
    das, _ = _hybrid_3d()

    def run(d):
        return vxr.interpolate_hybrid_to_pressure_levels(
            d["t"],
            [85000.0, 50000.0, 95100.0],
            d["sp"],
            A_IFS,
            B_IFS,
            aux_bottom_data=d["t"].isel(z=-1, drop=True) + 1.0,
            aux_bottom_p=95200.0,
        )

    expected = run(das)
    res = run(_chunk(das, **chunks))
    assert isinstance(res.data, da.Array)
    assert res.chunks is not None
    assert res.dims == expected.dims
    xr.testing.assert_allclose(res.compute(), expected)
    assert_allclose(res.compute().values, expected.values, rtol=1e-12, equal_nan=True)


@pytest.mark.parametrize("chunks", [{"y": 1}, {"z": 40, "x": 1}])
def test_xr_hybrid_to_height_dask(chunks):
    da = pytest.importorskip("dask.array")
    das, _ = _hybrid_3d()
    targets = [1000.0, 5000.0, 5.0]

    def run(d, pos):
        return vxr.interpolate_hybrid_to_height_levels(
            _move_vertical(d["t"], pos),
            targets,
            _move_vertical(d["t"], pos),
            _move_vertical(d["q"], pos),
            d["zs"],
            d["sp"],
            A_IFS,
            B_IFS,
            aux_bottom_h=0.0,
            aux_bottom_data=300.0,
        )

    for pos in (0, 2):
        expected = run(das, pos)
        res = run(_chunk(das, **chunks), pos)
        assert isinstance(res.data, da.Array)
        assert res.dims == expected.dims
        xr.testing.assert_allclose(res.compute(), expected)


@pytest.mark.parametrize("chunks", [{"y": 1}, {"z": 3, "x": 2}])
def test_xr_pressure_to_height_dask(chunks):
    da = pytest.importorskip("dask.array")
    das, _ = _pl_3d()
    target = xr.DataArray(np.full((2, NY, NX), 1500.0), dims=("z", "y", "x"), coords={"z": [1, 2]})

    def run(d, tgt):
        return vxr.interpolate_pressure_to_height_levels(
            d["t"], tgt, d["z"], d["zs"], aux_bottom_h=0.0, aux_bottom_data=1.0
        )

    expected = run(das, target)
    res = run(_chunk(das, **chunks), target.chunk({"y": 1}))
    assert isinstance(res.data, da.Array)
    assert res.dims == expected.dims
    xr.testing.assert_allclose(res.compute(), expected)

    # list target
    expected = run(das, [1000.0, 5000.0])
    res = run(_chunk(das, **chunks), [1000.0, 5000.0])
    assert isinstance(res.data, da.Array)
    xr.testing.assert_allclose(res.compute(), expected)


def test_xr_dask_is_lazy():
    """No block is computed before ``compute``: only the arguments are checked eagerly."""
    pytest.importorskip("dask.array")
    das, _ = _hybrid_3d()
    das = _chunk(das, y=1)
    res = vxr.interpolate_hybrid_to_pressure_levels(das["t"], [85000.0], das["sp"], A_IFS, B_IFS)
    # the graph is not computed
    assert hasattr(res.data, "dask")
    # the errors of the array code are raised eagerly
    with pytest.raises(ValueError):
        vxr.interpolate_hybrid_to_pressure_levels(das["t"], [85000.0], das["sp"], A_IFS, B_IFS, interpolation="cubic")


# ---------------------------------------------------------------------------
# errors
# ---------------------------------------------------------------------------


def _hybrid_args():
    das, _ = _hybrid_3d()
    return das


@pytest.mark.parametrize("missing", ["A", "B"])
def test_xr_hybrid_to_pressure_missing_ab(missing):
    das = _hybrid_args()
    ab = {"A": A_IFS, "B": B_IFS}
    ab[missing] = None
    with pytest.raises(ValueError, match='"A" and "B" must be provided'):
        vxr.interpolate_hybrid_to_pressure_levels(das["t"], [85000.0], das["sp"], ab["A"], ab["B"])


@pytest.mark.parametrize("missing", ["A", "B"])
def test_xr_hybrid_to_height_missing_ab(missing):
    das = _hybrid_args()
    ab = {"A": A_IFS, "B": B_IFS}
    ab[missing] = None
    with pytest.raises(ValueError, match='"A" and "B" must be provided'):
        vxr.interpolate_hybrid_to_height_levels(
            das["t"], [1000.0], das["t"], das["q"], das["zs"], das["sp"], ab["A"], ab["B"]
        )


def test_xr_hybrid_ab_must_be_given():
    das = _hybrid_args()
    # A and B are positional arguments without default
    with pytest.raises(TypeError):
        vxr.interpolate_hybrid_to_pressure_levels(das["t"], [85000.0], das["sp"])


@pytest.mark.parametrize(
    "A, B, msg",
    [
        (A_IFS[:-1], B_IFS, "same length"),
        (A_IFS.reshape(1, -1), B_IFS.reshape(1, -1), "must be 1D"),
        (A_IFS[:100], B_IFS[:100], "define only"),
    ],
)
def test_xr_hybrid_invalid_ab(A, B, msg):
    das = _hybrid_args()
    with pytest.raises(ValueError, match=msg):
        vxr.interpolate_hybrid_to_pressure_levels(das["t"], [85000.0], das["sp"], A, B)


def test_xr_hybrid_to_height_zs_required():
    das = _hybrid_args()
    with pytest.raises(ValueError, match='"zs" must be provided'):
        vxr.interpolate_hybrid_to_height_levels(das["t"], [1000.0], das["t"], das["q"], None, das["sp"], A_IFS, B_IFS)


def test_xr_pressure_to_height_zs_required():
    das, _ = _pl_3d()
    with pytest.raises(ValueError, match='"zs" must be provided'):
        vxr.interpolate_pressure_to_height_levels(das["t"], [1000.0], das["z"])
    # not needed with respect to the sea
    res = vxr.interpolate_pressure_to_height_levels(das["t"], [1000.0], das["z"], h_reference="sea")
    assert res.sizes["z"] == 1


def test_xr_hybrid_to_height_zs_error_message():
    """A missing zs that is needed gives the shared error message, as in the array backend."""
    das, arrays = _hybrid_3d()
    with pytest.raises(ValueError) as xr_exc:
        vxr.interpolate_hybrid_to_height_levels(das["t"], [1000.0], das["t"], das["q"], None, das["sp"], A_IFS, B_IFS)
    with pytest.raises(ValueError) as np_exc:
        varray.interpolate_hybrid_to_height_levels(
            arrays["t"], [1000.0], arrays["t"], arrays["q"], None, arrays["sp"], A_IFS, B_IFS
        )
    assert (
        str(xr_exc.value)
        == str(np_exc.value)
        == ('"zs" must be provided unless "h_type" is "geopotential" and "h_reference" is "ground".')
    )


def test_xr_pressure_to_height_zs_error_message():
    """A missing zs that is needed gives the shared error message, as in the array backend."""
    das, arrays = _pl_3d()
    with pytest.raises(ValueError) as xr_exc:
        vxr.interpolate_pressure_to_height_levels(das["t"], [1000.0], das["z"])
    with pytest.raises(ValueError) as np_exc:
        varray.interpolate_pressure_to_height_levels(arrays["t"], [1000.0], arrays["z"], None)
    assert str(xr_exc.value) == str(np_exc.value) == '"zs" must be provided when "h_reference" is "ground".'


@pytest.mark.parametrize("kwargs", [{"h_type": "height"}, {"h_reference": "surface"}, {"interpolation": "cubic"}])
def test_xr_invalid_options(kwargs):
    das, _ = _pl_3d()
    with pytest.raises(ValueError):
        vxr.interpolate_pressure_to_height_levels(das["t"], [1000.0], das["z"], das["zs"], **kwargs)
    hybrid, _ = _hybrid_3d()
    with pytest.raises(ValueError):
        vxr.interpolate_hybrid_to_height_levels(
            hybrid["t"],
            [1000.0],
            hybrid["t"],
            hybrid["q"],
            hybrid["zs"],
            hybrid["sp"],
            A_IFS,
            B_IFS,
            **kwargs,
        )


@pytest.mark.parametrize(
    "kwargs",
    [{"aux_bottom_data": 1.0}, {"aux_bottom_p": 1.0}, {"aux_top_data": 1.0}, {"aux_top_p": 1.0}],
)
def test_xr_aux_must_be_paired(kwargs):
    das = _hybrid_args()
    with pytest.raises(ValueError, match="must be given together"):
        vxr.interpolate_hybrid_to_pressure_levels(das["t"], [85000.0], das["sp"], A_IFS, B_IFS, **kwargs)

    pl, _ = _pl_3d()
    kwargs = {k.replace("_p", "_h"): v for k, v in kwargs.items()}
    with pytest.raises(ValueError, match="must be given together"):
        vxr.interpolate_pressure_to_height_levels(pl["t"], [1000.0], pl["z"], pl["zs"], **kwargs)


def test_xr_vertical_dim_errors():
    das, _ = _hybrid_3d()
    with pytest.raises(ValueError, match="Vertical dimension"):
        vxr.interpolate_hybrid_to_pressure_levels(das["t"], [85000.0], das["sp"], A_IFS, B_IFS, vertical_dim="level")
    with pytest.raises(TypeError, match="xarray.DataArray"):
        vxr.interpolate_hybrid_to_pressure_levels(das["t"].values, [85000.0], das["sp"], A_IFS, B_IFS)


def test_xr_inputs_must_match_the_data():
    das, _ = _hybrid_3d()
    # surface field with the vertical dimension (without a units attribute: the unsupported
    # "K" of the temperature would raise for the units of "sp" before the dimension is checked)
    sp = xr.DataArray(das["t"].values, dims=das["t"].dims)
    with pytest.raises(ValueError, match="must not have the vertical dimension"):
        vxr.interpolate_hybrid_to_pressure_levels(das["t"], [85000.0], sp, A_IFS, B_IFS)
    # surface field with an unknown dimension
    sp = xr.DataArray(np.ones((2, 2)), dims=("a", "b"))
    with pytest.raises(ValueError, match="must be dimensions"):
        vxr.interpolate_hybrid_to_pressure_levels(das["t"], [85000.0], sp, A_IFS, B_IFS)
    # q without the vertical dimension
    with pytest.raises(ValueError, match="must have the vertical dimension"):
        vxr.interpolate_hybrid_to_height_levels(
            das["t"], [1000.0], das["t"], das["sp"], das["zs"], das["sp"], A_IFS, B_IFS
        )
    # target without the vertical dimension
    with pytest.raises(ValueError, match="must have the dimension"):
        vxr.interpolate_hybrid_to_pressure_levels(das["t"], das["sp"], das["sp"], A_IFS, B_IFS)


# ---------------------------------------------------------------------------
# conversion of the "units" attribute of the pressure and height inputs
# ---------------------------------------------------------------------------


def _with_units(values, units=None, dims="z"):
    """1D/2D float DataArray with an optional "units" attribute."""
    da = xr.DataArray(np.asarray(values, dtype=float), dims=dims)
    return da if units is None else da.assign_attrs(units=units)


def test_xr_interpolate_to_pressure_hpa_equals_pa():
    """The pressure coordinate is converted from its "units" attribute; a missing one means Pa."""
    p = np.array([100000.0, 92000.0, 80000.0, 60000.0, 30000.0, 10000.0])
    t = np.linspace(260.0, 220.0, p.size)
    da = xr.DataArray(t, dims="z", name="t")
    targets = [900.0, 500.0]  # hPa

    ref = varray.interpolate_to_pressure_levels(t, p, targets, target_p_units="hPa")

    res = vxr.interpolate_to_pressure_levels(da, _with_units(p), targets, target_p_units="hPa")  # no attribute
    res_hpa = vxr.interpolate_to_pressure_levels(da, _with_units(p / 100.0, "hPa"), targets, target_p_units="hPa")
    res_pa = vxr.interpolate_to_pressure_levels(da, _with_units(p, "Pa"), targets, target_p_units="hPa")

    assert np.isfinite(res.values).all()
    for out in (res, res_hpa, res_pa):
        assert_allclose(out.values, ref, rtol=1e-12, atol=1e-12)


@pytest.mark.parametrize("units", ["bar", "hpa", 1.0])
def test_xr_interpolate_to_pressure_unknown_units(units):
    """An unsupported "units" attribute of the pressure coordinate raises, as in the integrals."""
    da = xr.DataArray([3.0, 2.0, 1.0], dims="z")
    p = xr.DataArray([100000.0, 80000.0, 50000.0], dims="z", attrs={"units": units})
    with pytest.raises(ValueError, match='"p" has unsupported units'):
        vxr.interpolate_to_pressure_levels(da, p, [85000.0])


def test_xr_interpolate_to_pressure_empty_units_means_si():
    """An empty "units" attribute is treated as SI, as in the integrals."""
    da = xr.DataArray([3.0, 2.0, 1.0], dims="z")
    p = _with_units([100000.0, 80000.0, 50000.0], "")
    res = vxr.interpolate_to_pressure_levels(da, p, [85000.0])
    assert_allclose(res.values, [2.25])


def test_xr_interpolate_to_pressure_aux_coord_units():
    """The auxiliary pressure coordinate is converted from its "units" attribute."""
    t = np.array([[3.0, 3.2], [2.0, 2.2], [1.0, 1.2]])
    p = np.array([100000.0, 80000.0, 50000.0])
    da = xr.DataArray(t, dims=("z", "x"))
    aux_data = xr.DataArray([3.5, 3.7], dims="x")

    res = vxr.interpolate_to_pressure_levels(
        da,
        _with_units(p),
        [102000.0],
        aux_max_level_data=aux_data,
        aux_max_level_coord=_with_units([105000.0] * 2, dims="x"),
    )
    res_hpa = vxr.interpolate_to_pressure_levels(
        da,
        _with_units(p / 100.0, "hPa"),
        [102000.0],
        aux_max_level_data=aux_data,
        aux_max_level_coord=_with_units([1050.0] * 2, "hPa", dims="x"),
    )
    assert np.isfinite(res.values).all()
    assert_allclose(res_hpa.values, res.values, rtol=1e-12, atol=1e-12)

    bad = _with_units([105000.0] * 2, "bar", dims="x")
    with pytest.raises(ValueError, match='"aux_max_level_coord" has unsupported units'):
        vxr.interpolate_to_pressure_levels(
            da, _with_units(p), [102000.0], aux_max_level_data=aux_data, aux_max_level_coord=bad
        )


def _sleve_inputs():
    """Height and data on the sleve levels 0..3."""
    h = np.array([800.0, 1800.0, 3200.0, 4900.0])
    t = np.array([260.0, 255.0, 250.0, 242.0])
    return h, t


def test_xr_sleve_to_coord_height_units():
    """The height of the sleve interpolation is converted from its "units" attribute."""
    h, t = _sleve_inputs()
    coord = np.array([900.0, 800.0, 700.0, 600.0])
    targets = [850.0, 650.0]
    da = xr.DataArray(t, dims="z")
    dc = xr.DataArray(coord, dims="z")

    ref = varray.interpolate_sleve_to_coord_levels(t, h, coord, targets)
    for units, values in [(None, h), ("m", h), ("km", h / 1000.0)]:
        out = vxr.interpolate_sleve_to_coord_levels(da, _with_units(values, units), dc, targets)
        assert np.isfinite(out.values).all()
        assert_allclose(out.values, ref, rtol=1e-12, atol=1e-12)

    with pytest.raises(ValueError, match='"h" has unsupported units'):
        vxr.interpolate_sleve_to_coord_levels(da, _with_units(h, "gpm"), dc, targets)


def test_xr_sleve_to_theta_height_units():
    """The height of the theta sleve interpolation is converted from its "units" attribute."""
    h, t = _sleve_inputs()
    theta = np.array([300.0, 310.0, 320.0, 330.0])
    targets = [305.0, 325.0]
    da = xr.DataArray(t, dims="z")
    dt = xr.DataArray(theta, dims="z")

    ref = varray.interpolate_sleve_to_theta_levels(t, h, theta, targets)
    for units, values in [(None, h), ("m", h), ("km", h / 1000.0)]:
        out = vxr.interpolate_sleve_to_theta_levels(da, _with_units(values, units), dt, targets)
        assert np.isfinite(out.values).all()
        assert_allclose(out.values, ref, rtol=1e-12, atol=1e-12)

    # theta is not a pressure/height coordinate: its attribute is not used
    out = vxr.interpolate_sleve_to_theta_levels(da, _with_units(h), dt.assign_attrs(units="arbitrary"), targets)
    assert_allclose(out.values, ref, rtol=1e-12, atol=1e-12)

    with pytest.raises(ValueError, match='"h" has unsupported units'):
        vxr.interpolate_sleve_to_theta_levels(da, _with_units(h, "ft"), dt, targets)


def test_xr_hybrid_to_pressure_surface_pressure_units():
    """The surface pressure and the auxiliary pressures are converted from their "units" attribute."""
    das, arrays = _hybrid_3d()
    targets = [85000.0, 50000.0, 95100.0]
    aux_d = arrays["t"][-1] + 1.0
    aux_p = np.full((NY, NX), 95200.0)
    aux = dict(aux_bottom_data=xr.DataArray(aux_d, dims=("y", "x")), aux_bottom_p=xr.DataArray(aux_p, dims=("y", "x")))

    expected = vxr.interpolate_hybrid_to_pressure_levels(das["t"], targets, das["sp"], A_IFS, B_IFS, **aux)

    sp_hpa = xr.DataArray(
        das["sp"].values / 100.0, dims=das["sp"].dims, coords=das["sp"].coords, attrs={"units": "hPa"}
    )
    aux_hpa = dict(
        aux_bottom_data=aux["aux_bottom_data"],
        aux_bottom_p=xr.DataArray(aux_p / 100.0, dims=("y", "x"), attrs={"units": "hPa"}),
    )
    res = vxr.interpolate_hybrid_to_pressure_levels(das["t"], targets, sp_hpa, A_IFS, B_IFS, **aux_hpa)
    assert np.isfinite(res.values).all()
    assert_allclose(res.values, expected.values, rtol=1e-12, atol=1e-12)

    with pytest.raises(ValueError, match='"sp" has unsupported units'):
        vxr.interpolate_hybrid_to_pressure_levels(
            das["t"], [85000.0], das["sp"].assign_attrs(units="psi"), A_IFS, B_IFS
        )
    with pytest.raises(ValueError, match='"aux_bottom_p" has unsupported units'):
        vxr.interpolate_hybrid_to_pressure_levels(
            das["t"],
            [85000.0],
            das["sp"],
            A_IFS,
            B_IFS,
            aux_bottom_data=aux["aux_bottom_data"],
            aux_bottom_p=xr.DataArray(aux_p, dims=("y", "x"), attrs={"units": "bar"}),
        )


def test_xr_hybrid_to_height_pressure_units_and_geopotential_ignored():
    """The surface pressure is converted; the geopotential "units" attribute is not used."""
    das, _ = _hybrid_3d()
    targets = [1000.0, 5000.0]
    expected = vxr.interpolate_hybrid_to_height_levels(
        das["t"], targets, das["t"], das["q"], das["zs"], das["sp"], A_IFS, B_IFS
    )

    sp_hpa = xr.DataArray(
        das["sp"].values / 100.0, dims=das["sp"].dims, coords=das["sp"].coords, attrs={"units": "hPa"}
    )
    zs = das["zs"].assign_attrs(units="m^2/s^2")  # geopotential: the attribute is not checked
    res = vxr.interpolate_hybrid_to_height_levels(das["t"], targets, das["t"], das["q"], zs, sp_hpa, A_IFS, B_IFS)
    assert np.isfinite(res.values).all()
    assert_allclose(res.values, expected.values, rtol=1e-12, atol=1e-12)

    with pytest.raises(ValueError, match='"sp" has unsupported units'):
        vxr.interpolate_hybrid_to_height_levels(
            das["t"], targets, das["t"], das["q"], das["zs"], das["sp"].assign_attrs(units="psi"), A_IFS, B_IFS
        )


def test_xr_pressure_to_height_geopotential_attrs_ignored():
    """The coordinate of the pressure-to-height interpolation is a geopotential: no conversion."""
    das, _ = _pl_3d()
    targets = [1000.0, 5000.0]
    expected = vxr.interpolate_pressure_to_height_levels(das["t"], targets, das["z"], das["zs"])

    z = das["z"].assign_attrs(units="m^2/s^2")
    zs = das["zs"].assign_attrs(units="m^2/s^2")
    res = vxr.interpolate_pressure_to_height_levels(das["t"], targets, z, zs)
    assert np.isfinite(res.values).all()
    assert_allclose(res.values, expected.values, rtol=1e-12, atol=1e-12)


def test_xr_interpolate_monotonic_coord_units_ignored():
    """The coordinate of interpolate_monotonic is an arbitrary field: its attribute is not used."""
    da = xr.DataArray([3.0, 2.0, 1.0], dims="z")
    dc = xr.DataArray([100000.0, 80000.0, 50000.0], dims="z", attrs={"units": "arbitrary"})
    res = vxr.interpolate_monotonic(da, dc, [85000.0])
    assert_allclose(res.values, [2.25])
