# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

"""Tests of the xarray hybrid-level computations.

The results are compared with the ones of the array functions, which do the computation, and
with the reference data shared with the array tests.
"""

import warnings

import _hybrid_core_data as CORE
import _hybrid_height_data as HEIGHT
import numpy as np
import pytest

from earthkit.meteo.utils.testing import NO_XARRAY

pytestmark = pytest.mark.skipif(NO_XARRAY, reason="xarray is not installed")

NLEV = 137
ATOL = 1e-8
RTOL = 1e-6


def _array():
    import earthkit.meteo.vertical.array as vertical_array

    return vertical_array


def _xr():
    import earthkit.meteo.vertical.xarray as vertical_xarray

    return vertical_xarray


def _da(values, dims, name=None, **coords):
    import xarray as xr

    return xr.DataArray(np.asarray(values, dtype="float64"), dims=dims, name=name, coords=coords or None)


# -----------------------------------------------------------------------------
# data
# -----------------------------------------------------------------------------


def _columns():
    """Return the shared core data as profiles (z, cell) and the surface fields (cell)."""
    t = np.array(CORE.t)
    q = np.array(CORE.q)
    sp = np.array(CORE.p_surf)
    zs = np.array(CORE.z_surf)
    return t, q, sp, zs


def _grid():
    """Return the profiles (z, y, x) and the surface fields (y, x) of a 2x2 horizontal grid.

    The surface fields differ from point to point, so that a wrong broadcast changes the result.
    """
    t, q, sp, zs = _columns()
    t3 = np.stack([t, t * 1.01], axis=1)  # (z, y, x)
    q3 = np.stack([q, q * 0.9], axis=1)
    sp2 = np.stack([sp, sp * 0.97])  # (y, x)
    zs2 = np.stack([zs, zs + 100.0])
    return t3, q3, sp2, zs2


def _levels_coord(nlev=NLEV):
    return np.arange(NLEV - nlev + 1, NLEV + 1)


def _grid_arrays(dims):
    """Return the DataArrays t, q, sp and zs of the grid with the dimensions ``dims`` for t and q."""
    t3, q3, sp2, zs2 = _grid()
    base = ("z", "y", "x")
    coords = {"z": _levels_coord(), "y": [1, 2], "x": [10, 20]}

    def make(values, base_dims, name):
        return _da(values, base_dims, name=name, **{d: coords[d] for d in base_dims})

    t = make(t3, base, "t").transpose(*dims)
    q = make(q3, base, "q").transpose(*dims)
    sp = make(sp2, ("y", "x"), "sp")
    zs = make(zs2, ("y", "x"), "zs")
    return t, q, sp, zs


def _as_zyx(res):
    return res.transpose("z", "y", "x").values


GRID_DIMS = [("z", "y", "x"), ("y", "z", "x"), ("y", "x", "z"), ("x", "z", "y")]

# the level numbers returned by the array function for the cases of the array tests
LEVELS_CASES = [
    None,
    list(range(90, 138)),
    list(range(137, 90, -1)),
    [1, 2],
    [2, 1],
]


# -----------------------------------------------------------------------------
# pressure_on_hybrid_levels
# -----------------------------------------------------------------------------


@pytest.mark.parametrize("index", [slice(None), 0, 1])
def test_pressure_reference_values(index):
    sp = np.array(CORE.p_surf)[index]
    dims = ("cell",) if np.ndim(sp) else ()
    full, half, delta, alpha = _xr().pressure_on_hybrid_levels(
        _da(sp, dims), CORE.A, CORE.B, output=["full", "half", "delta", "alpha"]
    )

    assert full.dims == ("z",) + dims
    assert half.dims == ("z_half",) + dims
    for res, ref in [(full, CORE.p_full), (half, CORE.p_half), (delta, CORE.delta), (alpha, CORE.alpha)]:
        np.testing.assert_allclose(res.values, np.array(ref)[(slice(None), index)], atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize("levels", LEVELS_CASES)
@pytest.mark.parametrize(
    "output",
    [
        "full",
        "delta",
        "alpha",
        "half",
        ["full", "half", "delta", "alpha"],
        ["half", "full"],
        ["delta", "alpha"],
        ["full", "level"],
        ["half", "alpha", "level", "full"],
        ("full", "half", "delta", "alpha", "level"),
    ],
)
def test_pressure_output_equals_array(levels, output):
    sp = np.array(CORE.p_surf)
    levels = None if levels is None else np.asarray(levels)
    ref = _array().pressure_on_hybrid_levels(sp, CORE.A, CORE.B, levels=levels, output=output)
    res = _xr().pressure_on_hybrid_levels(_da(sp, ("cell",), cell=[5, 6]), CORE.A, CORE.B, levels=levels, output=output)

    names = [output] if isinstance(output, str) else list(output)
    if len(names) == 1:
        ref, res = [ref], [res]
    else:
        assert isinstance(res, tuple)
        assert len(res) == len(names)

    for name, r, x in zip(names, ref, res):
        if name == "level":
            assert set(x) == {"full", "half"}
            for k in ("full", "half"):
                assert x[k].dims == ({"full": "z", "half": "z_half"}[k],)
                np.testing.assert_array_equal(x[k].values, r[k])
                np.testing.assert_array_equal(x[k].coords[x[k].dims[0]].values, r[k])
            continue

        dim = "z_half" if name == "half" else "z"
        assert x.dims == (dim, "cell")
        assert x.dtype == r.dtype
        np.testing.assert_allclose(x.values, r, rtol=1e-12)
        np.testing.assert_array_equal(x["cell"].values, [5, 6])

    # the coordinate holds the level numbers of the "level" output
    if "level" in names:
        lev = res[names.index("level")]
        for name, x in zip(names, res):
            if name not in ("level",):
                key = "half" if name == "half" else "full"
                np.testing.assert_array_equal(x[x.dims[0]].values, lev[key].values)


@pytest.mark.parametrize(
    "levels,half",
    [
        (None, list(range(0, 138))),
        (list(range(90, 138)), list(range(90, 138))),
        (list(range(137, 90, -1)), list(range(137, 90, -1))),
        ([1, 2], [1, 2]),
        ([2, 1], [2, 1]),
        ([0, 1, 2], [0, 1, 2]),
        ([2, 1, 0], [2, 1, 0]),
    ],
)
def test_pressure_half_only(levels, half):
    """With only half-levels in the output the levels are half-level numbers."""
    sp = np.array(CORE.p_surf)
    levels = None if levels is None else np.asarray(levels)
    ref = _array().pressure_on_hybrid_levels(sp, CORE.A, CORE.B, levels=levels, output="half")
    res = _xr().pressure_on_hybrid_levels(_da(sp, ("cell",)), CORE.A, CORE.B, levels=levels, output="half")

    assert res.dims == ("z_half", "cell")
    np.testing.assert_array_equal(res["z_half"].values, half)
    np.testing.assert_allclose(res.values, ref, rtol=1e-12)
    np.testing.assert_allclose(res.values, np.array(CORE.p_half)[half], atol=ATOL, rtol=RTOL)


def test_pressure_full_levels_coordinate():
    res = _xr().pressure_on_hybrid_levels(_da(CORE.p_surf, ("cell",)), CORE.A, CORE.B)
    np.testing.assert_array_equal(res["z"].values, np.arange(1, NLEV + 1))
    assert res["z"].dtype.kind == "i"

    res = _xr().pressure_on_hybrid_levels(_da(CORE.p_surf, ("cell",)), CORE.A, CORE.B, output="half")
    np.testing.assert_array_equal(res["z_half"].values, np.arange(0, NLEV + 1))


def test_pressure_names_and_attrs():
    outputs = ["full", "half", "delta", "alpha"]
    res = _xr().pressure_on_hybrid_levels(_da(CORE.p_surf, ("cell",)), CORE.A, CORE.B, output=outputs)

    expected = [
        ("pres", {"long_name": "Pressure at full level", "standard_name": "air_pressure", "units": "Pa"}),
        ("pres_half", {"long_name": "Pressure at half level", "standard_name": "air_pressure", "units": "Pa"}),
        ("hybrid_delta", {"long_name": "Hybrid delta", "units": "1"}),
        ("hybrid_alpha", {"long_name": "Hybrid alpha", "units": "1"}),
    ]
    for da, (name, attrs) in zip(res, expected):
        assert da.name == name
        assert da.attrs == attrs


def test_pressure_input_attrs_not_copied():
    sp = _da(CORE.p_surf, ("cell",), name="sp")
    sp.attrs.update(units="hPa", long_name="surface pressure", GRIB_paramId=134)
    res = _xr().pressure_on_hybrid_levels(sp, CORE.A, CORE.B)

    assert res.name == "pres"
    assert res.attrs == {"long_name": "Pressure at full level", "standard_name": "air_pressure", "units": "Pa"}


@pytest.mark.parametrize("dims", [("y", "x"), ("x", "y")])
def test_pressure_2d_horizontal(dims):
    _, _, sp2, _ = _grid()
    sp = _da(sp2, ("y", "x"), y=[1, 2], x=[10, 20]).transpose(*dims)
    full, half = _xr().pressure_on_hybrid_levels(sp, CORE.A, CORE.B, output=["full", "half"])

    ref_full, ref_half = _array().pressure_on_hybrid_levels(sp2, CORE.A, CORE.B, output=["full", "half"])
    assert full.dims == ("z",) + dims
    assert half.dims == ("z_half",) + dims
    np.testing.assert_allclose(full.transpose("z", "y", "x").values, ref_full, rtol=1e-12)
    np.testing.assert_allclose(half.transpose("z_half", "y", "x").values, ref_half, rtol=1e-12)
    np.testing.assert_array_equal(full["x"].values, [10, 20])
    np.testing.assert_array_equal(full["y"].values, [1, 2])


def test_pressure_keeps_non_index_coords():
    sp = _da(CORE.p_surf, ("cell",), cell=[5, 6]).assign_coords(lat=("cell", [10.0, 20.0]))
    res = _xr().pressure_on_hybrid_levels(sp, CORE.A, CORE.B)
    np.testing.assert_array_equal(res["lat"].values, [10.0, 20.0])
    assert res["lat"].dims == ("cell",)


@pytest.mark.parametrize("sp", [101183.94696484, np.float64(101183.94696484), np.array(101183.94696484)])
def test_pressure_scalar_sp(sp):
    res = _xr().pressure_on_hybrid_levels(sp, CORE.A, CORE.B, output="half")
    assert res.dims == ("z_half",)
    np.testing.assert_allclose(res.values, np.array(CORE.p_half)[:, 0], atol=ATOL, rtol=RTOL)


def test_pressure_vertical_dim_name():
    full, half = _xr().pressure_on_hybrid_levels(
        _da(CORE.p_surf, ("cell",)), CORE.A, CORE.B, output=["full", "half"], vertical_dim="level"
    )
    assert full.dims == ("level", "cell")
    assert half.dims == ("level_half", "cell")


@pytest.mark.parametrize("coeffs", ["list", "ndarray", "dataarray"])
def test_pressure_coefficient_types(coeffs):
    import xarray as xr

    conv = {
        "list": lambda x: list(x),
        "ndarray": lambda x: np.array(x),
        "dataarray": lambda x: xr.DataArray(np.array(x), dims="half_level", coords={"half_level": np.arange(NLEV + 1)}),
    }[coeffs]
    res = _xr().pressure_on_hybrid_levels(_da(CORE.p_surf, ("cell",)), conv(CORE.A), conv(CORE.B))
    ref = _array().pressure_on_hybrid_levels(np.array(CORE.p_surf), CORE.A, CORE.B)
    np.testing.assert_allclose(res.values, ref, rtol=1e-12)


def test_pressure_float32():
    sp = _da(CORE.p_surf, ("cell",)).astype("float32")
    res = _xr().pressure_on_hybrid_levels(sp, CORE.A, CORE.B)
    ref = _array().pressure_on_hybrid_levels(np.array(CORE.p_surf, dtype="float32"), CORE.A, CORE.B)
    assert res.dtype == ref.dtype
    np.testing.assert_allclose(res.values, ref, rtol=1e-6)


def test_pressure_no_warnings():
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _xr().pressure_on_hybrid_levels(_da(CORE.p_surf, ("cell",)), CORE.A, CORE.B, output=["full", "half", "level"])


# -----------------------------------------------------------------------------
# profile functions
# -----------------------------------------------------------------------------


def _alpha_delta():
    """Return alpha and delta (z, y, x) of the grid, computed with the array function."""
    _, _, sp2, _ = _grid()
    alpha, delta = _array().pressure_on_hybrid_levels(sp2, CORE.A, CORE.B, output=["alpha", "delta"])
    return alpha, delta


@pytest.mark.parametrize("index", [(slice(None), slice(None)), (slice(None), 0), (slice(None), 1)])
def test_thickness_from_alpha_delta_reference(index):
    t, q = (np.array(x)[index] for x in (CORE.t, CORE.q))
    alpha, delta = (np.array(x)[index] for x in (CORE.alpha, CORE.delta))
    dims = ("z", "cell") if t.ndim == 2 else ("z",)

    res = _xr().relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta(
        _da(t, dims), _da(q, dims), _da(alpha, dims), _da(delta, dims)
    )

    assert res.dims == dims
    np.testing.assert_allclose(res.values, np.array(CORE.z)[index], atol=ATOL, rtol=RTOL)
    np.testing.assert_allclose(
        res.values,
        _array().relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta(t, q, alpha, delta),
        rtol=1e-12,
    )


@pytest.mark.parametrize("dims", GRID_DIMS)
def test_thickness_from_alpha_delta_dims(dims):
    t, q, _, _ = _grid_arrays(dims)
    alpha, delta = _alpha_delta()
    t3, q3, _, _ = _grid()
    alpha_da = _da(alpha, ("z", "y", "x")).transpose(*dims)
    delta_da = _da(delta, ("z", "y", "x")).transpose(*dims)

    res = _xr().relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta(t, q, alpha_da, delta_da)

    ref = _array().relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta(t3, q3, alpha, delta)
    assert res.dims == dims
    np.testing.assert_allclose(_as_zyx(res), ref, rtol=1e-12)


def test_thickness_from_alpha_delta_broadcast_profiles():
    """The profiles q, alpha and delta may lack some of the horizontal dimensions of t."""
    t, _, _, _ = _grid_arrays(("z", "y", "x"))
    t3, _, _, _ = _grid()
    q1 = _da(np.array(CORE.q)[:, 0], ("z",))
    alpha1 = _da(np.array(CORE.alpha)[:, 0], ("z",))
    delta1 = _da(np.array(CORE.delta)[:, 0], ("z",))

    res = _xr().relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta(t, q1, alpha1, delta1)

    ref = _array().relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta(
        t3,
        np.broadcast_to(np.array(CORE.q)[:, 0][:, None, None], t3.shape),
        np.broadcast_to(np.array(CORE.alpha)[:, 0][:, None, None], t3.shape),
        np.broadcast_to(np.array(CORE.delta)[:, 0][:, None, None], t3.shape),
    )
    np.testing.assert_allclose(res.transpose("z", "y", "x").values, ref, rtol=1e-12)


@pytest.mark.parametrize("index", [(slice(None), slice(None)), (slice(None), 0), (slice(None), 1)])
def test_thickness_reference(index):
    t, q = (np.array(x)[index] for x in (CORE.t, CORE.q))
    sp = np.array(CORE.p_surf)[index[1]]
    dims = ("z", "cell") if t.ndim == 2 else ("z",)
    sp_dims = ("cell",) if t.ndim == 2 else ()

    res = _xr().relative_geopotential_thickness_on_hybrid_levels(
        _da(t, dims), _da(q, dims), _da(sp, sp_dims), CORE.A, CORE.B
    )

    assert res.dims == dims
    np.testing.assert_allclose(res.values, np.array(CORE.z)[index], atol=ATOL, rtol=RTOL)
    ref = _array().relative_geopotential_thickness_on_hybrid_levels(t, q, sp, CORE.A, CORE.B)
    np.testing.assert_allclose(res.values, ref, rtol=1e-12)


@pytest.mark.parametrize("dims", GRID_DIMS)
def test_thickness_dims_and_broadcast(dims):
    """The surface field is broadcast against the profiles at any position of the vertical dim."""
    t, q, sp, _ = _grid_arrays(dims)
    t3, q3, sp2, _ = _grid()

    res = _xr().relative_geopotential_thickness_on_hybrid_levels(t, q, sp, CORE.A, CORE.B)

    ref = _array().relative_geopotential_thickness_on_hybrid_levels(t3, q3, sp2, CORE.A, CORE.B)
    assert res.dims == dims
    np.testing.assert_allclose(_as_zyx(res), ref, rtol=1e-12)
    # the horizontal and vertical coordinates are the ones of t
    for dim in dims:
        np.testing.assert_array_equal(res[dim].values, t[dim].values)


def test_thickness_surface_field_with_fewer_dims():
    """A surface field defined on only one of the horizontal dimensions is broadcast."""
    t, q, _, _ = _grid_arrays(("y", "z", "x"))
    t3, q3, _, _ = _grid()
    sp_x = _da(np.array(CORE.p_surf), ("x",), x=[10, 20])

    res = _xr().relative_geopotential_thickness_on_hybrid_levels(t, q, sp_x, CORE.A, CORE.B)

    sp2 = np.broadcast_to(np.array(CORE.p_surf)[None, :], (2, 2))
    ref = _array().relative_geopotential_thickness_on_hybrid_levels(t3, q3, sp2, CORE.A, CORE.B)
    np.testing.assert_allclose(_as_zyx(res), ref, rtol=1e-12)


def test_thickness_surface_field_transposed():
    t, q, sp, _ = _grid_arrays(("y", "z", "x"))
    t3, q3, sp2, _ = _grid()

    res = _xr().relative_geopotential_thickness_on_hybrid_levels(t, q, sp.transpose("x", "y"), CORE.A, CORE.B)

    ref = _array().relative_geopotential_thickness_on_hybrid_levels(t3, q3, sp2, CORE.A, CORE.B)
    np.testing.assert_allclose(_as_zyx(res), ref, rtol=1e-12)


def test_thickness_scalar_sp():
    t, q, _, _ = _columns()
    res = _xr().relative_geopotential_thickness_on_hybrid_levels(
        _da(t[:, 0], ("z",)), _da(q[:, 0], ("z",)), CORE.p_surf[0], CORE.A, CORE.B
    )
    np.testing.assert_allclose(res.values, np.array(CORE.z)[:, 0], atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize("sp_kind", ["DataArray", "float"])
def test_thickness_part_levels(sp_kind):
    """A contiguous subset of levels including the bottom-most one."""
    part = slice(90, None)
    t, q = (np.array(x)[part] for x in (CORE.t, CORE.q))
    sp = np.array(CORE.p_surf)
    levels = np.arange(91, 138)

    t_da = _da(t, ("z", "cell"), z=levels, cell=[1, 2])
    q_da = _da(q, ("z", "cell"), z=levels, cell=[1, 2])
    res = _xr().relative_geopotential_thickness_on_hybrid_levels(t_da, q_da, _da(sp, ("cell",)), CORE.A, CORE.B)

    assert res.dims == ("z", "cell")
    np.testing.assert_array_equal(res["z"].values, levels)
    np.testing.assert_allclose(res.values, np.array(CORE.z)[part], atol=ATOL, rtol=RTOL)
    ref = _array().relative_geopotential_thickness_on_hybrid_levels(t, q, sp, CORE.A, CORE.B)
    np.testing.assert_allclose(res.values, ref, rtol=1e-12)


def test_thickness_levels_coordinate_of_q_ignored():
    t, q, sp, _ = _grid_arrays(("z", "y", "x"))
    q = q.assign_coords(z=q["z"].values[::-1])
    res = _xr().relative_geopotential_thickness_on_hybrid_levels(t, q, sp, CORE.A, CORE.B)
    ref = _xr().relative_geopotential_thickness_on_hybrid_levels(t, q.assign_coords(z=t["z"]), sp, CORE.A, CORE.B)
    np.testing.assert_array_equal(res.values, ref.values)
    np.testing.assert_array_equal(res["z"].values, t["z"].values)


@pytest.mark.parametrize("alpha_top", ["ifs", "arpege"])
@pytest.mark.parametrize("dims", [("z", "y", "x"), ("y", "x", "z")])
def test_geopotential(alpha_top, dims):
    t, q, sp, zs = _grid_arrays(dims)
    t3, q3, sp2, zs2 = _grid()

    res = _xr().geopotential_on_hybrid_levels(t, q, zs, sp, CORE.A, CORE.B, alpha_top=alpha_top)

    ref = _array().geopotential_on_hybrid_levels(t3, q3, zs2, sp2, CORE.A, CORE.B, alpha_top=alpha_top)
    assert res.dims == dims
    np.testing.assert_allclose(_as_zyx(res), ref, rtol=1e-12)


def test_geopotential_reference():
    t, q, sp, _ = _columns()
    res = _xr().geopotential_on_hybrid_levels(
        _da(t, ("z", "cell")), _da(q, ("z", "cell")), _da([0.0, 0.0], ("cell",)), _da(sp, ("cell",)), CORE.A, CORE.B
    )
    np.testing.assert_allclose(res.values, np.array(CORE.z), atol=ATOL, rtol=RTOL)


def test_geopotential_scalar_zs():
    t, q, sp, _ = _columns()
    res = _xr().geopotential_on_hybrid_levels(
        _da(t, ("z", "cell")), _da(q, ("z", "cell")), 100.0, _da(sp, ("cell",)), CORE.A, CORE.B
    )
    np.testing.assert_allclose(res.values, np.array(CORE.z) + 100.0, atol=ATOL, rtol=RTOL)


@pytest.mark.parametrize("h_type", ["geometric", "geopotential"])
@pytest.mark.parametrize("h_reference", ["sea", "ground"])
@pytest.mark.parametrize("dims", [("z", "cell"), ("cell", "z")])
def test_height_reference(h_type, h_reference, dims):
    t = _da(np.array(HEIGHT.t), ("z", "cell")).transpose(*dims)
    q = _da(np.array(HEIGHT.q), ("z", "cell")).transpose(*dims)
    zs = _da(HEIGHT.z_surf, ("cell",))
    sp = _da(HEIGHT.p_surf, ("cell",))

    res = _xr().height_on_hybrid_levels(t, q, zs, sp, HEIGHT.A, HEIGHT.B, h_type=h_type, h_reference=h_reference)

    assert res.dims == dims
    ref = np.array(getattr(HEIGHT, f"h_{h_type}_{h_reference}"))
    np.testing.assert_allclose(res.transpose("z", "cell").values, ref, atol=ATOL, rtol=RTOL)
    array_res = _array().height_on_hybrid_levels(
        np.array(HEIGHT.t),
        np.array(HEIGHT.q),
        np.array(HEIGHT.z_surf),
        np.array(HEIGHT.p_surf),
        HEIGHT.A,
        HEIGHT.B,
        h_type=h_type,
        h_reference=h_reference,
    )
    np.testing.assert_allclose(res.transpose("z", "cell").values, array_res, rtol=1e-12)


@pytest.mark.parametrize("h_type", ["geometric", "geopotential"])
@pytest.mark.parametrize("h_reference", ["sea", "ground"])
def test_height_grid(h_type, h_reference):
    t, q, sp, zs = _grid_arrays(("y", "z", "x"))
    t3, q3, sp2, zs2 = _grid()

    res = _xr().height_on_hybrid_levels(t, q, zs, sp, CORE.A, CORE.B, h_type=h_type, h_reference=h_reference)

    ref = _array().height_on_hybrid_levels(t3, q3, zs2, sp2, CORE.A, CORE.B, h_type=h_type, h_reference=h_reference)
    assert res.dims == ("y", "z", "x")
    np.testing.assert_allclose(_as_zyx(res), ref, rtol=1e-12)


def test_height_geopotential_ground_without_zs():
    t, q, sp, _ = _grid_arrays(("z", "y", "x"))
    t3, q3, sp2, zs2 = _grid()

    res = _xr().height_on_hybrid_levels(t, q, None, sp, CORE.A, CORE.B, h_type="geopotential", h_reference="ground")

    ref = _array().height_on_hybrid_levels(
        t3, q3, zs2, sp2, CORE.A, CORE.B, h_type="geopotential", h_reference="ground"
    )
    np.testing.assert_allclose(_as_zyx(res), ref, rtol=1e-12)


@pytest.mark.parametrize(
    "func,kwargs,name,attrs",
    [
        (
            "relative_geopotential_thickness_on_hybrid_levels",
            {},
            "rel_geopot_thick",
            {"long_name": "Relative geopotential thickness", "units": "m2/s2"},
        ),
        (
            "geopotential_on_hybrid_levels",
            {},
            "z",
            {"long_name": "Geopotential", "standard_name": "geopotential", "units": "m2 s-2"},
        ),
        (
            "height_on_hybrid_levels",
            {},
            "h",
            {"long_name": "Geometric height above ground", "standard_name": "height", "units": "m"},
        ),
        (
            "height_on_hybrid_levels",
            {"h_reference": "sea"},
            "h",
            {"long_name": "Geometric height above sea level", "standard_name": "altitude", "units": "m"},
        ),
        (
            "height_on_hybrid_levels",
            {"h_type": "geopotential"},
            "gh",
            {"long_name": "Geopotential height", "standard_name": "geopotential_height", "units": "m"},
        ),
        (
            "height_on_hybrid_levels",
            {"h_type": "geopotential", "h_reference": "sea"},
            "gh",
            {"long_name": "Geopotential height", "standard_name": "geopotential_height", "units": "m"},
        ),
    ],
)
def test_profile_names_and_attrs(func, kwargs, name, attrs):
    t, q, sp, zs = _grid_arrays(("y", "z", "x"))
    t.attrs.update(units="K", long_name="Temperature", standard_name="air_temperature", GRIB_paramId=130)
    t = t.assign_coords(lat=("y", [50.0, 51.0]))
    args = {
        "relative_geopotential_thickness_on_hybrid_levels": (t, q, sp),
        "geopotential_on_hybrid_levels": (t, q, zs, sp),
        "height_on_hybrid_levels": (t, q, zs, sp),
    }[func]

    res = getattr(_xr(), func)(*args, CORE.A, CORE.B, **kwargs)

    assert res.name == name
    assert res.attrs == attrs
    assert res.dims == t.dims
    # the coordinates of t are kept
    np.testing.assert_array_equal(res["lat"].values, [50.0, 51.0])
    np.testing.assert_array_equal(res["z"].values, t["z"].values)


def test_thickness_from_alpha_delta_names_and_attrs():
    t, q, _, _ = _grid_arrays(("y", "z", "x"))
    alpha, delta = _alpha_delta()
    alpha = _da(alpha, ("z", "y", "x"))
    delta = _da(delta, ("z", "y", "x"))

    res = _xr().relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta(t, q, alpha, delta)

    assert res.name == "rel_geopot_thick"
    assert res.attrs == {"long_name": "Relative geopotential thickness", "units": "m2/s2"}


def test_profile_without_vertical_coordinate():
    t, q, sp, _ = _columns()
    res = _xr().relative_geopotential_thickness_on_hybrid_levels(
        _da(t, ("z", "cell")), _da(q, ("z", "cell")), _da(sp, ("cell",)), CORE.A, CORE.B
    )
    assert "z" not in res.coords


def test_profile_custom_vertical_dim():
    t, q, sp, _ = _grid_arrays(("y", "z", "x"))
    t, q = t.rename(z="level"), q.rename(z="level")

    res = _xr().relative_geopotential_thickness_on_hybrid_levels(t, q, sp, CORE.A, CORE.B, vertical_dim="level")

    assert res.dims == ("y", "level", "x")


def test_profile_float32():
    t, q, sp, zs = _grid_arrays(("z", "y", "x"))
    t, q, sp, zs = (x.astype("float32") for x in (t, q, sp, zs))
    t3, q3, sp2, zs2 = (np.asarray(x, dtype="float32") for x in _grid())

    res = _xr().geopotential_on_hybrid_levels(t, q, zs, sp, CORE.A, CORE.B)

    ref = _array().geopotential_on_hybrid_levels(t3, q3, zs2, sp2, CORE.A, CORE.B)
    assert res.dtype == ref.dtype
    np.testing.assert_allclose(res.values, ref, rtol=1e-5)


def test_profile_no_warnings():
    t, q, sp, zs = _grid_arrays(("y", "z", "x"))
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        _xr().height_on_hybrid_levels(t, q, zs, sp, CORE.A, CORE.B)


# -----------------------------------------------------------------------------
# dask
# -----------------------------------------------------------------------------


def _chunk(da, **chunks):
    return da.chunk({k: v for k, v in chunks.items() if k in da.dims})


CHUNKS = [
    {"y": 1, "x": 1},
    {"y": 1, "z": 40},
    {"z": 50},
    {"y": 1, "x": 2, "z": NLEV},
]


@pytest.mark.parametrize("chunks", CHUNKS)
@pytest.mark.parametrize(
    "func",
    [
        "relative_geopotential_thickness_on_hybrid_levels",
        "geopotential_on_hybrid_levels",
        "height_on_hybrid_levels",
    ],
)
def test_dask_profiles(func, chunks):
    da = pytest.importorskip("dask.array")
    t, q, sp, zs = _grid_arrays(("y", "z", "x"))
    args = {
        "relative_geopotential_thickness_on_hybrid_levels": lambda t, q, zs, sp: (t, q, sp),
        "geopotential_on_hybrid_levels": lambda t, q, zs, sp: (t, q, zs, sp),
        "height_on_hybrid_levels": lambda t, q, zs, sp: (t, q, zs, sp),
    }[func]
    ref = getattr(_xr(), func)(*args(t, q, zs, sp), CORE.A, CORE.B)

    res = getattr(_xr(), func)(
        *args(_chunk(t, **chunks), _chunk(q, **chunks), _chunk(zs, **chunks), _chunk(sp, **chunks)), CORE.A, CORE.B
    )

    assert isinstance(res.data, da.Array)
    assert res.dims == ref.dims
    assert res.chunks is not None
    np.testing.assert_allclose(res.compute().values, ref.values, rtol=1e-12)
    np.testing.assert_array_equal(res["z"].values, ref["z"].values)


def test_dask_is_lazy():
    """Nothing is computed before compute(): a computation that fails would only fail then."""
    da = pytest.importorskip("dask.array")
    t, q, sp, zs = _grid_arrays(("y", "z", "x"))
    calls = []

    import earthkit.meteo.vertical.array as array_module

    original = array_module.relative_geopotential_thickness_on_hybrid_levels

    def counting(*args, **kwargs):
        calls.append(np.shape(kwargs["t"]))
        return original(*args, **kwargs)

    array_module.relative_geopotential_thickness_on_hybrid_levels = counting
    try:
        res = _xr().relative_geopotential_thickness_on_hybrid_levels(
            t.chunk({"y": 1}), q.chunk({"y": 1}), sp.chunk({"y": 1}), CORE.A, CORE.B
        )
        assert isinstance(res.data, da.Array)
        # only the probe on one profile has run
        assert calls == [(NLEV,)]
        res.compute()
        assert len(calls) > 1
    finally:
        array_module.relative_geopotential_thickness_on_hybrid_levels = original


def test_dask_from_alpha_delta():
    da = pytest.importorskip("dask.array")
    t, q, _, _ = _grid_arrays(("y", "z", "x"))
    alpha, delta = _alpha_delta()
    alpha = _da(alpha, ("z", "y", "x")).transpose("y", "z", "x")
    delta = _da(delta, ("z", "y", "x")).transpose("y", "z", "x")

    ref = _xr().relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta(t, q, alpha, delta)
    res = _xr().relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta(
        t.chunk({"y": 1, "z": 30}), q.chunk({"x": 1}), alpha.chunk({"y": 1}), delta.chunk({"z": 60})
    )

    assert isinstance(res.data, da.Array)
    np.testing.assert_allclose(res.compute().values, ref.values, rtol=1e-12)


def test_dask_mixed_numpy_and_dask_inputs():
    da = pytest.importorskip("dask.array")
    t, q, sp, _ = _grid_arrays(("y", "z", "x"))

    ref = _xr().relative_geopotential_thickness_on_hybrid_levels(t, q, sp, CORE.A, CORE.B)
    res = _xr().relative_geopotential_thickness_on_hybrid_levels(t.chunk({"y": 1}), q, sp, CORE.A, CORE.B)

    assert isinstance(res.data, da.Array)
    np.testing.assert_allclose(res.compute().values, ref.values, rtol=1e-12)


@pytest.mark.parametrize("chunks", [{"y": 1}, {"x": 1}, {"y": 1, "x": 1}])
@pytest.mark.parametrize(
    "output",
    [
        "full",
        "half",
        ["full", "half", "delta", "alpha"],
        ["alpha", "half", "level"],
    ],
)
@pytest.mark.parametrize("levels", [None, [10, 11, 12], [12, 11, 10]])
def test_dask_pressure(chunks, output, levels):
    da = pytest.importorskip("dask.array")
    _, _, sp2, _ = _grid()
    sp = _da(sp2, ("y", "x"), y=[1, 2], x=[10, 20])

    ref = _xr().pressure_on_hybrid_levels(sp, CORE.A, CORE.B, levels=levels, output=output)
    res = _xr().pressure_on_hybrid_levels(sp.chunk(chunks), CORE.A, CORE.B, levels=levels, output=output)

    refs = [ref] if not isinstance(ref, tuple) else list(ref)
    ress = [res] if not isinstance(res, tuple) else list(res)
    assert len(refs) == len(ress)
    for r, x in zip(refs, ress):
        if isinstance(r, dict):
            assert set(x) == set(r)
            for k in r:
                np.testing.assert_array_equal(x[k].values, r[k].values)
            continue
        assert isinstance(x.data, da.Array)
        assert x.dims == r.dims
        assert x.name == r.name
        np.testing.assert_allclose(x.compute().values, r.values, rtol=1e-12)
        np.testing.assert_array_equal(x[x.dims[0]].values, r[r.dims[0]].values)
        # the vertical dimension is one chunk of the full size
        assert x.chunks[0] == (r.sizes[r.dims[0]],)


# -----------------------------------------------------------------------------
# partners without the horizontal dimensions (1D profiles)
# -----------------------------------------------------------------------------


def _maybe_chunk(da, chunked, **chunks):
    if not chunked:
        return da
    pytest.importorskip("dask.array")
    return _chunk(da, **chunks)


@pytest.mark.parametrize("chunked", [False, True], ids=["eager", "dask"])
@pytest.mark.parametrize("dims", [("z", "y", "x"), ("y", "x", "z"), ("x", "z", "y")])
@pytest.mark.parametrize(
    "func",
    [
        "relative_geopotential_thickness_on_hybrid_levels",
        "geopotential_on_hybrid_levels",
        "height_on_hybrid_levels",
    ],
)
def test_profile_1d_q_equals_broadcast(func, dims, chunked):
    """A 1D humidity profile gives the result of the explicitly broadcast one."""
    t, q, sp, zs = _grid_arrays(dims)
    q1 = q.isel(y=0, x=0, drop=True)
    assert q1.dims == ("z",)
    args = {
        "relative_geopotential_thickness_on_hybrid_levels": lambda q: (t, q, sp),
        "geopotential_on_hybrid_levels": lambda q: (t, q, zs, sp),
        "height_on_hybrid_levels": lambda q: (t, q, zs, sp),
    }[func]

    ref = getattr(_xr(), func)(*args(q1.broadcast_like(t)), CORE.A, CORE.B)
    chunks = {"y": 1, "x": 1}
    t, sp, zs = (_maybe_chunk(x, chunked, **chunks) for x in (t, sp, zs))
    res = getattr(_xr(), func)(*args(_maybe_chunk(q1, chunked)), CORE.A, CORE.B)

    assert res.dims == ref.dims
    assert chunked == (res.chunks is not None)
    np.testing.assert_allclose(res.compute().values, ref.values, rtol=1e-12)
    # the profile is not the same at all the points of the data
    t3, _, _, _ = _grid()
    q_col = np.array(CORE.q)[:, 0]
    q_ref = np.broadcast_to(q_col[:, None, None], t3.shape)
    _, _, sp2, zs2 = _grid()
    if func == "relative_geopotential_thickness_on_hybrid_levels":
        arr = _array().relative_geopotential_thickness_on_hybrid_levels(t3, q_ref, sp2, CORE.A, CORE.B)
    elif func == "geopotential_on_hybrid_levels":
        arr = _array().geopotential_on_hybrid_levels(t3, q_ref, zs2, sp2, CORE.A, CORE.B)
    else:
        arr = _array().height_on_hybrid_levels(t3, q_ref, zs2, sp2, CORE.A, CORE.B)
    np.testing.assert_allclose(res.compute().transpose("z", "y", "x").values, arr, rtol=1e-12)


@pytest.mark.parametrize("chunked", [False, True], ids=["eager", "dask"])
@pytest.mark.parametrize("dims", [("z", "y", "x"), ("y", "x", "z")])
def test_thickness_from_alpha_delta_1d_partners_equal_broadcast(dims, chunked):
    t, q, _, _ = _grid_arrays(dims)
    alpha, delta = _alpha_delta()
    alpha = _da(alpha, ("z", "y", "x")).transpose(*dims)
    delta = _da(delta, ("z", "y", "x")).transpose(*dims)
    q1, alpha1, delta1 = (x.isel(y=0, x=0, drop=True) for x in (q, alpha, delta))

    ref = _xr().relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta(
        t, q1.broadcast_like(t), alpha1.broadcast_like(t), delta1.broadcast_like(t)
    )
    res = _xr().relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta(
        _maybe_chunk(t, chunked, y=1), _maybe_chunk(q1, chunked), alpha1, _maybe_chunk(delta1, chunked)
    )

    assert res.dims == ref.dims
    assert chunked == (res.chunks is not None)
    np.testing.assert_allclose(res.compute().values, ref.values, rtol=1e-12)


@pytest.mark.parametrize("chunked", [False, True], ids=["eager", "dask"])
def test_profile_1d_data_and_scalar_surface(chunked):
    """Profiles on a single column with surface fields given as numbers."""
    t, q, sp, zs = _columns()
    t1 = _maybe_chunk(_da(t[:, 0], ("z",)), chunked)
    q1 = _maybe_chunk(_da(q[:, 0], ("z",)), chunked)
    res = _xr().height_on_hybrid_levels(t1, q1, float(zs[0]), float(sp[0]), CORE.A, CORE.B)
    ref = _array().height_on_hybrid_levels(t[:, 0], q[:, 0], zs[0], sp[0], CORE.A, CORE.B)
    np.testing.assert_allclose(res.compute().values, ref, rtol=1e-12)


# -----------------------------------------------------------------------------
# errors
# -----------------------------------------------------------------------------


def _profile_inputs():
    t, q, sp, zs = _grid_arrays(("z", "y", "x"))
    return t, q, sp, zs


def _call(func, t, q, sp, zs, A, B, **kwargs):
    xr_mod = _xr()
    if func == "pressure":
        return xr_mod.pressure_on_hybrid_levels(sp, A, B, **kwargs)
    if func == "thickness":
        return xr_mod.relative_geopotential_thickness_on_hybrid_levels(t, q, sp, A, B, **kwargs)
    if func == "geopotential":
        return xr_mod.geopotential_on_hybrid_levels(t, q, zs, sp, A, B, **kwargs)
    return xr_mod.height_on_hybrid_levels(t, q, zs, sp, A, B, **kwargs)


FUNCS = ["pressure", "thickness", "geopotential", "height"]


@pytest.mark.parametrize("func", FUNCS)
@pytest.mark.parametrize("ab", [(None, None), (CORE.A, None), (None, CORE.B)])
def test_error_missing_coefficients(func, ab):
    with pytest.raises(ValueError, match='"A" and "B" coefficients must be provided'):
        _call(func, *_profile_inputs(), *ab)


@pytest.mark.parametrize("func", FUNCS)
def test_error_coefficients_required_arguments(func):
    """A and B have no default."""
    t, q, sp, zs = _profile_inputs()
    xr_mod = _xr()
    with pytest.raises(TypeError):
        if func == "pressure":
            xr_mod.pressure_on_hybrid_levels(sp)
        elif func == "thickness":
            xr_mod.relative_geopotential_thickness_on_hybrid_levels(t, q, sp)
        elif func == "geopotential":
            xr_mod.geopotential_on_hybrid_levels(t, q, zs, sp)
        else:
            xr_mod.height_on_hybrid_levels(t, q, zs, sp)


@pytest.mark.parametrize("func", FUNCS)
def test_error_coefficients_different_size(func):
    with pytest.raises(ValueError, match="same size"):
        _call(func, *_profile_inputs(), CORE.A, CORE.B[:-1])


@pytest.mark.parametrize("func", FUNCS)
def test_error_coefficients_not_1d(func):
    with pytest.raises(ValueError, match="must be 1D"):
        _call(func, *_profile_inputs(), np.array(CORE.A)[None, :], np.array(CORE.B)[None, :])


@pytest.mark.parametrize("func", FUNCS)
def test_error_alpha_top(func):
    with pytest.raises(ValueError, match="alpha_top"):
        _call(func, *_profile_inputs(), CORE.A, CORE.B, alpha_top="wrong")


def test_error_pressure_output():
    sp = _profile_inputs()[2]
    with pytest.raises(ValueError, match="Unknown output type"):
        _xr().pressure_on_hybrid_levels(sp, CORE.A, CORE.B, output="wrong")
    with pytest.raises(ValueError, match="cannot be used on its own"):
        _xr().pressure_on_hybrid_levels(sp, CORE.A, CORE.B, output="level")
    with pytest.raises(ValueError, match="At least one output"):
        _xr().pressure_on_hybrid_levels(sp, CORE.A, CORE.B, output=[])


def test_error_pressure_levels():
    sp = _profile_inputs()[2]
    with pytest.raises(ValueError, match="exceeds"):
        _xr().pressure_on_hybrid_levels(sp, CORE.A, CORE.B, levels=[136, 137, 138])
    with pytest.raises(ValueError, match="contiguous"):
        _xr().pressure_on_hybrid_levels(sp, CORE.A, CORE.B, levels=[1, 3, 2])
    with pytest.raises(ValueError, match="starts at 1"):
        _xr().pressure_on_hybrid_levels(sp, CORE.A, CORE.B, levels=[0, 1])


def test_error_pressure_errors_are_eager_with_dask():
    pytest.importorskip("dask.array")
    sp = _profile_inputs()[2].chunk({"y": 1})
    with pytest.raises(ValueError, match="contiguous"):
        _xr().pressure_on_hybrid_levels(sp, CORE.A, CORE.B, levels=[1, 3, 2])


def test_error_pressure_sp_type():
    with pytest.raises(TypeError, match='"sp"'):
        _xr().pressure_on_hybrid_levels(np.array(CORE.p_surf), CORE.A, CORE.B)


@pytest.mark.parametrize("dim", ["z", "z_half"])
def test_error_pressure_sp_has_vertical_dim(dim):
    sp = _da(CORE.p_surf, (dim,))
    with pytest.raises(ValueError, match="must not have the dimension"):
        _xr().pressure_on_hybrid_levels(sp, CORE.A, CORE.B)


@pytest.mark.parametrize("func", ["thickness", "geopotential", "height"])
def test_error_missing_vertical_dim(func):
    t, q, sp, zs = _profile_inputs()
    with pytest.raises(ValueError, match='Vertical dimension "level"'):
        _call(func, t, q, sp, zs, CORE.A, CORE.B, vertical_dim="level")


@pytest.mark.parametrize("func", ["thickness", "geopotential", "height"])
def test_error_t_not_dataarray(func):
    t, q, sp, zs = _profile_inputs()
    with pytest.raises(TypeError, match="xarray.DataArray"):
        _call(func, t.values, q, sp, zs, CORE.A, CORE.B)


@pytest.mark.parametrize("func", ["thickness", "geopotential", "height"])
def test_error_q_not_dataarray(func):
    t, q, sp, zs = _profile_inputs()
    with pytest.raises(TypeError, match='"q"'):
        _call(func, t, q.values, sp, zs, CORE.A, CORE.B)


@pytest.mark.parametrize("func", ["thickness", "geopotential", "height"])
def test_error_q_wrong_number_of_levels(func):
    t, q, sp, zs = _profile_inputs()
    with pytest.raises(ValueError, match='"q"'):
        _call(func, t, q.isel(z=slice(1, None)), sp, zs, CORE.A, CORE.B)


@pytest.mark.parametrize("func", ["thickness", "geopotential", "height"])
def test_error_q_without_vertical_dim(func):
    t, q, sp, zs = _profile_inputs()
    with pytest.raises(ValueError, match="vertical dimension"):
        _call(func, t, q.isel(z=0, drop=True), sp, zs, CORE.A, CORE.B)


@pytest.mark.parametrize("func", ["thickness", "geopotential", "height"])
def test_error_sp_with_vertical_dim(func):
    t, q, sp, zs = _profile_inputs()
    bad = _da(np.ones(NLEV), ("z",))
    with pytest.raises(ValueError, match='"sp" must not have the vertical dimension'):
        _call(func, t, q, bad, zs, CORE.A, CORE.B)


@pytest.mark.parametrize("func", ["thickness", "geopotential", "height"])
def test_error_sp_dims_not_in_data(func):
    t, q, sp, zs = _profile_inputs()
    bad = _da(np.ones(3), ("other",))
    with pytest.raises(ValueError, match="must be dimensions of"):
        _call(func, t, q, bad, zs, CORE.A, CORE.B)


@pytest.mark.parametrize("func", ["thickness", "geopotential", "height"])
def test_error_sp_type(func):
    t, q, sp, zs = _profile_inputs()
    with pytest.raises(TypeError, match='"sp"'):
        _call(func, t, q, sp.values, zs, CORE.A, CORE.B)


@pytest.mark.parametrize("func", ["thickness", "geopotential", "height"])
def test_error_sp_missing(func):
    t, q, sp, zs = _profile_inputs()
    with pytest.raises(ValueError, match='"sp" must be provided'):
        _call(func, t, q, None, zs, CORE.A, CORE.B)


@pytest.mark.parametrize("func", ["geopotential", "height"])
def test_error_zs_missing(func):
    t, q, sp, zs = _profile_inputs()
    with pytest.raises(ValueError, match='"zs" must be provided'):
        _call(func, t, q, sp, None, CORE.A, CORE.B)


@pytest.mark.parametrize("func", ["thickness", "geopotential", "height"])
def test_error_more_levels_than_coefficients(func):
    t, q, sp, zs = _profile_inputs()
    with pytest.raises(ValueError):
        _call(func, t, q, sp, zs, CORE.A[:100], CORE.B[:100])


def test_error_height_type_and_reference():
    t, q, sp, zs = _profile_inputs()
    with pytest.raises(ValueError, match="h_type"):
        _xr().height_on_hybrid_levels(t, q, zs, sp, CORE.A, CORE.B, h_type="wrong")
    with pytest.raises(ValueError, match="h_reference"):
        _xr().height_on_hybrid_levels(t, q, zs, sp, CORE.A, CORE.B, h_reference="wrong")


@pytest.mark.parametrize("h_type,h_reference", [("geometric", "ground"), ("geometric", "sea"), ("geopotential", "sea")])
def test_error_height_zs_needed(h_type, h_reference):
    t, q, sp, _ = _profile_inputs()
    with pytest.raises(ValueError, match='"zs" must be provided'):
        _xr().height_on_hybrid_levels(t, q, None, sp, CORE.A, CORE.B, h_type=h_type, h_reference=h_reference)


def test_error_from_alpha_delta_missing_profile():
    t, q, _, _ = _profile_inputs()
    alpha, delta = _alpha_delta()
    alpha = _da(alpha, ("z", "y", "x"))
    with pytest.raises(TypeError, match='"delta"'):
        _xr().relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta(t, q, alpha, None)


# -----------------------------------------------------------------------------
# exports
# -----------------------------------------------------------------------------


@pytest.mark.parametrize(
    "name",
    [
        "pressure_on_hybrid_levels",
        "relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta",
        "relative_geopotential_thickness_on_hybrid_levels",
        "geopotential_on_hybrid_levels",
        "height_on_hybrid_levels",
    ],
)
def test_exported(name):
    from earthkit.meteo.vertical.xarray import hybrid

    assert getattr(_xr(), name) is getattr(hybrid, name)


# -----------------------------------------------------------------------------
# CF auto-read of the coefficients from parametric vertical coordinates
# -----------------------------------------------------------------------------


def _cf():
    from earthkit.meteo.vertical.xarray import _cf

    return _cf


def _open_cf(name):
    import xarray as xr

    from earthkit.meteo.utils import testing

    return xr.open_dataset(testing.get_test_data(f"{name}.nc", "test-data"), decode_coords="all")


@pytest.mark.parametrize("name", ["parametric_hybrid_ap_137", "parametric_hybrid_a_p0"])
def test_pressure_on_hybrid_levels_cf_carrier(name):
    """A Dataset passed as "sp" carries the surface pressure and the A/B coefficients."""
    import xarray as xr

    ds = _open_cf(name)
    res = _xr().pressure_on_hybrid_levels(ds, None, None)
    cf = _cf().hybrid_coefficients(ds)
    ref = _xr().pressure_on_hybrid_levels(_cf().surface_pressure(ds), cf.A, cf.B)
    xr.testing.assert_allclose(res, ref)


def test_pressure_on_hybrid_levels_carrier_explicit_priority():
    """Coefficients passed explicitly are not overwritten by the ones of the Dataset."""
    import xarray as xr

    ds = _open_cf("parametric_sigma")
    cf = _cf().hybrid_coefficients(ds)
    res = _xr().pressure_on_hybrid_levels(ds, cf.A, cf.B)
    ref = _xr().pressure_on_hybrid_levels(_cf().surface_pressure(ds), cf.A, cf.B)
    xr.testing.assert_allclose(res, ref)


@pytest.mark.parametrize("func", ["thickness", "geopotential", "height"])
def test_cf_dataarray_without_half_levels(func):
    """A DataArray carries no half levels: the read raises, pointing to the parametric functions."""
    ds = _open_cf("parametric_sigma")
    t = ds.t
    q = ds.t * 1e-3
    fns = _xr()
    with pytest.raises(ValueError, match="only defines its terms at the full levels") as info:
        if func == "thickness":
            fns.relative_geopotential_thickness_on_hybrid_levels(t, q, ds.ps, None, None)
        elif func == "geopotential":
            fns.geopotential_on_hybrid_levels(t, q, 0.0, ds.ps, None, None)
        else:
            fns.height_on_hybrid_levels(t, q, 0.0, ds.ps, None, None)
    assert "pressure_on_parametric_levels" in str(info.value)
    assert "height_on_parametric_levels" in str(info.value)


def test_cf_non_hybrid_coordinate_names_parametric_functions():
    """A sleve coordinate is not of the form p = A + B * ps: the error names the parametric functions."""
    ds = _open_cf("parametric_sleve")
    with pytest.raises(ValueError, match="p = A \\+ B \\* ps") as info:
        _xr().height_on_hybrid_levels(ds.t, ds.t, 0.0, 1e5, None, None)
    assert "height_on_parametric_levels" in str(info.value)
