# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

import datetime

import numpy as np
import pytest

from earthkit.meteo.utils import testing
from earthkit.meteo.utils.testing import NO_EKD

np.set_printoptions(formatter={"float_kind": "{:.15f}".format})
pytestmark = pytest.mark.skipif(NO_EKD, reason="EKD is not installed")

SHAPE = (2, 3)


def _get_fieldlist(name):
    import earthkit.data as ekd

    path = testing.get_test_data(name, "test-data")
    return ekd.from_source("file", path).to_fieldlist()


def _field(values, variable, units, level, level_type, member=None, base_datetime=None, step=None):
    from earthkit.data import Field

    kwargs = {}
    if member is not None:
        kwargs["ensemble"] = {"member": member}
    if base_datetime is not None or step is not None:
        time = {}
        if base_datetime is not None:
            time["base_datetime"] = base_datetime
        if step is not None:
            time["step"] = step
        kwargs["time"] = time

    return Field.from_components(
        values=np.asarray(values, dtype=float),
        parameter={"variable": variable, "units": units},
        vertical={"level": level, "level_type": level_type},
        **kwargs,
    )


def _column(values, levels, variable="q", units="K", level_type="height_above_ground_level", **kwargs):
    r"""Build a column FieldList: one field per level, with the same parameter and metadata."""
    from earthkit.data import FieldList

    return FieldList.from_fields([
        _field(v, variable, units, level, level_type, **kwargs) for v, level in zip(values, levels)
    ])


def _profile(values, levels, level_type, variable="pres", units="Pa", shape=SHAPE, **kwargs):
    r"""Build a profile FieldList: one field per level, each of them constant over the grid."""
    from earthkit.data import FieldList

    values = np.asarray(values, dtype=float)[:, None, None] * np.ones(shape)
    return FieldList.from_fields([
        _field(v, variable, units, level, level_type, **kwargs) for v, level in zip(values, levels)
    ])


def _fl(fields):
    from earthkit.data import FieldList

    return FieldList.from_fields(list(fields))


def _check_integral(out, variable, units, shape=None, template=None):
    from earthkit.data import FieldList
    from earthkit.utils.units import Units

    assert isinstance(out, FieldList)
    assert len(out) == 1

    field = out[0]
    assert field.get("parameter.variable") == variable
    assert field.get("vertical.level_type") == "entire_atmosphere"
    assert field.get("vertical.level") == 0
    assert Units.from_any(field.get("parameter.units")) == Units.from_any(units)
    if shape is not None:
        assert field.shape == shape

    if template is not None:
        # apart from the vertical coordinate and the units everything is copied
        assert field.get("parameter.long_name") == template.get("parameter.long_name")
        assert field.get("time.base_datetime") == template.get("time.base_datetime")
        assert field.get("time.step") == template.get("time.step")
        assert field.get("geography.grid_type") == template.get("geography.grid_type")


# --------------------------------------------------------------------------------------
# vertical_integral_pressure
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("sort_mode", [None, "ascending", "descending"])
def test_fieldlist_grib_vertical_integral_pressure_from_levels(sort_mode):
    import earthkit.meteo.vertical.array as array
    import earthkit.meteo.vertical.fieldlist as vertical
    from earthkit.meteo.utils.fieldlist import pressure_from_metadata

    fl = _get_fieldlist("tuv_pl.grib").sel({"parameter.variable": "t", "vertical.level_type": "pressure"})
    ref = fl.order_by({"vertical.level": "ascending"})
    if sort_mode is not None:
        fl = fl.order_by({"vertical.level": sort_mode})

    # the pressure is taken from the level metadata: hPa converted to Pa
    p = np.asarray(pressure_from_metadata(ref), dtype=float)
    np.testing.assert_allclose(p, [30000.0, 40000.0, 50000.0, 70000.0, 85000.0, 100000.0])
    expected = array.vertical_integral_pressure(ref.to_numpy(copy=False), p, vertical_dim=0)

    out = vertical.vertical_integral_pressure(fl)

    _check_integral(out, "t", "K kg m-2", ref[0].shape, template=ref[0])
    np.testing.assert_allclose(out.to_numpy(copy=False)[0], expected, atol=1e-8, rtol=1e-6)


def test_fieldlist_grib_vertical_integral_pressure_mixed_original_and_set_fields():
    from earthkit.data import FieldList

    import earthkit.meteo.vertical.fieldlist as vertical

    fl = _get_fieldlist("tuv_pl.grib")
    t = fl.sel({"parameter.variable": "t"})
    assert len(t) == 6
    ref = vertical.vertical_integral_pressure(t)
    assert len(ref) == 1

    def same_step(f):
        return f.set({"time.step": f.get("time.step")})

    # half of the levels are updated by Field.set: they stay in the same column
    mixed = FieldList.from_fields([same_step(f) if i % 2 else f for i, f in enumerate(t)])
    out = vertical.vertical_integral_pressure(mixed)
    assert len(out) == 1
    np.testing.assert_array_equal(out.to_numpy(copy=False), ref.to_numpy(copy=False))

    # the same for the pressure column: the u fields on the same levels stand for it (in hPa)
    p = fl.sel({"parameter.variable": "u"})
    expected = vertical.vertical_integral_pressure(t, p=p)
    p_mixed = FieldList.from_fields([same_step(f) if i % 2 == 0 else f for i, f in enumerate(p)])
    out = vertical.vertical_integral_pressure(mixed, p=p_mixed)
    assert len(out) == 1
    np.testing.assert_array_equal(out.to_numpy(copy=False), expected.to_numpy(copy=False))


def test_fieldlist_grib_vertical_integral_pressure_hybrid_interfaces_with_set_fields():
    from earthkit.data import FieldList

    import earthkit.meteo.vertical.fieldlist as vertical

    ds = _get_fieldlist("tq_ml137.grib2")
    sp = ds.sel({"parameter.variable": "lnsp", "vertical.level": 1})[0]
    sp = sp.set(values=np.exp(sp.values))
    p_half = vertical.pressure_on_hybrid_levels(sp, alpha_top="ifs", output="half")
    t = ds.sel({"parameter.variable": "t"})
    expected = vertical.vertical_integral_pressure(t, p=p_half)

    # some fields of p and of the data are updated again by Field.set
    p_mixed = FieldList.from_fields([
        f.set({"time.step": f.get("time.step")}) if i % 3 == 0 else f for i, f in enumerate(p_half)
    ])
    t_mixed = FieldList.from_fields([
        f.set({"time.step": f.get("time.step")}) if i % 2 == 0 else f for i, f in enumerate(t)
    ])
    out = vertical.vertical_integral_pressure(t_mixed, p=p_mixed)
    assert len(out) == 1
    np.testing.assert_array_equal(out.to_numpy(copy=False), expected.to_numpy(copy=False))


def test_fieldlist_grib_vertical_integral_pressure_p_from_fieldlist_same_levels():
    import earthkit.meteo.vertical.array as array
    import earthkit.meteo.vertical.fieldlist as vertical
    from earthkit.meteo.utils.fieldlist import pressure_from_metadata

    ds = _get_fieldlist("tuv_pl.grib")
    t = ds.sel({"parameter.variable": "t", "vertical.level_type": "pressure"})
    ref = t.order_by({"vertical.level": "ascending"})
    levels = np.asarray(ref.get("vertical.level"), dtype=float)

    p = _profile(levels * 100.0, levels, "pressure", shape=ref[0].shape)
    expected = array.vertical_integral_pressure(ref.to_numpy(copy=False), p.to_numpy(copy=False), vertical_dim=0)

    # both the data and the pressure profile are given in a shuffled order
    out = vertical.vertical_integral_pressure(ref[::-1], p=p[::-1])

    _check_integral(out, "t", "K kg m-2", ref[0].shape)
    np.testing.assert_allclose(out.to_numpy(copy=False)[0], expected, atol=1e-8, rtol=1e-6)

    # and it is the same as the result computed for the sorted input
    ordered = vertical.vertical_integral_pressure(ref, p=p)
    np.testing.assert_allclose(ordered.to_numpy(copy=False)[0], out.to_numpy(copy=False)[0], atol=1e-12, rtol=1e-12)

    # the pressure values are the ones of the metadata
    metadata_out = vertical.vertical_integral_pressure(ref)
    np.testing.assert_allclose(metadata_out.to_numpy(copy=False)[0], out.to_numpy(copy=False)[0], atol=1e-8, rtol=1e-6)
    assert np.allclose(np.asarray(pressure_from_metadata(ref), dtype=float), levels * 100.0)


@pytest.mark.parametrize("sort_mode", [None, "ascending", "descending"])
def test_fieldlist_grib_vertical_integral_pressure_hybrid_interfaces(sort_mode):
    import earthkit.meteo.vertical.array as array
    import earthkit.meteo.vertical.fieldlist as vertical

    ds = _get_fieldlist("tq_ml137.grib2")
    sp = ds.sel({"parameter.variable": "lnsp", "vertical.level": 1})[0]
    sp = sp.set(values=np.exp(sp.values))

    # N + 1 layer interfaces: the hybrid half-levels 0, ..., N
    p_half = vertical.pressure_on_hybrid_levels(sp, alpha_top="ifs", output="half")

    t = ds.sel({"parameter.variable": "t"})
    ref = t.order_by({"vertical.level": "ascending"})
    if sort_mode is not None:
        t = t.order_by({"vertical.level": sort_mode})

    assert len(p_half) == len(ref) + 1

    expected = array.vertical_integral_pressure(ref.to_numpy(copy=False), p_half.to_numpy(copy=False), vertical_dim=0)

    out = vertical.vertical_integral_pressure(t, p=p_half)

    _check_integral(out, "t", "K kg m-2", ref[0].shape, template=ref[0])
    np.testing.assert_allclose(out.to_numpy(copy=False)[0], expected, atol=1e-8, rtol=1e-6)


def test_fieldlist_grib_vertical_integral_pressure_hybrid_levels():
    import earthkit.meteo.vertical.array as array
    import earthkit.meteo.vertical.fieldlist as vertical

    ds = _get_fieldlist("tq_ml137.grib2")
    sp = ds.sel({"parameter.variable": "lnsp", "vertical.level": 1})[0]
    sp = sp.set(values=np.exp(sp.values))

    # N fields: the hybrid full-levels, i.e. the trapezoidal rule
    p_full = vertical.pressure_on_hybrid_levels(sp, alpha_top="ifs", output="full")
    t = ds.sel({"parameter.variable": "t"}).order_by({"vertical.level": "ascending"})

    expected = array.vertical_integral_pressure(t.to_numpy(copy=False), p_full.to_numpy(copy=False), vertical_dim=0)

    out = vertical.vertical_integral_pressure(t, p=p_full)

    _check_integral(out, "t", "K kg m-2", t[0].shape)
    np.testing.assert_allclose(out.to_numpy(copy=False)[0], expected, atol=1e-8, rtol=1e-6)

    # the interfaces and the full-levels define different columns
    p_half = vertical.pressure_on_hybrid_levels(sp, alpha_top="ifs", output="half")
    other = vertical.vertical_integral_pressure(t, p=p_half)
    assert not np.allclose(out.to_numpy(copy=False)[0], other.to_numpy(copy=False)[0])


def test_fieldlist_vertical_integral_pressure_field_input():
    import earthkit.meteo.vertical.array as array
    import earthkit.meteo.vertical.fieldlist as vertical

    # a single field with the two interfaces enclosing it is a valid column
    data = _column([np.arange(6, dtype=float).reshape(SHAPE)], [1], level_type="hybrid")
    p = _profile([50000.0, 100000.0], [0, 1], "hybrid")

    expected = array.vertical_integral_pressure(data.to_numpy(copy=False), p.to_numpy(copy=False), vertical_dim=0)

    out = vertical.vertical_integral_pressure(data[0], p=p)

    _check_integral(out, "q", "K kg m-2", SHAPE)
    np.testing.assert_allclose(out.to_numpy(copy=False)[0], expected, atol=1e-8, rtol=1e-6)


def test_fieldlist_vertical_integral_pressure_interfaces_of_several_parameters():
    from earthkit.data import FieldList

    import earthkit.meteo.vertical.array as array
    import earthkit.meteo.vertical.fieldlist as vertical

    levels = [1, 2, 3]
    data = _column([np.full(SHAPE, 1.0 + i) for i in range(len(levels))], levels, level_type="hybrid")

    # the interfaces may be built from several parameters: the surface pressure closes the column
    p = FieldList.from_fields([
        _field(np.full(SHAPE, 80000.0), "sp", "Pa", 0, "hybrid"),
        *_profile([70000.0, 50000.0, 30000.0], levels, "hybrid"),
    ])

    expected = array.vertical_integral_pressure(data.to_numpy(copy=False), p.to_numpy(copy=False), vertical_dim=0)

    out = vertical.vertical_integral_pressure(data, p=p)

    _check_integral(out, "q", "K kg m-2", SHAPE)
    np.testing.assert_allclose(out.to_numpy(copy=False)[0], expected, atol=1e-8, rtol=1e-6)


# --------------------------------------------------------------------------------------
# vertical_integral_height
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("level_type", ["height_above_ground_level", "height_above_mean_sea_level"])
@pytest.mark.parametrize("sort_mode", [None, "ascending", "descending"])
def test_fieldlist_vertical_integral_height_from_levels(level_type, sort_mode):
    import earthkit.meteo.vertical.array as array
    import earthkit.meteo.vertical.fieldlist as vertical

    levels = [0.0, 500.0, 1500.0, 5000.0]
    values = [np.full(SHAPE, 10.0 + 100.0 * lev) for lev in levels]
    data = _column(values, levels, level_type=level_type)
    ref = data.order_by({"vertical.level": "ascending"})
    if sort_mode is not None:
        data = data.order_by({"vertical.level": sort_mode})

    # the height is taken from the level metadata (m)
    expected = array.vertical_integral_height(ref.to_numpy(copy=False), np.asarray(levels, dtype=float), vertical_dim=0)

    out = vertical.vertical_integral_height(data)

    _check_integral(out, "q", "K m", SHAPE)
    np.testing.assert_allclose(out.to_numpy(copy=False)[0], expected, atol=1e-8, rtol=1e-6)


def test_fieldlist_vertical_integral_height_h_fieldlist_and_rho():
    import earthkit.meteo.vertical.array as array
    import earthkit.meteo.vertical.fieldlist as vertical

    levels = [0.0, 500.0, 1500.0]
    values = [np.full(SHAPE, 10.0 + 100.0 * lev) for lev in levels]
    data = _column(values, levels)

    # N + 1 interfaces enclosing the data levels
    h_levels = [-100.0, 250.0, 1000.0, 5000.0]
    h = _profile(h_levels, h_levels, "height_above_ground_level", variable="h", units="m")
    rho = _profile([1.0, 0.9, 0.8], levels, "height_above_ground_level", variable="rho", units="kg m-3")

    expected = array.vertical_integral_height(
        data.to_numpy(copy=False), h.to_numpy(copy=False), rho=rho.to_numpy(copy=False), vertical_dim=0
    )

    out = vertical.vertical_integral_height(data[::-1], h=h[::-1], rho=rho[::-1])

    _check_integral(out, "q", "K kg m-2", SHAPE)
    np.testing.assert_allclose(out.to_numpy(copy=False)[0], expected, atol=1e-8, rtol=1e-6)


def test_fieldlist_vertical_integral_height_h_fieldlist_same_levels():
    import earthkit.meteo.vertical.array as array
    import earthkit.meteo.vertical.fieldlist as vertical

    levels = [0.0, 500.0, 1500.0]
    values = [np.full(SHAPE, 10.0 + 100.0 * lev) for lev in levels]
    data = _column(values, levels)

    h = _profile(levels, levels, "height_above_ground_level", variable="h", units="m")

    expected = array.vertical_integral_height(data.to_numpy(copy=False), h.to_numpy(copy=False), vertical_dim=0)

    out = vertical.vertical_integral_height(data, h=h)

    _check_integral(out, "q", "K m", SHAPE)
    np.testing.assert_allclose(out.to_numpy(copy=False)[0], expected, atol=1e-8, rtol=1e-6)
    # the levels of the data are the same as the ones of the profile
    np.testing.assert_allclose(out.to_numpy(copy=False)[0], vertical.vertical_integral_height(data).to_numpy()[0])


def test_fieldlist_vertical_integral_height_rho_on_other_level_type():
    import earthkit.meteo.vertical.array as array
    import earthkit.meteo.vertical.fieldlist as vertical

    levels = [0.0, 500.0, 1500.0]
    values = [np.full(SHAPE, 10.0 + 100.0 * lev) for lev in levels]
    data = _column(values, levels)

    # the density does not need to be on the same level type as the data, only the levels match
    rho = _profile([1.0, 0.9, 0.8], levels, "hybrid", variable="rho", units="kg m-3")

    expected = array.vertical_integral_height(
        data.to_numpy(copy=False), np.asarray(levels, dtype=float), rho=rho.to_numpy(copy=False), vertical_dim=0
    )

    out = vertical.vertical_integral_height(data, rho=rho)

    _check_integral(out, "q", "K kg m-2", SHAPE)
    np.testing.assert_allclose(out.to_numpy(copy=False)[0], expected, atol=1e-8, rtol=1e-6)


# --------------------------------------------------------------------------------------
# Errors
# --------------------------------------------------------------------------------------


def test_fieldlist_vertical_integral_several_parameters():
    import earthkit.meteo.vertical.fieldlist as vertical

    ds = _get_fieldlist("tuv_pl.grib")
    t = ds.sel({"parameter.variable": "t", "vertical.level_type": "pressure"})
    u = ds.sel({"parameter.variable": "u", "vertical.level_type": "pressure"})

    # two parameters, with the levels in a shuffled order: one output field for each of them, in
    # the order the parameters first appear
    fl = _fl(list(u[::-1]) + list(t))
    out = vertical.vertical_integral_pressure(fl)
    assert len(out) == 2
    assert out.get("parameter.variable") == ["u", "t"]

    for i, ref in enumerate([u, t]):
        expected = vertical.vertical_integral_pressure(ref)
        assert len(expected) == 1
        np.testing.assert_allclose(out[i].to_numpy(), expected[0].to_numpy(), atol=1e-12, rtol=1e-12)


@pytest.mark.parametrize("field_kwargs", [{"base_datetime": "2024-01-02T12:00:00"}, {"step": 6}, {"member": 2}])
def test_fieldlist_vertical_integral_several_columns(field_kwargs):
    import earthkit.meteo.vertical.array as array
    import earthkit.meteo.vertical.fieldlist as vertical

    levels = [0.0, 500.0, 1500.0]
    kwargs = {"base_datetime": "2024-01-01T12:00:00", "step": 0, "member": 1}
    other_kwargs = {**kwargs, **field_kwargs}
    a = _column([np.full(SHAPE, 10.0 + 100.0 * lev) for lev in levels], levels, **kwargs)
    # the second column has other values and other levels
    levels_b = [0.0, 250.0, 500.0, 1500.0]
    b = _column([np.full(SHAPE, 3.0 + 7.0 * lev) for lev in levels_b], levels_b, **other_kwargs)

    out = vertical.vertical_integral_height(_fl(list(a) + list(b)))

    assert len(out) == 2
    for i, (col, lev) in enumerate([(a, levels), (b, levels_b)]):
        expected = array.vertical_integral_height(col.to_numpy(copy=False), np.asarray(lev), vertical_dim=0)
        np.testing.assert_allclose(out[i].to_numpy(), expected, atol=1e-8, rtol=1e-6)
        for key in ("time.base_datetime", "time.step", "ensemble.member"):
            assert out[i].get(key) == col[0].get(key)


def test_fieldlist_vertical_integral_duplicate_levels():
    import earthkit.meteo.vertical.fieldlist as vertical

    data = _column([np.zeros(SHAPE), np.ones(SHAPE)], [0.0, 0.0])

    with pytest.raises(ValueError, match="one field for each vertical level"):
        vertical.vertical_integral_height(data)


def test_fieldlist_vertical_integral_mixed_level_types():
    import earthkit.meteo.vertical.array as array
    import earthkit.meteo.vertical.fieldlist as vertical

    a = _column([np.zeros(SHAPE), np.ones(SHAPE)], [1, 2], level_type="height_above_ground_level")
    b = _column([np.zeros(SHAPE) + 2.0, np.ones(SHAPE) + 3.0], [1, 2], level_type="hybrid")
    mixed = _fl(list(a) + list(b))

    # the level type is part of the column identity: each type is a column. The heights are given
    # on the layer interfaces, a single profile for both
    h = _profile([0.0, 300.0, 1000.0], [0.0, 1.0, 2.0], "hybrid", variable="h", units="m")
    out = vertical.vertical_integral_height(mixed, h=h)
    assert len(out) == 2
    for i, col in enumerate([a, b]):
        expected = array.vertical_integral_height(col.to_numpy(copy=False), h.to_numpy(copy=False), vertical_dim=0)
        np.testing.assert_allclose(out[i].to_numpy(), expected, atol=1e-8, rtol=1e-6)

    # but a single level type is needed in each column defined by "column_keys"
    with pytest.raises(ValueError, match="single vertical level type"):
        vertical.vertical_integral_height(mixed, h=h, column_keys=["parameter.variable"])


def test_fieldlist_vertical_integral_pressure_no_p_on_hybrid_levels():
    import earthkit.meteo.vertical.fieldlist as vertical

    t = _get_fieldlist("tq_ml137.grib2").sel({"parameter.variable": "t"})

    with pytest.raises(ValueError, match="must be on pressure levels"):
        vertical.vertical_integral_pressure(t)


def test_fieldlist_vertical_integral_height_no_h_on_pressure_levels():
    import earthkit.meteo.vertical.fieldlist as vertical

    t = _get_fieldlist("tuv_pl.grib").sel({"parameter.variable": "t", "vertical.level_type": "pressure"})

    with pytest.raises(ValueError, match="height_above_ground_level or height_above_mean_sea_level"):
        vertical.vertical_integral_height(t)


@pytest.mark.parametrize(
    "p_levels,p_values",
    [
        ([1.0], [100000.0]),
        ([1.0, 2.0], [100000.0, 90000.0]),
        ([0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0], [100000.0] * 9),
    ],
)
def test_fieldlist_vertical_integral_pressure_wrong_number_of_p_fields(p_levels, p_values):
    import earthkit.meteo.vertical.fieldlist as vertical

    data = _column([np.zeros(SHAPE) + i for i in range(3)], [1.0, 2.0, 3.0], level_type="hybrid")
    p = _profile(p_values, p_levels, "hybrid")

    with pytest.raises(ValueError, match=r'"p" must contain 3 \(on the data levels\) or 4 \(on the layer interfaces\)'):
        vertical.vertical_integral_pressure(data, p=p)


def test_fieldlist_vertical_integral_pressure_p_levels_do_not_match():
    import earthkit.meteo.vertical.fieldlist as vertical

    data = _column([np.zeros(SHAPE) + i for i in range(3)], [1.0, 2.0, 3.0], level_type="hybrid")
    p = _profile([100000.0, 90000.0, 80000.0], [1.0, 2.0, 4.0], "hybrid")

    with pytest.raises(ValueError, match=r'Levels of "p" and "data" do not match'):
        vertical.vertical_integral_pressure(data, p=p)


def test_fieldlist_vertical_integral_height_rho_levels_do_not_match():
    import earthkit.meteo.vertical.fieldlist as vertical

    data = _column([np.zeros(SHAPE) + i for i in range(3)], [0.0, 500.0, 1500.0])
    rho = _profile([1.0, 0.9, 0.8], [0.0, 500.0, 1000.0], "hybrid", variable="rho", units="kg m-3")

    with pytest.raises(ValueError, match=r'Levels of "rho" and "data" do not match'):
        vertical.vertical_integral_height(data, rho=rho)


def test_fieldlist_vertical_integral_rho_on_interfaces():
    import earthkit.meteo.vertical.fieldlist as vertical

    data = _column([np.zeros(SHAPE) + i for i in range(3)], [0.0, 500.0, 1500.0])

    # rho is only allowed on the data levels
    rho = _profile([1.0, 0.9, 0.8, 0.7], [-100.0, 250.0, 1000.0, 5000.0], "hybrid", variable="rho", units="kg m-3")

    with pytest.raises(ValueError, match=r'"rho" must contain 3 fields'):
        vertical.vertical_integral_height(data, rho=rho)


def test_fieldlist_vertical_integral_not_a_fieldlist():
    from earthkit.data import FieldList

    import earthkit.meteo.vertical.fieldlist as vertical

    with pytest.raises(ValueError, match="must be a FieldList"):
        vertical.vertical_integral_pressure(np.zeros((3, *SHAPE)))

    with pytest.raises(ValueError, match="must be a FieldList"):
        vertical.vertical_integral_height(np.zeros((3, *SHAPE)))

    with pytest.raises(ValueError, match="at least one field"):
        vertical.vertical_integral_height(FieldList.from_fields([]))

    data = _column([np.zeros(SHAPE) + i for i in range(3)], [0.0, 500.0, 1500.0])
    with pytest.raises(ValueError, match="must be a FieldList"):
        vertical.vertical_integral_height(data, h=[0.0, 500.0, 1500.0])


def test_fieldlist_vertical_integral_single_level_needs_interfaces():
    import earthkit.meteo.vertical.fieldlist as vertical

    data = _column([np.zeros(SHAPE)], [1.0], level_type="hybrid")

    # a single level cannot be integrated with the trapezoidal rule
    with pytest.raises(ValueError, match="At least two levels"):
        vertical.vertical_integral_pressure(data, p=_profile([100000.0], [1.0], "hybrid"))


# --------------------------------------------------------------------------------------
# many columns
# --------------------------------------------------------------------------------------

HOURS = datetime.timedelta(hours=1)


def _pl_columns():
    """Return t and u on pressure levels, for 2 steps and 2 members, in a shuffled order.

    The fields of a column have its own values, so the columns cannot be mixed up.
    """
    ds = _get_fieldlist("tuv_pl.grib").sel({"vertical.level_type": "pressure"})
    fields = []
    k = 0
    for variable in ("t", "u"):
        for step in (0, 6):
            for member in (1, 2):
                k += 1
                for f in ds.sel({"parameter.variable": variable}):
                    fields.append(
                        f.set({
                            "time.step": step * HOURS,
                            "ensemble.member": member,
                            "values": f.values * (1.0 + 0.1 * k),
                        })
                    )
    order = np.random.default_rng(42).permutation(len(fields))
    return [fields[i] for i in order]


def _by_column(fields, keys=("parameter.variable", "time.step", "ensemble.member")):
    """Group fields by the values of ``keys``, in order of first appearance."""
    groups = {}
    for f in fields:
        groups.setdefault(tuple(f.get(k) for k in keys), []).append(f)
    return groups


def test_fieldlist_vertical_integral_pressure_many_columns_p_from_metadata():
    import earthkit.meteo.vertical.fieldlist as vertical

    fields = _pl_columns()
    groups = _by_column(fields)
    assert len(groups) == 8

    out = vertical.vertical_integral_pressure(_fl(fields))

    # one field for each column, in order of first appearance
    assert len(out) == 8
    for f, (key, col) in zip(out, groups.items()):
        expected = vertical.vertical_integral_pressure(_fl(col))
        assert len(expected) == 1
        np.testing.assert_allclose(f.to_numpy(), expected[0].to_numpy(), atol=1e-12, rtol=1e-12)
        # the metadata is the one of the column
        assert (f.get("parameter.variable"), f.get("time.step"), f.get("ensemble.member")) == key
        assert f.get("time.base_datetime") == col[0].get("time.base_datetime")
        assert f.get("vertical.level_type") == "entire_atmosphere"
        assert f.get("vertical.level") == 0
        assert f.shape == col[0].shape
    # the columns are really different
    assert len({float(np.mean(f.to_numpy())) for f in out}) == 8


def test_fieldlist_vertical_integral_column_keys():
    import earthkit.meteo.vertical.fieldlist as vertical

    ds = _get_fieldlist("tuv_pl.grib").sel({"parameter.variable": "t", "vertical.level_type": "pressure"})
    full = vertical.vertical_integral_pressure(ds)

    # two sets of levels with different members: two columns by default...
    low = [f.set({"ensemble.member": 1}) for f in ds if f.get("vertical.level") >= 700]
    high = [f.set({"ensemble.member": 2}) for f in ds if f.get("vertical.level") < 700]
    fl = _fl(low + high)
    assert len(vertical.vertical_integral_pressure(fl)) == 2

    # ... and one when only the parameter defines the column
    out = vertical.vertical_integral_pressure(fl, column_keys=["parameter.variable"])
    assert len(out) == 1
    np.testing.assert_allclose(out[0].to_numpy(), full[0].to_numpy(), atol=1e-12, rtol=1e-12)

    # with the time and the member as keys they are different columns again
    out = vertical.vertical_integral_pressure(fl, column_keys=["ensemble.member"])
    assert len(out) == 2

    # a vertical key does not define a column
    with pytest.raises(ValueError, match="vertical key"):
        vertical.vertical_integral_pressure(fl, column_keys=["vertical.level"])
    with pytest.raises(ValueError, match="vertical key"):
        vertical.vertical_integral_height(fl, column_keys=["typeOfLevel"])


def test_fieldlist_vertical_integral_column_keys_p_and_h():
    import earthkit.meteo.vertical.array as array
    import earthkit.meteo.vertical.fieldlist as vertical

    levels = [0.0, 500.0, 1500.0]
    # a column for each of the steps; the member is different in all the fields, so it is
    # only a column key when it is asked for
    data = []
    for step in (0, 6):
        for i, lev in enumerate(levels):
            data.append(
                _field(
                    np.full(SHAPE, 10.0 + step + lev), "q", "K", lev, "height_above_ground_level", member=10 * step + i,
                    base_datetime="2024-01-01T12:00:00", step=step,
                )
            )  # fmt: skip
    h = _fl(
        _profile(np.asarray(levels) + 100.0 * step, levels, "height_above_ground_level", "h", "m",
                 member=7, base_datetime="2024-01-01T12:00:00", step=step)[i]
        for step in (0, 6) for i in range(3)
    )  # fmt: skip

    out = vertical.vertical_integral_height(_fl(data), h=h, column_keys=["time.step"])
    assert len(out) == 2
    for i, step in enumerate((0, 6)):
        col = _fl(data[3 * i : 3 * i + 3])
        expected = array.vertical_integral_height(
            col.to_numpy(copy=False), np.asarray(levels) + 100.0 * step, vertical_dim=0
        )
        np.testing.assert_allclose(out[i].to_numpy(), expected, atol=1e-8, rtol=1e-6)

    # by default the members make every field a column of its own, and the member of h differs
    with pytest.raises(ValueError, match="has no matching column"):
        vertical.vertical_integral_height(_fl(data), h=h)


def _hybrid_pressure(steps):
    """Return t and q on the hybrid levels, for the steps, and the p half levels of each step."""
    import earthkit.meteo.vertical.fieldlist as vertical

    ds = _get_fieldlist("tq_ml137.grib2")
    sp = ds.sel({"parameter.variable": "lnsp", "vertical.level": 1})[0]
    sp = sp.set(values=np.exp(sp.values))
    tq = ds.sel({"parameter.variable": ["t", "q"]})

    data = []
    p_half = {}
    for i, step in enumerate(steps):
        # the hybrid coefficients are read from the GRIB message: the step is set on the result
        p = vertical.pressure_on_hybrid_levels(
            sp.set(values=sp.values * (1.0 + 0.01 * i)), alpha_top="ifs", output="half"
        )
        p_half[step] = _fl(f.set({"time.step": step * HOURS}) for f in p)
        data += [f.set({"time.step": step * HOURS, "values": f.values * (1.0 + 0.5 * i)}) for f in tq]
    return data, p_half


def test_fieldlist_vertical_integral_pressure_hybrid_many_columns():
    import earthkit.meteo.vertical.array as array
    import earthkit.meteo.vertical.fieldlist as vertical

    steps = (0, 6, 12)
    data, p_half = _hybrid_pressure(steps)
    groups = _by_column(data, ("parameter.variable", "time.step"))
    assert len(groups) == 6

    # one p column of interfaces for each step
    p = _fl(f for step in steps for f in p_half[step])
    out = vertical.vertical_integral_pressure(_fl(data), p=p)

    assert len(out) == 6
    for f, ((variable, step), col) in zip(out, groups.items()):
        col = _fl(col).order_by({"vertical.level": "ascending"})
        expected = array.vertical_integral_pressure(
            col.to_numpy(copy=False), p_half[step // HOURS].to_numpy(copy=False), vertical_dim=0
        )
        np.testing.assert_allclose(f.to_numpy(), expected, atol=1e-8, rtol=1e-6)
        assert f.get("parameter.variable") == variable
        assert f.get("time.step") == step
        assert f.shape == col[0].shape

    # the pressure of the steps is different
    assert not np.allclose(out[0].to_numpy(), out[2].to_numpy() / 1.5, rtol=1e-3)

    # a single p column is used for all the columns
    out_one = vertical.vertical_integral_pressure(_fl(data), p=p_half[0])
    assert len(out_one) == 6
    for f, (_, col) in zip(out_one, groups.items()):
        col = _fl(col).order_by({"vertical.level": "ascending"})
        expected = array.vertical_integral_pressure(
            col.to_numpy(copy=False), p_half[0].to_numpy(copy=False), vertical_dim=0
        )
        np.testing.assert_allclose(f.to_numpy(), expected, atol=1e-8, rtol=1e-6)

    # the step 12 has no pressure
    p_missing = _fl(f for step in steps[:2] for f in p_half[step])
    with pytest.raises(ValueError, match=r"time.step=12:00:00.*has no matching column"):
        vertical.vertical_integral_pressure(_fl(data), p=p_missing)


def test_fieldlist_vertical_integral_height_many_columns_h_and_rho():
    import earthkit.meteo.vertical.array as array
    import earthkit.meteo.vertical.fieldlist as vertical

    levels = [0.0, 500.0, 1500.0]
    h_levels = [-100.0, 250.0, 1000.0, 5000.0]
    base = "2024-01-01T12:00:00"
    data, h, rho, expected = [], [], [], []
    for step, member in [(0, 1), (6, 1), (0, 2)]:
        kwargs = {"base_datetime": base, "step": step, "member": member}
        scale = 1.0 + step + member
        values = [np.full(SHAPE, scale * (10.0 + lev)) for lev in levels]
        h_values = np.asarray(h_levels) * scale
        rho_values = np.asarray([1.0, 0.9, 0.8]) * scale
        data += list(_column(values, levels, **kwargs))
        h += list(_profile(h_values, h_levels, "height_above_ground_level", "h", "m", **kwargs))
        rho += list(_profile(rho_values, levels, "height_above_ground_level", "rho", "kg m-3", **kwargs))
        expected.append(
            array.vertical_integral_height(
                np.asarray(values), h_values[:, None, None] * np.ones(SHAPE),
                rho=rho_values[:, None, None] * np.ones(SHAPE), vertical_dim=0,
            )
        )  # fmt: skip

    # all the three are in a shuffled order
    rng = np.random.default_rng(3)
    data_s = [data[i] for i in rng.permutation(len(data))]
    h_s = [h[i] for i in rng.permutation(len(h))]
    rho_s = [rho[i] for i in rng.permutation(len(rho))]
    out = vertical.vertical_integral_height(_fl(data_s), h=_fl(h_s), rho=_fl(rho_s))

    names = _by_column(data_s, ("time.step", "ensemble.member"))
    expected = {k: v for k, v in zip(_by_column(data, ("time.step", "ensemble.member")), expected)}
    assert len(out) == 3
    for f, key in zip(out, names):
        np.testing.assert_allclose(f.to_numpy(), expected[key], atol=1e-8, rtol=1e-6)
        assert (f.get("time.step"), f.get("ensemble.member")) == key
        assert f.get("parameter.variable") == "q"

    # a rho column that does not match any data column
    rho_wrong = _fl(rho[:6])
    with pytest.raises(ValueError, match=r'"rho" holds 2 columns.*has no matching column'):
        vertical.vertical_integral_height(_fl(data), h=_fl(h), rho=rho_wrong)

    # a single rho column is used for all the columns
    rho_one = _fl(rho[:3])
    out = vertical.vertical_integral_height(_fl(data), h=_fl(h), rho=rho_one)
    assert len(out) == 3
    ref = vertical.vertical_integral_height(_fl(data[:3]), h=_fl(h[:4]), rho=rho_one)
    np.testing.assert_allclose(out[0].to_numpy(), ref[0].to_numpy(), atol=1e-12, rtol=1e-12)


def test_fieldlist_vertical_integral_mismatched_coordinate_column():
    import earthkit.meteo.vertical.fieldlist as vertical

    levels = [1.0, 2.0, 3.0]
    data = []
    p = []
    base = "2024-01-01T12:00:00"
    for step in (0, 6):
        data += list(
            _column([np.zeros(SHAPE) + i for i in range(3)], levels, level_type="hybrid", base_datetime=base, step=step)
        )
        p += list(_profile([100000.0, 90000.0, 80000.0], levels, "hybrid", base_datetime=base, step=step))
    data, p = _fl(data), _fl(p)

    assert len(vertical.vertical_integral_pressure(data, p=p)) == 2

    # the pressure of another step only
    with pytest.raises(ValueError, match=r'"p" holds 2 columns.*has no matching column'):
        vertical.vertical_integral_pressure(
            data, p=_fl(list(p[:3]) + list(_profile([1.0] * 3, levels, "hybrid", base_datetime=base, step=12)))
        )

    # one of the columns of p has other levels
    bad = _fl(
        list(p[:3])
        + list(_profile([100000.0, 90000.0, 80000.0], [1.0, 2.0, 4.0], "hybrid", base_datetime=base, step=6))
    )
    with pytest.raises(ValueError, match=r'Levels of "p" and "data" do not match.*data column'):
        vertical.vertical_integral_pressure(data, p=bad)

    # one of the columns of p has the wrong number of levels
    bad = _fl(list(p[:3]) + list(p[3:5]))
    with pytest.raises(ValueError, match=r'"p" must contain 3 \(on the data levels\) or 4.*Found 2'):
        vertical.vertical_integral_pressure(data, p=bad)


def test_fieldlist_vertical_integral_columns_differing_in_a_mars_key():
    import earthkit.meteo.vertical.fieldlist as vertical

    ds = _get_fieldlist("tuv_pl.grib").sel({"parameter.variable": "t", "vertical.level_type": "pressure"})
    a = [f.set({"metadata.expver": "0001"}) for f in ds]
    b = [f.set({"metadata.expver": "xxxx", "values": f.values * 2.0}) for f in ds]

    # the columns have the same levels and differ only in the experiment
    out = vertical.vertical_integral_pressure(_fl(a + b))
    assert len(out) == 2
    ref = vertical.vertical_integral_pressure(ds)
    np.testing.assert_allclose(out[0].to_numpy(), ref[0].to_numpy(), atol=1e-12, rtol=1e-12)
    np.testing.assert_allclose(out[1].to_numpy(), 2.0 * ref[0].to_numpy(), atol=1e-8, rtol=1e-6)

    # without the experiment in the columns the levels are duplicated and the message says why
    with pytest.raises(ValueError, match=r"differ in:.*expver.*column_keys"):
        vertical.vertical_integral_pressure(_fl(a + b), column_keys=["parameter.variable"])


# --------------------------------------------------------------------------------------
# units of the result
# --------------------------------------------------------------------------------------


def _assert_units(field, expected):
    """Check the parameter units of the result field against ``expected``."""
    from earthkit.utils.units import Units

    assert Units.from_any(field.get("parameter.units")) == Units.from_any(expected)


def test_fieldlist_vertical_integral_units_unknown_input():
    import earthkit.meteo.vertical.fieldlist as vertical

    levels = [0.0, 500.0, 1500.0]
    values = [np.full(SHAPE, 10.0 + 100.0 * lev) for lev in levels]

    # "unknown" is how earthkit-data marks the units it cannot resolve. The units of the
    # result stay unknown: they are neither kept as they were nor mixed with the ones of
    # the integral, which would give a meaningless "unknown*kg*m^-2".
    data = _column(values, levels, units="unknown")

    _assert_units(vertical.vertical_integral_height(data)[0], "unknown")
    rho = _profile([1.0, 0.9, 0.8], levels, "hybrid", variable="rho")
    _assert_units(vertical.vertical_integral_height(data, rho=rho)[0], "unknown")

    p = _profile((np.asarray(levels) * 100.0).tolist(), levels, "hybrid", variable="pres", units="Pa")
    _assert_units(vertical.vertical_integral_pressure(data, p=p)[0], "unknown")

    # the values do not depend on the units
    out = vertical.vertical_integral_height(data)
    ref = vertical.vertical_integral_height(_column(values, levels))
    np.testing.assert_allclose(out.to_numpy(copy=False), ref.to_numpy(copy=False), rtol=1e-12)


def test_fieldlist_vertical_integral_units_missing():
    from earthkit.utils.units import Units

    import earthkit.meteo.vertical.fieldlist as vertical

    levels = [0.0, 500.0, 1500.0]
    values = [np.full(SHAPE, 10.0 + 100.0 * lev) for lev in levels]

    # earthkit-data parses the missing units of a field as dimensionless, so the units of
    # the result are the ones of the integral alone and never the ones of the input
    data = _column(values, levels, units=None)
    assert Units.from_any(data[0].get("parameter.units")) == Units.from_any(None)

    _assert_units(vertical.vertical_integral_height(data)[0], "m")

    rho = _profile([1.0, 0.9, 0.8], levels, "hybrid", variable="rho", units="kg m-3")
    _assert_units(vertical.vertical_integral_height(data, rho=rho)[0], "kg m-2")


# --------------------------------------------------------------------------------------
# the top-level, dispatching function
# --------------------------------------------------------------------------------------


def test_high_level_vertical_integral_pressure():
    import earthkit.meteo.vertical as vertical_high_level
    import earthkit.meteo.vertical.fieldlist as vertical

    fl = _get_fieldlist("tuv_pl.grib").sel({"parameter.variable": "t", "vertical.level_type": "pressure"})

    out = vertical_high_level.vertical_integral_pressure(fl)
    ref = vertical.vertical_integral_pressure(fl)

    _check_integral(out, "t", "K kg m-2", fl[0].shape)
    np.testing.assert_allclose(out.to_numpy(copy=False), ref.to_numpy(copy=False), atol=1e-12, rtol=1e-12)

    # "vertical_dim" is not supported for FieldList input
    with pytest.raises(TypeError, match="vertical_integral_pressure"):
        vertical_high_level.vertical_integral_pressure(fl, vertical_dim=0)


def test_high_level_vertical_integral_pressure_column_keys():
    import earthkit.meteo.vertical as vertical_high_level
    import earthkit.meteo.vertical.fieldlist as vertical

    fl = _fl(f for f in _pl_columns() if f.get("ensemble.member") == "1")

    out = vertical_high_level.vertical_integral_pressure(fl, column_keys=["parameter.variable", "time.step"])
    ref = vertical.vertical_integral_pressure(fl, column_keys=["parameter.variable", "time.step"])
    assert len(out) == 4
    assert len(vertical_high_level.vertical_integral_pressure(fl)) == 4
    np.testing.assert_allclose(out.to_numpy(copy=False), ref.to_numpy(copy=False), atol=1e-12, rtol=1e-12)

    # the keyword is passed on: with these keys the levels are duplicated
    with pytest.raises(ValueError, match="one field for each vertical level"):
        vertical_high_level.vertical_integral_pressure(fl, column_keys=["parameter.variable"])

    # only for FieldList input
    with pytest.raises(TypeError, match="vertical_integral_pressure"):
        vertical_high_level.vertical_integral_pressure(np.zeros((3, 2)), np.zeros((3, 2)), column_keys=["a"])


def test_high_level_vertical_integral_height():
    import earthkit.meteo.vertical as vertical_high_level
    import earthkit.meteo.vertical.fieldlist as vertical

    levels = [0.0, 500.0, 1500.0]
    values = [np.full(SHAPE, 10.0 + 100.0 * lev) for lev in levels]
    data = _column(values, levels)
    rho = _profile([1.0, 0.9, 0.8], levels, "hybrid", variable="rho", units="kg m-3")

    out = vertical_high_level.vertical_integral_height(data, rho=rho)
    ref = vertical.vertical_integral_height(data, rho=rho)

    _check_integral(out, "q", "K kg m-2", SHAPE)
    np.testing.assert_allclose(out.to_numpy(copy=False), ref.to_numpy(copy=False), atol=1e-12, rtol=1e-12)

    # several columns
    other = _column([v + 1.0 for v in values], levels, member=3)
    both = _fl(list(_column(values, levels, member=1)) + list(other))
    out = vertical_high_level.vertical_integral_height(both, rho=rho, column_keys=["ensemble.member"])
    ref = vertical.vertical_integral_height(both, rho=rho, column_keys=["ensemble.member"])
    assert len(out) == 2
    np.testing.assert_allclose(out.to_numpy(copy=False), ref.to_numpy(copy=False), atol=1e-12, rtol=1e-12)

    # only for FieldList input
    with pytest.raises(TypeError, match="vertical_integral_height"):
        vertical_high_level.vertical_integral_height(np.zeros((3, 2)), np.zeros((3, 2)), column_keys=["a"])
