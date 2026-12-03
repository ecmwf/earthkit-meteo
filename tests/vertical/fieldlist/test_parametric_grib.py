# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges or immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

"""Tests for the parametric GRIB level reading and the FieldList parametric backends.

The level definitions are read from the raw metadata of the T2 test data files and checked
against NumPy; the "hybrid" columns of tq_ml137.grib2, and of a GRIB1 hybrid column built in
memory, are checked against the existing hybrid FieldList functions, which must give exactly
the same outputs.
"""

import numpy as np
import pytest

from earthkit.meteo.utils import testing
from earthkit.meteo.utils.fieldlist import parametric_level_info_from_fieldlist

pytestmark = pytest.mark.skipif(testing.NO_EKD, reason="EKD is not installed")

# the pv half-level coefficients of the synthetic files (see .ecmwf-multi-agents/notes/parametric-data-grib.md)
A_119 = np.array([0.0, 15.0, 110.0, 420.0, 1400.0, 0.0])
B_119 = np.array([0.0, 0.0125, 0.0625, 0.2125, 0.5375, 1.0])
A_118 = np.array([22000.0, 12000.0, 6000.0, 2000.0, 300.0, 0.0])
B_118 = np.array([0.0, 0.05, 0.20, 0.55, 0.88, 1.0])

SIGMA = 0.995  # GFS: scaledValueOfFirstFixedSurface 9950, scale factor 4

EARTH_RADIUS = 6371229.0


@pytest.fixture(scope="module")
def load():
    """Loads a test-data file as a FieldList, once per module."""
    import earthkit.data as ekd

    cache = {}

    def _load(name):
        if name not in cache:
            path = testing.get_test_data(name, "test-data")
            cache[name] = ekd.from_source("file", path).to_fieldlist()
        return cache[name]

    return _load


def _merge(*fieldlists):
    from earthkit.data import FieldList

    fields = []
    for fl in fieldlists:
        fields.extend(list(fl))
    return FieldList.from_fields(fields)


def _values(fl):
    return np.stack([f.to_numpy(copy=False) for f in fl])


def _half_pressures(sp):
    p_half = A_119[:, None, None] + B_119[:, None, None] * sp[None]
    p_full = 0.5 * (p_half[:-1] + p_half[1:])
    return p_full, p_half


def _half_heights(orog):
    h_half = A_118[:, None, None] + B_118[:, None, None] * orog[None]
    h_full = 0.5 * (h_half[:-1] + h_half[1:])
    return h_full, h_half


def _geopotential_height(h):
    return EARTH_RADIUS * h / (EARTH_RADIUS + h)


# --------------------------------------------------------------------------------------
# the metadata reader
# --------------------------------------------------------------------------------------


def test_level_info_hybrid_pressure_119(load):
    ds = load("parametric_hybrid_pressure_119.grib2")
    info = parametric_level_info_from_fieldlist(ds)
    assert info.level_type == "hybridPressure"
    assert info.standard_name == "atmosphere_hybrid_sigma_pressure_coordinate"
    np.testing.assert_array_equal(info.levels, [1, 2, 3, 4, 5])
    assert info.top is None and info.bottom is None
    coord = info.coordinate
    assert coord.level_order == "top_to_surface"
    assert coord.full == {}
    np.testing.assert_allclose(coord.half["ap"], A_119, rtol=1e-6)  # pv is stored as float32
    np.testing.assert_allclose(coord.half["b"], B_119, rtol=1e-6)
    assert coord.surface == {}  # the surface terms come from the data


def test_level_info_hybrid_height_118(load):
    ds = load("parametric_hybrid_height_118.grib2")
    info = parametric_level_info_from_fieldlist(ds)
    assert info.level_type == "hybridHeight"
    assert info.standard_name == "atmosphere_hybrid_height_coordinate"
    np.testing.assert_array_equal(info.levels, [1, 2, 3, 4, 5])
    np.testing.assert_allclose(info.coordinate.half["a"], A_118, rtol=1e-6)
    np.testing.assert_allclose(info.coordinate.half["b"], B_118, rtol=1e-6)


def test_level_info_sigma(load):
    ds = load("parametric_sigma_gfs.grib2")
    info = parametric_level_info_from_fieldlist(ds)
    assert info.level_type == "sigma"
    assert info.standard_name == "atmosphere_sigma_coordinate"
    # the sigma is the scaled level value, NOT the rounded "level" key (which is 1 here)
    np.testing.assert_array_equal(info.coordinate.full["sigma"], [SIGMA])
    np.testing.assert_array_equal(info.levels, [1])


def test_level_info_general_vertical_layer(load):
    t = load("parametric_icon_t_gvl.grib2")
    info = parametric_level_info_from_fieldlist(t)
    assert info.level_type == "generalVerticalLayer"
    assert info.standard_name is None
    assert info.coordinate is None
    np.testing.assert_array_equal(info.levels, [72, 73, 74])
    np.testing.assert_array_equal(info.top, [72, 73, 74])
    np.testing.assert_array_equal(info.bottom, [73, 74, 75])


def test_level_info_general_vertical(load):
    hhl = load("parametric_icon_hhl.grib2")
    info = parametric_level_info_from_fieldlist(hhl)
    assert info.level_type == "generalVertical"
    assert info.standard_name is None
    np.testing.assert_array_equal(info.top, [72, 73, 74, 75])
    np.testing.assert_array_equal(info.bottom, [72, 73, 74, 75])


def test_level_info_hybrid_subcolumn(load):
    # a column of levels 136-137 uses the 135-137 half-level slice of the pv table
    ds = load("tq_ml137.grib2")
    t = ds.sel({"parameter.variable": "t", "vertical.level": [136, 137]})
    info = parametric_level_info_from_fieldlist(t)
    assert info.level_type == "hybrid"
    np.testing.assert_array_equal(info.levels, [136, 137])
    pv = np.array(ds[0].get("metadata.pv"), dtype=float)
    np.testing.assert_array_equal(info.coordinate.half["ap"], pv[135:138])
    np.testing.assert_array_equal(info.coordinate.half["b"], pv[273:276])  # pv = 138 A then 138 B


def test_level_info_not_parametric(load):
    ds = load("tuv_pl.grib")
    assert parametric_level_info_from_fieldlist(ds) is None


def test_level_info_theta_is_rejected(load):
    # the ecCodes typeOfLevel "theta" (GRIB2 107) is the isentropic level type, not a parametric
    # coordinate: its level value is a potential temperature (K), reading it as sigma would give
    # p = 320 * ps
    from earthkit.data import FieldList

    import earthkit.meteo.vertical.fieldlist as vertical

    ds = load("parametric_sigma_gfs.grib2")
    theta = ds.sel({"parameter.variable": "t"})[0].set({"metadata.typeOfLevel": "theta", "metadata.level": 320})
    assert theta.get("metadata.typeOfLevel") == "theta"
    assert theta.get("metadata.level") == 320

    fl = FieldList.from_fields([theta])
    with pytest.raises(ValueError, match="isentropic"):
        parametric_level_info_from_fieldlist(fl)
    # the rejection propagates through the FieldList backends
    with pytest.raises(ValueError, match="isentropic"):
        vertical.pressure_on_parametric_levels(fl)


def test_level_info_sigma_grib1_is_rejected(load):
    # GRIB1 sigma (typeOfLevel "sigma", indicatorOfTypeOfLevel 107) has no scaledValueOfFirstFixedSurface
    # in ecCodes, and a GRIB1 message cannot carry a fractional sigma in its decoded level (setting the
    # level to 0.995 reads back as 0): such fields are rejected with a clear error
    from earthkit.data import FieldList

    f0 = load("tuv_pl.grib").sel({"parameter.variable": "t"})[0]
    assert f0.get("metadata.edition") == 1
    g1 = f0.set({"metadata.typeOfLevel": "sigma", "metadata.level": 0.995})
    assert g1.get("metadata.typeOfLevel") == "sigma"
    assert g1.get("metadata.indicatorOfTypeOfLevel") == "107"
    assert g1.get("metadata.scaledValueOfFirstFixedSurface") is None
    with pytest.raises(ValueError, match="GRIB1 sigma"):
        parametric_level_info_from_fieldlist(FieldList.from_fields([g1]))


# --------------------------------------------------------------------------------------
# hybridPressure (119)
# --------------------------------------------------------------------------------------


def test_pressure_119_full_and_half(load):
    import earthkit.meteo.vertical.fieldlist as vertical

    ds = load("parametric_hybrid_pressure_119.grib2")
    sp = ds.sel({"parameter.variable": "sp"})[0].to_numpy()
    p_full, p_half = _half_pressures(sp)

    p, ph = vertical.pressure_on_parametric_levels(ds, output=["full", "half"])
    np.testing.assert_allclose(_values(p), p_full, rtol=1e-6)
    np.testing.assert_allclose(_values(ph), p_half, rtol=1e-6)

    np.testing.assert_array_equal(np.array(p.get("vertical.level")), [1, 2, 3, 4, 5])
    np.testing.assert_array_equal(np.array(ph.get("vertical.level")), [0, 1, 2, 3, 4, 5])
    assert p.get("vertical.level_type") == ["hybridPressure"] * 5
    assert ph.get("vertical.level_type") == ["hybridPressure"] * 6
    assert p[0].get("parameter.variable") == "pres"
    assert ph[0].get("parameter.variable") == "pres_half"
    assert p[0].get("parameter.units") == "pascal"


def test_pressure_119_delta_alpha(load):
    import earthkit.meteo.vertical.fieldlist as vertical

    ds = load("parametric_hybrid_pressure_119.grib2")
    sp = ds.sel({"parameter.variable": "sp"})[0].to_numpy()
    _, p_half = _half_pressures(sp)

    delta, alpha = vertical.pressure_on_parametric_levels(ds, output=["delta", "alpha"])
    np.testing.assert_allclose(_values(delta)[1:], np.log(p_half[2:] / p_half[1:-1]), rtol=1e-6)
    # the top layer has a zero-pressure interface: it is initialised by alpha_top, like the hybrid outputs
    assert np.all(_values(alpha) > 0)
    assert delta[0].get("parameter.variable") == "hybrid_delta"
    assert alpha[0].get("parameter.variable") == "hybrid_alpha"


def test_pressure_119_subcolumn(load):
    import earthkit.meteo.vertical.fieldlist as vertical

    ds = load("parametric_hybrid_pressure_119.grib2")
    sp = ds.sel({"parameter.variable": "sp"})[0].to_numpy()
    p_full, p_half = _half_pressures(sp)

    data = _merge(
        ds.sel({"parameter.variable": "t", "vertical.level": [2, 3, 4]}), ds.sel({"parameter.variable": "sp"})
    )
    p, ph = vertical.pressure_on_parametric_levels(data, output=["full", "half"])
    np.testing.assert_allclose(_values(p), p_full[1:4], rtol=1e-6)
    np.testing.assert_allclose(_values(ph), p_half[1:5], rtol=1e-6)
    np.testing.assert_array_equal(np.array(ph.get("vertical.level")), [1, 2, 3, 4])


def test_pressure_119_ps_from_terms(load):
    import earthkit.meteo.vertical.fieldlist as vertical

    ds = load("parametric_hybrid_pressure_119.grib2")
    t = ds.sel({"parameter.variable": "t"})
    sp = ds.sel({"parameter.variable": "sp"})

    p_data = vertical.pressure_on_parametric_levels(ds)
    p_term = vertical.pressure_on_parametric_levels(t, terms={"ps": sp})
    np.testing.assert_array_equal(_values(p_data), _values(p_term))
    np.testing.assert_allclose(_values(p_term), _half_pressures(sp[0].to_numpy())[0], rtol=1e-6)


def test_interpolate_to_pressure_119(load):
    import earthkit.meteo.vertical.fieldlist as vertical

    ds = load("parametric_hybrid_pressure_119.grib2")
    sp = ds.sel({"parameter.variable": "sp"})[0].to_numpy()
    p_full, _ = _half_pressures(sp)

    targets = [50000.0, 20000.0, 5000.0]
    res = vertical.interpolate_parametric_to_pressure_levels(ds, targets)
    assert len(res) == 3
    # the pressure level type writes its levels in hPa, as in the hybrid functions
    np.testing.assert_allclose(np.array(res.get("vertical.level")), [500.0, 200.0, 50.0])
    assert res[0].get("vertical.level_type") == "pressure"

    t = np.stack([f.to_numpy() for f in ds.sel({"parameter.variable": "t"})])
    # check a few grid points against a linear interpolation of the level pressures
    for k, target in enumerate(targets):
        for i, j in [(0, 0), (3, 4)]:
            np.testing.assert_allclose(
                res[k].to_numpy()[i, j], np.interp(target, p_full[:, i, j], t[:, i, j]), rtol=1e-6
            )


def test_pressure_118_has_no_pressure(load):
    import earthkit.meteo.vertical.fieldlist as vertical

    ds = load("parametric_hybrid_height_118.grib2")
    with pytest.raises(ValueError, match="height-based"):
        vertical.pressure_on_parametric_levels(ds)
    with pytest.raises(ValueError, match="height-based"):
        vertical.interpolate_parametric_to_pressure_levels(ds, [1000.0])
    with pytest.raises(ValueError, match="height-based"):
        vertical.relative_geopotential_thickness_on_parametric_levels(ds, ds.sel({"parameter.variable": "t"}))
    with pytest.raises(ValueError, match="height-based"):
        vertical.geopotential_on_parametric_levels(
            ds, ds.sel({"parameter.variable": "t"}), ds.sel({"parameter.variable": "orog"})
        )


# --------------------------------------------------------------------------------------
# hybridHeight (118)
# --------------------------------------------------------------------------------------


def test_height_118_full_and_half(load):
    import earthkit.meteo.vertical.fieldlist as vertical

    ds = load("parametric_hybrid_height_118.grib2")
    orog = ds.sel({"parameter.variable": "orog"})[0].to_numpy()
    h_full, h_half = _half_heights(orog)

    h, hh = vertical.height_on_parametric_levels(ds, output=["full", "half"], h_reference="sea")
    np.testing.assert_allclose(_values(h), h_full, rtol=1e-6)
    np.testing.assert_allclose(_values(hh), h_half, rtol=1e-6)
    np.testing.assert_array_equal(np.array(h.get("vertical.level")), [1, 2, 3, 4, 5])
    np.testing.assert_array_equal(np.array(hh.get("vertical.level")), [0, 1, 2, 3, 4, 5])
    assert h.get("vertical.level_type") == ["hybridHeight"] * 5
    assert h[0].get("parameter.variable") == "h"  # geometric_height_above_sea
    assert hh[0].get("parameter.variable") == "h"
    assert h[0].get("parameter.units") == "m"

    # above ground: the orography (the lowest interface) is subtracted
    h_ground = vertical.height_on_parametric_levels(ds)
    np.testing.assert_allclose(_values(h_ground), h_full - orog[None], rtol=1e-6, atol=1e-6)


def test_height_118_geopotential(load):
    import earthkit.meteo.vertical.fieldlist as vertical

    ds = load("parametric_hybrid_height_118.grib2")
    orog = ds.sel({"parameter.variable": "orog"})[0].to_numpy()
    h_full, _ = _half_heights(orog)

    sea = vertical.height_on_parametric_levels(ds, h_type="geopotential", h_reference="sea")
    ground = vertical.height_on_parametric_levels(ds, h_type="geopotential")
    np.testing.assert_allclose(_values(sea), _geopotential_height(h_full), rtol=1e-6)
    np.testing.assert_allclose(_values(ground), _values(sea) - _geopotential_height(orog)[None], rtol=1e-6, atol=1e-6)
    assert sea[0].get("parameter.variable") == "gh"  # geopotential_height


def test_height_118_orog_from_terms(load):
    import earthkit.meteo.vertical.fieldlist as vertical

    ds = load("parametric_hybrid_height_118.grib2")
    t = ds.sel({"parameter.variable": "t"})
    orog_fl = ds.sel({"parameter.variable": "orog"})
    orog = orog_fl[0].to_numpy()
    h_full, _ = _half_heights(orog)

    h = vertical.height_on_parametric_levels(t, terms={"orog": orog_fl})
    np.testing.assert_allclose(_values(h), h_full - orog[None], rtol=1e-6, atol=1e-6)


def test_height_118_needs_orography(load):
    import earthkit.meteo.vertical.fieldlist as vertical

    ds = load("parametric_hybrid_height_118.grib2")
    t = ds.sel({"parameter.variable": "t"})
    with pytest.raises(ValueError, match="orography"):
        vertical.height_on_parametric_levels(t)


def test_interpolate_to_height_118(load):
    import earthkit.meteo.vertical.fieldlist as vertical

    ds = load("parametric_hybrid_height_118.grib2")
    orog = ds.sel({"parameter.variable": "orog"})[0].to_numpy()
    h_full, _ = _half_heights(orog)

    # targets at the exact level heights return the level values
    t = np.stack([f.to_numpy() for f in ds.sel({"parameter.variable": "t"})])
    targets = [float(h_full[4, 0, 0]), float(h_full[0, 0, 0])]
    res = vertical.interpolate_parametric_to_height_levels(ds, targets, h_reference="sea")
    np.testing.assert_array_equal(np.array(res.get("vertical.level")), targets)
    assert res[0].get("vertical.level_type") == "height_above_mean_sea_level"
    np.testing.assert_allclose(res[0].to_numpy()[0, 0], t[4, 0, 0], rtol=1e-6)
    np.testing.assert_allclose(res[1].to_numpy()[0, 0], t[0, 0, 0], rtol=1e-6)


# --------------------------------------------------------------------------------------
# sigma (GFS)
# --------------------------------------------------------------------------------------


def test_pressure_sigma(load):
    import earthkit.meteo.vertical.fieldlist as vertical

    ds = load("parametric_sigma_gfs.grib2")
    sp = ds.sel({"parameter.variable": "sp"})[0].to_numpy()

    p = vertical.pressure_on_parametric_levels(ds)
    np.testing.assert_array_equal(_values(p), SIGMA * sp[None])  # exact: p = sigma * ps
    assert p.get("vertical.level_type") == ["sigma"]
    assert p[0].get("parameter.variable") == "pres"


def test_pressure_sigma_ps_from_terms(load):
    import earthkit.meteo.vertical.fieldlist as vertical

    ds = load("parametric_sigma_gfs.grib2")
    t = ds.sel({"parameter.variable": "t"})
    sp = ds.sel({"parameter.variable": "sp"})

    p = vertical.pressure_on_parametric_levels(t, terms={"ps": sp})
    np.testing.assert_array_equal(_values(p), SIGMA * sp[0].to_numpy()[None])
    p_number = vertical.pressure_on_parametric_levels(t, terms={"ps": 100000.0})
    np.testing.assert_allclose(_values(p_number), SIGMA * 100000.0, rtol=0, atol=1e-9)


def test_pressure_sigma_half_levels(load):
    import earthkit.meteo.vertical.fieldlist as vertical

    ds = load("parametric_sigma_gfs.grib2")
    # the GRIB sigma metadata has no interfaces
    with pytest.raises(ValueError, match="[Hh]alf-level"):
        vertical.pressure_on_parametric_levels(ds, output="half")
    # the midpoint reconstruction would put the top of the atmosphere at sigma 0.99 (not 0):
    # the single 0.995 level cannot be the midpoint of a sigma column starting at 0
    with pytest.raises(ValueError, match="reconstructed"):
        vertical.pressure_on_parametric_levels(ds, output="half", half_levels="midpoint")


def test_pressure_sigma_needs_ps(load):
    import earthkit.meteo.vertical.fieldlist as vertical

    ds = load("parametric_sigma_gfs.grib2")
    t = ds.sel({"parameter.variable": "t"})
    with pytest.raises(ValueError, match="[Ss]urface pressure"):
        vertical.pressure_on_parametric_levels(t)


# --------------------------------------------------------------------------------------
# generalVerticalLayer (ICON)
# --------------------------------------------------------------------------------------


def _icon_hhl(load):
    hhl = load("parametric_icon_hhl.grib2")
    return np.stack([f.to_numpy(copy=False) for f in sorted(hhl, key=lambda f: f.get("vertical.level"))])


def test_height_icon(load):
    import earthkit.meteo.vertical.fieldlist as vertical

    t = load("parametric_icon_t_gvl.grib2")
    hhl = load("parametric_icon_hhl.grib2")
    hhlv = _icon_hhl(load)
    h_full = 0.5 * (hhlv[:-1] + hhlv[1:])

    h = vertical.height_on_parametric_levels(t, terms={"hhl": hhl})
    np.testing.assert_allclose(_values(h), h_full - hhlv[-1], rtol=1e-9)  # above ground: the surface interface
    np.testing.assert_array_equal(np.array(h.get("vertical.level")), [72, 73, 74])
    assert h.get("vertical.level_type") == ["generalVerticalLayer"] * 3
    assert h[0].get("parameter.variable") == "h"

    hh = vertical.height_on_parametric_levels(t, terms={"hhl": hhl}, output="half")
    np.testing.assert_allclose(_values(hh), hhlv - hhlv[-1], rtol=1e-9)
    np.testing.assert_array_equal(np.array(hh.get("vertical.level")), [72, 73, 74, 75])

    sea = vertical.height_on_parametric_levels(t, terms={"hhl": hhl}, h_reference="sea")
    np.testing.assert_allclose(_values(sea), h_full, rtol=1e-9)

    gp = vertical.height_on_parametric_levels(t, terms={"hhl": hhl}, h_type="geopotential")
    np.testing.assert_allclose(
        _values(gp), _geopotential_height(h_full) - _geopotential_height(hhlv[-1])[None], rtol=1e-9
    )
    assert gp[0].get("parameter.variable") == "gh"


def test_height_icon_needs_hhl(load):
    import earthkit.meteo.vertical.fieldlist as vertical

    t = load("parametric_icon_t_gvl.grib2")
    with pytest.raises(ValueError, match="hhl"):
        vertical.height_on_parametric_levels(t)
    with pytest.raises(ValueError, match="hhl"):
        vertical.height_on_parametric_levels(t, terms={"hhl": [1, 2, 3, 4]})


def test_icon_has_no_pressure(load):
    import earthkit.meteo.vertical.fieldlist as vertical

    t = load("parametric_icon_t_gvl.grib2")
    hhl = load("parametric_icon_hhl.grib2")
    for call in (
        lambda: vertical.pressure_on_parametric_levels(t),
        lambda: vertical.interpolate_parametric_to_pressure_levels(t, [85000.0]),
        lambda: vertical.relative_geopotential_thickness_on_parametric_levels(t, t),
        lambda: vertical.geopotential_on_parametric_levels(t, t, hhl[0]),
    ):
        with pytest.raises(ValueError, match="cannot be computed"):
            call()


def test_general_vertical_interfaces_are_not_layers(load):
    import earthkit.meteo.vertical.fieldlist as vertical

    hhl = load("parametric_icon_hhl.grib2")
    with pytest.raises(ValueError, match="generalVerticalLayer"):
        vertical.height_on_parametric_levels(hhl)


def test_interpolate_to_height_icon(load):
    import earthkit.meteo.vertical.fieldlist as vertical

    t = load("parametric_icon_t_gvl.grib2")
    hhl = load("parametric_icon_hhl.grib2")
    hhlv = _icon_hhl(load)
    h_full = 0.5 * (hhlv[:-1] + hhlv[1:]) - hhlv[-1]

    tv = np.stack([f.to_numpy(copy=False) for f in t])
    targets = [float(h_full[0, 0, 0]), float(h_full[2, 0, 0])]
    res = vertical.interpolate_parametric_to_height_levels(t, targets, terms={"hhl": hhl})
    assert res[0].get("vertical.level_type") == "height_above_ground_level"
    np.testing.assert_allclose(res[0].to_numpy()[0, 0], tv[0, 0, 0], rtol=1e-9)
    np.testing.assert_allclose(res[1].to_numpy()[0, 0], tv[2, 0, 0], rtol=1e-9)


# --------------------------------------------------------------------------------------
# hybrid (tq_ml137): the parametric functions must reproduce the hybrid functions exactly
# --------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def tq(load):
    ds = load("tq_ml137.grib2")
    t = ds.sel({"parameter.variable": "t"})
    q = ds.sel({"parameter.variable": "q"})
    lnsp = ds.sel({"parameter.variable": "lnsp"})
    z = ds.sel({"parameter.variable": "z"})
    sp_field = lnsp[0].set(values=np.exp(lnsp[0].to_numpy(copy=False)))
    return ds, t, q, lnsp, z, sp_field


def test_hybrid_pressure_identity(tq):
    import earthkit.meteo.vertical.fieldlist as vertical

    ds, t, q, lnsp, z, sp_field = tq
    data = _merge(t, lnsp)

    p_par, ph_par, d_par, a_par = vertical.pressure_on_parametric_levels(
        data, output=["full", "half", "delta", "alpha"]
    )
    p_hyb, ph_hyb, d_hyb, a_hyb = vertical.pressure_on_hybrid_levels(
        sp_field, output=["full", "half", "delta", "alpha"]
    )
    for par, hyb in ((p_par, p_hyb), (ph_par, ph_hyb), (d_par, d_hyb), (a_par, a_hyb)):
        assert np.array_equal(_values(par), _values(hyb))
        np.testing.assert_allclose(np.array(par.get("vertical.level")), np.array(hyb.get("vertical.level")))
    assert ph_par[0].get("parameter.variable") == "pres_half"
    assert ph_par.get("vertical.level_type") == ["hybrid"] * 138


def test_hybrid_pressure_subcolumn_identity(tq):
    import earthkit.meteo.vertical.fieldlist as vertical

    ds, t, q, lnsp, z, sp_field = tq
    sub = _merge(ds.sel({"parameter.variable": "t", "vertical.level": [136, 137]}), lnsp)
    p = vertical.pressure_on_parametric_levels(sub)
    ref = vertical.pressure_on_hybrid_levels(sp_field, levels=[136, 137])
    assert np.array_equal(_values(p), _values(ref))


def test_hybrid_thickness_and_geopotential_identity(tq):
    import earthkit.meteo.vertical.fieldlist as vertical

    ds, t, q, lnsp, z, sp_field = tq
    th_par = vertical.relative_geopotential_thickness_on_parametric_levels(_merge(t, lnsp), q)
    th_hyb = vertical.relative_geopotential_thickness_on_hybrid_levels(t, q, sp_field)
    assert np.array_equal(_values(th_par), _values(th_hyb))
    assert th_par[0].get("parameter.variable") == th_hyb[0].get("parameter.variable") == "rel_geopot_thick"

    g_par = vertical.geopotential_on_parametric_levels(_merge(t, lnsp, z), q)
    g_hyb = vertical.geopotential_on_hybrid_levels(t, q, z, sp_field)
    assert np.array_equal(_values(g_par), _values(g_hyb))
    assert g_par[0].get("parameter.variable") == "z"


def test_hybrid_height_identity(tq):
    import earthkit.meteo.vertical.fieldlist as vertical

    ds, t, q, lnsp, z, sp_field = tq
    h_par = vertical.height_on_parametric_levels(_merge(t, lnsp, z), q=q)
    h_hyb = vertical.height_on_hybrid_levels(t, q, z, sp_field)
    assert np.array_equal(_values(h_par), _values(h_hyb))
    assert h_par[0].get("parameter.variable") == "h"
    np.testing.assert_allclose(np.array(h_par.get("vertical.level")), np.array(h_hyb.get("vertical.level")))


def test_hybrid_interpolation_identity(tq):
    import earthkit.meteo.vertical.fieldlist as vertical

    ds, t, q, lnsp, z, sp_field = tq
    target_p = [100000.0, 85000.0, 50000.0, 20000.0, 500.0]
    i_par = vertical.interpolate_parametric_to_pressure_levels(_merge(t, lnsp), target_p)
    i_hyb = vertical.interpolate_hybrid_to_pressure_levels(t, target_p, sp_field)
    assert np.array_equal(_values(i_par), _values(i_hyb), equal_nan=True)
    assert i_par.get("vertical.level_type") == i_hyb.get("vertical.level_type")
    np.testing.assert_allclose(np.array(i_par.get("vertical.level")), np.array(i_hyb.get("vertical.level")))

    target_h = [0.0, 500.0, 5000.0, 20000.0]
    ih_par = vertical.interpolate_parametric_to_height_levels(_merge(t, lnsp, z), target_h, q=q)
    ih_hyb = vertical.interpolate_hybrid_to_height_levels(t, target_h, t, q, z, sp_field)
    assert np.array_equal(_values(ih_par), _values(ih_hyb), equal_nan=True)
    np.testing.assert_allclose(np.array(ih_par.get("vertical.level")), np.array(ih_hyb.get("vertical.level")))


# --------------------------------------------------------------------------------------
# errors on non-parametric input
# --------------------------------------------------------------------------------------


def test_non_parametric_input(load):
    import earthkit.meteo.vertical.fieldlist as vertical

    ds = load("tuv_pl.grib")
    t = ds.sel({"parameter.variable": "t"})
    with pytest.raises(ValueError, match="parametric"):
        vertical.pressure_on_parametric_levels(ds)
    with pytest.raises(ValueError, match="parametric"):
        vertical.interpolate_parametric_to_height_levels(t, [100.0])


# --------------------------------------------------------------------------------------
# GRIB1 hybrid (indicatorOfTypeOfLevel 109): no scaled fixed surface, the level index is the level
# --------------------------------------------------------------------------------------


# the GRIB1 half-level table: the 6 half levels of the 119 file, stored in the GRIB1 section 5 pv
PV_G1 = np.concatenate([A_119, B_119])


def _grib1_hybrid_column(path, nlev=5):
    """Encode a GRIB1 hybrid column in memory with ecCodes, from the t levels of a GRIB1 file.

    The column is ``nlev`` fields of ``t`` on hybrid (109) levels 1..nlev carrying the ``PV_G1``
    coefficients as ``NV``/``pv``, followed by an ``sp`` field. GRIB1 has no
    ``scaledValueOfFirstFixedSurface``: the level index is the ``level`` value.
    """
    import eccodes

    with open(path, "rb") as f:
        handles = []
        while True:
            handle = eccodes.codes_grib_new_from_file(f)
            if handle is None:
                break
            handles.append(handle)
    try:
        templates = [h for h in handles if eccodes.codes_get(h, "param") == "130.128"]
        assert len(templates) > nlev, f"{path} does not hold {nlev + 1} t levels to build a GRIB1 column from"

        buffers = []
        for level, template in enumerate(templates[:nlev], start=1):
            field = eccodes.codes_clone(template)
            try:
                eccodes.codes_set(field, "typeOfLevel", "hybrid")
                eccodes.codes_set(field, "PVPresent", 1)  # GRIB1 section 5 holds the coefficients
                eccodes.codes_set(field, "NV", len(PV_G1))
                eccodes.codes_set_double_array(field, "pv", list(PV_G1))
                eccodes.codes_set(field, "level", level)  # the hybrid level index, in the level itself
                buffers.append(bytes(eccodes.codes_get_message(field)))
            finally:
                eccodes.codes_release(field)

        # the surface pressure of the column: the next t level, re-used as an sp field
        field = eccodes.codes_clone(templates[nlev])
        try:
            values = eccodes.codes_get_values(field)
            eccodes.codes_set(field, "typeOfLevel", "surface")
            eccodes.codes_set(field, "level", 0)
            eccodes.codes_set(field, "shortName", "sp")  # GRIB1: this sets the parameter to 134 (pres)
            eccodes.codes_set_values(field, 100_000.0 + 10.0 * (values - values.min()))
            buffers.append(bytes(eccodes.codes_get_message(field)))
        finally:
            eccodes.codes_release(field)
    finally:
        for handle in handles:
            eccodes.codes_release(handle)

    return b"".join(buffers)


@pytest.fixture(scope="module")
def grib1_hybrid():
    """A GRIB1 hybrid column (5 levels of t and sp), built in memory: no committed binary."""
    import earthkit.data as ekd

    path = testing.get_test_data("tuv_pl.grib", "test-data")
    return ekd.from_source("memory", _grib1_hybrid_column(path)).to_fieldlist()


def _grib1_coefficients(field):
    """The A and B half-level coefficients of a GRIB1 hybrid field, as stored in the message."""
    pv = np.array(field.get("metadata.pv"), dtype=float)
    return pv[: pv.size // 2], pv[pv.size // 2 :]


def test_level_info_grib1_hybrid(grib1_hybrid):
    # GRIB1 hybrid (109) has no scaledValueOfFirstFixedSurface: the index of the level in the
    # coefficient table is the "level" value, and the coefficients are the GRIB1 NV/pv values
    assert [f.get("metadata.edition") for f in grib1_hybrid] == [1] * 6
    assert grib1_hybrid[0].get("metadata.scaledValueOfFirstFixedSurface") is None
    assert grib1_hybrid[0].get("metadata.typeOfLevel") == "hybrid"

    info = parametric_level_info_from_fieldlist(grib1_hybrid)
    assert info.level_type == "hybrid"
    assert info.standard_name == "atmosphere_hybrid_sigma_pressure_coordinate"
    np.testing.assert_array_equal(info.levels, [1, 2, 3, 4, 5])
    assert info.top is None and info.bottom is None
    np.testing.assert_allclose(info.coordinate.half["ap"], A_119, rtol=1e-6)  # pv is stored as float32
    np.testing.assert_allclose(info.coordinate.half["b"], B_119, rtol=1e-6)

    # the levels are sorted by their index, whatever the order of the fields
    reversed_info = parametric_level_info_from_fieldlist(grib1_hybrid[::-1])
    np.testing.assert_array_equal(reversed_info.levels, info.levels)
    np.testing.assert_array_equal(reversed_info.coordinate.half["ap"], info.coordinate.half["ap"])

    # a sub-column uses the matching slice of the coefficient table
    sub = grib1_hybrid.sel({"parameter.variable": "t", "vertical.level": [3, 4]})
    sub_info = parametric_level_info_from_fieldlist(sub)
    np.testing.assert_array_equal(sub_info.levels, [3, 4])
    np.testing.assert_allclose(sub_info.coordinate.half["ap"], A_119[2:5], rtol=1e-6)
    np.testing.assert_allclose(sub_info.coordinate.half["b"], B_119[2:5], rtol=1e-6)


def test_grib1_hybrid_pressure_identity(grib1_hybrid):
    # on GRIB1 hybrid data the parametric functions must give exactly what the hybrid FieldList
    # functions give with the same coefficients
    import earthkit.meteo.vertical.fieldlist as vertical

    t = grib1_hybrid.sel({"parameter.variable": "t"})
    sp = grib1_hybrid.sel({"parameter.variable": "sp"})
    A, B = _grib1_coefficients(grib1_hybrid[0])

    p_par, ph_par, d_par, a_par = vertical.pressure_on_parametric_levels(
        _merge(t, sp), output=["full", "half", "delta", "alpha"]
    )
    p_hyb, ph_hyb, d_hyb, a_hyb = vertical.pressure_on_hybrid_levels(
        sp, A=A, B=B, output=["full", "half", "delta", "alpha"]
    )
    for par, hyb in ((p_par, p_hyb), (ph_par, ph_hyb), (d_par, d_hyb), (a_par, a_hyb)):
        assert np.array_equal(_values(par), _values(hyb))
        np.testing.assert_array_equal(np.array(par.get("vertical.level")), np.array(hyb.get("vertical.level")))
    assert ph_par[0].get("parameter.variable") == "pres_half"
    assert ph_par.get("vertical.level_type") == ["hybrid"] * 6

    # and the pressure is the one defined by the coefficient table
    np.testing.assert_allclose(_values(p_par), _half_pressures(sp[0].to_numpy())[0], rtol=1e-6)
    np.testing.assert_allclose(_values(ph_par), _half_pressures(sp[0].to_numpy())[1], rtol=1e-6)


def test_grib1_hybrid_thickness_and_interpolation_identity(grib1_hybrid):
    import earthkit.meteo.vertical.fieldlist as vertical

    t = grib1_hybrid.sel({"parameter.variable": "t"})
    sp = grib1_hybrid.sel({"parameter.variable": "sp"})
    A, B = _grib1_coefficients(grib1_hybrid[0])
    data = _merge(t, sp)

    th_par = vertical.relative_geopotential_thickness_on_parametric_levels(data, t)
    th_hyb = vertical.relative_geopotential_thickness_on_hybrid_levels(t, t, sp, A=A, B=B)
    assert np.array_equal(_values(th_par), _values(th_hyb))

    targets = [90000.0, 40000.0]
    i_par = vertical.interpolate_parametric_to_pressure_levels(data, targets)
    i_hyb = vertical.interpolate_hybrid_to_pressure_levels(t, targets, sp, A=A, B=B)
    assert np.array_equal(_values(i_par), _values(i_hyb), equal_nan=True)


def test_grib1_hybrid_subcolumn_identity(grib1_hybrid):
    import earthkit.meteo.vertical.fieldlist as vertical

    t = grib1_hybrid.sel({"parameter.variable": "t", "vertical.level": [2, 3, 4]})
    sp = grib1_hybrid.sel({"parameter.variable": "sp"})
    A, B = _grib1_coefficients(grib1_hybrid[0])

    p = vertical.pressure_on_parametric_levels(_merge(t, sp))
    ref = vertical.pressure_on_hybrid_levels(sp, A=A, B=B, levels=[2, 3, 4])
    assert np.array_equal(_values(p), _values(ref))
    np.testing.assert_array_equal(np.array(p.get("vertical.level")), [2, 3, 4])

    ph = vertical.pressure_on_parametric_levels(_merge(t, sp), output="half")
    np.testing.assert_array_equal(np.array(ph.get("vertical.level")), [1, 2, 3, 4])


def test_level_info_grib1_hybrid_layer_is_not_supported(grib1_hybrid):
    # GRIB1 hybridLayer (indicatorOfTypeOfLevel 110) is a layer level type: like the other GRIB1
    # layer types it is not one of the level types the reader supports, and it is left alone
    from earthkit.data import FieldList

    layers = FieldList.from_fields([f.set({"metadata.typeOfLevel": "hybridLayer"}) for f in grib1_hybrid])
    assert layers[0].get("metadata.edition") == 1
    assert layers[0].get("metadata.typeOfLevel") == "hybridLayer"
    assert parametric_level_info_from_fieldlist(layers) is None
