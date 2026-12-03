# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

"""Tests for the array backend of CF parametric vertical levels.

All expected values are computed independently with NumPy from the CF
(Appendix D) formulas or from the existing hybrid functions.
"""

import numpy as np
import pytest

import earthkit.meteo.vertical.array as vertical_array
from earthkit.meteo import constants
from earthkit.meteo.vertical.array import ParametricCoordinate

SN_LNP = "atmosphere_ln_pressure_coordinate"
SN_SIGMA = "atmosphere_sigma_coordinate"
SN_HSP = "atmosphere_hybrid_sigma_pressure_coordinate"
SN_HSLP = "atmosphere_hybrid_sigma_ln_pressure_coordinate"
SN_HH = "atmosphere_hybrid_height_coordinate"
SN_SLEVE = "atmosphere_sleve_coordinate"

pressure_on_parametric_levels = vertical_array.pressure_on_parametric_levels
height_on_parametric_levels = vertical_array.height_on_parametric_levels
full_levels_are_midpoints = vertical_array.full_levels_are_midpoints
interpolate_parametric_to_pressure_levels = vertical_array.interpolate_parametric_to_pressure_levels
interpolate_parametric_to_height_levels = vertical_array.interpolate_parametric_to_height_levels
geopotential_on_parametric_levels = vertical_array.geopotential_on_parametric_levels
relative_geopotential_thickness_on_parametric_levels = (
    vertical_array.relative_geopotential_thickness_on_parametric_levels
)


def _ghfgh(h):
    """Geopotential height from geometric height, mirroring earthkit-meteo."""
    return np.asarray(h, dtype=float) * constants.R_earth / (constants.R_earth + h)


def _thickness_at(p, p_up, p_mid, p_dn, phi_up, phi_mid, phi_dn):
    """Independent log-linear interpolation of the layer scheme of the hybrid definition.

    Interpolates the relative geopotential thickness (m2/s2) between the knots of a
    layer: the upper interface (``p_up``, ``phi_up``), the hybrid full level
    (``p_mid``, ``phi_mid``) and the lower interface (``p_dn``, ``phi_dn``).
    """
    if p <= p_mid:
        f = (np.log(p) - np.log(p_up)) / (np.log(p_mid) - np.log(p_up))
        return phi_up + f * (phi_mid - phi_up)
    f = (np.log(p) - np.log(p_mid)) / (np.log(p_dn) - np.log(p_mid))
    return phi_mid + f * (phi_dn - phi_mid)


def _ifs137():
    return vertical_array.hybrid_level_parameters(137)


@pytest.fixture
def sp_grid():
    return 9e4 + 500 * np.arange(6).reshape(2, 3)


@pytest.fixture
def zs_grid():
    return 9.80665 * 25 * (1 + np.arange(6)).reshape(2, 3)


@pytest.fixture
def tq_grid():
    frac = np.linspace(0.5, 1.0, 137)[:, None, None]
    hor = np.arange(6).reshape(1, 2, 3)
    t = 230.0 + 60.0 * frac + hor
    q = 5e-4 * frac**2 * (0.5 + 0.1 * hor)
    return t, q


# --------------------------------------------------------------------------------------
# atmosphere_ln_pressure_coordinate: p = p0 * exp(-lev)
# --------------------------------------------------------------------------------------


def test_ln_pressure_full_and_half():
    lev = np.array([1.0, 2.0, 3.0])
    lev_bnds = np.array([[0.5, 1.5], [1.5, 2.5], [2.5, 3.5]])
    p0 = 100000.0

    p_full, p_half = pressure_on_parametric_levels(
        {"lev": lev, "p0": p0},
        SN_LNP,
        half_terms={"lev": lev_bnds},
        output=["full", "half"],
    )
    np.testing.assert_allclose(p_full, p0 * np.exp(-lev))
    np.testing.assert_allclose(p_half, p0 * np.exp(-np.array([0.5, 1.5, 2.5, 3.5])))


def test_ln_pressure_units_hPa_and_no_ps_needed():
    # p0 in hPa; the coordinate does not use ps at all
    lev = np.array([1.0, 2.0])
    p = pressure_on_parametric_levels({"lev": lev}, SN_LNP, terms={"p0": 1000.0}, units={"p0": "hPa"})
    np.testing.assert_allclose(p, 1e5 * np.exp(-lev))


def test_ln_pressure_without_p0_raises():
    with pytest.raises(ValueError, match="p0"):
        pressure_on_parametric_levels({"lev": [1.0, 2.0]}, SN_LNP)


def test_ln_pressure_delegates_and_matches_formula():
    # ln pressure with half levels is A-B-linear (A = p0 exp(-lev), B = 0):
    # the generic evaluation must match the hybrid definition with those A/B
    p0 = 1e5
    p = pressure_on_parametric_levels({"lev": np.linspace(1.0, 10.0, 8), "p0": p0}, SN_LNP)
    np.testing.assert_allclose(p, p0 * np.exp(-np.linspace(1.0, 10.0, 8)))

    lev_h = np.linspace(0.5, 10.5, 9)
    p_h = pressure_on_parametric_levels({"p0": p0}, SN_LNP, half_terms={"lev": lev_h}, output="half")
    np.testing.assert_allclose(p_h, p0 * np.exp(-lev_h))
    # delegation to the hybrid function must give the same result
    p_ref = vertical_array.pressure_on_hybrid_levels(np.asarray(0.0), p0 * np.exp(-lev_h), np.zeros(9), output="half")
    np.testing.assert_allclose(p_h, p_ref, rtol=1e-12)


# --------------------------------------------------------------------------------------
# atmosphere_sigma_coordinate: p = ptop + sigma * (ps - ptop)
# --------------------------------------------------------------------------------------


def test_sigma_full_and_half():
    sigma = np.array([0.2, 0.7])
    ps = 1e5
    ptop = 500.0
    expected = ptop + sigma * (ps - ptop)
    p = pressure_on_parametric_levels({"sigma": sigma, "ps": ps, "ptop": ptop}, SN_SIGMA)
    np.testing.assert_allclose(p, expected)


def test_sigma_without_ptop():
    # omitted term = 0 -> p = sigma * ps
    sigma = np.array([0.2, 0.7])
    p = pressure_on_parametric_levels({"sigma": sigma, "ps": 1e5}, SN_SIGMA)
    np.testing.assert_allclose(p, [2e4, 7e4])


def test_sigma_nonmidpoint_regression():
    """CF full levels are independent of the half levels: not always midpoints."""
    p_full, p_half = pressure_on_parametric_levels(
        {"sigma": [0.2, 0.7], "ps": 1e5},
        SN_SIGMA,
        half_terms={"sigma": [0.0, 0.5, 1.0]},
        output=["full", "half"],
    )
    np.testing.assert_allclose(p_full, [2e4, 7e4])
    np.testing.assert_allclose(p_half, [0.0, 5e4, 1e5])
    # full levels are NOT the mean of the half levels: the formula was used
    assert not np.allclose(p_full, 0.5 * (p_half[:-1] + p_half[1:]))


def test_sigma_bounds_shape_from_bnds():
    # (NLEV, 2) bounds array -> interfaces
    p_half = pressure_on_parametric_levels(
        {"sigma": [0.2, 0.7], "ps": 1e5},
        SN_SIGMA,
        half_terms={"sigma": [[0.0, 0.5], [0.5, 1.0]]},
        output="half",
    )
    np.testing.assert_allclose(p_half, [0.0, 5e4, 1e5])


def test_sigma_alpha_delta_generic():
    """alpha/delta from formula-evaluated half levels (non-delegated case)."""
    _, _, alpha, delta = pressure_on_parametric_levels(
        {"sigma": [0.2, 0.7], "ps": 1e5},
        SN_SIGMA,
        half_terms={"sigma": [0.0, 0.5, 1.0]},
        output=["full", "half", "alpha", "delta"],
    )
    p_half = np.array([0.0, 5e4, 1e5])
    # mirror the hybrid definitions (p_half[0] <= 0.1 Pa)
    exp_delta = np.array([np.log(p_half[1] / 0.1), np.log(p_half[2] / p_half[1])])
    exp_alpha = np.array([np.log(2.0), 1.0 - p_half[1] / (p_half[2] - p_half[1]) * exp_delta[1]])
    np.testing.assert_allclose(delta, exp_delta)
    np.testing.assert_allclose(alpha, exp_alpha)


def test_alpha_top_arpege():
    alpha = pressure_on_parametric_levels(
        {"sigma": [0.2, 0.7], "ps": 1e5},
        SN_SIGMA,
        half_terms={"sigma": [0.0, 0.5, 1.0]},
        output="alpha",
        alpha_top="arpege",
    )
    assert alpha[0] == pytest.approx(1.0)


# --------------------------------------------------------------------------------------
# atmosphere_hybrid_sigma_pressure_coordinate: p = a*p0 + b*ps or ap + b*ps
# --------------------------------------------------------------------------------------


def test_hybrid_sigma_pressure_a_p0_form():
    a = np.array([0.5, 0.8])
    b = np.array([0.1, 0.5])
    p0 = 1e5
    ps = 1e5
    p = pressure_on_parametric_levels({"a": a, "b": b, "p0": p0, "ps": ps}, SN_HSP)
    np.testing.assert_allclose(p, a * p0 + b * ps)


def test_hybrid_sigma_pressure_a_without_p0_raises():
    with pytest.raises(ValueError, match="'p0' is required"):
        pressure_on_parametric_levels({"a": [0.1, 0.2], "b": [0.5, 1.0], "ps": 1e5}, SN_HSP)


def test_hybrid_sigma_pressure_b_only_needs_no_p0():
    # b: ps: only -> p = b * ps, no p0 needed
    p = pressure_on_parametric_levels({"b": [0.5, 1.0], "ps": 1e5}, SN_HSP)
    np.testing.assert_allclose(p, [5e4, 1e5])


def test_hybrid_sigma_pressure_a_and_ap_conflict():
    with pytest.raises(ValueError, match="mutually exclusive"):
        pressure_on_parametric_levels({"a": [0.1], "ap": [100.0], "b": [0.5], "ps": 1e5, "p0": 1e5}, SN_HSP)


def test_hybrid_sigma_pressure_ap_units_hPa_ps_kPa():
    # ap in hPa, ps in kPa -> converted to Pa
    p = pressure_on_parametric_levels(
        {"ap": [10.0, 20.0], "b": [0.2, 0.6], "ps": 100.0},
        SN_HSP,
        units={"ap": "hPa", "ps": "kPa"},
    )
    np.testing.assert_allclose(p, [1000.0 + 0.2 * 1e5, 2000.0 + 0.6 * 1e5])


def test_hybrid_sigma_pressure_spatial_ps(sp_grid):
    A, B = _ifs137()
    p = pressure_on_parametric_levels({"ps": sp_grid}, SN_HSP, half_terms={"ap": A, "b": B}, output=["full", "half"])
    p_half = A[:, None, None] + B[:, None, None] * sp_grid[None, :, :]
    np.testing.assert_allclose(p[1], p_half, rtol=1e-12)
    np.testing.assert_allclose(p[0], 0.5 * (p_half[:-1] + p_half[1:]), rtol=1e-12)


# --------------------------------------------------------------------------------------
# atmosphere_hybrid_sigma_ln_pressure_coordinate: p = p0 * eta * (ps/p0)**b
# --------------------------------------------------------------------------------------


def test_hybrid_sigma_ln_pressure():
    eta = np.array([0.5, 1.0])
    b = np.array([0.0, 1.0])
    p0 = 1e5
    ps = 2e5

    eta_bnds = np.array([[0.25, 0.5], [0.5, 1.0]])
    b_bnds = np.array([[0.0, 0.0], [0.0, 1.0]])

    p_full, p_half = pressure_on_parametric_levels(
        {"eta": eta, "b": b, "p0": p0, "ps": ps},
        SN_HSLP,
        half_terms={"eta": eta_bnds, "b": b_bnds},
        output=["full", "half"],
    )
    np.testing.assert_allclose(p_full, [0.5e5, 2e5])
    np.testing.assert_allclose(p_half, [0.25e5, 0.5e5, 2e5])
    # the formula is nonlinear: the evaluated full levels are not the midpoints
    assert not np.allclose(p_full, 0.5 * (p_half[:-1] + p_half[1:]))


# --------------------------------------------------------------------------------------
# atmosphere_hybrid_height_coordinate: z = a + b * orog
# --------------------------------------------------------------------------------------


HH_A = np.array([4000.0, 2000.0])
HH_B = np.array([0.5, 0.9])
HH_OROG = np.array([[100.0, 200.0], [300.0, 400.0]])


def test_hybrid_height_sea_geometric():
    z = height_on_parametric_levels(
        {"a": HH_A, "b": HH_B, "orog": HH_OROG}, SN_HH, h_reference="sea", h_type="geometric"
    )
    np.testing.assert_allclose(z, HH_A[:, None, None] + HH_B[:, None, None] * HH_OROG[None, :, :])


def test_hybrid_height_ground_geometric():
    z = height_on_parametric_levels(
        {"a": HH_A, "b": HH_B, "orog": HH_OROG}, SN_HH, h_reference="ground", h_type="geometric"
    )
    np.testing.assert_allclose(
        z, (HH_A[:, None, None] + HH_B[:, None, None] * HH_OROG[None, :, :]) - HH_OROG[None, :, :]
    )


def test_hybrid_height_sea_geopotential():
    z = height_on_parametric_levels(
        {"a": HH_A, "b": HH_B, "orog": HH_OROG}, SN_HH, h_reference="sea", h_type="geopotential"
    )
    np.testing.assert_allclose(z, _ghfgh(HH_A[:, None, None] + HH_B[:, None, None] * HH_OROG[None, :, :]))


def test_hybrid_height_ground_geopotential():
    """Convert the absolute level and surface heights first, then subtract."""
    z = height_on_parametric_levels(
        {"a": HH_A, "b": HH_B, "orog": HH_OROG}, SN_HH, h_reference="ground", h_type="geopotential"
    )
    abs_h = HH_A[:, None, None] + HH_B[:, None, None] * HH_OROG[None, :, :]
    np.testing.assert_allclose(z, _ghfgh(abs_h) - _ghfgh(HH_OROG[None, :, :]))


def test_hybrid_height_a_in_km():
    z_km = height_on_parametric_levels(
        {"a": HH_A / 1000.0, "b": HH_B, "orog": HH_OROG}, SN_HH, units={"a": "km"}, h_reference="sea"
    )
    z_m = height_on_parametric_levels({"a": HH_A, "b": HH_B, "orog": HH_OROG}, SN_HH, h_reference="sea")
    np.testing.assert_allclose(z_km, z_m, rtol=1e-12)


def test_hybrid_height_orog_from_zs(zs_grid):
    """Orog defaults to zs / g (zs in m2/s2) when the term is not given."""
    z = height_on_parametric_levels({"a": HH_A, "b": HH_B}, SN_HH, zs=zs_grid, h_reference="sea")
    orog = zs_grid / constants.g
    np.testing.assert_allclose(z, HH_A[:, None, None] + HH_B[:, None, None] * orog[None, :, :])


def test_hybrid_height_half_levels_bounds():
    a_bnds = np.array([[6000.0, 3000.0], [3000.0, 1000.0]])
    b_bnds = np.array([[0.2, 0.6], [0.6, 1.0]])
    z_full, z_half = height_on_parametric_levels(
        {"a": HH_A, "b": HH_B, "orog": 100.0},
        SN_HH,
        half_terms={"a": a_bnds, "b": b_bnds},
        output=["full", "half"],
        h_reference="sea",
    )
    np.testing.assert_allclose(z_full, [4050.0, 2090.0])
    np.testing.assert_allclose(z_half, [6000.0 + 0.2 * 100, 3000.0 + 0.6 * 100, 1000.0 + 1.0 * 100])


def test_hybrid_height_midpoint_reconstruction():
    # without half terms: "bounds" raises
    with pytest.raises(ValueError, match="half_terms"):
        height_on_parametric_levels(
            {"a": [4500.0, 1500.0], "b": [0.2, 0.7], "orog": 100.0},
            SN_HH,
            output=["full", "half"],
            h_reference="sea",
        )
    # "midpoint" reconstructs with a=0, b=1 at the surface
    z_half = height_on_parametric_levels(
        {"a": [4500.0, 1500.0], "b": [0.2, 0.7], "orog": 100.0},
        SN_HH,
        output="half",
        half_levels="midpoint",
        h_reference="sea",
    )
    # a: [6000, 3000, 0]; b: [0, 0.4, 1]
    np.testing.assert_allclose(z_half, [6000.0, 3000.0 + 0.4 * 100, 100.0])


# --------------------------------------------------------------------------------------
# atmosphere_sleve_coordinate: z = a*ztop + b1*zsurf1 + b2*zsurf2
# --------------------------------------------------------------------------------------

SL_A = np.array([0.5, 0.25])
SL_B1 = np.array([0.5, 0.75])
SL_B2 = np.array([0.0, 0.25])
SL_ZTOP = 30000.0
SL_ZS1 = 100.0
SL_ZS2 = 10.0


def _sleve_expected():
    return SL_A * SL_ZTOP + SL_B1 * SL_ZS1 + SL_B2 * SL_ZS2


def test_sleve_sea_geometric():
    z = height_on_parametric_levels(
        {"a": SL_A, "b1": SL_B1, "b2": SL_B2, "ztop": SL_ZTOP, "zsurf1": SL_ZS1, "zsurf2": SL_ZS2},
        SN_SLEVE,
        h_reference="sea",
        h_type="geometric",
    )
    np.testing.assert_allclose(z, _sleve_expected())


def test_sleve_ground_geometric():
    z = height_on_parametric_levels(
        {"a": SL_A, "b1": SL_B1, "b2": SL_B2, "ztop": SL_ZTOP, "zsurf1": SL_ZS1, "zsurf2": SL_ZS2},
        SN_SLEVE,
        h_reference="ground",
        h_type="geometric",
    )
    np.testing.assert_allclose(z, _sleve_expected() - (SL_ZS1 + SL_ZS2))


def test_sleve_geopotential_options():
    z_sea = height_on_parametric_levels(
        {"a": SL_A, "b1": SL_B1, "b2": SL_B2, "ztop": SL_ZTOP, "zsurf1": SL_ZS1, "zsurf2": SL_ZS2},
        SN_SLEVE,
        h_reference="sea",
        h_type="geopotential",
    )
    z_ground = height_on_parametric_levels(
        {"a": SL_A, "b1": SL_B1, "b2": SL_B2, "ztop": SL_ZTOP, "zsurf1": SL_ZS1, "zsurf2": SL_ZS2},
        SN_SLEVE,
        h_reference="ground",
        h_type="geopotential",
    )
    np.testing.assert_allclose(z_sea, _ghfgh(_sleve_expected()))
    np.testing.assert_allclose(z_ground, _ghfgh(_sleve_expected()) - _ghfgh(SL_ZS1 + SL_ZS2))


def test_sleve_a_without_ztop_raises():
    with pytest.raises(ValueError, match="ztop"):
        height_on_parametric_levels({"a": SL_A, "b1": SL_B1}, SN_SLEVE, h_reference="sea")


def test_sleve_ground_without_zsurf_raises():
    with pytest.raises(ValueError, match="zsurf"):
        height_on_parametric_levels({"a": SL_A}, SN_SLEVE, h_reference="ground", terms={"ztop": SL_ZTOP})


def test_sleve_midpoint_reconstruction():
    z_half = height_on_parametric_levels(
        {"a": [0.5, 0.25], "b1": [0.25, 0.75], "b2": [0.25, 0.75], "ztop": 30000.0, "zsurf1": 100.0, "zsurf2": 10.0},
        SN_SLEVE,
        output="half",
        half_levels="midpoint",
        h_reference="sea",
    )
    # a: [0.5, 0.5, 0]; b1, b2: [0, 0.5, 1]
    np.testing.assert_allclose(z_half, [0.5 * 30000.0, 0.5 * 30000.0 + 0.5 * 110.0, 110.0])


# --------------------------------------------------------------------------------------
# half levels: bounds/midpoint handling and validation
# --------------------------------------------------------------------------------------


def test_missing_half_levels_bounds_raises():
    with pytest.raises(ValueError, match="half_terms"):
        pressure_on_parametric_levels({"sigma": [0.25, 0.75], "ps": 1e5}, SN_SIGMA, output="half")


def test_missing_half_levels_midpoint_ok():
    p_full, p_half = pressure_on_parametric_levels(
        {"sigma": [0.25, 0.75], "ps": 1e5},
        SN_SIGMA,
        output=["full", "half"],
        half_levels="midpoint",
    )
    np.testing.assert_allclose(p_full, [2.5e4, 7.5e4])
    np.testing.assert_allclose(p_half, [0.0, 5e4, 1e5])


def test_midpoint_reconstruction_non_equidistant():
    # full sigma [0.2, 0.7] -> interfaces [0, 0.4, 1] (valid: top ~0, monotonic)
    p_half = pressure_on_parametric_levels(
        {"sigma": [0.2, 0.7], "ps": 1e5}, SN_SIGMA, output="half", half_levels="midpoint"
    )
    np.testing.assert_allclose(p_half, [0.0, 4e4, 1e5], atol=1e-6)


def test_midpoint_validation_failure_top_not_zero():
    with pytest.raises(ValueError, match="approximately 0"):
        pressure_on_parametric_levels(
            {"sigma": [0.4, 0.6, 0.8], "ps": 1e5},
            SN_SIGMA,
            output="half",
            half_levels="midpoint",
        )


def test_midpoint_validation_failure_non_monotonic():
    # interfaces reconstruct to [0, 0.4, 0.3, 1]: top ~ 0 but not monotonic
    with pytest.raises(ValueError, match="not monotonic"):
        pressure_on_parametric_levels(
            {"sigma": [0.2, 0.35, 0.65], "ps": 1e5},
            SN_SIGMA,
            output="half",
            half_levels="midpoint",
        )


def test_midpoint_unsupported_coordinate():
    with pytest.raises(ValueError, match="not supported"):
        pressure_on_parametric_levels({"lev": [1.0, 2.0], "p0": 1e5}, SN_LNP, output="half", half_levels="midpoint")


def test_half_levels_and_full_levels_independent_lengths():
    # a half-level length inconsistent with the full-level length must fail
    with pytest.raises(ValueError, match="number of full levels"):
        pressure_on_parametric_levels(
            {"sigma": [0.2, 0.7], "ps": 1e5}, SN_SIGMA, half_terms={"sigma": [0.0, 0.3, 0.6, 1.0]}
        )


# --------------------------------------------------------------------------------------
# level orders
# --------------------------------------------------------------------------------------


def test_sigma_both_orders():
    sigma_td = np.array([0.1, 0.5, 0.9])
    sigma_bu = sigma_td[::-1]
    ps = 1e5

    p_td = pressure_on_parametric_levels({"sigma": sigma_td, "ps": ps}, SN_SIGMA)
    p_bu = pressure_on_parametric_levels({"sigma": sigma_bu, "ps": ps}, SN_SIGMA)
    np.testing.assert_allclose(p_bu, p_td[::-1])
    np.testing.assert_allclose(p_td, sigma_td * ps)

    # explicit order takes priority over the auto-detection
    p_exp = pressure_on_parametric_levels({"sigma": sigma_bu, "ps": ps}, SN_SIGMA, level_order="surface_to_top")
    np.testing.assert_allclose(p_exp, p_bu)


def test_half_bounds_both_orders():
    ps = 1e5
    # top -> surface
    p_td = pressure_on_parametric_levels(
        {"sigma": [0.2, 0.7], "ps": ps},
        SN_SIGMA,
        half_terms={"sigma": [[0.0, 0.5], [0.5, 1.0]]},
        output=["full", "half"],
    )
    # surface -> top: bounds rows list the interfaces in the order of the levels
    p_bu = pressure_on_parametric_levels(
        {"sigma": [0.7, 0.2], "ps": ps},
        SN_SIGMA,
        half_terms={"sigma": [[1.0, 0.5], [0.5, 0.0]]},
        output=["full", "half"],
        level_order="surface_to_top",
    )
    np.testing.assert_allclose(p_td[0], [2e4, 7e4])
    np.testing.assert_allclose(p_td[1], [0.0, 5e4, 1e5])
    np.testing.assert_allclose(p_bu[0], p_td[0][::-1])
    np.testing.assert_allclose(p_bu[1], p_td[1][::-1])


def test_height_coordinate_surface_to_top():
    a = HH_A[::-1]
    b = HH_B[::-1]
    z_bu = height_on_parametric_levels({"a": a, "b": b, "orog": 100.0}, SN_HH, h_reference="sea")
    z_td = height_on_parametric_levels({"a": HH_A, "b": HH_B, "orog": 100.0}, SN_HH, h_reference="sea")
    np.testing.assert_allclose(z_bu, z_td[::-1])


# --------------------------------------------------------------------------------------
# units
# --------------------------------------------------------------------------------------


def test_incompatible_units_raise():
    with pytest.raises(ValueError, match="Incompatible units"):
        pressure_on_parametric_levels({"sigma": [0.2, 0.7], "ps": 1e5}, SN_SIGMA, units={"ps": "K"})


def test_hybrid_height_orog_in_km():
    z = height_on_parametric_levels(
        {"a": HH_A, "b": HH_B, "orog": HH_OROG / 1000.0}, SN_HH, units={"orog": "km"}, h_reference="sea"
    )
    np.testing.assert_allclose(z, HH_A[:, None, None] + HH_B[:, None, None] * HH_OROG[None, :, :])


# --------------------------------------------------------------------------------------
# term parsing
# --------------------------------------------------------------------------------------


def test_upper_case_term_keys():
    p = pressure_on_parametric_levels(
        {"SIGMA": [0.2, 0.7], "PS": 1000.0}, "ATMOSPHERE_SIGMA_COORDINATE", units={"PS": "hPa"}
    )
    np.testing.assert_allclose(p, [2e4, 7e4])


def test_unknown_term_raises():
    with pytest.raises(ValueError, match="Unknown CF formula term"):
        pressure_on_parametric_levels({"sigma": [0.2, 0.7], "ps": 1e5, "foo": 1.0}, SN_SIGMA)


def test_unsupported_standard_name_raises():
    with pytest.raises(ValueError, match="Unsupported CF vertical coordinate"):
        pressure_on_parametric_levels({"ps": 1e5}, "atmosphere_foo_coordinate")


def test_level_terms_must_be_1d():
    with pytest.raises(ValueError, match="1D"):
        pressure_on_parametric_levels({"sigma": [[0.2, 0.7]], "ps": 1e5}, SN_SIGMA)


def test_surface_term_not_allowed_in_half_terms():
    with pytest.raises(ValueError, match="surface term"):
        pressure_on_parametric_levels({"sigma": [0.2, 0.7]}, SN_SIGMA, half_terms={"ps": [1e5, 1e5, 1e5]})


def test_terms_override_data():
    p = pressure_on_parametric_levels({"sigma": [0.1, 0.2], "ps": 1e5}, SN_SIGMA, terms={"sigma": [0.2, 0.7]})
    np.testing.assert_allclose(p, [2e4, 7e4])


def test_no_level_terms_raises():
    with pytest.raises(ValueError, match="number of levels"):
        pressure_on_parametric_levels({"ps": 1e5}, SN_SIGMA)


def test_dataclass_carrier():
    coord = ParametricCoordinate(
        standard_name=SN_SIGMA,
        full={"sigma": np.array([0.2, 0.7])},
        half={"sigma": np.array([0.0, 0.5, 1.0])},
        surface={"ps": 1e5},
        units={"PS": "hPa"},
        level_order="top_to_surface",
    )
    # ps = 1e5 hPa = 1e7 Pa
    p_full, p_half = pressure_on_parametric_levels(coord, output=["full", "half"])
    np.testing.assert_allclose(p_full, [2e6, 7e6])
    np.testing.assert_allclose(p_half, [0.0, 5e6, 1e7])


def test_dataclass_requires_standard_name():
    coord = ParametricCoordinate(standard_name="", full={"sigma": [0.5]}, surface={"ps": 1e5})
    with pytest.raises(ValueError):
        pressure_on_parametric_levels(coord)


def test_mapping_requires_standard_name():
    with pytest.raises(ValueError, match="standard_name"):
        pressure_on_parametric_levels({"sigma": [0.2, 0.7], "ps": 1e5})


def test_output_validation():
    with pytest.raises(ValueError, match="At least one output"):
        pressure_on_parametric_levels({"sigma": [0.2, 0.7], "ps": 1e5}, SN_SIGMA, output=[])
    with pytest.raises(ValueError, match="Unknown output type"):
        pressure_on_parametric_levels({"sigma": [0.2, 0.7], "ps": 1e5}, SN_SIGMA, output="level")
    with pytest.raises(ValueError, match="Unknown output type"):
        height_on_parametric_levels({"a": [1000.0], "b": [1.0]}, SN_HH, output="alpha")


def test_bad_half_levels_and_order_and_htype():
    with pytest.raises(ValueError, match="half_levels"):
        pressure_on_parametric_levels({"sigma": [0.2, 0.7], "ps": 1e5}, SN_SIGMA, half_levels="guess")
    with pytest.raises(ValueError, match="level_order"):
        pressure_on_parametric_levels({"sigma": [0.2, 0.7], "ps": 1e5}, SN_SIGMA, level_order="sideways")
    with pytest.raises(ValueError, match="h_type"):
        height_on_parametric_levels({"a": [1000.0], "b": [1.0]}, SN_HH, h_type="radar")


# --------------------------------------------------------------------------------------
# height-based coordinates are rejected by the pressure function
# --------------------------------------------------------------------------------------


def test_height_coordinate_in_pressure_function_raises():
    with pytest.raises(ValueError, match="height_on_parametric_levels"):
        pressure_on_parametric_levels({"a": HH_A, "b": HH_B, "orog": 100.0}, SN_HH)
    with pytest.raises(ValueError, match="height_on_parametric_levels"):
        pressure_on_parametric_levels(
            {"a": SL_A, "b1": SL_B1, "b2": SL_B2, "ztop": SL_ZTOP, "zsurf1": SL_ZS1, "zsurf2": SL_ZS2},
            SN_SLEVE,
        )


# --------------------------------------------------------------------------------------
# full_levels_are_midpoints helper
# --------------------------------------------------------------------------------------


def test_full_levels_are_midpoints_helper():
    p_half = np.array([0.0, 5e4, 1e5])
    assert full_levels_are_midpoints(0.5 * (p_half[:-1] + p_half[1:]), p_half)
    assert not full_levels_are_midpoints(np.array([2e4, 7e4]), p_half)
    with pytest.raises(ValueError, match="one more level"):
        full_levels_are_midpoints(np.array([1.0, 2.0, 3.0]), np.array([1.0, 2.0]))


# --------------------------------------------------------------------------------------
# equality with the hybrid array functions (IFS 137 A/B)
# --------------------------------------------------------------------------------------


def test_ifs137_pressure_matches_hybrid(sp_grid):
    A, B = _ifs137()
    out = ["full", "half", "alpha", "delta"]
    res_p = pressure_on_parametric_levels({"ps": sp_grid}, SN_HSP, half_terms={"ap": A, "b": B}, output=out)
    res_h = vertical_array.pressure_on_hybrid_levels(sp_grid, A, B, output=out)
    assert isinstance(res_p, tuple) and len(res_p) == 4
    for a, b in zip(res_p, res_h):
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=0.0)


def test_ifs137_pressure_midpoint_full_levels_match_hybrid(sp_grid):
    A, B = _ifs137()
    ap_mid = 0.5 * (A[:-1] + A[1:])
    b_mid = 0.5 * (B[:-1] + B[1:])
    out = ["full", "half"]
    res_p = pressure_on_parametric_levels(
        {"ps": sp_grid},
        SN_HSP,
        terms={"ap": ap_mid, "b": b_mid},
        half_terms={"ap": A, "b": B},
        output=out,
    )
    res_h = vertical_array.pressure_on_hybrid_levels(sp_grid, A, B, output=out)
    for a, b in zip(res_p, res_h):
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=0.0)


def test_ifs137_pressure_surface_to_top_matches_hybrid(sp_grid):
    A, B = _ifs137()
    out = ["full", "half", "alpha", "delta"]
    res_p = pressure_on_parametric_levels(
        {"ps": sp_grid},
        SN_HSP,
        half_terms={"ap": A[::-1], "b": B[::-1]},
        output=out,
        level_order="surface_to_top",
    )
    res_h = vertical_array.pressure_on_hybrid_levels(sp_grid, A, B, output=out)
    for a, b in zip(res_p, res_h):
        # results keep the input (surface->top) order: flip back before comparing
        np.testing.assert_allclose(np.flip(a, axis=0), b, rtol=1e-10, atol=0.0)


def test_ifs137_pressure_a_p0_form_uses_p0(sp_grid):
    A, B = _ifs137()
    p0 = 1e5
    # a = A / p0, b = B at half levels: identical coordinate, delegated to hybrid
    res_p = pressure_on_parametric_levels(
        {"ps": sp_grid},
        SN_HSP,
        terms={"p0": p0},
        half_terms={"a": A / p0, "b": B},
        output=["full", "half"],
    )
    res_h = vertical_array.pressure_on_hybrid_levels(sp_grid, A, B, output=["full", "half"])
    for a, b in zip(res_p, res_h):
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=0.0)


def test_sigma_half_only_matches_hybrid(sp_grid):
    # sigma=B, ptop=0 is A-B-linear with A = 0 and B = sigma
    _, B = _ifs137()
    res_p = pressure_on_parametric_levels({"ps": sp_grid}, SN_SIGMA, half_terms={"sigma": B}, output=["full", "half"])
    res_h = vertical_array.pressure_on_hybrid_levels(sp_grid, np.zeros_like(B), B, output=["full", "half"])
    for a, b in zip(res_p, res_h):
        np.testing.assert_allclose(a, b, rtol=1e-10, atol=0.0)


# --------------------------------------------------------------------------------------
# height_on_parametric_levels: pressure-based coordinates via the hydrostatic path
# --------------------------------------------------------------------------------------


@pytest.mark.parametrize("h_type", ["geometric", "geopotential"])
@pytest.mark.parametrize("h_reference", ["ground", "sea"])
def test_ifs137_height_matches_hybrid(sp_grid, zs_grid, tq_grid, h_type, h_reference):
    t, q = tq_grid
    A, B = _ifs137()
    h_p = height_on_parametric_levels(
        {"ps": sp_grid},
        SN_HSP,
        half_terms={"ap": A, "b": B},
        t=t,
        q=q,
        zs=zs_grid,
        h_type=h_type,
        h_reference=h_reference,
    )
    h_h = vertical_array.height_on_hybrid_levels(t, q, zs_grid, sp_grid, A, B, h_type=h_type, h_reference=h_reference)
    np.testing.assert_allclose(h_p, h_h, rtol=1e-10, atol=1e-6)


def test_height_pressure_based_surface_to_top(sp_grid, zs_grid, tq_grid):
    t, q = tq_grid
    A, B = _ifs137()
    h_p = height_on_parametric_levels(
        {"ps": sp_grid},
        SN_HSP,
        half_terms={"ap": A[::-1], "b": B[::-1]},
        t=np.flip(t, axis=0),
        q=np.flip(q, axis=0),
        zs=zs_grid,
    )
    h_h = vertical_array.height_on_hybrid_levels(t, q, zs_grid, sp_grid, A, B)
    np.testing.assert_allclose(np.flip(h_p, axis=0), h_h, rtol=1e-10, atol=1e-6)


def test_height_pressure_based_requires_t_q():
    A, B = _ifs137()
    with pytest.raises(ValueError, match="t and q are required"):
        height_on_parametric_levels({"ps": 9e4}, SN_HSP, half_terms={"ap": A, "b": B}, zs=100.0)


def test_height_pressure_based_requires_ps():
    # sigma full and half levels given but no ps
    with pytest.raises(ValueError, match="ps"):
        height_on_parametric_levels(
            {"sigma": [0.2, 0.7]},
            SN_SIGMA,
            half_terms={"sigma": [0.0, 0.5, 1.0]},
            t=np.array([280.0, 260.0]),
            q=np.array([1e-3, 5e-4]),
            zs=0.0,
        )


def test_height_pressure_based_half_output_raises(sp_grid):
    A, B = _ifs137()
    t = np.full(137, 260.0)
    q = np.full(137, 1e-3)
    with pytest.raises(ValueError, match="half levels"):
        height_on_parametric_levels(
            {"ps": sp_grid}, SN_HSP, half_terms={"ap": A, "b": B}, t=t, q=q, zs=100.0, output="half"
        )


def test_height_pressure_based_nonmidpoint_raises():
    # full sigma [0.2, 0.7] with bounds [0, 0.5, 1]: not midpoints -> refuse
    with pytest.raises(ValueError, match="midpoints"):
        height_on_parametric_levels(
            {"sigma": [0.2, 0.7], "ps": 1e5},
            SN_SIGMA,
            half_terms={"sigma": [0.0, 0.5, 1.0]},
            t=np.array([280.0, 260.0]),
            q=np.array([1e-3, 5e-4]),
            zs=0.0,
        )


def test_height_sigma_ln_pressure_half_only_generic():
    """Non A-B-linear coordinate: the hydrostatic path uses the formula half-level pressures."""
    p0 = 1e5
    ps = 9.5e4
    eta_h = np.array([0.25, 0.5, 1.0])
    b_h = np.array([0.0, 0.0, 1.0])
    p_half = p0 * eta_h * (ps / p0) ** b_h

    t = np.array([280.0, 260.0])
    q = np.array([1e-3, 5e-4])
    zs = 50.0 * constants.g

    h = height_on_parametric_levels({"p0": p0, "ps": ps}, SN_HSLP, half_terms={"eta": eta_h, "b": b_h}, t=t, q=q, zs=zs)
    # equivalent hybrid run: p = A + B*ps with A = p_half and B = 0
    h_ref = vertical_array.height_on_hybrid_levels(t, q, zs, ps, p_half, np.zeros(3))
    np.testing.assert_allclose(h, h_ref, rtol=1e-12, atol=1e-8)


def test_height_pressure_based_level_count_must_match(sp_grid):
    A, B = _ifs137()
    with pytest.raises(ValueError, match="all the 137 full levels"):
        height_on_parametric_levels(
            {"ps": sp_grid},
            SN_HSP,
            half_terms={"ap": A, "b": B},
            t=np.full((136, 2, 3), 260.0),
            q=np.full((136, 2, 3), 1e-3),
            zs=100.0,
        )


# --------------------------------------------------------------------------------------
# vertical_dim
# --------------------------------------------------------------------------------------


def test_pressure_vertical_dim(sp_grid):
    sigma = np.array([0.2, 0.7])
    p0 = pressure_on_parametric_levels({"sigma": sigma, "ps": sp_grid}, SN_SIGMA, half_terms={"sigma": [0.0, 0.5, 1.0]})
    p1 = pressure_on_parametric_levels(
        {"sigma": sigma, "ps": sp_grid}, SN_SIGMA, half_terms={"sigma": [0.0, 0.5, 1.0]}, vertical_dim=1
    )
    np.testing.assert_allclose(np.moveaxis(p1, 1, 0), p0)
    assert p1.shape == (2, 2, 3)


def test_height_formula_vertical_dim():
    z = height_on_parametric_levels({"a": HH_A, "b": HH_B, "orog": HH_OROG}, SN_HH, h_reference="sea", vertical_dim=1)
    np.testing.assert_allclose(np.moveaxis(z, 1, 0), HH_A[:, None, None] + HH_B[:, None, None] * HH_OROG[None, :, :])


# --------------------------------------------------------------------------------------
# interpolate_parametric_to_pressure_levels
# --------------------------------------------------------------------------------------

TARGET_P = np.array([85000.0, 50000.0, 20000.0])


def _field(nlev):
    """(nlev, 2, 3) field on the levels of the IFS 137 coordinate."""
    return 273.0 + np.linspace(-40.0, 10.0, nlev)[:, None, None] + np.arange(6).reshape(1, 2, 3)


def test_interp_to_pressure_ifs137_matches_hybrid(sp_grid):
    A, B = _ifs137()
    data = _field(137)
    res = interpolate_parametric_to_pressure_levels(
        data, TARGET_P, SN_HSP, terms={"ps": sp_grid}, half_terms={"ap": A, "b": B}
    )
    ref = vertical_array.interpolate_hybrid_to_pressure_levels(data, TARGET_P, sp_grid, A, B)
    assert res.shape == (3, 2, 3)
    np.testing.assert_array_equal(res, ref)


def test_interp_to_pressure_midpoint_full_levels_match_hybrid(sp_grid):
    A, B = _ifs137()
    data = _field(137)
    res = interpolate_parametric_to_pressure_levels(
        data,
        TARGET_P,
        SN_HSP,
        terms={"ps": sp_grid, "ap": 0.5 * (A[:-1] + A[1:]), "b": 0.5 * (B[:-1] + B[1:])},
        half_terms={"ap": A, "b": B},
    )
    ref = vertical_array.interpolate_hybrid_to_pressure_levels(data, TARGET_P, sp_grid, A, B)
    np.testing.assert_array_equal(res, ref)


def test_interp_to_pressure_sigma_matches_hybrid(sp_grid):
    """Sigma with half-level terms only (p = ptop + sigma * (ps - ptop) = A + B * ps)."""
    sigma = np.linspace(0.01, 1.0, 11)
    ptop = 200.0
    data = _field(10)
    res = interpolate_parametric_to_pressure_levels(
        data, TARGET_P, SN_SIGMA, terms={"ps": sp_grid, "ptop": ptop}, half_terms={"sigma": sigma}
    )
    ref = vertical_array.interpolate_hybrid_to_pressure_levels(data, TARGET_P, sp_grid, ptop * (1 - sigma), sigma)
    np.testing.assert_array_equal(res, ref)


@pytest.mark.parametrize("interpolation", ["linear", "log", "nearest"])
def test_interp_to_pressure_interpolation_and_aux_layers_match_hybrid(sp_grid, interpolation):
    A, B = _ifs137()
    data = _field(137)
    target = np.array([102000.0, 85000.0, 50000.0])
    aux_bottom_data = np.full((2, 3), -1.0)
    aux_top_data = np.full((2, 3), 999.0)
    res = interpolate_parametric_to_pressure_levels(
        data,
        target,
        SN_HSP,
        terms={"ps": sp_grid},
        half_terms={"ap": A, "b": B},
        interpolation=interpolation,
        aux_bottom_data=aux_bottom_data,
        aux_bottom_p=105000.0,
        aux_top_data=aux_top_data,
        aux_top_p=1.0,
        alpha_top="arpege",
    )
    ref = vertical_array.interpolate_hybrid_to_pressure_levels(
        data,
        target,
        sp_grid,
        A,
        B,
        interpolation=interpolation,
        aux_bottom_data=aux_bottom_data,
        aux_bottom_p=105000.0,
        aux_top_data=aux_top_data,
        aux_top_p=1.0,
        alpha_top="arpege",
    )
    np.testing.assert_array_equal(res, ref)
    # without the auxiliary layers the first target (102000 Pa, below the surface) has no value,
    # while the auxiliary extrapolation point fills it in
    plain = interpolate_parametric_to_pressure_levels(
        data, target, SN_HSP, terms={"ps": sp_grid}, half_terms={"ap": A, "b": B}, interpolation=interpolation
    )
    ref_plain = vertical_array.interpolate_hybrid_to_pressure_levels(
        data, target, sp_grid, A, B, interpolation=interpolation
    )
    np.testing.assert_array_equal(plain, ref_plain)
    if interpolation == "nearest":
        # nearest neighbour has no notion of an out-of-range target
        np.testing.assert_array_equal(plain[0], data[-1])
    else:
        assert np.all(np.isnan(plain[0])), plain[:, 0, 0]
    # the auxiliary layer fills the out-of-range target in
    assert np.all(np.isfinite(res[0])), res[:, 0, 0]
    # the auxiliary points are outside the level range, so the in-range targets do not change
    np.testing.assert_array_equal(res[1:], plain[1:])


def test_interp_to_pressure_subset_vertical_dim_and_order(sp_grid):
    A, B = _ifs137()
    data = _field(137)

    # a bottom contiguous subset of the levels, as in the hybrid functions
    sub = data[40:]
    res = interpolate_parametric_to_pressure_levels(
        sub, TARGET_P, SN_HSP, terms={"ps": sp_grid}, half_terms={"ap": A, "b": B}
    )
    ref = vertical_array.interpolate_hybrid_to_pressure_levels(sub, TARGET_P, sp_grid, A, B)
    np.testing.assert_array_equal(res, ref)

    # vertical axis at another position
    res_vd = interpolate_parametric_to_pressure_levels(
        np.moveaxis(data, 0, 1),
        TARGET_P,
        SN_HSP,
        terms={"ps": sp_grid},
        half_terms={"ap": A, "b": B},
        vertical_dim=1,
    )
    np.testing.assert_array_equal(np.moveaxis(res_vd, 0, 1), ref)

    # surface -> top input order: the 1D list of target levels keeps its own order
    res_rev = interpolate_parametric_to_pressure_levels(
        np.flip(data, axis=0),
        TARGET_P,
        SN_HSP,
        terms={"ps": sp_grid},
        half_terms={"ap": A[::-1], "b": B[::-1]},
        level_order="surface_to_top",
    )
    np.testing.assert_array_equal(res_rev, ref)


def test_interp_to_pressure_multidimensional_target(sp_grid):
    A, B = _ifs137()
    data = _field(137)
    target = np.array([0.9, 0.5, 0.2])[:, None, None] * sp_grid[None, :, :]
    res = interpolate_parametric_to_pressure_levels(
        data, target, SN_HSP, terms={"ps": sp_grid}, half_terms={"ap": A, "b": B}
    )
    ref = vertical_array.interpolate_hybrid_to_pressure_levels(data, target, sp_grid, A, B)
    np.testing.assert_array_equal(res, ref)


def test_interp_to_pressure_nonmidpoint_sigma_uses_the_true_levels():
    """CF full levels are not the midpoints of the bounds: interpolate at the true pressures."""
    data = np.array([1.0, 2.0])
    target = np.array([20000.0, 30000.0, 70000.0])
    res = interpolate_parametric_to_pressure_levels(
        data,
        target,
        SN_SIGMA,
        terms={"sigma": [0.2, 0.7], "ps": 1e5},
        half_terms={"sigma": [0.0, 0.5, 1.0]},
    )
    # full level pressures are 2e4 and 7e4 Pa: no NaN for the targets inside that range
    np.testing.assert_allclose(res, [1.0, 1.2, 2.0])
    assert np.all(np.isfinite(res))

    # with the hybrid (midpoint) definition of the same interfaces the levels sit at
    # 2.5e4 and 7.5e4 Pa, and the target at 2e4 Pa is out of range
    midpoint = interpolate_parametric_to_pressure_levels(
        data, target, SN_SIGMA, terms={"ps": 1e5}, half_terms={"sigma": [0.0, 0.5, 1.0]}
    )
    assert np.isnan(midpoint[0])
    np.testing.assert_allclose(midpoint[1:], [1.1, 1.9])


def test_interp_to_pressure_full_terms_without_half_terms():
    """Full-level terms alone are enough to interpolate to pressure levels."""
    data = np.array([1.0, 2.0])
    sigma = np.array([0.2, 0.7])
    res = interpolate_parametric_to_pressure_levels(data, [30000.0], SN_SIGMA, terms={"sigma": sigma, "ps": 1e5})
    np.testing.assert_allclose(res, np.interp([30000.0], sigma * 1e5, data))
    np.testing.assert_allclose(res, [1.2])


def test_interp_to_pressure_sigma_ln_pressure_generic():
    """The non-linear sigma-ln-pressure coordinate always takes the generic route."""
    p0 = 1e5
    ps = 9.5e4
    eta = np.array([0.2, 0.7])
    b = np.array([0.0, 1.0])
    eta_h = np.array([0.0, 0.5, 1.0])
    b_h = np.array([0.0, 0.0, 1.0])
    data = np.array([1.0, 2.0])
    target = np.array([25000.0, 40000.0])

    p_full = p0 * eta * (ps / p0) ** b
    p_half = p0 * eta_h * (ps / p0) ** b_h
    assert not full_levels_are_midpoints(p_full, p_half)

    res = interpolate_parametric_to_pressure_levels(
        data,
        target,
        SN_HSLP,
        terms={"eta": eta, "b": b, "p0": p0, "ps": ps},
        half_terms={"eta": eta_h, "b": b_h},
    )
    np.testing.assert_allclose(res, np.interp(target, p_full, data))

    # not delegated: the hybrid definition of the same interfaces gives other values
    ref = vertical_array.interpolate_hybrid_to_pressure_levels(data, target, ps, p_half, np.zeros(3))
    assert not np.allclose(res, ref)


def test_interp_to_pressure_ln_pressure_half_only_matches_hybrid():
    lev_h = np.linspace(0.5, 10.5, 9)
    p0 = 1e5
    data = np.arange(8.0)
    target = np.array([4000.0, 400.0])
    res = interpolate_parametric_to_pressure_levels(data, target, SN_LNP, terms={"p0": p0}, half_terms={"lev": lev_h})
    ref = vertical_array.interpolate_hybrid_to_pressure_levels(
        data, target, np.asarray(0.0), p0 * np.exp(-lev_h), np.zeros(9)
    )
    np.testing.assert_array_equal(res, ref)
    # the hybrid definition interpolates linearly in pressure at the midpoints of the interface pressures
    p_half = p0 * np.exp(-lev_h)
    p_full = 0.5 * (p_half[:-1] + p_half[1:])
    np.testing.assert_allclose(res, np.interp(target, p_full[::-1], data[::-1]))


def test_interp_to_pressure_units_and_omitted_terms(sp_grid):
    sigma = np.array([0.2, 0.7])
    data = np.array([1.0, 2.0])
    res = interpolate_parametric_to_pressure_levels(
        data, [30000.0], SN_SIGMA, terms={"sigma": sigma, "ps": 1000.0}, units={"ps": "hPa"}
    )
    np.testing.assert_allclose(res, [1.2])
    # sigma without ptop: p = sigma * ps
    res = interpolate_parametric_to_pressure_levels(
        data, [30000.0], SN_SIGMA, terms={"sigma": sigma, "ps": 1e5}, half_terms={"sigma": [0.0, 0.5, 1.0]}
    )
    np.testing.assert_allclose(res, [1.2])


def test_interp_to_pressure_height_based_coordinates_raise():
    with pytest.raises(ValueError, match="interpolate_parametric_to_height_levels"):
        interpolate_parametric_to_pressure_levels(
            np.array([1.0, 2.0]), [1000.0], SN_HH, terms={"a": HH_A, "b": HH_B, "orog": 100.0}
        )
    with pytest.raises(ValueError, match="interpolate_parametric_to_height_levels"):
        interpolate_parametric_to_pressure_levels(
            np.array([1.0, 2.0]),
            [1000.0],
            SN_SLEVE,
            terms={"a": SL_A, "b1": SL_B1, "b2": SL_B2, "ztop": SL_ZTOP, "zsurf1": SL_ZS1, "zsurf2": SL_ZS2},
        )


def test_interp_to_pressure_validation(sp_grid):
    A, B = _ifs137()
    data = _field(137)
    with pytest.raises(ValueError, match="half_levels"):
        interpolate_parametric_to_pressure_levels(
            data, TARGET_P, SN_HSP, terms={"ps": sp_grid}, half_terms={"ap": A, "b": B}, half_levels="bounds?"
        )
    with pytest.raises(ValueError, match="Unknown method"):
        interpolate_parametric_to_pressure_levels(
            data, TARGET_P, SN_HSP, terms={"ps": sp_grid}, half_terms={"ap": A, "b": B}, alpha_top="other"
        )
    with pytest.raises(ValueError, match="interpolation"):
        interpolate_parametric_to_pressure_levels(
            data, TARGET_P, SN_HSP, terms={"ps": sp_grid}, half_terms={"ap": A, "b": B}, interpolation="cubic"
        )
    # more levels than the coordinate defines
    with pytest.raises(ValueError, match="49 full levels"):
        interpolate_parametric_to_pressure_levels(
            data, TARGET_P, SN_HSP, terms={"ps": sp_grid}, half_terms={"ap": A[:50], "b": B[:50]}
        )


# --------------------------------------------------------------------------------------
# interpolate_parametric_to_height_levels
# --------------------------------------------------------------------------------------

TARGET_H = np.array([500.0, 5000.0, 20000.0])


@pytest.mark.parametrize("h_reference", ["ground", "sea"])
@pytest.mark.parametrize("h_type", ["geometric", "geopotential"])
def test_interp_to_height_ifs137_matches_hybrid(sp_grid, zs_grid, tq_grid, h_type, h_reference):
    A, B = _ifs137()
    t, q = tq_grid
    data = t + 1.0
    res = interpolate_parametric_to_height_levels(
        data,
        TARGET_H,
        SN_HSP,
        terms={"ps": sp_grid},
        half_terms={"ap": A, "b": B},
        t=t,
        q=q,
        zs=zs_grid,
        h_type=h_type,
        h_reference=h_reference,
    )
    ref = vertical_array.interpolate_hybrid_to_height_levels(
        data, TARGET_H, t, q, zs_grid, sp_grid, A, B, h_type=h_type, h_reference=h_reference
    )
    np.testing.assert_array_equal(res, ref)


def test_interp_to_height_ifs137_subset_vertical_dim_and_order(sp_grid, zs_grid, tq_grid):
    A, B = _ifs137()
    t, q = tq_grid
    sub_t, sub_q, sub_d = t[100:], q[100:], t[100:] + 1.0
    res = interpolate_parametric_to_height_levels(
        sub_d,
        [3000.0],
        SN_HSP,
        terms={"ps": sp_grid},
        half_terms={"ap": A, "b": B},
        t=sub_t,
        q=sub_q,
        zs=zs_grid,
    )
    ref = vertical_array.interpolate_hybrid_to_height_levels(sub_d, [3000.0], sub_t, sub_q, zs_grid, sp_grid, A, B)
    np.testing.assert_array_equal(res, ref)

    res_vd = interpolate_parametric_to_height_levels(
        np.moveaxis(sub_d, 0, 1),
        [3000.0],
        SN_HSP,
        terms={"ps": sp_grid},
        half_terms={"ap": A, "b": B},
        t=np.moveaxis(sub_t, 0, 1),
        q=np.moveaxis(sub_q, 0, 1),
        zs=zs_grid,
        vertical_dim=1,
    )
    np.testing.assert_array_equal(np.moveaxis(res_vd, 0, 1), res)

    res_rev = interpolate_parametric_to_height_levels(
        np.flip(sub_d, axis=0),
        [3000.0],
        SN_HSP,
        terms={"ps": sp_grid},
        half_terms={"ap": A[::-1], "b": B[::-1]},
        t=np.flip(sub_t, axis=0),
        q=np.flip(sub_q, axis=0),
        zs=zs_grid,
        level_order="surface_to_top",
    )
    np.testing.assert_array_equal(res_rev, res)


def test_interp_to_height_hybrid_height_formula():
    """Hybrid height: the heights come from the formula, t and q are not needed."""
    fld = np.stack([np.full((2, 2), 1.0), np.full((2, 2), 2.0)])
    z_abs = HH_A[:, None, None] + HH_B[:, None, None] * HH_OROG[None, :, :]
    target = [2500.0]

    res = interpolate_parametric_to_height_levels(
        fld, target, SN_HH, terms={"a": HH_A, "b": HH_B, "orog": HH_OROG}, h_reference="ground"
    )
    h = z_abs - HH_OROG[None, :, :]
    f = (target[0] - h[1]) / (h[0] - h[1])
    np.testing.assert_allclose(res[0], 2.0 + f * (1.0 - 2.0))
    np.testing.assert_allclose(res, vertical_array.interpolate_monotonic(data=fld, coords=h, target_coords=target))

    res = interpolate_parametric_to_height_levels(
        fld, target, SN_HH, terms={"a": HH_A, "b": HH_B, "orog": HH_OROG}, h_reference="sea", h_type="geopotential"
    )
    np.testing.assert_allclose(
        res, vertical_array.interpolate_monotonic(data=fld, coords=_ghfgh(z_abs), target_coords=target)
    )


def test_interp_to_height_hybrid_height_half_only_and_midpoint():
    a_bnds = np.array([[6000.0, 3000.0], [3000.0, 1000.0]])
    b_bnds = np.array([[0.2, 0.6], [0.6, 1.0]])
    fld = np.stack([np.full((2, 2), 1.0), np.full((2, 2), 2.0)])
    target = [2500.0]
    z_half = a_bnds + b_bnds * 100.0
    z = 0.5 * (z_half[:, 0] + z_half[:, 1])
    res = interpolate_parametric_to_height_levels(
        fld,
        target,
        SN_HH,
        terms={"orog": 100.0},
        half_terms={"a": a_bnds, "b": b_bnds},
        h_reference="sea",
    )
    np.testing.assert_allclose(res, vertical_array.interpolate_monotonic(data=fld, coords=z, target_coords=target))
    # the same coordinate, with the full-level terms given as the midpoints of the bounds
    res_mid = interpolate_parametric_to_height_levels(
        fld,
        target,
        SN_HH,
        terms={
            "a": 0.5 * (a_bnds[:, 0] + a_bnds[:, 1]),
            "b": 0.5 * (b_bnds[:, 0] + b_bnds[:, 1]),
            "orog": 100.0,
        },
        half_terms={"a": a_bnds, "b": b_bnds},
        h_reference="sea",
    )
    np.testing.assert_allclose(res_mid, res, rtol=1e-12)


def test_interp_to_height_sleve_formula():
    """SLEVE: the heights come from the formula."""
    terms = {"a": SL_A, "b1": SL_B1, "b2": SL_B2, "ztop": SL_ZTOP, "zsurf1": SL_ZS1, "zsurf2": SL_ZS2}
    fld = np.stack([np.full((2, 2), 1.0), np.full((2, 2), 2.0)])
    target = [10000.0]
    res = interpolate_parametric_to_height_levels(fld, target, SN_SLEVE, terms=terms, h_reference="sea")
    np.testing.assert_allclose(
        res,
        vertical_array.interpolate_monotonic(data=fld, coords=_sleve_expected()[:, None, None], target_coords=target),
    )
    res = interpolate_parametric_to_height_levels(fld, target, SN_SLEVE, terms=terms, h_reference="ground")
    np.testing.assert_allclose(
        res,
        vertical_array.interpolate_monotonic(
            data=fld, coords=(_sleve_expected() - (SL_ZS1 + SL_ZS2))[:, None, None], target_coords=target
        ),
    )


def test_interp_to_height_sigma_ln_pressure_generic_matches_hybrid():
    """Non-A-B-linear coordinate: the hydrostatic heights at the formula pressures."""
    p0 = 1e5
    eta_f = np.array([0.2, 0.7])
    # the midpoints of these interfaces are exactly p0 * eta_f
    eta_h = np.array([0.0, 0.4, 1.0])
    t = np.array([250.0, 280.0])
    q = np.zeros(2)
    data = np.array([1.0, 2.0])
    target = [5000.0]
    kw = dict(h_type="geopotential", h_reference="ground")

    res = interpolate_parametric_to_height_levels(
        data,
        target,
        SN_HSLP,
        terms={"eta": eta_f, "p0": p0, "ps": p0},
        half_terms={"eta": eta_h},
        t=t,
        q=q,
        zs=0.0,
        **kw,
    )
    # the equivalent hybrid coordinate: A = p_half, B = 0
    ref = vertical_array.interpolate_hybrid_to_height_levels(data, target, t, q, 0.0, p0, p0 * eta_h, np.zeros(3), **kw)
    np.testing.assert_allclose(res, ref, rtol=1e-9, atol=1e-7)


def test_interp_to_height_nonmidpoint_sigma_generic():
    """Heights of the levels where the data sits, not of the layer midpoints."""
    ps = 1e5
    data = np.array([1.0, 2.0])
    t = np.array([250.0, 280.0])
    q = np.zeros(2)
    target = [5000.0]
    kw = dict(h_type="geopotential", h_reference="ground")

    res = interpolate_parametric_to_height_levels(
        data,
        target,
        SN_SIGMA,
        terms={"sigma": [0.2, 0.7], "ps": ps},
        half_terms={"sigma": [0.0, 0.5, 1.0]},
        t=t,
        q=q,
        zs=0.0,
        **kw,
    )

    # independent evaluation of the layer scheme at 2e4 and 7e4 Pa (q=0 -> R = Rd)
    d0, d1 = constants.Rd * t[0], constants.Rd * t[1]
    delta0, delta1 = np.log(5e4 / 0.1), np.log(1e5 / 5e4)
    alpha0, alpha1 = np.log(2.0), 1.0 - 5e4 * delta1 / 5e4
    V1 = 0.0
    V0 = d1 * delta1
    h_top = _thickness_at(2e4, 0.1, 2.5e4, 5e4, V0 + d0 * delta0, V0 + d0 * alpha0, V0) / constants.g
    h_bot = _thickness_at(7e4, 5e4, 7.5e4, 1e5, V1 + d1 * delta1, V1 + d1 * alpha1, V1) / constants.g
    assert h_top > h_bot
    f = (target[0] - h_bot) / (h_top - h_bot)
    np.testing.assert_allclose(res, [2.0 + f * (1.0 - 2.0)], rtol=1e-9, atol=1e-9)

    # the levels are above the midpoints, so the hybrid heights are smaller
    hybrid = interpolate_parametric_to_height_levels(
        data,
        target,
        SN_SIGMA,
        terms={"ps": ps},
        half_terms={"sigma": [0.0, 0.5, 1.0]},
        t=t,
        q=q,
        zs=0.0,
        **kw,
    )
    assert not np.allclose(hybrid, res)


def test_interp_to_height_pressure_based_requires_t_q_zs(sp_grid):
    A, B = _ifs137()
    data = _field(137)
    with pytest.raises(ValueError, match="t and q are required"):
        interpolate_parametric_to_height_levels(
            data,
            TARGET_H,
            SN_HSP,
            terms={"ps": sp_grid},
            half_terms={"ap": A, "b": B},
            zs=9.80665 * 25 * np.ones((2, 3)),
        )
    with pytest.raises(ValueError, match="zs"):
        interpolate_parametric_to_height_levels(
            data, TARGET_H, SN_HSP, terms={"ps": sp_grid}, half_terms={"ap": A, "b": B}, t=data, q=data * 0
        )


def test_interp_to_height_levels_are_required(sp_grid):
    A, B = _ifs137()
    with pytest.raises(ValueError, match="target_h"):
        interpolate_parametric_to_height_levels(
            _field(137),
            None,
            SN_HSP,
            terms={"ps": sp_grid},
            half_terms={"ap": A, "b": B},
            t=_field(137),
            q=np.zeros((137, 2, 3)),
            zs=0.0,
        )


def test_interp_to_height_generic_route_is_continuous_with_the_delegation(sp_grid, zs_grid):
    """Nearly midpoint-consistent levels give nearly the heights of the delegated route."""
    interfaces = np.linspace(0.0, 1.0, 8)
    mid = 0.5 * (interfaces[:-1] + interfaces[1:])
    t = np.linspace(250.0, 290.0, 7)[:, None, None] + np.arange(6).reshape(1, 2, 3)
    q = np.full((7, 2, 3), 1e-4)
    data = t + 1.0
    target = [2000.0, 8000.0]

    # the full levels are the midpoints of the interfaces: delegated to the hybrid function
    ptop = 200.0
    ref = interpolate_parametric_to_height_levels(
        data,
        target,
        SN_SIGMA,
        terms={"ps": sp_grid, "ptop": ptop},
        half_terms={"sigma": interfaces},
        t=t,
        q=q,
        zs=zs_grid,
    )
    twin = vertical_array.interpolate_hybrid_to_height_levels(
        data, target, t, q, zs_grid, sp_grid, ptop * (1 - interfaces), interfaces
    )
    np.testing.assert_allclose(ref, twin, rtol=1e-12)

    # shifted by more than the midpoint tolerance: the generic route, with nearly the same result
    shifted = mid * (1.0 + 1e-5)
    assert not full_levels_are_midpoints(shifted, interfaces)
    gen = interpolate_parametric_to_height_levels(
        data,
        target,
        SN_SIGMA,
        terms={"sigma": shifted, "ps": sp_grid, "ptop": ptop},
        half_terms={"sigma": interfaces},
        t=t,
        q=q,
        zs=zs_grid,
    )
    assert not np.array_equal(gen, ref)
    np.testing.assert_allclose(gen, ref, rtol=1e-3)


def test_interp_to_height_t_q_level_count_must_match(sp_grid, zs_grid, tq_grid):
    A, B = _ifs137()
    t, q = tq_grid
    with pytest.raises(ValueError, match="same number of levels as data"):
        interpolate_parametric_to_height_levels(
            t, TARGET_H, SN_HSP, terms={"ps": sp_grid}, half_terms={"ap": A, "b": B}, t=t[:100], q=q[:100], zs=zs_grid
        )


def test_interp_to_height_pressure_based_interfaces_required(sp_grid, zs_grid):
    """Full-level terms only: the layers of the hydrostatic integration are unknown."""
    interfaces = np.linspace(0.0, 1.0, 6)
    sigma = 0.5 * (interfaces[:-1] + interfaces[1:])
    with pytest.raises(ValueError, match="half_terms"):
        interpolate_parametric_to_height_levels(
            _field(5),
            [5000.0],
            SN_SIGMA,
            terms={"sigma": sigma, "ps": sp_grid, "ptop": 100.0},
            t=_field(5),
            q=np.zeros((5, 2, 3)),
            zs=zs_grid,
        )
    # opting in to the midpoint reconstruction makes the call possible
    res = interpolate_parametric_to_height_levels(
        _field(5),
        [5000.0],
        SN_SIGMA,
        terms={"sigma": sigma, "ps": sp_grid, "ptop": 100.0},
        t=_field(5),
        q=np.zeros((5, 2, 3)),
        zs=zs_grid,
        half_levels="midpoint",
    )
    assert res.shape == (1, 2, 3)
    # ... and it is the same as giving the reconstructed interfaces explicitly
    ref = interpolate_parametric_to_height_levels(
        _field(5),
        [5000.0],
        SN_SIGMA,
        terms={"ps": sp_grid, "ptop": 100.0},
        half_terms={"sigma": interfaces},
        t=_field(5),
        q=np.zeros((5, 2, 3)),
        zs=zs_grid,
        half_levels="midpoint",
    )
    np.testing.assert_allclose(res, ref, rtol=1e-12)


# --------------------------------------------------------------------------------------
# relative_geopotential_thickness_on_parametric_levels / geopotential_on_parametric_levels
# --------------------------------------------------------------------------------------


def test_thickness_ifs137_matches_hybrid(sp_grid, tq_grid):
    A, B = _ifs137()
    t, q = tq_grid
    res = relative_geopotential_thickness_on_parametric_levels(
        t, q, SN_HSP, terms={"ps": sp_grid}, half_terms={"ap": A, "b": B}
    )
    ref = vertical_array.relative_geopotential_thickness_on_hybrid_levels(t, q, sp_grid, A, B)
    np.testing.assert_array_equal(res, ref)

    # a bottom contiguous subset of the levels
    res = relative_geopotential_thickness_on_parametric_levels(
        t[60:], q[60:], SN_HSP, terms={"ps": sp_grid}, half_terms={"ap": A, "b": B}
    )
    ref = vertical_array.relative_geopotential_thickness_on_hybrid_levels(t[60:], q[60:], sp_grid, A, B)
    np.testing.assert_array_equal(res, ref)


def test_geopotential_ifs137_matches_hybrid(sp_grid, zs_grid, tq_grid):
    A, B = _ifs137()
    t, q = tq_grid
    res = geopotential_on_parametric_levels(t, q, zs_grid, SN_HSP, terms={"ps": sp_grid}, half_terms={"ap": A, "b": B})
    ref = vertical_array.geopotential_on_hybrid_levels(t, q, zs_grid, sp_grid, A, B)
    np.testing.assert_array_equal(res, ref)


def test_thickness_sigma_matches_hybrid(sp_grid, tq_grid):
    sigma = np.linspace(0.01, 1.0, 138)
    ptop = 200.0
    t, q = tq_grid
    res = relative_geopotential_thickness_on_parametric_levels(
        t, q, SN_SIGMA, terms={"ps": sp_grid, "ptop": ptop}, half_terms={"sigma": sigma}
    )
    ref = vertical_array.relative_geopotential_thickness_on_hybrid_levels(t, q, sp_grid, ptop * (1 - sigma), sigma)
    np.testing.assert_array_equal(res, ref)

    # midpoint-consistent full-level terms give the same result
    res_mid = relative_geopotential_thickness_on_parametric_levels(
        t,
        q,
        SN_SIGMA,
        terms={"ps": sp_grid, "ptop": ptop, "sigma": 0.5 * (sigma[:-1] + sigma[1:])},
        half_terms={"sigma": sigma},
    )
    np.testing.assert_array_equal(res_mid, res)


def test_geopotential_sigma_midpoint_full_levels_match_hybrid(sp_grid, zs_grid, tq_grid):
    sigma = np.linspace(0.01, 1.0, 138)
    t, q = tq_grid
    res = geopotential_on_parametric_levels(
        t,
        q,
        zs_grid,
        SN_SIGMA,
        terms={"ps": sp_grid, "sigma": 0.5 * (sigma[:-1] + sigma[1:])},
        half_terms={"sigma": sigma},
    )
    ref = vertical_array.geopotential_on_hybrid_levels(t, q, zs_grid, sp_grid, np.zeros(138), sigma)
    np.testing.assert_array_equal(res, ref)
    # geopotential = thickness + zs
    dphi = relative_geopotential_thickness_on_parametric_levels(
        t, q, SN_SIGMA, terms={"ps": sp_grid}, half_terms={"sigma": sigma}
    )
    np.testing.assert_allclose(res, dphi + zs_grid[None, :, :])


def test_thickness_nonmidpoint_sigma_generic():
    """The layer scheme is evaluated at the pressures of the levels, not at the midpoints."""
    t = np.array([250.0, 280.0])
    q = np.zeros(2)
    ps = 1e5
    res = relative_geopotential_thickness_on_parametric_levels(
        t, q, SN_SIGMA, terms={"sigma": [0.2, 0.7], "ps": ps}, half_terms={"sigma": [0.0, 0.5, 1.0]}
    )
    # independent evaluation of the layer scheme at 2e4 and 7e4 Pa
    d0, d1 = constants.Rd * t[0], constants.Rd * t[1]
    delta0, delta1 = np.log(5e4 / 0.1), np.log(1e5 / 5e4)
    alpha0, alpha1 = np.log(2.0), 1.0 - 5e4 * delta1 / 5e4
    V0 = d1 * delta1
    top = _thickness_at(2e4, 0.1, 2.5e4, 5e4, V0 + d0 * delta0, V0 + d0 * alpha0, V0)
    bot = _thickness_at(7e4, 5e4, 7.5e4, 1e5, d1 * delta1, d1 * alpha1, 0.0)
    np.testing.assert_allclose(res, [top, bot], rtol=1e-10)

    # the levels sit above the midpoints of the layers: the thickness is larger
    mid = relative_geopotential_thickness_on_parametric_levels(
        t, q, SN_SIGMA, terms={"ps": ps}, half_terms={"sigma": [0.0, 0.5, 1.0]}
    )
    assert np.all(res > mid)

    # a level below the surface has no height: NaN
    bad = relative_geopotential_thickness_on_parametric_levels(
        t, q, SN_SIGMA, terms={"sigma": [0.2, 1.5], "ps": ps}, half_terms={"sigma": [0.0, 0.5, 1.0]}
    )
    assert np.isnan(bad[-1])


def test_thickness_sigma_ln_pressure_generic(sp_grid):
    """Non-linear coordinate: the layers come from the formula half-level pressures."""
    p0 = 1e5
    ps = 9.5e4
    eta_h = np.array([0.0, 0.25, 0.6, 1.0])
    b_h = np.array([0.0, 0.0, 0.5, 1.0])
    t = np.linspace(240.0, 290.0, 3)
    q = np.zeros(3)
    p_half = p0 * eta_h * (ps / p0) ** b_h

    res = relative_geopotential_thickness_on_parametric_levels(
        t, q, SN_HSLP, terms={"p0": p0, "ps": ps}, half_terms={"eta": eta_h, "b": b_h}
    )
    ref = vertical_array.relative_geopotential_thickness_on_hybrid_levels(t, q, ps, p_half, np.zeros(4))
    np.testing.assert_allclose(res, ref, rtol=1e-10)

    # with formula full levels the values differ from the hybrid definition
    res_full = relative_geopotential_thickness_on_parametric_levels(
        t,
        q,
        SN_HSLP,
        terms={"eta": np.array([0.1, 0.4, 0.8]), "p0": p0, "ps": ps},
        half_terms={"eta": eta_h, "b": b_h},
    )
    assert not np.allclose(res_full, ref)

    # the geopotential counterpart of the same coordinate: thickness + surface geopotential
    zs = 100.0 * constants.g
    geo = geopotential_on_parametric_levels(
        t, q, zs, SN_HSLP, terms={"p0": p0, "ps": ps}, half_terms={"eta": eta_h, "b": b_h}
    )
    np.testing.assert_allclose(geo, res + zs, rtol=1e-12)
    np.testing.assert_allclose(
        geo, vertical_array.geopotential_on_hybrid_levels(t, q, zs, ps, p_half, np.zeros(4)), rtol=1e-10
    )


def test_thickness_and_geopotential_height_based_raise():
    with pytest.raises(ValueError, match="interpolate_parametric_to_height_levels"):
        relative_geopotential_thickness_on_parametric_levels(
            np.array([250.0, 280.0]), np.zeros(2), SN_HH, terms={"a": HH_A, "b": HH_B, "orog": 100.0}
        )
    with pytest.raises(ValueError, match="height_on_parametric_levels"):
        geopotential_on_parametric_levels(
            np.array([250.0, 280.0]),
            np.zeros(2),
            0.0,
            SN_SLEVE,
            terms={"a": SL_A, "b1": SL_B1, "b2": SL_B2, "ztop": SL_ZTOP, "zsurf1": SL_ZS1, "zsurf2": SL_ZS2},
        )


def test_thickness_requires_interfaces_and_t_q():
    with pytest.raises(ValueError, match="t and q are required"):
        relative_geopotential_thickness_on_parametric_levels(
            None, None, SN_SIGMA, terms={"sigma": [0.2, 0.7], "ps": 1e5}
        )
    with pytest.raises(ValueError, match="half_terms"):
        relative_geopotential_thickness_on_parametric_levels(
            np.array([250.0, 280.0]), np.zeros(2), SN_SIGMA, terms={"sigma": [0.2, 0.7], "ps": 1e5}
        )
    with pytest.raises(ValueError, match="half_levels"):
        relative_geopotential_thickness_on_parametric_levels(
            np.array([250.0, 280.0]),
            np.zeros(2),
            SN_SIGMA,
            terms={"sigma": [0.2, 0.7], "ps": 1e5},
            half_levels="other",
        )


def test_thickness_midpoint_reconstruction():
    """half_levels='midpoint' defines the layers from the full-level terms."""
    t = np.array([250.0, 280.0])
    q = np.zeros(2)
    res = relative_geopotential_thickness_on_parametric_levels(
        t, q, SN_SIGMA, terms={"sigma": [0.25, 0.75], "ps": 1e5}, half_levels="midpoint"
    )
    # the reconstructed interfaces are sigma = [0, 0.5, 1.0] -> p = [0, 5e4, 1e5]
    ref = relative_geopotential_thickness_on_parametric_levels(
        t, q, SN_SIGMA, terms={"ps": 1e5}, half_terms={"sigma": [0.0, 0.5, 1.0]}
    )
    np.testing.assert_allclose(res, ref, rtol=1e-12)


def test_geopotential_vertical_dim_and_level_order(sp_grid, zs_grid):
    sigma = np.linspace(0.01, 1.0, 11)
    t = np.linspace(240.0, 290.0, 10)[None, :, None] * np.ones((2, 1, 3))
    q = np.full((2, 10, 3), 1e-4)
    zs = np.full((2, 3), 200.0)
    res0 = geopotential_on_parametric_levels(
        np.moveaxis(t, 1, 0),
        np.moveaxis(q, 1, 0),
        zs,
        SN_SIGMA,
        terms={"ps": sp_grid},
        half_terms={"sigma": sigma},
    )
    res1 = geopotential_on_parametric_levels(
        t, q, zs, SN_SIGMA, terms={"ps": sp_grid}, half_terms={"sigma": sigma}, vertical_dim=1
    )
    np.testing.assert_array_equal(np.moveaxis(res1, 1, 0), res0)

    res_rev = relative_geopotential_thickness_on_parametric_levels(
        np.flip(t, axis=1),
        np.flip(q, axis=1),
        SN_SIGMA,
        terms={"ps": sp_grid},
        half_terms={"sigma": sigma[::-1]},
        level_order="surface_to_top",
        vertical_dim=1,
    )
    base = relative_geopotential_thickness_on_parametric_levels(
        np.moveaxis(t, 1, 0), np.moveaxis(q, 1, 0), SN_SIGMA, terms={"ps": sp_grid}, half_terms={"sigma": sigma}
    )
    np.testing.assert_array_equal(np.moveaxis(res_rev, 1, 0), np.flip(base, axis=0))


# --------------------------------------------------------------------------------------
# midpoint reconstruction of the hybrid sigma pressure coordinate written as ap + b * ps
# --------------------------------------------------------------------------------------


def test_midpoint_reconstruction_of_an_ap_coordinate(sp_grid):
    """The hybrid pressure "ap" (Pa) is rebuilt by the recurrence, as "a" times p0 would be."""
    A, B = _ifs137()
    ap = 0.5 * (A[:-1] + A[1:])  # the CF full levels: means of the IFS half levels
    b = 0.5 * (B[:-1] + B[1:])

    p_full, p_half = pressure_on_parametric_levels(
        {"ap": ap, "b": b, "ps": sp_grid}, SN_HSP, output=["full", "half"], half_levels="midpoint"
    )
    # the interfaces are the IFS half levels (independent NumPy evaluation of p = ap + b * ps).
    # The recurrence is exact to about 1e-10 Pa: atol covers the interfaces which are ~ 0.
    want = A[:, None, None] + B[:, None, None] * sp_grid[None, :, :]
    np.testing.assert_allclose(p_half, want, rtol=1e-6, atol=1e-3)
    # ... and the pressures are the hybrid ones
    ref = vertical_array.pressure_on_hybrid_levels(sp_grid, A, B, output=["full", "half"])
    np.testing.assert_allclose(p_full, ref[0], rtol=1e-6, atol=1e-3)
    np.testing.assert_allclose(p_half, ref[1], rtol=1e-6, atol=1e-3)
    # the full levels are the midpoints of the interfaces it gives
    np.testing.assert_allclose(0.5 * (p_half[:-1] + p_half[1:]), p_full, rtol=1e-11)

    # the same, with the terms given from the surface to the top
    p_half_up = pressure_on_parametric_levels(
        {"ap": ap[::-1], "b": b[::-1], "ps": sp_grid},
        SN_HSP,
        output="half",
        half_levels="midpoint",
        level_order="surface_to_top",
    )
    np.testing.assert_allclose(p_half_up, p_half[::-1], rtol=1e-6, atol=1e-3)


def test_midpoint_reconstruction_of_an_ap_coordinate_in_hPa():
    """The ap is converted to SI before the recurrence, and validated in Pa."""
    ap_half = np.array([0.0, 20.0, 0.0])  # Pa: a hybrid pressure is 0 at both ends
    b_half = np.array([0.0, 0.5, 1.0])
    p_half = pressure_on_parametric_levels(
        {"ap": 0.5 * (ap_half[:-1] + ap_half[1:]) / 100.0, "b": [0.25, 0.75], "ps": 1e5},  # ap in hPa
        SN_HSP,
        output="half",
        half_levels="midpoint",
        units={"ap": "hPa"},
    )
    np.testing.assert_allclose(p_half, ap_half + b_half * 1e5, rtol=1e-11, atol=1e-6)


def test_midpoint_reconstruction_only_rebuilds_the_terms_which_are_present():
    """A b-only hybrid coordinate is rebuilt from b, and does not need the terms it has not."""
    p_half = pressure_on_parametric_levels(
        {"b": [0.25, 0.75], "ps": 1e5}, SN_HSP, output="half", half_levels="midpoint"
    )
    # a is not part of the coordinate: no interface is invented for it, and no p0 is needed
    np.testing.assert_allclose(p_half, [0.0, 5e4, 1e5], atol=1e-6)


def test_midpoint_reconstruction_of_an_ap_refuses_a_top_which_is_not_zero():
    """The reconstructed ap must vanish at the top of the atmosphere, as b does."""
    # the interfaces reconstruct to ap = [40, 20, 0] Pa: 40 Pa at the top is not 0
    with pytest.raises(ValueError, match="approximately 0"):
        pressure_on_parametric_levels(
            {"ap": [30.0, 10.0], "b": [0.5, 1.0], "ps": 1e5},
            SN_HSP,
            output="half",
            half_levels="midpoint",
        )


def test_midpoint_reconstruction_of_an_ap_refuses_a_negative_pressure():
    """The reconstructed ap is a partial pressure: it cannot be negative."""
    # the interfaces reconstruct to ap = [0, -1, 2, 0] Pa: a top of 0 but a negative interface
    ap_half = np.array([0.0, -1.0, 2.0, 0.0])
    b_half = np.array([0.0, 1 / 3, 2 / 3, 1.0])
    with pytest.raises(ValueError, match="negative"):
        pressure_on_parametric_levels(
            {"ap": 0.5 * (ap_half[:-1] + ap_half[1:]), "b": 0.5 * (b_half[:-1] + b_half[1:]), "ps": 1e5},
            SN_HSP,
            output="half",
            half_levels="midpoint",
        )


def test_midpoint_reconstruction_refuses_a_term_with_an_unknown_surface_value():
    """A level-dependent term whose surface interface is unknown is never taken as 0."""
    from earthkit.meteo.vertical.array.parametric import _reconstruct_half

    # every level-dependent term of the coordinates which support the reconstruction has a
    # known surface value, so this cannot come from the term parsing: the recurrence itself
    # refuses a term it does not know, instead of rebuilding the others without it
    with pytest.raises(ValueError, match="'eta'"):
        _reconstruct_half(SN_HSP, {"eta": [0.1, 0.6], "b": [0.25, 0.75]}, 2, "midpoint", np)


# --------------------------------------------------------------------------------------
# Bottom subset of the levels: data on fewer levels than the coordinate defines
# --------------------------------------------------------------------------------------


def _subset_thicknesses(p_half, t, p_levels):
    """Relative geopotential thickness (m2/s2) at ``p_levels``: independent NumPy evaluation.

    The layer scheme of the hybrid definition evaluated on the layers the data sits
    on. ``p_half`` are the interface pressures (Pa, top -> surface) of those layers
    with ``len(p_half) == len(t) + 1``, ``t`` the temperature (K) of the layers with
    q = 0 (so R = Rd), and ``p_levels`` the pressures (Pa) where the thickness is
    evaluated, one per layer. The thickness is linear in the logarithm of the
    pressure between the upper interface, the layer midpoint and the lower interface.

    The top interface of a *bottom* subset is well above the 0.1 Pa floor used for the
    top layer of the model atmosphere, asserted below: no top-layer special case
    applies to a subset.
    """
    p_half = np.asarray(p_half, dtype=float)
    p_levels = np.asarray(p_levels, dtype=float)
    t = np.asarray(t, dtype=float)
    assert p_half.size == t.size + 1 and p_levels.size == t.size
    assert p_half[0] > 0.1
    d = constants.Rd * t
    # every layer of a bottom subset is an interior layer of the model
    delta = np.log(p_half[1:] / p_half[:-1])
    alpha = 1.0 - p_half[:-1] / (p_half[1:] - p_half[:-1]) * delta
    # thickness at the lower interface of each layer: the sum of the layers below it
    V = np.concatenate([np.cumsum((d * delta)[::-1])[::-1][1:], [0.0]])
    p_mid = 0.5 * (p_half[:-1] + p_half[1:])
    return np.array([
        _thickness_at(p, p_half[k], p_mid[k], p_half[k + 1], V[k] + d[k] * delta[k], V[k] + d[k] * alpha[k], V[k])
        for k, p in enumerate(p_levels)
    ])


def _nonmidpoint_sigma():
    """Three full levels which are not the midpoints of their interfaces (generic route)."""
    return np.array([0.0, 0.25, 0.5, 1.0]), np.array([0.1, 0.4, 0.9])


def test_interp_to_height_nonmidpoint_sigma_bottom_subset():
    """Generic pressure-to-height interpolation with data on the bottom levels only."""
    ps = 1e5
    sigma_h, sigma_f = _nonmidpoint_sigma()
    t = np.array([240.0, 270.0, 285.0])
    q = np.zeros(3)
    data = np.array([7.0, 2.0, 3.0])  # the value on the missing top level must not matter
    kw = dict(h_type="geopotential", h_reference="ground")
    target = [2000.0, 5000.0]
    assert not full_levels_are_midpoints(sigma_f * ps, sigma_h * ps)

    res = interpolate_parametric_to_height_levels(
        data[1:],
        target,
        SN_SIGMA,
        terms={"sigma": sigma_f, "ps": ps},
        half_terms={"sigma": sigma_h},
        t=t[1:],
        q=q[1:],
        zs=0.0,
        **kw,
    )
    assert res.shape == (2,)
    assert np.all(np.isfinite(res)), res

    # independent values: the heights of the two levels where the data sits
    h = _subset_thicknesses(sigma_h[1:] * ps, t[1:], sigma_f[1:] * ps) / constants.g
    assert h[0] > max(target) > min(target) > h[1], h
    np.testing.assert_allclose(res, np.interp(target, h[::-1], data[1:][::-1]), rtol=1e-9)

    # the same call on the full level set: the interpolation only uses the bottom layer
    full = interpolate_parametric_to_height_levels(
        data,
        target,
        SN_SIGMA,
        terms={"sigma": sigma_f, "ps": ps},
        half_terms={"sigma": sigma_h},
        t=t,
        q=q,
        zs=0.0,
        **kw,
    )
    np.testing.assert_allclose(res, full, rtol=1e-12)

    # surface -> top input order
    res_rev = interpolate_parametric_to_height_levels(
        np.flip(data[1:]),
        target,
        SN_SIGMA,
        terms={"sigma": np.flip(sigma_f), "ps": ps},
        half_terms={"sigma": np.flip(sigma_h)},
        t=np.flip(t[1:]),
        q=np.flip(q[1:]),
        zs=0.0,
        level_order="surface_to_top",
        **kw,
    )
    np.testing.assert_allclose(res_rev, res, rtol=1e-12)

    # one or two levels missing: only the layers the data sits on are integrated
    for drop in range(2):
        sub = interpolate_parametric_to_height_levels(
            data[drop:],
            target,
            SN_SIGMA,
            terms={"sigma": sigma_f, "ps": ps},
            half_terms={"sigma": sigma_h},
            t=t[drop:],
            q=q[drop:],
            zs=0.0,
            **kw,
        )
        np.testing.assert_allclose(sub, res, rtol=1e-12)


def test_interp_to_height_nonmidpoint_sigma_bottom_subset_grid(sp_grid):
    """Bottom subset of the generic height route on a grid, with the vertical axis elsewhere."""
    sigma_h, sigma_f = _nonmidpoint_sigma()
    t = 250.0 + 10.0 * np.arange(3).reshape(3, 1, 1) + np.arange(6).reshape(1, 2, 3)
    q = np.full((3, 2, 3), 1e-4)
    data = t + 1.0
    kw = dict(h_type="geopotential", h_reference="ground")
    target = [2000.0, 5000.0]

    def call(levels):
        return interpolate_parametric_to_height_levels(
            data[levels],
            target,
            SN_SIGMA,
            terms={"sigma": sigma_f, "ps": sp_grid},
            half_terms={"sigma": sigma_h},
            t=t[levels],
            q=q[levels],
            zs=0.0,
            **kw,
        )

    sub = call(slice(1, None))
    assert sub.shape == (2, 2, 3)
    assert np.all(np.isfinite(sub)), sub
    np.testing.assert_allclose(sub, call(slice(None)), rtol=1e-12)

    # vertical axis at another position, on both sides of the call
    res_vd = interpolate_parametric_to_height_levels(
        np.moveaxis(data[1:], 0, 1),
        target,
        SN_SIGMA,
        terms={"sigma": sigma_f, "ps": sp_grid},
        half_terms={"sigma": sigma_h},
        t=np.moveaxis(t[1:], 0, 1),
        q=np.moveaxis(q[1:], 0, 1),
        zs=0.0,
        vertical_dim=1,
        **kw,
    )
    np.testing.assert_allclose(np.moveaxis(res_vd, 0, 1), sub, rtol=1e-12)


def test_interp_to_height_sigma_ln_pressure_bottom_subset():
    """Non-linear sigma-ln-pressure coordinate with data on the bottom levels only."""
    p0 = 1e5
    eta_h = np.array([0.0, 0.25, 0.6, 1.0])
    b_h = np.array([0.0, 0.0, 0.5, 1.0])
    t = np.array([240.0, 270.0, 285.0])
    q = np.zeros(3)
    data = np.array([7.0, 2.0, 3.0])
    kw = dict(h_type="geopotential", h_reference="ground")
    target = [3000.0, 6000.0]
    # ps = p0 makes the formula pressures p0 * eta, and the hybrid A-coefficients below
    # describe the same interfaces with B = 0: the hybrid twin of this coordinate
    p_half = p0 * eta_h
    A, B = p_half, np.zeros(4)
    terms, half_terms = {"p0": p0, "ps": p0}, {"eta": eta_h, "b": b_h}

    res = interpolate_parametric_to_height_levels(
        data[1:], target, SN_HSLP, terms=terms, half_terms=half_terms, t=t[1:], q=q[1:], zs=0.0, **kw
    )
    assert np.all(np.isfinite(res)), res

    # independent values: at the midpoints of the layers the data sits on
    phi = _subset_thicknesses(p_half[1:], t[1:], 0.5 * (p_half[1:-1] + p_half[2:]))
    h = phi / constants.g
    assert h[0] > max(target) > min(target) > h[1], h
    np.testing.assert_allclose(res, np.interp(target, h[::-1], data[1:][::-1]), rtol=1e-9)

    # the hybrid twin, with the same subset input
    ref = vertical_array.interpolate_hybrid_to_height_levels(data[1:], target, t[1:], q[1:], 0.0, p0, A, B, **kw)
    np.testing.assert_allclose(res, ref, rtol=1e-9, atol=1e-7)

    # the same call on the full level set
    full = interpolate_parametric_to_height_levels(
        data, target, SN_HSLP, terms=terms, half_terms=half_terms, t=t, q=q, zs=0.0, **kw
    )
    np.testing.assert_allclose(res, full, rtol=1e-12)


def test_interp_to_height_hybrid_height_bottom_subset():
    """Height-based coordinate: the formula heights are subset once."""
    a = np.array([6000.0, 3000.0, 1000.0])
    b = np.array([0.2, 0.6, 1.0])
    orog = 100.0
    data = np.array([7.0, 2.0, 3.0])
    target = [2000.0]
    h = (a + b * orog) - orog  # heights above ground level

    res = interpolate_parametric_to_height_levels(
        data[1:], target, SN_HH, terms={"a": a, "b": b, "orog": orog}, h_reference="ground"
    )
    np.testing.assert_allclose(
        res, vertical_array.interpolate_monotonic(data=data[1:], coords=h[1:], target_coords=target)
    )
    np.testing.assert_allclose(res, np.interp(target, h[1:][::-1], data[1:][::-1]))
    np.testing.assert_allclose(res, 2.0 + (h[1] - target[0]) / (h[1] - h[2]))

    # the same call on the full level set: the top level is above the target range
    full = interpolate_parametric_to_height_levels(
        data, target, SN_HH, terms={"a": a, "b": b, "orog": orog}, h_reference="ground"
    )
    np.testing.assert_allclose(res, full, rtol=1e-12)

    # without full-level terms the heights are the midpoints of the interface heights
    a_h = np.array([8000.0, 6000.0, 3000.0, 1000.0])
    b_hh = np.array([0.1, 0.2, 0.6, 1.0])
    z = 0.5 * ((a_h + b_hh * orog)[:-1] + (a_h + b_hh * orog)[1:]) - orog
    res_half = interpolate_parametric_to_height_levels(
        data[1:], [3000.0], SN_HH, terms={"orog": orog}, half_terms={"a": a_h, "b": b_hh}, h_reference="ground"
    )
    np.testing.assert_allclose(
        res_half, vertical_array.interpolate_monotonic(data=data[1:], coords=z[1:], target_coords=[3000.0])
    )
    np.testing.assert_allclose(
        res_half,
        3.0 + (3000.0 - z[2]) / (z[1] - z[2]) * (2.0 - 3.0),
    )
    full_half = interpolate_parametric_to_height_levels(
        data, [3000.0], SN_HH, terms={"orog": orog}, half_terms={"a": a_h, "b": b_hh}, h_reference="ground"
    )
    np.testing.assert_allclose(res_half, full_half, rtol=1e-12)


def test_interp_to_height_delegated_bottom_subset(sp_grid, zs_grid):
    """Delegated coordinate: equality with the hybrid twin on the bottom subset of levels."""
    interfaces = np.linspace(0.0, 1.0, 8)
    sigma = 0.5 * (interfaces[:-1] + interfaces[1:])
    t = np.linspace(245.0, 290.0, 7)[:, None, None] + np.arange(6).reshape(1, 2, 3)
    q = np.full((7, 2, 3), 1e-4)
    data = t + 1.0
    target = [1500.0, 4000.0]
    kw = dict(h_type="geopotential", h_reference="ground")

    res = interpolate_parametric_to_height_levels(
        data[3:],
        target,
        SN_SIGMA,
        terms={"sigma": sigma, "ps": sp_grid},
        half_terms={"sigma": interfaces},
        t=t[3:],
        q=q[3:],
        zs=zs_grid,
        **kw,
    )
    ref = vertical_array.interpolate_hybrid_to_height_levels(
        data[3:], target, t[3:], q[3:], zs_grid, sp_grid, np.zeros(8), interfaces, **kw
    )
    np.testing.assert_array_equal(res, ref)
    assert np.all(np.isfinite(res)), res

    # not delegated any more: the same levels given as non-midpoint full terms
    shifted = sigma * (1.0 + 1e-5)
    assert not full_levels_are_midpoints(shifted, interfaces)
    gen = interpolate_parametric_to_height_levels(
        data[3:],
        target,
        SN_SIGMA,
        terms={"sigma": shifted, "ps": sp_grid},
        half_terms={"sigma": interfaces},
        t=t[3:],
        q=q[3:],
        zs=zs_grid,
        **kw,
    )
    assert not np.array_equal(gen, res)
    np.testing.assert_allclose(gen, res, rtol=1e-3)


def test_interp_to_pressure_nonmidpoint_sigma_bottom_subset():
    """Generic pressure route: the level pressures are subset once."""
    ps = 1e5
    sigma_h, sigma_f = _nonmidpoint_sigma()
    data = np.array([7.0, 2.0, 3.0])
    target = [5.0e4, 7.0e4]

    res = interpolate_parametric_to_pressure_levels(
        data[1:], target, SN_SIGMA, terms={"sigma": sigma_f, "ps": ps}, half_terms={"sigma": sigma_h}
    )
    # linear in pressure between the true full-level pressures 4e4 and 9e4 Pa
    np.testing.assert_allclose(res, [2.2, 2.6], rtol=1e-12)
    np.testing.assert_allclose(res, np.interp(target, sigma_f[1:] * ps, data[1:]), rtol=1e-12)

    # the same call on the full level set
    full = interpolate_parametric_to_pressure_levels(
        data, target, SN_SIGMA, terms={"sigma": sigma_f, "ps": ps}, half_terms={"sigma": sigma_h}
    )
    np.testing.assert_allclose(res, full, rtol=1e-12)


def test_thickness_on_parametric_levels_bottom_subset():
    """Generic thickness/geopotential routes: the layers are subset once."""
    ps = 1e5
    sigma_h, sigma_f = _nonmidpoint_sigma()
    t = np.array([240.0, 270.0, 285.0])
    q = np.zeros(3)

    res = relative_geopotential_thickness_on_parametric_levels(
        t[1:], q[1:], SN_SIGMA, terms={"sigma": sigma_f, "ps": ps}, half_terms={"sigma": sigma_h}
    )
    assert res.shape == (2,)
    np.testing.assert_allclose(res, _subset_thicknesses(sigma_h[1:] * ps, t[1:], sigma_f[1:] * ps), rtol=1e-9)
    # the same call on the full level set, restricted to the bottom levels
    full = relative_geopotential_thickness_on_parametric_levels(
        t, q, SN_SIGMA, terms={"sigma": sigma_f, "ps": ps}, half_terms={"sigma": sigma_h}
    )
    np.testing.assert_allclose(res, full[1:], rtol=1e-12)

    # the geopotential counterpart: thickness + surface geopotential, on the same levels
    zs = 100.0 * constants.g
    geo = geopotential_on_parametric_levels(
        t[1:], q[1:], zs, SN_SIGMA, terms={"sigma": sigma_f, "ps": ps}, half_terms={"sigma": sigma_h}
    )
    np.testing.assert_allclose(geo, res + zs, rtol=1e-12)

    # non-linear sigma-ln-pressure coordinate, compared to the hybrid twin
    p0 = 1e5
    eta_h = np.array([0.0, 0.25, 0.6, 1.0])
    b_h = np.array([0.0, 0.0, 0.5, 1.0])
    p_half = p0 * eta_h
    res_hslp = relative_geopotential_thickness_on_parametric_levels(
        t[1:], q[1:], SN_HSLP, terms={"p0": p0, "ps": p0}, half_terms={"eta": eta_h, "b": b_h}
    )
    ref_hslp = vertical_array.relative_geopotential_thickness_on_hybrid_levels(t[1:], q[1:], p0, p_half, np.zeros(4))
    np.testing.assert_allclose(res_hslp, ref_hslp, rtol=1e-10)
    np.testing.assert_allclose(
        res_hslp, _subset_thicknesses(p_half[1:], t[1:], 0.5 * (p_half[1:-1] + p_half[2:])), rtol=1e-9
    )


def test_bottom_subset_more_levels_than_the_coordinate_raise():
    """A field with more levels than the coordinate is still an error, on every route."""
    sigma_h, sigma_f = _nonmidpoint_sigma()
    t = np.linspace(240.0, 290.0, 4)
    q = np.zeros(4)
    data = np.arange(4.0)
    A, B = _ifs137()
    kw = dict(h_type="geopotential", h_reference="ground")

    with pytest.raises(ValueError, match="3 full levels"):
        interpolate_parametric_to_height_levels(
            data,
            [1000.0],
            SN_SIGMA,
            terms={"sigma": sigma_f, "ps": 1e5},
            half_terms={"sigma": sigma_h},
            t=t,
            q=q,
            zs=0.0,
            **kw,
        )
    with pytest.raises(ValueError, match="3 full levels"):
        interpolate_parametric_to_pressure_levels(
            data, [5.0e4], SN_SIGMA, terms={"sigma": sigma_f, "ps": 1e5}, half_terms={"sigma": sigma_h}
        )
    with pytest.raises(ValueError, match="3 full levels"):
        relative_geopotential_thickness_on_parametric_levels(
            t, q, SN_SIGMA, terms={"sigma": sigma_f, "ps": 1e5}, half_terms={"sigma": sigma_h}
        )
    # delegated route too
    with pytest.raises(ValueError, match="137 full levels"):
        interpolate_parametric_to_height_levels(
            np.arange(138.0),
            [1000.0],
            SN_HSP,
            terms={"ps": 9e4},
            half_terms={"ap": A, "b": B},
            t=np.linspace(240.0, 290.0, 138),
            q=np.zeros(138),
            zs=0.0,
            **kw,
        )
