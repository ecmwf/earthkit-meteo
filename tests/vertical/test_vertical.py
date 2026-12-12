# (C) Copyright 2021 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

import datetime
import inspect
import warnings
from importlib import import_module

import numpy as np
import pytest
from _vertical_cases import *  # noqa: F401,F403

import earthkit.meteo.vertical as vertical_high_level
from earthkit.meteo import constants
from earthkit.meteo.utils.testing import NO_EKD, NO_XARRAY


@pytest.fixture
def vertical():
    return vertical_high_level


@pytest.mark.parametrize("input_type", ["numpy", "xarray", "fieldlist"])
def test_high_level_extrapolate_to_pressure_levels_below_surface_dispatch(input_type):
    import numpy as np

    t_sfc = np.array([288.15, 290.0, 275.0, 290.0])
    h_sfc = np.array([100.0, 2200.0, 3000.0, 3000.0])
    p_sfc = np.array([100000.0, 78000.0, 70000.0, 70000.0])
    ref = [290.83740533454284, 303.07481159412237, 297.05478853917333, 299.32528337706367]

    if input_type == "numpy":
        expected_type = np.ndarray
        args = (t_sfc, h_sfc, p_sfc)
    elif input_type == "xarray":
        xr = pytest.importorskip("xarray")
        expected_type = xr.DataArray
        args = tuple(xr.DataArray(v, dims="cell") for v in (t_sfc, h_sfc, p_sfc))
    else:
        from earthkit.meteo.utils.testing import NO_EKD

        if NO_EKD:
            pytest.skip("EKD is not installed")
        from earthkit.data import Field, FieldList

        expected_type = FieldList
        args = tuple(
            FieldList.from_fields([
                Field.from_components(
                    values=v, parameter={"variable": "t", "units": "K"}, vertical={"level": 0, "level_type": "surface"}
                )
            ])
            for v in (t_sfc, h_sfc, p_sfc)
        )

    res = vertical_high_level.extrapolate_temperature_to_pressure_levels_below_surface(*args, 105000.0)

    assert isinstance(res, expected_type)
    values = res.to_numpy() if input_type == "fieldlist" else np.asarray(res)
    np.testing.assert_allclose(np.ravel(values), ref, rtol=1e-10)

    if input_type == "fieldlist":
        assert res.get("vertical.level_type") == ["pressure"]
        assert res.get("vertical.level") == [1050.0]


# -----------------------------------------------------------------------------
# the vertical profile functions: dispatch to the array, xarray and FieldList implementations
# -----------------------------------------------------------------------------

BACKENDS = ["array", "xarray", "fieldlist"]

NAMES = [
    "pressure_on_hybrid_levels",
    "relative_geopotential_thickness_on_hybrid_levels",
    "relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta",
    "geopotential_on_hybrid_levels",
    "height_on_hybrid_levels",
    "interpolate_hybrid_to_pressure_levels",
    "interpolate_hybrid_to_height_levels",
    "interpolate_pressure_to_height_levels",
    "interpolate_monotonic",
    "interpolate_to_pressure_levels",
    "interpolate_sleve_to_coord_levels",
    "interpolate_sleve_to_theta_levels",
]

# the number of arguments the top level function passes to the implementation by position
N_POSITIONAL = {
    "pressure_on_hybrid_levels": 1,
    "relative_geopotential_thickness_on_hybrid_levels": 3,
    "relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta": 4,
    "geopotential_on_hybrid_levels": 4,
    "height_on_hybrid_levels": 4,
    "interpolate_hybrid_to_pressure_levels": 3,
    "interpolate_hybrid_to_height_levels": 6,
    "interpolate_pressure_to_height_levels": 4,
    "interpolate_monotonic": 3,
    "interpolate_to_pressure_levels": 3,
    "interpolate_sleve_to_coord_levels": 4,
    "interpolate_sleve_to_theta_levels": 4,
}

# the arguments only forwarded when specified
OPTIONAL = ("vertical_dim", "coord_type", "column_keys", "check_monotonic")

# the functions with the check_monotonic flag of the xarray implementation
CHECK_MONOTONIC = ["interpolate_monotonic", "interpolate_to_pressure_levels"]

NLEV = 4
NPOINTS = 3
G = constants.g

# hybrid levels with 4 full-levels (the half-levels 0..4)
HYB_A = np.array([0.0, 2000.0, 4000.0, 1500.0, 0.0])
HYB_B = np.array([0.0, 0.0, 0.2, 0.7, 1.0])
HYB_LEVELS = [1, 2, 3, 4]
PRES_LEVELS = [850, 700, 500, 300]  # hPa, in the order of the rows

_LEV = np.arange(NLEV, dtype=float)[:, None]
_PT = np.arange(NPOINTS, dtype=float)[None, :]

SP = np.array([100000.0, 98000.0, 95000.0])
ZS = G * np.array([0.0, 100.0, 500.0])
T = 260.0 + 8.0 * _LEV + _PT
Q = 1e-4 * (1.0 + _LEV) + 1e-5 * _PT
DATA = 280.0 + 3.0 * _LEV + 2.0 * _PT
# pressure levels: the pressure and the geopotential
P_PL = 100.0 * np.array(PRES_LEVELS, dtype=float)[:, None] + 0.0 * _PT
Z_PL = G * (np.array([1500.0, 3000.0, 5500.0, 9000.0])[:, None] + 10.0 * _PT)
# SLEVE levels: the height decreases with the level number, the coordinate is not monotonic
SL_H = 5000.0 - 1000.0 * (_LEV + 1.0) + 10.0 * _PT
SL_C = np.array([310.0, 300.0, 305.0, 295.0])[:, None] + 0.1 * _PT
SL_TARGETS = np.array([297.0, 302.5, 308.0, 292.0, 400.0])

LAT = np.array([10.0, 20.0, 30.0])
LON = np.array([0.0, 5.0, 10.0])
BASE = datetime.datetime(2018, 8, 1, 12)


def _alpha_delta():
    from earthkit.meteo.vertical import array

    alpha, delta = array.pressure_on_hybrid_levels(SP, HYB_A, HYB_B, output=["alpha", "delta"])
    return alpha, delta


def _field(variable, units, level, level_type, values):
    from earthkit.data import Field

    return Field.from_components(
        values=np.asarray(values, dtype=float),
        parameter={"variable": variable, "units": units},
        vertical={"level": level, "level_type": level_type},
        geography={"latitudes": LAT, "longitudes": LON},
        time={"base_datetime": BASE, "step": datetime.timedelta(0)},
    )


class _Form:
    """Builds the inputs of a function in the form of an implementation.

    ``custom`` moves the vertical dimension: the last axis for array-like (``vertical_dim=-1``)
    and the last dimension "lev" for xarray (``vertical_dim="lev"``). FieldList gets ``column_keys``.
    """

    def __init__(self, backend, custom=False):
        self.backend = backend
        self.custom = custom

    def extra(self):
        """Keyword arguments for the options of the implementation."""
        if not self.custom:
            return {}
        return {
            "array": {"vertical_dim": -1},
            "xarray": {"vertical_dim": "lev"},
            "fieldlist": {"column_keys": ["time.step"]},
        }[self.backend]

    def profile(self, values, name, level_type, levels, units="1"):
        """A profile with the vertical on the first axis of ``values``, one level for each row."""
        if self.backend == "array":
            return np.moveaxis(values, 0, -1) if self.custom else values
        if self.backend == "xarray":
            import xarray as xr

            if self.custom:
                return xr.DataArray(np.asarray(values).T, dims=("cell", "lev"), name=name)
            return xr.DataArray(values, dims=("z", "cell"), name=name)

        from earthkit.data import FieldList

        return FieldList.from_fields([
            _field(name, units, level, level_type, row) for level, row in zip(levels, values)
        ])

    def hybrid(self, values, name, units="1"):
        return self.profile(values, name, "hybrid", HYB_LEVELS, units)

    def pressure(self, values, name, units="1"):
        return self.profile(values, name, "pressure", PRES_LEVELS, units)

    def single(self, values, name, units="1"):
        """A single level field."""
        if self.backend == "array":
            return values
        if self.backend == "xarray":
            import xarray as xr

            return xr.DataArray(values, dims=("cell",), name=name)

        from earthkit.data import FieldList

        return FieldList.from_fields([_field(name, units, 0, "surface", values)])


def _case_pressure_on_hybrid_levels(f):
    return (f.single(SP, "sp", "Pa"),), dict(A=HYB_A, B=HYB_B, levels=[2, 3], output=["full", "delta"], **f.extra())


def _case_thickness(f):
    args = (f.hybrid(T, "t", "K"), f.hybrid(Q, "q", "kg kg-1"), f.single(SP, "sp", "Pa"))
    return args, dict(A=HYB_A, B=HYB_B, alpha_top="arpege", **f.extra())


def _case_thickness_alpha_delta(f):
    alpha, delta = _alpha_delta()
    args = (f.hybrid(T, "t", "K"), f.hybrid(Q, "q", "kg kg-1"), f.hybrid(alpha, "alpha"), f.hybrid(delta, "delta"))
    return args, dict(**f.extra())


def _case_geopotential(f):
    args = (f.hybrid(T, "t", "K"), f.hybrid(Q, "q", "kg kg-1"), f.single(ZS, "zs", "m2 s-2"), f.single(SP, "sp", "Pa"))
    return args, dict(A=HYB_A, B=HYB_B, **f.extra())


def _case_height(f):
    args = (f.hybrid(T, "t", "K"), f.hybrid(Q, "q", "kg kg-1"), f.single(ZS, "zs", "m2 s-2"), f.single(SP, "sp", "Pa"))
    return args, dict(A=HYB_A, B=HYB_B, h_type="geopotential", h_reference="sea", **f.extra())


def _case_hybrid_to_pressure(f):
    args = (f.hybrid(DATA, "d", "K"), np.array([50000.0, 80000.0, 100500.0]), f.single(SP, "sp", "Pa"))
    kwargs = dict(
        A=HYB_A,
        B=HYB_B,
        interpolation="log",
        aux_bottom_data=300.0,
        aux_bottom_p=101000.0,
        **f.extra(),
    )
    return args, kwargs


def _case_hybrid_to_height(f):
    args = (
        f.hybrid(DATA, "d", "K"),
        np.array([500.0, 1000.0, 3000.0]),
        f.hybrid(T, "t", "K"),
        f.hybrid(Q, "q", "kg kg-1"),
        f.single(ZS, "zs", "m2 s-2"),
        f.single(SP, "sp", "Pa"),
    )
    kwargs = dict(A=HYB_A, B=HYB_B, aux_bottom_data=285.0, aux_bottom_h=0.0, **f.extra())
    return args, kwargs


def _case_pressure_to_height(f):
    zs = f.single(ZS, "zs", "m2 s-2")
    if f.backend == "array" and f.custom:
        # the array function needs a surface field that broadcasts against the profile
        zs = zs[:, None]
    args = (f.pressure(DATA, "d", "K"), np.array([2000.0, 4000.0]), f.pressure(Z_PL, "z", "m2 s-2"), zs)
    return args, dict(interpolation="linear", **f.extra())


def _case_monotonic(f):
    args = (f.pressure(DATA, "d", "K"), f.pressure(P_PL, "p", "Pa"), np.array([40000.0, 60000.0, 90000.0]))
    kwargs = dict(interpolation="log", **f.extra())
    if f.backend != "array":
        kwargs["coord_type"] = "pressure"
    return args, kwargs


def _case_to_pressure(f):
    args = (f.pressure(DATA, "d", "K"), f.pressure(P_PL, "p", "Pa"), np.array([400.0, 600.0, 900.0]))
    return args, dict(target_p_units="hPa", **f.extra())


def _case_sleve_coord(f):
    args = (f.hybrid(DATA, "d", "K"), f.hybrid(SL_H, "h", "m"), f.hybrid(SL_C, "c", "K"), SL_TARGETS)
    kwargs = dict(folding_mode="high_fold", **f.extra())
    if f.backend != "array":
        kwargs["coord_type"] = "temperature"
    return args, kwargs


def _case_sleve_theta(f):
    args = (f.hybrid(DATA, "d", "K"), f.hybrid(SL_H, "h", "m"), f.hybrid(SL_C, "c", "K"), SL_TARGETS * 100.0)
    return args, dict(target_t_units="cK", folding_mode="low_fold", **f.extra())


CASES = {
    "pressure_on_hybrid_levels": _case_pressure_on_hybrid_levels,
    "relative_geopotential_thickness_on_hybrid_levels": _case_thickness,
    "relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta": _case_thickness_alpha_delta,
    "geopotential_on_hybrid_levels": _case_geopotential,
    "height_on_hybrid_levels": _case_height,
    "interpolate_hybrid_to_pressure_levels": _case_hybrid_to_pressure,
    "interpolate_hybrid_to_height_levels": _case_hybrid_to_height,
    "interpolate_pressure_to_height_levels": _case_pressure_to_height,
    "interpolate_monotonic": _case_monotonic,
    "interpolate_to_pressure_levels": _case_to_pressure,
    "interpolate_sleve_to_coord_levels": _case_sleve_coord,
    "interpolate_sleve_to_theta_levels": _case_sleve_theta,
}


def _skip_if_not_installed(backend):
    if backend == "xarray" and NO_XARRAY:
        pytest.skip("xarray is not installed")
    if backend == "fieldlist" and NO_EKD:
        pytest.skip("EKD is not installed")


def _backend_module(backend):
    return import_module(f"earthkit.meteo.vertical.{backend}")


def _n_finite(res):
    if isinstance(res, (tuple, list)):
        return sum(_n_finite(x) for x in res)
    if isinstance(res, dict):
        return sum(_n_finite(x) for x in res.values())
    if not isinstance(res, np.ndarray) and hasattr(res, "to_numpy") and hasattr(res, "metadata"):
        return int(np.isfinite(res.to_numpy()).sum())
    return int(np.isfinite(np.asarray(res, dtype=float)).sum())


def _assert_same(res, ref, backend):
    """Check that two results are the same: type, values, dimensions or metadata."""
    if isinstance(ref, (tuple, list)):
        assert type(res) is type(ref)
        assert len(res) == len(ref)
        for x, y in zip(res, ref):
            _assert_same(x, y, backend)
    elif isinstance(ref, dict):
        assert isinstance(res, dict) and res.keys() == ref.keys()
        for k in ref:
            _assert_same(res[k], ref[k], backend)
    elif backend == "xarray":
        import xarray as xr

        assert isinstance(res, xr.DataArray)
        xr.testing.assert_identical(res, ref)
    elif backend == "fieldlist":
        from earthkit.data import FieldList

        assert isinstance(res, FieldList)
        assert len(res) == len(ref)
        for key in ["parameter.variable", "parameter.units", "vertical.level_type", "vertical.level"]:
            assert res.get(key) == ref.get(key), key
        np.testing.assert_array_equal(res.to_numpy(), ref.to_numpy())
    else:
        assert isinstance(res, np.ndarray)
        np.testing.assert_array_equal(res, ref)


@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", NAMES)
def test_high_level_vertical_profile_dispatch(name, backend, custom):
    _skip_if_not_installed(backend)
    args, kwargs = CASES[name](_Form(backend, custom))

    ref = getattr(_backend_module(backend), name)(*args, **kwargs)
    res = getattr(vertical_high_level, name)(*args, **kwargs)

    # the result is not trivial
    assert _n_finite(ref) > 0
    _assert_same(res, ref, backend)


def test_high_level_vertical_dim_changes_the_result_axis():
    # the vertical axis is the last one: it must be forwarded
    f = _Form("array", custom=True)
    args, kwargs = _case_hybrid_to_pressure(f)
    res = vertical_high_level.interpolate_hybrid_to_pressure_levels(*args, **kwargs)
    assert res.shape == (NPOINTS, 3)

    args, kwargs = _case_hybrid_to_pressure(_Form("array"))
    ref = vertical_high_level.interpolate_hybrid_to_pressure_levels(*args, **kwargs)
    np.testing.assert_allclose(res, np.moveaxis(ref, 0, -1), rtol=1e-12)

    if not NO_XARRAY:
        args, kwargs = _case_hybrid_to_pressure(_Form("xarray", custom=True))
        res = vertical_high_level.interpolate_hybrid_to_pressure_levels(*args, **kwargs)
        assert res.dims == ("cell", "lev")
        np.testing.assert_allclose(res.values, np.moveaxis(ref, 0, -1), rtol=1e-12)


@pytest.mark.skipif(NO_EKD, reason="EKD is not installed")
@pytest.mark.parametrize("name", NAMES)
def test_high_level_fieldlist_column_keys_are_forwarded(name):
    args, kwargs = CASES[name](_Form("fieldlist"))
    kwargs["column_keys"] = ["vertical.level"]

    with pytest.raises(ValueError, match="vertical"):
        getattr(vertical_high_level, name)(*args, **kwargs)


@pytest.mark.skipif(NO_EKD, reason="EKD is not installed")
@pytest.mark.parametrize("name", ["interpolate_monotonic", "interpolate_sleve_to_coord_levels"])
def test_high_level_fieldlist_coord_type_is_forwarded(name):
    args, kwargs = CASES[name](_Form("fieldlist"))
    for coord_type in ["pressure", "temperature"]:
        kwargs["coord_type"] = coord_type
        res = getattr(vertical_high_level, name)(*args, **kwargs)
        assert set(res.get("vertical.level_type")) == {coord_type}

    # required by the FieldList implementations
    del kwargs["coord_type"]
    with pytest.raises((TypeError, ValueError), match="coord_type"):
        getattr(vertical_high_level, name)(*args, **kwargs)


@pytest.mark.parametrize("name", ["interpolate_monotonic", "interpolate_sleve_to_coord_levels"])
def test_high_level_array_does_not_support_coord_type(name):
    args, kwargs = CASES[name](_Form("array"))
    with pytest.raises(TypeError, match="coord_type"):
        getattr(vertical_high_level, name)(*args, coord_type="pressure", **kwargs)


@pytest.mark.parametrize("name", CHECK_MONOTONIC)
def test_high_level_check_monotonic_is_keyword_only(name):
    """The flag is keyword only and unspecified (None) by default in the public functions."""
    param = inspect.signature(getattr(vertical_high_level, name)).parameters["check_monotonic"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY
    assert param.default is None


@pytest.mark.parametrize("backend", ["array", "fieldlist"])
@pytest.mark.parametrize("name", CHECK_MONOTONIC)
def test_high_level_check_monotonic_is_xarray_only(name, backend):
    """The flag reaches the array and FieldList implementations, which do not know it."""
    _skip_if_not_installed(backend)
    args, kwargs = CASES[name](_Form(backend))

    with pytest.raises(TypeError, match="check_monotonic"):
        getattr(vertical_high_level, name)(*args, check_monotonic=False, **kwargs)

    # the same call without the flag works: it is only made when it is given
    getattr(vertical_high_level, name)(*args, **kwargs)


# -----------------------------------------------------------------------------
# the arguments passed to the implementations
# -----------------------------------------------------------------------------


def _first_argument(backend):
    if backend == "array":
        return np.zeros((2, 2))
    if backend == "xarray":
        import xarray as xr

        return xr.DataArray(np.zeros((2, 2)), dims=("z", "cell"))

    from earthkit.data import FieldList

    return FieldList.from_fields([_field("t", "K", 0, "surface", np.zeros(3))])


@pytest.fixture
def recorder(monkeypatch):
    """Replace a function of an implementation module with a function recording its call."""
    calls = []

    def patch(backend, name):
        def func(*args, **kwargs):
            calls.append((args, kwargs))
            return "result"

        monkeypatch.setattr(_backend_module(backend), name, func)
        return calls

    return patch


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", NAMES)
def test_high_level_vertical_profile_default_arguments(recorder, name, backend):
    _skip_if_not_installed(backend)
    real = getattr(_backend_module(backend), name)
    calls = recorder(backend, name)

    n = N_POSITIONAL[name]
    pos = (_first_argument(backend),) + tuple(object() for _ in range(n - 1))
    assert getattr(vertical_high_level, name)(*pos) == "result"

    ((args, kwargs),) = calls
    assert args == pos
    # the arguments only supported by some implementations are not forwarded
    assert not set(OPTIONAL) & set(kwargs)
    # all the other arguments are forwarded, with the names of the implementation
    # (coord_type is required by some implementations, so only a partial binding is possible)
    bound = inspect.signature(real).bind_partial(*args, **kwargs)
    assert set(inspect.signature(real).parameters) - set(bound.arguments) <= set(OPTIONAL)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", NAMES)
def test_high_level_vertical_profile_forwarded_arguments(recorder, name, backend):
    _skip_if_not_installed(backend)
    calls = recorder(backend, name)

    # a unique value for each argument of the top level function
    func = getattr(vertical_high_level, name)
    # the deprecated alias za is not forwarded, it is tested separately
    params = [p for p in inspect.signature(func).parameters if p != "za"]
    values = {p: object() for p in params}
    values["column_keys"] = ["a"]
    values["vertical_dim"] = 0 if backend != "xarray" else "lev"
    n = N_POSITIONAL[name]
    values[params[0]] = _first_argument(backend)

    func(*(values[p] for p in params[:n]), **{p: values[p] for p in params[n:]})

    ((args, kwargs),) = calls
    assert args == tuple(values[p] for p in params[:n])
    # the vertical_dim is forwarded also when it is 0, the optional arguments when given
    assert kwargs == {p: values[p] for p in params[n:]}
    assert kwargs["vertical_dim"] == values["vertical_dim"]
    assert kwargs["column_keys"] == ["a"]
    if "coord_type" in params:
        assert kwargs["coord_type"] is values["coord_type"]


@pytest.mark.parametrize("value", [True, False])
@pytest.mark.parametrize("name", CHECK_MONOTONIC)
def test_high_level_check_monotonic_is_forwarded_to_xarray(recorder, name, value):
    """The flag is forwarded to the xarray implementation when given, also as False, else not."""
    _skip_if_not_installed("xarray")
    calls = recorder("xarray", name)
    func = getattr(vertical_high_level, name)
    n = N_POSITIONAL[name]
    args = (_first_argument("xarray"),) + tuple(object() for _ in range(n - 1))

    assert func(*args, check_monotonic=value) == "result"
    ((_, kwargs),) = calls
    assert kwargs["check_monotonic"] is value

    calls.clear()
    assert func(*args) == "result"
    ((_, kwargs),) = calls
    assert "check_monotonic" not in kwargs


def test_high_level_vertical_profile_signatures():
    # the new arguments are added at the end, the theta argument is h
    for name in NAMES:
        # za is the deprecated keyword-only alias of zs
        params = [p for p in inspect.signature(getattr(vertical_high_level, name)).parameters if p != "za"]
        if name in CHECK_MONOTONIC:
            # check_monotonic is xarray only, so it follows the column_keys of the FieldList form
            assert params[-1] == "check_monotonic", name
            assert params[-2] == "column_keys", name
        else:
            assert params[-1] == "column_keys", name
        assert "vertical_dim" in params, name
        assert params.index("vertical_dim") < params.index("column_keys"), name

    theta = list(inspect.signature(vertical_high_level.interpolate_sleve_to_theta_levels).parameters)
    assert theta == [
        "data",
        "h",
        "theta",
        "target_theta",
        "target_t_units",
        "folding_mode",
        "vertical_dim",
        "column_keys",
    ]
    coord = list(inspect.signature(vertical_high_level.interpolate_sleve_to_coord_levels).parameters)
    assert coord == ["data", "h", "coord", "target_coords", "folding_mode", "vertical_dim", "coord_type", "column_keys"]
    to_p = list(inspect.signature(vertical_high_level.interpolate_to_pressure_levels).parameters)
    assert to_p[:6] == ["data", "p", "target_p", "target_p_units", "interpolation", "vertical_dim"]
    assert to_p[6:] == [
        "aux_min_level_data",
        "aux_min_level_coord",
        "aux_max_level_data",
        "aux_max_level_coord",
        "column_keys",
        "check_monotonic",
    ]


# -----------------------------------------------------------------------------
# zs=None: accepted where the computation does not use it, an error where it does
# -----------------------------------------------------------------------------

# the position of zs in the arguments the CASES build for each function
ZS_POSITION = {
    "height_on_hybrid_levels": 2,
    "interpolate_hybrid_to_height_levels": 4,
    "interpolate_pressure_to_height_levels": 3,
}

# all the (h_type, h_reference) combinations
H_COMBINATIONS = [
    ("geometric", "ground"),
    ("geometric", "sea"),
    ("geopotential", "ground"),
    ("geopotential", "sea"),
]

# the combinations that do not use zs: the hybrid functions do not need the surface
# geopotential for the geopotential height above the ground, the pressure level function does
# not need it at all above the sea level
ZS_UNUSED = {
    "height_on_hybrid_levels": [("geopotential", "ground")],
    "interpolate_hybrid_to_height_levels": [("geopotential", "ground")],
    "interpolate_pressure_to_height_levels": [("geometric", "sea"), ("geopotential", "sea")],
}

# the message of every implementation when zs is needed
_ZS_HYBRID = '"zs" must be provided unless "h_type" is "geopotential" and "h_reference" is "ground"'
_ZS_PRESSURE = '"zs" must be provided when "h_reference" is "ground"'
ZS_REQUIRED = {
    "height_on_hybrid_levels": _ZS_HYBRID,
    "interpolate_hybrid_to_height_levels": _ZS_HYBRID,
    "interpolate_pressure_to_height_levels": _ZS_PRESSURE,
}


def _zs_case(name, backend):
    """The function, its arguments, the keywords without the height options and the position of zs."""
    args, kwargs = CASES[name](_Form(backend))
    kwargs = {k: v for k, v in kwargs.items() if k not in ["h_type", "h_reference"]}
    return getattr(vertical_high_level, name), args, kwargs, ZS_POSITION[name]


def _without_zs(args, i):
    return args[:i] + (None,) + args[i + 1 :]


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", sorted(ZS_POSITION))
def test_high_level_zs_none_where_unused(name, backend):
    """zs=None is accepted where zs is not used, and does not change the result."""
    _skip_if_not_installed(backend)
    func, args, kwargs, i = _zs_case(name, backend)

    for h_type, h_reference in ZS_UNUSED[name]:
        kw = dict(kwargs, h_type=h_type, h_reference=h_reference)
        ref = func(*args, **kw)
        res = func(*_without_zs(args, i), **kw)
        assert _n_finite(res) > 0
        _assert_same(res, ref, backend)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", sorted(ZS_POSITION))
def test_high_level_zs_none_where_needed(name, backend):
    """zs=None raises the same ValueError on every implementation where zs is used."""
    _skip_if_not_installed(backend)
    func, args, kwargs, i = _zs_case(name, backend)

    for h_type, h_reference in H_COMBINATIONS:
        if (h_type, h_reference) in ZS_UNUSED[name]:
            continue
        kw = dict(kwargs, h_type=h_type, h_reference=h_reference)
        with pytest.raises(ValueError, match=ZS_REQUIRED[name]):
            func(*_without_zs(args, i), **kw)


def test_high_level_interpolate_pressure_to_height_levels_zs_none_default():
    """The default h_reference is "ground", where zs is required: the default zs=None is an error."""
    func, args, kwargs, i = _zs_case("interpolate_pressure_to_height_levels", "array")
    with pytest.raises(ValueError, match=ZS_REQUIRED["interpolate_pressure_to_height_levels"]):
        func(*args[:i], **kwargs)


# -----------------------------------------------------------------------------
# the deprecated za argument of interpolate_hybrid_to_height_levels
# -----------------------------------------------------------------------------


def _hybrid_to_height_with_za(backend, custom=False):
    """The positional arguments before zs, zs, sp and the keyword arguments of the function."""
    args, kwargs = _case_hybrid_to_height(_Form(backend, custom))
    return args[:4], args[4], args[5], kwargs


@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("backend", BACKENDS)
def test_high_level_interpolate_hybrid_to_height_levels_za_is_deprecated(backend, custom):
    _skip_if_not_installed(backend)
    args, zs, sp, kwargs = _hybrid_to_height_with_za(backend, custom)
    func = vertical_high_level.interpolate_hybrid_to_height_levels

    ref = func(*args, zs, sp, **kwargs)
    assert _n_finite(ref) > 0

    # keyword, sp by keyword as it cannot follow the missing zs
    with pytest.warns(DeprecationWarning, match="zs") as record:
        res = func(*args, sp=sp, za=zs, **kwargs)
    _assert_same(res, ref, backend)
    # the warning is reported for the caller
    assert [w.filename for w in record if issubclass(w.category, DeprecationWarning)] == [__file__]

    # all the arguments by keyword
    with pytest.warns(DeprecationWarning, match="zs"):
        res = func(*args, za=zs, sp=sp, **kwargs)
    _assert_same(res, ref, backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_high_level_interpolate_hybrid_to_height_levels_zs_does_not_warn(backend):
    _skip_if_not_installed(backend)
    args, zs, sp, kwargs = _hybrid_to_height_with_za(backend)
    func = vertical_high_level.interpolate_hybrid_to_height_levels

    for call in [lambda: func(*args, zs, sp, **kwargs), lambda: func(*args, zs=zs, sp=sp, **kwargs)]:
        with warnings.catch_warnings(record=True) as record:
            warnings.simplefilter("always")
            call()
        assert [str(w.message) for w in record if "za" in str(w.message)] == []


@pytest.mark.parametrize("backend", BACKENDS)
def test_high_level_interpolate_hybrid_to_height_levels_za_none(backend):
    # zs=None is valid (h_type="geopotential" and h_reference="ground"), so it is for za
    _skip_if_not_installed(backend)
    args, _, sp, kwargs = _hybrid_to_height_with_za(backend)
    kwargs.update(h_type="geopotential", h_reference="ground")
    func = vertical_high_level.interpolate_hybrid_to_height_levels

    ref = func(*args, None, sp, **kwargs)
    with pytest.warns(DeprecationWarning, match="zs"):
        res = func(*args, sp=sp, za=None, **kwargs)
    _assert_same(res, ref, backend)


@pytest.mark.parametrize("backend", BACKENDS)
def test_high_level_interpolate_hybrid_to_height_levels_za_and_zs_conflict(backend):
    _skip_if_not_installed(backend)
    args, zs, sp, kwargs = _hybrid_to_height_with_za(backend)
    func = vertical_high_level.interpolate_hybrid_to_height_levels

    for call in [
        lambda: func(*args, zs, sp, za=zs, **kwargs),  # zs positional
        lambda: func(*args, zs=zs, sp=sp, za=zs, **kwargs),  # zs keyword
        lambda: func(*args, zs=zs, sp=sp, za=None, **kwargs),  # also when za is None
    ]:
        with warnings.catch_warnings():
            # the error is raised before the warning
            warnings.simplefilter("error")
            with pytest.raises(TypeError, match="'zs' and 'za'"):
                call()


def test_high_level_interpolate_hybrid_to_height_levels_za_is_keyword_only():
    args, zs, sp, kwargs = _hybrid_to_height_with_za("array")
    func = vertical_high_level.interpolate_hybrid_to_height_levels

    param = inspect.signature(func).parameters["za"]
    assert param.kind is inspect.Parameter.KEYWORD_ONLY

    # positional calls do not warn
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        func(*args, zs, sp, **kwargs)


def test_high_level_interpolate_hybrid_to_height_levels_missing_surface_arguments():
    args, zs, sp, kwargs = _hybrid_to_height_with_za("array")
    func = vertical_high_level.interpolate_hybrid_to_height_levels

    with pytest.raises(TypeError, match="'zs'"):
        func(*args, sp=sp, **kwargs)
    with pytest.raises(TypeError, match="'sp'"):
        func(*args, zs=zs, **kwargs)
    with pytest.warns(DeprecationWarning, match="zs"):
        with pytest.raises(TypeError, match="'sp'"):
            func(*args, za=zs, **kwargs)


@pytest.mark.parametrize("backend", BACKENDS)
def test_high_level_interpolate_hybrid_to_height_levels_backend_receives_zs(recorder, backend):
    _skip_if_not_installed(backend)
    calls = recorder(backend, "interpolate_hybrid_to_height_levels")
    first = _first_argument(backend)
    others = [object() for _ in range(3)]
    zs, sp = object(), object()

    with pytest.warns(DeprecationWarning, match="zs"):
        assert vertical_high_level.interpolate_hybrid_to_height_levels(first, *others, sp=sp, za=zs) == "result"

    ((args, kwargs),) = calls
    # the same call as with zs, no za
    assert args == (first, *others, zs, sp)
    assert "za" not in kwargs


# -----------------------------------------------------------------------------
# the extrapolation below the surface: dispatch to the array, xarray and FieldList implementations
# -----------------------------------------------------------------------------

EXTRAPOLATE_NAMES = [
    "extrapolate_temperature_to_pressure_levels_below_surface",
    "extrapolate_geopotential_to_pressure_levels_below_surface",
]

EXTRAPOLATE_T_SFC = np.array([288.15, 290.0, 275.0, 290.0])
EXTRAPOLATE_H_SFC = np.array([100.0, 2200.0, 3000.0, 3000.0])
EXTRAPOLATE_P_SFC = np.array([100000.0, 78000.0, 70000.0, 70000.0])
EXTRAPOLATE_TARGETS = [100000.0, 105000.0]


def _extrapolate_surface_args(backend):
    """The surface inputs (t_sfc, h_sfc, p_sfc) in the form of the backend, on 4 points."""
    values = (EXTRAPOLATE_T_SFC, EXTRAPOLATE_H_SFC, EXTRAPOLATE_P_SFC)
    if backend == "array":
        return values
    if backend == "xarray":
        import xarray as xr

        return tuple(xr.DataArray(v, dims="cell") for v in values)

    from earthkit.data import Field, FieldList

    return tuple(
        FieldList.from_fields([
            Field.from_components(
                values=v, parameter={"variable": "t", "units": "K"}, vertical={"level": 0, "level_type": "surface"}
            )
        ])
        for v in values
    )


@pytest.mark.parametrize("target_p", [105000.0, EXTRAPOLATE_TARGETS], ids=["scalar", "list"])
@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", EXTRAPOLATE_NAMES)
def test_high_level_extrapolate_below_surface_dispatch_like_the_backend(name, backend, target_p):
    _skip_if_not_installed(backend)
    args = _extrapolate_surface_args(backend)

    ref = getattr(_backend_module(backend), name)(*args, target_p)
    res = getattr(vertical_high_level, name)(*args, target_p)

    assert _n_finite(ref) > 0
    _assert_same(res, ref, backend)

    # the shape of the result depends on the target
    if backend == "fieldlist":
        assert len(res) == np.size(target_p)
    else:
        assert np.shape(res) == ((len(target_p), 4) if isinstance(target_p, list) else (4,))


@pytest.mark.parametrize("name", EXTRAPOLATE_NAMES)
def test_high_level_extrapolate_below_surface_array_vertical_dim_is_forwarded(name):
    args = _extrapolate_surface_args("array")
    func = getattr(vertical_high_level, name)

    ref = func(*args, EXTRAPOLATE_TARGETS)
    assert ref.shape == (2, 4)

    res = func(*args, EXTRAPOLATE_TARGETS, vertical_dim=-1)
    assert res.shape == (4, 2)
    np.testing.assert_array_equal(res, ref.T)
    _assert_same(res, getattr(_backend_module("array"), name)(*args, EXTRAPOLATE_TARGETS, vertical_dim=-1), "array")

    # the default value 0 is also forwarded
    np.testing.assert_array_equal(func(*args, EXTRAPOLATE_TARGETS, vertical_dim=0), ref)

    # out of range
    with pytest.raises(ValueError):
        func(*args, EXTRAPOLATE_TARGETS, vertical_dim=5)


@pytest.mark.skipif(NO_XARRAY, reason="xarray is not installed")
@pytest.mark.parametrize("name", EXTRAPOLATE_NAMES)
def test_high_level_extrapolate_below_surface_xarray_vertical_dim_is_forwarded(name):
    args = _extrapolate_surface_args("xarray")
    func = getattr(vertical_high_level, name)

    ref = func(*args, EXTRAPOLATE_TARGETS)
    assert ref.dims == ("z", "cell")

    res = func(*args, EXTRAPOLATE_TARGETS, vertical_dim="lev")
    assert res.dims == ("lev", "cell")
    np.testing.assert_array_equal(res.coords["lev"].values, EXTRAPOLATE_TARGETS)
    np.testing.assert_array_equal(res.values, ref.values)
    _assert_same(
        res, getattr(_backend_module("xarray"), name)(*args, EXTRAPOLATE_TARGETS, vertical_dim="lev"), "xarray"
    )


@pytest.mark.skipif(NO_EKD, reason="EKD is not installed")
@pytest.mark.parametrize("name", EXTRAPOLATE_NAMES)
def test_high_level_extrapolate_below_surface_fieldlist_column_keys_are_forwarded(name):
    args = _extrapolate_surface_args("fieldlist")
    func = getattr(vertical_high_level, name)

    ref = func(*args, EXTRAPOLATE_TARGETS)
    res = func(*args, EXTRAPOLATE_TARGETS, column_keys=["time.step"])
    assert len(res) == 2
    _assert_same(res, ref, "fieldlist")
    _assert_same(
        res,
        getattr(_backend_module("fieldlist"), name)(*args, EXTRAPOLATE_TARGETS, column_keys=["time.step"]),
        "fieldlist",
    )

    # the vertical keys are not allowed: the argument reaches the implementation
    with pytest.raises(ValueError, match="vertical"):
        func(*args, EXTRAPOLATE_TARGETS, column_keys=["vertical.level"])


@pytest.mark.skipif(NO_EKD, reason="EKD is not installed")
@pytest.mark.parametrize("name", EXTRAPOLATE_NAMES)
def test_high_level_extrapolate_below_surface_fieldlist_return_type(name):
    func = getattr(vertical_high_level, name)
    t_sfc, h_sfc, p_sfc = _extrapolate_surface_args("fieldlist")

    from earthkit.data import Field, FieldList

    # a FieldList t_sfc gives a FieldList
    assert isinstance(func(t_sfc, h_sfc, p_sfc, 105000.0), FieldList)
    assert isinstance(func(t_sfc, h_sfc, p_sfc, EXTRAPOLATE_TARGETS), FieldList)
    # also for a Field h_sfc and p_sfc
    assert isinstance(func(t_sfc, h_sfc[0], p_sfc[0], EXTRAPOLATE_TARGETS), FieldList)

    # a single Field t_sfc and a single number give a Field, as the FieldList implementation
    assert isinstance(func(t_sfc[0], h_sfc[0], p_sfc[0], 105000.0), Field)
    assert isinstance(func(t_sfc[0], h_sfc[0], p_sfc[0], EXTRAPOLATE_TARGETS), FieldList)


def _assert_same_fields(res, ref):
    """Check that two Fields, or two FieldLists, have the same values and metadata."""
    from earthkit.data import Field

    if isinstance(ref, Field):
        assert isinstance(res, Field)
        res, ref = [res], [ref]
    else:
        assert type(res) is type(ref)
        assert len(res) == len(ref)
    for r, e in zip(res, ref):
        for key in [
            "parameter.variable",
            "parameter.units",
            "vertical.level_type",
            "vertical.level",
            "time.valid_datetime",
            "time.step",
            "ensemble.member",
            "geography.shape",
        ]:
            assert r.get(key) == e.get(key), key
        np.testing.assert_array_equal(r.to_numpy(), e.to_numpy())


@pytest.mark.skipif(NO_EKD, reason="EKD is not installed")
@pytest.mark.parametrize(
    "target_p", [105000.0, EXTRAPOLATE_TARGETS, np.array(EXTRAPOLATE_TARGETS)], ids=["number", "list", "array"]
)
@pytest.mark.parametrize("name", EXTRAPOLATE_NAMES)
def test_high_level_extrapolate_below_surface_single_field_like_the_fieldlist_module(name, target_p):
    from earthkit.data import Field, FieldList

    t_sfc, h_sfc, p_sfc = (x[0] for x in _extrapolate_surface_args("fieldlist"))
    impl = getattr(_backend_module("fieldlist"), name)
    func = getattr(vertical_high_level, name)

    ref = impl(t_sfc, h_sfc, p_sfc, target_p)
    res = func(t_sfc, h_sfc, p_sfc, target_p)
    assert isinstance(ref, Field if np.ndim(target_p) == 0 else FieldList)
    assert _n_finite(ref) > 0
    _assert_same_fields(res, ref)

    # a number for h_sfc and p_sfc
    _assert_same_fields(func(t_sfc, 100.0, 100000.0, target_p), impl(t_sfc, 100.0, 100000.0, target_p))


@pytest.mark.skipif(NO_EKD, reason="EKD is not installed")
@pytest.mark.parametrize("name", EXTRAPOLATE_NAMES)
def test_high_level_extrapolate_below_surface_single_field_options(name):
    t_sfc, h_sfc, p_sfc = (x[0] for x in _extrapolate_surface_args("fieldlist"))
    func = getattr(vertical_high_level, name)
    impl = getattr(_backend_module("fieldlist"), name)

    # vertical_dim is not supported for a Field, as for a FieldList
    with pytest.raises(TypeError, match="vertical_dim"):
        func(t_sfc, h_sfc, p_sfc, EXTRAPOLATE_TARGETS, vertical_dim=0)

    # column_keys is forwarded
    res = func(t_sfc, h_sfc, p_sfc, EXTRAPOLATE_TARGETS, column_keys=["time.step"])
    _assert_same_fields(res, impl(t_sfc, h_sfc, p_sfc, EXTRAPOLATE_TARGETS, column_keys=["time.step"]))
    with pytest.raises(ValueError, match="vertical"):
        func(t_sfc, h_sfc, p_sfc, EXTRAPOLATE_TARGETS, column_keys=["vertical.level"])


@pytest.mark.skipif(NO_EKD, reason="EKD is not installed")
@pytest.mark.parametrize("name", EXTRAPOLATE_NAMES)
def test_high_level_extrapolate_below_surface_single_field_calls_the_fieldlist_module(recorder, name):
    calls = recorder("fieldlist", name)
    pos = (_first_argument("fieldlist")[0], object(), object(), object())

    assert getattr(vertical_high_level, name)(*pos) == "result"
    ((args, kwargs),) = calls
    assert args == pos
    assert kwargs == {}


@pytest.mark.skipif(NO_EKD, reason="EKD is not installed")
@pytest.mark.parametrize("name", EXTRAPOLATE_NAMES)
def test_high_level_extrapolate_below_surface_fieldlist_does_not_support_vertical_dim(name):
    args = _extrapolate_surface_args("fieldlist")
    with pytest.raises(TypeError, match="vertical_dim"):
        getattr(vertical_high_level, name)(*args, EXTRAPOLATE_TARGETS, vertical_dim=0)


@pytest.mark.parametrize("backend", ["array", "xarray"])
@pytest.mark.parametrize("name", EXTRAPOLATE_NAMES)
def test_high_level_extrapolate_below_surface_does_not_support_column_keys(name, backend):
    _skip_if_not_installed(backend)
    args = _extrapolate_surface_args(backend)
    with pytest.raises(TypeError, match="column_keys"):
        getattr(vertical_high_level, name)(*args, EXTRAPOLATE_TARGETS, column_keys=["time.step"])


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("name", EXTRAPOLATE_NAMES)
def test_high_level_extrapolate_below_surface_forwarded_arguments(recorder, name, backend):
    _skip_if_not_installed(backend)
    calls = recorder(backend, name)
    func = getattr(vertical_high_level, name)

    first = _first_argument(backend)
    pos = (first, object(), object(), object())

    # the optional arguments are not forwarded unless given
    assert func(*pos) == "result"
    ((args, kwargs),) = calls
    assert args == pos
    assert kwargs == {}

    # vertical_dim is forwarded also when it is 0
    calls.clear()
    if backend == "fieldlist":
        func(*pos, column_keys=["a"])
        assert calls[0][1] == {"column_keys": ["a"]}
    else:
        func(*pos, vertical_dim=0 if backend == "array" else "lev")
        assert calls[0][1] == {"vertical_dim": 0 if backend == "array" else "lev"}


def test_high_level_extrapolate_below_surface_signatures():
    for name in EXTRAPOLATE_NAMES:
        params = list(inspect.signature(getattr(vertical_high_level, name)).parameters)
        assert params == ["t_sfc", "h_sfc", "p_sfc", "target_p", "vertical_dim", "column_keys"], name


# -----------------------------------------------------------------------------
# the array implementations take an array: a list or a number matches no implementation
# -----------------------------------------------------------------------------

CONVERTERS = [
    "geopotential_height_from_geopotential",
    "geopotential_from_geopotential_height",
    "geopotential_height_from_geometric_height",
    "geopotential_from_geometric_height",
    "geometric_height_from_geopotential_height",
    "geometric_height_from_geopotential",
]

# what the dispatcher says when the argument it checks is not one of the implemented types
NO_DISPATCHER = "No dispatcher matched"


@pytest.mark.parametrize("name", CONVERTERS)
@pytest.mark.parametrize("z", [[1000.0, 10000.0], 1000.0], ids=["list", "number"])
def test_high_level_converter_needs_an_array(name, z):
    """The documented input is an array: a list or a number is not dispatched to an implementation."""
    with pytest.raises(TypeError, match=NO_DISPATCHER):
        getattr(vertical_high_level, name)(z)


@pytest.mark.parametrize("value", ["list", "number"])
@pytest.mark.parametrize("name", NAMES)
def test_high_level_profile_input_is_not_array_like(name, value):
    """The argument the profile functions dispatch on must be an array, not a list or a number."""
    args, kwargs = CASES[name](_Form("array"))
    first = np.asarray(args[0])
    replacement = first.tolist() if value == "list" else float(first.ravel()[0])
    args = (replacement,) + tuple(args[1:])

    with pytest.raises(TypeError, match=NO_DISPATCHER):
        getattr(vertical_high_level, name)(*args, **kwargs)


def test_high_level_array_input_is_dispatched():
    """The same calls do work with the arrays the implementations accept, also a 0D one."""
    for z in [np.array([1000.0, 10000.0]), np.asarray(1000.0)]:
        res = vertical_high_level.geopotential_height_from_geopotential(z)
        np.testing.assert_allclose(res, z / constants.g, rtol=1e-12)

    args, kwargs = CASES["pressure_on_hybrid_levels"](_Form("array"))
    res = vertical_high_level.pressure_on_hybrid_levels(*args, **kwargs)
    assert _n_finite(res) > 0


# -----------------------------------------------------------------------------
# a single Field as the dispatch argument: the FieldList implementation takes it
# -----------------------------------------------------------------------------


def _single_sp_field():
    """The surface pressure of the SP case as a single Field."""
    from earthkit.data import Field

    sp = _Form("fieldlist").single(SP, "sp", "Pa")[0]
    assert isinstance(sp, Field)
    return sp


@pytest.mark.skipif(NO_EKD, reason="EKD is not installed")
@pytest.mark.parametrize("output", ["full", ["full", "delta"]], ids=["str", "list"])
def test_high_level_pressure_on_hybrid_levels_single_field(output):
    """A single Field sp is routed to the FieldList implementation, as the overload declares."""
    from earthkit.data import Field, FieldList

    kwargs = dict(A=HYB_A, B=HYB_B, levels=[2, 3], output=output)
    sp = _single_sp_field()
    impl = _backend_module("fieldlist").pressure_on_hybrid_levels

    ref = impl(sp, **kwargs)
    res = vertical_high_level.pressure_on_hybrid_levels(sp, **kwargs)

    assert _n_finite(ref) > 0
    _assert_same(res, ref, "fieldlist")
    # as the FieldList holding only this Field
    _assert_same(res, impl(FieldList.from_fields([sp]), **kwargs), "fieldlist")
    # a Field gives a FieldList, like the FieldList implementation
    for x in res if isinstance(res, tuple) else [res]:
        assert isinstance(x, FieldList)
        assert not isinstance(x, Field)


@pytest.mark.skipif(NO_EKD, reason="EKD is not installed")
def test_high_level_pressure_on_hybrid_levels_single_field_calls_the_fieldlist_module(recorder):
    calls = recorder("fieldlist", "pressure_on_hybrid_levels")
    sp = _single_sp_field()

    assert vertical_high_level.pressure_on_hybrid_levels(sp, A=object(), B=object()) == "result"

    ((args, kwargs),) = calls
    assert args == (sp,)
    # the same arguments the other implementations receive, the optional ones only when given
    assert set(kwargs) == {"A", "B", "levels", "alpha_top", "output"}
    assert "vertical_dim" not in kwargs
    assert "column_keys" not in kwargs


@pytest.mark.skipif(NO_EKD, reason="EKD is not installed")
def test_high_level_pressure_on_hybrid_levels_single_field_options():
    sp = _single_sp_field()
    impl = _backend_module("fieldlist").pressure_on_hybrid_levels

    # column_keys is forwarded
    res = vertical_high_level.pressure_on_hybrid_levels(sp, A=HYB_A, B=HYB_B, column_keys=["time.step"])
    _assert_same(res, impl(sp, A=HYB_A, B=HYB_B, column_keys=["time.step"]), "fieldlist")
    with pytest.raises(ValueError, match="vertical"):
        vertical_high_level.pressure_on_hybrid_levels(sp, A=HYB_A, B=HYB_B, column_keys=["vertical.level"])

    # vertical_dim is not supported by the FieldList implementation, also for a Field
    with pytest.raises(TypeError, match="vertical_dim"):
        vertical_high_level.pressure_on_hybrid_levels(sp, A=HYB_A, B=HYB_B, vertical_dim=0)
