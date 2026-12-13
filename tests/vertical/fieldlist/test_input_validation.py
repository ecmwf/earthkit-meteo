# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

"""Input validation of the FieldList backend of the vertical package.

Bad arguments are rejected before any computation, with a clear message: the runtime invariants
of :func:`~earthkit.meteo.vertical.fieldlist.utils.to_resulting_fieldlist` and of the hybrid
pressure output handling (C17), the signatures which accept a single Field (A28), an invalid
``coord_type`` (A29), the ``output`` argument of
:func:`~earthkit.meteo.vertical.fieldlist.pressure_on_hybrid_levels` (A30) and a scalar ``coords``
(C40). The tests are also run with ``python -O``: the errors do not come from ``assert``
statements.
"""

import datetime
from typing import get_args, get_type_hints

import numpy as np
import pytest

from earthkit.meteo.utils.testing import NO_EKD

pytestmark = pytest.mark.skipif(NO_EKD, reason="EKD is not installed")

SHAPE = (2, 3)
LAT = np.array([[10.0, 10.0, 10.0], [20.0, 20.0, 20.0]])
LON = np.array([[0.0, 5.0, 10.0], [0.0, 5.0, 10.0]])
BASE = datetime.datetime(2018, 8, 1, 12)

# hybrid levels with 2 full-levels (the half-levels 0, 1 and 2)
A = np.array([0.0, 2000.0, 4000.0])
B = np.array([0.0, 0.2, 1.0])


def _field(level, variable, level_type, values, units="1"):
    from earthkit.data import Field

    return Field.from_components(
        values=np.asarray(values, dtype=float),
        parameter={"variable": variable, "units": units},
        vertical={"level": level, "level_type": level_type},
        geography={"latitudes": LAT, "longitudes": LON},
        time={"base_datetime": BASE, "step": 0},
        ensemble={"member": 0},
    )


def _fl(fields):
    from earthkit.data import FieldList

    return FieldList.from_fields(list(fields))


def _column(variable, level_type, levels, offset=0.0):
    """A FieldList holding one profile: a field with the value ``level + offset`` for each level."""
    return _fl([_field(lev, variable, level_type, offset + lev * np.ones(SHAPE)) for lev in levels])


# --------------------------------------------------------------------------------------
# C17: the invariants of to_resulting_fieldlist are errors, not asserts
# --------------------------------------------------------------------------------------


def _template():
    return _field(1.0, "t", "hybrid", np.zeros(SHAPE))


def test_to_resulting_fieldlist_invariants():
    from earthkit.meteo.vertical.fieldlist.utils import to_resulting_fieldlist

    arr = np.zeros((2, *SHAPE))
    vertical_meta = {"level_type": "hybrid"}

    # the happy path: one output field per array element
    out = to_resulting_fieldlist(arr, template=_template(), levels=[1.0, 2.0], vertical=vertical_meta)
    assert len(out) == 2

    with pytest.raises(ValueError, match="A template Field must be provided"):
        to_resulting_fieldlist(arr, template=None, levels=[1.0, 2.0], vertical=vertical_meta)
    with pytest.raises(ValueError, match="Levels must be provided"):
        to_resulting_fieldlist(arr, template=_template(), levels=None, vertical=vertical_meta)
    # the failure mode of the zip() silently truncating the output under python -O
    with pytest.raises(ValueError, match="number of levels must match"):
        to_resulting_fieldlist(arr, template=_template(), levels=[1.0], vertical=vertical_meta)
    with pytest.raises(ValueError, match="number of levels must match"):
        to_resulting_fieldlist(arr, template=_template(), levels=[1.0, 2.0, 3.0], vertical=vertical_meta)


def test_to_resulting_fieldlist_unknown_param_name():
    from earthkit.meteo.vertical.fieldlist.utils import to_resulting_fieldlist

    # before the fix: TypeError: 'NoneType' is not subscriptable (or a bare KeyError)
    with pytest.raises(ValueError, match="Unknown parameter"):
        to_resulting_fieldlist(
            np.zeros((2, *SHAPE)),
            template=_template(),
            levels=[1.0, 2.0],
            vertical={"level_type": "hybrid"},
            param_name="not_a_parameter_name",
        )


def test_to_resulting_fieldlist_invalid_level_type():
    from earthkit.meteo.vertical.fieldlist.utils import to_resulting_fieldlist

    for bad in (5, ["hybrid"], object()):
        with pytest.raises(ValueError, match='"level_type"'):
            to_resulting_fieldlist(
                np.zeros((2, *SHAPE)), template=_template(), levels=[1.0, 2.0], vertical={"level_type": bad}
            )


# --------------------------------------------------------------------------------------
# A29: an invalid coord_type is rejected before any computation
# --------------------------------------------------------------------------------------


def test_invalid_coord_type_rejected_before_compute(monkeypatch):
    import earthkit.meteo.vertical.fieldlist as vertical
    from earthkit.meteo.vertical import array

    calls = []

    def spy(*args, **kwargs):
        calls.append((args, kwargs))
        return np.zeros((1, *SHAPE))

    monkeypatch.setattr(array, "interpolate_monotonic", spy)
    monkeypatch.setattr(array, "interpolate_sleve_to_coord_levels", spy)

    data = _column("t", "hybrid", (1.0, 2.0))
    coords = _column("c", "hybrid", (1.0, 2.0), offset=10.0)

    # what earthkit-data rejects as a level type (unknown names are registered by it and stay
    # valid, as everywhere in the FieldList API)
    for bad in (5, ["pressure"], object()):
        with pytest.raises(ValueError, match='"coord_type"'):
            vertical.interpolate_monotonic(data, coords, [1.5], coord_type=bad)
        with pytest.raises(ValueError, match='"coord_type"'):
            vertical.interpolate_sleve_to_coord_levels(data, coords, coords, [1.5], bad)

    # nothing was computed: before the fix the error came from the metadata of the first output
    # field, after the computation of every first column
    assert calls == []

    # a valid coord_type still computes
    out = vertical.interpolate_monotonic(data, coords, [1.5], coord_type="pressure")
    assert len(calls) == 1 and len(out) == 1


# --------------------------------------------------------------------------------------
# A30: the "output" of pressure_on_hybrid_levels is validated once, up front
# --------------------------------------------------------------------------------------


BAD_OUTPUTS = [[], ["banana"], ["full", "full"], ["half", "alpha", "half"], ("full", "full"), ["full", 3], 5, None]


@pytest.mark.parametrize("bad", BAD_OUTPUTS, ids=repr)
def test_pressure_on_hybrid_levels_bad_output_rejected_before_compute(monkeypatch, bad):
    import earthkit.meteo.vertical.fieldlist as vertical
    from earthkit.meteo.vertical import array

    calls = []
    monkeypatch.setattr(array, "pressure_on_hybrid_levels", lambda *a, **k: calls.append(1))

    sp = _field(0, "sp", "surface", 100000.0 * np.ones(SHAPE))
    with pytest.raises(ValueError, match='Invalid "output"'):
        vertical.pressure_on_hybrid_levels(sp, A=A, B=B, output=bad)
    assert calls == []


def test_pressure_on_hybrid_levels_output_level_message():
    # the existing message of the FieldList-only "level" restriction is kept
    import earthkit.meteo.vertical.fieldlist as vertical

    sp = _field(0, "sp", "surface", 100000.0 * np.ones(SHAPE))
    with pytest.raises(ValueError, match="'level' is not supported"):
        vertical.pressure_on_hybrid_levels(sp, A=A, B=B, output=["full", "level"])


def test_pressure_on_hybrid_levels_output_valid_forms():
    import earthkit.meteo.vertical.fieldlist as vertical

    sp = _field(0, "sp", "surface", 100000.0 * np.ones(SHAPE))
    single = vertical.pressure_on_hybrid_levels(sp, A=A, B=B, output="full")
    full, half = vertical.pressure_on_hybrid_levels(sp, A=A, B=B, output=("full", "half"))
    # any iterable of names is accepted, as before
    again = vertical.pressure_on_hybrid_levels(sp, A=A, B=B, output=(name for name in ["full"]))

    # 2 sp levels... one sp field: 2 full-levels and 3 half-levels
    assert len(single) == 2 and len(again) == 2 and len(full) == 2 and len(half) == 3
    np.testing.assert_allclose(single.to_numpy(), full.to_numpy())
    np.testing.assert_allclose(single.to_numpy(), again.to_numpy())


# --------------------------------------------------------------------------------------
# C40: a scalar coords gets a correct message
# --------------------------------------------------------------------------------------


def test_scalar_coords_message():
    import earthkit.meteo.vertical.fieldlist as vertical

    data = _column("t", "hybrid", (1.0, 2.0))
    kw = {"coord_type": "pressure"}

    # before the fix: "Length of provided coords array does not match ... 1 values provided"
    for scalar in (500.0, np.float64(500.0), np.array(500.0)):
        with pytest.raises(ValueError, match="single number") as excinfo:
            vertical.interpolate_monotonic(data, scalar, [1.5], **kw)
        assert "Length of provided coords array" not in str(excinfo.value)

    # a 1D array with the wrong length keeps its accurate message
    with pytest.raises(ValueError, match="Length of provided coords array"):
        vertical.interpolate_monotonic(data, [1.0, 2.0, 3.0], [1.5], **kw)


# --------------------------------------------------------------------------------------
# A28: the annotations accept a Field where the runtime does
# --------------------------------------------------------------------------------------


# (function, the arguments which can be a single Field: it is wrapped into a FieldList by
# _as_fieldlist / accepted by the isinstance checks)
FIELD_SIGNATURES = [
    (
        "relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta",
        ("t", "q", "alpha", "delta"),
    ),
    ("relative_geopotential_thickness_on_hybrid_levels", ("t", "q")),
    ("geopotential_on_hybrid_levels", ("t", "q")),
    ("height_on_hybrid_levels", ("t", "q")),
    ("interpolate_hybrid_to_pressure_levels", ("data",)),
    ("interpolate_hybrid_to_height_levels", ("data", "t", "q")),
    ("interpolate_pressure_to_height_levels", ("data", "z")),
    ("interpolate_monotonic", ("data", "coords")),
    ("interpolate_to_pressure_levels", ("data",)),
    ("interpolate_sleve_to_coord_levels", ("data", "h", "coord")),
    ("interpolate_sleve_to_theta_levels", ("data", "h", "theta")),
]


@pytest.mark.parametrize("name,args", FIELD_SIGNATURES)
def test_annotations_accept_field(name, args):
    from earthkit.data import Field

    import earthkit.meteo.vertical.fieldlist as vertical

    hints = get_type_hints(getattr(vertical, name))
    for arg in args:
        annotation = hints[arg]
        assert Field in get_args(annotation) or annotation is Field, (name, arg, annotation)


def test_single_field_profile_partner():
    # a single Field is accepted as a profile partner (a one-field column used everywhere)
    import earthkit.meteo.vertical.fieldlist as vertical

    t = _field(2, "t", "hybrid", 280.0 * np.ones(SHAPE))
    q = _field(2, "q", "hybrid", 0.005 * np.ones(SHAPE))
    alpha = _field(2, "alpha", "hybrid", 0.5 * np.ones(SHAPE))
    delta = _field(2, "delta", "hybrid", 700.0 * np.ones(SHAPE))

    out = vertical.relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta(t, q, alpha, delta)
    ref = vertical.relative_geopotential_thickness_on_hybrid_levels_from_alpha_delta(
        _fl([t]), _fl([q]), _fl([alpha]), _fl([delta])
    )

    assert len(out) == len(ref) == 1
    np.testing.assert_allclose(out[0].to_numpy(), ref[0].to_numpy())
    assert out[0].get("vertical.level_type") == "hybrid"
