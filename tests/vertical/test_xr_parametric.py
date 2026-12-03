# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

"""Tests of the xarray backends of the CF parametric vertical levels.

Each xarray function is compared with the array backend of the same operation, called with the
terms the :mod:`~earthkit.meteo.vertical.xarray._cf` decoder reads from the file: a wrapper is
supposed to only move the data around, so the two results must agree. The inputs are the
synthetic netCDF files of ``tests/data/scripts/make_parametric_nc.py``, in the strict (CF
7.1.4) and, for two of them, in the lenient form (see ``tests/vertical/test_xr_cf.py``).

What the files exercise:

============================ ================================================================
File                         Exercised
============================ ================================================================
parametric_sigma             pressure on full and half levels, midpoint reconstruction
parametric_sigma_noptop      a coordinate without the optional ``ptop`` term
parametric_sigma_nonmid      full levels which are not the midpoints of the interfaces
parametric_hybrid_a_p0       non-SI units (``p0`` in hPa), 91 levels
parametric_hybrid_ap_137     137 levels with ``ap``/``b``, several horizontal dimensions, ``zs``
parametric_hybrid_ap_137_lenient   the half levels given as bounds on the terms
parametric_ln_pressure       a coordinate without surface term: the levels are a 1D profile
parametric_hybrid_sigma_ln_pressure   a coordinate without midpoint reconstruction
parametric_sleve             height-based, non-SI units (``ztop`` in km), surface-to-top order
parametric_hybrid_height     height-based, orography transposed with respect to the data
parametric_hybrid_height_lenient   the same, lenient form
============================ ================================================================
"""

from dataclasses import replace

import numpy as np
import pytest

from earthkit.meteo import constants
from earthkit.meteo.utils.testing import NO_XARRAY

pytestmark = pytest.mark.skipif(NO_XARRAY, reason="xarray is not installed")

SN_HH = "atmosphere_hybrid_height_coordinate"
SN_SLEVE = "atmosphere_sleve_coordinate"
SN_SIGMA = "atmosphere_sigma_coordinate"

HEIGHT_BASED = (SN_HH, SN_SLEVE)

# the files of each kind, and the ones whose coordinate has a surface pressure
PRESSURE_FILES = (
    "parametric_sigma",
    "parametric_sigma_noptop",
    "parametric_sigma_nonmid",
    "parametric_hybrid_a_p0",
    "parametric_hybrid_ap_137",
    "parametric_hybrid_ap_137_lenient",
    "parametric_ln_pressure",
    "parametric_hybrid_sigma_ln_pressure",
)
HEIGHT_FILES = ("parametric_sleve", "parametric_hybrid_height", "parametric_hybrid_height_lenient")
SURFACE_FILES = tuple(f for f in PRESSURE_FILES if f != "parametric_ln_pressure")

# what ``half_levels="midpoint"`` gives on each file. The interfaces are reconstructed from the
# full-level terms, and only when the formula of the coordinate and the values of the file allow
# it: "ok" means that the full levels of the file are the midpoints of its interfaces, so the
# reconstruction gives the interfaces of the file; a file which is not "ok" and not refused has
# full levels which are not its midpoints, and the reconstruction follows the hybrid definition
# instead; the values of the table are the message of the ValueError which is raised.
MIDPOINT_OK = (
    "parametric_sigma",
    "parametric_sigma_noptop",
    # the hybrid pressure "ap" of these files is rebuilt as a pressure: see AP_FILES
    "parametric_hybrid_ap_137",
    "parametric_hybrid_ap_137_lenient",
)
# the files which spell the hybrid pressure "ap" (Pa) instead of the dimensionless "a" (times p0):
# see ``test_half_levels_midpoint_of_an_ap_coordinate``
AP_FILES = ("parametric_hybrid_ap_137", "parametric_hybrid_ap_137_lenient")
MIDPOINT_RAISE = {
    "parametric_ln_pressure": "midpoint reconstruction is not supported",
    "parametric_hybrid_sigma_ln_pressure": "midpoint reconstruction is not supported",
    "parametric_hybrid_a_p0": "is not monotonic",
    "parametric_sleve": "expected to be approximately 0",
    "parametric_hybrid_height": "expected to be approximately 0",
    "parametric_hybrid_height_lenient": "expected to be approximately 0",
}

# the files whose full levels are not the midpoints of their interfaces: the hydrostatic
# integration of the hybrid definition would place the layers at the wrong levels
NOT_MIDPOINTS = ("parametric_sigma_nonmid", "parametric_hybrid_sigma_ln_pressure")

HYDROSTATIC_FILES = tuple(f for f in SURFACE_FILES if f not in NOT_MIDPOINTS)

# a term whose unit is not SI, the factor it needs, and the function to check it with
NON_SI = (
    ("parametric_sigma", "ptop", 100.0, "pressure"),
    ("parametric_hybrid_a_p0", "p0", 100.0, "pressure"),
    ("parametric_sleve", "ztop", 1000.0, "height"),
)


def _xr():
    import xarray as xr

    return xr


def _cf():
    from earthkit.meteo.vertical.xarray import _cf

    return _cf


def _par():
    from earthkit.meteo.vertical import array

    return array


def _vxr():
    import earthkit.meteo.vertical.xarray as vertical_xarray

    return vertical_xarray


def _hybrid():
    """The hybrid xarray functions: the metadata of the results is the one they give."""
    from earthkit.meteo.vertical.xarray import hybrid

    return hybrid


# ---------------------------------------------------------------------------------------
# The data, and the same coordinate for the array backend
# ---------------------------------------------------------------------------------------


class File:
    """A test file: the data, the field it holds and the vertical dimension of its coordinate."""

    def __init__(self, name, **kwargs):
        from earthkit.meteo.utils import testing

        xr = _xr()
        self.name = name
        self.ds = xr.open_dataset(testing.get_test_data(f"{name}.nc", "test-data"), decode_coords="all", **kwargs)
        parsed = _cf()._parse(self.ds)
        self.standard_name = parsed.standard_name
        self.vertical_dim = parsed.vertical_dim
        self.nlev = parsed.nlev
        self.surface_dims = parsed.surface_dims()
        self.coord = _cf().find_coordinate(self.ds)[0]
        self.t = next(self.ds[v] for v in self.ds.data_vars if self.vertical_dim in self.ds[v].dims)
        self.q = self.ds["q"] if "q" in self.ds.data_vars else None
        self.zs = self.ds["zs"] if "zs" in self.ds.data_vars else None

    def __repr__(self):
        return f"<File {self.name}>"

    @property
    def height_based(self):
        return self.standard_name in HEIGHT_BASED

    @property
    def levels(self):
        """The name of the vertical dimension of the full-level outputs."""
        return self.vertical_dim

    @property
    def interfaces(self):
        """The name of the vertical dimension of the half-level outputs."""
        return f"{self.vertical_dim}_half"

    def horizontal(self, da=None):
        """The dimensions of a field, without the vertical one, in the order of the field."""
        da = self.t if da is None else da
        return tuple(d for d in da.dims if d != self.vertical_dim)

    def field(self, value):
        """A field with the layout of the temperature, with a constant value."""
        return self.t * 0 + value

    def surface(self, value):
        """A surface field: the layout of the temperature, without the vertical dimension.

        Without the attributes: the field of another quantity than the temperature cannot
        claim its units.
        """
        s = self.t.isel({self.vertical_dim: 0}).drop_vars(self.vertical_dim, errors="ignore")
        return (s * 0 + value).drop_attrs()

    def carrier(self, align=False, obj=None, **terms):
        """The terms of the coordinate of the file, as a carrier for the array backend.

        ``align`` puts the surface terms in the dimension order of the field, since that is the
        layout the array backend computes with. ``obj`` is the xarray object to read the
        coordinate from: the file (the full *and* the half levels) or one of its fields (only
        the full ones). ``terms`` replaces the value of some terms.

        The level terms are widened to float64, the data type the xarray wrapper computes with
        (see :meth:`earthkit.meteo.vertical.xarray._cf._Parsed.level_values`), while the surface
        terms and the scalars are left as the file gives them, as the wrapper does: a float32
        term would make the two backends compute with a different precision, which the
        cancellation of the hybrid formulas near the surface turns into a large difference.
        """
        c = _cf().decode(self.ds if obj is None else obj, align=self.t if align else None)
        c = replace(
            c,
            full={k: np.asarray(v, dtype=float) for k, v in c.full.items()},
            half={k: np.asarray(v, dtype=float) for k, v in c.half.items()},
        )
        for name, value in terms.items():
            if not hasattr(value, "dims"):
                value = np.asarray(value, dtype=float)
            _group(c, name)[name] = value
        return c


def _group(carrier, term):
    """The group of a carrier a term is stored in: its surface terms when it is a new one."""
    for name in ("full", "half", "surface", "scalar"):
        if term in getattr(carrier, name):
            return getattr(carrier, name)
    return carrier.surface


def check(res, ref, vertical_dim, surface=()):
    """Compare a DataArray with the array the array backend returned for the same input.

    ``ref`` is a numpy array with the vertical dimension first and the horizontal ones in the
    order of ``surface``, or a labelled xarray object to compare with, dimension name by
    dimension name. The dimensions are aligned by name, in whatever order each side has them:
    a term which is transposed with respect to the data, like the orography of the UM file, is
    then checked correctly.
    """
    xr = _xr()
    if isinstance(ref, xr.DataArray):
        # a labelled reference: the dimensions say where its values are, nothing to guess
        assert set(res.dims) == set(ref.dims), (res.dims, ref.dims)
        assert res.sizes == ref.sizes, (res.sizes, ref.sizes)
        order = sorted(res.dims)
        np.testing.assert_allclose(
            res.transpose(*order).values,
            ref.transpose(*order).values,
            rtol=1e-11,
            atol=1e-6,
            verbose=True,
        )
        return
    ref = np.asarray(ref)
    surface = tuple(d for d in surface if d in res.dims)
    dims = (vertical_dim,) + surface
    assert set(res.dims) == set(dims), (res.dims, dims)
    assert tuple(res.sizes[d] for d in dims) == ref.shape, (res.dims, res.shape, ref.shape, dims)
    ref = xr.DataArray(ref, dims=dims)
    order = sorted(res.dims)
    np.testing.assert_allclose(
        res.transpose(*order).values, ref.transpose(*order).values, rtol=1e-11, atol=1e-6, verbose=True
    )


def check_param(da, param):
    """The result carries the name and the metadata of the parameter, as the hybrid outputs do.

    ``param`` is a parameter of :mod:`earthkit.meteo.vertical.xarray.hybrid`: the metadata of a
    parametric result is the one the FieldList version of the same function gives.
    """
    xr = _xr()
    want = _hybrid()._set_param(xr.DataArray(np.zeros(1)), param)
    assert da.name == want.name, (da.name, want.name, param)
    assert da.attrs == want.attrs, (da.attrs, want.attrs, param)


def values(da, vertical_dim):
    """The values of a field, with the vertical dimension first, for the array backend.

    The data type is left as it is: the wrapper computes with the field as the data holds it,
    and an interpolation keeps the data type of its input.
    """
    return np.asarray(da.transpose(vertical_dim, *(d for d in da.dims if d != vertical_dim)))


# ---------------------------------------------------------------------------------------
# Pressure, alpha and delta
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", PRESSURE_FILES)
@pytest.mark.parametrize("output", ["full", "half", "alpha", "delta"])
def test_pressure(name, output):
    f = File(name)
    res = _vxr().pressure_on_parametric_levels(f.ds, output=output)
    ref = _par().pressure_on_parametric_levels(f.carrier(), output=output, vertical_dim=0)

    half = output == "half"
    check(res, ref, f.interfaces if half else f.levels, f.surface_dims)
    check_param(res, _hybrid()._PRESSURE_PARAMS[output])
    assert res.dims[0] == (f.interfaces if half else f.levels)
    # the full levels are labelled with the values of the coordinate, the interfaces with their index
    if half:
        np.testing.assert_array_equal(res.coords[f.interfaces].values, np.arange(f.nlev + 1))
    else:
        np.testing.assert_allclose(res.coords[f.levels].values, f.ds[f.vertical_dim].values)


@pytest.mark.parametrize("name", ["parametric_sigma", "parametric_hybrid_height"])
def test_multiple_outputs(name):
    """A list of outputs gives one result per output, in the order which was asked for."""
    f = File(name)
    vxr = _vxr()
    func = vxr.height_on_parametric_levels if f.height_based else vxr.pressure_on_parametric_levels
    if f.height_based:
        outputs = ["half", "full"]
        dims = [f.interfaces, f.levels]
        names = ["h", "h"]
    else:
        outputs = ["half", "full", "alpha"]
        dims = [f.interfaces, f.levels, f.levels]
        names = ["pres_half", "pres", "hybrid_alpha"]

    res = func(f.ds, output=outputs)
    assert [r.dims[0] for r in res] == dims
    assert [r.name for r in res] == names
    # a list of one output is a single DataArray, and each output is the one of the single call
    assert isinstance(func(f.ds, output=[outputs[-1]]), _xr().DataArray)
    for o, r in zip(outputs, res):
        check(r, func(f.ds, output=o).values, r.dims[0], r.dims[1:])
    with pytest.raises(ValueError, match="output"):
        func(f.ds, output=[])


@pytest.mark.parametrize("name", ["parametric_sigma", "parametric_hybrid_height"])
def test_vertical_dim_argument(name):
    """The name of the vertical dimension of the outputs can be chosen."""
    f = File(name)
    vxr = _vxr()
    func = vxr.height_on_parametric_levels if f.height_based else vxr.pressure_on_parametric_levels
    res = func(f.ds, output=["full", "half"], vertical_dim="plev")
    assert res[0].dims[0] == "plev"
    assert res[1].dims[0] == "plev_half"
    np.testing.assert_allclose(res[0].coords["plev"].values, f.ds[f.vertical_dim].values)
    eager = func(f.ds, output="full")
    check(res[0], eager.values, "plev", eager.dims[1:])


@pytest.mark.parametrize("name, term, factor, kind", NON_SI)
def test_non_si_units(name, term, factor, kind):
    """The unit a term declares is applied: taking its value as SI gives another result."""
    f = File(name)
    vxr = _vxr()
    par = _par()
    c = f.carrier()
    assert c.units[term] not in ("", "1")

    # the same coordinate, with the term converted by hand and no unit left
    si = replace(
        c,
        units={k: v for k, v in c.units.items() if k != term},
        full=dict(c.full),
        half=dict(c.half),
        surface=dict(c.surface),
        scalar=dict(c.scalar),
    )
    group = _group(si, term)
    group[term] = np.asarray(group[term], dtype=float) * factor

    if kind == "height":
        res = vxr.height_on_parametric_levels(f.ds, output="full")
        check(res, par.height_on_parametric_levels(si, output="full", vertical_dim=0), f.levels, f.surface_dims)
        # taking the value of the term as SI gives another result
        naive = par.height_on_parametric_levels(replace(c, units={}), output="full", vertical_dim=0)
        assert not np.allclose(res.values, naive, atol=1e-6)
        # the levels of an atmosphere, in metres: not a thousand times smaller
        assert 1e3 < np.nanmax(np.abs(res.values)) < 1e6
    else:
        res = vxr.pressure_on_parametric_levels(f.ds, output="full")
        check(res, par.pressure_on_parametric_levels(si, output="full", vertical_dim=0), f.levels, f.surface_dims)
        wrong = par.pressure_on_parametric_levels(replace(c, units={}), output="full", vertical_dim=0)
        assert not np.allclose(res.values, wrong, atol=1e-6)


# ---------------------------------------------------------------------------------------
# Height
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", HEIGHT_FILES)
@pytest.mark.parametrize("h_type", ["geometric", "geopotential"])
@pytest.mark.parametrize("h_reference", ["ground", "sea"])
@pytest.mark.parametrize("output", ["full", "half"])
def test_height_on_height_based_levels(name, h_type, h_reference, output):
    f = File(name)
    res = _vxr().height_on_parametric_levels(f.ds, h_type=h_type, h_reference=h_reference, output=output)
    ref = _par().height_on_parametric_levels(
        f.carrier(), h_type=h_type, h_reference=h_reference, output=output, vertical_dim=0
    )
    check(res, ref, f.interfaces if output == "half" else f.levels, f.surface_dims)
    check_param(res, _hybrid()._HEIGHT_PARAMS[(h_type, h_reference)])
    # the height is in metres, also as geopotential height, and the interfaces are one more than the levels
    assert res.attrs["units"] == "m"
    assert res.sizes[res.dims[0]] == f.nlev + (1 if output == "half" else 0)


@pytest.mark.parametrize("name", HYDROSTATIC_FILES)
@pytest.mark.parametrize("h_type, h_reference", [("geometric", "sea"), ("geopotential", "ground")])
def test_height_hydrostatic(name, h_type, h_reference):
    """The height on a pressure-based coordinate: the hydrostatic integration of t and q."""
    f = File(name)
    vxr = _vxr()
    par = _par()
    t = f.t
    q = f.q if f.q is not None else f.field(1e-3)
    zs = f.zs if f.zs is not None else 0.0

    res = vxr.height_on_parametric_levels(f.ds, output="full", t=t, q=q, zs=zs, h_type=h_type, h_reference=h_reference)
    ref = par.height_on_parametric_levels(
        f.carrier(align=True),
        output="full",
        t=values(t, f.vertical_dim),
        q=values(q, f.vertical_dim),
        zs=np.asarray(zs),
        h_type=h_type,
        h_reference=h_reference,
        vertical_dim=0,
    )
    check(res, ref, f.levels, f.horizontal(t))
    assert res.dims == t.dims
    check_param(res, _hybrid()._HEIGHT_PARAMS[(h_type, h_reference)])

    if isinstance(zs, float):
        # a surface geopotential given as a number, or as the same value in a field
        same = vxr.height_on_parametric_levels(
            f.ds, output="full", t=t, q=q, zs=f.surface(zs), h_type=h_type, h_reference=h_reference
        )
        check(same, ref, f.levels, f.horizontal(t))


@pytest.mark.parametrize("name", NOT_MIDPOINTS)
def test_height_hydrostatic_refuses_levels_which_are_not_midpoints(name):
    """The hydrostatic integration refuses levels which are not the midpoints of its layers.

    The interpolation of a field to heights does not integrate the layers of the hybrid
    definition: it places the levels the data sits on at their own pressure, so it works here.
    """
    f = File(name)
    vxr, par = _vxr(), _par()
    t, q = f.t, f.q if f.q is not None else f.field(1e-3)
    match = "are not the midpoints of the half-level terms"

    with pytest.raises(ValueError, match=match):
        vxr.height_on_parametric_levels(f.ds, output="full", t=t, q=q, zs=0.0)
    with pytest.raises(ValueError, match=match):
        par.height_on_parametric_levels(
            f.carrier(align=True),
            output="full",
            t=values(t, f.vertical_dim),
            q=values(q, f.vertical_dim),
            zs=0.0,
            vertical_dim=0,
        )
    # the interpolation of a field does not put the full levels at the midpoints of the layers:
    # it computes the height of the levels the data sits on, from their own pressure (see the
    # notes of interpolate_parametric_to_height_levels), so it works on these levels too. The
    # thickness only integrates the layers between the pressures of the levels it is given, and
    # it is with it that the heights the interpolation moves between are bracketed: Phi/g, the
    # surface being at 0 (the geometric and the geopotential height only differ by a few per
    # cent here, and the targets are taken well inside the range)
    thick = vxr.relative_geopotential_thickness_on_parametric_levels(t, q, terms=f.ds)
    check(
        thick,
        par.relative_geopotential_thickness_on_parametric_levels(
            values(t, f.vertical_dim), values(q, f.vertical_dim), terms=f.carrier(align=True), vertical_dim=0
        ),
        f.levels,
        f.horizontal(t),
    )
    lo = float(thick.min(dim=f.vertical_dim).max()) / constants.g
    hi = float(thick.max(dim=f.vertical_dim).min()) / constants.g
    target = [lo + 0.3 * (hi - lo), lo + 0.7 * (hi - lo)]

    res = vxr.interpolate_parametric_to_height_levels(t, target, terms=f.ds, t=t, q=q, zs=0.0)
    ref = par.interpolate_parametric_to_height_levels(
        values(t, f.vertical_dim),
        target,
        terms=f.carrier(align=True),
        t=values(t, f.vertical_dim),
        q=values(q, f.vertical_dim),
        zs=0.0,
        vertical_dim=0,
    )
    check(res, ref, f.levels, f.horizontal(t))
    # the targets are inside the height range of every point: nothing is set to NaN here
    assert np.isfinite(res.values).all()


# ---------------------------------------------------------------------------------------
# Interpolation of a field
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", PRESSURE_FILES)
@pytest.mark.parametrize("interpolation", ["linear", "log"])
def test_interpolate_to_pressure(name, interpolation):
    f = File(name)
    vxr = _vxr()
    par = _par()
    target = [5.0e4, 7.0e4, 9.0e4]

    res = vxr.interpolate_parametric_to_pressure_levels(f.t, target, interpolation=interpolation)
    ref = par.interpolate_parametric_to_pressure_levels(
        values(f.t, f.vertical_dim),
        target,
        terms=f.carrier(align=True),
        interpolation=interpolation,
        vertical_dim=0,
    )
    check(res, ref, f.levels, f.horizontal(f.t))
    # the result keeps the name, the attributes, the layout and the vertical dimension of the data
    assert res.name == f.t.name
    assert res.attrs == f.t.attrs
    assert res.dims == f.t.dims
    np.testing.assert_allclose(res.coords[f.vertical_dim].values, target)

    # the same target given as a DataArray labelled with the vertical dimension
    xr = _xr()
    da = xr.DataArray(np.asarray(target), dims=[f.vertical_dim], coords={f.vertical_dim: target})
    check(
        vxr.interpolate_parametric_to_pressure_levels(f.t, da, interpolation=interpolation),
        ref,
        f.levels,
        f.horizontal(f.t),
    )


@pytest.mark.parametrize("name", ["parametric_sigma", "parametric_hybrid_ap_137"])
def test_interpolate_to_pressure_subset(name):
    """A contiguous subset of the levels which includes the bottom one is allowed."""
    f = File(name)
    vxr = _vxr()
    par = _par()
    t = f.t.isel({f.vertical_dim: slice(1, None)})

    res = vxr.interpolate_parametric_to_pressure_levels(t, [7.0e4])
    ref = par.interpolate_parametric_to_pressure_levels(
        values(t, f.vertical_dim), [7.0e4], terms=f.carrier(align=True), vertical_dim=0
    )
    check(res, ref, f.levels, f.horizontal(t))

    # the levels the field misses are the top ones: near the surface the answer is the same
    whole = vxr.interpolate_parametric_to_pressure_levels(f.t, [7.0e4])
    check(res, whole.values, f.levels, f.horizontal(t))


@pytest.mark.parametrize("name", HEIGHT_FILES)
def test_interpolate_to_height_on_height_levels(name):
    f = File(name)
    vxr = _vxr()
    par = _par()
    # the targets are within the height range of every point of the grid: outside it the
    # interpolation gives NaN, and the range of a point is the heights of its own levels, not
    # the ones of the whole grid (the orography of the UM file varies by 170 m)
    h = vxr.height_on_parametric_levels(f.ds, output="full", h_reference="sea")
    lo = float(h.min(dim=f.levels).max())
    hi = float(h.max(dim=f.levels).min())
    assert hi > lo
    target = [lo + 0.25 * (hi - lo), lo + 0.75 * (hi - lo)]

    res = vxr.interpolate_parametric_to_height_levels(f.t, target, h_reference="sea")
    ref = par.interpolate_parametric_to_height_levels(
        values(f.t, f.vertical_dim), target, terms=f.carrier(align=True), h_reference="sea", vertical_dim=0
    )
    check(res, ref, f.levels, f.horizontal(f.t))
    assert np.isfinite(res.values).all()
    np.testing.assert_allclose(res.coords[f.vertical_dim].values, target)


@pytest.mark.parametrize("name", ["parametric_sigma", "parametric_hybrid_ap_137_lenient", "parametric_hybrid_a_p0"])
@pytest.mark.parametrize("h_type, h_reference", [("geometric", "sea"), ("geopotential", "ground")])
def test_interpolate_to_height_hydrostatic(name, h_type, h_reference):
    f = File(name)
    vxr = _vxr()
    par = _par()
    target = [500.0, 5000.0]
    t = f.t
    q = f.q if f.q is not None else f.field(1e-3)
    zs = f.zs if f.zs is not None else 0.0

    # the interfaces come from the Dataset: the field only carries the full-level terms
    res = vxr.interpolate_parametric_to_height_levels(
        t, target, terms=f.ds, t=t, q=q, zs=zs, h_type=h_type, h_reference=h_reference
    )
    ref = par.interpolate_parametric_to_height_levels(
        values(t, f.vertical_dim),
        target,
        terms=f.carrier(align=True),
        t=values(t, f.vertical_dim),
        q=values(q, f.vertical_dim),
        zs=np.asarray(zs),
        h_type=h_type,
        h_reference=h_reference,
        vertical_dim=0,
    )
    check(res, ref, f.levels, f.horizontal(t))


# ---------------------------------------------------------------------------------------
# Geopotential thickness and geopotential
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", SURFACE_FILES)
def test_relative_geopotential_thickness(name):
    f = File(name)
    vxr = _vxr()
    par = _par()
    t = f.t
    q = f.q if f.q is not None else f.field(1e-3)

    res = vxr.relative_geopotential_thickness_on_parametric_levels(t, q, terms=f.ds)
    ref = par.relative_geopotential_thickness_on_parametric_levels(
        values(t, f.vertical_dim),
        values(q, f.vertical_dim),
        terms=f.carrier(align=True),
        vertical_dim=0,
    )
    check(res, ref, f.levels, f.horizontal(t))
    check_param(res, "relative_geopotential_thickness")
    assert res.attrs["units"] == "m2/s2"
    assert res.dims == t.dims
    # the thickness is counted from the surface: it is positive, and it grows as the pressure
    # falls (the bottom full level is above the surface, so its thickness is not nil)
    th = res.isel({d: 0 for d in res.dims if d != f.vertical_dim})
    p = vxr.pressure_on_parametric_levels(f.ds, output="full")
    p = p.isel({d: 0 for d in p.dims if d != f.levels})
    assert (th.values > 0).all()
    assert (np.diff(th.values) * np.diff(p.values) < 0).all()


@pytest.mark.parametrize("name", SURFACE_FILES)
def test_geopotential(name):
    f = File(name)
    vxr = _vxr()
    par = _par()
    t = f.t
    q = f.q if f.q is not None else f.field(1e-3)
    zs = f.zs if f.zs is not None else 0.0

    res = vxr.geopotential_on_parametric_levels(t, q, zs, terms=f.ds)
    ref = par.geopotential_on_parametric_levels(
        values(t, f.vertical_dim),
        values(q, f.vertical_dim),
        np.asarray(zs),
        terms=f.carrier(align=True),
        vertical_dim=0,
    )
    check(res, ref, f.levels, f.horizontal(t))
    check_param(res, "geopotential")

    # the geopotential is the thickness plus the surface geopotential
    thick = vxr.relative_geopotential_thickness_on_parametric_levels(t, q, terms=f.ds)
    np.testing.assert_allclose((res - thick - zs).values, 0, atol=1e-6)


# ---------------------------------------------------------------------------------------
# The carrier of the coordinate: Dataset, DataArray, terms
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", PRESSURE_FILES)
def test_data_array_carrier_full_levels_only(name):
    """A DataArray carries the full-level terms: the outputs which need the interfaces raise."""
    f = File(name)
    vxr = _vxr()

    res = vxr.pressure_on_parametric_levels(f.t, output="full")
    ref = _par().pressure_on_parametric_levels(f.carrier(), output="full", vertical_dim=0)
    check(res, ref, f.levels, f.surface_dims)

    for output in ("half", "alpha", "delta"):
        with pytest.raises(ValueError, match="Half-level terms are required"):
            vxr.pressure_on_parametric_levels(f.t, output=output)

    # a field function on a DataArray needs the interfaces too
    if f.standard_name != "atmosphere_ln_pressure_coordinate":
        with pytest.raises(ValueError, match="Half-level terms are required"):
            vxr.relative_geopotential_thickness_on_parametric_levels(f.t, f.field(1e-3))


@pytest.mark.parametrize("name", PRESSURE_FILES)
def test_half_terms_of_a_dataset(name):
    """The half terms of the Dataset, given explicitly, give the result of the Dataset."""
    f = File(name)
    vxr = _vxr()

    for output in ("half", "alpha", "delta"):
        want = vxr.pressure_on_parametric_levels(f.ds, output=output)
        res = vxr.pressure_on_parametric_levels(f.t, output=output, half_terms=dict(f.carrier().half))
        check(res, want.values, want.dims[0], want.dims[1:])

    # the same, given as the (NLEV, 2) CF bounds arrays of the file
    bounds = {k: np.asarray(v.values) for k, v in _cf()._parse(f.ds).half.items()}
    res = vxr.pressure_on_parametric_levels(f.t, output="half", half_terms=bounds)
    want = vxr.pressure_on_parametric_levels(f.ds, output="half")
    check(res, want.values, want.dims[0], want.dims[1:])


@pytest.mark.parametrize("name", PRESSURE_FILES + HEIGHT_FILES)
def test_half_levels_midpoint(name):
    """The interfaces can be reconstructed from the full levels, for some coordinates."""
    f = File(name)
    vxr, par = _vxr(), _par()
    func = vxr.height_on_parametric_levels if f.height_based else vxr.pressure_on_parametric_levels
    ref = par.height_on_parametric_levels if f.height_based else par.pressure_on_parametric_levels

    if name in MIDPOINT_RAISE:
        with pytest.raises(ValueError, match=MIDPOINT_RAISE[name]):
            func(f.t, output="half", half_levels="midpoint")
        return

    # the wrapper computes what the array backend makes of the same full-level terms
    res = func(f.t, output="half", half_levels="midpoint")
    check(
        res,
        ref(f.carrier(obj=f.t), output="half", half_levels="midpoint", vertical_dim=0),
        res.dims[0],
        res.dims[1:],
    )
    assert res.dims[0] == f.interfaces and res.sizes[f.interfaces] == f.nlev + 1

    want = func(f.ds, output="half")
    if name in MIDPOINT_OK:
        # the full levels of the file are the midpoints of its interfaces
        check(res, want.values, want.dims[0], want.dims[1:])
    else:
        # they are not: the reconstruction gives the interfaces of the hybrid definition, not
        # the ones the file declares
        assert not np.allclose(res.values, want.values)
        # the interfaces it gives are the ones whose midpoint the full levels are
        mid = 0.5 * (res.values[:-1] + res.values[1:])
        np.testing.assert_allclose(mid, func(f.t, output="full").values, rtol=1e-11, atol=1e-6)


@pytest.mark.parametrize("name", AP_FILES)
def test_half_levels_midpoint_of_an_ap_coordinate(name):
    """The interfaces built with ``half_levels="midpoint"`` have the full levels as midpoints."""
    f = File(name)
    vxr = _vxr()
    half = vxr.pressure_on_parametric_levels(f.t, output="half", half_levels="midpoint")
    mid = 0.5 * (half.values[:-1] + half.values[1:])
    full = vxr.pressure_on_parametric_levels(f.t, output="full")
    np.testing.assert_allclose(mid, full.values, rtol=1e-11, atol=1e-6)


@pytest.mark.parametrize("name", ["parametric_sigma", "parametric_hybrid_height"])
def test_coordinate_carrier(name):
    """The coordinate comes from the data, or from the xarray object given as ``terms``."""
    f = File(name)
    vxr = _vxr()
    func = vxr.height_on_parametric_levels if f.height_based else vxr.pressure_on_parametric_levels
    carrier = _cf().decode(f.ds)

    want = func(f.ds, output="full")
    # the field is the carrier: the same coordinate read from a DataArray
    check(func(f.t, output="full"), want.values, f.levels, want.dims[1:])
    # a carrier given as terms replaces the one of the data, and brings the half levels with it
    check(func(f.t, output="full", terms=carrier), want.values, f.levels, want.dims[1:])
    check(func(f.t, output="half", terms=carrier), func(f.ds, output="half").values, f.interfaces, want.dims[1:])
    # a field function, with the Dataset as the carrier of the coordinate of the field
    if f.height_based:
        interpolated = vxr.interpolate_parametric_to_height_levels(f.t, [500.0], terms=f.ds)
        same = vxr.interpolate_parametric_to_height_levels(f.t, [500.0])
    else:
        interpolated = vxr.interpolate_parametric_to_pressure_levels(f.t, [7.0e4], terms=f.ds)
        same = vxr.interpolate_parametric_to_pressure_levels(f.t, [7.0e4])
    check(interpolated, same.values, f.levels, f.horizontal(f.t))


@pytest.mark.parametrize("name", ["parametric_sigma", "parametric_sleve"])
def test_terms_override(name):
    """A mapping given as ``terms`` overrides the terms it names, term by term."""
    f = File(name)
    vxr = _vxr()
    par = _par()
    height_based = f.height_based
    func = vxr.height_on_parametric_levels if height_based else vxr.pressure_on_parametric_levels
    ref = par.height_on_parametric_levels if height_based else par.pressure_on_parametric_levels
    term, value = ("a", f.carrier().full["a"] * 2) if height_based else ("ps", f.surface(9.0e4))

    base = func(f.ds, output="full")
    res = func(f.ds, output="full", terms={term: value})
    check(res, ref(f.carrier(**{term: value}), output="full", vertical_dim=0), f.levels, f.surface_dims)
    assert not np.allclose(res.values, base.values)

    # an unknown term is refused, and so is a half term which is not a level-dependent one
    with pytest.raises(ValueError, match="Unknown CF formula term"):
        func(f.ds, output="full", terms={"qq": 1.0})
    with pytest.raises(ValueError, match="Unknown CF formula term"):
        func(f.ds, output="full", half_terms={"qq": np.arange(f.nlev + 1)})
    with pytest.raises(ValueError, match="not a level-dependent term"):
        func(f.ds, output="full", half_terms={"zsurf1" if height_based else "ps": np.arange(f.nlev + 1.0)})

    # a term given as a DataArray which declares a unit: the unit is used, and converted
    if not height_based:
        xr = _xr()
        hpa = xr.DataArray(np.asarray(f.ds.ps) / 100, dims=f.ds.ps.dims, attrs=dict(units="hPa"))
        check(func(f.ds, output="full", terms={"ps": hpa}), base.values, f.levels, base.dims[1:])
        assert func(f.ds, output="full", terms={"ps": hpa * 0 + 1000}).dims == base.dims


# ---------------------------------------------------------------------------------------
# Errors
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", HEIGHT_FILES)
def test_pressure_on_height_based_raises(name):
    """The functions which need a pressure refuse a height-based coordinate."""
    f = File(name)
    vxr = _vxr()
    with pytest.raises(ValueError, match="height-based coordinate"):
        vxr.pressure_on_parametric_levels(f.ds)
    with pytest.raises(ValueError, match="height-based"):
        vxr.relative_geopotential_thickness_on_parametric_levels(f.t, f.field(1e-3), terms=f.ds)
    with pytest.raises(ValueError, match="height-based"):
        vxr.geopotential_on_parametric_levels(f.t, f.field(1e-3), 0.0, terms=f.ds)
    with pytest.raises(ValueError, match="height-based"):
        vxr.interpolate_parametric_to_pressure_levels(f.t, [7.0e4], terms=f.ds)


@pytest.mark.parametrize("name", ["parametric_sigma", "parametric_hybrid_a_p0"])
def test_height_half_levels_on_pressure_based_raises(name):
    """The height at the level interfaces is not defined for a pressure-based coordinate."""
    f = File(name)
    with pytest.raises(ValueError, match="Heights at half levels are not available"):
        _vxr().height_on_parametric_levels(f.ds, output="half", t=f.t, q=f.field(1e-3), zs=0.0)


def test_profile_of_a_coordinate_without_surface_term():
    """The ln-pressure coordinate has no surface term: its levels are a 1D profile."""
    f = File("parametric_ln_pressure")
    vxr = _vxr()
    full, half = vxr.pressure_on_parametric_levels(f.ds, output=["full", "half"])
    assert full.dims == (f.levels,)
    assert half.dims == (f.interfaces,)
    # its pressure does not depend on the surface: the profile is the same for any ps
    assert np.allclose(full.values, vxr.pressure_on_parametric_levels(f.ds, terms={}).values)
    # the hydrostatic height of such a coordinate cannot be computed: it has no surface pressure
    with pytest.raises(ValueError, match="'ps' is required"):
        vxr.height_on_parametric_levels(f.ds, output="full", t=f.t, q=f.field(1e-3), zs=0.0)
    # the thickness only integrates the pressure profile, which the coordinate gives on its own:
    # with no surface term it is the same at every point
    thick = vxr.relative_geopotential_thickness_on_parametric_levels(f.t, f.field(1e-3), terms=f.ds)
    column = thick.isel({d: 0 for d in thick.dims if d != f.vertical_dim})
    np.testing.assert_allclose((thick - column).values, 0, atol=1e-9)


@pytest.mark.parametrize("name", ["parametric_sigma", "parametric_hybrid_height"])
def test_no_coordinate_raises(name):
    """Data which carries no parametric vertical coordinate says so."""
    f = File(name)
    vxr, par = _vxr(), _par()
    func = vxr.height_on_parametric_levels if f.height_based else vxr.pressure_on_parametric_levels
    ds = f.ds.drop_vars(f.coord)

    with pytest.raises(ValueError, match="does not carry a CF parametric vertical coordinate"):
        func(ds)
    with pytest.raises(ValueError, match="does not carry a CF parametric vertical coordinate"):
        vxr.interpolate_parametric_to_pressure_levels(ds[f.t.name], [7.0e4])
    # the terms given explicitly make it work again: a ParametricCoordinate carries no dimension
    # name, so the vertical dimension has to be given with it
    with pytest.raises(ValueError, match='"vertical_dim" must be given'):
        func(ds, terms=f.carrier())
    # a carrier of xarray objects brings the dimensions of its terms with it: the file's answer,
    # even when a term is transposed with respect to the data
    check(func(ds, terms=f.ds, vertical_dim=f.vertical_dim), func(f.ds), f.levels, f.surface_dims)
    # a bare ParametricCoordinate only has plain arrays: their dimensions are the trailing ones
    # of the data, which is how the array backend broadcasts them too. The two agree, and the
    # answer is the one of the file only where the surface terms are aligned with the field: the
    # orography of the UM file is (longitude, latitude) while its field is the other way round.
    ref = par.height_on_parametric_levels if f.height_based else par.pressure_on_parametric_levels
    check(
        func(ds, terms=f.carrier(), vertical_dim=f.vertical_dim),
        ref(f.carrier(align=True), output="full", vertical_dim=0),
        f.levels,
        f.surface_dims,
    )


def test_standard_name_argument():
    """The standard_name selects the coordinate it names, and refuses another one."""
    f = File("parametric_sigma")
    vxr = _vxr()
    check(
        vxr.pressure_on_parametric_levels(f.ds, standard_name=SN_SIGMA),
        vxr.pressure_on_parametric_levels(f.ds).values,
        f.levels,
        f.surface_dims,
    )
    with pytest.raises(ValueError, match="does not carry a CF parametric vertical coordinate"):
        vxr.pressure_on_parametric_levels(f.ds, standard_name=SN_HH)


def test_vertical_dim_of_the_field():
    """The vertical dimension of the data is the one of its coordinate, whatever its name."""
    f = File("parametric_sigma")
    vxr = _vxr()
    t = f.t.rename({f.vertical_dim: "height"})

    res = vxr.interpolate_parametric_to_pressure_levels(t, [7.0e4])
    assert res.dims == t.dims
    check(res, vxr.interpolate_parametric_to_pressure_levels(f.t, [7.0e4]).values, "height", f.horizontal(f.t))

    with pytest.raises(ValueError, match="Vertical dimension"):
        vxr.interpolate_parametric_to_pressure_levels(f.t, [7.0e4], vertical_dim="height")
    # a level function has no field to follow: vertical_dim only names the dimension it returns
    named = vxr.pressure_on_parametric_levels(t, vertical_dim="level")
    assert named.dims[0] == "level"
    np.testing.assert_allclose(named.coords["level"].values, t.coords["height"].values)
    check(named, vxr.pressure_on_parametric_levels(f.t).values, "level", f.surface_dims)


def test_bad_arguments():
    f = File("parametric_sigma")
    vxr = _vxr()
    with pytest.raises(ValueError, match="Unknown output type"):
        vxr.pressure_on_parametric_levels(f.ds, output="levels")
    with pytest.raises(ValueError, match="alpha_top"):
        vxr.pressure_on_parametric_levels(f.ds, alpha_top="ecmwf")
    with pytest.raises(ValueError, match="half_levels"):
        vxr.pressure_on_parametric_levels(f.ds, output="half", half_levels="midpoints")
    with pytest.raises(TypeError, match="level_order"):
        vxr.pressure_on_parametric_levels(f.ds, level_order="up")
    with pytest.raises(TypeError, match="must be a mapping"):
        vxr.pressure_on_parametric_levels(f.ds, terms=42)
    with pytest.raises(TypeError, match="half_terms"):
        vxr.pressure_on_parametric_levels(f.ds, half_terms=42)
    with pytest.raises(ValueError, match="h_type"):
        vxr.height_on_parametric_levels(f.ds, output="full", t=f.t, q=f.field(1e-3), zs=0.0, h_type="geostrophic")
    with pytest.raises(ValueError, match='"zs" must be provided'):
        vxr.height_on_parametric_levels(f.ds, output="full", t=f.t, q=f.field(1e-3))
    with pytest.raises(TypeError, match="must be an xarray.DataArray"):
        vxr.height_on_parametric_levels(f.ds, output="full", t=f.t.values, q=f.field(1e-3), zs=0.0)
    with pytest.raises(ValueError, match="aux_bottom"):
        vxr.interpolate_parametric_to_pressure_levels(f.t, [7.0e4], aux_bottom_data=f.field(1.0))


def test_too_many_levels():
    """The data cannot have more levels than the coordinate defines."""
    f = File("parametric_sigma")
    vxr = _vxr()
    t = _xr().DataArray(
        np.tile(f.t.values, (2, 1, 1)), dims=f.t.dims, coords={f.vertical_dim: np.arange(2 * f.nlev) + 1}
    )
    with pytest.raises(ValueError, match="levels"):
        vxr.interpolate_parametric_to_pressure_levels(t, [7.0e4], terms=f.ds)


# ---------------------------------------------------------------------------------------
# The orography of the UM file, and laziness
# ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["parametric_hybrid_height", "parametric_hybrid_height_lenient"])
def test_transposed_orography(name):
    """The orography of the UM file is transposed with respect to the data: it is read by name."""
    f = File(name)
    vxr = _vxr()
    orog = f.ds["surface_altitude"]
    assert orog.dims == ("grid_longitude", "grid_latitude")
    assert f.t.dims == ("time", f.vertical_dim, "grid_latitude", "grid_longitude")
    assert not np.allclose(orog.values, orog.values.T), "the orography of the test data must not be symmetric"

    sea = vxr.height_on_parametric_levels(f.ds, output="full", h_reference="sea")
    ground = vxr.height_on_parametric_levels(f.ds, output="full", h_reference="ground")
    # the height above sea level is the one above ground plus the orography, at every point
    bottom = {f.vertical_dim: -1}
    diff = (sea - ground).isel(bottom).transpose(*orog.dims)
    np.testing.assert_allclose(diff.values, orog.values, rtol=1e-10)

    # the values are the ones of the array backend, with the orography aligned on the data
    for reference, want in (("sea", sea), ("ground", ground)):
        ref = _par().height_on_parametric_levels(f.carrier(), output="full", h_reference=reference, vertical_dim=0)
        check(want, ref, f.levels, f.surface_dims)

    # the interfaces, and the interpolation of a field, which needs the orography as zs
    half = vxr.height_on_parametric_levels(f.ds, output="half", h_reference="sea")
    assert half.dims[0] == f.interfaces and half.sizes[f.interfaces] == f.nlev + 1
    check(
        half,
        _par().height_on_parametric_levels(f.carrier(), output="half", h_reference="sea", vertical_dim=0),
        f.interfaces,
        f.surface_dims,
    )
    # the field is interpolated to heights above the ground, which the orography moves around
    target = [50.0, 250.0]
    interp = vxr.interpolate_parametric_to_height_levels(f.t, target)
    ref = _par().interpolate_parametric_to_height_levels(
        values(f.t, f.vertical_dim), target, terms=f.carrier(align=True), vertical_dim=0
    )
    check(interp, ref, f.levels, f.horizontal(f.t))
    assert np.isfinite(interp.values).all()
    # the height of the field varies with the orography: it is not the same at every point
    assert np.nanstd(interp.isel({f.vertical_dim: 0}).values) > 0.0


@pytest.mark.parametrize("name", ["parametric_sigma", "parametric_hybrid_height"])
def test_dask(name):
    """Dask input stays lazy, and gives the same result as eager input."""
    dask_array = pytest.importorskip("dask.array")
    lazy = File(name, chunks={})
    vxr = _vxr()
    func = vxr.height_on_parametric_levels if lazy.height_based else vxr.pressure_on_parametric_levels

    eager = func(File(name).ds, output="full")
    res = func(lazy.ds, output="full")
    assert isinstance(res.data, dask_array.Array)
    check(res, eager.values, res.dims[0], eager.dims[1:])
    assert np.isnan(res.compute().values).sum() == np.isnan(eager.values).sum()

    eager_file = File(name)
    target = [500.0] if lazy.height_based else [7.0e4]
    if lazy.height_based:
        interp = vxr.interpolate_parametric_to_height_levels(lazy.t, target)
        want = vxr.interpolate_parametric_to_height_levels(eager_file.t, target)
    else:
        interp = vxr.interpolate_parametric_to_pressure_levels(lazy.t, target)
        want = vxr.interpolate_parametric_to_pressure_levels(eager_file.t, target)
    assert isinstance(interp.data, dask_array.Array)
    check(interp, want.values, lazy.levels, lazy.horizontal(lazy.t))
    assert interp.dims == lazy.t.dims


def test_dask_errors_eagerly():
    """The errors of the array backend are raised on lazy input, without computing it."""
    f = File("parametric_sigma", chunks={})
    vxr = _vxr()
    with pytest.raises(ValueError, match="Half-level terms are required"):
        vxr.pressure_on_parametric_levels(f.t, output="half")
    with pytest.raises(ValueError, match="Unknown CF formula term"):
        vxr.pressure_on_parametric_levels(f.t, terms={"qq": 1.0})
    with pytest.raises(ValueError, match="height-based coordinate"):
        vxr.pressure_on_parametric_levels(f.t, terms=_cf().decode(File("parametric_sleve").ds))


# ---------------------------------------------------------------------------------------
# The units of the overrides: the terms of the carrier are SI before they are merged
# ---------------------------------------------------------------------------------------


# An in-memory hybrid A/B coordinate which declares its pressure term "ap" in hPa at the full
# *and* at the half levels. None of the netCDF files gives a non-SI unit to a level-dependent
# term, and the bug this checks is precisely about a term whose values at one of the two level
# sets an override replaces: that override must not change how the other set is read.
AP_FULL_HPA = np.array([200.0, 700.0])  # ap at the full levels (hPa)
AP_HALF_HPA = np.array([0.0, 450.0, 900.0])  # ap at the level interfaces (hPa)
AP_B_FULL = np.array([0.3, 0.6])
AP_B_HALF = np.array([0.0, 0.5, 1.0])
AP_PS = np.array([[100000.0, 101000.0, 99000.0], [102000.0, 98000.0, 100500.0]])  # (latitude, longitude)


def ap_pressure(ap_pa, b):
    """The pressure p = ap + b * ps from an independent NumPy formula, vertical dimension first."""
    return np.asarray(ap_pa, dtype=float)[:, None, None] + np.asarray(b, dtype=float)[:, None, None] * AP_PS


def ap_hpa_dataset():
    """A two-level Dataset carrying the hybrid coordinate above, its ``ap`` in hPa."""
    xr = _xr()
    return xr.Dataset(
        {
            "t": (["level", "latitude", "longitude"], np.full((2, 2, 3), 250.0)),
            "ap": (["level"], AP_FULL_HPA.copy(), {"units": "hPa"}),
            "b": (["level"], AP_B_FULL.copy(), {"units": "1"}),
            "ap_bnds": (["level", "bounds"], [[0.0, 450.0], [450.0, 900.0]], {"units": "hPa"}),
            "b_bnds": (["level", "bounds"], [[0.0, 0.5], [0.5, 1.0]], {"units": "1"}),
            "ps": (["latitude", "longitude"], AP_PS.copy(), {"units": "Pa"}),
        },
        coords={
            "level": (
                ["level"],
                [1.0, 2.0],
                {
                    "standard_name": "atmosphere_hybrid_sigma_pressure_coordinate",
                    "formula_terms": "ap: ap b: b ps: ps",
                    "bounds": "level_bnds",
                },
            ),
            "level_bnds": (
                ["level", "bounds"],
                [[0.5, 1.5], [1.5, 2.5]],
                {"formula_terms": "ap: ap_bnds b: b_bnds ps: ps"},
            ),
            "bounds": ("bounds", [0, 1]),
            "latitude": ("latitude", [10.0, 20.0]),
            "longitude": ("longitude", [0.0, 1.0, 2.0]),
        },
    )


def test_si_half_terms_override_keeps_full_level_units():
    """An SI ``half_terms`` override must not change how the full-level terms are interpreted."""
    vxr = _vxr()
    ds = ap_hpa_dataset()
    ap_full_pa, ap_half_pa = AP_FULL_HPA * 100, AP_HALF_HPA * 100

    base = vxr.pressure_on_parametric_levels(ds, output="full")
    check(base, ap_pressure(ap_full_pa, AP_B_FULL), "level", ("latitude", "longitude"))

    # the same interfaces, given in SI at the half levels: the hPa of the full levels stands
    res = vxr.pressure_on_parametric_levels(ds, output="full", half_terms={"ap": ap_half_pa})
    check(res, ap_pressure(ap_full_pa, AP_B_FULL), "level", ("latitude", "longitude"))
    np.testing.assert_allclose(res.values, base.values)

    # the reviewer's numbers: with b = 0 the full levels are [20000, 70000] Pa, also with the
    # half-level override in SI
    bare = vxr.pressure_on_parametric_levels(ds, output="full", terms={"b": np.zeros(2)}, half_terms={"ap": ap_half_pa})
    np.testing.assert_allclose(bare.isel(latitude=0, longitude=0).values, [20000.0, 70000.0])

    # the half levels do take the override: the interfaces it gives are the ones in SI
    half = vxr.pressure_on_parametric_levels(ds, output="half", half_terms={"ap": ap_half_pa})
    check(half, ap_pressure(ap_half_pa, AP_B_HALF), "level_half", ("latitude", "longitude"))


def test_si_terms_override_keeps_half_level_units():
    """An SI full-level override must not change how the half-level terms are interpreted."""
    vxr = _vxr()
    ds = ap_hpa_dataset()
    ap_full_pa = np.array([20000.0, 70000.0])  # the value of the file, given in SI

    full, half = vxr.pressure_on_parametric_levels(ds, output=["full", "half"], terms={"ap": ap_full_pa})
    check(full, ap_pressure(ap_full_pa, AP_B_FULL), "level", ("latitude", "longitude"))
    # the untouched interfaces still carry the hPa the file declares for them
    check(half, ap_pressure(AP_HALF_HPA * 100, AP_B_HALF), "level_half", ("latitude", "longitude"))


def test_terms_override_with_declared_unit_is_converted():
    """A DataArray override which declares a unit is converted from that unit, not the file's."""
    xr, vxr = _xr(), _vxr()
    ds = ap_hpa_dataset()
    base_full, base_half = vxr.pressure_on_parametric_levels(ds, output=["full", "half"])

    # the interfaces given back as a DataArray in hPa: the coordinate of the file itself, and
    # a unit which compounds with the one of the file (x100 twice) would give another answer
    hpa = xr.DataArray(AP_HALF_HPA.copy(), dims=["level_half"], attrs={"units": "hPa"})
    res = vxr.pressure_on_parametric_levels(ds, output=["full", "half"], half_terms={"ap": hpa})
    check(res[0], base_full.values, "level", ("latitude", "longitude"))
    check(res[1], base_half.values, "level_half", ("latitude", "longitude"))

    # the full levels as a DataArray in kPa: converted from its own unit, and the half levels
    # of the file keep the hPa which they declare
    kpa = xr.DataArray(AP_FULL_HPA / 10, dims=["level"], attrs={"units": "kPa"})
    full, half = vxr.pressure_on_parametric_levels(ds, output=["full", "half"], terms={"ap": kpa})
    check(full, ap_pressure(AP_FULL_HPA * 100, AP_B_FULL), "level", ("latitude", "longitude"))
    check(half, base_half.values, "level_half", ("latitude", "longitude"))

    # a scalar term with a unit: the ``ptop`` of the sigma file given back in hPa is the file
    f = File("parametric_sigma")
    base = vxr.pressure_on_parametric_levels(f.ds, output="full")
    ptop = xr.DataArray(float(np.asarray(f.ds.ptop)), attrs={"units": "hPa"})
    res = vxr.pressure_on_parametric_levels(f.ds, output="full", terms={"ptop": ptop})
    check(res, base.values, f.levels, f.surface_dims)
