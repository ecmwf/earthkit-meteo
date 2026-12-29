# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

"""Tests for the array level thermo functions."""

import os

import numpy as np
import pytest
from earthkit.utils.array.testing import NAMESPACE_DEVICES

import earthkit.meteo.thermo.array  # noqa: F401 (makes thermo.array available)
from earthkit.meteo import constants, thermo
from earthkit.meteo.utils import convert

np.set_printoptions(formatter={"float_kind": "{:.10f}".format})


def data_file(name):
    return os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(__file__))), "data", name)


def read_data_file(path):
    import numpy as np

    d = np.genfromtxt(
        data_file(path),
        delimiter=",",
        names=True,
    )
    return d


def save_test_reference(file_name, data):
    """Helper function to save test reference data into csv."""
    np.savetxt(
        data_file(file_name),
        np.column_stack(tuple(data.values())),
        delimiter=",",
        header=",".join(list(data.keys())),
    )


class ThermoInputData:
    """Helper class to load thermo input data."""

    def __init__(self, xp, device, file_name="t_hum_p_data.csv"):
        self.file_name = file_name

        d = read_data_file(self.file_name)

        self.t = xp.asarray(d["t"], device=device)
        self.td = xp.asarray(d["td"], device=device)
        self.r = xp.asarray(d["r"], device=device)
        self.q = xp.asarray(d["q"], device=device)
        self.p = xp.asarray(d["p"], device=device)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize("t, v_ref", [([-10, 23.6], [263.15, 296.75])])
def test_convert_celsius_to_kelvin(xp, device, t, v_ref):
    t, v_ref = xp.asarray(t, device=device), xp.asarray(v_ref, device=device)
    tk = convert.celsius_to_kelvin(t)
    assert xp.allclose(tk, v_ref)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize("t, v_ref", [([263.15, 296.75], [-10, 23.6])])
def test_convert_kelvin_to_celsius(xp, device, t, v_ref):
    t, v_ref = xp.asarray(t, device=device), xp.asarray(v_ref, device=device)
    tc = convert.kelvin_to_celsius(t)
    assert xp.allclose(tc, v_ref)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize("q, v_ref", [([0.008, 0.018], [0.0080645161, 0.0183299389])])
def test_mixing_ratio_from_specific_humidity(xp, device, q, v_ref):
    q, v_ref = xp.asarray(q, device=device), xp.asarray(v_ref, device=device)
    mr = thermo.array.mixing_ratio_from_specific_humidity(q)
    assert xp.allclose(mr, v_ref, equal_nan=True, rtol=1e-07)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize("mr, v_ref", [([0.0080645161, 0.0183299389], [0.008, 0.018])])
def test_specific_humidity_from_mixing_ratio(xp, device, mr, v_ref):
    mr, v_ref = xp.asarray(mr, device=device), xp.asarray(v_ref, device=device)
    q = thermo.array.specific_humidity_from_mixing_ratio(mr)
    assert xp.allclose(q, v_ref, equal_nan=True, rtol=1e-07)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize("q, p, v_ref", [([0.008, 0.018], [700, 1000], [895.992614, 2862.662152])])
def test_vapour_pressure_from_specific_humidity(xp, device, q, p, v_ref):
    q = xp.asarray(q, device=device)
    p = xp.asarray(p, device=device)
    v_ref = xp.asarray(v_ref, device=device)
    p = p * 100
    vp = thermo.array.vapour_pressure_from_specific_humidity(q, p)
    assert xp.allclose(vp, v_ref, equal_nan=True)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize(
    "mr, p, v_ref",
    [([0.0080645161, 0.0183299389], [700, 1000], [895.992614, 2862.662152])],
)
def test_vapour_pressure_from_mixing_ratio(xp, device, mr, p, v_ref):
    mr = xp.asarray(mr, device=device)
    p = xp.asarray(p, device=device)
    v_ref = xp.asarray(v_ref, device=device)
    p = p * 100
    vp = thermo.array.vapour_pressure_from_mixing_ratio(mr, p)
    assert xp.allclose(vp, v_ref, equal_nan=True)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize(
    "vp, p, v_ref",
    [
        ([895.992614, 2862.662152, 10000], [700, 1000, 50], [0.008, 0.018, np.nan]),
        ([895.992614, 2862.662152, 100000], 700, [0.008, 0.0258354146, np.nan]),
        (895.992614, 700, 0.008),
        (100000, 700, np.nan),
    ],
)
def test_specific_humidity_from_vapour_pressure(xp, device, vp, p, v_ref):
    vp = xp.asarray(vp, device=device)
    p = xp.asarray(p, device=device)
    v_ref = xp.asarray(v_ref, device=device)
    p = p * 100
    q = thermo.array.specific_humidity_from_vapour_pressure(vp, p)

    assert xp.allclose(q, v_ref, equal_nan=True)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize(
    "vp, p, v_ref",
    [
        (
            [895.992614, 2862.662152, 10000],
            [700, 1000, 50],
            [0.0080645161, 0.0183299389, np.nan],
        ),
        ([895.992614, 2862.662152, 100000], 700, [0.0080645161, 0.0265205849, np.nan]),
        (895.992614, 700, 0.0080645161),
        (100000.0, 700.0, np.nan),
    ],
)
def test_mixing_ratio_from_vapour_pressure(xp, device, vp, p, v_ref):
    vp = xp.asarray(vp, device=device)
    p = xp.asarray(p, device=device)
    v_ref = xp.asarray(v_ref, device=device)
    p = p * 100
    mr = thermo.array.mixing_ratio_from_vapour_pressure(vp, p)

    assert xp.allclose(mr, v_ref, equal_nan=True)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize("phase", ["mixed", "water", "ice"])
def test_saturation_vapour_pressure_1(xp, device, phase):
    ref_file = "sat_vp.csv"
    # phases = ["mixed", "water", "ice"]

    # o = {"t": thermo.array._celsius_to_kelvin(np.linspace(-40.0, 56.0, 49))}
    # for phase in ["mixed", "water", "ice"]:
    #     o[phase] = thermo.array.saturation_vapour_pressure(o["t"], phase=phase)
    # save_test_reference(ref_file, o)

    d = read_data_file(ref_file)

    t = xp.asarray(d["t"], device=device)
    v_ref = xp.asarray(d[phase], device=device)

    svp = thermo.array.saturation_vapour_pressure(t, phase=phase)
    assert xp.allclose(svp, v_ref)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize(
    "t,v_ref,phase",
    [
        (267.16, 3.807622914202970037e02, "mixed"),
        (267.16, 3.909282234208898785e02, "water"),
        (267.16, 3.685208149695831139e02, "ice"),
    ],
)
def test_saturation_vapour_pressure_2(xp, device, t, v_ref, phase):
    t = xp.asarray(t, device=device)
    v_ref = xp.asarray(v_ref, device=device)

    svp = thermo.array.saturation_vapour_pressure(t, phase=phase)
    assert xp.allclose(svp, v_ref)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize("phase", ["mixed", "water", "ice"])
def test_saturation_vapour_pressure_huang_1(xp, device, phase):
    ref_file = "sat_vp_huang.csv"

    # o = {"t": read_data_file("sat_vp.csv")["t"]}
    # for phase in ["mixed", "water", "ice"]:
    #     o[phase] = thermo.array.saturation_vapour_pressure(o["t"], phase=phase, method="huang")
    # save_test_reference(ref_file, o)

    d = read_data_file(ref_file)

    t = xp.asarray(d["t"], device=device)
    v_ref = xp.asarray(d[phase], device=device)

    svp = thermo.array.saturation_vapour_pressure(t, phase=phase, method="huang")
    assert xp.allclose(svp, v_ref)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize(
    "t,v_ref,phase",
    [
        # reference values: Tables 1 and 2 of Huang (2018), given with 5-6 significant digits
        (273.16, 611.689, "water"),
        (293.15, 2339.32, "water"),
        (313.15, 7384.93, "water"),
        (333.15, 19946.1, "water"),
        (353.15, 47415.0, "water"),
        (373.15, 101417.0, "water"),
        (173.15, 0.0014050, "ice"),
        (193.15, 0.05477, "ice"),
        (213.15, 1.0814, "ice"),
        (233.15, 12.841, "ice"),
        (253.15, 103.23, "ice"),
        (273.15, 611.29, "ice"),
    ],
)
def test_saturation_vapour_pressure_huang_2(xp, device, t, v_ref, phase):
    t = xp.asarray(t, device=device)
    v_ref = xp.asarray(v_ref, device=device)

    svp = thermo.array.saturation_vapour_pressure(t, phase=phase, method="huang")
    assert xp.allclose(svp, v_ref, rtol=1e-4, atol=0)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
def test_saturation_vapour_pressure_invalid_method(xp, device):
    t = xp.asarray([280.0], device=device)

    with pytest.raises(ValueError):
        thermo.array.saturation_vapour_pressure(t, method="unknown")

    with pytest.raises(ValueError):
        thermo.array.saturation_vapour_pressure_slope(t, method="unknown")


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize("t_b, phase", [(250.16, "ice"), (273.16, "water")])
def test_saturation_vapour_pressure_huang_mixed_continuity(xp, device, t_b, phase):
    # the Huang water and ice formulas differ by ~0.1 Pa at 273.16 K, but the "mixed"
    # phase is still continuous at both ends of the interpolation range
    t = xp.asarray(np.array([t_b - 1e-6, t_b, t_b + 1e-6]), device=device)
    t_ref = xp.asarray(np.array([t_b]), device=device)

    svp = thermo.array.saturation_vapour_pressure(t, phase="mixed", method="huang")
    v_ref = thermo.array.saturation_vapour_pressure(t_ref, phase=phase, method="huang")
    assert xp.allclose(svp, v_ref, rtol=1e-6)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize("phase", ["mixed", "water", "ice"])
def test_saturation_mixing_ratio(phase, xp, device):
    ref_file = "sat_mr.csv"

    # t = thermo.array._celsius_to_kelvin(np.linspace(-40.0, 56.0, 25))
    # p = [1000, 950, 850, 700]
    # t_num = len(t)
    # t = np.repeat(t, repeats=len(p))
    # p = np.array(p * t_num) * 100.0
    # o = {"t": t, "p": p}
    # for phase in ["mixed", "water", "ice"]:
    #     o[phase] = thermo.array.saturation_mixing_ratio(t, p, phase=phase)
    # save_test_reference(ref_file, o)

    d = read_data_file(ref_file)
    t = xp.asarray(d["t"], device=device)
    p = xp.asarray(d["p"], device=device)
    v_ref = xp.asarray(d[phase], device=device)

    mr = thermo.array.saturation_mixing_ratio(t, p, phase=phase)
    assert xp.allclose(mr, v_ref)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize("phase", ["mixed", "water", "ice"])
def test_saturation_specific_humidity(phase, xp, device):
    ref_file = "sat_q.csv"

    # t = thermo.array._celsius_to_kelvin(np.linspace(-40.0, 56.0, 25))
    # p = [1000, 950, 850, 700]
    # t_num = len(t)
    # t = np.repeat(t, repeats=len(p))
    # p = np.array(p * t_num) * 100.0
    # o = {"t": t, "p": p}
    # for phase in ["mixed", "water", "ice"]:
    #     o[phase] = thermo.array.saturation_specific_humidity(t, p, phase=phase)
    # save_test_reference(ref_file, o)

    d = read_data_file(ref_file)
    t = xp.asarray(d["t"], device=device)
    p = xp.asarray(d["p"], device=device)
    v_ref = xp.asarray(d[phase], device=device)

    q = thermo.array.saturation_specific_humidity(t, p, phase=phase)
    assert xp.allclose(q, v_ref)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize("phase", ["mixed", "water", "ice"])
def test_saturation_vapour_pressure_slope(phase, xp, device):
    ref_file = "sat_vp_slope.csv"

    # o = {"t": thermo.array._celsius_to_kelvin(np.linspace(-40.0, 56.0, 49))}
    # for phase in ["mixed", "water", "ice"]:
    #     o[phase] = thermo.array.saturation_vapour_pressure_slope(o["t"], phase=phase)
    # save_test_reference(ref_file, o)

    d = read_data_file(ref_file)
    t = xp.asarray(d["t"], device=device)
    v_ref = xp.asarray(d[phase], device=device)

    svp = thermo.array.saturation_vapour_pressure_slope(t, phase=phase)
    assert xp.allclose(svp, v_ref)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize("phase", ["mixed", "water", "ice"])
def test_saturation_vapour_pressure_slope_huang(phase, xp, device):
    # the reference is a centred finite difference of the saturation vapour pressure. 273.16 K
    # is avoided since the Huang water and ice formulas differ by ~0.1 Pa there, so the slope of
    # the "mixed" phase is not continuous at this temperature (it is at 250.16 K).
    t = xp.asarray(np.array([233.0, 245.0, 250.16, 255.0, 265.0, 280.0, 300.0, 320.0]), device=device)
    h = 1e-4

    es_plus = thermo.array.saturation_vapour_pressure(t + h, phase=phase, method="huang")
    es_minus = thermo.array.saturation_vapour_pressure(t - h, phase=phase, method="huang")
    v_ref = (es_plus - es_minus) / (2 * h)

    svp = thermo.array.saturation_vapour_pressure_slope(t, phase=phase, method="huang")
    assert xp.allclose(svp, v_ref, rtol=1e-6)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize("phase", ["mixed", "water", "ice"])
def test_saturation_mixing_ratio_slope_1(phase, xp, device):
    ref_file = "sat_mr_slope.csv"

    # t = thermo.array._celsius_to_kelvin(np.linspace(-40.0, 56.0, 25))
    # p = [1000, 950, 850, 700]
    # t_num = len(t)
    # t = np.repeat(t, repeats=len(p))
    # p = np.array(p * t_num) * 100.0
    # o = {"t": t, "p": p}
    # for phase in ["mixed", "water", "ice"]:
    #     o[phase] = thermo.array.saturation_mixing_ratio_slope(t, p, phase=phase)
    # save_test_reference(ref_file, o)

    d = read_data_file(ref_file)
    t = xp.asarray(d["t"], device=device)
    p = xp.asarray(d["p"], device=device)
    v_ref = xp.asarray(d[phase], device=device)

    svp = thermo.array.saturation_mixing_ratio_slope(t, p, phase=phase)
    assert xp.allclose(svp, v_ref)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize(
    "t,p,v_ref",
    [
        (283.0, 1e5, 0.0005189819),
        (600.0, 1e5, np.nan),
        ([200 + 273.16], [100000.0], [np.nan]),
    ],
)
def test_saturation_mixing_ratio_slope_numbers(t, p, v_ref, xp, device):
    t = xp.asarray(t, device=device)
    p = xp.asarray(p, device=device)
    v_ref = xp.asarray(v_ref, device=device)
    svp = thermo.array.saturation_mixing_ratio_slope(t, p, phase="mixed")
    assert xp.allclose(svp, v_ref, equal_nan=True)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize("phase", ["mixed", "water", "ice"])
def test_saturation_specific_humidity_slope_1(phase, xp, device):
    ref_file = "sat_q_slope.csv"
    # phases = ["mixed", "water", "ice"]

    # t = thermo.array._celsius_to_kelvin(np.linspace(-40.0, 56.0, 25))
    # p = [1000, 950, 850, 700]
    # t_num = len(t)
    # t = np.repeat(t, repeats=len(p))
    # p = np.array(p * t_num) * 100.0
    # o = {"t": t, "p": p}
    # for phase in ["mixed", "water", "ice"]:
    #     o[phase] = thermo.array.saturation_specific_humidity_slope(t, p, phase=phase)
    # save_test_reference(ref_file, o)

    d = read_data_file(ref_file)
    t = xp.asarray(d["t"], device=device)
    p = xp.asarray(d["p"], device=device)
    v_ref = xp.asarray(d[phase], device=device)

    svp = thermo.array.saturation_specific_humidity_slope(t, p, phase=phase)
    assert xp.allclose(svp, v_ref)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize(
    "t,p,v_ref",
    [
        (283.0, 1e5, 0.0005111349),
        (600.0, 1e5, np.nan),
        ([200 + 273.16], [100000.0], [np.nan]),
    ],
)
def test_saturation_specific_humidity_slope_number(t, p, v_ref, xp, device):
    t = xp.asarray(t, device=device)
    p = xp.asarray(p, device=device)
    v_ref = xp.asarray(v_ref, device=device)
    svp = thermo.array.saturation_specific_humidity_slope(t, p, phase="mixed")
    assert xp.allclose(svp, v_ref, equal_nan=True)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize("phase", ["mixed", "water", "ice"])
def test_saturation_mixing_ratio_huang(phase, xp, device):
    d = read_data_file("sat_mr.csv")
    t = xp.asarray(d["t"], device=device)
    p = xp.asarray(d["p"], device=device)

    es = thermo.array.saturation_vapour_pressure(t, phase=phase, method="huang")
    es_slope = thermo.array.saturation_vapour_pressure_slope(t, phase=phase, method="huang")

    mr = thermo.array.saturation_mixing_ratio(t, p, phase=phase, method="huang")
    v_ref = thermo.array.mixing_ratio_from_vapour_pressure(es, p)
    assert xp.allclose(mr, v_ref, equal_nan=True)

    mr_slope = thermo.array.saturation_mixing_ratio_slope(t, p, phase=phase, method="huang")
    v_ref = thermo.array.saturation_mixing_ratio_slope(t, p, es=es, es_slope=es_slope)
    assert xp.allclose(mr_slope, v_ref, equal_nan=True)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize("phase", ["mixed", "water", "ice"])
def test_saturation_specific_humidity_huang(phase, xp, device):
    d = read_data_file("sat_q.csv")
    t = xp.asarray(d["t"], device=device)
    p = xp.asarray(d["p"], device=device)

    es = thermo.array.saturation_vapour_pressure(t, phase=phase, method="huang")
    es_slope = thermo.array.saturation_vapour_pressure_slope(t, phase=phase, method="huang")

    q = thermo.array.saturation_specific_humidity(t, p, phase=phase, method="huang")
    v_ref = thermo.array.specific_humidity_from_vapour_pressure(es, p)
    assert xp.allclose(q, v_ref, equal_nan=True)

    q_slope = thermo.array.saturation_specific_humidity_slope(t, p, phase=phase, method="huang")
    v_ref = thermo.array.saturation_specific_humidity_slope(t, p, es=es, es_slope=es_slope)
    assert xp.allclose(q_slope, v_ref, equal_nan=True)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
def test_temperature_from_saturation_vapour_pressure_1(xp, device):
    ref_file = "sat_vp.csv"
    d = read_data_file(ref_file)

    svp = xp.asarray(d["water"], device=device)
    v_ref = xp.asarray(d["t"], device=device)

    t = thermo.array.temperature_from_saturation_vapour_pressure(svp)
    assert xp.allclose(t, v_ref, equal_nan=True)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize(
    "es,v_ref",
    [
        (4.2, 219.7796336743947),
        (0, np.nan),
    ],
)
def test_temperature_from_saturation_vapour_pressure_numbers(es, v_ref, xp, device):
    es = xp.asarray(es, device=device)
    v_ref = xp.asarray(v_ref, device=device)
    t = thermo.array.temperature_from_saturation_vapour_pressure(es)
    assert xp.allclose(t, v_ref, equal_nan=True)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize(
    "t,td,v_ref",
    [
        (
            [20.0, 20, 0, 35, 5, -15, 25],
            [20.0, 10, -10, 32, -15, -24, -3],
            [
                100.0000000000,
                52.5198104846,
                46.8684705534,
                84.5380816134,
                21.9216523446,
                46.1048851305,
                15.4756839898,
            ],  # reference was tested with an online relhum calculator at:
            # https://bmcnoldy.rsmas.miami.edu/Humidity.html
        ),
    ],
)
def test_relative_humidity_from_dewpoint(t, td, v_ref, xp, device):
    t = xp.asarray(t, device=device)
    td = xp.asarray(td, device=device)
    v_ref = xp.asarray(v_ref, device=device)
    t = convert.celsius_to_kelvin(t)
    td = convert.celsius_to_kelvin(td)

    r = thermo.array.relative_humidity_from_dewpoint(t, td)
    assert xp.allclose(r, v_ref, rtol=1e-05)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize(
    "t,p,q,v_ref",
    [
        (
            [-29.2884, -14.4118, -5.9235, 9.72339, 18.4514],
            [300, 400, 500, 700, 850],
            [
                0.000845416891024797,
                0.00277950354211498,
                0.00464489207661245,
                0.0076785187585422,
                0.0114808182580539,
            ],
            [
                99.8080506652,
                100.3543440126,
                97.2415646352,
                71.4272979062,
                73.4602316794,
            ],
        ),
    ],
)
def test_relative_humidity_from_specific_humidity(t, p, q, v_ref, xp, device):
    t = xp.asarray(t, device=device)
    p = xp.asarray(p, device=device)
    q = xp.asarray(q, device=device)
    v_ref = xp.asarray(v_ref, device=device)
    t = convert.celsius_to_kelvin(t)
    p = p * 100.0

    r = thermo.array.relative_humidity_from_specific_humidity(t, q, p)
    assert xp.allclose(r, v_ref)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize(
    "td,p,v_ref",
    [
        (
            [21.78907, 19.90885, 16.50236, 7.104064, -0.3548709, -16.37916],
            [967.5085, 936.3775, 872.248, 756.1647, 649.157, 422.4207],
            [
                0.0169356947,
                0.0155742615,
                0.0134825872,
                0.0083352286,
                0.0057226735,
                0.0025129738,
            ],
        )
    ],
)
def test_specific_humidity_from_dewpoint(td, p, v_ref, xp, device):
    td = xp.asarray(td, device=device)
    p = xp.asarray(p, device=device)
    v_ref = xp.asarray(v_ref, device=device)
    td = convert.celsius_to_kelvin(td)
    p = p * 100.0

    q = thermo.array.specific_humidity_from_dewpoint(td, p)
    assert xp.allclose(q, v_ref, rtol=1e-05)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize(
    "t,p,r,v_ref",
    [
        (
            [-29.2884, -14.4118, -5.9235, 9.72339, 18.4514],
            [300, 400, 500, 700, 850],
            [
                99.70488530734642,
                100.25885732613531,
                97.15956159465799,
                71.37937968160273,
                73.41420898756694,
            ],
            [0.0008445426, 0.0027768544, 0.0046409640, 0.0076733435, 0.0114735754],
        )
    ],
)
def test_specific_humidity_from_relative_humidity(t, p, r, v_ref, xp, device):
    t = xp.asarray(t, device=device)
    p = xp.asarray(p, device=device)
    r = xp.asarray(r, device=device)
    v_ref = xp.asarray(v_ref, device=device)
    t = convert.celsius_to_kelvin(t)
    p = p * 100.0

    q = thermo.array.specific_humidity_from_relative_humidity(t, r, p)
    assert xp.allclose(q, v_ref)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize(
    "t,r,v_ref",
    [
        (
            [20.0, 20, 0, 35, 5, -15, 25, 25],
            [
                100.0000000000,
                52.5224541378,
                46.8714823296,
                84.5391163313,
                21.9244774232,
                46.1081101229,
                15.4779832381,
                0,
            ],
            [20.0, 10, -10, 32, -15, -24, -3, np.nan],
        ),
        (20.0, 52.5224541378, 10.0),
    ],
)
def test_dewpoint_from_relative_humidity(t, r, v_ref, xp, device):
    # reference was tested with an online relhum calculator at:
    # https://bmcnoldy.rsmas.miami.edu/Humidity.html

    t = xp.asarray(t, device=device)
    r = xp.asarray(r, device=device)
    v_ref = xp.asarray(v_ref, device=device)
    t = convert.celsius_to_kelvin(t)
    v_ref = convert.celsius_to_kelvin(v_ref)

    td = thermo.array.dewpoint_from_relative_humidity(t, r)
    assert xp.allclose(td, v_ref, equal_nan=True)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize(
    "q,p,v_ref",
    [
        (
            [
                0.0169461501,
                0.0155840075,
                0.0134912382,
                0.0083409720,
                0.0057268584,
                0.0025150791,
                0,
            ],
            [967.5085, 936.3775, 872.248, 756.1647, 649.157, 422.4207, 422.4207],
            [
                21.7990700406,
                19.9188500011,
                16.5123600124,
                7.1140640717,
                -0.3448708823,
                -16.3691599922,
                np.nan,
            ],
        ),
        (0.0169461501, 967.508, 21.7990615803605),
    ],
)
def test_dewpoint_from_specific_humidity(q, p, v_ref, xp, device):
    p = xp.asarray(p, device=device)
    q = xp.asarray(q, device=device)
    v_ref = xp.asarray(v_ref, device=device)
    p = p * 100.0
    v_ref = convert.celsius_to_kelvin(v_ref)

    td = thermo.array.dewpoint_from_specific_humidity(q, p)
    assert xp.allclose(td, v_ref, equal_nan=True)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
def test_dewpoint_from_mixing_ratio_roundtrip(xp, device):
    # dewpoint_from_mixing_ratio is the inverse of mixing_ratio_from_dewpoint
    for dtype, atol in ((xp.float64, 1e-6), (xp.float32, 1e-4)):
        td = xp.asarray([200.0, 233.15, 253.15, 273.15, 288.15, 303.15], dtype=dtype, device=device)
        p = xp.asarray([5000.0, 20000.0, 50000.0, 85000.0, 100000.0, 105000.0], dtype=dtype, device=device)
        w = thermo.array.mixing_ratio_from_dewpoint(td, p)
        td_back = thermo.array.dewpoint_from_mixing_ratio(w, p)
        assert xp.allclose(td_back, td, rtol=0, atol=atol)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize(
    "w, p, td_min, td_max",
    [
        # 10 g/kg at 1000 hPa corresponds to a dewpoint of about 14 C
        (0.01, 100000.0, 287.0, 287.5),
        # 1 g/kg at 500 hPa gives e = 80.3 Pa, which is the saturation vapour
        # pressure over water at about -25 C
        (0.001, 50000.0, 247.6, 248.6),
    ],
)
def test_dewpoint_from_mixing_ratio_values(w, p, td_min, td_max, xp, device):
    td = thermo.array.dewpoint_from_mixing_ratio(xp.asarray(w, device=device), xp.asarray(p, device=device))
    assert td_min < float(td) < td_max


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize(
    "t,q,v_ref",
    [([286.4, 293.4], [0.0196078431, 0.0291262136], [289.8130240470, 298.5937453245])],
)
def test_virtual_temperature(t, q, v_ref, xp, device):
    t = xp.asarray(t, device=device)
    q = xp.asarray(q, device=device)
    v_ref = xp.asarray(v_ref, device=device)
    tv = thermo.array.virtual_temperature(t, q)
    assert xp.allclose(tv, v_ref)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize(
    "t,q,p,v_ref",
    [
        (
            [286.4, 293.4],
            [0.0196078431, 0.0291262136],
            [100300.0, 95000.0],
            [289.5651110613, 303.0015650834],
        )
    ],
)
def test_virtual_potential_temperature_temperature(t, q, p, v_ref, xp, device):
    t = xp.asarray(t, device=device)
    p = xp.asarray(p, device=device)
    q = xp.asarray(q, device=device)
    v_ref = xp.asarray(v_ref, device=device)
    tv = thermo.array.virtual_potential_temperature(t, q, p)
    assert xp.allclose(tv, v_ref)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize(
    "t,p,v_ref",
    [([252.16, 298.16], [72350, 100500], [276.588026, 297.735455])],
)
def test_potential_temperature(t, p, v_ref, xp, device):
    p = xp.asarray(p, device=device)
    t = xp.asarray(t, device=device)
    v_ref = xp.asarray(v_ref, device=device)
    th = thermo.array.potential_temperature(t, p)
    assert xp.allclose(th, v_ref)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize(
    "p,th,v_ref",
    [([72350, 100500], [276.588026, 297.735455], [252.16, 298.16])],
)
def test_temperature_from_potential_temperature(p, th, v_ref, xp, device):
    p = xp.asarray(p, device=device)
    th = xp.asarray(th, device=device)
    v_ref = xp.asarray(v_ref, device=device)
    t = thermo.array.temperature_from_potential_temperature(th, p)
    assert xp.allclose(t, v_ref)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize(
    "t_def,p_def, p, v_ref",
    [
        ([252.16, 298.16], [72350, 100500], [700, 500], [249.792414, 244.246863]),
        (252.16, 72350, [700, 500], [249.792414, 226.898581]),
    ],
)
def test_temperature_on_dry_adibat(t_def, p_def, p, v_ref, xp, device):
    p_def = xp.asarray(p_def, device=device)
    t_def = xp.asarray(t_def, device=device)
    p = xp.asarray(p, device=device)
    v_ref = xp.asarray(v_ref, device=device)
    p = p * 100.0

    t = thermo.array.temperature_on_dry_adiabat(p, t_def, p_def)
    assert xp.allclose(t, v_ref)

    # cross checking
    if not callable(t.size) and t_def.size > 1:
        th1 = thermo.array.potential_temperature(t_def, p_def)
        th2 = thermo.array.potential_temperature(t, p)
        assert xp.allclose(th1, th2)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize(
    "t_def,p_def,t,v_ref",
    [
        (
            [252.16, 298.16],
            [72350, 100500],
            [249.792414, 244.246863],
            [70000.0, 50000.0],
        ),
        (252.16, 72350, [249.792414, 244.246863], [70000, 64709.699161]),
    ],
)
def test_pressure_on_dry_adibat(t_def, p_def, t, v_ref, xp, device):
    p_def = xp.asarray(p_def, device=device)
    t_def = xp.asarray(t_def, device=device)
    t = xp.asarray(t, device=device)
    v_ref = xp.asarray(v_ref, device=device)

    p = thermo.array.pressure_on_dry_adiabat(t, t_def, p_def)
    assert xp.allclose(p, v_ref)

    # cross checking
    if not callable(t.size) and t_def.size > 1:
        th1 = thermo.array.potential_temperature(t_def, p_def)
        th2 = thermo.array.potential_temperature(t, p)
        assert xp.allclose(th1, th2)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize(
    "t,td,p,t_ref,p_ref,method",
    [
        (
            [10, 30, 43, 20],
            [-2, 26, 5, 28],
            [95000, 100500, 100100, 100200],
            [268.6961602000, 298.1909814000, 270.5083653000, 303.1280532000],
            [79081.3807962804, 94862.2190390715, 57999.0739181804, 112654.5350850349],
            "davies",
        ),
        (
            [10, 30, 43, 20],
            [-2, 26, 5, 28],
            [95000, 100500, 100100, 100200],
            [268.6731581990, 298.1723299393, 270.5216903464, 303.1894465236],
            [79057.6869611039, 94841.4516879465, 58009.0748225555, 112734.4185866570],
            "bolton",
        ),
    ],
)
def test_lcl(t, td, p, t_ref, p_ref, method, xp, device):
    p_ref = xp.asarray(p_ref, device=device)
    t_ref = xp.asarray(t_ref, device=device)
    p = xp.asarray(p, device=device)
    td = xp.asarray(td, device=device)
    t = xp.asarray(t, device=device)

    t = convert.celsius_to_kelvin(t)
    td = convert.celsius_to_kelvin(td)

    t_lcl = thermo.array.lcl_temperature(t, td, method=method)
    assert xp.allclose(t_lcl, t_ref)

    t_lcl, p_lcl = thermo.array.lcl(t, td, p, method=method)
    assert xp.allclose(t_lcl, t_ref)
    assert xp.allclose(p_lcl, p_ref)


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize("method", ["ifs", "bolton35", "bolton39", "bolton43"])
def test_ept(method, xp, device):
    data = ThermoInputData(xp, device)

    ref_file = "eqpt.csv"

    # o = {}
    # for m in methods:
    #     o[f"{m}_td"] = thermo.array.ept_from_dewpoint(data.t, data.td, data.p, method=m)
    #     o[f"{m}_q"] = thermo.array.ept_from_specific_humidity(
    #         data.t, data.q, data.p, method=m
    #     )
    # save_test_reference(ref_file, o)

    ref = read_data_file(ref_file)

    pt = thermo.array.ept_from_dewpoint(data.t, data.td, data.p, method=method)
    v_ref = xp.asarray(ref[method + "_td"], device=device)
    assert xp.allclose(pt, v_ref), f"td {method=}"

    pt = thermo.array.ept_from_specific_humidity(data.t, data.q, data.p, method=method)
    v_ref = xp.asarray(ref[method + "_q"], device=device)
    assert xp.allclose(pt, v_ref), f"q {method=}"


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
def test_ept_bolton43_bolton_units(xp, device):
    # Regression test for https://github.com/ecmwf/earthkit-meteo/issues/221
    # Bolton (1980) eq. 43 uses the mixing ratio r in g/kg and p in hPa:
    #   theta_e = T * (1000/p)^(kappa * (1 - 0.28e-3 * r))
    #             * exp((3.376/T_L - 0.00254) * r * (1 + 0.81e-3 * r))
    # Here kappa is the earthkit value instead of 0.2854.
    t = xp.asarray([278.15, 288.15, 293.15, 303.15, 283.15], device=device)
    td = xp.asarray([276.15, 283.15, 288.15, 298.15, 270.15], device=device)
    p = xp.asarray([50000.0, 70000.0, 85000.0, 85000.0, 60000.0], device=device)

    w = thermo.array.mixing_ratio_from_dewpoint(td, p)
    q = thermo.array.specific_humidity_from_dewpoint(td, p)
    t_lcl = thermo.array.lcl_temperature(t, td, method="bolton")

    r = 1000.0 * w
    p_hpa = p / 100.0
    v_ref = (
        t
        * (1000.0 / p_hpa) ** (constants.kappa * (1 - 0.28e-3 * r))
        * xp.exp((3.376 / t_lcl - 0.00254) * r * (1 + 0.81e-3 * r))
    )

    v = thermo.array.ept_from_dewpoint(t, td, p, method="bolton43")
    assert xp.allclose(v, v_ref, rtol=1e-5, atol=0), "td"

    v = thermo.array.ept_from_specific_humidity(t, q, p, method="bolton43")
    assert xp.allclose(v, v_ref, rtol=1e-5, atol=0), "q"


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize("method", ["ifs", "bolton35", "bolton39"])
def test_saturation_ept(method, xp, device):
    data = ThermoInputData(xp, device)

    ref_file = "seqpt.csv"

    # o = {}
    # for m in methods:
    #     o[m] = thermo.array.saturation_ept(data.t, data.p, method=m)
    # save_test_reference(ref_file, o)

    ref = read_data_file(ref_file)

    pt = thermo.array.saturation_ept(data.t, data.p, method=method)
    v_ref = xp.asarray(ref[method], device=device)
    assert xp.allclose(pt, v_ref), f"{method=}"


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize("ept_method", ["ifs", "bolton35", "bolton39"])
@pytest.mark.parametrize("t_method", ["bisect", "newton"])
def test_temperature_on_moist_adiabat(ept_method, t_method, xp, device):
    ref_file = "t_on_most_adiabat.csv"

    # ept_methods = ["ifs", "bolton35", "bolton39"]
    # t_methods = ["bisect", "newton"]
    # ept = np.array([220, 250, 273.16, 300, 330, 360, 400, 500, 600, 700, 800, 900])
    # p = np.array([1010, 1000, 925, 850, 700, 500, 300]) * 100
    # o = {"ept": np.repeat(ept, repeats=len(p)), "p": np.array(p.tolist() * len(ept))}
    # for m_ept in ept_methods:
    #     for m_t in t_methods:
    #         o[f"{m_ept}_{m_t}"] = thermo.array.temperature_on_moist_adiabat(
    #             o["ept"], o["p"], ept_method=m_ept, t_method=m_t
    #         )
    # save_test_reference(ref_file, o)

    ref = read_data_file(ref_file)
    ept = xp.asarray(ref["ept"], device=device)
    p = xp.asarray(ref["p"], device=device)

    pt = thermo.array.temperature_on_moist_adiabat(ept, p, ept_method=ept_method, t_method=t_method)
    v_ref = xp.asarray(ref[f"{ept_method}_{t_method}"], device=device)
    assert xp.allclose(pt, v_ref, equal_nan=True), f"{ept_method=} {t_method=}"


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize("ept_method", ["ifs", "bolton35", "bolton39"])
def test_temperature_on_moist_adiabat_bisect_full_range(ept_method, xp, device):
    # The bisection has to cover the cold upper part of the moist adiabats drawn
    # on thermodynamic diagrams. It used to be limited to about 133 K.
    p = xp.asarray([105000.0, 70000.0, 30000.0, 10000.0, 5000.0, 2000.0], device=device)
    for t_sat in [233.15, 263.15, 283.15, 303.15]:
        ept = thermo.array.saturation_ept(xp.asarray([t_sat], device=device), 1e5, method=ept_method)
        ept = xp.full(p.shape, float(ept[0]), device=device)
        t = thermo.array.temperature_on_moist_adiabat(ept, p, ept_method=ept_method, t_method="bisect")
        # the result must lie on the moist adiabat (within the ~0.03 K precision
        # of the bisection)
        ept_back = thermo.array.saturation_ept(t, p, method=ept_method)
        assert xp.allclose(ept_back, ept, rtol=1e-3, atol=0), f"{ept_method=} {t_sat=}"
        # temperature monotonically decreases with height and is not clamped
        assert not xp.any(xp.isnan(t))
        assert xp.all(t[1:] < t[:-1])

    # On the -40 C moist adiabat the temperature at 20 hPa is about 76 K, well
    # below the former 133 K limit of the iteration.
    ept = thermo.array.saturation_ept(xp.asarray([233.15], device=device), 1e5, method=ept_method)
    t = thermo.array.temperature_on_moist_adiabat(ept, xp.asarray([2000.0], device=device), ept_method=ept_method)
    assert 75.0 < float(t[0]) < 78.0


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize("ept_method", ["ifs", "bolton35", "bolton39"])
def test_temperature_on_moist_adiabat_bisect_nan_recovery(ept_method, xp, device):
    # The Stipanuk pass probes fixed temperatures and gives nan where es(t) >= p.
    # Those points must be recomputed by the fallback bisection.
    t_root = xp.asarray([60.0, 320.0], device=device)
    p = xp.asarray([80.0, 20000.0], device=device)
    ept = thermo.array.saturation_ept(t_root, p, method=ept_method)
    t = thermo.array.temperature_on_moist_adiabat(ept, p, ept_method=ept_method, t_method="bisect")
    assert xp.allclose(t, t_root, rtol=0, atol=1e-3), f"{ept_method=}"

    # nan inputs still give nan
    ept_nan = xp.where(xp.asarray([True, False], device=device), xp.nan * ept, ept)
    t = thermo.array.temperature_on_moist_adiabat(ept_nan, p, ept_method=ept_method, t_method="bisect")
    assert xp.isnan(t[0]) and not xp.isnan(t[1])
    p_nan = xp.where(xp.asarray([False, True], device=device), xp.nan * p, p)
    t = thermo.array.temperature_on_moist_adiabat(ept, p_nan, ept_method=ept_method, t_method="bisect")
    assert not xp.isnan(t[0]) and xp.isnan(t[1])

    # a root outside the 50-420 K bracket still gives nan
    t_root = xp.asarray([30.0, 450.0], device=device)
    p = xp.asarray([50000.0, 50000.0], device=device)
    ept = thermo.array.saturation_ept(t_root, p, method=ept_method)
    t = thermo.array.temperature_on_moist_adiabat(ept, p, ept_method=ept_method, t_method="bisect")
    assert xp.all(xp.isnan(t)), f"{ept_method=}"


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize("ept_method", ["ifs", "bolton35", "bolton39"])
@pytest.mark.parametrize("t_method", ["bisect", "newton"])
def test_wet_bulb_temperature(ept_method, t_method, xp, device):
    data = ThermoInputData(xp, device)

    ref_file = "t_wet.csv"

    # o = {}
    # ept_methods = ["ifs", "bolton35", "bolton39"]
    # t_methods = ["bisect", "newton"]
    # for m_ept in ept_methods:
    #     for m_t in t_methods:
    #         o[f"{m_ept}_{m_t}_td"] = thermo.array.wet_bulb_temperature_from_dewpoint(
    #             data.t, data.td, data.p, ept_method=m_ept, t_method=m_t
    #         )
    #         o[f"{m_ept}_{m_t}_q"] = thermo.array.wet_bulb_temperature_from_specific_humidity(
    #             data.t, data.q, data.p, ept_method=m_ept, t_method=m_t
    #         )
    # save_test_reference(ref_file, o)

    ref = read_data_file(ref_file)

    pt = thermo.array.wet_bulb_temperature_from_dewpoint(
        data.t, data.td, data.p, ept_method=ept_method, t_method=t_method
    )

    v_ref = xp.asarray(ref[f"{ept_method}_{t_method}_td"], device=device)
    assert xp.allclose(pt, v_ref, rtol=1e-03, atol=0, equal_nan=True), f"td {ept_method=} {t_method=}"

    pt = thermo.array.wet_bulb_temperature_from_specific_humidity(
        data.t, data.q, data.p, ept_method=ept_method, t_method=t_method
    )

    v_ref = xp.asarray(ref[f"{ept_method}_{t_method}_q"], device=device)
    assert xp.allclose(pt, v_ref, rtol=1e-03, atol=0, equal_nan=True), f"q {ept_method=} {t_method=}"


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize("ept_method", ["ifs", "bolton35", "bolton39"])
@pytest.mark.parametrize("t_method", ["bisect", "newton"])
def test_wet_bulb_temperature_2d(ept_method, t_method, xp, device):
    # regression test for a shape mismatch in compute_t_on_ma_stipanuk()
    # (used when t_method="bisect") when called with non-1d inputs
    data = ThermoInputData(xp, device)

    ref_file = "t_wet.csv"
    ref = read_data_file(ref_file)

    shape = (20, 24)
    t = xp.reshape(data.t, shape)
    td = xp.reshape(data.td, shape)
    p = xp.reshape(data.p, shape)

    pt = thermo.array.wet_bulb_temperature_from_dewpoint(t, td, p, ept_method=ept_method, t_method=t_method)
    assert pt.shape == shape

    v_ref = xp.reshape(xp.asarray(ref[f"{ept_method}_{t_method}_td"], device=device), shape)
    assert xp.allclose(pt, v_ref, rtol=1e-03, atol=0, equal_nan=True), f"{ept_method=} {t_method=}"


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize("ept_method", ["ifs", "bolton35", "bolton39"])
@pytest.mark.parametrize("t_method", ["bisect", "newton", "direct"])
def test_wet_bulb_potential_temperature(ept_method, t_method, xp, device):
    data = ThermoInputData(xp, device)

    ref_file = "t_wetpt.csv"

    # o = {}
    # ept_methods = ["ifs", "bolton35", "bolton39"]
    # t_methods = ["bisect", "newton", "direct"]
    # for m_ept in ept_methods:
    #     for m_t in t_methods:
    #         o[f"{m_ept}_{m_t}_td"] = thermo.array.wet_bulb_potential_temperature_from_dewpoint(
    #             data.t, data.td, data.p, ept_method=m_ept, t_method=m_t
    #         )
    #         o[f"{m_ept}_{m_t}_q"] = thermo.array.wet_bulb_potential_temperature_from_specific_humidity(
    #             data.t, data.q, data.p, ept_method=m_ept, t_method=m_t
    #         )
    # save_test_reference(ref_file, o)

    ref = read_data_file(ref_file)

    pt = thermo.array.wet_bulb_potential_temperature_from_dewpoint(
        data.t, data.td, data.p, ept_method=ept_method, t_method=t_method
    )

    v_ref = xp.asarray(ref[f"{ept_method}_{t_method}_td"], device=device)
    assert xp.allclose(pt, v_ref, rtol=1e-03, atol=0, equal_nan=True), f"td {ept_method=} {t_method=}"

    pt = thermo.array.wet_bulb_potential_temperature_from_specific_humidity(
        data.t, data.q, data.p, ept_method=ept_method, t_method=t_method
    )

    v_ref = xp.asarray(ref[f"{ept_method}_{t_method}_q"], device=device)
    assert xp.allclose(pt, v_ref, rtol=1e-03, atol=0, equal_nan=True), f"q {ept_method=} {t_method=}"


def _wbpt_grid(xp, device, dtype):
    """Build a dense grid of saturated to near saturated, physically sensible states.

    For each pressure level the temperature is sampled every 0.25 K within a range which
    results in a wet bulb potential temperature of about -40 .. +45 degC, and the relative
    humidity is varied between 90 and 100 %.

    Returns
    -------
    tuple
        The grid as (t, td, q, p), where all the arrays have the same shape and
        the ``dtype`` type.
    """
    levels = [
        (100000.0, -40.0, 45.0),
        (85000.0, -40.0, 40.0),
        (70000.0, -45.0, 30.0),
        (50000.0, -55.0, 15.0),
    ]

    t, td, p = [], [], []
    for pp, lo, hi in levels:
        tt = np.arange(lo, hi + 1e-9, 0.25) + 273.15
        for r in (100.0, 98.0, 95.0, 90.0):
            dd = np.asarray(thermo.array.dewpoint_from_relative_humidity(tt, np.full_like(tt, r)))
            keep = np.isfinite(dd) & (dd <= tt)
            t.append(tt[keep])
            td.append(dd[keep])
            p.append(np.full(int(keep.sum()), pp))

    t, td, p = np.concatenate(t), np.concatenate(td), np.concatenate(p)
    q = np.asarray(thermo.array.specific_humidity_from_dewpoint(td, p))

    return tuple(xp.asarray(v, dtype=dtype, device=device) for v in (t, td, q, p))


def _wbpt_calls(td, q):
    """The wet bulb potential temperature functions paired with their humidity input."""
    return (
        (thermo.array.wet_bulb_potential_temperature_from_dewpoint, td),
        (thermo.array.wet_bulb_potential_temperature_from_specific_humidity, q),
    )


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize("ept_method", ["ifs", "bolton35", "bolton39"])
def test_wet_bulb_potential_temperature_direct_vs_bisect(ept_method, xp, device):
    # Regression test for issue 232: with ept_method="ifs" the rational formula used by
    # t_method="direct" had to be refitted to the IFS equivalent potential temperature.
    # The tolerance is 0.15 K because the bisect solver itself deviates from the newton
    # one by about 0.1 K.
    atol = 0.15

    # the cases reported in issue 232
    t = xp.asarray([303.15, 293.15, 288.15], device=device)
    td = xp.asarray([300.15, 290.15, 286.15], device=device)
    p = xp.asarray([1e5, 85000.0, 85000.0], device=device)
    q = thermo.array.specific_humidity_from_dewpoint(td, p)

    for f, hum in _wbpt_calls(td, q):
        d = f(t, hum, p, ept_method=ept_method, t_method="direct")
        b = f(t, hum, p, ept_method=ept_method, t_method="bisect")
        assert xp.allclose(d, b, rtol=0, atol=atol), f"{ept_method=} {f.__name__}"

    if ept_method == "ifs":
        # the defaults are ept_method="ifs" and t_method="direct", so they must also be accurate
        for f, hum in _wbpt_calls(td, q):
            assert xp.allclose(f(t, hum, p), f(t, hum, p, t_method="bisect"), rtol=0, atol=atol), (
                f"default {f.__name__}"
            )

    # Dense grid of near saturated states. The theta-w range checked for each method is the
    # range its coefficients are fitted for. The coefficients used by bolton35 and bolton39
    # are the ones defined by Davies-Jones (2008) for the Bolton theta-e: they deviate from
    # the iterative solution by up to ~0.37 K below theta-w = 0 degC. This is a pre-existing
    # limitation, out of the scope of issue 232, so only the warm part is checked for these
    # methods. The coefficients used by "ifs" were refitted to the IFS theta-e and are valid
    # for theta-w of about -70 .. +55 degC, hence the whole range is checked.
    bands = {"ifs": (-40.0, 40.0), "bolton35": (0.0, 40.0), "bolton39": (0.0, 40.0)}
    lo, hi = bands[ept_method]

    # float32 does not need a looser tolerance: the coefficients of the rational formula are
    # floats, so it is evaluated in float64 even for float32 inputs, and the bisect solver is
    # also much better than 0.15 K in float32. The largest deviation over the grid is the same
    # as in float64 (0.11 K for "ifs" and ~0.09/0.05 K for the Bolton methods in their range).
    for dtype in (xp.float64, xp.float32):
        t, td, q, p = _wbpt_grid(xp, device, dtype)

        for f, hum in _wbpt_calls(td, q):
            b = f(t, hum, p, ept_method=ept_method, t_method="bisect")
            d = f(t, hum, p, ept_method=ept_method, t_method="direct")

            # skip the points outside the range and the ones the solver could not compute
            keep = xp.isfinite(b) & xp.isfinite(d) & (b > lo + 273.15) & (b < hi + 273.15)
            assert int(xp.sum(keep)) > 1000, f"{ept_method=} {dtype=} {f.__name__}"

            zero = xp.zeros_like(d)
            got = xp.where(keep, d, zero)
            ref = xp.where(keep, b, zero)
            assert xp.allclose(got, ref, rtol=0, atol=atol), f"{ept_method=} {dtype=} {f.__name__}"


@pytest.mark.parametrize("xp, device", NAMESPACE_DEVICES)
@pytest.mark.parametrize(
    "q,v_ref",
    [
        ([0.0, 0.0196078431, 0.0291262136], [287.0597, 290.4802941111, 292.1407767004]),
        (0.0196078431, 290.4802941111),
    ],
)
def test_specific_gas_constant(q, v_ref, xp, device):
    q, v_ref = xp.asarray(q, device=device), xp.asarray(v_ref, device=device)
    r = thermo.array.specific_gas_constant(q)
    assert xp.allclose(r, v_ref)
