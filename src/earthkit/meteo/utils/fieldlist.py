# (C) Copyright 2021 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

from __future__ import annotations

from typing import Any, NamedTuple

from earthkit.data import Field, FieldList  # type: ignore[import]
from numpy.typing import NDArray


def field_pressure_in_pa(field: Field) -> float:
    from earthkit.utils.units import Units

    level = field.get("vertical.level")
    unit = field.get("vertical.units", Units.from_any("hPa"))
    return (level * unit.to_pint()).to("Pa").magnitude


def pressure_from_metadata(fields: Field | FieldList) -> float | list[float]:
    """Infer pressure in Pa from field metadata.

    Parameters
    ----------
    fields: Field or FieldList
        The field(s) from which the pressure will be inferred from the metadata.

    Returns
    -------
    float or list of float
        The inferred pressure in Pa. If a single Field is provided, a single float is returned.
        If a FieldList is provided, a list of floats is returned.
    """
    import earthkit.data as ekd

    if isinstance(fields, ekd.Field):
        return field_pressure_in_pa(fields)

    return [field_pressure_in_pa(f) for f in fields]


# TODO: use new vertical methods from earthkit-data, once they are available.
def hybrid_level_parameters_from_fieldlist(*args) -> tuple[NDArray[Any], NDArray[Any]]:
    import earthkit.data as ekd
    import numpy as np

    for fl in args:
        if isinstance(fl, ekd.Field):
            fl = [fl]
        elif not isinstance(fl, ekd.FieldList):
            continue

        for field in fl:
            if field.get("vertical.level_type") == "hybrid":
                pv_num = field.get("metadata.NV")
                try:
                    if pv_num is not None and pv_num > 2:
                        pv_num = int(pv_num)
                        coeff_num = int(pv_num / 2)
                        pv = field.get("metadata.pv")
                        if pv is not None and len(pv) == pv_num:
                            A = np.array(pv[:coeff_num])
                            B = np.array(pv[coeff_num:])
                            return A, B
                except Exception:
                    # print("Error while inferring hybrid level parameters:", e)
                    pass
    return None, None


def get_hybrid_level_parameters(*args, A=None, B=None):
    if A is not None and B is None:
        raise ValueError("When A is provided, B must also be provided.")
    if A is None and B is not None:
        raise ValueError("When B is provided, A must also be provided.")
    if A is None or B is None:
        A, B = hybrid_level_parameters_from_fieldlist(*args)
        if A is None or B is None:
            raise ValueError("A and B parameters could not be inferred from the input fields.")

    assert A is not None and B is not None, "A and B parameters must be provided or inferred from the input fields."

    if len(A) != len(B):
        raise ValueError(f"A and B must have the same length. Got len(A)={len(A)}, len(B)={len(B)}")

    return A, B


# --------------------------------------------------------------------------------------
# Parametric GRIB vertical levels read from the raw metadata
# --------------------------------------------------------------------------------------

# CF standard_names the GRIB level types below are mapped to.
CF_HYBRID_SIGMA_PRESSURE = "atmosphere_hybrid_sigma_pressure_coordinate"
CF_SIGMA = "atmosphere_sigma_coordinate"
CF_HYBRID_HEIGHT = "atmosphere_hybrid_height_coordinate"

# GRIB typeOfLevel values holding a parametric level definition.
_GRIB_HYBRID_TYPES = ("hybrid", "hybridPressure")  # 105/109 and 119: pv = A [Pa] then B, p = A + B * ps
_GRIB_SIGMA_TYPES = ("sigma",)  # GRIB2 104 / GRIB1 107 both decode to "sigma": the scaled level value IS sigma, NV = 0
_GRIB_HYBRID_HEIGHT_TYPES = ("hybridHeight",)  # 118: pv = A [m] then B, z = A + B * orog
_GRIB_GENERAL_TYPES = ("generalVertical", "generalVerticalLayer")  # 150: no coefficients, NV = 6 metadata

# The ecCodes typeOfLevel "theta" (GRIB2 107, GRIB1 113) is the isentropic level type: the level
# value is a potential temperature (K), not a parametric coordinate. It is rejected explicitly
# because it is often mistaken for the sigma level type.
_GRIB_ISENTROPIC_TYPES = ("theta",)

PARAMETRIC_GRIB_LEVEL_TYPES = _GRIB_HYBRID_TYPES + _GRIB_SIGMA_TYPES + _GRIB_HYBRID_HEIGHT_TYPES + _GRIB_GENERAL_TYPES


class ParametricLevelInfo(NamedTuple):
    """Parametric vertical level definition of a column of GRIB fields.

    Attributes
    ----------
    level_type: str
        The raw GRIB ``typeOfLevel`` of the fields: "hybrid", "hybridPressure", "sigma",
        "hybridHeight", "generalVertical" or "generalVerticalLayer".
    standard_name: str or None
        The CF standard_name the level type is mapped to, or None for the
        generalVertical/generalVerticalLayer types (they have no CF formula: the heights of
        the levels are defined by separate interface fields).
    coordinate: ParametricCoordinate or None
        The level definition as a :class:`~earthkit.meteo.vertical.array.parametric.ParametricCoordinate`
        with only its level terms filled in (full or half, never both), in top-to-surface order
        and in the SI units of the GRIB specification (Pa for "hybrid"/"hybridPressure", m for
        "hybridHeight"). The surface terms (``ps``, ``orog``) are not filled in: they come from
        the data. None for the generalVertical* types.
    levels: ndarray
        The ``vertical.level`` of the fields, sorted from the top of the atmosphere towards the
        surface (float).
    top: ndarray or None
        For the generalVertical* types: the interface number of the top of each layer
        (``scaledValueOfFirstFixedSurface``), sorted. For "generalVertical" (the point version)
        a level is an interface: ``top`` and ``bottom`` both hold its number.
    bottom: ndarray or None
        For the generalVertical* types: the interface number of the bottom of each layer.
    """

    level_type: str
    standard_name: str | None
    coordinate: Any  # ParametricCoordinate | None, imported lazily
    levels: NDArray[Any]
    top: NDArray[Any] | None = None
    bottom: NDArray[Any] | None = None


def _grib_level_type(field: Field) -> str | None:
    """The raw GRIB typeOfLevel of a field, falling back to the vertical component."""
    level_type = field.get("metadata.typeOfLevel")
    if level_type is None:
        level_type = field.get("vertical.level_type")
    return level_type


def _metadata_int(field: Field, key: str) -> int:
    value = field.get(f"metadata.{key}")
    if value is None:
        raise ValueError(f'Cannot read the parametric level definition: the "{key}" metadata is missing.')
    return int(value)


def _pv_half_levels(field: Field) -> tuple[NDArray[Any], NDArray[Any]]:
    """The A and B half-level coefficient arrays of a field with ``NV`` > 0, top -> surface."""
    import numpy as np

    pv_num = field.get("metadata.NV")
    if pv_num is None or int(pv_num) < 4 or int(pv_num) % 2:
        raise ValueError(f"Cannot read the parametric level definition: invalid NV={pv_num} (expected 2 x NLEV + 2).")
    pv_num = int(pv_num)
    pv = field.get("metadata.pv")
    if pv is None or len(pv) != pv_num:
        raise ValueError(f'Cannot read the parametric level definition: "pv" with {pv_num} values is missing.')
    pv = np.array(pv, dtype=float)
    return pv[: pv_num // 2], pv[pv_num // 2 :]


def _hybrid_level_index(field: Field) -> float:
    """The half-level index of a field on a "hybrid"/"hybridPressure"/"hybridHeight" level.

    GRIB2 stores the index in ``scaledValueOfFirstFixedSurface`` (scale factor 0). GRIB1 has no
    scaled fixed-surface keys, and its hybrid level type (indicatorOfTypeOfLevel 109) stores the
    index in the ``level`` value: an integer for these level types, unlike sigma, whose GRIB1
    ``level`` is the rounded sigma (see :func:`_scaled_sigma`).
    """
    index = field.get("metadata.scaledValueOfFirstFixedSurface")
    if index is None:
        index = field.get("metadata.level")
    if index is None:
        raise ValueError(
            "Cannot read the parametric level definition: neither the "
            '"scaledValueOfFirstFixedSurface" nor the "level" metadata is available.'
        )
    return float(index)


def _scaled_sigma(field: Field) -> float:
    """The sigma value of a field, from the scaled level value (NOT the rounded ``level``).

    GRIB2 sigma (typeOfLevel "sigma", code 104) stores the value scaled in
    ``scaledValueOfFirstFixedSurface``; GRIB1 sigma (which ecCodes also decodes as "sigma",
    indicatorOfTypeOfLevel 107) has no scaled fixed-surface keys, so its sigma cannot be read
    and the field is rejected.
    """
    scaled = field.get("metadata.scaledValueOfFirstFixedSurface")
    if scaled is None:
        raise ValueError(
            'Cannot read the parametric level definition: the "scaledValueOfFirstFixedSurface" metadata is '
            "missing. This is the case of GRIB1 sigma fields (indicatorOfTypeOfLevel 107): their sigma is "
            "not available as a scaled level value and cannot be read; use the GRIB2 encoding."
        )
    factor = field.get("metadata.scaleFactorOfFirstFixedSurface")
    factor = int(factor) if factor is not None else 0
    return int(scaled) / 10.0**factor


def parametric_level_info_from_fieldlist(*args) -> ParametricLevelInfo | None:
    """Read the parametric vertical level definition of a column of GRIB fields from its metadata.

    Scans ``args`` (Fields and FieldLists, typically the fields of one vertical column) and
    builds the level definition from the first field found on one of the
    :data:`PARAMETRIC_GRIB_LEVEL_TYPES` level types, using the raw GRIB metadata: the level
    type from ``typeOfLevel``, the half-level coefficients from ``NV``/``pv``, the level index of
    the hybrid-type levels from ``scaledValueOfFirstFixedSurface`` (GRIB2) or ``level`` (GRIB1),
    the sigma value from ``scaledValueOfFirstFixedSurface``/``scaleFactorOfFirstFixedSurface``
    (the ``level`` key is the rounded sigma and must not be used) and the interface numbers from
    the first and second fixed surfaces of the generalVerticalLayer fields.

    Parameters
    ----------
    *args: Field or FieldList
        The fields to read. Only ``Field`` and ``FieldList`` arguments are considered; the
        fields of the field list holding the first parametric field define the column.

    Returns
    -------
    ParametricLevelInfo or None
        The level definition, or None when no field is on a parametric GRIB level type.

    Raises
    ------
    ValueError
        If a parametric level type is found but its coefficients are missing or inconsistent
        (e.g. the levels of a "pv" column are not contiguous), or if a field is on "theta"
        (isentropic) levels, which are not a parametric level type.

    See Also
    --------
    hybrid_level_parameters_from_fieldlist
    """
    import numpy as np

    from earthkit.meteo.vertical.array.parametric import ParametricCoordinate

    for fl in args:
        if isinstance(fl, Field):
            fl = [fl]
        elif not isinstance(fl, FieldList):
            continue

        for field in fl:
            level_type = _grib_level_type(field)
            if level_type in _GRIB_ISENTROPIC_TYPES:
                raise ValueError(
                    'Fields on GRIB "theta" levels are not on a parametric vertical level: "theta" is the '
                    "isentropic level type, its level value is a potential temperature (K), not a level "
                    "definition. Select the fields on a parametric level type (one of: hybrid, "
                    "hybridPressure, sigma, hybridHeight, generalVerticalLayer)."
                )
            if level_type not in PARAMETRIC_GRIB_LEVEL_TYPES:
                continue

            fields = [f for f in fl if _grib_level_type(f) == level_type]
            levels = np.array([f.get("vertical.level") for f in fields], dtype=float)

            if level_type in _GRIB_SIGMA_TYPES:
                # one sigma value per field: sorted by sigma, the top of the atmosphere first
                sigma = np.array([_scaled_sigma(f) for f in fields], dtype=float)
                order = np.argsort(sigma)
                coordinate = ParametricCoordinate(
                    standard_name=CF_SIGMA,
                    full={"sigma": sigma[order]},
                    level_order="top_to_surface",
                )
                return ParametricLevelInfo(level_type, CF_SIGMA, coordinate, levels[order])

            if level_type in _GRIB_GENERAL_TYPES:
                tops = np.array([_metadata_int(f, "scaledValueOfFirstFixedSurface") for f in fields], dtype=float)
                if level_type == "generalVerticalLayer":
                    bottoms = np.array(
                        [_metadata_int(f, "scaledValueOfSecondFixedSurface") for f in fields], dtype=float
                    )
                else:
                    bottoms = tops
                order = np.argsort(tops, kind="stable")
                return ParametricLevelInfo(level_type, None, None, levels[order], tops[order], bottoms[order])

            # "hybrid"/"hybridPressure"/"hybridHeight": level index + NV/pv half-level coefficients
            A, B = _pv_half_levels(fields[0])
            index = np.array([_hybrid_level_index(f) for f in fields], dtype=float)
            if not np.all(index == np.floor(index)):
                raise ValueError(f"Cannot use the levels of the {level_type} fields as coefficient indices.")
            order = np.argsort(index, kind="stable")
            index = index[order].astype(int)
            if len(index) > 1 and not np.all(np.diff(index) == 1):
                raise ValueError(
                    f"The levels of a column of {level_type} fields must be contiguous: found {tuple(index)}."
                )
            first, last = int(index[0]), int(index[-1])
            if first < 1 or last >= len(A):
                raise ValueError(
                    f"The levels {first}..{last} of a column of {level_type} fields are outside the "
                    f"{len(A)} half levels of the coefficient table."
                )
            # level k is enclosed by half levels k-1 and k
            if level_type in _GRIB_HYBRID_HEIGHT_TYPES:
                terms = {"a": A[first - 1 : last + 1], "b": B[first - 1 : last + 1]}
                standard_name = CF_HYBRID_HEIGHT
            else:
                terms = {"ap": A[first - 1 : last + 1], "b": B[first - 1 : last + 1]}
                standard_name = CF_HYBRID_SIGMA_PRESSURE
            coordinate = ParametricCoordinate(
                standard_name=standard_name,
                half=terms,
                level_order="top_to_surface",
            )
            return ParametricLevelInfo(level_type, standard_name, coordinate, levels[order])

    return None
