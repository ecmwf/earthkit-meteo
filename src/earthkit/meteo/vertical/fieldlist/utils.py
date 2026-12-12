# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

"""Helper classes for handling inputs to vertical computation functions when using FieldList objects."""

from __future__ import annotations

import numpy as np
from earthkit.data import FieldList  # type: ignore[import]
from earthkit.utils.parameters import PARAMS
from numpy.typing import NDArray

from earthkit.meteo.utils.fieldlist import pressure_from_metadata


def pressure_levels_from_metadata(fields: FieldList) -> NDArray:
    """Return the pressure of the levels of ``fields``, in Pa.

    The pressure is taken from the level metadata of every field and converted to Pa with its
    own ``"vertical.units"`` (the level of a GRIB or component field on "pressure" levels is in
    hPa, but the units can be any pressure unit). It is the same conversion as the one made by
    :func:`earthkit.meteo.vertical.fieldlist.vertical_integral_pressure` when it infers the
    pressure from the metadata of the data.
    """
    return np.asarray(pressure_from_metadata(fields), dtype=float)


def _pressure_to_level_factor(field) -> float:
    """The factor converting a pressure in Pa to the units of the vertical levels of ``field``.

    ``field`` is a probe built with the vertical metadata of the output fields: earthkit-data
    resolves the units of the levels with its level types when the field is created, and they are
    the units the output levels must be written in. They are hPa for the standard "pressure"
    level type. When the units are missing they are taken to be hPa, as everywhere the pressure
    is read from the metadata of a field.
    """
    from earthkit.utils.units import Units

    units = field.get("vertical.units", Units.from_any("hPa"))
    if units is None:
        units = Units.from_any("hPa")
    try:
        to_pa = float((1.0 * Units.from_any(units).to_pint()).to("Pa").magnitude)
    except Exception as e:
        raise ValueError(
            "The units of the output pressure levels could not be interpreted as a pressure: "
            f"found {units!r} for level type {field.get('vertical.level_type')!r}."
        ) from e
    return 1.0 / to_pa


def to_resulting_fieldlist(arr, template=None, levels=None, vertical=None, metadata=None, param_name=""):
    metadata = metadata or {}
    if param_name:
        param_item = PARAMS.get(param_name)
        param_metadata = {
            "variable": param_item["variable"],
            "units": param_item["units"],
        }
        metadata = {"parameter": param_metadata, **metadata}

    if "vertical" in metadata:
        raise ValueError(
            "Vertical metadata should not be provided in 'metadata' argument, but in the 'vertical' argument."
        )

    res = []

    assert template is not None, "A template Field must be provided to convert the array to a FieldList."
    assert levels is not None, "Levels must be provided to convert the array to a FieldList."

    level_type = None
    if vertical is None:
        vertical = template[0].vertical
        level_type = vertical.get("level_type")
    elif isinstance(vertical, dict):
        level_type = vertical.get("level_type")
    if level_type is None:
        raise ValueError(
            "Level type could not be determined from input. Please provide 'vertical' metadata with a 'level_type' key."
        )

    assert vertical is not None, "Vertical information must be provided to convert the array to a FieldList."
    assert len(levels) == len(arr), "The number of levels must match the number of array elements."

    def vertical_metadata(level):
        if isinstance(vertical, dict):
            vertical_metadata = dict(vertical)
            vertical_metadata["level"] = level
            return vertical_metadata
        return vertical.set({"level": level})

    factor = None
    if level_type == "pressure":
        # the levels are in Pa: they are written in the units the output fields keep for them
        probe = template.set({"vertical": vertical_metadata(0.0)})
        factor = _pressure_to_level_factor(probe[0] if isinstance(probe, FieldList) else probe)

    for v, level in zip(arr, levels):
        if factor is not None:
            level = level * factor
        res.append(
            template.set({
                "values": v,
                **metadata,
                "vertical": vertical_metadata(level),
            })
        )
    return FieldList.from_fields(res)
