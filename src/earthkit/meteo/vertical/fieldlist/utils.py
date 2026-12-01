# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

"""Helpers for building the outputs of vertical computation functions when using FieldList objects."""

from earthkit.data import FieldList  # type: ignore[import]

from earthkit.meteo.utils.param import FIELD_PARAMS


def to_resulting_fieldlist(arr, template=None, levels=None, vertical=None, metadata=None, param_name=""):
    metadata = metadata or {}
    if param_name:
        param_item = FIELD_PARAMS.get(param_name)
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
    for v, level in zip(arr, levels):
        if level_type == "pressure":
            # level is in Pa in the Field vertical metadata needs hPa
            level = level / 100.0

        if isinstance(vertical, dict):
            vertical_metadata = dict(vertical)
            vertical_metadata["level"] = level
        else:
            vertical_metadata = vertical.set({"level": level})

        res.append(
            template.set({
                "values": v,
                **metadata,
                "vertical": vertical_metadata,
            })
        )
    return FieldList.from_fields(res)
