# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

"""Units shared by the vertical backends.

The tables map the supported units of a quantity to the factor converting them to the unit
the vertical functions compute in (Pa, m, K). They are used for the explicit ``target_*_units``
arguments of the interpolation functions and, in the xarray backend, for converting the
``units`` attribute of the pressure and height coordinates (see :func:`_to_si`).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import xarray as xr

# supported pressure units and the conversion factors to Pa
_PRESSURE_UNITS = {"Pa": 1.0, "hPa": 100.0}

# supported geometric height units and the conversion factors to m
_HEIGHT_UNITS = {"m": 1.0, "km": 1000.0}

# supported potential temperature units and the conversion factors to K
_THETA_UNITS = {"K": 1.0, "cK": 0.01}


def _to_si(coord: xr.DataArray, name: str, units: dict[str, float] | None) -> xr.DataArray:
    """Convert ``coord`` to SI units with its ``units`` attribute.

    Missing units are taken to be the SI unit of ``name``. ``units`` is the mapping of the
    supported units to their conversion factors; when None no conversion is done.
    """
    if units is None:
        return coord

    value = coord.attrs.get("units")
    if value is None or value == "":
        return coord
    if not isinstance(value, str) or value not in units:
        raise ValueError(
            f'"{name}" has unsupported units: {value!r}. Its "units" attribute must be missing '
            f"or one of {sorted(units)}."
        )
    factor = units[value]
    return coord if factor == 1.0 else coord * factor
