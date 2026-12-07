#!/usr/bin/env python3
# (C) Copyright 2026 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#

r"""Create the small GRIB test files for parametric vertical levels (plan task T2).

Usage::

    python tests/data/scripts/make_parametric_grib.py
    python tests/data/scripts/make_parametric_grib.py --cache-dir /tmp/gribcache --offline

The files are written to ``tests/data/test-data/`` with the prefix ``parametric_``. That
folder is the git-ignored cache used by :func:`earthkit.meteo.utils.testing.get_test_data`;
the files are not committed, they are uploaded to
``https://sites.ecmwf.int/repository/earthkit-meteo/test-data/`` at the end of the plan
(task T10). The list of files, their contents, sizes, sources and licences is in
``.ecmwf-multi-agents/notes/parametric-data-grib.md``.

What is written
---------------

=========================================  ============  ==============================
file                                         level type   origin
=========================================  ============  ==============================
``parametric_hybrid_pressure_119.grib2``     119           synthetic (no public sample)
``parametric_hybrid_height_118.grib2``       118           synthetic (no public sample)
``parametric_sigma_gfs.grib2``               104 (sigma)   real NOAA GFS via NOMADS
``parametric_icon_t_gvl.grib2``              150 (layer)   real DWD ICON-EU
``parametric_icon_hhl.grib2``                150 (point)   real DWD ICON-EU
=========================================  ============  ==============================

``--cache-dir`` (default ``<system temp dir>/earthkit-meteo-parametric-grib``) keeps the raw
downloaded messages and the run dates that were picked, so a re-run needs no network access.
``--offline`` uses only that cache. When the GFS download is not possible the sigma file is
replaced by a synthetic one with the same GRIB keys (three sigma levels, ``NV = 0``, the
sigma value in the scaled fixed surface); when the DWD download is not possible the two ICON
files are replaced by synthetic ones (made-up heights and a made-up vertical grid uuid). Both
fallbacks are printed and marked, and never happen silently.

GRIB level types (WMO Code Table 4.5, ecCodes ``typeOfLevelConcept.def``)
------------------------------------------------------------------------

* ``hybrid`` (105, GRIB1 109) and ``hybridPressure`` (119): ``p = A + B * ps``, with the
  half-level coefficients in ``pv``: ``NLEV + 1`` values of ``A`` [Pa] followed by the same
  number of values of ``B`` (dimensionless), ordered from the top of the model to the
  surface. ``level`` is the 1-based index of the full level.
* ``sigma`` (104, GRIB1 107): ``p = ptop + sigma * (ps - ptop)``. ``level`` is the *rounded*
  sigma; the exact value is ``scaledValueOfFirstFixedSurface /
  10 ** scaleFactorOfFirstFixedSurface``. NCEP writes ``NV = 0``: no ``pv``.
* ``hybridHeight`` (118): ``z = A + B * orog``, ``pv`` = ``A`` [m] then ``B`` (dimensionless),
  and an ``orog`` field on the surface provides the orography.
* ``generalVertical`` / ``generalVerticalLayer`` (150): ``NV = 6`` values are consumed by
  ecCodes as ``nlev``, ``numberOfVGridUsed`` and ``uuidOfVGrid`` (the vertical grid itself is
  an external vtable), there is no ``pv``. DWD ICON writes the geometric height of every
  interface into a separate ``HHL`` field (``generalVertical``, the point version), so the
  height of a full level (``generalVerticalLayer``, layer ``k`` = interfaces ``k`` and
  ``k + 1``) is the mean of the two adjacent HHL fields. Level 1 is the top of the model.

None of these types but ``hybrid`` is treated as parametric by earthkit-data, so the level
type, ``NV``, ``pv`` and the scaled level values have to be read from the raw metadata.
"""

from __future__ import annotations

import argparse
import bz2
import re
import sys
import tempfile
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from datetime import date, timedelta
from pathlib import Path

import eccodes
import numpy as np

# --------------------------------------------------------------------------------------
# locations and limits
# --------------------------------------------------------------------------------------

REPO_ROOT = Path(__file__).resolve().parents[3]
DEFAULT_OUTPUT_DIR = REPO_ROOT / "tests" / "data" / "test-data"
DEFAULT_CACHE_DIR = Path(tempfile.gettempdir()) / "earthkit-meteo-parametric-grib"

#: every file must stay well below this size, it is downloaded by the test suite
MAX_FILE_BYTES = 1_000_000

#: hard limit for one download: a NOMADS filter URL without a variable/level selection
#: returns the whole model output (about 500 MB), that must never reach the disk
MAX_DOWNLOAD_BYTES = 20_000_000
TIMEOUT = 120

# --------------------------------------------------------------------------------------
# sources
# --------------------------------------------------------------------------------------

GFS_FILTER = "https://nomads.ncep.noaa.gov/cgi-bin/filter_gfs_0p25.pl"
#: run the file was built from; if it is no longer on the server the script falls back to
#: the most recent cycle it can find and prints which one it used
GFS_CYCLE = "20261203/00"
GFS_SIGMA = 0.995
GFS_SIGMA_SCALE_FACTOR = 4
GFS_SIGMA_SCALED = 9950
#: 12 deg x 15 deg over central Europe at 0.25 deg -> 49 x 61 points
GFS_BOX = (40.0, 5.0, 52.0, 20.0)
GFS_LICENCE = "NOAA NCEP model output, public domain (U.S. Government work)"

ICON_PATH = "https://opendata.dwd.de/weather/nwp/icon-eu/grib"
ICON_RUN_HOUR = "00"
#: the first run date to accept when looking for a complete run on the server
ICON_FIRST_DATE = "20261203"
ICON_T_LEVELS = (72, 73, 74)
ICON_HHL_LEVELS = (72, 73, 74, 75)
ICON_NLEV = 75
ICON_UUID = "f4e27f3af03da229299dca84d11c2e40"
#: 10 deg x 16 deg over the Alps at 0.0625 deg -> 161 x 257 points
ICON_BOX = (44.0, 2.0, 54.0, 18.0)
ICON_LICENCE = "Deutscher Wetterdienst, CC BY 4.0"

SYNTH_LICENCE = "synthetic, ECMWF (Apache-2.0)"

# --------------------------------------------------------------------------------------
# synthetic input
# --------------------------------------------------------------------------------------

#: Ni, Nj, latitude of the first grid point, latitude of the last one, longitude of the
#: first grid point, longitude of the last one: 2 deg over western Europe
SYNTH_GRID = (9, 7, 60.0, 48.0, -10.0, 6.0)
SYNTH_NI, SYNTH_NJ = SYNTH_GRID[0], SYNTH_GRID[1]
SYNTH_DATE = 20_261_203

#: half levels, from the top of the model to the surface; p = A + B * ps
HYBRID_PRESSURE_A = (0.0, 15.0, 110.0, 420.0, 1400.0, 0.0)  # Pa
HYBRID_PRESSURE_B = (0.0, 0.0125, 0.0625, 0.2125, 0.5375, 1.0)

#: half levels, from the top of the model to the surface; z = A + B * orog
HYBRID_HEIGHT_A = (22_000.0, 12_000.0, 6_000.0, 2_000.0, 300.0, 0.0)  # m
HYBRID_HEIGHT_B = (0.0, 0.05, 0.20, 0.55, 0.88, 1.0)

#: surface pressure [Pa] and mean orography [m] used to shape the synthetic temperatures
SYNTH_PS = 101_325.0
SYNTH_OROG = 400.0

#: height of the ICON interfaces used by the synthetic fallback, top -> surface [m]
SYNTH_ICON_HEIGHTS = (900.0, 700.0, 520.0, 300.0)
SYNTH_ICON_UUID = "0123456789abcdef0123456789abcdef"


@dataclass
class Block:
    """One cropped message: the handle to write and the block of values it came from."""

    handle: int
    source: Path
    lats: np.ndarray
    lons: np.ndarray
    values: np.ndarray
    box: tuple[float, float, float, float]


@dataclass
class Output:
    """One file written by this script."""

    name: str
    path: Path
    level_type: str
    synthetic: bool
    licence: str
    source: str = ""
    keys: list[dict] = field(default_factory=list)
    blocks: list[Block] = field(default_factory=list)
    size: int = 0


# --------------------------------------------------------------------------------------
# eccodes helpers
# --------------------------------------------------------------------------------------


def get(handle: int, key: str, default=None):
    """Value of ``key``, or ``default`` when the message does not have it."""
    try:
        return eccodes.codes_get(handle, key)
    except Exception:
        return default


def get_array(handle: int, key: str) -> np.ndarray | None:
    """Array value of ``key``, or ``None`` when the message does not have it."""
    try:
        return np.asarray(eccodes.codes_get_array(handle, key), dtype=np.float64)
    except Exception:
        return None


def as_int(value) -> int | None:
    """``value`` as an int; coded keys come back as strings (``"sfc"``, ``"104"``)."""
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def describe(handle: int) -> dict:
    """The metadata of one message, for the summary and the checks."""
    info = {
        key: get(handle, key)
        for key in (
            "param",
            "shortName",
            "units",
            "typeOfLevel",
            "level",
            "NV",
            "typeOfFirstFixedSurface",
            "scaleFactorOfFirstFixedSurface",
            "scaledValueOfFirstFixedSurface",
            "typeOfSecondFixedSurface",
            "scaledValueOfSecondFixedSurface",
            "nlev",
            "numberOfVGridUsed",
            "uuidOfVGrid",
            "genVertHeightCoords",
            "centre",
        )
    }
    info["Ni"] = get(handle, "Ni")
    info["Nj"] = get(handle, "Nj")
    pv = get_array(handle, "pv")
    info["pv"] = None if pv is None else np.round(pv, 9)
    return info


def read(path: Path) -> list[tuple[int, dict]]:
    """Every message of a GRIB file with its metadata; the caller releases the handles."""
    out = []
    with open(path, "rb") as handle:
        while True:
            message = eccodes.codes_new_from_file(handle, eccodes.CODES_PRODUCT_GRIB)
            if message is None:
                break
            out.append((message, describe(message)))
    return out


def keys_of(path: Path) -> list[dict]:
    """The metadata of every message of a file, with the handles released again."""
    found = read(path)
    keys = [info for _, info in found]
    release([handle for handle, _ in found])
    return keys


def read_one(path: Path) -> int:
    """The first message of a GRIB file (the caller releases it)."""
    with open(path, "rb") as handle:
        message = eccodes.codes_grib_new_from_file(handle)
    if message is None:
        raise RuntimeError(f"{path} does not contain a GRIB message")
    return message


def release(messages: list[int]) -> None:
    for message in messages:
        eccodes.codes_release(message)


def write(messages: list[int], target: Path) -> int:
    """Write ``messages`` to ``target`` (releasing them) and return the size in bytes."""
    target.parent.mkdir(parents=True, exist_ok=True)
    with open(target, "wb") as handle:
        for message in messages:
            eccodes.codes_write(message, handle)
            eccodes.codes_release(message)
    return target.stat().st_size


def new_message(short_name: str, *, centre: str | None = None, grid=SYNTH_GRID) -> int:
    """A synthetic GRIB2 message on a small regular lat-lon grid."""
    ni, nj, lat1, lat2, lon1, lon2 = grid
    message = eccodes.codes_grib_new_from_samples("regular_ll_sfc_grib2.tmpl")
    eccodes.codes_set(message, "Ni", ni)
    eccodes.codes_set(message, "Nj", nj)
    eccodes.codes_set(message, "latitudeOfFirstGridPointInDegrees", lat1)
    eccodes.codes_set(message, "latitudeOfLastGridPointInDegrees", lat2)
    eccodes.codes_set(message, "longitudeOfFirstGridPointInDegrees", lon1)
    eccodes.codes_set(message, "longitudeOfLastGridPointInDegrees", lon2)
    eccodes.codes_set(message, "iDirectionIncrementInDegrees", abs(lon2 - lon1) / (ni - 1))
    eccodes.codes_set(message, "jDirectionIncrementInDegrees", abs(lat2 - lat1) / (nj - 1))
    eccodes.codes_set(message, "dataDate", SYNTH_DATE)
    if centre is not None:
        eccodes.codes_set(message, "centre", centre)
    eccodes.codes_set(message, "shortName", short_name)
    return message


def set_coefficients(message: int, pv: list[float]) -> None:
    """Attach a half-level coefficient table to a message (``NV`` follows from its length)."""
    eccodes.codes_set(message, "NV", len(pv))
    eccodes.codes_set_array(message, "pv", np.asarray(pv, dtype=np.float64))


def set_icon_grid_keys(message: int, uuid: str) -> None:
    """The ``generalVertical`` metadata that comes with ``NV = 6``."""
    eccodes.codes_set(message, "genVertHeightCoords", 1)
    eccodes.codes_set(message, "nlev", ICON_NLEV)
    eccodes.codes_set(message, "numberOfVGridUsed", 4)
    eccodes.codes_set(message, "uuidOfVGrid", uuid)


def pattern(amplitude: float) -> np.ndarray:
    """A deterministic non-constant pattern on the synthetic grid, to avoid trivial fields."""
    lat = np.linspace(SYNTH_GRID[2], SYNTH_GRID[3], SYNTH_NJ)[:, None]
    lon = np.linspace(SYNTH_GRID[4], SYNTH_GRID[5], SYNTH_NI)[None, :]
    return amplitude * np.sin(np.radians(3.0 * lat)) * np.cos(np.radians(2.0 * lon))


def standard_atmosphere(height: np.ndarray) -> np.ndarray:
    """Temperature [K] of the U.S. Standard Atmosphere (1976) at a geometric height [m].

    Used to give the synthetic files temperatures that look like a real atmosphere, so that
    no level ends up with a value that a test would have to special-case.
    """
    z = np.clip(np.asarray(height, dtype=np.float64), 0.0, 47_000.0)
    temperature = np.where(z <= 11_000.0, 288.15 - 0.0065 * z, 216.65)
    above = 216.65 + (z - 20_000.0) / 1000.0
    return np.where(z > 20_000.0, above, temperature)


def height_from_pressure(pressure: np.ndarray | float) -> np.ndarray | float:
    """Approximate geometric height [m] of a pressure [Pa] in the lower standard atmosphere."""
    z = 44_330.0 * (1.0 - np.clip(np.asarray(pressure, dtype=np.float64) / SYNTH_PS, 1e-6, 2.0) ** 0.1903)
    return float(z) if z.ndim == 0 else z


def box_text(box: tuple[float, float, float, float]) -> str:
    south, west, north, east = box
    return f"{south:g}-{north:g}N {west:g}-{east:g}E"


# --------------------------------------------------------------------------------------
# cropping a regular lat-lon message
# --------------------------------------------------------------------------------------


def grid_block(
    handle: int, box: tuple[float, float, float, float]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Rows, columns, row latitudes and column longitudes of ``box`` in a lat-lon message."""
    south, west, north, east = box
    ni, nj = get(handle, "Ni"), get(handle, "Nj")
    if get(handle, "gridDefinitionTemplateNumber") != 0 or get(handle, "numberOfDataPoints") != ni * nj:
        raise RuntimeError(
            f"cannot crop grid '{get(handle, 'gridDefinitionDescription')}', only regular lat-lon is supported"
        )
    for key in ("iScansNegatively", "iScansNested"):
        if get(handle, key, 0):
            raise RuntimeError(f"cannot crop a message with {key} = 1")

    latitudes = get_array(handle, "latitudes")
    longitudes = get_array(handle, "longitudes")
    row_lats = latitudes.reshape(nj, ni)[:, 0]
    col_lons = longitudes.reshape(nj, ni)[0, :]
    if not np.allclose(latitudes.reshape(nj, ni), row_lats[:, None], atol=1e-9):
        raise RuntimeError("latitudes are not constant along a row")
    if not np.allclose(longitudes.reshape(nj, ni) % 360, col_lons[None, :] % 360, atol=1e-9):
        raise RuntimeError("longitudes are not constant along a column")

    rows = np.flatnonzero((row_lats >= south - 1e-9) & (row_lats <= north + 1e-9))
    cols = np.flatnonzero(((col_lons - west) % 360) <= (east - west) + 1e-9)
    if len(rows) < 2 or len(cols) < 2:
        raise RuntimeError(f"box {box_text(box)} contains only {len(rows)} x {len(cols)} grid points")
    if (rows != np.arange(rows[0], rows[-1] + 1)).any() or (cols != np.arange(cols[0], cols[-1] + 1)).any():
        raise RuntimeError(f"box {box_text(box)} is not a contiguous block of the grid (it may cross the antimeridian)")
    return rows, cols, row_lats, col_lons


def crop(handle: int, box: tuple[float, float, float, float], source: Path) -> Block:
    """Crop a regular lat-lon message to ``box`` = (south, west, north, east) [deg].

    Everything but section 3 (the grid) and the values is inherited from the source
    message, so the level type, the scaled fixed surfaces, ``NV``, ``pv`` and the vertical
    grid keys of the real data are kept exactly as the centre wrote them.
    """
    ni, nj = get(handle, "Ni"), get(handle, "Nj")
    rows, cols, row_lats, col_lons = grid_block(handle, box)
    values = np.asarray(eccodes.codes_get_values(handle), dtype=np.float64).reshape(nj, ni)
    block = values[np.ix_(rows, cols)]

    out = eccodes.codes_clone(handle)
    try:
        eccodes.codes_set(out, "Ni", int(len(cols)))
        eccodes.codes_set(out, "Nj", int(len(rows)))
        eccodes.codes_set(out, "latitudeOfFirstGridPointInDegrees", float(row_lats[rows[0]]))
        eccodes.codes_set(out, "latitudeOfLastGridPointInDegrees", float(row_lats[rows[-1]]))
        eccodes.codes_set(out, "longitudeOfFirstGridPointInDegrees", float(col_lons[cols[0]]))
        eccodes.codes_set(out, "longitudeOfLastGridPointInDegrees", float(col_lons[cols[-1]]))
        eccodes.codes_set_values(out, block.flatten())
    except Exception:
        eccodes.codes_release(out)
        raise
    return Block(handle=out, source=source, lats=row_lats[rows], lons=col_lons[cols], values=block, box=box)


# --------------------------------------------------------------------------------------
# downloads
# --------------------------------------------------------------------------------------


class SourceUnavailable(RuntimeError):
    """A remote input could not be fetched."""


def download(url: str, target: Path) -> Path:
    """Fetch ``url`` into ``target``, aborting early when it is unexpectedly large."""
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "earthkit-meteo test data builder"})
    total = 0
    try:
        with urllib.request.urlopen(request, timeout=TIMEOUT) as response, open(partial, "wb") as out:
            while True:
                block = response.read(1 << 16)
                if not block:
                    break
                total += len(block)
                if total > MAX_DOWNLOAD_BYTES:
                    raise SourceUnavailable(f"{url}: more than {MAX_DOWNLOAD_BYTES} bytes, aborted")
                out.write(block)
    except SourceUnavailable:
        partial.unlink(missing_ok=True)
        raise
    except (urllib.error.URLError, OSError) as error:
        partial.unlink(missing_ok=True)
        raise SourceUnavailable(f"{url}: {error}") from error
    partial.replace(target)
    return target


def raw(cache: Path, name: str, url: str, offline: bool) -> Path:
    """The cached, unbzip2'd GRIB file downloaded from ``url``."""
    target = cache / name
    if target.exists() and target.stat().st_size > 0:
        return target
    if offline:
        raise SourceUnavailable(f"{name} is not cached and --offline was given")
    if url.endswith(".bz2"):
        packed = download(url, cache / (name + ".bz2"))
        target.write_bytes(bz2.decompress(packed.read_bytes()))
        packed.unlink()
    else:
        download(url, target)
    if target.read_bytes()[:4] != b"GRIB":
        target.unlink(missing_ok=True)
        raise SourceUnavailable(f"{url} did not return a GRIB file")
    return target


def html(url: str, name: str, cache: Path, offline: bool) -> str:
    """A cached directory listing."""
    target = raw_text(cache, name, url, offline)
    return target.read_text(encoding="utf-8", errors="replace")


def raw_text(cache: Path, name: str, url: str, offline: bool) -> Path:
    target = cache / name
    if target.exists() and target.stat().st_size > 0:
        return target
    if offline:
        raise SourceUnavailable(f"{name} is not cached and --offline was given")
    return download(url, target)


# --------------------------------------------------------------------------------------
# hybridPressure (119) and hybridHeight (118): synthetic
# --------------------------------------------------------------------------------------


def hybrid_pressure(output: Path) -> Output:
    """T on GRIB2 level type 119 with pv, plus the surface pressure it needs."""
    out = Output(
        name="parametric_hybrid_pressure_119.grib2",
        path=output / "parametric_hybrid_pressure_119.grib2",
        level_type="hybridPressure",
        synthetic=True,
        licence=SYNTH_LICENCE,
        source=f"synthetic: built with ecCodes from regular_ll_sfc_grib2.tmpl, {SYNTH_NI} x {SYNTH_NJ} grid points",
    )
    pv = list(HYBRID_PRESSURE_A) + list(HYBRID_PRESSURE_B)
    halves = np.asarray(HYBRID_PRESSURE_A) + np.asarray(HYBRID_PRESSURE_B) * SYNTH_PS
    full = 0.5 * (halves[:-1] + halves[1:])
    bases = standard_atmosphere(height_from_pressure(full))

    messages = []
    for index in range(len(full)):
        message = new_message("t")
        eccodes.codes_set(message, "typeOfLevel", "hybridPressure")
        eccodes.codes_set(message, "level", index + 1)
        set_coefficients(message, pv)
        eccodes.codes_set_values(message, (bases[index] + pattern(1.5)).flatten())
        messages.append(message)

    message = new_message("sp")
    eccodes.codes_set(message, "typeOfLevel", "surface")
    eccodes.codes_set(message, "level", 0)
    eccodes.codes_set_values(message, (SYNTH_PS + pattern(400.0)).flatten())
    messages.append(message)

    out.size = write(messages, out.path)
    out.keys = keys_of(out.path)
    return out


def hybrid_height(output: Path) -> Output:
    """T on GRIB2 level type 118 with pv (A [m], B), plus the orography it needs."""
    out = Output(
        name="parametric_hybrid_height_118.grib2",
        path=output / "parametric_hybrid_height_118.grib2",
        level_type="hybridHeight",
        synthetic=True,
        licence=SYNTH_LICENCE,
        source=f"synthetic: built with ecCodes from regular_ll_sfc_grib2.tmpl, {SYNTH_NI} x {SYNTH_NJ} grid points",
    )
    pv = list(HYBRID_HEIGHT_A) + list(HYBRID_HEIGHT_B)
    halves = np.asarray(HYBRID_HEIGHT_A) + np.asarray(HYBRID_HEIGHT_B) * SYNTH_OROG
    full = 0.5 * (halves[:-1] + halves[1:])
    bases = standard_atmosphere(full)

    messages = []
    for index in range(len(full)):
        message = new_message("t")
        eccodes.codes_set(message, "typeOfLevel", "hybridHeight")
        eccodes.codes_set(message, "level", index + 1)
        set_coefficients(message, pv)
        eccodes.codes_set_values(message, (bases[index] + pattern(1.5)).flatten())
        messages.append(message)

    message = new_message("orog")
    eccodes.codes_set(message, "typeOfLevel", "surface")
    eccodes.codes_set(message, "level", 0)
    # a smooth ridge between 100 m and 650 m
    eccodes.codes_set_values(message, (SYNTH_OROG - 300.0 + np.abs(pattern(550.0))).flatten())
    messages.append(message)

    out.size = write(messages, out.path)
    out.keys = keys_of(out.path)
    return out


# --------------------------------------------------------------------------------------
# sigma (104): real NOAA GFS
# --------------------------------------------------------------------------------------


def gfs_cycles() -> list[str]:
    """The GFS cycles to try: the pinned one first, then the most recent days."""
    cycles = [GFS_CYCLE]
    for delta in range(0, 4):
        day = (date.today() - timedelta(days=delta)).strftime("%Y%m%d")
        for hour in ("12", "00", "18", "06"):
            if (cycle := f"{day}/{hour}") not in cycles:
                cycles.append(cycle)
    return cycles


def gfs_inputs(cache: Path, offline: bool) -> tuple[str, list[Path], list[str]]:
    """The cached raw GFS messages: t on the 0.995 sigma level and PRES on the surface."""
    marker = cache / "gfs-cycle.txt"
    cycles = gfs_cycles()
    if marker.exists() and (pinned := marker.read_text().strip()):
        cycles = [pinned] + [cycle for cycle in cycles if cycle != pinned]

    errors = []
    for cycle in cycles:
        day, hour = cycle.split("/")
        urls = [
            f"{GFS_FILTER}?file=gfs.t{hour}z.pgrb2.0p25.f000&dir=%2Fgfs.{day}%2F{hour}%2Fatmos"
            "&var_TMP=on&lev_0.995_sigma_level=on",
            f"{GFS_FILTER}?file=gfs.t{hour}z.pgrb2.0p25.f000&dir=%2Fgfs.{day}%2F{hour}%2Fatmos"
            "&var_PRES=on&lev_surface=on",
        ]
        try:
            paths = [
                raw(cache, f"gfs_{day}{hour}_tmp_sigma.grib2", urls[0], offline),
                raw(cache, f"gfs_{day}{hour}_pres_surface.grib2", urls[1], offline),
            ]
        except SourceUnavailable as error:
            # a cycle that is no longer on the server must not stay pinned in the cache
            if marker.exists() and marker.read_text().strip() == cycle:
                marker.unlink()
            errors.append(f"{cycle}: {str(error).splitlines()[0]}")
            continue
        cache.mkdir(parents=True, exist_ok=True)
        marker.write_text(cycle)
        return cycle, paths, urls
    raise SourceUnavailable(
        "no GFS cycle could be fetched: "
        + "; ".join(errors[:3])
        + (f" (+{len(errors) - 3} more cycles)" if len(errors) > 3 else "")
    )


def sigma_gfs(output: Path, cache: Path, offline: bool) -> Output:
    """T on a real NOAA GFS sigma level (GRIB2 104), plus the real surface pressure."""
    try:
        cycle, paths, urls = gfs_inputs(cache, offline)
    except SourceUnavailable as error:
        print(f"  GFS unavailable ({error}); writing a SYNTHETIC sigma file instead")
        return synthetic_sigma(output, reason=str(error))

    out = Output(
        name="parametric_sigma_gfs.grib2",
        path=output / "parametric_sigma_gfs.grib2",
        level_type="sigma",
        synthetic=False,
        licence=GFS_LICENCE,
        source=(
            f"NOAA GFS 0.25 deg analysis, cycle {cycle} (f000), via the NOMADS grib filter: "
            f"{urls[0]} and {urls[1]}; cropped to {box_text(GFS_BOX)}; raw messages cached in {cache}"
        ),
    )
    blocks = []
    for path in paths:
        message = read_one(path)
        try:
            blocks.append(crop(message, GFS_BOX, path))
        finally:
            eccodes.codes_release(message)
    out.size = write([block.handle for block in blocks], out.path)
    out.blocks = blocks
    out.keys = keys_of(out.path)
    return out


def synthetic_sigma(output: Path, reason: str) -> Output:
    """Fallback for the sigma file, with the same GRIB keys as the GFS messages."""
    out = Output(
        name="parametric_sigma_gfs.grib2",
        path=output / "parametric_sigma_gfs.grib2",
        level_type="sigma",
        synthetic=True,
        licence=SYNTH_LICENCE,
        source=f"SYNTHETIC replacement for the GFS file, it was not reachable ({reason})",
    )
    messages = []
    # one sigma level only, like the real GFS file: ecCodes reports a sigma level as its
    # ROUNDED value, so several levels would all be printed as level = 1
    for sigma in (GFS_SIGMA,):
        message = new_message("t")
        eccodes.codes_set(message, "typeOfLevel", "sigma")
        # like NCEP: NV = 0, the sigma value only in the scaled first fixed surface
        eccodes.codes_set(message, "scaleFactorOfFirstFixedSurface", GFS_SIGMA_SCALE_FACTOR)
        eccodes.codes_set(message, "scaledValueOfFirstFixedSurface", int(round(sigma * 10**GFS_SIGMA_SCALE_FACTOR)))
        base = float(standard_atmosphere(height_from_pressure(sigma * SYNTH_PS)))
        eccodes.codes_set_values(message, (base + pattern(1.5)).flatten())
        messages.append(message)

    message = new_message("sp")
    eccodes.codes_set(message, "typeOfLevel", "surface")
    eccodes.codes_set(message, "level", 0)
    eccodes.codes_set_values(message, (SYNTH_PS + pattern(400.0)).flatten())
    messages.append(message)

    out.size = write(messages, out.path)
    out.keys = keys_of(out.path)
    return out


# --------------------------------------------------------------------------------------
# generalVerticalLayer / generalVertical (150): real DWD ICON-EU
# --------------------------------------------------------------------------------------


def icon_run(cache: Path, offline: bool) -> str:
    """The ICON-EU initialisation (``yyyymmddhh``) to use: a complete run, newest first."""
    marker = cache / "icon-run.txt"
    if marker.exists() and (pinned := marker.read_text().strip()):
        return pinned

    url = f"{ICON_PATH}/{ICON_RUN_HOUR}/t/"
    text = html(url, "icon-eu_t_listing.html", cache, offline)
    runs: dict[str, set[int]] = {}
    for run, step, level in re.findall(r"model-level_(\d{10})_(\d{3})_(\d+)_T\.grib2\.bz2", text):
        if step == "000" and run >= ICON_FIRST_DATE:
            runs.setdefault(run, set()).add(int(level))
    usable = sorted(run for run, levels in runs.items() if set(ICON_T_LEVELS) <= levels)
    if not usable:
        raise SourceUnavailable(f"{url} has no complete run of model levels {list(ICON_T_LEVELS)}")
    cache.mkdir(parents=True, exist_ok=True)
    marker.write_text(usable[-1])
    return usable[-1]


def icon(output: Path, cache: Path, offline: bool) -> tuple[Output, Output]:
    """Real DWD ICON-EU t on generalVerticalLayer and the HHL interfaces that bound them."""
    names = (
        Output(
            name="parametric_icon_t_gvl.grib2",
            path=output / "parametric_icon_t_gvl.grib2",
            level_type="generalVerticalLayer",
            synthetic=False,
            licence=ICON_LICENCE,
        ),
        Output(
            name="parametric_icon_hhl.grib2",
            path=output / "parametric_icon_hhl.grib2",
            level_type="generalVertical",
            synthetic=False,
            licence=ICON_LICENCE,
        ),
    )
    t, hhl = names
    try:
        run = icon_run(cache, offline)
        wanted = [
            [
                (
                    f"icon_{run}_000_{level}_T.grib2",
                    f"{ICON_PATH}/{ICON_RUN_HOUR}/t/icon-eu_europe_regular-lat-lon_model-level_{run}_000_{level}_T.grib2.bz2",
                )
                for level in ICON_T_LEVELS
            ],
            [
                (
                    f"icon_{run}_{level}_HHL.grib2",
                    f"{ICON_PATH}/{ICON_RUN_HOUR}/hhl/icon-eu_europe_regular-lat-lon_time-invariant_{run}_{level}_HHL.grib2.bz2",
                )
                for level in ICON_HHL_LEVELS
            ],
        ]
        sources = [[raw(cache, name, url, offline) for name, url in group] for group in wanted]
    except SourceUnavailable as error:
        print(f"  DWD ICON unavailable ({error}); writing SYNTHETIC ICON files instead")
        (cache / "icon-run.txt").unlink(missing_ok=True)
        return icon_synthetic(t, hhl, reason=str(error))

    for out, paths, urls, kind in (
        (t, sources[0], wanted[0], "model-level"),
        (hhl, sources[1], wanted[1], "time-invariant"),
    ):
        out.source = (
            f"DWD ICON-EU run {run} ({kind}): "
            + ", ".join(url for _, url in urls)
            + f"; cropped to {box_text(ICON_BOX)}; raw messages cached in {cache}"
        )
        blocks = []
        for path in paths:
            message = read_one(path)
            try:
                blocks.append(crop(message, ICON_BOX, path))
            finally:
                eccodes.codes_release(message)
        out.size = write([block.handle for block in blocks], out.path)
        out.blocks = blocks
        out.keys = keys_of(out.path)
    return t, hhl


def icon_synthetic(t: Output, hhl: Output, reason: str) -> tuple[Output, Output]:
    """Fallback for the two ICON files: same level types and vertical grid keys.

    The heights are made up and ``uuidOfVGrid`` is not the DWD one. This only keeps the file
    set complete when opendata.dwd.de cannot be reached; the DWD data is the real test case.
    """
    t.synthetic = hhl.synthetic = True
    t.source = hhl.source = f"SYNTHETIC replacement for the DWD ICON files, they were not reachable ({reason})"

    messages = []
    for index, level in enumerate(ICON_T_LEVELS):
        message = new_message("t")
        eccodes.codes_set(message, "typeOfLevel", "generalVerticalLayer")
        eccodes.codes_set(message, "level", level)
        set_icon_grid_keys(message, SYNTH_ICON_UUID)
        # a layer is bounded below by the next interface: typeOfSecondFixedSurface 150, index level + 1
        eccodes.codes_set(message, "scaledValueOfSecondFixedSurface", level + 1)
        interface = 0.5 * (SYNTH_ICON_HEIGHTS[index] + SYNTH_ICON_HEIGHTS[index + 1])
        base = float(standard_atmosphere(interface))
        eccodes.codes_set_values(message, (base + pattern(1.5)).flatten())
        messages.append(message)
    t.size = write(messages, t.path)
    t.keys = keys_of(t.path)

    messages = []
    for level, height in zip(ICON_HHL_LEVELS, SYNTH_ICON_HEIGHTS):
        # "HHL" is a DWD local parameter: with centre=edzw ecCodes maps it to param 500007
        message = new_message("HHL", centre="edzw")
        eccodes.codes_set(message, "typeOfLevel", "generalVertical")
        eccodes.codes_set(message, "level", level)
        set_icon_grid_keys(message, SYNTH_ICON_UUID)
        # a smooth terrain under the flat interface height
        eccodes.codes_set_values(message, (height - 100.0 + np.abs(pattern(100.0))).flatten())
        messages.append(message)
    hhl.size = write(messages, hhl.path)
    hhl.keys = keys_of(hhl.path)
    return t, hhl


# --------------------------------------------------------------------------------------
# checks
# --------------------------------------------------------------------------------------


def check_structure(out: Output) -> list[str]:
    """The file parses, is small enough and has the messages the builder wrote."""
    problems = []
    if not out.path.exists():
        return [f"{out.name}: not written"]
    if out.size > MAX_FILE_BYTES:
        problems.append(f"{out.name}: {out.size:,} bytes, limit is {MAX_FILE_BYTES:,}")

    found = read(out.path)
    keys = [info for _, info in found]
    if len(keys) != len(out.keys):
        problems.append(f"{out.name}: {len(keys)} messages, expected {len(out.keys)}")
    for index, (want, got) in enumerate(zip(out.keys, keys)):
        for key in ("typeOfLevel", "level", "NV", "param", "shortName", "Ni", "Nj"):
            if want.get(key) != got.get(key):
                problems.append(f"{out.name}: message {index}: {key} = {got.get(key)}, expected {want.get(key)}")
    release([handle for handle, _ in found])

    parametric = [info for info in out.keys if info["typeOfLevel"] != "surface"]
    if not parametric:
        problems.append(f"{out.name}: no message on {out.level_type} levels")
    if {info["typeOfLevel"] for info in parametric} != {out.level_type}:
        problems.append(
            f"{out.name}: level types {[info['typeOfLevel'] for info in parametric]}, expected {out.level_type}"
        )
    # all the messages on parametric levels share the same vertical grid definition
    for key in ("typeOfFirstFixedSurface", "nlev", "uuidOfVGrid", "centre"):
        values = {info.get(key) for info in parametric if info.get(key) is not None}
        if len(values) > 1:
            problems.append(f"{out.name}: {key} differs between messages: {sorted(map(str, values))}")
    tables = {tuple(info["pv"]) for info in out.keys if info["pv"] is not None}
    if len(tables) > 1:
        problems.append(f"{out.name}: the messages carry different pv tables")
    # no trivially constant field
    for info in out.keys:
        if info["NV"] is None:
            problems.append(f"{out.name}: level={info['level']} has no NV")
    if out.synthetic:
        found = read(out.path)
        for handle, info in found:
            values = np.asarray(eccodes.codes_get_values(handle))
            if values.min() == values.max():
                problems.append(f"{out.name}: level={info['level']} ({info['shortName']}) is a constant field")
        release([handle for handle, _ in found])
    return problems


def check_levels(out: Output, levels: list[int]) -> list[str]:
    """The full level indices (or interface indices) of a file."""
    found = [info["level"] for info in out.keys if info["typeOfLevel"] != "surface"]
    if found != levels:
        return [f"{out.name}: levels {found}, expected {levels}"]
    return []


def check_coefficients(out: Output, pv: list[float]) -> list[str]:
    """The pv table of a hybrid-type file, and the level indices it implies."""
    problems = []
    for info in out.keys:
        if info["typeOfLevel"] == "surface":
            continue
        table = None if info["pv"] is None else list(info["pv"])
        if table is None or len(table) != len(pv):
            found = 0 if table is None else len(table)
            problems.append(f"{out.name}: level={info['level']} has {found} coefficients, expected {len(pv)}")
        elif not np.allclose(table, pv, rtol=0, atol=1e-6):
            problems.append(f"{out.name}: level={info['level']} pv differs from the table it was written with")
        if info["NV"] != len(pv):
            problems.append(f"{out.name}: level={info['level']} NV = {info['NV']}, expected {len(pv)}")
    return problems


def check_crop(out: Output, tolerance: float = 1e-4) -> list[str]:
    """Every cropped message must be the block of values it was made from, on the right grid."""
    if not out.blocks:
        return []
    problems = []
    found = read(out.path)
    if len(found) != len(out.blocks):
        return [f"{out.name}: {len(found)} messages for {len(out.blocks)} crops"]
    for (handle, info), block in zip(found, out.blocks):
        ni, nj = info["Ni"], info["Nj"]
        lats = get_array(handle, "latitudes")
        lons = get_array(handle, "longitudes")
        values = np.asarray(eccodes.codes_get_values(handle), dtype=np.float64).reshape(nj, ni)
        label = f"{out.name}: level={info['level']} ({info['shortName']})"
        if lats is None or lons is None:
            problems.append(f"{label}: no grid")
            continue
        got_lats, got_lons = lats.reshape(nj, ni)[:, 0], lons.reshape(nj, ni)[0, :]
        if got_lats.shape != block.lats.shape or not np.allclose(got_lats, block.lats, atol=1e-6):
            problems.append(f"{label}: latitudes are not the cropped block")
        if got_lons.shape != block.lons.shape or not np.allclose(got_lons % 360, block.lons % 360, atol=1e-6):
            problems.append(f"{label}: longitudes are not the cropped block")
        south, west, north, east = block.box
        if not (south - 1e-6 <= got_lats.min() and got_lats.max() <= north + 1e-6):
            problems.append(f"{label}: latitudes {got_lats.min()}-{got_lats.max()} outside {box_text(block.box)}")
        if values.shape != block.values.shape:
            problems.append(f"{label}: {values.shape} != {block.values.shape}")
            continue
        error = float(np.max(np.abs(values - block.values) / np.maximum(1.0, np.abs(block.values))))
        print(f"      {label}: {nj} x {ni} points, max relative repacking error {error:.3g}")
        if error > tolerance:
            problems.append(f"{label}: values differ from the source by {error:g} (limit {tolerance:g})")
    release([handle for handle, _ in found])
    return problems


def check_icon(out: Output, levels: list[int]) -> list[str]:
    """The ICON files: layer interfaces, vertical grid keys and decreasing interface heights."""
    problems = check_levels(out, levels)
    for info in out.keys:
        if as_int(info["NV"]) != 6:
            problems.append(f"{out.name}: level={info['level']} NV = {info['NV']}, expected 6")
        if float(info.get("nlev") or 0) != ICON_NLEV:
            problems.append(f"{out.name}: level={info['level']} nlev = {info.get('nlev')}, expected {ICON_NLEV}")
        if info.get("genVertHeightCoords") != 1:
            problems.append(
                f"{out.name}: level={info['level']} genVertHeightCoords = {info.get('genVertHeightCoords')}"
            )
        if not out.synthetic and info.get("uuidOfVGrid") != ICON_UUID:
            problems.append(f"{out.name}: level={info['level']} unexpected uuidOfVGrid {info.get('uuidOfVGrid')}")
        if out.level_type == "generalVerticalLayer":
            if (
                as_int(info["typeOfSecondFixedSurface"]) != 150
                or as_int(info["scaledValueOfSecondFixedSurface"]) != as_int(info["level"]) + 1
            ):
                problems.append(f"{out.name}: layer {info['level']} bottom interface is not {info['level'] + 1}")
    if out.level_type == "generalVertical":
        found = read(out.path)
        heights = [
            np.asarray(eccodes.codes_get_values(handle), dtype=np.float64).reshape(info["Nj"], info["Ni"])
            for handle, info in found
        ]
        release([handle for handle, _ in found])
        # the interfaces are terrain following: every column must go down with the level index
        if len(heights) > 1 and not all((upper > lower).all() for upper, lower in zip(heights[:-1], heights[1:])):
            problems.append(f"{out.name}: the interface heights do not decrease with the level index")
    return problems


def check_sigma(out: Output) -> list[str]:
    """The sigma value must survive the crop, and it is not the rounded ``level``."""
    problems = []
    sigma = [info for info in out.keys if info["typeOfLevel"] == "sigma"]
    if not sigma:
        return [f"{out.name}: no message on sigma levels"]
    if not [info for info in out.keys if info["typeOfLevel"] == "surface"]:
        problems.append(f"{out.name}: no surface pressure field")
    for info in sigma:
        if as_int(info["typeOfFirstFixedSurface"]) != 104:
            stype = info["typeOfFirstFixedSurface"]
            problems.append(f"{out.name}: level={info['level']} typeOfFirstFixedSurface = {stype}, expected 104")
        scale = as_int(info["scaleFactorOfFirstFixedSurface"])
        scaled = as_int(info["scaledValueOfFirstFixedSurface"])
        value = scaled / 10**scale
        if out.synthetic:
            continue
        if abs(value - GFS_SIGMA) > 1e-9:
            problems.append(f"{out.name}: sigma = {value} from {scaled} / 10**{scale}, expected {GFS_SIGMA}")
        if as_int(info["level"]) == value:
            problems.append(f"{out.name}: sigma = {value}: level is not rounded, this file does not test the rounding")
        if as_int(info["NV"]) != 0:
            problems.append(
                f"{out.name}: level={info['level']} NV = {info['NV']}, expected 0 (NCEP writes no coefficients)"
            )
    return problems


# --------------------------------------------------------------------------------------
# main
# --------------------------------------------------------------------------------------


def build(output: Path, cache: Path, offline: bool) -> list[Output]:
    cache.mkdir(parents=True, exist_ok=True)
    output.mkdir(parents=True, exist_ok=True)
    outs = [hybrid_pressure(output), hybrid_height(output), sigma_gfs(output, cache, offline)]
    outs.extend(icon(output, cache, offline))
    return outs


def report(outs: list[Output]) -> list[str]:
    problems: list[str] = []
    print(f"\n{'file':40s} {'bytes':>9s}  {'typeOfLevel':20s} {'levels':18s} {'NV':>4s}  source")
    for out in outs:
        if not out.keys:
            problems.append(f"{out.name}: empty")
            continue
        levels = ",".join(str(info["level"]) for info in out.keys)
        kind = "SYNTHETIC" if out.synthetic else "real"
        print(f"{out.name:40s} {out.size:9,d}  {out.level_type:20s} {levels:18s} {str(out.keys[0]['NV']):>4s}  {kind}")
        problems += check_structure(out)
        problems += check_crop(out)
        if out.name.startswith("parametric_hybrid_pressure"):
            problems += check_coefficients(out, list(HYBRID_PRESSURE_A) + list(HYBRID_PRESSURE_B))
            problems += check_levels(out, list(range(1, len(HYBRID_PRESSURE_A))))
        if out.name.startswith("parametric_hybrid_height"):
            problems += check_coefficients(out, list(HYBRID_HEIGHT_A) + list(HYBRID_HEIGHT_B))
            problems += check_levels(out, list(range(1, len(HYBRID_HEIGHT_A))))
        if out.name == "parametric_sigma_gfs.grib2":
            problems += check_sigma(out)
        if out.name.startswith("parametric_icon"):
            levels = list(ICON_HHL_LEVELS) if "hhl" in out.name else list(ICON_T_LEVELS)
            problems += check_icon(out, levels)
        if out.size > MAX_FILE_BYTES:
            problems.append(f"{out.name}: {out.size:,} bytes is more than {MAX_FILE_BYTES:,}")

    print("\nsources and licences:")
    for out in outs:
        print(f"  {out.name}\n      {out.source}\n      {out.licence}")
    return problems


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog=Path(__file__).name, description="Create the parametric vertical level GRIB test files (plan task T2)."
    )
    parser.add_argument(
        "--cache-dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="where the raw downloads are kept (default: %(default)s)",
    )
    parser.add_argument(
        "--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="where the files are written (default: %(default)s)"
    )
    parser.add_argument("--offline", action="store_true", help="only use what is already in the cache")
    options = parser.parse_args(argv)

    print(f"cache:  {options.cache_dir}")
    print(f"output: {options.output_dir}")
    outs = build(options.output_dir, options.cache_dir, options.offline)
    problems = report(outs)

    for path in sorted(options.output_dir.glob("parametric_*.grib*")):
        if path.name not in {out.name for out in outs}:
            problems.append(f"{path.name} in {options.output_dir} is not produced by this script")

    if problems:
        print("\nCHECKS FAILED:")
        for problem in problems:
            print(f"  - {problem}")
        return 1
    print("\nall structural checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())
