.. _release-notes-1.4:

Version 1.4 Updates
///////////////////////


Version 1.4.0
===============

New features
+++++++++++++++++++++++

- Added CAPE/CIN functions (:pr:`163`, :pr:`241`):

  - :py:func:`~earthkit.meteo.thermo.surface_cape_cin`
  - :py:func:`~earthkit.meteo.thermo.mixed_layer_cape_cin`
  - :py:func:`~earthkit.meteo.thermo.most_unstable_cape_cin`

  They compute Convective Available Potential Energy (CAPE) and Convective Inhibition (CIN) by
  lifting a parcel from the surface, from a mixed layer or from the most unstable layer of a
  profile. The functions work with numpy arrays. The ``extra_outputs`` keyword can additionally
  return the LCL, LFC and equilibrium level, and the path of the lifted parcel, for example for
  plotting on a thermodynamic diagram. They require ``scipy``, installable with
  ``pip install "earthkit-meteo[cape]"``. See :ref:`install` for details. The computations use
  the newly added :py:attr:`~earthkit.meteo.constants.c_l` (specific heat of liquid water) constant.

- New tutorial on computing CAPE/CIN with fields and arrays: :ref:`/tutorials/thermo/cape_cin_fields_array.ipynb` (:pr:`251`)

- Added :py:func:`~earthkit.meteo.thermo.freezing_level`, which finds the highest level where a temperature
  profile drops below 0°C, and :py:func:`~earthkit.meteo.thermo.snowfall_limit`, which does the same for a
  wet-bulb temperature threshold of 1.3°C (:pr:`229`). Both functions work with xarray inputs

- Added :py:func:`~earthkit.meteo.thermo.dewpoint_from_mixing_ratio`, the inverse of
  :py:func:`~earthkit.meteo.thermo.mixing_ratio_from_dewpoint`. It works with numpy array, xarray and
  FieldList inputs (:pr:`241`)

- Added the ``sectors_start`` keyword to :py:func:`~earthkit.meteo.wind.windrose` to set the start angle of
  the direction sectors. By default the sectors remain centred on North (:pr:`234`)

- The pattern classes :py:class:`~earthkit.meteo.regimes.Patterns`, :py:class:`~earthkit.meteo.regimes.ConstantPatterns`
  and :py:class:`~earthkit.meteo.regimes.ModulatedPatterns` no longer require a grid. The ``grid`` keyword is now
  optional. For :py:class:`~earthkit.meteo.regimes.ConstantPatterns` and :py:class:`~earthkit.meteo.regimes.ModulatedPatterns`
  the shape of the patterns is inferred from the pattern data. For :py:class:`~earthkit.meteo.regimes.Patterns`
  the shape can be given with the new ``shape`` keyword or inferred from the grid.
  A grid can now also be given as a dictionary or a string, which is converted using earthkit-geo. This requires
  the optional earthkit-geo dependency, installable with ``pip install "earthkit-meteo[regimes]"``. See
  :ref:`install` for details (:pr:`200`)


Changes
+++++++++++++++++++++++

- The second return value of :py:func:`~earthkit.meteo.wind.windrose` now contains ``sectors + 1`` bin edges,
  from ``sectors_start`` to ``sectors_start + 360`` degrees. Previously the two North half-bins were merged and
  only ``sectors`` edges were returned. In the xarray implementation the edges are given along a
  ``direction_bin_edge`` dimension. Any integer number of sectors of at least 1 is now allowed (:pr:`234`, :pr:`236`)

- The coefficients of the rational formula used by default in :py:func:`~earthkit.meteo.thermo.wet_bulb_potential_temperature_from_dewpoint`
  and :py:func:`~earthkit.meteo.thermo.wet_bulb_potential_temperature_from_specific_humidity` have been refitted to
  the IFS formulation. Results differ from earlier versions and are now closer to the iterative ``newton`` method
  (:pr:`233`)

- The xarray functions now take the name and the ``long_name``, ``standard_name`` and ``units`` attributes of their
  results from the shared parameter database of earthkit-utils. Notable differences:

  - :py:func:`~earthkit.meteo.vertical.geometric_height_from_geopotential` and
    :py:func:`~earthkit.meteo.vertical.geometric_height_from_geopotential_height` now report ``standard_name="altitude"``
    instead of "geometric_height"
  - the information about the computation method and phase of the thermo functions is stored in a ``comment``
    attribute instead of ``long_name``
  - results that previously carried no metadata (e.g. ``lcl``, ``ept_from_*``, ``saturation_ept``) are now named
    and have attributes

  Internally, the metadata is set through the new ``parameters`` and ``attrs`` options, described in
  :doc:`/concepts/metadata/xarray`

- The metadata handling of FieldList results has moved to earthkit-utils. The ``earthkit.meteo.utils.param`` module
  and the ``field_ufunc`` helper have been removed; the metadata written on the returned Fields is otherwise
  unchanged

  .. note::

    The two changes above require earthkit-utils 1.1.0 or later

- :py:func:`~earthkit.meteo.vertical.extrapolate_temperature_to_pressure_levels_below_surface` and
  :py:func:`~earthkit.meteo.vertical.extrapolate_geopotential_to_pressure_levels_below_surface` now accept a list
  or a 1D array as ``target_p``, which creates a new leading dimension labelled with the target pressures.
  Previously only a DataArray or a single value was accepted


Fixes
+++++++++++++++++++++++

- Fixed :py:func:`~earthkit.meteo.wind.windrose` silently dropping samples with directions at the 0/360 degrees
  wrap-around (:pr:`236`). If all speeds are NaN, the histogram is now all NaN

- :py:func:`~earthkit.meteo.thermo.temperature_on_moist_adiabat` now computes a value with a fallback bisection
  where the default iterative method previously returned NaN or a clamped result, for example on cold upper
  moist adiabats or at pressures below about 1 hPa (:pr:`241`)
