.. _parametric-levels:

Parametric Vertical Levels
##########################

Numerical weather-prediction models usually store their fields on *parametric* vertical levels:
a level is defined by coefficients attached to the level and by a field at the surface, so that
the levels follow the orography. Neither the pressure nor the height of such a level is stored:
it is obtained from the formula of the coordinate.

The :py:mod:`earthkit.meteo.vertical` module evaluates these formulas for the CF (Appendix D)
atmosphere coordinates of netCDF/xarray data and for the parametric level types of GRIB, for
array, xarray and field list (``FieldList``) input. Each function is the counterpart,
for any parametric coordinate, of an existing "hybrid" (IFS model level) function, and takes the
same kind of arguments (``output``, ``vertical_dim``, ``column_keys``, the ``aux_*`` options of
the interpolation functions):

.. list-table::
   :header-rows: 1
   :widths: 42 58

   * - Function
     - Result
   * - :py:func:`earthkit.meteo.vertical.pressure_on_parametric_levels`
     - pressure (Pa) at the full levels and/or the layer interfaces, and the ``alpha``/``delta``
       layer parameters
   * - :py:func:`earthkit.meteo.vertical.height_on_parametric_levels`
     - height (m) at the full levels and/or the layer interfaces
   * - :py:func:`earthkit.meteo.vertical.interpolate_parametric_to_pressure_levels`
     - data interpolated from the parametric levels to pressure levels
   * - :py:func:`earthkit.meteo.vertical.interpolate_parametric_to_height_levels`
     - data interpolated from the parametric levels to height levels
   * - :py:func:`earthkit.meteo.vertical.relative_geopotential_thickness_on_parametric_levels`
     - geopotential thickness (:math:`m^2/s^2`) between the surface and each level
   * - :py:func:`earthkit.meteo.vertical.geopotential_on_parametric_levels`
     - geopotential (:math:`m^2/s^2`) of each level


Full Levels and Half Levels
===========================

A coordinate with :math:`NLEV` *full* levels (the levels the data sits on) also has
:math:`NLEV + 1` *half* levels: the interfaces bounding the layers. Quantities computed layer by
layer (the interface pressure or height, ``alpha``/``delta``, the geopotential thickness and the
hydrostatic heights) need the interfaces.

Where the interfaces come from depends on the data. In netCDF they are the `cell boundaries
<https://cfconventions.org/cf-conventions/cf-conventions.html#cell-boundaries>`_ of the
coordinate, read per `CF 7.1.4
<https://cfconventions.org/cf-conventions/cf-conventions.html#boundaries-and-formula-terms>`_:
the ``bounds`` variable of each level-dependent term, with its own ``formula_terms``, or, in the
form some real files use, the ``bounds`` attribute of each term variable and no
``formula_terms`` on the bounds. In GRIB they are the coefficients of the ``pv`` list, all at the
interfaces. In any case they can also be passed explicitly with ``half_terms`` (a 1D array of
length :math:`NLEV + 1` or
a ``(NLEV, 2)`` CF bounds array). The CF conventions do not require a full level to be the
midpoint of its interfaces, so nothing is ever reconstructed silently: when the interfaces are
missing and are needed, the functions raise a ValueError. With ``half_levels="midpoint"`` you opt
in to reconstructing them from the full-level terms, which is possible only for the linear
coordinates whose surface interface is known (hybrid sigma pressure, sigma, hybrid height,
SLEVE); the reconstruction is validated.

The level-dependent terms are accepted both top-to-surface and surface-to-top, and the results
keep the order of the input. The term names are matched case-insensitively, a term the data does
not define is taken as zero (so ``p = b ps`` needs no ``a`` and no ``p0``), and the dimensional
terms are converted to SI units from the metadata of the data, or from the ``units`` keyword
argument of a mapping.


CF Atmosphere Coordinates
=========================

The six atmosphere coordinates of `CF Appendix D
<https://cfconventions.org/cf-conventions/cf-conventions.html#parametric-v-coord>`_ are
supported, with :math:`p_s` the surface pressure. The pressure-based ones:

.. list-table::
   :header-rows: 1
   :widths: 38 32 30

   * - ``standard_name``
     - pressure
     - terms
   * - ``atmosphere_ln_pressure_coordinate``
     - :math:`p = p_0 e^{-lev}`
     - ``p0``, ``lev``
   * - ``atmosphere_sigma_coordinate``
     - :math:`p = p_{top} + \sigma (p_s - p_{top})`
     - ``sigma``, ``ps``, ``ptop``
   * - ``atmosphere_hybrid_sigma_pressure_coordinate``
     - :math:`p = a p_0 + b p_s`, also written :math:`p = ap + b p_s`
     - ``a``, ``b``, ``ap``, ``ps``, ``p0``
   * - ``atmosphere_hybrid_sigma_ln_pressure_coordinate``
     - :math:`p = p_0 \eta (p_s / p_0)^b`
     - ``eta``, ``b``, ``ps``, ``p0``

The height-based ones give the altitude above the geoid/datum, where :math:`orog` is the
orography:

.. list-table::
   :header-rows: 1
   :widths: 38 32 30

   * - ``standard_name``
     - height
     - terms
   * - ``atmosphere_hybrid_height_coordinate``
     - :math:`z = a + b\,orog`
     - ``a``, ``b``, ``orog``
   * - ``atmosphere_sleve_coordinate``
     - :math:`z = a z_{top} + b_1 z_{surf1} + b_2 z_{surf2}`
     - ``a``, ``b1``, ``b2``, ``ztop``, ``zsurf1``, ``zsurf2``

A height-based coordinate has no pressure, and a pressure-based one has no height by formula:
that height comes from the same hydrostatic integration as
:py:func:`earthkit.meteo.vertical.height_on_hybrid_levels` and needs the temperature ``t``, the
specific humidity ``q`` and the surface geopotential ``zs``.


GRIB Parametric Level Types
===========================

For FieldList input the level definition is read from the raw GRIB metadata:

.. list-table::
   :header-rows: 1
   :widths: 22 18 38 22

   * - ``typeOfLevel``
     - code
     - level definition
     - available
   * - ``hybrid``
     - 105 (GRIB2) / 109 (GRIB1)
     - ``pv`` = the half-level :math:`A` [Pa] then :math:`B`; :math:`p = A + B p_s`
     - pressure, height
   * - ``hybridPressure``
     - 119
     - same as ``hybrid``
     - pressure, height
   * - ``sigma``
     - 104 (GRIB2)
     - the scaled level value *is* :math:`\sigma`; :math:`p = p_{top} + \sigma(p_s - p_{top})`
     - pressure, height
   * - ``hybridHeight``
     - 118
     - ``pv`` = the half-level :math:`A` [m] then :math:`B`; :math:`z = A + B\,orog`
     - height
   * - ``generalVertical`` / ``generalVerticalLayer``
     - 150
     - no coefficients (DWD ICON): the interface heights come from the ``HHL`` fields
     - height

GRIB1 ``sigma`` (indicator of type of level 107) is rejected: ecCodes does not provide its
scaled level value. The ICON ``generalVertical*`` levels have no coefficients at all, so their
pressure cannot be computed; ICON also outputs pressure level data, use that instead. The
surface pressure (``ps``) and the orography (``orog``) are not part of the level definition:
they are taken from the ``sp``/``lnsp`` and orography fields of the same FieldList, or passed in
``terms``.


Reading the Coordinates
=======================

From a mapping of formula terms
--------------------------------

For array input the coordinate is a mapping of term names to values (1D arrays for the
level-dependent terms, scalars or arrays for the surface terms) and ``standard_name`` is
required:

.. code-block:: python

    from earthkit.meteo.vertical import interpolate_parametric_to_pressure_levels, pressure_on_parametric_levels

    pressure_on_parametric_levels(
        {"sigma": [0.2, 0.7], "ps": 1e5}, standard_name="atmosphere_sigma_coordinate"
    )
    # array([20000., 70000.])

    interpolate_parametric_to_pressure_levels(
        [280.0, 260.0],
        [70000.0],
        standard_name="atmosphere_sigma_coordinate",
        terms={"sigma": [0.2, 0.7], "ps": 1e5},
    )
    # array([260.])

For a height-based coordinate the same mapping gives the height, and ``h_type`` and
``h_reference`` select geopotential or geometric height above the ground or above sea level:

.. code-block:: python

    from earthkit.meteo.vertical import height_on_parametric_levels

    height_on_parametric_levels(
        {"a": [1000.0, 500.0], "b": [0.5, 1.0], "orog": 100.0},
        standard_name="atmosphere_hybrid_height_coordinate",
    )
    # array([950., 500.])   # (a + b * orog) - orog, with the default h_reference="ground"

From an xarray object
---------------------

Open the file with ``decode_coords="all"`` so that xarray attaches the formula terms named in
the ``formula_terms`` attribute of the coordinate to the data carrying it. Then the coordinate
and its terms are read from the CF metadata and no coefficient needs to be passed:

.. code-block:: python

    import xarray as xr
    from earthkit.meteo.vertical import geopotential_on_parametric_levels, pressure_on_parametric_levels

    ds = xr.open_dataset("model_levels.nc", decode_coords="all")

    # a Dataset also carries the bounds variables: the full levels and the interfaces
    p_full, p_half = pressure_on_parametric_levels(ds, output=["full", "half"])

    # a DataArray carries the terms at the full levels only
    p_full = pressure_on_parametric_levels(ds.t, output="full")

    # the interfaces of a DataArray: rebuild them from the full levels (opt-in)
    p_half = pressure_on_parametric_levels(ds.t, output="half", half_levels="midpoint")

    # the layer interfaces are needed here too: pass the Dataset as terms
    gp = geopotential_on_parametric_levels(ds.t, ds.q, ds.zs, terms=ds)

The difference matters: a :class:`xarray.DataArray` cannot carry the ``(level, bounds)``
variables of a coordinate, so only a :class:`xarray.Dataset` holds the half levels. Everything
that needs the interfaces — the ``"half"``, ``"alpha"`` and ``"delta"`` outputs, the layer
thickness, the geopotential and the hydrostatic heights — therefore needs the Dataset (or
``half_terms``, or ``half_levels="midpoint"``); the field functions take the Dataset in ``terms``
to get its interfaces. Explicitly passed ``terms``/``half_terms`` always take priority over the
values read from the data, and ``standard_name`` only serves to select the coordinate when the
data carries several.

.. note::

    The auto-read needs the CF attributes of the file. The GRIB->xarray engine of
    :xref:`earthkit-data` writes no ``formula_terms``, so xarray objects coming from GRIB carry no
    coordinate to read: pass the coordinate yourself in ``terms``, either as another xarray object
    which does carry one or as a
    :py:class:`earthkit.meteo.vertical.array.ParametricCoordinate` built from the coefficients
    (with ``vertical_dim``, which cannot be inferred from such a carrier).

From GRIB fields
----------------

Fields on parametric levels carry their own level definition, and the surface fields they need
can sit in the same FieldList:

.. code-block:: python

    from earthkit.data import from_source
    from earthkit.meteo.vertical import height_on_parametric_levels, pressure_on_parametric_levels

    # temperature on hybridPressure levels and the surface pressure
    fields = from_source("file", "hybrid_pressure.grib2").to_fieldlist()
    p_full, p_half = pressure_on_parametric_levels(fields, output=["full", "half"])

    # ICON: the interface heights are separate HHL fields
    t = from_source("file", "icon_t.grib2").to_fieldlist()
    hhl = from_source("file", "icon_hhl.grib2").to_fieldlist()
    h = height_on_parametric_levels(t, terms={"hhl": hhl})


The Hybrid Functions and CF Metadata
====================================

The existing hybrid functions read the half-level ``A`` and ``B`` coefficients (and, where their
signature already allows it, the surface pressure) from the CF metadata of xarray input, so a
coordinate of the form :math:`p = A + B p_s` whose full levels are the midpoints of its
interfaces needs no coefficient at all:

.. code-block:: python

    import xarray as xr
    from earthkit.meteo.vertical import interpolate_hybrid_to_pressure_levels, pressure_on_hybrid_levels

    ds = xr.open_dataset("model_levels.nc", decode_coords="all")

    # the Dataset is passed in place of the surface pressure: it carries ps, A and B
    p_full, p_half = pressure_on_hybrid_levels(ds, output=["full", "half"])

    # sp stays required here, and only the full-level pressure is needed
    res = interpolate_hybrid_to_pressure_levels(ds.t, [85000.0, 50000.0], ds.ps)

When the coefficients are not passed explicitly, the other hybrid functions need the interfaces,
which a DataArray cannot carry: they then raise a ValueError pointing to the parametric functions.
So does any hybrid function whose coordinate is not of the form :math:`p = A + B p_s`, or whose
full levels are not the midpoints of its interfaces — in those cases use
:py:func:`earthkit.meteo.vertical.pressure_on_parametric_levels`
and :py:func:`earthkit.meteo.vertical.height_on_parametric_levels`, which evaluate the formula of
the coordinate at its own levels. The parametric functions delegate to the hybrid ones when the
input is a hybrid coordinate given at the half levels or whose full levels are its midpoints, so
both routes give identical results.


Further Reading
===============

The full signature and the list of the supported coordinates of each function are in the API
reference: :doc:`/autoapi/earthkit/meteo/vertical/index`, and
:ref:`Setting metadata for computed Fields <field-resulting-metadata>` describes the metadata of
the fields these functions return for FieldList input.
