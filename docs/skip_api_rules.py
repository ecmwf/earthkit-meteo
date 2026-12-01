# (C) Copyright 2021 ECMWF.
#
# This software is licensed under the terms of the Apache Licence Version 2.0
# which can be obtained at http://www.apache.org/licenses/LICENSE-2.0.
# In applying this licence, ECMWF does not waive the privileges and immunities
# granted to it by virtue of its status as an intergovernmental organisation
# nor does it submit to any jurisdiction.
#


# define skip rules for autoapi
def _skip_api_items(app, what, name, obj, skip, options):
    # print(f"{what=} {name=}")

    # if (
    #     what == "module"
    #     and ".array" not in name
    #     and name not in ["earthkit.meteo.solar", "earthkit.meteo.solar.array"]
    # ):
    #     skip = True
    if name in [
        "earthkit.meteo.version",
        "earthkit.meteo.utils",
        "earthkit.meteo.vertical.array.monotonic",
        # helpers of the multi-column FieldList functions, imported from the private module
        # earthkit.meteo.vertical.fieldlist.multicolumn
        "earthkit.meteo.vertical.fieldlist.collect",
        "earthkit.meteo.vertical.fieldlist.column_fieldlist",
        "earthkit.meteo.vertical.fieldlist.iter_columns",
    ]:
        skip = True
    elif what == "module" and ".array." in name:
        skip = True
    elif what == "module" and len(name.split(".")) > 3:
        skip = True
    elif what == "function" and name.endswith("dispatch"):
        skip = True
    elif name.endswith("ArrayLike"):
        skip = True
    elif name.endswith("ArrayNamespace"):
        skip = True

    # if not skip:
    #     print(f"{what} {name}")
    return skip
