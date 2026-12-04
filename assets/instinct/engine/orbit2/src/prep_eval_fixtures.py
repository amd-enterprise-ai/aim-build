# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Fetch a pinned WeatherBench 2 ERA5 snapshot and write baked eval fixtures.

Run at Layer-1 image build (needs network, anonymous GCS — no CDS, no GPU).
Writes a coarse input NetCDF + a tiny manifest under ``--out``. Does not bake a
request JSON (the harness base64-encodes the NetCDF at runtime), and does not
bake a forecast: ``aim-runtime evaluate`` scores the served forecast on this
input against a reference committed with the base harness.

The four ORBIT-2 static fields are omitted so the runner fills them from the
checkpoint's shipped 0.25 deg arrays. ``2m_temperature_max`` / ``_min`` are not
on the 6-hourly WB2 cube; they are the max/min of 24 hourly ``2m_temperature``
slices ending at the 6-hourly snapshot nearest the init time (same construction
as NVIDIA Earth2Studio's Orbit-2 wrapper).
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

DEFAULT_INIT_TIME = "2020-07-01T00:00:00"
WB2_6H = "gs://weatherbench2/datasets/era5/1959-2023_01_10-wb13-6h-1440x721_with_derived_variables.zarr"
WB2_1H = "gs://weatherbench2/datasets/era5/1959-2023_01_10-full_37-1h-0p25deg-chunk-1.zarr"
INPUT_NAME = "era5_input.nc"
MANIFEST_NAME = "manifest.json"

# Non-static ORBIT-2 inputs that this baker emits. Must stay equal to
# model_runner.IN_VARIABLES minus STATIC_VARS (pinned in tests).
STATIC_VARS = ("land_sea_mask", "orography", "lattitude", "landcover")
SURFACE_FROM_6H = (
    "2m_temperature",
    "10m_u_component_of_wind",
    "10m_v_component_of_wind",
    "total_precipitation_24hr",
    "volumetric_soil_water_layer_1",
)
LEVEL_VARS = (
    ("temperature", (200, 500, 850)),
    ("u_component_of_wind", (200, 500, 850)),
    ("v_component_of_wind", (200, 500, 850)),
    ("specific_humidity", (200, 500, 850)),
)
DERIVED_T2M = ("2m_temperature_max", "2m_temperature_min")
PRESSURE_LEVELS = (200, 500, 850)


def input_vars_baked():
    """ORBIT-2 input names this baker writes (statics omitted)."""
    names = list(SURFACE_FROM_6H) + list(DERIVED_T2M)
    for prefix, levels in LEVEL_VARS:
        names.extend("%s_%d" % (prefix, level) for level in levels)
    return tuple(names)


def t2m_max_min(hourly_stack):
    """Return ``(t2m_max, t2m_min)`` over the leading time axis of a 3-D stack."""
    import numpy as np  # noqa: PLC0415

    stack = np.asarray(hourly_stack, dtype="float32")
    if stack.ndim != 3:
        raise ValueError("hourly t2m stack must be (time, lat, lon), got shape %s" % (stack.shape,))
    if stack.shape[0] < 1:
        raise ValueError("hourly t2m stack is empty")
    return stack.max(axis=0), stack.min(axis=0)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Bake ORBIT-2 WB2 ERA5 eval fixtures")
    parser.add_argument("--out", required=True, help="Output directory for NetCDF fixtures")
    parser.add_argument(
        "--init-time",
        default=DEFAULT_INIT_TIME,
        help=(
            "Analysis time (ISO 8601). The nearest 6-hourly snapshot is used, and T2M max/min "
            "use the 24 hours ending at that snapshot."
        ),
    )
    return parser.parse_args(argv)


def _open_wb2(path):
    import xarray as xr  # noqa: PLC0415

    try:
        return xr.open_zarr(path, storage_options={"token": "anon"}, consolidated=True)
    except Exception:  # noqa: BLE001
        return xr.open_zarr(path, storage_options={"token": "anon"}, consolidated=False)


def _as_yx(arr):
    import numpy as np  # noqa: PLC0415

    plane = np.asarray(arr, dtype="float32")
    while plane.ndim > 2:
        plane = plane[0]
    if plane.ndim != 2:
        raise ValueError("expected a 2-D lat/lon field, got shape %s" % (plane.shape,))
    return plane


def _sel_time(ds, init_time):
    if "time" not in ds.dims and "time" not in ds.coords:
        raise ValueError("WB2 dataset has no time coordinate")
    return ds.sel(time=init_time, method="nearest")


def _write_input_nc(path, data, lat, lon, valid_time):
    import numpy as np  # noqa: PLC0415
    import xarray as xr  # noqa: PLC0415

    data_vars = {name: (("lat", "lon"), plane.astype("float32")) for name, plane in data.items()}
    ds = xr.Dataset(
        data_vars,
        coords={
            "lat": np.asarray(lat, dtype="float32"),
            "lon": np.asarray(lon, dtype="float32"),
            "time": np.datetime64(valid_time, "ns"),
        },
    )
    ds.to_netcdf(path)
    ds.close()


def bake_fixtures(out_dir, init_time_str):
    import numpy as np  # noqa: PLC0415

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    init_time = np.datetime64(datetime.fromisoformat(init_time_str))

    cube = _open_wb2(WB2_6H)
    try:
        snap = _sel_time(cube, init_time)
        lat = np.asarray(snap["latitude"].values if "latitude" in snap.coords else snap["lat"].values)
        lon = np.asarray(snap["longitude"].values if "longitude" in snap.coords else snap["lon"].values)
        data = {}
        for name in SURFACE_FROM_6H:
            if name not in snap:
                raise KeyError("WB2 6h cube missing %r" % name)
            data[name] = _as_yx(snap[name].values)
        for prefix, levels in LEVEL_VARS:
            if prefix not in snap:
                raise KeyError("WB2 6h cube missing 3-D field %r" % prefix)
            for level in levels:
                plane = snap[prefix].sel(level=level)
                data["%s_%d" % (prefix, level)] = _as_yx(plane.values)
        resolved_time = np.datetime64(np.asarray(snap["time"].values).reshape(-1)[0], "ns")
    finally:
        cube.close()

    hourly = _open_wb2(WB2_1H)
    try:
        t2m_name = "2m_temperature" if "2m_temperature" in hourly else "t2m"
        if t2m_name not in hourly:
            raise KeyError("WB2 hourly cube has neither 2m_temperature nor t2m")
        hours = [resolved_time - np.timedelta64(i, "h") for i in range(24)]
        hours.reverse()
        slices = []
        for hour in hours:
            field = _sel_time(hourly[t2m_name], hour)
            slices.append(_as_yx(field.values))
        t2m_max, t2m_min = t2m_max_min(np.stack(slices, axis=0))
        data["2m_temperature_max"] = t2m_max
        data["2m_temperature_min"] = t2m_min
    finally:
        hourly.close()

    expected = set(input_vars_baked())
    missing = expected - set(data)
    if missing:
        raise KeyError("baked input missing variables: %s" % ", ".join(sorted(missing)))

    input_path = out / INPUT_NAME
    _write_input_nc(input_path, data, lat, lon, resolved_time)

    ny, nx = next(iter(data.values())).shape
    manifest = {
        "init_time": str(resolved_time),
        "input_vars": sorted(data),
        "omitted_statics": list(STATIC_VARS),
        "grid": {"nlat": int(ny), "nlon": int(nx)},
        "sources": {"input": "WeatherBench2 ERA5 0.25deg", "t2m_max_min": "WB2 ERA5 hourly 24h window"},
        "files": {"era5_input": INPUT_NAME},
    }
    (out / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv=None):
    args = parse_args(argv)
    bake_fixtures(args.out, args.init_time)


if __name__ == "__main__":
    main()
