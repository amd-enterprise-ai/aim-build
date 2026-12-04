# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Fetch pinned GFS analysis and write baked eval/benchmark fixtures.

Run at Layer-1 image build (needs network). Writes NetCDF + a tiny manifest
under ``--out``; does not bake a request JSON (the harness base64-encodes the
coarse input at runtime).

Truth is GFS ``t2m`` / ``u10m`` / ``v10m`` at the native 0.25 deg grid,
bilinearly interpolated onto the model's 448×448 output grid from
``taiwan_metadata``, so no weights are needed.
"""

import argparse
import json
from datetime import datetime
from pathlib import Path

import taiwan_metadata

DEFAULT_INIT_TIME = "2026-09-22T00:00:00"
# CorrDiffTaiwan.input_coords — regular 36×40 Taiwan box.
IN_NY, IN_NX = 36, 40
IN_LAT = (19.25, 28.0)
IN_LON = (116.0, 126.0)
OUT_NY, OUT_NX = 448, 448
INPUT_VARS = (
    "tcwv",
    "z500",
    "t500",
    "u500",
    "v500",
    "z850",
    "t850",
    "u850",
    "v850",
    "t2m",
    "u10m",
    "v10m",
)
TRUTH_VARS = ("t2m", "u10m", "v10m")
INPUT_NAME = "corrdiff_input.nc"
TRUTH_NAME = "gfs_truth_surface.nc"
MANIFEST_NAME = "manifest.json"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Bake CorrDiff GFS eval fixtures")
    parser.add_argument("--out", required=True, help="Output directory for NetCDF fixtures")
    parser.add_argument(
        "--init-time",
        default=DEFAULT_INIT_TIME,
        help="Analysis time (ISO 8601, hour-aligned). Truth is the same valid time.",
    )
    return parser.parse_args(argv)


def _as_var_yx(tensor, n_vars):
    """Collapse fetch_data output to ``(n_vars, NY, NX)``."""
    import numpy as np  # noqa: PLC0415

    arr = np.asarray(tensor.detach().cpu().numpy() if hasattr(tensor, "detach") else tensor)
    while arr.ndim > 3:
        arr = arr[0]
    if arr.ndim != 3:
        raise ValueError("expected (var, y, x) after squeeze, got shape %s" % (arr.shape,))
    if arr.shape[0] != n_vars:
        raise ValueError("expected %d variables on axis 0, got %s" % (n_vars, arr.shape))
    return arr


def _write_input_nc(path, names, planes, lat, lon, valid_time):
    import numpy as np  # noqa: PLC0415
    import xarray as xr  # noqa: PLC0415

    data_vars = {name: (("lat", "lon"), planes[i].astype("float32")) for i, name in enumerate(names)}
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


def _write_truth_nc(path, names, planes, lat, lon, valid_time):
    import numpy as np  # noqa: PLC0415
    import xarray as xr  # noqa: PLC0415

    ny, nx = planes.shape[-2], planes.shape[-1]
    data_vars = {name: (("y", "x"), planes[i].astype("float32")) for i, name in enumerate(names)}
    ds = xr.Dataset(
        data_vars,
        coords={
            "y": np.arange(ny),
            "x": np.arange(nx),
            "lat": (("y", "x"), np.asarray(lat, dtype="float32")),
            "lon": (("y", "x"), np.asarray(lon, dtype="float32")),
            "time": np.array([valid_time]),
        },
    )
    ds.to_netcdf(path)
    ds.close()


def bake_fixtures(out_dir, init_time_str):
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from earth2studio.data import GFS, fetch_data  # noqa: PLC0415
    from earth2studio.utils.interp import latlon_interpolation_regular  # noqa: PLC0415

    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    init_time = np.datetime64(datetime.fromisoformat(init_time_str))
    time = np.array([init_time])
    lead = np.array([np.timedelta64(0, "h")])
    device = torch.device("cpu")

    in_lat = np.linspace(IN_LAT[0], IN_LAT[1], IN_NY, endpoint=True)
    in_lon = np.linspace(IN_LON[0], IN_LON[1], IN_NX, endpoint=False)
    coarse, _ = fetch_data(
        GFS(),
        time,
        np.array(INPUT_VARS),
        lead_time=lead,
        device=device,
        interp_to={"_lat": in_lat, "_lon": in_lon},
        interp_method="linear",
    )
    coarse_planes = _as_var_yx(coarse, len(INPUT_VARS))
    if coarse_planes.shape[-2:] != (IN_NY, IN_NX):
        raise ValueError("GFS coarse shape %s does not match CorrDiff input grid" % (coarse_planes.shape,))

    native, native_coords = fetch_data(GFS(), time, np.array(TRUTH_VARS), lead_time=lead, device=device)
    native_planes = _as_var_yx(native, len(TRUTH_VARS))
    native_lat = np.asarray(native_coords["lat"], dtype=np.float64)
    native_lon = np.asarray(native_coords["lon"], dtype=np.float64)
    if native_lat[0] > native_lat[-1]:
        native_lat = np.ascontiguousarray(native_lat[::-1])
        native_planes = np.ascontiguousarray(native_planes[:, ::-1])
    out_lat_2d, out_lon_2d = taiwan_metadata.served_grid()
    truth_planes = latlon_interpolation_regular(
        torch.as_tensor(native_planes, dtype=torch.float64),
        torch.as_tensor(native_lat),
        torch.as_tensor(native_lon),
        torch.as_tensor(out_lat_2d),
        torch.as_tensor(out_lon_2d),
    ).numpy()
    if truth_planes.shape[-2:] != (OUT_NY, OUT_NX):
        raise ValueError("GFS truth shape %s does not match %dx%d output grid" % (truth_planes.shape, OUT_NY, OUT_NX))

    input_path = out / INPUT_NAME
    truth_path = out / TRUTH_NAME
    _write_input_nc(input_path, INPUT_VARS, coarse_planes, in_lat, in_lon, init_time)
    _write_truth_nc(truth_path, TRUTH_VARS, truth_planes, out_lat_2d, out_lon_2d, init_time)

    manifest = {
        "init_time": str(init_time),
        "truth_time": str(init_time),
        "num_samples": 2,
        "truth": "gfs_analysis_regrid_output_grid",
        "input_vars": list(INPUT_VARS),
        "truth_vars": list(TRUTH_VARS),
        "sources": {"input": "GFS", "truth": "GFS"},
        "files": {
            "corrdiff_input": INPUT_NAME,
            "gfs_truth_surface": TRUTH_NAME,
        },
    }
    (out / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv=None):
    args = parse_args(argv)
    bake_fixtures(args.out, args.init_time)


if __name__ == "__main__":
    main()
