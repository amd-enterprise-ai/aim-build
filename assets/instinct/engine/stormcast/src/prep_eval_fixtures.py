# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Fetch pinned NOAA HRRR + GFS fields and write baked eval/benchmark fixtures.

Run at Layer-1 image build (needs network). Writes NetCDF + a tiny manifest
under ``--out``; does not bake a request JSON (the harness base64-encodes the
NetCDFs at runtime).
"""

import argparse
import json
from datetime import datetime
from itertools import product
from pathlib import Path

DEFAULT_INIT_TIME = "2026-09-20T12:00:00"
# StormCastV1 HRRR sub-grid (hrrr_lat_lim=(273, 785), hrrr_lon_lim=(579, 1219)).
Y0, Y1, X0, X1 = 273, 785, 579, 1219
NY, NX = Y1 - Y0, X1 - X0
SURFACE_VARS = ("u10m", "v10m", "t2m", "msl")
HYBRID_LEVELS = (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 15, 20, 25, 30)
STATE_VARS = (
    tuple(SURFACE_VARS)
    + tuple(
        "%s%dhl" % (var, level)
        for var, level in product(("u", "v", "t", "q", "Z", "p"), HYBRID_LEVELS)
        if not (var == "p" and level > 20)
    )
    + ("refc",)
)
CONDITIONING_VARS = ("u10m", "v10m", "t2m", "tcwv", "sp", "msl") + tuple(
    "%s%d" % (var, level) for var, level in product(("u", "v", "z", "t", "q"), (1000, 850, 500, 250))
)
HEADLINE_TRUTH_VARS = ("u10m", "v10m", "t2m", "msl", "refc")
HRRR_STATE_NAME = "hrrr_state.nc"
GFS_COND_NAME = "gfs_conditioning.nc"
TRUTH_NAME = "hrrr_truth_tplus1.nc"
MANIFEST_NAME = "manifest.json"


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description="Bake StormCast HRRR/GFS eval fixtures")
    parser.add_argument("--out", required=True, help="Output directory for NetCDF fixtures")
    parser.add_argument(
        "--init-time",
        default=DEFAULT_INIT_TIME,
        help="Analysis time (ISO 8601, hour-aligned). Truth is this + 1 hour.",
    )
    parser.add_argument(
        "--forecast-steps",
        type=int,
        default=1,
        help="Hourly GFS leads to bake, 0h through forecast_steps-1. Image builds keep the default of 1.",
    )
    return parser.parse_args(argv)


def _as_lead_var_yx(tensor, n_vars, n_leads):
    """Collapse fetch_data output to ``(n_leads, n_vars, NY, NX)``.

    Singleton axes such as analysis ``time`` are dropped. The remaining two
    leading axes are lead and variable, in either order. Those lengths must
    differ so the axes can be told apart.
    """
    import numpy as np  # noqa: PLC0415

    arr = np.asarray(tensor.detach().cpu().numpy() if hasattr(tensor, "detach") else tensor)
    if arr.shape[-2:] != (NY, NX):
        raise ValueError("expected spatial shape (%d, %d), got %s" % (NY, NX, arr.shape))
    core = arr
    while core.ndim > 4 and core.shape[0] == 1:
        core = core[0]
    if n_leads == 1 and core.ndim == 3 and core.shape[0] == n_vars:
        return core.reshape(1, n_vars, NY, NX)
    if core.ndim != 4:
        raise ValueError("expected lead and variable axes, got shape %s" % (arr.shape,))
    if n_vars == n_leads:
        raise ValueError("lead count equals variable count (%d); cannot tell the axes apart" % n_vars)
    if core.shape[0] == n_leads and core.shape[1] == n_vars:
        return core
    if core.shape[0] == n_vars and core.shape[1] == n_leads:
        return np.transpose(core, (1, 0, 2, 3))
    raise ValueError(
        "expected lead and variable axes of lengths %d and %d, got shape %s" % (n_leads, n_vars, arr.shape)
    )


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


def _write_nc(path, names, planes, lat, lon, valid_time):
    import numpy as np  # noqa: PLC0415
    import xarray as xr  # noqa: PLC0415

    ny, nx = NY, NX
    data_vars = {name: (("hrrr_y", "hrrr_x"), planes[i].astype("float32")) for i, name in enumerate(names)}
    ds = xr.Dataset(
        data_vars,
        coords={
            "hrrr_y": np.arange(ny),
            "hrrr_x": np.arange(nx),
            "lat": (("hrrr_y", "hrrr_x"), np.asarray(lat, dtype="float32")),
            "lon": (("hrrr_y", "hrrr_x"), np.asarray(lon, dtype="float32")),
            "time": np.array([valid_time]),
        },
    )
    ds.to_netcdf(path)
    ds.close()


def _write_conditioning_nc(path, names, lead_var_planes, lat, lon, init_time, lead_hours):
    """Write GFS conditioning with one analysis time and an hourly lead axis."""
    import numpy as np  # noqa: PLC0415
    import xarray as xr  # noqa: PLC0415

    planes = np.asarray(lead_var_planes)
    data_vars = {
        name: (
            ("time", "lead_time", "hrrr_y", "hrrr_x"),
            planes[:, i][None].astype("float32"),
        )
        for i, name in enumerate(names)
    }
    ds = xr.Dataset(
        data_vars,
        coords={
            "time": np.array([np.datetime64(init_time, "ns")]),
            "lead_time": np.asarray(lead_hours).astype("timedelta64[h]").astype("timedelta64[ns]"),
            "hrrr_y": np.arange(NY),
            "hrrr_x": np.arange(NX),
            "lat": (("hrrr_y", "hrrr_x"), np.asarray(lat, dtype="float32")),
            "lon": (("hrrr_y", "hrrr_x"), np.asarray(lon, dtype="float32")),
        },
    )
    ds.to_netcdf(path)
    ds.close()


def bake_fixtures(out_dir, init_time_str, forecast_steps=1):
    import numpy as np  # noqa: PLC0415
    import torch  # noqa: PLC0415
    from earth2studio.data import GFS_FX, HRRR, fetch_data  # noqa: PLC0415

    steps = int(forecast_steps)
    if steps < 1:
        raise ValueError("forecast_steps must be >= 1 (got %r)" % forecast_steps)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    init_time = np.datetime64(datetime.fromisoformat(init_time_str))
    truth_time = init_time + np.timedelta64(1, "h")
    time = np.array([init_time])
    lead = np.arange(steps).astype("timedelta64[h]")
    state_lead = np.array([np.timedelta64(0, "h")])
    device = torch.device("cpu")

    state, coords = fetch_data(HRRR(), time, np.array(STATE_VARS), lead_time=state_lead, device=device)
    lat = np.asarray(coords["lat"])[Y0:Y1, X0:X1]
    lon = np.asarray(coords["lon"])[Y0:Y1, X0:X1]
    cropped = _as_var_yx(state[..., Y0:Y1, X0:X1], len(STATE_VARS))
    if cropped.shape[-2:] != (NY, NX):
        raise ValueError("HRRR crop shape %s does not match StormCast grid" % (cropped.shape,))

    cond, _ = fetch_data(
        GFS_FX(),
        time,
        np.array(CONDITIONING_VARS),
        lead_time=lead,
        device=device,
        interp_to={"_lat": lat, "_lon": lon},
        interp_method="linear",
    )
    cond_planes = _as_lead_var_yx(cond, len(CONDITIONING_VARS), steps)

    truth_names = list(HEADLINE_TRUTH_VARS)
    try:
        truth, _ = fetch_data(
            HRRR(),
            np.array([truth_time]),
            np.array(truth_names),
            lead_time=state_lead,
            device=device,
        )
        truth_planes = _as_var_yx(truth[..., Y0:Y1, X0:X1], len(truth_names))
    except Exception:  # noqa: BLE001
        truth_names = list(HEADLINE_TRUTH_VARS[:-1])
        truth, _ = fetch_data(
            HRRR(),
            np.array([truth_time]),
            np.array(truth_names),
            lead_time=state_lead,
            device=device,
        )
        truth_planes = _as_var_yx(truth[..., Y0:Y1, X0:X1], len(truth_names))

    state_path = out / HRRR_STATE_NAME
    cond_path = out / GFS_COND_NAME
    truth_path = out / TRUTH_NAME
    _write_nc(state_path, STATE_VARS, cropped, lat, lon, init_time)
    _write_conditioning_nc(cond_path, CONDITIONING_VARS, cond_planes, lat, lon, init_time, lead)
    _write_nc(truth_path, tuple(truth_names), truth_planes, lat, lon, truth_time)

    manifest = {
        "init_time": str(init_time),
        "truth_time": str(truth_time),
        "forecast_steps": steps,
        "truth": "hrrr_analysis_tplus1h",
        "state_vars": list(STATE_VARS),
        "conditioning_vars": list(CONDITIONING_VARS),
        "truth_vars": truth_names,
        "sources": {"state": "HRRR", "conditioning": "GFS_FX", "truth": "HRRR"},
        "files": {
            "hrrr_state": HRRR_STATE_NAME,
            "gfs_conditioning": GFS_COND_NAME,
            "hrrr_truth_tplus1": TRUTH_NAME,
        },
    }
    (out / MANIFEST_NAME).write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def main(argv=None):
    args = parse_args(argv)
    bake_fixtures(args.out, args.init_time, args.forecast_steps)


if __name__ == "__main__":
    main()
