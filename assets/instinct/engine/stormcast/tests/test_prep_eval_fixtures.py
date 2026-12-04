# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""CLI parsing for prep_eval_fixtures — no NOAA fetch in pytest."""

import prep_eval_fixtures as prep
import pytest


def test_parse_args_requires_out():
    args = prep.parse_args(["--out", "/tmp/stormcast-bench", "--init-time", "2026-09-20T12:00:00"])
    assert args.out == "/tmp/stormcast-bench"
    assert args.init_time == "2026-09-20T12:00:00"


def test_parse_args_default_init_time():
    args = prep.parse_args(["--out", "/workspace/model/benchmarks"])
    assert args.init_time == prep.DEFAULT_INIT_TIME


def test_channel_counts_match_stormcast_contract():
    assert prep.NY == 512
    assert prep.NX == 640
    assert len(prep.STATE_VARS) == 99
    assert len(prep.CONDITIONING_VARS) == 26


def test_parse_args_forecast_steps_defaults_to_one():
    args = prep.parse_args(["--out", "/workspace/model/benchmarks"])
    assert args.forecast_steps == 1


def test_parse_args_forecast_steps_override():
    args = prep.parse_args(["--out", "/tmp/stormcast-bench", "--forecast-steps", "4"])
    assert args.forecast_steps == 4


def test_as_lead_var_yx_puts_lead_first(monkeypatch):
    np = pytest.importorskip("numpy")
    monkeypatch.setattr(prep, "NY", 2)
    monkeypatch.setattr(prep, "NX", 3)
    var_lead = np.zeros((2, 4, 2, 3), dtype="float32")
    var_lead[0, 1] = 7
    ordered = prep._as_lead_var_yx(var_lead, n_vars=2, n_leads=4)
    assert ordered.shape == (4, 2, 2, 3)
    assert float(ordered[1, 0, 0, 0]) == 7.0


def test_write_conditioning_nc_has_analysis_time_and_hourly_leads(tmp_path, monkeypatch):
    import sys
    import types

    np = pytest.importorskip("numpy")
    monkeypatch.setattr(prep, "NY", 2)
    monkeypatch.setattr(prep, "NX", 3)
    recorded = {}

    class _Dataset:
        def __init__(self, data_vars, coords):
            recorded["data_vars"] = data_vars
            recorded["coords"] = coords

        def to_netcdf(self, path):
            recorded["path"] = path

        def close(self):
            return None

    xarray = types.ModuleType("xarray")
    xarray.Dataset = _Dataset
    monkeypatch.setitem(sys.modules, "xarray", xarray)
    planes = np.arange(24, dtype="float32").reshape(2, 2, 2, 3)
    prep._write_conditioning_nc(
        tmp_path / "gfs_conditioning.nc",
        ["u10m", "v10m"],
        planes,
        np.zeros((2, 3), dtype="float32"),
        np.ones((2, 3), dtype="float32"),
        "2024-01-01T00:00:00",
        [0, 1],
    )
    dims, values = recorded["data_vars"]["u10m"]
    assert dims == ("time", "lead_time", "hrrr_y", "hrrr_x")
    assert values.shape == (1, 2, 2, 3)
    assert recorded["coords"]["time"].shape == (1,)
    hours = [int(value / np.timedelta64(1, "h")) for value in recorded["coords"]["lead_time"]]
    assert hours == [0, 1]
