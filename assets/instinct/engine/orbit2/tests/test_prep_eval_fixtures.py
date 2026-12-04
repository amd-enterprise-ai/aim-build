# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""CLI parsing and variable-contract tests for prep_eval_fixtures — no GCS fetch."""

import model_runner as mr
import numpy as np
import prep_eval_fixtures as prep
import pytest


def test_parse_args_requires_out():
    args = prep.parse_args(["--out", "/tmp/orbit2-bench", "--init-time", "2020-07-01T00:00:00"])
    assert args.out == "/tmp/orbit2-bench"
    assert args.init_time == "2020-07-01T00:00:00"


def test_parse_args_default_init_time():
    args = prep.parse_args(["--out", "/workspace/model/benchmarks"])
    assert args.init_time == prep.DEFAULT_INIT_TIME


def test_main_bakes_only_the_input(monkeypatch):
    calls = []
    monkeypatch.setattr(prep, "bake_fixtures", lambda *args: calls.append(args))
    prep.main(["--out", "/tmp/out"])
    assert calls == [("/tmp/out", prep.DEFAULT_INIT_TIME)]


def test_baked_vars_are_orbit2_inputs_minus_statics():
    expected = tuple(v for v in mr.IN_VARIABLES if v not in mr.STATIC_VARS)
    assert set(prep.input_vars_baked()) == set(expected)
    assert set(prep.STATIC_VARS) == set(mr.STATIC_VARS)
    for name in prep.STATIC_VARS:
        assert name not in prep.input_vars_baked()


def test_t2m_max_min_reduces_hourly_stack():
    # (time, lat, lon) — hour 0 is cold, hour 1 is warm, hour 2 is mixed.
    stack = np.zeros((3, 2, 2), dtype="float32")
    stack[0] = 270.0
    stack[1] = 280.0
    stack[2, 0, 0] = 275.0
    stack[2, 0, 1] = 265.0
    stack[2, 1, 0] = 290.0
    stack[2, 1, 1] = 272.0
    tmax, tmin = prep.t2m_max_min(stack)
    assert tmax.shape == (2, 2)
    assert tmin.shape == (2, 2)
    assert tmax[0, 0] == 280.0
    assert tmin[0, 1] == 265.0
    assert tmax[1, 0] == 290.0
    assert tmin[1, 1] == 270.0


def test_t2m_max_min_rejects_bad_rank():
    try:
        prep.t2m_max_min(np.zeros((4, 4)))
    except ValueError as exc:
        assert "time, lat, lon" in str(exc)
    else:
        raise AssertionError("expected ValueError")


def test_t2m_window_ends_at_the_resolved_snapshot(monkeypatch, tmp_path):
    xr = pytest.importorskip("xarray")
    lat = np.linspace(90.0, -90.0, 3)
    lon = np.linspace(0.0, 360.0, 4, endpoint=False)
    midnight = np.datetime64("2020-07-01T00", "h")
    six_hourly = np.arange(midnight - 24, midnight + 24, 6)
    hourly = np.arange(midnight - 48, midnight + 24)

    def planes(times, *levels):
        return np.zeros((times.size, *levels, lat.size, lon.size), dtype="float32")

    surface = {name: (("time", "latitude", "longitude"), planes(six_hourly)) for name in prep.SURFACE_FROM_6H}
    upper = {
        prefix: (("time", "level", "latitude", "longitude"), planes(six_hourly, len(levels)))
        for prefix, levels in prep.LEVEL_VARS
    }
    snapshots = xr.Dataset(
        {**surface, **upper},
        coords={
            "time": six_hourly.astype("datetime64[ns]"),
            "level": list(prep.PRESSURE_LEVELS),
            "latitude": lat,
            "longitude": lon,
        },
    )
    # Each hourly 2m_temperature slice holds its offset from midnight in hours.
    offsets = (hourly - midnight).astype("float32")
    t2m = np.broadcast_to(offsets[:, None, None], (hourly.size, lat.size, lon.size))
    hours = xr.Dataset(
        {"2m_temperature": (("time", "latitude", "longitude"), t2m)},
        coords={"time": hourly.astype("datetime64[ns]"), "latitude": lat, "longitude": lon},
    )
    monkeypatch.setattr(prep, "_open_wb2", lambda path: snapshots if path == prep.WB2_6H else hours)

    manifest = prep.bake_fixtures(str(tmp_path), "2020-07-01T01:00:00")

    assert manifest["init_time"].startswith("2020-07-01T00:00:00")
    with xr.open_dataset(tmp_path / prep.INPUT_NAME) as ds:
        assert float(ds["2m_temperature_max"].max()) == 0.0
        assert float(ds["2m_temperature_min"].min()) == -23.0
