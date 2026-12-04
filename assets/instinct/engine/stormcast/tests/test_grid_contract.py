# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""CPU grid/variable contract for the synthetic regional sample.

Imports the real ``grids`` builders and ``model_runner`` constants. conftest.py
keeps ``config`` importable without the serving stack.
"""

import grids
import model_runner
import numpy as np
import pytest


def test_state_and_conditioning_channel_counts():
    assert model_runner.SURFACE_VARS == ("u10m", "v10m", "t2m", "msl")
    assert len(model_runner.STATE_VARS) == 99
    assert model_runner.STATE_VARS[-1] == "refc"
    assert len(model_runner.CONDITIONING_VARS) == 26
    assert model_runner.INVARIANTS == ("lsm", "orography")
    assert model_runner.OUTPUT_VARS == model_runner.STATE_VARS


def test_hrrr_subgrid_dims():
    assert (model_runner.NY, model_runner.NX) == (512, 640)


def test_regional_sample_shapes_and_finite():
    ny, nx = 8, 10
    state, cond, invariants, coords = grids.make_regional_sample(
        state_vars=model_runner.STATE_VARS,
        conditioning_vars=model_runner.CONDITIONING_VARS,
        invariant_vars=model_runner.INVARIANTS,
        ny=ny,
        nx=nx,
        history=1,
    )
    assert state["u10m"].shape == (1, ny, nx)
    assert cond["tcwv"].shape == (1, ny, nx)
    assert invariants["lsm"].shape == (ny, nx)
    assert coords["lat"][1].shape == (ny, nx)
    assert all(np.isfinite(a).all() for a in list(state.values()) + list(cond.values()) + list(invariants.values()))


def test_save_netcdf_reports_time_lead_hrrr_dims(tmp_path):
    xr = pytest.importorskip("xarray")
    import data_utils

    ny, nx, nlead = 4, 6, 2
    vars_ = ("u10m", "refc")
    lat2d, lon2d = grids.make_curvilinear_latlon(ny, nx)
    coords = {
        "time": np.array(["1970-01-01T00:00:00"], dtype="datetime64[ns]"),
        "lead_time": np.arange(nlead).astype("timedelta64[h]").astype("timedelta64[ns]"),
        "hrrr_y": np.arange(ny),
        "hrrr_x": np.arange(nx),
        "lat": (("hrrr_y", "hrrr_x"), lat2d),
        "lon": (("hrrr_y", "hrrr_x"), lon2d),
    }
    data_vars = {
        v: (("time", "lead_time", "hrrr_y", "hrrr_x"), np.zeros((1, nlead, ny, nx), dtype="float32")) for v in vars_
    }
    res = data_utils.save_netcdf(str(tmp_path / "d.nc"), data_vars, coords)
    assert res["dims"]["hrrr_y"] == ny and res["dims"]["hrrr_x"] == nx
    assert res["dims"]["lead_time"] == nlead
    assert set(res["variables"]) == set(vars_)
    assert res["all_finite"] is True
    with xr.open_dataset(tmp_path / "d.nc") as ds:
        assert "refc" in ds.data_vars
