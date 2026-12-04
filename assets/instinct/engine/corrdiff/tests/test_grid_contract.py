# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""CPU grid/variable contract for the synthetic downscaling pair.

Imports the real ``grids`` builders. Model constants are read from
``model_runner.py`` via AST so this file does not import torch / earth2studio.
"""

import ast
from pathlib import Path

import grids
import numpy as np
import pytest

_RUNNER = Path(__file__).resolve().parents[1] / "src" / "model_runner.py"


def _module_constants():
    tree = ast.parse(_RUNNER.read_text(encoding="utf-8"))
    wanted = {"INPUT_VARS", "OUTPUT_VARS", "IN_NY", "IN_NX"}
    out = {}
    for node in tree.body:
        if not (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)):
            continue
        name = node.targets[0].id
        if name not in wanted:
            continue
        out[name] = ast.literal_eval(node.value)
    return out


def test_input_output_variable_sets():
    consts = _module_constants()
    assert consts["INPUT_VARS"][0] == "tcwv"
    assert tuple(consts["INPUT_VARS"][-3:]) == ("t2m", "u10m", "v10m")
    assert len(consts["INPUT_VARS"]) == 12
    assert tuple(consts["OUTPUT_VARS"]) == ("mrr", "t2m", "u10m", "v10m")
    assert "mrr" not in consts["INPUT_VARS"]


def test_coarse_input_grid_dims():
    consts = _module_constants()
    assert (consts["IN_NY"], consts["IN_NX"]) == (36, 40)


def test_downscale_pair_ascending_input_and_sample_axis():
    consts = _module_constants()
    n = 3
    coarse, coarse_coords, fine, fine_coords = grids.make_downscale_pair(
        input_vars=tuple(consts["INPUT_VARS"]),
        output_vars=tuple(consts["OUTPUT_VARS"]),
        in_ny=consts["IN_NY"],
        in_nx=consts["IN_NX"],
        num_samples=n,
    )
    lat = coarse_coords["lat"]
    lon = coarse_coords["lon"]
    assert np.all(np.diff(lat) > 0) and np.all(np.diff(lon) > 0)
    assert coarse["tcwv"].shape == (consts["IN_NY"], consts["IN_NX"])
    assert fine["mrr"].shape[0] == n
    assert fine_coords["sample"].tolist() == list(range(n))
    assert all(np.isfinite(a).all() for a in list(coarse.values()) + list(fine.values()))


def test_save_netcdf_reports_sample_y_x_dims(tmp_path):
    xr = pytest.importorskip("xarray")
    import data_utils

    n, ny, nx = 2, 12, 12
    consts = _module_constants()
    arr = {v: np.zeros((n, ny, nx), dtype="float32") for v in consts["OUTPUT_VARS"]}
    lat2d, lon2d = grids.make_curvilinear_latlon(ny, nx)
    coords = {
        "sample": np.arange(n),
        "y": np.arange(ny),
        "x": np.arange(nx),
        "lat": (("y", "x"), lat2d),
        "lon": (("y", "x"), lon2d),
    }
    data_vars = {v: (("sample", "y", "x"), arr[v]) for v in consts["OUTPUT_VARS"]}
    res = data_utils.save_netcdf(str(tmp_path / "d.nc"), data_vars, coords)
    assert res["dims"]["sample"] == n
    assert res["dims"]["y"] == ny and res["dims"]["x"] == nx
    assert set(res["variables"]) == set(consts["OUTPUT_VARS"])
    assert res["all_finite"] is True
    with xr.open_dataset(tmp_path / "d.nc") as ds:
        assert "mrr" in ds.data_vars
