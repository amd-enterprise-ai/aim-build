# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Accuracy metrics for the deterministic Orbit-2 field."""

import math

import metrics
import model_runner as mr
import numpy as np
import pytest


def test_output_vars_match_the_runner_contract():
    assert metrics.OUTPUT_VARS == mr.OUT_VARIABLES == ("total_precipitation_24hr",)


def test_rmse_zero_on_identical_fields_and_known_value():
    field = np.array([[1.0, 2.0]])
    assert metrics.rmse(field, field) == 0.0
    assert metrics.rmse(np.array([[4.0, 6.0]]), field) == pytest.approx(math.sqrt(12.5))


def test_rmse_shape_mismatch_raises():
    with pytest.raises(ValueError, match="shape mismatch"):
        metrics.rmse(np.zeros((2, 2)), np.zeros((2, 3)))


def test_deterministic_score_of_a_single_map():
    truth = np.arange(12, dtype="float64").reshape(3, 4)
    perfect = metrics.score_deterministic_variable(truth, truth)
    assert perfect["n_leads"] == 1
    assert perfect["rmse_final"] == pytest.approx(0.0)
    assert perfect["acc_final"] == pytest.approx(1.0)

    shifted = metrics.score_deterministic_variable(truth + 2.0, truth)
    assert shifted["rmse_final"] == pytest.approx(2.0)


def test_compare_forecasts_scores_the_precipitation_field():
    truth = np.ones((4, 6))
    out = metrics.compare_forecasts(
        {"total_precipitation_24hr": truth + 3.0},
        {"total_precipitation_24hr": truth},
        kind="deterministic",
    )
    assert list(out) == ["total_precipitation_24hr"]
    assert out["total_precipitation_24hr"]["rmse_final"] == pytest.approx(3.0)


def test_load_forecast_reads_a_bare_lat_lon_field(tmp_path):
    xr = pytest.importorskip("xarray")
    path = tmp_path / "field.nc"
    xr.Dataset({"total_precipitation_24hr": (("lat", "lon"), np.ones((2, 3)))}).to_netcdf(path)
    data, kind = metrics.load_forecast(str(path), variables=["total_precipitation_24hr"])
    assert kind == "deterministic"
    assert data["total_precipitation_24hr"].shape == (2, 3)


def test_compare_forecasts_rejects_an_unknown_kind():
    field = {"total_precipitation_24hr": np.zeros((2, 2))}
    with pytest.raises(ValueError, match="kind"):
        metrics.compare_forecasts(field, field, kind="ensemble-mean")
