# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Unit tests for the CorrDiff accuracy metrics (numpy only).

Imports the real ``metrics`` module — CRPS must reduce to MAE for a single
member, match the closed-form estimator for a small ensemble, and vanish for a
perfect deterministic forecast.
"""

import metrics
import numpy as np
import pytest


def test_rmse_zero_on_identical_and_known_value():
    a = np.array([[1.0, 2.0]])
    assert metrics.rmse(a, a) == 0.0
    b = np.array([[4.0, 6.0]])
    assert metrics.rmse(b, a) == pytest.approx(np.sqrt(12.5))


def test_crps_single_member_is_mae():
    members = np.array([[[3.0, 1.0]]])
    truth = np.array([[1.0, 1.0]])
    crps = metrics.crps_ensemble(members, truth)
    assert crps.shape == truth.shape
    np.testing.assert_allclose(crps, np.array([[2.0, 0.0]]))


def test_crps_two_member_closed_form():
    members = np.array([[[0.0]], [[2.0]]])
    truth = np.array([[1.0]])
    crps = metrics.crps_ensemble(members, truth)
    assert float(crps[0, 0]) == pytest.approx(0.5)


def test_crps_perfect_deterministic_forecast_is_zero():
    truth = np.array([[10.0, -5.0], [0.0, 3.0]])
    members = np.stack([truth, truth, truth])
    crps = metrics.crps_ensemble(members, truth)
    np.testing.assert_allclose(crps, 0.0, atol=1e-12)


def test_crps_grid_mismatch_raises():
    with pytest.raises(ValueError):
        metrics.crps_ensemble(np.zeros((2, 4, 4)), np.zeros((4, 5)))


def test_score_variable_perfect_deterministic():
    rng = np.random.default_rng(0)
    truth = rng.standard_normal((8, 10))
    s = metrics.score_variable(truth, truth)
    assert s["rmse"] == pytest.approx(0.0)
    assert s["crps"] == pytest.approx(0.0, abs=1e-12)
    assert s["n_members"] == 1
    assert s["nrmse"] == pytest.approx(0.0)


def test_score_variable_ensemble_mean_rmse_zero_but_crps_reflects_spread():
    rng = np.random.default_rng(0)
    field = rng.standard_normal((3, 8, 10))
    s = metrics.score_variable(field, field)
    assert s["rmse"] == pytest.approx(0.0)
    assert s["crps"] > 0.0
    assert s["n_members"] == 3
    assert s["ref_std"] > 0


def test_score_variable_accepts_bare_2d_field():
    truth = np.ones((4, 4))
    cand = np.full((4, 4), 2.0)
    s = metrics.score_variable(cand, truth)
    assert s["n_members"] == 1
    assert s["rmse"] == pytest.approx(1.0)
    assert s["crps"] == pytest.approx(1.0)


def test_compare_forecasts_orders_and_scores_shared_vars():
    rng = np.random.default_rng(1)
    cand = {v: rng.standard_normal((2, 5, 5)) for v in ("t2m", "u10m")}
    ref = {v: rng.standard_normal((2, 5, 5)) for v in ("t2m", "u10m")}
    out = metrics.compare_forecasts(cand, ref)
    assert list(out.keys()) == ["t2m", "u10m"]
    for v in out:
        assert out[v]["rmse"] > 0
        assert out[v]["crps"] > 0


def test_compare_forecasts_missing_var_raises():
    cand = {"t2m": np.zeros((1, 3, 3))}
    ref = {"u10m": np.zeros((1, 3, 3))}
    with pytest.raises(KeyError):
        metrics.compare_forecasts(cand, ref, variables=["t2m"])
