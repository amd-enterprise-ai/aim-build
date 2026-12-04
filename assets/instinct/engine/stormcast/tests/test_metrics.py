# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Unit tests for StormCast accuracy metrics — import the real module."""

import math

import metrics
import numpy as np
import pytest


def test_rmse_zero_on_identical_and_known_value():
    a = np.array([[1.0, 2.0]])
    assert metrics.rmse(a, a) == 0.0
    b = np.array([[4.0, 6.0]])
    assert metrics.rmse(b, a) == pytest.approx(np.sqrt(12.5))


def test_rmse_shape_mismatch_raises():
    with pytest.raises(ValueError, match="shape mismatch"):
        metrics.rmse(np.zeros((2, 2)), np.zeros((2, 3)))


def test_acc_perfect_match_is_one():
    rng = np.random.default_rng(0)
    field = rng.standard_normal((8, 10))
    assert metrics.acc(field, field) == pytest.approx(1.0)


def test_acc_without_climatology_ignores_constant_bias():
    truth = np.arange(12, dtype="float64").reshape(3, 4)
    assert metrics.acc(truth + 7.0, truth) == pytest.approx(1.0)
    assert metrics.acc(truth + 7.0, truth, climatology=0.0) < 1.0


def test_acc_constant_field_is_nan():
    field = np.ones((4, 4))
    assert math.isnan(metrics.acc(field, field))


def test_score_variable_perfect_rollout():
    rng = np.random.default_rng(0)
    truth = rng.standard_normal((3, 8, 10))
    s = metrics.score_variable(truth, truth)
    assert s["n_leads"] == 3
    assert s["rmse_mean"] == pytest.approx(0.0)
    assert s["rmse_final"] == pytest.approx(0.0)
    assert s["acc_mean"] == pytest.approx(1.0)


def test_score_variable_accepts_bare_2d_field():
    truth = np.ones((4, 4)) * 3.0
    cand = np.ones((4, 4)) * 5.0
    s = metrics.score_variable(cand, truth)
    assert s["n_leads"] == 1
    assert s["rmse"][0] == pytest.approx(2.0)


def test_compare_forecasts_orders_headline_vars():
    rng = np.random.default_rng(1)
    cand = {v: rng.standard_normal((2, 5, 5)) for v in ("t2m", "u10m", "refc")}
    ref = {v: rng.standard_normal((2, 5, 5)) for v in ("t2m", "u10m", "refc")}
    out = metrics.compare_forecasts(cand, ref)
    assert list(out.keys()) == ["u10m", "t2m", "refc"]
    for v in out:
        assert out[v]["rmse_mean"] > 0


class _ForecastArray:
    def __init__(self, values, dims):
        self.values = np.asarray(values)
        self.dims = list(dims)
        self.sizes = {dim: int(self.values.shape[i]) for i, dim in enumerate(self.dims)}

    def isel(self, index):
        data = self.values
        dims = list(self.dims)
        for key, position in index.items():
            axis = dims.index(key)
            data = np.take(data, position, axis=axis)
            del dims[axis]
        return _ForecastArray(data, dims)

    def transpose(self, *dims):
        order = [self.dims.index(dim) for dim in dims]
        return _ForecastArray(np.transpose(self.values, order), dims)


class _ForecastDataset:
    def __init__(self, arrays):
        self._arrays = arrays
        self.data_vars = arrays

    def __getitem__(self, key):
        return self._arrays[key]

    def close(self):
        return None


def _open_forecast(monkeypatch, arrays):
    import sys
    import types

    xarray = types.ModuleType("xarray")
    xarray.open_dataset = lambda _path: _ForecastDataset(arrays)
    monkeypatch.setitem(sys.modules, "xarray", xarray)


def test_load_forecast_drops_a_singleton_sample_axis(monkeypatch):
    field = np.arange(8, dtype="float32").reshape(1, 2, 1, 2, 2)
    _open_forecast(
        monkeypatch,
        {"t2m": _ForecastArray(field, ("time", "lead_time", "sample", "hrrr_y", "hrrr_x"))},
    )
    loaded = metrics.load_forecast("forecast.nc", variables=["t2m"])
    assert loaded["t2m"].shape == (2, 2, 2)
    np.testing.assert_array_equal(loaded["t2m"], field[0, :, 0])


def test_load_forecast_rejects_a_multi_member_sample_axis(monkeypatch):
    _open_forecast(
        monkeypatch,
        {
            "t2m": _ForecastArray(
                np.zeros((1, 1, 2, 2, 2), dtype="float32"),
                ("time", "lead_time", "sample", "hrrr_y", "hrrr_x"),
            )
        },
    )
    with pytest.raises(ValueError, match="sample length 2"):
        metrics.load_forecast("forecast.nc", variables=["t2m"])


def test_compare_forecasts_missing_var_raises():
    cand = {"t2m": np.zeros((1, 3, 3))}
    ref = {"u10m": np.zeros((1, 3, 3))}
    with pytest.raises(KeyError):
        metrics.compare_forecasts(cand, ref, variables=["t2m"])
