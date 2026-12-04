# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Request-boundary validation for StormCast configuration."""

import importlib
import os

import config
import pytest
from errors import BadRequest


@pytest.mark.parametrize("value", [1, config.MAX_FORECAST_STEPS])
def test_require_forecast_steps_accepts_supported_range(value):
    assert config.require_forecast_steps(value) == value


@pytest.mark.parametrize("value", [0, -1, config.MAX_FORECAST_STEPS + 1])
def test_require_forecast_steps_rejects_unsupported_range(value):
    with pytest.raises(BadRequest, match="forecast_steps must be in"):
        config.require_forecast_steps(value)


@pytest.mark.parametrize("value", [1, config.MAX_NUM_SAMPLES, "2", 2.0])
def test_require_num_samples_accepts_supported_range(value):
    assert config.require_num_samples(value) == int(value)


@pytest.mark.parametrize("value", [0, -1, config.MAX_NUM_SAMPLES + 1, True, 1.5, "nope"])
def test_require_num_samples_rejects_unsupported_values(value):
    with pytest.raises(BadRequest, match="num_samples must be"):
        config.require_num_samples(value)


@pytest.mark.parametrize("value", [0, 7, config.MAX_SEED, "3"])
def test_require_seed_accepts_supported_range(value):
    assert config.require_seed(value) == int(value)


@pytest.mark.parametrize("value", [-1, config.MAX_SEED + 1, True, 1.5, "nope"])
def test_require_seed_rejects_unsupported_values(value):
    with pytest.raises(BadRequest, match="seed must be an integer"):
        config.require_seed(value)


def test_output_budget_allows_each_limit_and_rejects_the_combination():
    one_member_full_horizon = config.require_output_budget(1, config.MAX_FORECAST_STEPS)
    eight_members_one_step = config.require_output_budget(config.MAX_NUM_SAMPLES, 1)
    assert one_member_full_horizon <= config.MAX_OUTPUT_BYTES
    assert eight_members_one_step <= config.MAX_OUTPUT_BYTES
    assert config.output_nbytes(config.MAX_NUM_SAMPLES, config.MAX_FORECAST_STEPS) > config.MAX_OUTPUT_BYTES
    with pytest.raises(BadRequest, match="byte limit"):
        config.require_output_budget(config.MAX_NUM_SAMPLES, config.MAX_FORECAST_STEPS)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        ("", ""),
        (None, ""),
        ("2024-06-01T00:00:00", "2024-06-01T00:00:00"),
        ("2024-06-01T00:00:00Z", "2024-06-01T00:00:00"),
    ],
)
def test_require_init_time_accepts_empty_and_iso8601(value, expected):
    assert config.require_init_time(value) == expected


def test_require_init_time_rejects_malformed_text():
    with pytest.raises(BadRequest, match="valid ISO 8601"):
        config.require_init_time("not-a-date")


def test_output_nbytes_counts_lead_zero_and_float32():
    assert config.output_nbytes(2, 1) == 2 * 2 * 99 * 512 * 640 * 4


def _reload_config():
    importlib.reload(config)
    return config


def test_weight_cache_follows_aim_cache_path(monkeypatch):
    monkeypatch.setenv("AIM_CACHE_PATH", "/mnt/aim-cache")
    reloaded = _reload_config()
    try:
        assert reloaded.CACHE_DIR == "/mnt/aim-cache"
        assert os.environ["HF_HOME"] == "/mnt/aim-cache"
        assert os.environ["HF_DATASETS_CACHE"] == "/mnt/aim-cache"
        assert os.environ["EARTH2STUDIO_CACHE"] == "/mnt/aim-cache"
        assert os.environ["EARTH2STUDIO_MODEL_CACHE"] == "/mnt/aim-cache"
    finally:
        monkeypatch.undo()
        _reload_config()


def test_weight_cache_defaults_when_aim_cache_path_unset(monkeypatch):
    monkeypatch.delenv("AIM_CACHE_PATH", raising=False)
    reloaded = _reload_config()
    try:
        assert reloaded.CACHE_DIR == "/workspace/model-cache"
        assert os.environ["HF_HOME"] == "/workspace/model-cache"
        assert os.environ["HF_DATASETS_CACHE"] == "/workspace/model-cache"
        assert os.environ["EARTH2STUDIO_CACHE"] == "/workspace/model-cache"
        assert os.environ["EARTH2STUDIO_MODEL_CACHE"] == "/workspace/model-cache"
    finally:
        monkeypatch.undo()
        _reload_config()


def test_warmup_defaults_on(monkeypatch):
    monkeypatch.delenv("STORMCAST_WARMUP_ON_STARTUP", raising=False)
    reloaded = _reload_config()
    try:
        assert reloaded.WARMUP_ON_STARTUP is True
    finally:
        monkeypatch.undo()
        _reload_config()


def test_warmup_off_when_disabled(monkeypatch):
    monkeypatch.setenv("STORMCAST_WARMUP_ON_STARTUP", "0")
    reloaded = _reload_config()
    try:
        assert reloaded.WARMUP_ON_STARTUP is False
    finally:
        monkeypatch.undo()
        _reload_config()
