# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Request-boundary validation and startup settings for CorrDiff configuration."""

import importlib
import os

import config
import pytest
from errors import BadRequest


@pytest.mark.parametrize("value", [1, 3, config.MAX_NUM_SAMPLES])
def test_require_num_samples_accepts_supported_range(value):
    assert config.require_num_samples(value) == value


@pytest.mark.parametrize("value", [0, -1, config.MAX_NUM_SAMPLES + 1])
def test_require_num_samples_rejects_unsupported_range(value):
    with pytest.raises(BadRequest, match="num_samples must be in"):
        config.require_num_samples(value)


def test_require_num_samples_rejects_non_integer():
    with pytest.raises(BadRequest, match="num_samples must be an integer"):
        config.require_num_samples("many")


def test_profile_default_num_samples_is_within_bound():
    assert 1 <= config.NUM_SAMPLES <= config.MAX_NUM_SAMPLES


@pytest.mark.parametrize("value", [0, 7, config.MAX_SEED])
def test_require_seed_accepts_supported_range(value):
    assert config.require_seed(value) == value


@pytest.mark.parametrize("value", [-1, config.MAX_SEED + 1])
def test_require_seed_rejects_unsupported_range(value):
    with pytest.raises(BadRequest, match="seed must be in"):
        config.require_seed(value)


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
        assert os.environ["EARTH2STUDIO_CACHE"] == "/workspace/model-cache"
        assert os.environ["EARTH2STUDIO_MODEL_CACHE"] == "/workspace/model-cache"
    finally:
        monkeypatch.undo()
        _reload_config()


def test_warmup_defaults_on(monkeypatch):
    monkeypatch.delenv("CORRDIFF_WARMUP_ON_STARTUP", raising=False)
    reloaded = _reload_config()
    try:
        assert reloaded.WARMUP_ON_STARTUP is True
    finally:
        monkeypatch.undo()
        _reload_config()


def test_warmup_off_when_disabled(monkeypatch):
    monkeypatch.setenv("CORRDIFF_WARMUP_ON_STARTUP", "0")
    reloaded = _reload_config()
    try:
        assert reloaded.WARMUP_ON_STARTUP is False
    finally:
        monkeypatch.undo()
        _reload_config()
