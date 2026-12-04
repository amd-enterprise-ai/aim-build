# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Weight cache, startup load, and output retention settings."""

import importlib
import os

import config


def _reload(monkeypatch, **env):
    for key, value in env.items():
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    return importlib.reload(config)


def _restore(monkeypatch):
    monkeypatch.undo()
    importlib.reload(config)


def test_weight_cache_follows_aim_cache_path(monkeypatch):
    try:
        c = _reload(monkeypatch, AIM_CACHE_PATH="/mnt/aim-cache", ORBIT2_HF_CACHE=None)
        assert c.CACHE_DIR == "/mnt/aim-cache"
        assert os.environ["HF_HOME"] == "/mnt/aim-cache"
        assert c.HF_HUB_CACHE == "/mnt/aim-cache/hub"
        assert c.WEIGHT_LINK_DIR == "/mnt/aim-cache/orbit2-weights"
    finally:
        _restore(monkeypatch)


def test_weight_cache_defaults_when_aim_cache_path_unset(monkeypatch):
    try:
        c = _reload(monkeypatch, AIM_CACHE_PATH=None, ORBIT2_HF_CACHE=None)
        assert c.CACHE_DIR == "/workspace/model-cache"
        assert os.environ["HF_HOME"] == "/workspace/model-cache"
        assert c.WEIGHT_LINK_DIR == "/workspace/model-cache/orbit2-weights"
    finally:
        _restore(monkeypatch)


def test_link_dir_override_keeps_the_hub_cache(monkeypatch):
    try:
        c = _reload(monkeypatch, AIM_CACHE_PATH="/mnt/aim-cache", ORBIT2_HF_CACHE="/scratch/links")
        assert c.WEIGHT_LINK_DIR == "/scratch/links"
        assert c.HF_HUB_CACHE == "/mnt/aim-cache/hub"
    finally:
        _restore(monkeypatch)


def test_warmup_defaults_on(monkeypatch):
    try:
        assert _reload(monkeypatch, ORBIT2_WARMUP_ON_STARTUP=None).WARMUP_ON_STARTUP is True
    finally:
        _restore(monkeypatch)


def test_warmup_off_when_disabled(monkeypatch):
    try:
        assert _reload(monkeypatch, ORBIT2_WARMUP_ON_STARTUP="0").WARMUP_ON_STARTUP is False
    finally:
        _restore(monkeypatch)


def test_output_keep_defaults_and_parses(monkeypatch):
    try:
        assert _reload(monkeypatch, ORBIT2_OUTPUT_KEEP=None).OUTPUT_KEEP == 4
        assert _reload(monkeypatch, ORBIT2_OUTPUT_KEEP="9").OUTPUT_KEEP == 9
        assert _reload(monkeypatch, ORBIT2_OUTPUT_KEEP="many").OUTPUT_KEEP == 4
    finally:
        _restore(monkeypatch)
