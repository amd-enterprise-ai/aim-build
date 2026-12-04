# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Tests for restarting the server ``validate`` owns."""

import os
from unittest.mock import Mock, patch

import pytest

from aim_runtime.harness import server_control
from aim_runtime.harness.server_control import (
    RESTART_RELEASE_TIMEOUT_SECONDS,
    VRAM_RELEASE_TOLERANCE_MB,
    OwnedServer,
)


def _server(start, profile=None):
    with patch.object(server_control.AIMConfig, "from_environment", return_value=Mock(port=9)):
        return OwnedServer(
            Mock(),
            30,
            {} if profile is None else profile,
            start=start,
            stop=Mock(),
            wait_ready=Mock(),
        )


def _freeze_clock(monkeypatch, readings):
    monkeypatch.setattr(server_control.time, "monotonic", Mock(side_effect=readings))
    monkeypatch.setattr(server_control.time, "sleep", lambda seconds: None)


def test_baseline_is_recorded_before_the_first_start(monkeypatch):
    order = []

    def read():
        order.append("vram")
        return [40]

    def start(config):
        order.append("start")
        return Mock()

    monkeypatch.setattr(server_control, "_read_vram_used", read)
    _server(start)

    assert order == ["vram", "start"]


def test_adapter_profile_drops_caller_adapter_settings_only_while_starting(monkeypatch):
    monkeypatch.setenv("AIM_ADAPTER_MODE", "dynamic")
    monkeypatch.setenv("AIM_ADAPTER_SOURCE", "/tmp/user-adapters")
    monkeypatch.setenv("AIM_ADAPTER_REFRESH_INTERVAL", "30")
    seen = {}

    def start(config):
        seen["mode"] = os.environ.get("AIM_ADAPTER_MODE")
        seen["source"] = os.environ.get("AIM_ADAPTER_SOURCE")
        seen["refresh"] = os.environ.get("AIM_ADAPTER_REFRESH_INTERVAL")
        return Mock()

    monkeypatch.setattr(server_control, "_read_vram_used", lambda: [])
    _server(start, profile={"metadata": {"features": ["adapters"]}})

    assert seen == {"mode": None, "source": None, "refresh": None}
    assert os.environ["AIM_ADAPTER_MODE"] == "dynamic"
    assert os.environ["AIM_ADAPTER_SOURCE"] == "/tmp/user-adapters"
    assert os.environ["AIM_ADAPTER_REFRESH_INTERVAL"] == "30"


def test_restart_uses_the_same_start_and_restores_the_environment(monkeypatch):
    seen = {}

    def release(url, baseline):
        seen["release"] = (url, baseline)

    def start(config):
        seen["during"] = os.environ.get("AIM_ADAPTER_MODE")
        seen["config"] = config
        return Mock()

    def from_environment():
        seen["built_while"] = os.environ.get("AIM_ADAPTER_MODE")
        return Mock(port=9)

    monkeypatch.setattr(server_control, "_read_vram_used", lambda: [40])
    monkeypatch.setattr(server_control, "_wait_for_server_release", release)
    server = _server(start)
    monkeypatch.setattr(server_control.AIMConfig, "from_environment", from_environment)

    server.restart({"AIM_ADAPTER_MODE": "dynamic", "AIM_ADAPTER_SOURCE": "/tmp/nulls"})

    assert seen["release"] == ("http://localhost:9", [40])
    assert seen["during"] == "dynamic"
    assert seen["built_while"] == "dynamic"
    assert "AIM_ADAPTER_MODE" not in os.environ
    assert "AIM_ADAPTER_SOURCE" not in os.environ


def test_release_returns_when_the_port_is_free_and_vram_is_back(monkeypatch):
    seen = {}

    def port_accepts(url):
        seen["url"] = url
        return False

    monkeypatch.setattr(server_control, "_port_accepts", port_accepts)
    monkeypatch.setattr(server_control, "_vram_released", lambda baseline: True)

    server_control._wait_for_server_release("http://localhost:9", [40])

    assert seen["url"] == "http://localhost:9"


def test_release_fails_when_the_port_stays_open(monkeypatch):
    monkeypatch.setattr(server_control, "_port_accepts", lambda url: True)
    monkeypatch.setattr(server_control, "_vram_released", lambda baseline: True)
    _freeze_clock(monkeypatch, [0, 0, RESTART_RELEASE_TIMEOUT_SECONDS])

    with pytest.raises(RuntimeError, match="port"):
        server_control._wait_for_server_release("http://localhost:9", [40])


def test_vram_within_tolerance_counts_as_released(monkeypatch):
    monkeypatch.setattr(server_control, "_read_vram_used", lambda: [1000 + VRAM_RELEASE_TOLERANCE_MB])

    assert server_control._vram_released([1000]) is True


def test_release_fails_when_allocated_vram_stays_above_tolerance(monkeypatch):
    monkeypatch.setattr(server_control, "_port_accepts", lambda url: False)
    monkeypatch.setattr(server_control, "_read_vram_used", lambda: [1000 + VRAM_RELEASE_TOLERANCE_MB + 1])
    _freeze_clock(monkeypatch, [0, 0, RESTART_RELEASE_TIMEOUT_SECONDS])

    with pytest.raises(RuntimeError, match="GPU memory"):
        server_control._wait_for_server_release("http://localhost:9", [1000])


def test_a_changed_gpu_count_does_not_count_as_released(monkeypatch):
    monkeypatch.setattr(server_control, "_read_vram_used", lambda: [100, 100])

    assert server_control._vram_released([100]) is False


def test_an_unreadable_reading_does_not_block(monkeypatch):
    monkeypatch.setattr(server_control, "_read_vram_used", lambda: None)

    assert server_control._vram_released([1000]) is True


def test_an_unreadable_baseline_does_not_block(monkeypatch):
    def fail_read():
        raise AssertionError("a missing baseline must not be re-read")

    monkeypatch.setattr(server_control, "_read_vram_used", fail_read)
    monkeypatch.setattr(server_control, "_port_accepts", lambda url: False)

    server_control._wait_for_server_release("http://localhost:9", None)
