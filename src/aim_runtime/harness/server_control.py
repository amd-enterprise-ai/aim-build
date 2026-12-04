# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Restart the model server that ``validate`` started, for the adapter checks.

The CLI passes the functions that start the first process, stop a process, and
wait until it is ready. A restart calls that same start function, so the engine
command is the process that gets stopped. Dynamic mode's adapter watcher is
started beside that process by the start function: ``serve`` would start it
too, but then the runtime is the parent, and killing that parent leaves the
engine running.
"""

from __future__ import annotations

import logging
import os
import socket
import subprocess
import time
from collections.abc import Callable, Mapping
from urllib.parse import urlparse

from aim_runtime.config import AIMConfig

logger = logging.getLogger(__name__)

#: A restart has the weights cached, so it does not get the first start's budget.
RESTART_READY_TIMEOUT_SECONDS = 900

#: How long a restart waits for the previous server to free its port and VRAM.
RESTART_RELEASE_TIMEOUT_SECONDS = 120

#: VRAM above the pre-start reading that still counts as released. The driver
#: keeps a little after a process exits; a loaded model does not.
VRAM_RELEASE_TOLERANCE_MB = 256

_ADAPTER_ENV_KEYS = ("AIM_ADAPTER_MODE", "AIM_ADAPTER_SOURCE", "AIM_ADAPTER_REFRESH_INTERVAL")

StartServer = Callable[[AIMConfig], subprocess.Popen]
StopServer = Callable[[subprocess.Popen | None], None]
WaitReady = Callable[..., float]


class OwnedServer:
    """The model server ``validate`` started, which the adapter checks may restart.

    An adapter profile's first start has the caller's ``AIM_ADAPTER_*`` variables
    removed. The adapter checks require an unadapted baseline.
    """

    def __init__(
        self,
        harness,
        startup_timeout: int,
        profile: Mapping,
        *,
        start: StartServer,
        stop: StopServer,
        wait_ready: WaitReady,
    ) -> None:
        self.harness = harness
        self.startup_timeout = startup_timeout
        self._start = start
        self._stop = stop
        self._wait_ready = wait_ready
        self.process: subprocess.Popen | None = None
        self._vram_baseline = _read_vram_used()
        saved = _clear_adapter_env(profile)
        try:
            aim_config = AIMConfig.from_environment()
            self.url = f"http://localhost:{aim_config.port}"
            self.process = start(aim_config)
        finally:
            _restore_env(saved)

    def restart(self, env: Mapping[str, str]) -> str:
        """Stop the server, start it again with ``env`` added, and wait until ready."""
        self._stop(self.process)
        self.process = None
        _wait_for_server_release(self.url, self._vram_baseline)
        logger.info("Restarting model server with %s", ", ".join(f"{key}={value}" for key, value in env.items()))
        saved = {key: os.environ.get(key) for key in env}
        os.environ.update(env)
        try:
            self.process = self._start(AIMConfig.from_environment())
        finally:
            _restore_env(saved)
        ready_timeout = min(self.startup_timeout, RESTART_READY_TIMEOUT_SECONDS)
        self._wait_ready(self.harness, self.url, ready_timeout, self.process)
        return self.url

    def __enter__(self) -> "OwnedServer":
        return self

    def __exit__(self, *exc_info) -> None:
        self._stop(self.process)


def _clear_adapter_env(profile: Mapping) -> dict[str, str | None]:
    """Drop caller adapter settings for an adapter profile's baseline server."""
    from aim_runtime.harness.lora_checks import declared_adapter_token

    if declared_adapter_token(dict(profile)) is None:
        return {}
    saved = {key: os.environ.get(key) for key in _ADAPTER_ENV_KEYS}
    for key in _ADAPTER_ENV_KEYS:
        os.environ.pop(key, None)
    return saved


def _restore_env(saved: Mapping[str, str | None]) -> None:
    for key, value in saved.items():
        if value is None:
            os.environ.pop(key, None)
        else:
            os.environ[key] = value


def _wait_for_server_release(service_url: str, vram_baseline: list[int] | None) -> None:
    """Block until the stopped server no longer holds its port or allocated VRAM."""
    deadline = time.monotonic() + RESTART_RELEASE_TIMEOUT_SECONDS
    while True:
        port_busy = _port_accepts(service_url)
        gpu_busy = not _vram_released(vram_baseline)
        if not port_busy and not gpu_busy:
            return
        if time.monotonic() >= deadline:
            held = ", ".join(part for part, busy in (("port", port_busy), ("GPU memory", gpu_busy)) if busy)
            raise RuntimeError(f"Previous model server still holds its {held} after {RESTART_RELEASE_TIMEOUT_SECONDS}s")
        time.sleep(0.5)


def _port_accepts(service_url: str) -> bool:
    parsed = urlparse(service_url)
    if parsed.port is None:
        return False
    try:
        with socket.create_connection((parsed.hostname or "127.0.0.1", parsed.port), timeout=0.2):
            return True
    except OSError:
        return False


def _read_vram_used() -> list[int] | None:
    """Allocated VRAM per visible GPU, in detection order. None if unreadable."""
    from aim_runtime.gpu_detector import GPUDetector

    try:
        gpus = GPUDetector().gpus
    except Exception:
        logger.warning("Could not read GPU memory; continuing the restart", exc_info=True)
        return None
    if gpus is None:
        return None
    return [gpu.vram_used for gpu in gpus]


def _vram_released(baseline: list[int] | None) -> bool:
    """True when allocated VRAM is back to the pre-start reading, within tolerance.

    ``baseline`` is None when that reading failed. An unreadable counter cannot
    be waited on, so the restart proceeds.
    """
    if baseline is None:
        return True
    current = _read_vram_used()
    if current is None:
        return True
    if len(current) != len(baseline):
        return False
    return all(used <= base + VRAM_RELEASE_TOLERANCE_MB for used, base in zip(current, baseline))
