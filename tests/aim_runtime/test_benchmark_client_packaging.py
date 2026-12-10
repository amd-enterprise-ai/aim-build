# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Contract between the base image and the benchmark client it ships.

The image installs vLLM's CPU-only client into a virtualenv, and the runtime runs
it from a fixed path. Nothing at runtime can detect a mismatch between the two: an
SGLang image would fall back to ``vllm`` on ``PATH``, which it does not have, and
fail only in the GPU benchmark. So the agreement is asserted here instead.
"""

from __future__ import annotations

from pathlib import Path

import pytest

from aim_runtime.benchmarking import IN_IMAGE_BENCH_CLIENT_COMMAND

REPO_ROOT = Path(__file__).resolve().parents[2]

#: Base Dockerfiles that can ship the benchmark client.
DOCKERFILES = ("docker/Dockerfile.aim-instinct-base",)

#: Directory the Dockerfiles create the virtualenv in.
BENCH_VENV_DIR = str(Path(IN_IMAGE_BENCH_CLIENT_COMMAND).parent.parent)


@pytest.fixture(params=DOCKERFILES)
def dockerfile(request) -> str:
    return (REPO_ROOT / request.param).read_text()


def test_the_build_creates_the_virtualenv_the_runtime_runs_the_client_from(dockerfile: str) -> None:
    assert f"python3 -m venv {BENCH_VENV_DIR}" in dockerfile
    assert f"{BENCH_VENV_DIR}/bin/pip install" in dockerfile


def test_the_build_proves_the_client_runs(dockerfile: str) -> None:
    """A client that cannot start must fail the build, not the GPU benchmark."""
    assert f"{IN_IMAGE_BENCH_CLIENT_COMMAND} bench serve --help" in dockerfile


def test_the_install_is_opt_in_per_base_target(dockerfile: str) -> None:
    assert "ARG INSTALL_BENCHMARK_CLIENT=false" in dockerfile
