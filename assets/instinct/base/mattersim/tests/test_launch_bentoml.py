# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Tests for the BentoML launcher that sizes CPU thread pools to the container's CPU limit."""

import importlib.util
import sys
from pathlib import Path

import pytest

BASE = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("mattersim_launch_bentoml", BASE / "src" / "launch_bentoml.py")
launch = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(launch)


def test_unset_thread_counts_follow_the_cpu_limit():
    assert launch.thread_env({}, 16) == {"OMP_NUM_THREADS": "16", "MKL_NUM_THREADS": "16", "OPENBLAS_NUM_THREADS": "16"}


def test_an_operator_omp_setting_is_kept():
    assert launch.thread_env({"OMP_NUM_THREADS": "4"}, 16) == {}


def test_only_the_unset_variables_are_filled_in():
    assert launch.thread_env({"MKL_NUM_THREADS": "2"}, 8) == {"OMP_NUM_THREADS": "8", "OPENBLAS_NUM_THREADS": "8"}


def test_main_sets_the_threads_and_execs_bentoml_with_the_runtime_arguments(monkeypatch):
    for name in launch.THREAD_VARS:
        monkeypatch.delenv(name, raising=False)
    monkeypatch.setattr(launch, "available_cores", lambda: 12)
    calls = []
    monkeypatch.setattr(launch.os, "execvp", lambda file, args: calls.append((file, args)))
    launch.main(["--working-dir", "/workspace/model", "--arg", "port=8000"])
    assert calls == [
        (
            sys.executable,
            [sys.executable, "-m", "bentoml", "serve", "--working-dir", "/workspace/model", "--arg", "port=8000"],
        )
    ]
    assert all(launch.os.environ[name] == "12" for name in launch.THREAD_VARS)


@pytest.mark.parametrize(("quota", "expected"), [("1600000 100000", 16), ("150000 100000", 1)])
def test_available_cores_reads_the_cgroup_v2_quota(monkeypatch, tmp_path, quota, expected):
    cpu_detector = pytest.importorskip("aim_runtime.cpu_detector")
    cpu_max = tmp_path / "cpu.max"
    cpu_max.write_text(quota + "\n")
    monkeypatch.setattr(cpu_detector, "CGROUP_V2_CPU_MAX", str(cpu_max))
    assert launch.available_cores() == expected
