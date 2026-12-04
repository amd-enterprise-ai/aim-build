# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""GPU profiles must not silently fall back to CPU."""

import pytest
from device import select_torch_device


def test_gpu_profile_uses_cuda_when_available():
    assert select_torch_device(True, accelerator_type="gpu") == "cuda"


def test_gpu_profile_raises_without_cuda():
    with pytest.raises(RuntimeError, match="requires a CUDA/ROCm device"):
        select_torch_device(False, accelerator_type="gpu")


def test_cpu_profile_uses_cpu_even_if_cuda_is_visible():
    assert select_torch_device(True, accelerator_type="cpu") == "cpu"


def test_default_env_is_gpu(monkeypatch):
    monkeypatch.delenv("AIM_ACCELERATOR_TYPE", raising=False)
    with pytest.raises(RuntimeError, match="requires a CUDA/ROCm device"):
        select_torch_device(False)


def test_env_cpu_allows_cpu(monkeypatch):
    monkeypatch.setenv("AIM_ACCELERATOR_TYPE", "cpu")
    assert select_torch_device(False) == "cpu"


def test_unknown_accelerator_type_is_rejected():
    with pytest.raises(ValueError, match="must be 'gpu' or 'cpu'"):
        select_torch_device(True, accelerator_type="tpu")
