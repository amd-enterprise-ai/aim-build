# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Fail-closed device selection for the ORBIT-2 AIM."""

import os


def select_torch_device(cuda_available, accelerator_type=None):
    """Select CUDA/ROCm unless an explicit CPU profile is active."""
    requested = (accelerator_type or os.environ.get("AIM_ACCELERATOR_TYPE", "gpu")).strip().lower()
    if requested == "cpu":
        return "cpu"
    if requested != "gpu":
        raise ValueError("AIM_ACCELERATOR_TYPE must be 'gpu' or 'cpu' (got %r)" % requested)
    if cuda_available:
        return "cuda"
    raise RuntimeError(
        "ORBIT-2 GPU profile requires a CUDA/ROCm device "
        "(torch.cuda.is_available() is False). Select the CPU profile with "
        "AIM_ACCELERATOR_TYPE=cpu for CPU inference, or fix the accelerator runtime."
    )
