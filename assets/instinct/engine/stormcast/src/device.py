# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Torch device selection for the StormCast AIM. Stdlib only."""

import os


def select_torch_device(cuda_available, accelerator_type=None):
    """Pick the torch device for this process.

    CPU is allowed only when the active profile requested it
    (``AIM_ACCELERATOR_TYPE=cpu``). A GPU profile with no visible CUDA/ROCm
    device raises instead of silently running on CPU.
    """
    requested = (accelerator_type or os.environ.get("AIM_ACCELERATOR_TYPE", "gpu")).strip().lower()
    if requested == "cpu":
        return "cpu"
    if cuda_available:
        return "cuda"
    raise RuntimeError(
        "StormCast GPU profile requires a CUDA/ROCm device "
        "(torch.cuda.is_available() is False). Use the CPU profile "
        "(accelerator_type: cpu) for CPU inference, or fix the ROCm install."
    )
