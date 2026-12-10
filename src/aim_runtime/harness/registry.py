# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""The harnesses aim-runtime ships, for images that bring no ``harness.py`` of their own.

Each class names the engines it drives in ``SUPPORTED_ENGINES``; an engine named
by none of them needs the image's own harness. A new engine family adds its
harness here and nowhere else.
"""

from aim_runtime.harness import ModelHarness
from aim_runtime.harness.sglang_harness import SglangHarness
from aim_runtime.harness.vllm_harness import VLLMHarness

BUILTIN_HARNESSES: tuple[type[ModelHarness], ...] = (VLLMHarness, SglangHarness)


def builtin_harness_for(engine: str) -> type[ModelHarness] | None:
    """The shipped harness that drives ``engine``, or None when the image must ship its own."""
    return next((cls for cls in BUILTIN_HARNESSES if engine in getattr(cls, "SUPPORTED_ENGINES", ())), None)
