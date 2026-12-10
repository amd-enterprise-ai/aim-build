# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""VLLMHarness — the harness aim-runtime ships for vLLM and vLLM-Omni images.

The checks, the benchmark and the evaluation are those of
:class:`~aim_runtime.harness.openai_compatible_harness.OpenAICompatibleHarness`.
An image's own harness may subclass this one, as the Whisper AIM does.
"""

from typing import ClassVar

from aim_common.object_model import Engine
from aim_runtime.harness.openai_compatible_harness import OpenAICompatibleHarness


class VLLMHarness(OpenAICompatibleHarness):
    """Default harness for vLLM and vLLM-Omni images."""

    SUPPORTED_ENGINES: ClassVar[frozenset[str]] = frozenset({Engine.VLLM, Engine.VLLM_OMNI})
    DEFAULT_ENGINE: ClassVar[Engine] = Engine.VLLM
