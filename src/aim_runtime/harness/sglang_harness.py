# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""SglangHarness — the harness aim-runtime ships for SGLang LLM images.

The checks, the benchmark and the evaluation are those of
:class:`~aim_runtime.harness.openai_compatible_harness.OpenAICompatibleHarness`;
SGLang's request fields and argument checks come from ``SglangEngine``.
"""

from typing import ClassVar

from aim_common.object_model import Engine
from aim_runtime.harness.openai_compatible_harness import OpenAICompatibleHarness


class SglangHarness(OpenAICompatibleHarness):
    """Default harness for SGLang LLM images."""

    SUPPORTED_ENGINES: ClassVar[frozenset[str]] = frozenset({Engine.SGLANG})
    DEFAULT_ENGINE: ClassVar[Engine] = Engine.SGLANG
