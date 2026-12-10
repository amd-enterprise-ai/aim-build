# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""The harnesses aim-runtime ships, and which engine each one drives."""

import pytest

from aim_common.object_model import Engine
from aim_runtime.config import SERVING_ENGINES
from aim_runtime.harness.openai_compatible_harness import OpenAICompatibleHarness
from aim_runtime.harness.registry import BUILTIN_HARNESSES, builtin_harness_for
from aim_runtime.harness.sglang_harness import SglangHarness
from aim_runtime.harness.vllm_harness import VLLMHarness


def test_no_engine_has_two_shipped_harnesses():
    engines = [engine for cls in BUILTIN_HARNESSES for engine in cls.SUPPORTED_ENGINES]

    assert len(engines) == len(set(engines))


@pytest.mark.parametrize("harness_class", BUILTIN_HARNESSES)
def test_a_shipped_harness_defaults_to_an_engine_it_drives(harness_class):
    assert harness_class.DEFAULT_ENGINE in harness_class.SUPPORTED_ENGINES


@pytest.mark.parametrize(
    ("engine", "harness_class"),
    [(Engine.VLLM, VLLMHarness), (Engine.VLLM_OMNI, VLLMHarness), (Engine.SGLANG, SglangHarness)],
)
def test_each_openai_engine_has_its_own_harness(engine, harness_class):
    assert builtin_harness_for(engine.value) is harness_class
    assert issubclass(harness_class, OpenAICompatibleHarness)


def test_every_other_serving_engine_needs_the_image_harness():
    shipped = {engine for cls in BUILTIN_HARNESSES for engine in cls.SUPPORTED_ENGINES}

    assert {engine for engine in SERVING_ENGINES if engine not in shipped} == {Engine.BENTOML}
    assert builtin_harness_for(Engine.BENTOML.value) is None


def test_the_shared_base_drives_no_engine_itself():
    assert OpenAICompatibleHarness.SUPPORTED_ENGINES == frozenset()
    assert OpenAICompatibleHarness not in BUILTIN_HARNESSES
