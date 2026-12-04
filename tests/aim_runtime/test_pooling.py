# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT
"""The pooling registry the harness checks, the warmup and the benchmark client read."""

import pytest

from aim_common.object_model import Modality
from aim_runtime.harness.vllm_harness import VLLMHarness
from aim_runtime.pooling import POOLING_ENDPOINTS


def test_every_pooling_modality_is_registered():
    assert set(POOLING_ENDPOINTS) == {modality for modality in Modality if modality.is_pooling}


def test_check_names_are_unique():
    names = [endpoint.check for endpoint in POOLING_ENDPOINTS.values()]

    assert len(names) == len(set(names))


@pytest.mark.parametrize("modality", list(POOLING_ENDPOINTS), ids=str)
def test_harness_lists_the_check_for_its_modality_only(modality):
    endpoint = POOLING_ENDPOINTS[modality]
    info = next(info for info in VLLMHarness.CHECKS if info.name == endpoint.check)

    assert info.applies_to == frozenset({modality})
    assert info.description == endpoint.description


def test_payload_names_the_model_and_keeps_the_request():
    endpoint = POOLING_ENDPOINTS[Modality.RERANK]

    payload = endpoint.payload("served-name")

    assert payload["model"] == "served-name"
    assert payload["documents"] == endpoint.request["documents"]
    assert "model" not in endpoint.request
