# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Tests for engine and accelerator capability checks."""

from __future__ import annotations

from copy import deepcopy
from typing import Any

import pytest

from aim_common import Engine, ProfileMetadata
from aim_runtime.engines.capabilities import (
    ENGINE_GFX_ARCHS,
    SGLANG_IMAGE_TAG_GFX_ARCHS,
    aiter_settings,
    capability_errors,
    image_gfx_arch,
    image_tag_errors,
    image_tag_gfx_arch,
)
from aim_runtime.profile_validator import ProfileCapabilityError, ProfileValidator

GPU_PROFILE: dict[str, Any] = {
    "metadata": {
        "accelerator_count": 1,
        "accelerator_model": "MI300X",
        "accelerator_type": "gpu",
        "engine": "vllm",
        "metric": "latency",
        "precision": "fp16",
        "type": "general",
    },
    "engine_args": {"tensor-parallel-size": 1},
    "env_vars": {"VLLM_ROCM_USE_AITER": "1"},
}

CPU_PROFILE: dict[str, Any] = {
    "metadata": {
        "accelerator_count": 1,
        "accelerator_model": "EPYC_9965",
        "accelerator_type": "cpu",
        "engine": "vllm",
        "metric": "latency",
        "precision": "bf16",
        "type": "general",
    },
    "engine_args": {},
    "env_vars": {},
}


def _metadata(accelerator_model: str, engine: str = "vllm", accelerator_type: str = "gpu") -> ProfileMetadata:
    data = {**GPU_PROFILE["metadata"], "accelerator_model": accelerator_model, "engine": engine}
    data["accelerator_type"] = accelerator_type
    return ProfileMetadata.model_validate(data)


class TestAiter:
    def test_enabled_variable_counts(self) -> None:
        assert aiter_settings({}, {"VLLM_ROCM_USE_AITER": "1"}) == ["VLLM_ROCM_USE_AITER"]

    def test_disabled_variable_does_not_count(self) -> None:
        assert aiter_settings({}, {"VLLM_ROCM_USE_AITER": "0", "SGLANG_USE_AITER": "false"}) == []

    def test_backend_value_counts(self) -> None:
        assert aiter_settings({"attention-backend": "ROCM_AITER_FA"}, {}) == ["--attention-backend"]

    def test_nested_and_json_values_count(self) -> None:
        args = {"attention-config": {"full_attention": "ROCM_AITER_UNIFIED_ATTN"}, "x": '{"backend": "aiter"}'}
        assert aiter_settings(args, {}) == ["--attention-config", "--x"]

    def test_aiter_is_matched_as_a_word_not_inside_other_words(self) -> None:
        args = {"tokenizer": "/models/waiter-tokenizer", "served-model-name": "waiter", "moe-backend": "triton_aiter"}
        assert aiter_settings(args, {}) == ["--moe-backend"]

    def test_aiter_is_matched_as_a_word_in_variable_names(self) -> None:
        env = {
            "VLLM_ROCM_USE_AITER": "1",
            "VLLM_ROCM_USE_AITER_MHA": "1",
            "SGLANG_USE_AITER": "1",
            "AITER_ENABLE_VSKIP": "1",
            "WAITER_TIMEOUT": "30",
        }
        assert aiter_settings({}, env) == [
            "VLLM_ROCM_USE_AITER",
            "VLLM_ROCM_USE_AITER_MHA",
            "SGLANG_USE_AITER",
            "AITER_ENABLE_VSKIP",
        ]

    def test_a_cpu_profile_with_a_waiter_variable_loads(self) -> None:
        assert capability_errors(_metadata("EPYC_9965", accelerator_type="cpu"), {}, {"WAITER_TIMEOUT": "30"}) == []

    def test_a_cpu_profile_naming_a_waiter_path_loads(self) -> None:
        assert (
            capability_errors(
                _metadata("EPYC_9965", accelerator_type="cpu"), {"tokenizer": "/models/waiter-tokenizer"}, {}
            )
            == []
        )

    def test_aiter_on_a_cpu_profile_is_an_error(self) -> None:
        errors = capability_errors(_metadata("EPYC_9965", accelerator_type="cpu"), {}, {"VLLM_ROCM_USE_AITER": "1"})
        assert errors and "AMD GPUs only" in errors[0]

    def test_aiter_on_an_amd_gpu_is_fine(self) -> None:
        assert capability_errors(_metadata("MI250X"), {}, {"VLLM_ROCM_USE_AITER": "1"}) == []


class TestEngineArchitectures:
    @pytest.mark.parametrize("model", ["MI300X", "MI325X", "MI350X", "MI350P", "MI355X"])
    def test_sglang_serves_gfx942_and_gfx950(self, model: str) -> None:
        assert capability_errors(_metadata(model, engine="sglang"), {}, {}) == []

    @pytest.mark.parametrize("model", ["MI250X", "W7900", "R9700"])
    def test_sglang_rejects_other_gpus(self, model: str) -> None:
        errors = capability_errors(_metadata(model, engine="sglang"), {}, {})
        assert errors and "gfx942, gfx950" in errors[0]

    def test_sglang_rejects_cpus(self) -> None:
        assert capability_errors(_metadata("EPYC_9965", engine="sglang", accelerator_type="cpu"), {}, {})

    def test_vllm_has_no_architecture_limit(self) -> None:
        assert capability_errors(_metadata("MI250X"), {}, {}) == []


class TestImageTags:
    def test_every_sglang_architecture_has_an_image_tag(self) -> None:
        assert frozenset(SGLANG_IMAGE_TAG_GFX_ARCHS.values()) == ENGINE_GFX_ARCHS[Engine.SGLANG]

    @pytest.mark.parametrize(
        "tag,arch",
        [
            ("v0.5.22-rocm10-mi30x-20261028", "gfx942"),
            ("v0.5.22-rocm10-mi35x-20261028", "gfx950"),
            ("v0.5.22-rocm724-mi30x", "gfx942"),
            ("v0.5.22-rocm10-mi45x-20261028", None),
            ("v0.5.22-rocm10", None),
        ],
    )
    def test_tag_architecture(self, tag: str, arch: str | None) -> None:
        assert image_tag_gfx_arch(tag) == arch

    def test_mi35x_tag_serves_gfx950_only(self) -> None:
        assert image_tag_errors("v0.5.22-rocm10-mi35x-20261028", ["gfx950"]) == []
        assert image_tag_errors("v0.5.22-rocm10-mi35x-20261028", ["gfx942", "gfx950"])

    def test_untagged_image_is_not_checked(self) -> None:
        assert image_tag_errors("latest", ["gfx942"]) == []

    @pytest.mark.parametrize(
        "image_ref,arch",
        [
            ("docker.io/lmsysorg/sglang-rocm:v0.5.22-rocm10-mi35x-20261028", "gfx950"),
            ("docker.io/lmsysorg/sglang-rocm:v0.5.22-rocm10-mi30x-20261028@sha256:0123", "gfx942"),
            ("docker.io/vllm/vllm-openai-rocm:nightly-rocm100-df6603f05", None),
            ("localhost:5000/lmsysorg/sglang-rocm", None),
            ("", None),
        ],
    )
    def test_image_architecture_comes_from_the_upstream_tag(self, image_ref: str, arch: str | None) -> None:
        assert image_gfx_arch(image_ref) == arch

    def test_image_architecture_defaults_to_the_image_environment(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("AIM_UPSTREAM_IMAGE_REF", "docker.io/lmsysorg/sglang-rocm:v0.5.22-rocm10-mi35x-20261028")
        assert image_gfx_arch() == "gfx950"


class TestImageArchitecture:
    @pytest.mark.parametrize("model", ["MI350X", "MI350P", "MI355X"])
    def test_a_gfx950_image_serves_gfx950_profiles(self, model: str) -> None:
        assert capability_errors(_metadata(model, engine="sglang"), {}, {}, image_arch="gfx950") == []

    def test_a_gfx950_image_rejects_a_gfx942_profile(self) -> None:
        errors = capability_errors(_metadata("MI300X", engine="sglang"), {}, {}, image_arch="gfx950")
        assert errors == ["this image is built for gfx950 only, not MI300X (gfx942)"]

    def test_a_gfx950_image_rejects_a_cpu_profile(self) -> None:
        metadata = _metadata("EPYC_9965", accelerator_type="cpu")
        assert "this image is built for gfx950 only, not EPYC_9965 (cpu)" in capability_errors(
            metadata, {}, {}, image_arch="gfx950"
        )

    def test_an_image_without_an_architecture_has_no_limit(self) -> None:
        assert capability_errors(_metadata("MI300X", engine="sglang"), {}, {}, image_arch=None) == []


class TestProfileValidator:
    def test_valid_gpu_profile_passes(self) -> None:
        ProfileValidator().validate(deepcopy(GPU_PROFILE), is_general_profile=True)

    def test_aiter_on_cpu_fails_at_load(self) -> None:
        profile = deepcopy(CPU_PROFILE)
        profile["env_vars"]["VLLM_ROCM_USE_AITER"] = "1"
        with pytest.raises(ProfileCapabilityError, match="AMD GPUs only"):
            ProfileValidator().validate(profile, is_general_profile=True, source="cpu.yaml")

    def test_sglang_profile_on_mi250x_fails_at_load(self) -> None:
        profile = deepcopy(GPU_PROFILE)
        profile["metadata"].update(engine="sglang", accelerator_model="MI250X")
        profile["env_vars"] = {}
        with pytest.raises(ProfileCapabilityError, match="gfx90a"):
            ProfileValidator().validate(profile, is_general_profile=True)

    def test_a_profile_for_another_architecture_fails_in_a_single_architecture_image(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("AIM_UPSTREAM_IMAGE_REF", "docker.io/lmsysorg/sglang-rocm:v0.5.22-rocm10-mi35x-20261028")
        profile = deepcopy(GPU_PROFILE)
        profile["metadata"].update(engine="sglang")
        profile["env_vars"] = {}
        with pytest.raises(ProfileCapabilityError, match="built for gfx950 only, not MI300X"):
            ProfileValidator().validate(profile, is_general_profile=True, source="sglang-mi300x.yaml")

    def test_a_vllm_image_has_no_architecture_limit(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("AIM_UPSTREAM_IMAGE_REF", "docker.io/vllm/vllm-openai-rocm:nightly-rocm100-df6603f05")
        ProfileValidator().validate(deepcopy(GPU_PROFILE), is_general_profile=True)
