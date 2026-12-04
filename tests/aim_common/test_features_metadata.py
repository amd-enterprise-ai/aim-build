# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Tests for ProfileMetadata.features (adapter tokens and validation-gating tokens)."""

from __future__ import annotations

import logging

import pytest
from pydantic import ValidationError

from aim_common import (
    AcceleratorModel,
    AcceleratorType,
    Engine,
    FeatureToken,
    Metric,
    Precision,
    ProfileMetadata,
    ProfileType,
    normalize_feature_token,
)


def _metadata(**overrides) -> ProfileMetadata:
    base = dict(
        engine=Engine.VLLM,
        accelerator_type=AcceleratorType.GPU,
        accelerator_model=AcceleratorModel.MI300X,
        precision=Precision.BF16,
        accelerator_count=1,
        metric=Metric.LATENCY,
        type=ProfileType.OPTIMIZED,
    )
    base.update(overrides)
    return ProfileMetadata(**base)


class TestFeaturesParsing:
    def test_default_is_empty(self):
        m = _metadata()
        assert m.features == []
        assert m.supports_adapters is False
        assert m.adapter_token is None

    def test_adapters_token(self):
        m = _metadata(features=["adapters"])
        assert m.adapter_token is FeatureToken.ADAPTERS
        assert m.supports_adapters is True

    def test_scale_only_token(self):
        m = _metadata(features=["adapters-scale-only"])
        assert m.adapter_token is FeatureToken.ADAPTERS_SCALE_ONLY
        assert m.supports_adapters is True

    def test_validation_gating_tokens(self):
        m = _metadata(features=["reasoning", "tool-calling", "structured-outputs"])
        assert m.features == ["reasoning", "tool-calling", "structured-outputs"]
        # These are not adapter tokens.
        assert m.supports_adapters is False
        assert m.adapter_token is None


class TestFeaturesTokenGroups:
    def test_two_adapter_tokens_rejected(self):
        with pytest.raises(ValidationError):
            _metadata(features=["adapters", "adapters-scale-only"])

    def test_adapter_plus_capability_token_allowed(self):
        # Only adapter tokens are mutually exclusive; everything else is additive.
        m = _metadata(features=["adapters", "reasoning"])
        assert m.adapter_token is FeatureToken.ADAPTERS
        assert m.has_feature("reasoning")

    def test_multiple_capability_tokens_allowed(self):
        m = _metadata(features=["reasoning", "tool-calling", "structured-outputs"])
        assert set(m.features) == {"reasoning", "tool-calling", "structured-outputs"}


class TestFeaturesNormalization:
    def test_shared_normalizer(self):
        assert normalize_feature_token("  Tool_Calling  ") == "tool-calling"

    def test_snake_case_normalized_to_kebab(self):
        m = _metadata(features=["tool_calling", "structured_outputs"])
        assert m.features == ["tool-calling", "structured-outputs"]

    def test_whitespace_and_case_normalized(self):
        m = _metadata(features=["  Reasoning  "])
        assert m.features == ["reasoning"]

    def test_duplicates_deduped_preserving_order(self):
        m = _metadata(features=["reasoning", "tool_calling", "tool-calling", "reasoning"])
        assert m.features == ["reasoning", "tool-calling"]

    def test_unknown_token_warns_but_is_kept(self, caplog):
        with caplog.at_level(logging.WARNING):
            m = _metadata(features=["not-a-token"])
        assert m.features == ["not-a-token"]
        assert any("unknown token" in r.message for r in caplog.records)


class TestHasFeature:
    def test_has_feature_matches_declared(self):
        m = _metadata(features=["reasoning"])
        assert m.has_feature("reasoning") is True
        assert m.has_feature("tool-calling") is False

    def test_has_feature_normalizes_lookup(self):
        m = _metadata(features=["tool-calling"])
        assert m.has_feature("tool_calling") is True
        assert m.has_feature("TOOL-CALLING") is True


class TestCapabilitiesMigrationShim:
    def test_capabilities_block_maps_to_features(self, caplog):
        with caplog.at_level(logging.WARNING):
            m = _metadata(
                capabilities={"tool_calling": True, "structured_outputs": True, "reasoning": True},
            )
        assert set(m.features) == {"tool-calling", "structured-outputs", "reasoning"}
        assert any("capabilities is deprecated" in r.message for r in caplog.records)

    def test_only_enabled_flags_are_migrated(self, caplog):
        with caplog.at_level(logging.WARNING):
            m = _metadata(capabilities={"tool_calling": True, "structured_outputs": False, "reasoning": False})
        assert m.features == ["tool-calling"]
        [warning] = [r.message for r in caplog.records if "capabilities is deprecated" in r.message]
        assert "tool_calling -> tool-calling" in warning
        assert "structured_outputs" not in warning
        assert "reasoning" not in warning

    @pytest.mark.parametrize("disabled", ["false", "False", "0", "no", "off", 0])
    def test_string_false_flags_stay_disabled(self, disabled):
        m = _metadata(capabilities={"reasoning": disabled, "tool_calling": disabled})
        assert m.features == []

    @pytest.mark.parametrize("enabled", ["true", "1", "yes", "on", 1])
    def test_string_true_flags_are_migrated(self, enabled):
        m = _metadata(capabilities={"reasoning": enabled})
        assert m.features == ["reasoning"]

    def test_non_boolean_flag_rejected(self):
        with pytest.raises(ValidationError):
            _metadata(capabilities={"reasoning": "maybe"})

    def test_capabilities_merges_with_existing_features(self):
        m = _metadata(features=["adapters"], capabilities={"reasoning": True})
        assert set(m.features) == {"adapters", "reasoning"}

    def test_empty_capabilities_block_yields_no_features_and_no_warning(self, caplog):
        with caplog.at_level(logging.WARNING):
            m = _metadata(capabilities={})
        assert m.features == []
        assert not any("capabilities is deprecated" in r.message for r in caplog.records)


class TestFeaturesRoundTrip:
    def test_empty_features_omitted_from_to_dict(self):
        # Legacy profiles must not grow a spurious `features: []`.
        assert "features" not in _metadata().to_dict()

    def test_features_present_in_to_dict(self):
        d = _metadata(features=["adapters"]).to_dict()
        assert d["features"] == ["adapters"]

    def test_capabilities_not_serialized(self):
        # The retired block never round-trips back out.
        d = _metadata(features=["reasoning"]).to_dict()
        assert "capabilities" not in d

    def test_round_trip_preserves_features(self):
        original = _metadata(features=["adapters"])
        restored = ProfileMetadata.from_dict(original.to_dict())
        assert restored.features == ["adapters"]
        assert restored == original

    def test_round_trip_empty(self):
        original = _metadata()
        restored = ProfileMetadata.from_dict(original.to_dict())
        assert restored == original


class TestFeaturesIdentity:
    def test_hash_differs_by_features(self):
        assert hash(_metadata(features=["adapters"])) != hash(_metadata())

    def test_equal_when_features_equal(self):
        assert _metadata(features=["adapters"]) == _metadata(features=["adapters"])

    def test_accelerator_label_unaffected_by_features(self):
        # accelerator_label intentionally does not encode features (documented decision).
        assert _metadata(features=["adapters"]).accelerator_label == _metadata().accelerator_label
