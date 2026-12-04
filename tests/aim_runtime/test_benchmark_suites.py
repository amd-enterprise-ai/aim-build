# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT
"""Tests for resolve_suite_name, the suite selection CI and the container share.

AIMBenchmark's own selection tests cover the container; these call the function
the way CI does, with no service and no environment.
"""

from aim_runtime import benchmark_suites
from aim_runtime.benchmark_suites import PACKAGED_CONFIG_PATH, resolve_suite_name
from aim_utils.yaml_utils import read_yaml, save_yaml

RULES = [
    {"suite": "by_type", "match": {"accelerator_type": "cpu"}},
    {"suite": "by_count", "match": {"accelerator_type": "gpu", "accelerator_count": [1, 2]}},
]


class TestResolveSuiteName:
    """request > first matching suite_selection rule > legacy count map > active_config."""

    CONFIG = {"active_config": "fallback", "suite_selection": RULES}

    def test_request_wins_over_every_rule(self):
        resolved = resolve_suite_name(self.CONFIG, requested="asked_for", accelerator_type="cpu", accelerator_count=1)

        assert resolved == "asked_for"

    def test_empty_request_is_not_a_request(self):
        """The workflows pass "" for "no suite given", not a suite named ""."""
        assert resolve_suite_name(self.CONFIG, requested="", accelerator_type="gpu", accelerator_count=1) == "by_count"

    def test_first_matching_rule_wins(self):
        assert resolve_suite_name(self.CONFIG, accelerator_type="cpu", accelerator_count=1) == "by_type"

    def test_falls_back_to_active_config_when_no_rule_matches(self):
        assert resolve_suite_name(self.CONFIG, accelerator_type="gpu", accelerator_count=8) == "fallback"

    def test_rules_shadow_the_legacy_map_even_when_none_match(self):
        config = {**self.CONFIG, "accelerator_count_suite_map": {8: "legacy"}}

        assert resolve_suite_name(config, accelerator_type="gpu", accelerator_count=8) == "fallback"

    def test_legacy_map_is_used_when_no_rules_are_defined(self):
        config = {"active_config": "fallback", "accelerator_count_suite_map": {8: "legacy"}}

        assert resolve_suite_name(config, accelerator_type="gpu", accelerator_count=8) == "legacy"

    def test_packaged_active_config_applies_when_the_config_names_none(self):
        """CI used to fall back to default_dev here while the container used default_opt."""
        packaged = read_yaml(PACKAGED_CONFIG_PATH)["active_config"]

        assert resolve_suite_name({}, accelerator_type="gpu", accelerator_count=None) == packaged

    def test_the_fallback_follows_an_edit_to_the_packaged_config(self, monkeypatch, tmp_path):
        packaged_path = tmp_path / "benchmark-config.yaml"
        save_yaml({"active_config": "edited"}, path=packaged_path)
        monkeypatch.setattr(benchmark_suites, "PACKAGED_CONFIG_PATH", packaged_path)

        assert resolve_suite_name({}, accelerator_type="gpu", accelerator_count=None) == "edited"
