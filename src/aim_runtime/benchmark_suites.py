# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT
"""Benchmark suite selection from declarative accelerator and modality rules."""

import logging
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from aim_runtime.utils import read_yaml

logger = logging.getLogger(__name__)

PACKAGED_CONFIG_PATH = Path(__file__).with_name("benchmark-config.yaml")


def resolve_suite_name(
    config: Mapping[str, Any],
    *,
    requested: str | None = None,
    accelerator_type: str,
    accelerator_count: int | None,
    modality: str | None = None,
) -> str:
    """Return the benchmark suite a run should execute.

    Precedence, highest first: an explicitly requested suite, then the first matching
    ``suite_selection`` rule, then the deprecated ``accelerator_count_suite_map`` (only
    when no rules are defined), then ``active_config``, then the packaged
    ``benchmark-config.yaml``'s ``active_config``. ``accelerator_count`` is the
    tensor-parallel degree. ``modality`` is the profile's, see ``select_benchmark_suite``.
    Needs no running service, so a caller can learn the suite a benchmark will run
    before starting it.
    """
    if requested:
        logger.info("Using explicitly provided suite: '%s'", requested)
        return requested

    rules = config.get("suite_selection")
    suite = select_benchmark_suite(
        rules, accelerator_type=accelerator_type, accelerator_count=accelerator_count, modality=modality
    )
    if suite:
        logger.info(
            "Auto-selected suite '%s' for accelerator type '%s', count %s and modality %s",
            suite,
            accelerator_type,
            accelerator_count,
            modality,
        )
        return suite
    if rules:
        logger.warning(
            "No suite rule found for accelerator type '%s' and count %s, using default",
            accelerator_type,
            accelerator_count,
        )
    else:
        suite = _select_legacy_count_suite(config, accelerator_count)
        if suite:
            return suite

    suite = config.get("active_config")
    if suite:
        logger.info("Using default suite from config: '%s'", suite)
        return suite

    suite = read_yaml(PACKAGED_CONFIG_PATH)["active_config"]
    logger.info("Config names no active_config, using the packaged default: '%s'", suite)
    return suite


def select_benchmark_suite(
    rules: object,
    *,
    accelerator_type: str,
    accelerator_count: int | None,
    modality: str | None = None,
) -> str | None:
    """Return the suite from the first rule matching the accelerator details and modality.

    ``modality`` is the profile's modality, the pooling-task token among its
    ``metadata.features`` or ``generate`` (see ``Modality.from_features``); a caller that
    does not know it leaves it ``None``, which matches no rule that names one.
    """
    if rules is None:
        return None
    if not isinstance(rules, list):
        raise ValueError("suite_selection must be a list")

    values = {
        "accelerator_type": accelerator_type,
        "accelerator_count": accelerator_count,
        "modality": modality,
    }
    for index, rule in enumerate(rules, start=1):
        if not isinstance(rule, Mapping):
            raise ValueError(f"suite_selection rule {index} must be a mapping")
        suite = rule.get("suite")
        match = rule.get("match")
        if not isinstance(suite, str) or not suite:
            raise ValueError(f"suite_selection rule {index} must provide a non-empty suite")
        if not isinstance(match, Mapping) or not match:
            raise ValueError(f"suite_selection rule {index} must provide a non-empty match mapping")
        unknown_keys = set(match) - set(values)
        if unknown_keys:
            raise ValueError(f"suite_selection rule {index} contains unsupported match fields: {sorted(unknown_keys)}")
        if all(_matches(values[field], expected) for field, expected in match.items()):
            return suite
    return None


def pooling_max_input_len(modality: str, engine_args: Mapping[str, Any] | None) -> int | None:
    """Longest input a pooling profile serves, or None when unset or for a generation profile.

    The pooling clients truncate a prompt to the model's limit, so a longer
    configuration would be recorded under an input length it never ran.
    """
    from aim_common.engine_args import engine_arg_value
    from aim_common.object_model import Modality

    if not Modality(modality).is_pooling:
        return None
    try:
        max_model_len = int(engine_arg_value(engine_args, "max-model-len"))
    except (TypeError, ValueError):
        return None
    return max_model_len if max_model_len > 0 else None


def _select_legacy_count_suite(config: Mapping[str, Any], accelerator_count: int | None) -> str | None:
    """Select from ``accelerator_count_suite_map``, the schema that preceded ``suite_selection``.

    A config file written against the released schema is still a supported input to
    ``benchmark --config``, so honour its mapping rather than falling through to
    ``active_config`` and silently measuring a different workload.
    """
    legacy_map = config.get("accelerator_count_suite_map")
    if not legacy_map:
        return None

    logger.warning(
        "'accelerator_count_suite_map' is deprecated. Replace it with 'suite_selection' rules matching "
        "'accelerator_count'; support for the old key will be removed in a future release."
    )

    if not accelerator_count:
        return None

    suite = legacy_map.get(accelerator_count)
    if suite:
        logger.info("Auto-selected suite '%s' based on accelerator count %s", suite, accelerator_count)
    else:
        logger.warning("No suite mapping found for accelerator count %s, using default", accelerator_count)
    return suite


def _matches(value: Any, expected: Any) -> bool:
    return value in expected if isinstance(expected, list) else value == expected
