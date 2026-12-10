# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Checks and the validation verdict that every harness shipped with aim-runtime shares.

The two profile checks read nothing but the profile, so they run in
``CheckScope.RUNTIME`` on any image, whatever its engine serves.
"""

from __future__ import annotations

from typing import Any

from aim_common.object_model import Engine
from aim_runtime.harness import CheckResult, failed, passed, skipped


def check_profile_schema(profile: dict[str, Any]) -> CheckResult:
    """Validate the profile against the Pydantic schema and the pooling-task rules."""
    try:
        from aim_common.object_model import ProfileData, modality_errors

        data = ProfileData.model_validate(profile)
        if errors := modality_errors(data.metadata, data.engine_args):
            return failed("profile_schema", "; ".join(errors), gating=False)
        return passed("profile_schema", "Schema valid", gating=False)
    except Exception as exc:
        return failed("profile_schema", str(exc), gating=False)


def check_engine_validation(profile: dict[str, Any]) -> CheckResult:
    """Run the engine's native argument validation against the profile's ``engine_args``."""
    try:
        from aim_runtime.engines import engine_class_for

        engine = profile.get("engine")
        if not engine:
            return failed("engine_validation", "The profile names no engine", gating=False)
        engine_args = profile.get("engine_args", {})

        engine_class = engine_class_for(Engine(engine))
        if engine_class.ARGS_MODEL is None:
            return skipped("engine_validation", f"No native validator for engine '{engine}'", gating=False)

        engine_class.validate_engine_args(engine_args)
        return passed("engine_validation", f"Engine args valid for '{engine}'", gating=False)
    except Exception as exc:
        return failed("engine_validation", str(exc), gating=False)


def summarize_validation(checks: list[CheckResult]) -> tuple[bool, str]:
    """Reduce the collected checks to a verdict and a one-line summary.

    A failed precondition is recorded as a failed check rather than silently
    dropped, so the checks that never ran can't vanish from the verdict and
    leave the run reporting a vacuous "passed".
    """
    if not checks:
        return False, "No validation checks ran"

    failures = [c for c in checks if not c.success and not c.skipped]
    skips = [c for c in checks if c.skipped]
    unvalidated = [c for c in skips if c.skip_reason == "not_declared"]
    other_skips = [c for c in skips if c.skip_reason != "not_declared"]
    if failures:
        return False, f"{len(failures)} of {len(checks)} validation check(s) failed: " + ", ".join(
            c.name for c in failures
        )

    parts = [f"{len(checks) - len(skips)} validation check(s) passed"]
    if unvalidated:
        parts.append(f"{len(unvalidated)} unvalidated (feature not declared)")
    if other_skips:
        parts.append(f"{len(other_skips)} skipped")
    if warning_count := sum(len(c.warnings) for c in checks):
        parts.append(f"{warning_count} warning(s)")
    return True, ", ".join(parts)
