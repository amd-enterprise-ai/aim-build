# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""
AIM Profile Selector

This module contains the ProfileSelector class for finding the best profile
based on model and hardware configuration.
"""

import logging
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

from aim_common import ProfileType
from aim_common.compat import StrEnum
from aim_runtime.utils import read_yaml

from .accelerator_detector import AcceleratorDetectionResult, AcceleratorDetector
from .config import AIMConfig
from .engine_config import EngineSelectionError
from .object_model import AcceleratorModel, AcceleratorType, Engine, Metric, Precision
from .profile_registry import Profile, ProfileRegistry
from .profile_validator import ProfileValidator

logger = logging.getLogger(__name__)

UNKNOWN_PRIORITY = 999


class ProfileNotFound(Exception):
    """Exception raised when a requested profile cannot be found."""


class ProfileEngineMismatch(EngineSelectionError):
    """The requested profile is written for another engine than the configured one."""


class ProfileCompatibilityState(StrEnum):
    """State categories for profile compatibility."""

    COMPATIBLE = "compatible"
    ACCELERATOR_MISMATCH = "accelerator_mismatch"
    PRECISION_MISMATCH = "precision_mismatch"
    MODEL_MISMATCH = "model_mismatch"
    ENGINE_MISMATCH = "engine_mismatch"
    METRIC_MISMATCH = "metric_mismatch"
    UNKNOWN = "unknown"


# Initialize ANSI color codes using enum directly as keys
PROFILE_STATE_COLORS = {
    ProfileCompatibilityState.COMPATIBLE: "\033[92m",  # Green
    ProfileCompatibilityState.ACCELERATOR_MISMATCH: "\033[93m",  # Yellow
    ProfileCompatibilityState.PRECISION_MISMATCH: "\033[94m",  # Blue
    ProfileCompatibilityState.MODEL_MISMATCH: "\033[95m",  # Magenta
    ProfileCompatibilityState.ENGINE_MISMATCH: "\033[96m",  # Cyan
    ProfileCompatibilityState.METRIC_MISMATCH: "\033[91m",  # Red
    ProfileCompatibilityState.UNKNOWN: "\033[97m",  # White
    "reset": "\033[0m",  # Reset (special key for convenience)
}


# Define precision priority (lower number = higher priority)
PRECISION_PRIORITY = {
    Precision.INT4: 1,
    Precision.INT8: 2,
    Precision.FP4: 3,
    Precision.FP8: 4,
    Precision.FP16: 5,
    Precision.BF16: 6,
    Precision.FP32: 7,
    Precision.FP64: 8,
}


TYPE_PRIORITY = {
    ProfileType.OPTIMIZED: 1,
    ProfileType.PREVIEW: 2,
    ProfileType.UNOPTIMIZED: 3,
    ProfileType.GENERAL: 4,
}


# Ranking used when picking the primary profile for an (accelerator, metric)
# pair. Unlike TYPE_PRIORITY, which orders profiles for *runtime selection*,
# this only expresses auto-selectability: every automatically selectable type
# ties, and only unoptimized ranks below. That keeps the tie broken by
# precision and accelerator count, as it was when this ranking read the
# removed manual_selection_only flag (true iff type == unoptimized).
AUTO_SELECTABLE_PRIORITY = {
    ProfileType.OPTIMIZED: 0,
    ProfileType.PREVIEW: 0,
    ProfileType.GENERAL: 0,
    ProfileType.UNOPTIMIZED: 1,
}


@dataclass
class ProfileCompatibilityResult:
    """Result of profile compatibility assessment."""

    profile: Profile
    state: ProfileCompatibilityState
    reason: str = ""


def _base_tuple(profile: "Profile") -> tuple:
    """Return the invariant key for a profile — fields that define a unique hardware slot.

    Two profiles with the same base tuple differ only in ``variant`` (or other
    non-key fields like ``type``).
    """
    m = profile.metadata
    return (m.engine, m.accelerator_model, m.precision, m.accelerator_count, m.metric)


def _resolve_variant_tie(candidates: list) -> "Profile":
    """Select the best profile from an ordered list of compatible candidates.

    When the top-ranked candidate shares its base tuple with one or more other
    candidates that differ only by ``variant``, the selection is ambiguous: the
    profiles target the same hardware slot but ship different recipes, and there
    is no reliable signal for which one the operator wants. (``primary`` cannot
    serve here — it is computed by the ``set-primary-flags`` pre-commit hook, one
    per accelerator/metric bucket, and among same-tuple variants it is assigned
    arbitrarily.) In that case raise and ask the operator to choose explicitly via
    ``AIM_PROFILE_ID``.

    If there is no tie at the top, the first candidate is returned directly.

    Args:
        candidates: Compatible profiles in priority order (best first).

    Returns:
        The selected profile.

    Raises:
        ProfileNotFound: When multiple variant profiles share the top base tuple.
    """
    if not candidates:
        raise ProfileNotFound("No compatible profiles to select from")

    best = candidates[0]
    top_key = _base_tuple(best)

    # Collect all candidates that share the base tuple with the top-ranked one
    tied = [p for p in candidates if _base_tuple(p) == top_key]

    if len(tied) == 1:
        # No tie — straightforward pick
        return best

    # Without any variant field the tied profiles are just duplicate hardware
    # slots — preserve the historical first-wins behavior.
    if all(p.metadata.variant is None for p in tied):
        return best

    # Distinct variants of the same hardware slot — the choice is the operator's.
    raise ProfileNotFound(
        "Multiple profiles match the same (engine, accelerator, precision, count, metric) "
        "selection and differ only by variant. Set AIM_PROFILE_ID to one of: "
        f"{', '.join(p.profile_id for p in tied)}"
    )


class ProfileSelector:
    """Selects the best profile for a given model and hardware configuration."""

    def __init__(self, config: AIMConfig):
        """Initialize the profile selector with configuration."""
        self.config = config
        self.profile_validator = ProfileValidator()

        # Hardware detection results — set by _detect_hardware()
        self.detected_accelerator: Optional[AcceleratorModel] = None
        self.detected_accelerator_count: int = 0
        self.detected_cpu_cores: int = 0
        self._detection_result: Optional[AcceleratorDetectionResult] = None

        self._detect_hardware()

        # Build registry at construction
        logger.info("Loading and validating all profiles...")
        search_paths = self._build_search_paths()
        self.registry: ProfileRegistry = ProfileRegistry.discover_and_validate(search_paths, self.profile_validator)

        if not self.config.allow_general_profile_fallback:
            logger.info("General profile fallback disabled - general profiles will not be auto-selected")

        if self.config.allow_unoptimized:
            logger.info("Unoptimized profile fallback enabled - unoptimized profiles may be auto-selected")

        # Pass the predicate so the listing's [manual-only] markers agree with
        # what find_profile() will actually do. The registry has no view of the
        # runtime config that makes general profiles manual-only.
        self.registry.log_summary(self._is_auto_selectable)

    @property
    def cpuset_bind(self) -> Optional[str]:
        """Raw cpuset bind string from accelerator detection, or None if unavailable."""
        return self._detection_result.cpuset_bind if self._detection_result else None

    def _detect_hardware(self) -> None:
        """Run unified accelerator detection and store results."""
        detector = AcceleratorDetector()
        result = detector.detect(
            accelerator_type=self.config.accelerator_type,
            accelerator_family=self.config.accelerator_family,
            accelerator_model_override=self.config.accelerator_model,
            accelerator_count_override=self.config.accelerator_count,
        )
        self._detection_result = result

        self.detected_accelerator = result.accelerator_model
        self.detected_accelerator_count = result.accelerator_count
        self.detected_cpu_cores = result.cpu_cores

        logger.debug(f"Detected accelerator: {self.detected_accelerator}, count: {self.detected_accelerator_count}")

    def _is_auto_selectable(self, profile: "Profile") -> bool:
        """Whether a profile is eligible for automatic (non-manual) selection.

        ``unoptimized`` profiles are always excluded; ``general`` profiles are
        excluded unless general-profile fallback is enabled.
        """
        ptype = profile.metadata.type
        if ptype == ProfileType.UNOPTIMIZED:
            return False
        if ptype == ProfileType.GENERAL and not self.config.allow_general_profile_fallback:
            return False
        return True

    def _build_search_paths(self) -> List[str]:
        """
        Build search paths with proper precedence according to AIM architecture:
        1. Custom path (<base_path>/custom/)
        2. Model-specific path (<base_path>/<org>/<model>/)
        3. General path (<base_path>/general/)
        """
        search_paths = []

        # 1. Custom path (by convention)
        custom_path = f"{self.config.profile_base_path}/custom"
        search_paths.append(custom_path)

        # 2. Model-specific path (based on aim_id which determines which profile set to use)
        if self.config.aim_id:
            # Extract org and model from aim_id (e.g., "meta-llama/Llama-3.1-8B-Instruct")
            model_parts = self.config.aim_id.split("/")
            if len(model_parts) >= 2:
                org = model_parts[0]
                model = "/".join(model_parts[1:])  # Handle cases with multiple slashes
                model_specific_path = f"{self.config.profile_base_path}/{org}/{model}"
                search_paths.append(model_specific_path)

        # 3. General path (by convention at <base_path>/general)
        general_path = f"{self.config.profile_base_path}/general"
        search_paths.append(general_path)

        return search_paths

    def _order_profiles(self, profiles: List[Profile]) -> List[Profile]:
        """Order profiles by priority first, then precision preference, then by type."""
        precision = self.config.precision

        if precision is not None:
            # If specific precision requested, filter for exact match first
            exact_matches = [p for p in profiles if p.metadata.precision == precision]
            if exact_matches:
                profiles = exact_matches

        # Sort by priority first (lower priority number = higher precedence),
        # then by precision priority (lower precision first for auto)
        # then by profile type priority (optimized over preview)
        def get_sort_key(profile: Profile) -> tuple:
            profile_precision = profile.metadata.precision
            precision_prio = PRECISION_PRIORITY.get(profile_precision, UNKNOWN_PRIORITY)
            type_prio = TYPE_PRIORITY.get(profile.metadata.type, UNKNOWN_PRIORITY)
            return (profile.profile_handling.priority, precision_prio, type_prio)

        sorted_profiles = sorted(profiles, key=get_sort_key)

        # Log the ordering for debugging
        logger.info(
            f"Ordered profiles by priority and precision: {[f'{p.profile_handling.filename}(prio={p.profile_handling.priority})' for p in sorted_profiles]}"
        )

        return sorted_profiles

    def find_profile(self) -> Profile:
        """
        Find the best profile using the merged assessment approach.

        Returns the highest-priority compatible profile.
        """
        if self.config.profile_id:
            # Handle specific profile ID request
            profile = self.registry.find_by_id(self.config.profile_id)
            if not profile:
                raise ProfileNotFound(f"Specified profile ID '{self.config.profile_id}' not found")
            # An explicit request skips hardware matching, but never engine matching:
            # the engine would be launched with another engine's flags.
            if profile.metadata.engine != self.config.engine:
                raise ProfileEngineMismatch(
                    f"Specified profile ID '{self.config.profile_id}' is written for {profile.metadata.engine}, "
                    f"not the configured engine {self.config.engine}"
                )
            logger.info(f"Using specified profile: {profile.profile_handling.path}")
            return profile

        # Use merged assessment approach
        results = self.assess_all_profiles()
        compatible_results = results[ProfileCompatibilityState.COMPATIBLE]
        logger.info(f"Found {len(compatible_results)} compatible profiles")
        for r in compatible_results:
            logger.info("  - %s", r.profile.profile_id)
        auto_compatible_results = [r for r in compatible_results if self._is_auto_selectable(r.profile)]
        logger.info(f"{len(auto_compatible_results)} compatible profiles after excluding manual-selection-only")
        logger.debug(
            f"Auto-compatible profiles: {[r.profile.profile_handling.filename for r in auto_compatible_results]}"
        )

        if not auto_compatible_results:
            # Pass 2: If allow_unoptimized is enabled, try including UNOPTIMIZED profiles
            if self.config.allow_unoptimized:
                unoptimized_fallback_results = [
                    r for r in compatible_results if r.profile.metadata.type == ProfileType.UNOPTIMIZED
                ]
                if unoptimized_fallback_results:
                    ordered = self._order_profiles([r.profile for r in unoptimized_fallback_results])
                    best = ordered[0]
                    logger.warning(
                        "\n" + "=" * 70 + "\n"
                        "  UNOPTIMIZED PROFILE FALLBACK\n"
                        "  No auto-selectable profiles matched the current hardware.\n"
                        f"  Falling back to unoptimized profile: {best.profile_id}\n"
                        "  This profile has not been performance-tuned for this GPU.\n"
                        "  To disable this fallback, set AIM_ALLOW_UNOPTIMIZED=false\n" + "=" * 70
                    )
                    return best

            # Check if we have compatible profiles that are manual-only
            manual_only_profiles = [r for r in compatible_results if not self._is_auto_selectable(r.profile)]

            if manual_only_profiles:
                # Case 1: Compatible profiles exist but all require manual selection
                profile_ids = [r.profile.profile_id for r in manual_only_profiles]
                raise ProfileNotFound(
                    f"Found {len(manual_only_profiles)} compatible profile(s) for AIM {self.config.aim_id}, "
                    f"but they require explicit selection via AIM_PROFILE_ID environment variable. "
                    f"Available profiles have the following AIM_PROFILE_ID values: {', '.join(profile_ids)}"
                )
            else:
                # Case 2: No compatible profiles at all
                error_parts = []
                for state, results_list in results.items():
                    if results_list and state != ProfileCompatibilityState.COMPATIBLE:
                        error_parts.append(f"{len(results_list)} {state.value}")

                error_detail = ", ".join(error_parts) if error_parts else "no profiles found"
                raise ProfileNotFound(
                    f"No compatible profile found for AIM {self.config.aim_id}. Profile breakdown: {error_detail}"
                )

        # Return the highest-priority auto-compatible profile.
        # If the top-ranked result shares its base tuple (engine/accelerator/precision/count/metric)
        # with other compatible profiles that differ only by variant, use the primary flag to
        # break the tie rather than silently picking the first one.
        ordered_profiles = [r.profile for r in auto_compatible_results]
        try:
            best_profile = _resolve_variant_tie(ordered_profiles)
        except ProfileNotFound as e:
            raise ProfileNotFound(f"No profile selected for AIM {self.config.aim_id}: {e}") from e
        logger.info(f"Selected profile: {best_profile.profile_handling.path}")
        return best_profile

    def get_categorized_profiles(self) -> Dict[ProfileCompatibilityState, List[Profile]]:
        """
        Get profiles categorized by compatibility state.

        This is now a simplified wrapper around assess_all_profiles().
        """
        results = self.assess_all_profiles()

        # Convert results to the expected format (profiles only, no detailed results)
        return {state: [result.profile for result in results_list] for state, results_list in results.items()}

    def assess_all_profiles(self) -> Dict[ProfileCompatibilityState, List[ProfileCompatibilityResult]]:
        """
        Assess all profiles and categorize by compatibility state.

        This replaces both the old filtering logic and the separate compatibility checking.
        Returns detailed results including reasons for incompatibility.
        """

        # Initialize result categories
        categorized_results: Dict[ProfileCompatibilityState, List[ProfileCompatibilityResult]] = {
            state: [] for state in ProfileCompatibilityState
        }

        # Get all valid profiles
        candidates = self.registry.profiles
        if not candidates:
            logger.warning("No valid profiles found in registry")
            return categorized_results

        logger.info(f"Assessing {len(candidates)} profiles with config:")
        logger.info(f"  Engine: {self.config.engine}")
        logger.info(f"  Precision: {self.config.precision}")
        logger.info(f"  Detected Accelerator: {self.detected_accelerator}")
        logger.info(f"  Accelerator Count: {self.detected_accelerator_count}")
        logger.info(f"  Metric: {self.config.metric}")

        # Assess each profile in a single pass
        for profile in candidates:
            result = self._assess_profile_compatibility(profile, self.config.engine, self.config.metric)
            categorized_results[result.state].append(result)

        # Order compatible profiles by priority and precision preference
        if categorized_results[ProfileCompatibilityState.COMPATIBLE]:
            compatible_results = categorized_results[ProfileCompatibilityState.COMPATIBLE]
            ordered_profiles = self._order_profiles([r.profile for r in compatible_results])
            # Create a new list with the same ProfileCompatibilityResult objects but reordered
            # Create mapping by index since profiles can't be used as dict keys
            profile_id_to_result = {id(r.profile): r for r in compatible_results}
            categorized_results[ProfileCompatibilityState.COMPATIBLE] = [
                profile_id_to_result[id(profile)] for profile in ordered_profiles
            ]

        # Log summary
        for state, results in categorized_results.items():
            if results:
                logger.info(
                    f"{state.value}: {len(results)} profiles - {[r.profile.profile_handling.filename for r in results]}"
                )

        return categorized_results

    def _assess_profile_compatibility(
        self, profile: Profile, resolved_engine: Engine, resolved_metric: Metric
    ) -> ProfileCompatibilityResult:
        """
        Assess a single profile's compatibility with current configuration.

        This method checks compatibility in order of importance and returns the first
        incompatibility found, or COMPATIBLE if all checks pass.
        """
        # Check engine compatibility first (most basic requirement)
        if profile.metadata.engine != resolved_engine:
            return ProfileCompatibilityResult(
                profile=profile,
                state=ProfileCompatibilityState.ENGINE_MISMATCH,
                reason=f"Profile engine {profile.metadata.engine} doesn't match required {resolved_engine}",
            )

        # Check metric compatibility
        if profile.metadata.metric != resolved_metric:
            return ProfileCompatibilityResult(
                profile=profile,
                state=ProfileCompatibilityState.METRIC_MISMATCH,
                reason=f"Profile metric {profile.metadata.metric} doesn't match required {resolved_metric}",
            )

        # Check profile compatibility (profiles match against aim_id, not the deployed model_id)
        if not profile.matches_aim_id(self.config.aim_id):
            return ProfileCompatibilityResult(
                profile=profile,
                state=ProfileCompatibilityState.MODEL_MISMATCH,
                reason=f"Profile doesn't support AIM ID {self.config.aim_id}",
            )

        # Check accelerator compatibility (type and count)
        if profile.metadata.accelerator_model != self.detected_accelerator:
            return ProfileCompatibilityResult(
                profile=profile,
                state=ProfileCompatibilityState.ACCELERATOR_MISMATCH,
                reason=f"Profile accelerator {profile.metadata.accelerator_model} != detected {self.detected_accelerator}",
            )

        if self.config.accelerator_type == AcceleratorType.CPU:
            if self.detected_cpu_cores < profile.metadata.accelerator_count:
                logger.warning(
                    f"Profile recommends {profile.metadata.accelerator_count} cores but only "
                    f"{self.detected_cpu_cores} detected; OMP_NUM_THREADS will be scaled down at runtime"
                )
        elif profile.metadata.accelerator_count != self.detected_accelerator_count:
            return ProfileCompatibilityResult(
                profile=profile,
                state=ProfileCompatibilityState.ACCELERATOR_MISMATCH,
                reason=f"Profile accelerator count {profile.metadata.accelerator_count} != detected {self.detected_accelerator_count}",
            )

        # Check precision compatibility
        if self.config.precision is not None and profile.metadata.precision != self.config.precision:
            return ProfileCompatibilityResult(
                profile=profile,
                state=ProfileCompatibilityState.PRECISION_MISMATCH,
                reason=f"Profile doesn't support precision {self.config.precision}",
            )

        # All checks passed
        return ProfileCompatibilityResult(
            profile=profile,
            state=ProfileCompatibilityState.COMPATIBLE,
            reason="Profile is compatible with current configuration",
        )

    def _read_profile_yaml(self, profile: Profile) -> dict:
        """Read raw YAML content from a profile's file on disk."""
        return read_yaml(Path(profile.profile_handling.path))

    def serialize_profiles(self, categorized: Dict[ProfileCompatibilityState, List[Profile]]) -> List[dict]:
        """
        Serialize categorized profiles into a flat list of wrapper dicts.

        Each entry contains profile_id and compatibility alongside the raw
        profile data read from disk, enabling clean extraction via
        ``jq '.[].profile'``.

        Returns:
            List of dicts with keys: profile_id, compatibility, profile.
        """
        result: List[dict] = []
        for state, profiles in categorized.items():
            for profile in sorted(profiles, key=lambda p: (p.profile_handling.priority, p.profile_id)):
                result.append(
                    {
                        "profile_id": profile.profile_id,
                        "compatibility": state.value,
                        "profile": self._read_profile_yaml(profile),
                    }
                )
        return result

    def serialize_all_profiles(self) -> List[dict]:
        """
        Serialize all discovered profiles without compatibility checks.

        Returns:
            List of dicts with keys: profile_id, compatibility ("unknown"), profile.
        """
        profiles = sorted(
            self.registry.profiles,
            key=lambda p: (p.profile_handling.priority, p.profile_id),
        )
        return [
            {
                "profile_id": profile.profile_id,
                "compatibility": ProfileCompatibilityState.UNKNOWN.value,
                "profile": self._read_profile_yaml(profile),
            }
            for profile in profiles
        ]

    def format_text_report(self, categorized: Dict[ProfileCompatibilityState, List[Profile]]) -> str:
        """
        Format profile compatibility report as human-readable text.

        Args:
            categorized: Dictionary mapping ProfileCompatibilityState to list of profiles

        Returns:
            Formatted text report as string
        """
        lines = []
        lines.append("AIM Profile Compatibility Report")
        lines.append("=" * 50)
        lines.append(f"AIM ID: {self.config.aim_id}")
        lines.append(f"Model ID: {self.config.model_id}")
        lines.append(f"Precision: {self.config.precision}")
        lines.append(f"Engine: {self.config.engine}")
        lines.append(f"Metric: {self.config.metric}")
        lines.append(f"Accelerator Count: {self.config.accelerator_count}")
        lines.append(f"Accelerator Model: {self.detected_accelerator}")
        lines.append("")

        total_profiles = sum(len(profiles) for profiles in categorized.values())
        lines.append(f"Total profiles analyzed: {total_profiles}")
        lines.append("")

        for state, profiles in categorized.items():
            if not profiles:
                continue

            lines.append(f"{state.value.upper().replace('_', ' ')} ({len(profiles)} profiles):")
            lines.append("-" * 40)

            for profile in profiles:
                manual_flag = "" if self._is_auto_selectable(profile) else " [manual-only]"
                lines.append(f"  • {profile.profile_id}{manual_flag}")
                lines.append(f"    Accelerator: {profile.metadata.accelerator_model}")
                lines.append(f"    Precision: {profile.metadata.precision}")
                lines.append(f"    Engine: {profile.metadata.engine}")
                lines.append(f"    Type: {profile.metadata.type}")
                lines.append(f"    Priority: {profile.profile_handling.priority}")
            lines.append("")

        return "\n".join(lines)

    def _format_profile_table(
        self, profiles_with_states: List[Tuple[Profile, ProfileCompatibilityState]], include_legend: bool = True
    ) -> List[str]:
        """
        Helper method to format profiles as a table with optional state colors.

        Args:
            profiles_with_states: List of (Profile, State) tuples
            include_legend: Whether to include the color legend at the end

        Returns:
            List of formatted lines
        """
        lines = []

        # Table headers - reordered with State at the end
        headers = [
            "Profile",
            "Accelerator",
            "Precision",
            "Engine",
            "TP",
            "Metric",
            "Type",
            "Priority",
            "Manual Only",
            "Compatibility",
        ]

        # Calculate column widths
        col_widths = [len(h) for h in headers]

        # Calculate width for each column based on content
        for profile, state in profiles_with_states:
            profile_id = profile.profile_id
            manual_only_display = "No" if self._is_auto_selectable(profile) else "Yes"
            col_widths[0] = max(col_widths[0], len(profile_id))
            col_widths[1] = max(
                col_widths[1],
                len(profile.metadata.accelerator_model.value),
            )
            col_widths[2] = max(col_widths[2], len(profile.metadata.precision.value))
            col_widths[3] = max(col_widths[3], len(profile.metadata.engine.value))
            col_widths[4] = max(col_widths[4], len(str(profile.metadata.accelerator_count)))
            col_widths[5] = max(col_widths[5], len(profile.metadata.metric.value))
            col_widths[6] = max(col_widths[6], len(profile.metadata.type.value))
            col_widths[7] = max(col_widths[7], len(str(profile.profile_handling.priority)))
            col_widths[8] = max(col_widths[8], len(manual_only_display))
            col_widths[9] = max(col_widths[9], len(state.value.replace("_", " ").title()))

        # Print table header
        header_row = "| " + " | ".join(h.ljust(col_widths[i]) for i, h in enumerate(headers)) + " |"
        lines.append(header_row)
        lines.append("|" + "|".join("-" * (col_widths[i] + 2) for i in range(len(headers))) + "|")

        # Print table rows with colors
        for profile, state in profiles_with_states:
            profile_id = profile.profile_id
            accelerator = profile.metadata.accelerator_model.value
            precision = profile.metadata.precision.value
            engine = profile.metadata.engine.value
            tp_size = str(profile.metadata.accelerator_count)
            metric = profile.metadata.metric.value
            profile_type = profile.metadata.type.value
            priority = str(profile.profile_handling.priority)
            manual_only_display = "No" if self._is_auto_selectable(profile) else "Yes"
            state_display = state.value

            # Get color for this state
            color = PROFILE_STATE_COLORS.get(state, PROFILE_STATE_COLORS["reset"])
            reset = PROFILE_STATE_COLORS["reset"]

            row_data = [
                profile_id,
                accelerator,
                precision,
                engine,
                tp_size,
                metric,
                profile_type,
                priority,
                manual_only_display,
                state_display,
            ]
            row = (
                f"{color}| " + " | ".join(row_data[i].ljust(col_widths[i]) for i in range(len(row_data))) + f" |{reset}"
            )
            lines.append(row)

        if include_legend:
            lines.append("")
            # Print color legend
            lines.append("State Color Legend:")
            for state in ProfileCompatibilityState:
                if state in PROFILE_STATE_COLORS:
                    color_code = PROFILE_STATE_COLORS[state]
                    display_name = state.value.replace("_", " ").title()
                    lines.append(f"  {color_code}■{PROFILE_STATE_COLORS['reset']} {display_name}")

        return lines

    def format_table_report(self, categorized: Dict[ProfileCompatibilityState, List[Profile]]) -> str:
        """
        Format profile compatibility report as table with ANSI colors.

        Args:
            categorized: Dictionary mapping ProfileCompatibilityState to list of profiles

        Returns:
            Formatted table report as string with ANSI color codes
        """
        lines = []
        lines.append("AIM Profile Compatibility Report")
        lines.append("=" * 100)
        lines.append(f"AIM ID: {self.config.aim_id}")
        lines.append(f"Model ID: {self.config.model_id}")
        lines.append(
            f"Accelerator Count: {self.config.accelerator_count} | Accelerator Model: {self.detected_accelerator} | "
            f"Precision: {self.config.precision} | Engine: {self.config.engine} | Metric: {self.config.metric}"
        )
        lines.append("")

        # Collect all profiles with their states
        all_profiles = []
        for state, profiles in categorized.items():
            for profile in profiles:
                all_profiles.append((profile, state))

        if not all_profiles:
            lines.append("No profiles found.")
            return "\n".join(lines)

        lines.append(f"Total profiles analyzed: {len(all_profiles)}")
        lines.append("")

        # Use helper method to format the table
        table_lines = self._format_profile_table(all_profiles, include_legend=True)
        lines.extend(table_lines)
        lines.append("")

        return "\n".join(lines)

    def format_all_profiles_report(self, format_type: str = "text") -> str:
        """
        Format a report of all profiles without hardware detection or compatibility checks.

        Args:
            format_type: Output format ("text" or "table")

        Returns:
            Formatted report as string
        """
        profiles = self.registry.profiles

        if not profiles:
            return "No profiles found."

        if format_type == "table":
            lines = []
            lines.append("AIM Profile Compatibility Report (No Compatibility Checks)")
            lines.append("=" * 100)
            lines.append(f"AIM ID: {self.config.aim_id}")
            lines.append(f"Model ID: {self.config.model_id}")
            lines.append(f"Total profiles discovered: {len(profiles)}")
            lines.append("")

            # Create list of (profile, UNKNOWN state) tuples and sort by profile_id
            profiles_with_state = [
                (p, ProfileCompatibilityState.UNKNOWN)
                for p in sorted(profiles, key=lambda p: (p.profile_handling.priority, p.profile_id))
            ]

            # Reuse the table formatting helper
            table_lines = self._format_profile_table(profiles_with_state, include_legend=True)
            lines.extend(table_lines)

            return "\n".join(lines)

        else:
            # Text format (grouped by accelerator model)
            from collections import defaultdict

            lines = []
            lines.append("AIM Profile Compatibility Report (No Compatibility Checks)")
            lines.append("=" * 50)
            lines.append(f"AIM ID: {self.config.aim_id}")
            lines.append(f"Model ID: {self.config.model_id}")
            lines.append(f"Total profiles discovered: {len(profiles)}")
            lines.append("")

            profiles_by_accelerator = defaultdict(list)
            for profile in profiles:
                profiles_by_accelerator[profile.metadata.accelerator_model].append(profile)

            for accelerator_model in sorted(profiles_by_accelerator.keys(), key=str):
                accelerator_profiles = sorted(profiles_by_accelerator[accelerator_model], key=lambda p: p.profile_id)
                lines.append(f"{accelerator_model} ({len(accelerator_profiles)} profiles):")
                lines.append("-" * 40)

                for profile in accelerator_profiles:
                    manual_flag = "" if self._is_auto_selectable(profile) else " [manual-only]"
                    lines.append(f"  • {profile.profile_id}{manual_flag}")
                    lines.append(f"    Precision: {profile.metadata.precision}")
                    lines.append(f"    Engine: {profile.metadata.engine}")
                    lines.append(f"    TP: {profile.metadata.accelerator_count}")
                    lines.append(f"    Metric: {profile.metadata.metric}")
                    lines.append(f"    Type: {profile.metadata.type}")
                    lines.append(f"    Priority: {profile.profile_handling.priority}")
                lines.append("")

            return "\n".join(lines)
