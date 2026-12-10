# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT
import logging
import re
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional, TypeVar

from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationInfo, field_validator, model_validator

from aim_common.compat import StrEnum
from aim_common.enums import ParseableStrEnum

logger = logging.getLogger(__name__)

EnumerationType = TypeVar("EnumerationType", bound=StrEnum)


class Precision(StrEnum):
    """Supported precision types."""

    FP4 = "fp4"
    FP8 = "fp8"
    FP16 = "fp16"
    FP32 = "fp32"
    FP64 = "fp64"
    BF16 = "bf16"
    INT4 = "int4"
    INT8 = "int8"


class Engine(StrEnum):
    """Supported engine types.

    Keep in sync with ``ENGINE_CLASSES`` in ``aim_runtime.engines``: every
    member here must map to a concrete engine class there, or ``build_engine``
    will raise at runtime for that engine.
    """

    BENTOML = "bentoml"
    SGLANG = "sglang"
    VLLM = "vllm"
    VLLM_OMNI = "vllm_omni"
    JOB = "job"  # Long-running job container (no HTTP server)


class JobType(StrEnum):
    """Container kind, declared per profile (a missing value means ``service``)."""

    LONG_RUNNING = "long_running"  # HPC job container: no HTTP serving engine
    SERVICE = "service"  # inference server (the default)


class Modality(StrEnum):
    """What a served profile answers: ``generate``, or the pooling task its features declare.

    Every value other than ``generate`` is a pooling-task token of
    :class:`FeatureToken`; a profile declares at most one.
    """

    GENERATE = "generate"
    EMBED = "embed"
    CLASSIFY = "classify"
    RERANK = "rerank"
    TOKEN_CLASSIFY = "token-classify"

    @property
    def is_pooling(self) -> bool:
        return self is not Modality.GENERATE

    @classmethod
    def from_features(cls, features: Iterable[str]) -> "Modality":
        """The pooling task among ``features``, or ``generate`` when they declare none."""
        for token in features:
            canonical = normalize_feature_token(str(token))
            if canonical in POOLING_FEATURE_TOKENS:
                return cls(canonical)
        return cls.GENERATE

    @classmethod
    def from_profile(cls, profile: "ProfileData | None") -> "Modality":
        """The modality of a parsed profile, ``generate`` when there is none."""
        return cls.GENERATE if profile is None else profile.metadata.modality


class Metric(StrEnum):
    """Supported metric types."""

    LATENCY = "latency"
    THROUGHPUT = "throughput"
    # Add more metrics here if needed


class ProfileType(StrEnum):
    """Profile type categories."""

    OPTIMIZED = "optimized"
    UNOPTIMIZED = "unoptimized"
    GENERAL = "general"
    PREVIEW = "preview"


class FeatureToken(StrEnum):
    """Per-profile capability/feature tokens declared in ``metadata.features``.

    ``features`` is a published cross-repo interface: aim-engine round-trips
    the list as opaque strings, so new tokens need no aim-engine change. aim-build is the only validator of this field; unknown tokens are
    warned about, not rejected.

    Adapter tokens — at most one may be declared, they are mutually
    exclusive:

    ADAPTERS — full LoRA support (static + dynamic add/remove/reload).
    ADAPTERS_SCALE_ONLY — LoRA with limited dynamic support (static +
        scale-toggle only, no runtime add/remove), e.g. llama.cpp.

    Validation-gating tokens — each turns on the matching capability check in
    the validation harness and CI, and can select accuracy-eval task sets:

    REASONING — model emits reasoning / chain-of-thought output.
    TOOL_CALLING — model performs tool / function calling.
    STRUCTURED_OUTPUTS — model honours constrained decoding / structured output.

    Pooling-task tokens — at most one may be declared. The profile serves that
    task instead of text generation, which selects its endpoint check, warmup
    request and benchmark client:

    EMBED — sentence embeddings (``/v1/embeddings``).
    CLASSIFY — sequence classification (``/classify``).
    RERANK — cross-encoder scoring of query/document pairs (``/v1/rerank``).
    TOKEN_CLASSIFY — per-token classification (``/pooling``).
    """

    ADAPTERS = "adapters"
    ADAPTERS_SCALE_ONLY = "adapters-scale-only"
    REASONING = "reasoning"
    TOOL_CALLING = "tool-calling"
    STRUCTURED_OUTPUTS = "structured-outputs"
    EMBED = "embed"
    CLASSIFY = "classify"
    RERANK = "rerank"
    TOKEN_CLASSIFY = "token-classify"


# The mutually-exclusive adapter tokens (at most one per profile). Every other
# feature token is a free addition.
ADAPTER_FEATURE_TOKENS = frozenset({FeatureToken.ADAPTERS, FeatureToken.ADAPTERS_SCALE_ONLY})

# The tokens that each gate a family of validation checks.
VALIDATION_FEATURE_TOKENS = frozenset(
    {FeatureToken.REASONING, FeatureToken.TOOL_CALLING, FeatureToken.STRUCTURED_OUTPUTS}
)

# The mutually-exclusive pooling-task tokens (at most one per profile).
POOLING_FEATURE_TOKENS = frozenset(
    {FeatureToken.EMBED, FeatureToken.CLASSIFY, FeatureToken.RERANK, FeatureToken.TOKEN_CLASSIFY}
)


def normalize_feature_token(token: str) -> str:
    """Canonicalize a feature token: strip, lowercase, and ``_`` -> ``-``.

    Lets ``metadata.features`` and lookups tolerate the snake_case spellings
    (e.g. ``tool_calling``) used by the retired ``capabilities`` block and by
    ``--config`` overrides.
    """
    return token.strip().lower().replace("_", "-")


class AcceleratorType(StrEnum):
    """Accelerator type — distinguishes CPU from GPU.

    Used by AIM Engine to build pod spec resource requests
    (e.g. resources.requests.cpu vs amd.com/gpu).
    """

    CPU = "cpu"
    GPU = "gpu"


class AcceleratorFamily(ParseableStrEnum):
    """An accelerator family: a directory under ``assets/`` and the prefix of its image names.

    ``instinct-gfx942`` and ``instinct-gfx950`` hold the AIMs and bases whose upstream image
    serves one Instinct GPU architecture (SGLang). They build with the Instinct Dockerfile and
    dependency lock (:func:`parent_accelerator_family`).
    """

    EPYC = "epyc"
    INSTINCT = "instinct"
    RADEON = "radeon"
    CPU = "cpu"
    INSTINCT_GFX942 = "instinct-gfx942"
    INSTINCT_GFX950 = "instinct-gfx950"


# Families that build with the Dockerfile and dependency lock of another family.
_PARENT_ACCELERATOR_FAMILY: dict[AcceleratorFamily, AcceleratorFamily] = {
    AcceleratorFamily.INSTINCT_GFX942: AcceleratorFamily.INSTINCT,
    AcceleratorFamily.INSTINCT_GFX950: AcceleratorFamily.INSTINCT,
}


def parent_accelerator_family(family: AcceleratorFamily) -> AcceleratorFamily:
    """The family whose Dockerfile and dependency lock ``family`` builds with: itself, or Instinct."""
    return _PARENT_ACCELERATOR_FAMILY.get(family, family)


def child_accelerator_families(family: AcceleratorFamily) -> frozenset[AcceleratorFamily]:
    """The families that build with ``family``'s Dockerfile and dependency lock, ``family`` included when it is its own parent."""
    return frozenset(f for f in AcceleratorFamily if parent_accelerator_family(f) == family)


class AcceleratorModel(StrEnum):
    """Unified accelerator model identifiers covering GPUs and CPUs.

    GPU device ID mappings sourced from the AMD GPU operator NFD rules.
    CPU chip IDs sourced from /proc/cpuinfo model name extraction.
    No collision between GPU PCI IDs (0x-prefixed hex) and CPU chip IDs (decimal).

    Reference: https://github.com/ROCm/gpu-operator/blob/main/helm-charts-k8s/templates/gpu-nfd-default-rule.yaml
    """

    # AMD Instinct series (GPUs)
    MI100 = "MI100"  # 0x738c, 0x738e
    MI250X = "MI250X"  # 0x7408, 0x740c (MI250/MI250X)
    MI210 = "MI210"  # 0x740f, 0x7410 (MI210 VF)
    MI300A = "MI300A"  # 0x74a0
    MI300X = "MI300X"  # 0x74a1, 0x74a9 (MI300X HF), 0x74b5 (MI300X VF), 0x74bd (MI300X HF)
    MI308X = "MI308X"  # 0x74a2, 0x74a8 (MI308X HF), 0x74b6
    MI325X = "MI325X"  # 0x74a5, 0x74b9 (MI325X VF)
    MI350X = "MI350X"  # 0x75a0, 0x75b0 (MI350X VF)
    MI355X = "MI355X"  # 0x75a3, 0x75b3 (MI355X VF)
    MI350P = "MI350P"  # 0x75a8, 0x75b8 (MI350P VF)
    # AMD Radeon Pro series (GPUs)
    R9700 = "R9700"  # 0x7551 (AI PRO R9700 / R9700S / R9600D)
    V710 = "V710"  # 0x7460, 0x7461 (Radeon Pro V710 MxGPU)
    W7900 = "W7900"  # 0x7448, 0x744a (W7900 Dual Slot), 0x744b (W7900D)
    W7800 = "W7800"  # 0x7449 (W7800 48GB), 0x745e
    W6900X = "W6900X"  # 0x73a2
    W6800 = "W6800"  # 0x73a3 (W6800 GL-XL)
    W6800X = "W6800X"  # 0x73ab (W6800X / W6800X Duo)
    V620 = "V620"  # 0x73a1, 0x73ae (Radeon Pro V620 MxGPU)
    # AMD Radeon series (GPUs)
    RX9070 = "RX9070"  # 0x7550 (RX 9070 / 9070 XT)
    RX7900 = "RX7900"  # 0x744c (RX 7900 XT / 7900 XTX / 7900 GRE / 7900M)
    RX6900 = "RX6900"  # 0x73af
    RX6800 = "RX6800"  # 0x73bf (RX 6800 / 6800 XT / 6900 XT)

    # AMD EPYC CPUs
    EPYC_9965 = "EPYC_9965"  # Zen5, 192 cores
    EPYC_ZEN5 = "EPYC_ZEN5"  # Fallback for other Zen5 chips
    EPYC_ZEN4 = "EPYC_ZEN4"  # Fallback for Zen4 chips

    # Sentinel for unknown/undetected CPU
    CPU = "CPU"

    @classmethod
    def _all_accelerator_ids(cls) -> Dict[str, "AcceleratorModel"]:
        """Returns a mapping from accelerator detection IDs to AcceleratorModel.

        GPU PCI device IDs (0x-prefixed hex) and CPU chip IDs (decimal strings)
        share the same lookup — no collision is possible.
        The mapping is cached on the class to avoid recomputation.
        """
        cache_attribute_name = "_CACHED_ACCELERATOR_IDS"
        if not hasattr(cls, cache_attribute_name):
            mapping = {
                # GPU PCI device IDs
                # Reference: https://github.com/ROCm/gpu-operator/blob/main/helm-charts-k8s/templates/gpu-nfd-default-rule.yaml
                # AMD Instinct
                "0x738c": cls.MI100,
                "0x738e": cls.MI100,
                "0x7408": cls.MI250X,
                "0x740c": cls.MI250X,  # MI250/MI250X
                "0x740f": cls.MI210,
                "0x7410": cls.MI210,  # MI210 VF
                "0x74a0": cls.MI300A,
                "0x74a1": cls.MI300X,
                "0x74a2": cls.MI308X,
                "0x74a5": cls.MI325X,
                "0x74a8": cls.MI308X,  # MI308X HF
                "0x74a9": cls.MI300X,  # MI300X HF
                "0x74b5": cls.MI300X,  # MI300X VF
                "0x74b6": cls.MI308X,
                "0x74b9": cls.MI325X,  # MI325X VF
                "0x74bd": cls.MI300X,  # MI300X HF
                "0x75a0": cls.MI350X,
                "0x75a3": cls.MI355X,
                "0x75b0": cls.MI350X,  # MI350X VF
                "0x75b3": cls.MI355X,  # MI355X VF
                "0x75a8": cls.MI350P,
                "0x75b8": cls.MI350P,  # MI350P VF
                # AMD Radeon Pro
                "0x7551": cls.R9700,  # AI PRO R9700 / R9700S / R9600D
                "0x7460": cls.V710,
                "0x7461": cls.V710,  # Radeon Pro V710 MxGPU
                "0x7448": cls.W7900,
                "0x744a": cls.W7900,  # W7900 Dual Slot
                "0x744b": cls.W7900,  # W7900D
                "0x7449": cls.W7800,  # W7800 48GB
                "0x745e": cls.W7800,
                "0x73a2": cls.W6900X,
                "0x73a3": cls.W6800,  # W6800 GL-XL
                "0x73ab": cls.W6800X,  # W6800X / W6800X Duo
                "0x73a1": cls.V620,
                "0x73ae": cls.V620,  # Radeon Pro V620 MxGPU
                # AMD Radeon
                "0x7550": cls.RX9070,  # RX 9070 / 9070 XT
                "0x744c": cls.RX7900,  # RX 7900 XT / 7900 XTX / 7900 GRE / 7900M
                "0x73af": cls.RX6900,
                "0x73bf": cls.RX6800,  # RX 6800 / 6800 XT / 6900 XT
                # CPU chip IDs (from /proc/cpuinfo)
                # See https://www.amd.com/en/products/processors/server/epyc/9005-series.html#zen5
                # AMD EPYC 9005 series (Zen5)
                "9965": cls.EPYC_9965,
                "9845": cls.EPYC_ZEN5,
                "9825": cls.EPYC_ZEN5,
                "9755": cls.EPYC_ZEN5,
                "9745": cls.EPYC_ZEN5,
                "9655P": cls.EPYC_ZEN5,
                "9655": cls.EPYC_ZEN5,
                "9645": cls.EPYC_ZEN5,
                "9575F": cls.EPYC_ZEN5,
                "9565": cls.EPYC_ZEN5,
                "9555P": cls.EPYC_ZEN5,
                "9555": cls.EPYC_ZEN5,
                "9375F": cls.EPYC_ZEN5,
                "9365": cls.EPYC_ZEN5,
                "9355P": cls.EPYC_ZEN5,
                "9355": cls.EPYC_ZEN5,
                "9335": cls.EPYC_ZEN5,
                "9275F": cls.EPYC_ZEN5,
                "9255": cls.EPYC_ZEN5,
                "9175F": cls.EPYC_ZEN5,
                "9135": cls.EPYC_ZEN5,
                "9115": cls.EPYC_ZEN5,
                "9015": cls.EPYC_ZEN5,
                # AMD EPYC 9004 series (Zen4)
                "9754": cls.EPYC_ZEN4,
                "9754S": cls.EPYC_ZEN4,
                "9734": cls.EPYC_ZEN4,
                "9654": cls.EPYC_ZEN4,
                "9654P": cls.EPYC_ZEN4,
                "9634": cls.EPYC_ZEN4,
                "9554": cls.EPYC_ZEN4,
                "9554P": cls.EPYC_ZEN4,
                "9534": cls.EPYC_ZEN4,
                "9454": cls.EPYC_ZEN4,
                "9454P": cls.EPYC_ZEN4,
                "9354": cls.EPYC_ZEN4,
                "9354P": cls.EPYC_ZEN4,
                "9334": cls.EPYC_ZEN4,
                "9254": cls.EPYC_ZEN4,
                "9224": cls.EPYC_ZEN4,
                "9124": cls.EPYC_ZEN4,
                # AMD EPYC 9004 with 3D V-Cache
                "9684X": cls.EPYC_ZEN4,
                "9384X": cls.EPYC_ZEN4,
                "9184X": cls.EPYC_ZEN4,
                # High-frequency AMD EPYC 9004
                "9474F": cls.EPYC_ZEN4,
                "9374F": cls.EPYC_ZEN4,
                "9274F": cls.EPYC_ZEN4,
                "9174F": cls.EPYC_ZEN4,
                "9J14": cls.EPYC_ZEN4,
            }
            setattr(cls, cache_attribute_name, mapping)

        return getattr(cls, cache_attribute_name)

    @classmethod
    def from_string_with_default(
        cls, value: Optional[str], default: Optional["AcceleratorModel"] = None
    ) -> Optional["AcceleratorModel"]:
        """Parse an accelerator model from a string, returning a default instead of raising.

        Args:
            value: Identifier to parse (model name, 0x-prefixed GPU device ID, or CPU chip ID).
            default: Value to return if parsing fails. Defaults to None.
        """
        try:
            return cls.from_string(value)
        except ValueError:
            return default

    @classmethod
    def from_string(cls, value: Optional[str]) -> Optional["AcceleratorModel"]:
        """Create an AcceleratorModel from a string.

        Accepts model names (e.g. 'MI300X', 'EPYC_9965'), GPU device IDs
        (e.g. '0x74a1'), or CPU chip IDs (e.g. '9965').

        Returns None if value is None. Raises ValueError if value is unrecognized.
        """
        if value is None:
            return None

        accelerator_mapping = cls._all_accelerator_ids()

        # Try as enum member name (case-insensitive)
        name_value = value.upper()
        try:
            return cls(name_value)
        except ValueError:
            pass

        # Try as accelerator detection ID (GPU device IDs are lowercase hex, CPU chip IDs are as-is)
        device_value = value.lower()
        if device_value in accelerator_mapping:
            return accelerator_mapping[device_value]

        # Try original case and uppercase for CPU chip IDs with suffixes (e.g. "9575F", "9654P")
        if value in accelerator_mapping:
            return accelerator_mapping[value]
        if name_value in accelerator_mapping:
            return accelerator_mapping[name_value]

        raise ValueError(f"Unknown AcceleratorModel: {value!r}")


# Backwards-compatible aliases — kept so existing imports of GPUModel/CPUModel
# continue to work.  Remove once all callers have migrated to AcceleratorModel.
GPUModel = AcceleratorModel
CPUModel = AcceleratorModel


# Legacy ``metadata.capabilities`` boolean flags mapped onto their feature
# tokens. The block flagged the same things ``features`` does and is retired;
# the shim in ProfileMetadata translates a lingering block for one release
# before it is dropped.
_CAPABILITY_TO_FEATURE = {
    "tool_calling": FeatureToken.TOOL_CALLING,
    "structured_outputs": FeatureToken.STRUCTURED_OUTPUTS,
    "reasoning": FeatureToken.REASONING,
}
# Parses legacy flags with the same rules as the retired ``bool`` fields, so
# ``"false"`` and ``"0"`` stay disabled rather than being truthy strings.
_CAPABILITY_FLAG = TypeAdapter(bool)


DEPRECATED_PROFILE_METADATA_FIELDS = {
    "gpu": "accelerator_model",
    "gpu_count": "accelerator_count",
}
RETIRED_PROFILE_METADATA_FIELDS = frozenset({"manual_selection_only"})


class ProfileMetadata(BaseModel):
    """Metadata information from a profile."""

    model_config = ConfigDict(frozen=True, use_enum_values=False, populate_by_name=True, extra="allow")

    engine: Engine
    accelerator_type: AcceleratorType
    accelerator_model: AcceleratorModel
    precision: Precision
    # A profile always runs on at least one accelerator: GPU profiles count devices,
    # CPU profiles count cores. Zero is not a meaningful deployment target.
    accelerator_count: int = Field(ge=1)
    metric: Metric
    type: ProfileType
    features: List[str] = Field(default_factory=list)
    primary: Optional[bool] = None
    # e.g. "inductor-diff" — when set, appended to accelerator_label so the label
    # still matches the variant-suffixed profile filename stem.
    # Must be a slug (lowercase letter, then lowercase/digits/hyphens). Pydantic
    # only applies the pattern when a value is provided, so None passes through.
    variant: Optional[str] = Field(default=None, pattern=r"^[a-z][a-z0-9-]*$")
    # Defaults to "service" so existing profiles that
    # omit the field keep working; "long_running" marks an HPC job container.
    job_type: JobType = JobType.SERVICE
    # Minimum host RAM (GiB) for the whole deployment, excluding /dev/shm. Not part of
    # the profile's identity, so it is left out of __hash__.
    min_host_memory_gi: Optional[int] = Field(default=None, ge=1)

    @model_validator(mode="before")
    @classmethod
    def _accept_and_warn_about_extra_fields(cls, data: Any, info: ValidationInfo) -> Any:
        """Migrate capabilities, then accept and warn about other extra fields."""
        if not isinstance(data, dict):
            return data

        normalized = dict(data)
        source = info.context.get("source") if isinstance(info.context, dict) else None
        location = f" in {source}" if source else ""

        if "capabilities" in normalized:
            capabilities = normalized.pop("capabilities") or {}
            enabled = (
                [
                    (flag, token)
                    for flag, token in _CAPABILITY_TO_FEATURE.items()
                    if _CAPABILITY_FLAG.validate_python(capabilities.get(flag, False))
                ]
                if isinstance(capabilities, dict)
                else []
            )
            if enabled:
                logger.warning(
                    "metadata.capabilities%s is deprecated; declare these metadata.features "
                    "tokens instead (%s). Support will be removed in the next release.",
                    location,
                    ", ".join(f"{flag} -> {token.value}" for flag, token in enabled),
                )
            features = list(normalized.get("features") or [])
            for _, token in enabled:
                if token.value not in features:
                    features.append(token.value)
            normalized["features"] = features

        extra_fields = sorted(set(normalized) - set(cls.model_fields))
        if not extra_fields:
            return normalized

        details = []
        for field in extra_fields:
            replacement = DEPRECATED_PROFILE_METADATA_FIELDS.get(field)
            if replacement:
                normalized.setdefault(replacement, normalized[field])
                details.append(f"'{field}' (use '{replacement}')")
            elif field in RETIRED_PROFILE_METADATA_FIELDS:
                details.append(f"'{field}' (retired and ignored)")
            else:
                details.append(f"'{field}' (unsupported)")

        if not DEPRECATED_PROFILE_METADATA_FIELDS.keys().isdisjoint(normalized):
            normalized.setdefault("accelerator_type", AcceleratorType.GPU.value)

        logger.warning(
            f"Profile metadata{location} contains unsupported or deprecated field(s): {', '.join(details)}. "
            "They are accepted for backwards compatibility, but profiles containing them will stop working "
            "in a future release."
        )
        return normalized

    @field_validator("features", mode="after")
    @classmethod
    def _validate_features(cls, v: List[str]) -> List[str]:
        """Normalize tokens and enforce the adapter-token contract.

        Tokens are canonicalized (strip/lowercase/``_``->``-``) and de-duplicated
        while preserving order. Tokens outside :class:`FeatureToken` are warned
        about but kept — aim-build is the only validator of this cross-repo
        field, so a typo should be visible without failing a whole image.
        At most one adapter token may be declared (``adapters`` and
        ``adapters-scale-only`` are mutually exclusive).
        """
        known = {token.value for token in FeatureToken}
        normalized: List[str] = []
        for token in v:
            canonical = normalize_feature_token(token)
            if canonical not in known:
                logger.warning(
                    "metadata.features contains unknown token %r; known tokens are %s.",
                    token,
                    ", ".join(sorted(known)),
                )
            if canonical not in normalized:
                normalized.append(canonical)

        declared_adapter_tokens = [token for token in normalized if token in ADAPTER_FEATURE_TOKENS]
        if len(declared_adapter_tokens) > 1:
            raise ValueError(
                "features may declare at most one adapter token; " f"{declared_adapter_tokens} are mutually exclusive."
            )
        declared_pooling_tokens = [token for token in normalized if token in POOLING_FEATURE_TOKENS]
        if len(declared_pooling_tokens) > 1:
            raise ValueError(
                "features may declare at most one pooling task; " f"{declared_pooling_tokens} are mutually exclusive."
            )
        return normalized

    @field_validator("engine", "precision", "metric", "type", "accelerator_type", mode="before")
    @classmethod
    def _case_insensitive_enum(cls, v, info):
        """Parse enum values case-insensitively."""
        if isinstance(v, str):
            enum_map = {
                "engine": Engine,
                "precision": Precision,
                "metric": Metric,
                "type": ProfileType,
                "accelerator_type": AcceleratorType,
            }
            enum_class = enum_map[info.field_name]
            try:
                return enum_class(v)
            except ValueError:
                for member in enum_class:
                    if member.value.lower() == v.lower():
                        return member
                raise
        return v

    @field_validator("accelerator_model", mode="before")
    @classmethod
    def _parse_accelerator(cls, v):
        """Parse accelerator values using AcceleratorModel.from_string for device ID support."""
        if isinstance(v, str):
            return AcceleratorModel.from_string(v)
        return v

    def __str__(self) -> str:
        """Human-readable label for display purposes. Generally, matches profile file name. Currently, there is one case
        where it is different, namely for gpt-oss models' precision (mxfp4 in file name and fp4 in the metadata)"""
        return self.accelerator_label

    def __hash__(self) -> int:
        return hash(
            (
                self.engine,
                self.accelerator_type,
                self.accelerator_model,
                self.precision,
                self.accelerator_count,
                self.metric,
                self.type,
                tuple(self.features),
                self.variant,
            )
        )

    @property
    def modality(self) -> Modality:
        """What the profile serves: its pooling-task feature, or ``generate``."""
        return Modality.from_features(self.features)

    def has_feature(self, token: str) -> bool:
        """Return whether ``token`` is declared in ``metadata.features``.

        Normalizes both sides so snake_case spellings (e.g. ``tool_calling``)
        match their kebab-case tokens (``tool-calling``).
        """
        canonical = normalize_feature_token(token)
        return any(normalize_feature_token(f) == canonical for f in self.features)

    @property
    def adapter_token(self) -> Optional[FeatureToken]:
        """Return the declared adapter token, or None if the profile has none.

        At most one adapter token can be present (enforced by the validator).
        """
        for token in self.features:
            if token in ADAPTER_FEATURE_TOKENS:
                return FeatureToken(token)
        return None

    @property
    def supports_adapters(self) -> bool:
        """True when the profile declares any LoRA adapter capability token."""
        return self.adapter_token is not None

    @property
    def accelerator_label(self) -> str:
        """Human-readable label mirroring the profile id format (e.g. 'vllm-mi300x-fp16-tp1-latency').

        Matches the profile filename stem convention
        ``{engine}-{accelerator}-{precision}-tp{accelerator_count}-{metric}`` (plus an
        optional ``-{variant}`` suffix) so the label can be used interchangeably with
        profile ids in logs and UI surfaces.
        """
        acc_segment = self.accelerator_model.value.lower()
        # CPU profiles use tp1 (one logical socket) regardless of accelerator_count,
        # which represents recommended core count rather than tensor-parallel degree.
        tp = 1 if self.accelerator_type == AcceleratorType.CPU else self.accelerator_count
        base = f"{self.engine.value.lower()}-{acc_segment}-{self.precision.value.lower()}-tp{tp}-{self.metric.value.lower()}"
        if self.variant:
            return f"{base}-{self.variant}"
        return base

    def to_dict(self) -> Dict[str, Any]:
        """Convert the profile metadata to a dictionary for serialization."""
        output = self.model_dump(mode="json", exclude_none=True)
        # Omit empty features to keep YAML round-trips minimal (exclude_none does
        # not drop []).
        if not output.get("features"):
            output.pop("features", None)
        # The default job_type ("service") is implied; keep legacy round-trips minimal.
        if output.get("job_type") == JobType.SERVICE.value:
            output.pop("job_type", None)
        return output

    @classmethod
    def from_dict(cls, data: Dict[str, Any], source: Optional[str] = None) -> "ProfileMetadata":
        """Create a ProfileMetadata instance from a dictionary."""
        return cls.model_validate(data, context={"source": source})


def modality_errors(metadata: ProfileMetadata, engine_args: Dict[str, Any]) -> List[str]:
    """Return why the profile's pooling-task feature disagrees with the rest of the profile, if it does.

    Checked by the ``check-profile-names`` hook and the harness ``profile_schema``
    check, not on load: a profile rendered elsewhere must still serve.
    """
    modality = metadata.modality
    errors = []
    if metadata.engine == Engine.VLLM:
        pooling_runner = engine_args.get("runner") == "pooling"
        if pooling_runner and not modality.is_pooling:
            pooling = ", ".join(sorted(token.value for token in POOLING_FEATURE_TOKENS))
            errors.append(f"engine_args sets 'runner: pooling', so metadata.features must declare one of: {pooling}")
        if modality.is_pooling and not pooling_runner:
            errors.append(f"the '{modality.value}' feature needs 'runner: pooling' in engine_args")
    if modality.is_pooling:
        declared = sorted(token.value for token in VALIDATION_FEATURE_TOKENS if metadata.has_feature(token))
        if declared:
            errors.append(
                f"the {', '.join(declared)} feature tokens apply to generation only; "
                f"this '{modality.value}' profile cannot declare them"
            )
    return errors


class ProfileData(BaseModel):
    """Pydantic model for general AIM profile YAML files."""

    metadata: ProfileMetadata
    env_vars: Dict[str, str]
    engine_args: Dict[str, Any]


class DownloadFilter(BaseModel):
    """Hugging Face file filters declared by a model profile."""

    model_config = ConfigDict(frozen=True, extra="forbid")

    include: List[str] = Field(default_factory=list)
    exclude: List[str] = Field(default_factory=list)

    @field_validator("include", "exclude")
    @classmethod
    def _validate_patterns(cls, patterns: List[str]) -> List[str]:
        for pattern in patterns:
            if not pattern:
                raise ValueError("download filter patterns must not be empty")
            if "," in pattern or any(character.isspace() for character in pattern):
                raise ValueError("download filter patterns must not contain commas or whitespace")
        return patterns


class ModelProfileData(ProfileData):
    """Pydantic model for model-specific AIM profile YAML files."""

    aim_id: str
    model_id: str
    download_filter: Optional[DownloadFilter] = None


@dataclass(frozen=True)
class CanonicalName:

    org: str
    model_name: str

    @classmethod
    def _sanitize(cls, name: str) -> str:
        sanitized = name.lower()
        sanitized = re.sub(r"[^a-z0-9._-]", "-", sanitized)
        sanitized = re.sub(r"[-_.]+", "-", sanitized)
        sanitized = sanitized.strip("-_.")
        return sanitized

    @property
    def sanitize(self):
        return self._sanitize(self.canonical)

    @property
    def canonical(self) -> str:
        return f"{self.org}/{self.model_name}"

    @property
    def org_sanitized(self) -> str:
        return self._sanitize(self.org)

    @property
    def model_name_sanitized(self) -> str:
        return self._sanitize(self.model_name)

    @classmethod
    def from_string(cls, canonical_name: Optional[str]) -> Optional["CanonicalName"]:
        if not canonical_name:
            return None
        org, model_name = canonical_name.split("/", 1)
        return cls(org, model_name)

    @classmethod
    def from_profile_yaml_path(cls, profile_yaml_path: Path) -> Optional["CanonicalName"]:
        if profile_yaml_path is None:
            return None

        parts = profile_yaml_path.parts
        if len(parts) < 4:
            return None

        org, model_name = profile_yaml_path.parts[-4], profile_yaml_path.parts[-3]
        return cls(org, model_name)

    @property
    def publisher(self):
        org_publisher_mapping = {
            "CohereLabs": "Cohere Labs",
            "deepseek-ai": "DeepSeek",
            "google": "Google",
            "meta-llama": "Meta",
            "MiniMaxAI": "MiniMax",
            "mistralai": "Mistral AI",
            "moonshotai": "Moonshot AI",
            "openai": "OpenAI",
            "Qwen": "Qwen",
            "zai-org": "Z.ai",
        }

        return org_publisher_mapping.get(self.org, self.org)

    @property
    def title(self):
        return self.model_name.replace("-", " ").title()
