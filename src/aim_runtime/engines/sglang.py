# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""SGLang engine.

Serves LLMs with ``sglang serve --model-type llm``, from profiles written for
SGLang: their ``engine_args`` and ``env_vars`` are SGLang's own.
"""

from __future__ import annotations

import argparse
import functools
import logging
import re
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any, ClassVar, Optional

from pydantic import model_validator
from pydantic.functional_validators import ModelWrapValidatorHandler

from aim_common.engine_args import normalize_engine_arg_key
from aim_runtime.cpu_detector import CpuDetector
from aim_runtime.engines.base import BaseEngine
from aim_runtime.engines.engine_args_models import EngineArgsFormat, EngineArgsModel, engine_args_to_cli_list
from aim_runtime.gpu_detector import get_gfx_arch

if TYPE_CHECKING:
    from aim_runtime.object_model import Profile

logger = logging.getLogger(__name__)


class SglangEngineArgsModel(EngineArgsModel):
    """Validates engine args with SGLang's own CLI parser when SGLang is installed.

    Without SGLang every key is accepted, since ``EngineArgsModel`` allows
    extra keys; the launch itself is then the authority.
    """

    _sglang_cli_argv_prefix: ClassVar[tuple[str, ...]] = ("--model-path", "aim-engine-args-validation-placeholder")

    @staticmethod
    @functools.lru_cache(maxsize=None)
    def _sglang_parser() -> Any:
        """Return SGLang's server arg parser, or None if SGLang is unavailable."""
        try:
            from sglang.srt.server_args import ServerArgs

            def _raise_on_error(message: str) -> None:
                raise ValueError(message)

            parser = argparse.ArgumentParser()
            ServerArgs.add_cli_args(parser)
            parser.error = _raise_on_error  # type: ignore[assignment]
            return parser
        except Exception:
            return None

    @model_validator(mode="wrap")
    @classmethod
    def _validate_with_sglang_if_available(cls, data: Any, handler: ModelWrapValidatorHandler) -> Any:
        parser = cls._sglang_parser()
        if not isinstance(data, dict) or parser is None:
            return handler(data)
        alias_gen = cls.model_config.get("alias_generator")
        normalized = {alias_gen(k): v for k, v in data.items()} if alias_gen else data
        argv = [*cls._sglang_cli_argv_prefix, *engine_args_to_cli_list(normalized)]
        try:
            parser.parse_args(argv)
        except SystemExit as exc:
            raise ValueError(f"SGLang engine_args validation failed (parser exit code {exc.code})") from exc
        except ValueError as exc:
            raise ValueError(f"SGLang engine_args validation failed: {exc}") from exc
        return cls.model_construct(**normalized)


class SglangEngine(BaseEngine):
    """SGLang-backed LLM engine."""

    ARGS_MODEL: ClassVar[Optional[type[EngineArgsModel]]] = SglangEngineArgsModel
    ARGS_FORMAT: ClassVar[EngineArgsFormat] = EngineArgsFormat.STANDARD
    # SGLang drains requests on SIGTERM, then stops its own scheduler and
    # detokenizer. A SIGTERM that reaches those workers directly reads to SGLang
    # as a crash: it aborts the drain and kills itself with SIGKILL.
    SIGNAL_PROCESS_GROUP: ClassVar[bool] = False

    def apply_engine_defaults(self, engine_args: dict[str, Any], served_model_names: list[str]) -> None:
        """Serve on all interfaces with metrics on, under the model id.

        SGLang binds 127.0.0.1 unless told otherwise and only serves
        ``/metrics`` with ``--enable-metrics``. It takes one served model name,
        so aliases beyond the first are dropped.
        """
        engine_args["served-model-name"] = served_model_names[0]
        if len(served_model_names) > 1:
            logger.info(f"SGLang serves one model name; serving {served_model_names[0]}, not {served_model_names[1:]}")
        # A profile may spell a key with underscores; its own value must win over the default.
        present = {normalize_engine_arg_key(key) for key in engine_args}
        if "host" not in present:
            engine_args["host"] = "0.0.0.0"
        if "enable-metrics" not in present:
            engine_args["enable-metrics"] = None

    @classmethod
    def choice_constraint(cls, choices: Sequence[str]) -> dict[str, Any]:
        """SGLang has no choice field; its ``regex`` constraint matching exactly one choice does the same."""
        return {"regex": "(" + "|".join(re.escape(choice) for choice in choices) + ")"}

    @classmethod
    def validate_env_vars(cls, env_vars: dict[str, str], source: str = "") -> None:
        """Reject variables an SGLang profile must not set.

        SGLang never reads a ``VLLM_*`` variable. A profile's ``GPU_ARCHS`` or
        ``MAX_JOBS`` replaces :meth:`env_defaults` on every pod.
        ``SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION=1`` turns off SGLang's own
        scaling of ``mem-fraction-static`` above 8192 tokens of context.
        """
        rejected = sorted(
            name
            for name, value in env_vars.items()
            if name.startswith("VLLM_")
            or name in ("GPU_ARCHS", "MAX_JOBS")
            or (name == "SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION" and str(value) == "1")
        )
        if rejected:
            source_msg = f" in {source}" if source else ""
            raise ValueError(
                f"Unsupported SGLang environment variable(s){source_msg}: {', '.join(rejected)}. "
                "SGLang reads no VLLM_* variable, GPU_ARCHS and MAX_JOBS belong in the container environment, "
                "and SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION must not be 1."
            )

    def env_defaults(self, profile: "Profile") -> dict[str, str]:
        """Limit SGLang's first-use AITER kernel build to this GPU and this pod.

        ``GPU_ARCHS`` comes from the profile's accelerator, which the selector
        matched to the detected GPU, so the build compiles for one architecture.
        ``MAX_JOBS`` is the CPUs available to the container: unset, the build
        runs one job per node CPU (``nproc`` reports the node) and can exhaust
        the pod's memory.
        """
        defaults = {"MAX_JOBS": str(CpuDetector().available_cores)}
        gfx_arch = get_gfx_arch(profile.metadata.accelerator_model.value) if profile.metadata else None
        if gfx_arch:
            defaults["GPU_ARCHS"] = gfx_arch
        return defaults
