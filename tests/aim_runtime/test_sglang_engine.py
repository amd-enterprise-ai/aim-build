# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""SGLang serving its own profiles: selection, command generation and the SGLang base image's dry-run."""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from collections.abc import Iterator
from pathlib import Path
from types import ModuleType
from typing import Any
from unittest.mock import Mock, patch

import pytest
import yaml
from click.testing import CliRunner

import aim_runtime.config as runtime_config
from aim_common import Engine, GPUModel, Metric, Precision
from aim_runtime.command_generator import CommandGenerator
from aim_runtime.config import AIMConfig
from aim_runtime.engine_config import load_engine_config
from aim_runtime.engines import SglangEngineArgsModel, build_engine
from aim_runtime.profile_registry import ProfileRegistry
from aim_runtime.profile_selector import ProfileEngineMismatch, ProfileNotFound, ProfileSelector
from aim_runtime.profile_validator import ProfileValidator

REPO_ROOT = Path(__file__).resolve().parents[2]
SGLANG_GFX950_BASE = REPO_ROOT / "assets" / "instinct-gfx950" / "base" / "sglang"
SGLANG_ENGINE_CONFIG = load_engine_config(Engine.SGLANG, str(Path(__file__).parent / "fixtures" / "sglang" / "config"))
SGLANG_LAUNCH = ["sglang", "serve", "--model-type", "llm"]


def _profile(engine: str, accelerator: str = "MI300X", profile_type: str = "general", **extra: Any) -> dict[str, Any]:
    profile: dict[str, Any] = {
        "metadata": {
            "accelerator_count": 1,
            "accelerator_model": accelerator,
            "accelerator_type": "gpu",
            "engine": engine,
            "metric": "latency",
            "precision": "fp16",
            "type": profile_type,
        },
        "engine_args": {"tensor-parallel-size": 1} if engine == "vllm" else {"tp-size": 1},
        "env_vars": {},
    }
    profile.update(extra)
    return profile


def _write(base: Path, relative: str, profile: dict[str, Any]) -> Path:
    path = base / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump(profile), encoding="utf-8")
    return path


def _selector(base: Path, engine: Engine, gpu: GPUModel = GPUModel.MI300X, **config: Any) -> ProfileSelector:
    aim_config = AIMConfig(
        profile_base_path=str(base),
        engine=engine,
        precision=Precision.FP16,
        metric=Metric.LATENCY,
        accelerator_count=1,
        **config,
    )
    with patch("aim_runtime.accelerator_detector.GPUDetector") as detector:
        detector.return_value = Mock(all_gpus_idle=True, has_gpus=True, gpu_models=[gpu], gpu_count=1)
        return ProfileSelector(aim_config)


def _load(path: Path):
    return ProfileRegistry._load_and_validate_profile(str(path), ProfileValidator(), priority=1)


class TestSelection:
    def test_sglang_selects_its_general_profile(self, tmp_path: Path) -> None:
        _write(tmp_path, "general/vllm-mi300x-fp16-tp1-latency.yaml", _profile("vllm"))
        _write(tmp_path, "general/sglang-mi300x-fp16-tp1-latency.yaml", _profile("sglang"))
        selected = _selector(tmp_path, Engine.SGLANG, model_id="org/model").find_profile()
        assert selected.metadata.engine == Engine.SGLANG

    def test_sglang_never_serves_a_vllm_profile(self, tmp_path: Path) -> None:
        _write(tmp_path, "general/vllm-mi300x-fp16-tp1-latency.yaml", _profile("vllm"))
        with pytest.raises(ProfileNotFound):
            _selector(tmp_path, Engine.SGLANG, model_id="org/model").find_profile()

    def test_vllm_never_serves_an_sglang_profile(self, tmp_path: Path) -> None:
        _write(tmp_path, "general/sglang-mi300x-fp16-tp1-latency.yaml", _profile("sglang"))
        with pytest.raises(ProfileNotFound):
            _selector(tmp_path, Engine.VLLM, model_id="org/model").find_profile()

    @pytest.mark.parametrize(("engine", "written_for"), [(Engine.SGLANG, "vllm"), (Engine.VLLM, "sglang")])
    def test_explicit_profile_of_another_engine_is_rejected(
        self, tmp_path: Path, engine: Engine, written_for: str
    ) -> None:
        _write(tmp_path, f"general/{written_for}-mi300x-fp16-tp1-latency.yaml", _profile(written_for))
        selector = _selector(
            tmp_path, engine, model_id="org/model", profile_id=f"general/{written_for}-mi300x-fp16-tp1-latency"
        )
        with pytest.raises(
            ProfileEngineMismatch, match=f"is written for {written_for}, not the configured engine {engine}"
        ):
            selector.find_profile()

    def test_sglang_profile_for_a_gpu_without_an_sglang_image_is_not_loaded(self, tmp_path: Path) -> None:
        _write(tmp_path, "general/sglang-mi250x-fp16-tp1-latency.yaml", _profile("sglang", accelerator="MI250X"))
        selector = _selector(tmp_path, Engine.SGLANG, gpu=GPUModel.MI250X, model_id="org/model")
        assert selector.registry.profiles == []

    @pytest.mark.parametrize(
        "env_vars",
        [
            {"VLLM_ROCM_USE_AITER": "1"},
            {"GPU_ARCHS": "gfx950"},
            {"MAX_JOBS": "2"},
            {"SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION": "1"},
        ],
    )
    def test_sglang_profile_setting_a_variable_it_must_not_set_is_not_loaded(
        self, tmp_path: Path, env_vars: dict[str, str]
    ) -> None:
        path = _write(tmp_path, "general/sglang-mi300x-fp16-tp1-latency.yaml", _profile("sglang", env_vars=env_vars))
        with pytest.raises(ValueError, match=f"Unsupported SGLang environment variable.*{next(iter(env_vars))}"):
            _load(path)
        assert _selector(tmp_path, Engine.SGLANG, model_id="org/model").registry.profiles == []

    def test_sglang_profile_keeps_library_and_sglang_variables(self, tmp_path: Path) -> None:
        env_vars = {
            "NCCL_MIN_NCHANNELS": "112",
            "TORCH_BLAS_PREFER_HIPBLASLT": "1",
            "SGLANG_USE_AITER": "1",
            "SGLANG_AITER_HONOR_EXPLICIT_MEM_FRACTION": "0",
        }
        path = _write(tmp_path, "general/sglang-mi300x-fp16-tp1-latency.yaml", _profile("sglang", env_vars=env_vars))
        assert _load(path).env_vars == env_vars


class TestCommand:
    @pytest.fixture(autouse=True)
    def _four_cpu_pod(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr("aim_runtime.engines.sglang.CpuDetector", lambda: Mock(available_cores=4))
        monkeypatch.delenv("MAX_JOBS", raising=False)
        monkeypatch.delenv("GPU_ARCHS", raising=False)

    def _generator(self, **config: Any) -> CommandGenerator:
        aim_config = AIMConfig(model_id="org/model", engine=Engine.SGLANG, **config)
        return CommandGenerator(aim_config, build_engine(aim_config, SGLANG_ENGINE_CONFIG))

    def test_a_profile_opting_out_in_snake_case_keeps_its_values(self, tmp_path: Path) -> None:
        source = _profile("sglang", engine_args={"enable_metrics": False, "host": "127.0.0.1"})
        profile = _load(_write(tmp_path, "general/sglang-mi300x-fp16-tp1-latency.yaml", source))
        command, _ = self._generator(cache_path=str(tmp_path / "cache")).generate_execution_params(profile)
        assert "--enable-metrics" not in command
        assert command.count("--host") == 1
        assert command[command.index("--host") + 1] == "127.0.0.1"

    def test_profile_command_and_env(self, tmp_path: Path) -> None:
        source = _profile(
            "sglang",
            engine_args={"mem-fraction-static": 0.88, "tp-size": 2},
            env_vars={"SGLANG_USE_AITER": "1", "NCCL_MIN_NCHANNELS": "112"},
        )
        profile = _load(_write(tmp_path, "general/sglang-mi300x-fp16-tp2-latency.yaml", source))
        command, env_vars = self._generator(cache_path=str(tmp_path / "cache")).generate_execution_params(profile)
        assert command == [
            *SGLANG_LAUNCH,
            "--model-path",
            "org/model",
            "--mem-fraction-static",
            "0.88",
            "--tp-size",
            "2",
            "--port",
            "8000",
            "--served-model-name",
            "org/model",
            "--host",
            "0.0.0.0",
            "--enable-metrics",
        ]
        assert env_vars == {
            "SGLANG_USE_AITER": "1",
            "NCCL_MIN_NCHANNELS": "112",
            "MAX_JOBS": "4",
            "GPU_ARCHS": "gfx942",
        }

    def test_an_aim_named_apart_from_its_weights_is_served_under_the_model_id(self, tmp_path: Path) -> None:
        source = _profile("sglang", profile_type="unoptimized", aim_id="org/aim-name", model_id="org/model-weights")
        profile = _load(_write(tmp_path, "unoptimized/sglang-mi300x-fp16-tp1-latency.yaml", source))
        aim_config = AIMConfig(aim_id="org/aim-name", engine=Engine.SGLANG)
        generator = CommandGenerator(aim_config, build_engine(aim_config, SGLANG_ENGINE_CONFIG))
        command, _ = generator.generate_execution_params(profile)
        served = command.index("--served-model-name")
        assert command[served + 1] == "org/model-weights"
        assert command.count("--served-model-name") == 1
        assert "org/aim-name" not in command

    @pytest.mark.parametrize(("accelerator", "gfx_arch"), [("MI300X", "gfx942"), ("MI355X", "gfx950")])
    def test_defaults_follow_the_profile_gpu_and_the_pod_cpu_limit(
        self, tmp_path: Path, accelerator: str, gfx_arch: str
    ) -> None:
        name = f"general/sglang-{accelerator.lower()}-fp16-tp1-latency.yaml"
        profile = _load(_write(tmp_path, name, _profile("sglang", accelerator=accelerator)))
        _, env_vars = self._generator().generate_execution_params(profile)
        assert env_vars["GPU_ARCHS"] == gfx_arch
        assert env_vars["MAX_JOBS"] == "4"

    def test_container_env_keeps_its_own_gpu_arch_and_max_jobs(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.setenv("MAX_JOBS", "16")
        monkeypatch.setenv("GPU_ARCHS", "gfx942")
        profile = _load(_write(tmp_path, "general/sglang-mi300x-fp16-tp1-latency.yaml", _profile("sglang")))
        _, env_vars = self._generator().generate_execution_params(profile)
        assert "MAX_JOBS" not in env_vars
        assert "GPU_ARCHS" not in env_vars


class TestModelProfile:
    """The Qwen3-32B SGLang model profile in ``tests/aim_runtime/fixtures/sglang``, the one run on MI300X."""

    PROFILES = Path(__file__).parent / "fixtures" / "sglang" / "profiles"
    PROFILE = PROFILES / "Qwen" / "Qwen3-32B" / "sglang-mi300x-bf16-tp1-latency.yaml"

    def test_served_verbatim(self, tmp_path: Path) -> None:
        aim_config = AIMConfig(aim_id="Qwen/Qwen3-32B", engine=Engine.SGLANG, cache_path=str(tmp_path))
        profile = _load(self.PROFILE)
        generator = CommandGenerator(aim_config, build_engine(aim_config, SGLANG_ENGINE_CONFIG))
        command, env_vars = generator.generate_execution_params(profile)

        assert command[:6] == [*SGLANG_LAUNCH, "--model-path", "Qwen/Qwen3-32B"]
        assert {"--tool-call-parser", "hermes", "--reasoning-parser", "qwen3", "--tp-size"} <= set(command)
        assert env_vars["SGLANG_USE_AITER"] == "1"

    def test_declares_the_features_the_harness_checks(self) -> None:
        metadata = _load(self.PROFILE).metadata
        assert metadata.has_feature("tool-calling") and metadata.has_feature("reasoning")


class TestSglangBaseImage:
    """``dry-run`` in the layout the instinct-gfx950 SGLang base image ships: its own config and SGLang general profiles."""

    @pytest.fixture
    def gfx950_image(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(runtime_config, "DEFAULT_PROFILE_BASE_PATH", str(SGLANG_GFX950_BASE / "profiles"))
        monkeypatch.setattr(runtime_config, "DEFAULT_CONFIG_PATH", str(SGLANG_GFX950_BASE / "config"))
        for name, value in {
            "AIM_MODEL_ID": "Qwen/Qwen2.5-7B-Instruct",
            "AIM_ACCELERATOR_MODEL": "MI355X",
            "AIM_ACCELERATOR_COUNT": "1",
            "AIM_PRECISION": "fp16",
            "AIM_METRIC": "latency",
            "AIM_ACCELERATOR_FAMILY": "instinct",
            "AIM_ACCELERATOR_TYPE": "gpu",
        }.items():
            monkeypatch.setenv(name, value)
        monkeypatch.delenv("AIM_ALLOW_GENERAL_PROFILE_FALLBACK", raising=False)
        # `--engine` writes AIM_ENGINE into os.environ. Setting it first records it,
        # so monkeypatch removes whatever the CLI leaves behind.
        for name in ("AIM_ID", "AIM_PROFILE_ID", "AIM_ENGINE"):
            monkeypatch.setenv(name, "")
            monkeypatch.delenv(name)

    def test_the_image_is_driven_by_the_sglang_harness(
        self, gfx950_image: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        import entrypoint
        from aim_runtime.harness import CheckInfo, CheckResultType, CheckScope, discovery
        from aim_runtime.harness.sglang_harness import SglangHarness

        sentinel = CheckInfo("sglang_harness", CheckResultType.PASS_FAIL, CheckScope.RUNTIME, "")
        monkeypatch.setattr(discovery, "HARNESS_PATH", tmp_path / "no-harness.py")
        monkeypatch.setattr(SglangHarness, "list_checks", lambda self: [sentinel])

        result = CliRunner().invoke(entrypoint.cli, ["list-checks", "--output-format", "json"])

        assert result.exit_code == 0, result.output
        assert '"name": "sglang_harness"' in result.output

    def test_engine_option_reaches_the_runtime(self, gfx950_image: None) -> None:
        """The image configures SGLang only, so ``--engine vllm`` fails only if the option took effect."""
        import entrypoint

        result = CliRunner().invoke(entrypoint.cli, ["--engine", "vllm", "dry-run", "--format", "json"])

        assert result.exit_code == 1
        assert "No configuration for engine 'vllm'" in result.output

    def test_engine_option_offers_serving_engines_only(self, gfx950_image: None) -> None:
        import entrypoint

        result = CliRunner().invoke(entrypoint.cli, ["--engine", "job", "dry-run"])

        assert result.exit_code == 2
        assert "Invalid value for '--engine'" in result.output

    @pytest.mark.parametrize("engine_option", [[], ["--engine", "sglang"]], ids=["image-engine", "engine-option"])
    def test_dry_run_serves_the_sglang_general_profile(self, gfx950_image: None, engine_option: list[str]) -> None:
        import entrypoint

        result = CliRunner().invoke(entrypoint.cli, [*engine_option, "dry-run", "--format", "json"])
        assert result.exit_code == 0, result.output
        [entry] = json.loads(result.stdout)
        assert entry["path"].endswith("general/sglang-mi355x-fp16-tp1-latency.yaml")
        assert (
            "exec sglang serve --model-type llm --model-path Qwen/Qwen2.5-7B-Instruct --mem-fraction-static 0.88"
            in entry["script"]
        )


class TestEngineArgsValidation:
    """SGLang's own CLI parser checks engine args; a stub ``sglang.srt.server_args`` stands in for SGLang."""

    @pytest.fixture(autouse=True)
    def _stub_sglang(self, monkeypatch: pytest.MonkeyPatch) -> Iterator[None]:
        class ServerArgs:
            @staticmethod
            def add_cli_args(parser: argparse.ArgumentParser) -> None:
                parser.add_argument("--model-path", required=True)
                parser.add_argument("--tp-size", type=int)
                parser.add_argument("--mem-fraction-static", type=float)

        server_args = ModuleType("sglang.srt.server_args")
        server_args.ServerArgs = ServerArgs
        monkeypatch.setitem(sys.modules, "sglang.srt.server_args", server_args)
        SglangEngineArgsModel._sglang_parser.cache_clear()
        yield
        SglangEngineArgsModel._sglang_parser.cache_clear()

    def test_args_sglang_accepts_pass(self) -> None:
        SglangEngineArgsModel.model_validate({"tp-size": 2, "mem-fraction-static": 0.88})

    @pytest.mark.parametrize(
        ("engine_args", "error"),
        [
            ({"not-an-sglang-flag": 1}, "unrecognized arguments: --not-an-sglang-flag"),
            ({"tp-size": "two"}, "argument --tp-size: invalid int value: 'two'"),
        ],
        ids=["unknown-flag", "bad-value"],
    )
    def test_args_sglang_rejects_raise(self, engine_args: dict[str, Any], error: str) -> None:
        with pytest.raises(ValueError, match=f"SGLang engine_args validation failed: {error}"):
            SglangEngineArgsModel.model_validate(engine_args)


@pytest.mark.skipif(importlib.util.find_spec("sglang") is None, reason="SGLang not installed")
class TestInstalledSglangParser:
    """The installed SGLang's parser, which the SGLang base images' unit-test job runs.

    ``SglangEngineArgsModel`` accepts every key when it cannot build that parser,
    so an SGLang release that breaks ``ServerArgs.add_cli_args`` fails here instead
    of skipping.
    """

    def test_parser_builds(self) -> None:
        assert SglangEngineArgsModel._sglang_parser() is not None

    def test_shipped_general_profile_passes(self) -> None:
        path = SGLANG_GFX950_BASE / "profiles" / "general" / "sglang-mi355x-fp16-tp1-latency.yaml"
        SglangEngineArgsModel.model_validate(yaml.safe_load(path.read_text(encoding="utf-8"))["engine_args"])

    def test_unknown_flag_raises(self) -> None:
        with pytest.raises(ValueError, match="unrecognized arguments: --not-an-sglang-flag"):
            SglangEngineArgsModel.model_validate({"not-an-sglang-flag": 1})
