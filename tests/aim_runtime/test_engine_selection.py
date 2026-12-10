# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Engine selection across the runtime: the explicit profile check, engine env defaults and ``--engine``."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any
from unittest.mock import Mock, patch

import pytest
from click.testing import CliRunner

import aim_runtime.config as runtime_config
from aim_common import Engine, GPUModel, Metric, Precision, yaml_io
from aim_runtime.command_generator import CommandGenerator
from aim_runtime.config import AIMConfig
from aim_runtime.engine_config import load_engine_config
from aim_runtime.engines import VllmEngine
from aim_runtime.profile_registry import ProfileRegistry
from aim_runtime.profile_selector import ProfileEngineMismatch, ProfileSelector
from aim_runtime.profile_validator import ProfileValidator

REPO_ROOT = Path(__file__).resolve().parents[2]
VLLM_BASE = REPO_ROOT / "assets" / "instinct" / "base"


def _profile(engine: str) -> dict[str, Any]:
    return {
        "metadata": {
            "accelerator_count": 1,
            "accelerator_model": "MI300X",
            "accelerator_type": "gpu",
            "engine": engine,
            "metric": "latency",
            "precision": "fp16",
            "type": "general",
        },
        "engine_args": {"tensor-parallel-size": 1},
        "env_vars": {},
    }


def _write(base: Path, relative: str, profile: dict[str, Any]) -> Path:
    path = base / relative
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml_io.safe_dump(profile), encoding="utf-8")
    return path


def _selector(base: Path, engine: Engine, **config: Any) -> ProfileSelector:
    aim_config = AIMConfig(
        profile_base_path=str(base),
        engine=engine,
        precision=Precision.FP16,
        metric=Metric.LATENCY,
        accelerator_count=1,
        **config,
    )
    with patch("aim_runtime.accelerator_detector.GPUDetector") as detector:
        detector.return_value = Mock(all_gpus_idle=True, has_gpus=True, gpu_models=[GPUModel.MI300X], gpu_count=1)
        return ProfileSelector(aim_config)


class TestExplicitProfile:
    @pytest.mark.parametrize(("engine", "written_for"), [(Engine.VLLM, "vllm_omni"), (Engine.VLLM_OMNI, "vllm")])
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

    def test_explicit_profile_of_the_configured_engine_is_used(self, tmp_path: Path) -> None:
        _write(tmp_path, "general/vllm-mi300x-fp16-tp1-latency.yaml", _profile("vllm"))
        selector = _selector(
            tmp_path, Engine.VLLM, model_id="org/model", profile_id="general/vllm-mi300x-fp16-tp1-latency"
        )
        assert selector.find_profile().metadata.engine == Engine.VLLM


class _DefaultsEngine(VllmEngine):
    """An engine with one env default, so CommandGenerator's precedence can be checked."""

    def env_defaults(self, profile):
        return {"AIM_TEST_ENGINE_DEFAULT": "engine"}


class TestEngineEnvDefaults:
    @pytest.fixture
    def render(self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
        monkeypatch.delenv("AIM_TEST_ENGINE_DEFAULT", raising=False)
        config = AIMConfig(model_id="org/model", engine=Engine.VLLM, cache_path=str(tmp_path / "cache"))
        engine = _DefaultsEngine(config, load_engine_config(Engine.VLLM, str(VLLM_BASE / "config")))

        def _render(env_vars: dict[str, str]) -> dict[str, str]:
            profile = _profile("vllm") | {"env_vars": env_vars}
            path = _write(tmp_path, "general/vllm-mi300x-fp16-tp1-latency.yaml", profile)
            loaded = ProfileRegistry._load_and_validate_profile(str(path), ProfileValidator(), priority=1)
            _, rendered_env = CommandGenerator(config, engine).generate_execution_params(loaded)
            return rendered_env

        return _render

    def test_the_engine_default_fills_an_unset_variable(self, render) -> None:
        assert render({})["AIM_TEST_ENGINE_DEFAULT"] == "engine"

    def test_the_profile_value_wins(self, render) -> None:
        assert render({"AIM_TEST_ENGINE_DEFAULT": "profile"})["AIM_TEST_ENGINE_DEFAULT"] == "profile"

    def test_the_container_value_wins(self, render, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setenv("AIM_TEST_ENGINE_DEFAULT", "container")
        assert "AIM_TEST_ENGINE_DEFAULT" not in render({})


class TestEngineOption:
    """``--engine`` in the layout the vLLM base image ships: its own config and vLLM general profiles."""

    @pytest.fixture
    def vllm_image(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(runtime_config, "DEFAULT_PROFILE_BASE_PATH", str(VLLM_BASE / "profiles"))
        monkeypatch.setattr(runtime_config, "DEFAULT_CONFIG_PATH", str(VLLM_BASE / "config"))
        # The base images set their own accelerator family and type, which would
        # otherwise filter out these Instinct GPU profiles.
        for name, value in {
            "AIM_MODEL_ID": "org/model",
            "AIM_ACCELERATOR_FAMILY": "instinct",
            "AIM_ACCELERATOR_TYPE": "gpu",
            "AIM_ACCELERATOR_MODEL": "MI300X",
            "AIM_ACCELERATOR_COUNT": "1",
            "AIM_PRECISION": "fp16",
            "AIM_METRIC": "latency",
        }.items():
            monkeypatch.setenv(name, value)
        monkeypatch.delenv("AIM_ALLOW_GENERAL_PROFILE_FALLBACK", raising=False)
        # `--engine` writes AIM_ENGINE into os.environ. Setting it first records it,
        # so monkeypatch removes whatever the CLI leaves behind.
        for name in ("AIM_ID", "AIM_PROFILE_ID", "AIM_ENGINE"):
            monkeypatch.setenv(name, "")
            monkeypatch.delenv(name)

    def test_the_image_engine_serves_its_general_profile(self, vllm_image: None) -> None:
        import entrypoint

        result = CliRunner().invoke(entrypoint.cli, ["dry-run", "--format", "json"])

        assert result.exit_code == 0, result.output
        [entry] = json.loads(result.stdout)
        assert entry["path"].endswith("general/vllm-mi300x-fp16-tp1-latency.yaml")

    def test_engine_option_reaches_the_runtime(self, vllm_image: None) -> None:
        """The image configures vLLM only, so ``--engine vllm_omni`` fails only if the option took effect."""
        import entrypoint

        result = CliRunner().invoke(entrypoint.cli, ["--engine", "vllm_omni", "dry-run", "--format", "json"])

        assert result.exit_code == 1
        assert "No configuration for engine 'vllm_omni'" in result.output

    def test_engine_option_offers_serving_engines_only(self, vllm_image: None) -> None:
        import entrypoint

        result = CliRunner().invoke(entrypoint.cli, ["--engine", "job", "dry-run"])

        assert result.exit_code == 2
        assert "Invalid value for '--engine'" in result.output
