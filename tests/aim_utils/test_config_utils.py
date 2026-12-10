# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

import json
import logging
import os
from pathlib import Path
from unittest.mock import MagicMock, patch

import click
import pytest
import yaml
from click.testing import CliRunner
from pydantic import ValidationError

from aim_utils.asset_utils import AssetDescriptor
from aim_utils.config_utils import (
    LEGACY_VLLM_BASE_TARGET_ID,
    AiterPrebuildMixin,
    BaseImageConfig,
    BaseImageConfigFile,
    BaseImageTargetConfig,
    BenchmarkClientMixin,
    CiBaseImageConfig,
    CiBaseImageTarget,
    ConfigInitializer,
    EvaluationDepsMixin,
    Initializer,
    _check_profiles_match_image_tag,
    cli,
    dockerfile_installs_aiter_kernels,
    get_canonical_name,
    normalize_base_image_targets,
    resolve_ci_base_image_targets,
    resolve_ci_engine_config,
)
from aim_utils.image_naming import ImageName

REGISTRY_HOST = "docker.io"
REGISTRY_NAMESPACE = "namespace"


@pytest.fixture
def runner():
    return CliRunner()


@pytest.fixture
def temp_assets_dir(tmp_path):
    assets_dir = tmp_path / "assets"
    assets_dir.mkdir()
    return assets_dir


def _write_sample_model_config(assets_dir: Path, *, grouped: bool = False) -> Path:
    model_dir = assets_dir / ("model" if grouped else "") / "org" / "model"
    model_dir.mkdir(parents=True)
    config_file = model_dir / "config.yaml"
    config_file.write_text("""
base_image:
  registry_host: docker.io
  base_registry_namespace: test-namespace
  base_repository: test-repo
  base_tag: 1.0.0
templates:
  deployment: docs/templates/DEPLOYMENT.md
  readme: docs/templates/README.md
""")
    return config_file


@pytest.fixture
def sample_config_file(temp_assets_dir):
    return _write_sample_model_config(temp_assets_dir)


ACCELERATOR_CASES = [
    (
        "instinct",
        {
            "registry_host": "docker.io",
            "base_registry_namespace": "vllm",
            "base_repository": "vllm-openai-rocm",
            "base_tag": "v0.16.0",
            "expected_repository": "aim-instinct-base",  # Private push repository
            "expected_canonical_repository": "aim-instinct-base",
            "expected_public_repository": "aim-base",  # Public backward-compatible name
            "expected_dockerfile": "docker/Dockerfile.aim-instinct-base",
            "expected_run_validation": True,
            "expected_model_service_validation_supported": True,
            "expected_integration_validation_supported": True,
            "expected_upstream_image_ref": "docker.io/vllm/vllm-openai-rocm:v0.16.0",
        },
    ),
    (
        "epyc",
        {
            "registry_host": "docker.io",
            "base_registry_namespace": "amdih",
            "base_repository": "zendnn_zentorch",
            "base_tag": "vllm_v0.15.1_zentorch_v5.2.0_ubuntu22.04_r5.2_rc3",
            "expected_repository": "aim-epyc-base",
            "expected_canonical_repository": "aim-epyc-base",
            "expected_public_repository": "aim-epyc-base",  # Same as canonical
            "expected_dockerfile": "docker/Dockerfile.aim-epyc-base",
            "expected_run_validation": False,
            "expected_model_service_validation_supported": False,
            "expected_integration_validation_supported": False,
            "expected_upstream_image_ref": "docker.io/amdih/zendnn_zentorch:vllm_v0.15.1_zentorch_v5.2.0_ubuntu22.04_r5.2_rc3",
        },
    ),
    (
        "radeon",
        {
            "registry_host": "docker.io",
            "base_registry_namespace": "hyoon11",
            "base_repository": "vllm-dev",
            "base_tag": "20260317_81_py3.12_torch2.9_triton3.5_navi_upstream_89a77b1_ubuntu24.04",
            "expected_repository": "aim-radeon-base",
            "expected_canonical_repository": "aim-radeon-base",
            "expected_public_repository": "aim-radeon-base",  # Same as canonical
            "expected_dockerfile": "docker/Dockerfile.aim-radeon-base",
            "expected_run_validation": True,
            "expected_model_service_validation_supported": True,
            "expected_integration_validation_supported": True,
            "expected_upstream_image_ref": "docker.io/hyoon11/vllm-dev:20260317_81_py3.12_torch2.9_triton3.5_navi_upstream_89a77b1_ubuntu24.04",
        },
    ),
    (
        "cpu",
        {
            "registry_host": "docker.io",
            "base_registry_namespace": "vllm",
            "base_repository": "vllm-openai-cpu",
            "base_tag": "v0.16.0",
            "expected_repository": "aim-cpu-base",
            "expected_canonical_repository": "aim-cpu-base",
            "expected_public_repository": "aim-cpu-base",  # Same as canonical
            "expected_dockerfile": "docker/Dockerfile.aim-cpu-base",
            "expected_run_validation": False,
            "expected_model_service_validation_supported": False,
            "expected_integration_validation_supported": False,
            "expected_upstream_image_ref": "docker.io/vllm/vllm-openai-cpu:v0.16.0",
        },
    ),
]


def write_base_config(tmp_path, accelerator, case, install_evaluation_deps=None):
    config_dir = tmp_path / "assets" / accelerator / "base"
    config_dir.mkdir(parents=True)
    config_file = config_dir / "config.yaml"
    evaluation_deps = "" if install_evaluation_deps is None else f"install_evaluation_deps: {install_evaluation_deps}\n"
    config_file.write_text(f"""
templates:
  deployment: docs/templates/DEPLOYMENT.md
  readme: docs/templates/README.md
base_image:
  registry_host: {case["registry_host"]}
  base_registry_namespace: {case["base_registry_namespace"]}
  base_repository: {case["base_repository"]}
  base_tag: {case["base_tag"]}
{evaluation_deps}""")
    return config_file


def write_named_base_target_config(
    tmp_path,
    accelerator,
    target_id,
    *,
    registry_host,
    base_registry_namespace,
    base_repository,
    base_tag,
    extra="",
):
    config_dir = tmp_path / "assets" / accelerator / "base" / target_id
    config_dir.mkdir(parents=True)
    config_file = config_dir / "config.yaml"

    config_file.write_text(f"""
base_image:
  registry_host: {registry_host}
  base_registry_namespace: {base_registry_namespace}
  base_repository: {base_repository}
  base_tag: {base_tag}
templates:
  deployment: docs/templates/DEPLOYMENT.md
  readme: docs/templates/README.md
{extra}""")
    return config_file


def get_accelerator_case(accelerator):
    for case_accelerator, case in ACCELERATOR_CASES:
        if case_accelerator == accelerator:
            return case
    raise KeyError(f"Unknown accelerator case: {accelerator}")


@pytest.fixture
def mock_file_readers():
    with patch("aim_utils.config_utils.TomlFileReader") as toml_reader:
        toml_instance = MagicMock()
        toml_instance.read_value.return_value = "2.0.0"
        toml_reader.return_value = toml_instance

        yield toml_reader


class TestGetCanonicalName:
    def test_get_canonical_name_from_option(self):
        result = get_canonical_name("org/model")
        assert result == "org/model"

    def test_get_canonical_name_from_env(self):
        with patch.dict(os.environ, {"CANONICAL_NAME": "env-org/env-model"}):
            result = get_canonical_name(None)
            assert result == "env-org/env-model"

    def test_get_canonical_name_missing_raises_error(self):
        with patch.dict(os.environ, {}, clear=True):
            os.environ.pop("CANONICAL_NAME", None)
            with pytest.raises(ValueError, match="Canonical name must be provided"):
                get_canonical_name(None)

    def test_get_canonical_name_option_takes_precedence(self):
        with patch.dict(os.environ, {"CANONICAL_NAME": "env-value"}):
            result = get_canonical_name("option-value")
            assert result == "option-value"


class TestCliInit:
    def test_init_command(self, runner, temp_assets_dir, monkeypatch):
        monkeypatch.setenv("AIM_REGISTRY_HOSTNAME", REGISTRY_HOST)
        monkeypatch.setenv("AIM_REGISTRY_NAMESPACE", REGISTRY_NAMESPACE)
        with patch("aim_utils.config_utils.ConfigInitializer") as mock_initializer:
            mock_instance = MagicMock()
            mock_initializer.return_value = mock_instance

            result = runner.invoke(cli, ["init", "--assets_path", str(temp_assets_dir)])

            assert result.exit_code == 0
            mock_initializer.assert_called_once_with(
                assets_path=str(temp_assets_dir),
                recreate=False,
                registry_host=REGISTRY_HOST,
                registry_namespace=REGISTRY_NAMESPACE,
            )
            mock_instance.initialize_all.assert_called_once()

    def test_init_command_with_options(self, runner, temp_assets_dir, monkeypatch):
        monkeypatch.setenv("AIM_REGISTRY_HOSTNAME", REGISTRY_HOST)
        monkeypatch.setenv("AIM_REGISTRY_NAMESPACE", REGISTRY_NAMESPACE)
        with patch("aim_utils.config_utils.ConfigInitializer") as mock_initializer:
            mock_instance = MagicMock()
            mock_initializer.return_value = mock_instance

            result = runner.invoke(cli, ["init", "--assets_path", str(temp_assets_dir), "--recreate"])

            assert result.exit_code == 0
            mock_initializer.assert_called_once_with(
                assets_path=str(temp_assets_dir),
                recreate=True,
                registry_host=REGISTRY_HOST,
                registry_namespace=REGISTRY_NAMESPACE,
            )


class TestCliGet:
    def test_get_command(self, runner, temp_assets_dir, sample_config_file):
        result = runner.invoke(
            cli, ["get", "base_image.base_tag", "--canonical_name", "org/model", "--assets_path", str(temp_assets_dir)]
        )

        assert result.exit_code == 0
        assert "1.0.0" == result.output.strip()

    def test_get_command_nested_key(self, runner, temp_assets_dir, sample_config_file):
        result = runner.invoke(
            cli,
            ["get", "base_image.registry_host", "--canonical_name", "org/model", "--assets_path", str(temp_assets_dir)],
        )

        assert result.exit_code == 0
        assert "docker.io" == result.output.strip()

    def test_get_command_supports_grouped_model_layout(self, runner, temp_assets_dir):
        _write_sample_model_config(temp_assets_dir, grouped=True)

        result = runner.invoke(
            cli, ["get", "base_image.base_tag", "--canonical_name", "org/model", "--assets_path", str(temp_assets_dir)]
        )

        assert result.exit_code == 0
        assert result.output.strip() == "1.0.0"

    def test_get_command_missing_key(self, runner, temp_assets_dir, sample_config_file):
        result = runner.invoke(
            cli, ["get", "nonexistent.key", "--canonical_name", "org/model", "--assets_path", str(temp_assets_dir)]
        )

        assert result.exit_code == 0
        assert "None" == result.output.strip()


class TestCliGetBaseImageRef:
    def test_get_base_image_ref_with_registry(self, runner, temp_assets_dir, sample_config_file):
        result = runner.invoke(
            cli, ["get-base-image-ref", "--canonical_name", "org/model", "--assets_path", str(temp_assets_dir)]
        )

        assert result.exit_code == 0

        expected_result = "base_image_ref=docker.io/test-namespace/test-repo:1.0.0"
        github_output = os.getenv("GITHUB_OUTPUT")

        if github_output:
            assert "" == result.output.strip()
            with open(github_output, "r") as f:
                output_content = f.read().strip()
                assert expected_result in output_content
        else:
            assert "base_image_ref=docker.io/test-namespace/test-repo:1.0.0" == result.output.strip()

    def test_get_base_image_ref_supports_grouped_model_layout(self, runner, temp_assets_dir, monkeypatch):
        monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
        _write_sample_model_config(temp_assets_dir, grouped=True)

        result = runner.invoke(
            cli, ["get-base-image-ref", "--canonical_name", "org/model", "--assets_path", str(temp_assets_dir)]
        )

        assert result.exit_code == 0
        assert result.output.strip() == "base_image_ref=docker.io/test-namespace/test-repo:1.0.0"

    def test_resolve_model_assets_dir_command_supports_grouped_layout(self, runner, temp_assets_dir):
        grouped_config = _write_sample_model_config(temp_assets_dir, grouped=True)

        result = runner.invoke(
            cli, ["resolve-model-assets-dir", "--canonical_name", "org/model", "--assets_path", str(temp_assets_dir)]
        )

        assert result.exit_code == 0
        assert result.output.strip() == str(grouped_config.parent)

    def test_get_base_image_ref_incomplete_config(self, runner, temp_assets_dir):
        model_dir = temp_assets_dir / "org3" / "model3"
        model_dir.mkdir(parents=True)
        config_file = model_dir / "config.yaml"
        config_file.write_text("""
base_image:
  base_registry_namespace: namespace
""")

        result = runner.invoke(
            cli, ["get-base-image-ref", "--canonical_name", "org3/model3", "--assets_path", str(temp_assets_dir)]
        )

        assert result.exit_code != 0
        assert isinstance(result.exception, ValueError)


class TestCliInvokeWithoutCommand:
    def test_cli_without_command(self, runner):
        result = runner.invoke(cli)
        assert result.exit_code == 0


class TestConfigInitializer:
    def test_config_initializer_creation(self, temp_assets_dir):
        initializer = ConfigInitializer(
            assets_path=str(temp_assets_dir),
            registry_host=REGISTRY_HOST,
            registry_namespace=REGISTRY_NAMESPACE,
        )
        assert isinstance(initializer, Initializer)

    def test_initialize_base_config(self, temp_assets_dir):
        base_dir = temp_assets_dir / "base"
        base_dir.mkdir()

        with patch("aim_utils.config_utils.save_yaml") as mock_save:
            initializer = ConfigInitializer(
                assets_path=str(temp_assets_dir),
                registry_host=REGISTRY_HOST,
                registry_namespace=REGISTRY_NAMESPACE,
            )
            descriptor = AssetDescriptor(
                is_base=True,
                is_custom=False,
                directory=base_dir,
                org=None,
                model_name=None,
            )
            initializer.initialize(descriptor)

            mock_save.assert_called_once()
            call_args = mock_save.call_args
            config = call_args[0][0]
            assert "base_image" in config
            assert config["base_image"]["registry_host"] == "docker.io"
            assert config["base_image"]["base_registry_namespace"] == "vllm"
            assert config["base_image"]["base_repository"] == "vllm-openai-rocm"
            assert config["base_image"]["base_tag"] == "v0.20.0"

    @pytest.mark.parametrize(("accelerator", "case"), ACCELERATOR_CASES, ids=["instinct", "epyc", "radeon", "cpu"])
    def test_initialize_model_config(self, tmp_path, mock_file_readers, accelerator, case):
        model_dir = tmp_path / "assets" / accelerator / "org" / "model"
        model_dir.mkdir(parents=True)

        with patch("aim_utils.config_utils.save_yaml") as mock_save:
            initializer = ConfigInitializer(
                assets_path=str(tmp_path / "assets" / accelerator),
                registry_host=REGISTRY_HOST,
                registry_namespace=REGISTRY_NAMESPACE,
            )
            descriptor = AssetDescriptor(
                is_base=False,
                is_custom=False,
                directory=model_dir,
                org="org",
                model_name="model",
            )
            initializer.initialize(descriptor)

            mock_save.assert_called_once()
            call_args = mock_save.call_args
            config = call_args[0][0]
            assert "base_image" in config
            assert config["base_image"]["registry_host"] == REGISTRY_HOST
            assert config["base_image"]["base_registry_namespace"] == REGISTRY_NAMESPACE
            # Generated configs declare the public name, which is what consumers pull.
            assert config["base_image"]["base_repository"] == case["expected_public_repository"]
            assert config["base_image"]["base_tag"] == "2.0.0"

    def test_initialize_skips_existing_file(self, temp_assets_dir, mock_file_readers):
        model_dir = temp_assets_dir / "org" / "model"
        model_dir.mkdir(parents=True)
        config_file = model_dir / "config.yaml"
        config_file.write_text("existing: config")

        with patch("aim_utils.config_utils.save_yaml") as mock_save:
            initializer = ConfigInitializer(
                assets_path=str(temp_assets_dir),
                registry_host=REGISTRY_HOST,
                registry_namespace=REGISTRY_NAMESPACE,
            )
            descriptor = AssetDescriptor(
                is_base=False,
                is_custom=False,
                directory=model_dir,
                org="org",
                model_name="model",
            )
            initializer.initialize(descriptor)

            mock_save.assert_not_called()

    def test_initialize_recreates_existing_file(self, temp_assets_dir, mock_file_readers):
        # Create a directory structure with accelerator family
        instinct_dir = temp_assets_dir / "instinct"
        instinct_dir.mkdir()
        model_dir = instinct_dir / "org" / "model"
        model_dir.mkdir(parents=True)
        config_file = model_dir / "config.yaml"
        config_file.write_text("existing: config")

        with patch("aim_utils.config_utils.save_yaml") as mock_save:
            initializer = ConfigInitializer(
                assets_path=str(instinct_dir),
                recreate=True,
                registry_host=REGISTRY_HOST,
                registry_namespace=REGISTRY_NAMESPACE,
            )
            descriptor = AssetDescriptor(
                is_base=False,
                is_custom=False,
                directory=model_dir,
                org="org",
                model_name="model",
            )
            initializer.initialize(descriptor)

            mock_save.assert_called_once()

    def test_initialize_all_calls_initialize(self, temp_assets_dir):
        leaf_dir1 = temp_assets_dir / "org1" / "model1"
        leaf_dir2 = temp_assets_dir / "org2" / "model2"
        leaf_dir1.mkdir(parents=True)
        leaf_dir2.mkdir(parents=True)

        descriptor1 = AssetDescriptor(
            is_base=False,
            is_custom=False,
            directory=leaf_dir1,
            org="org1",
            model_name="model1",
        )
        descriptor2 = AssetDescriptor(
            is_base=False,
            is_custom=False,
            directory=leaf_dir2,
            org="org2",
            model_name="model2",
        )

        with (
            patch.object(ConfigInitializer, "get_reference_descriptors") as mock_get_descriptors,
            patch.object(ConfigInitializer, "initialize") as mock_init,
        ):
            mock_get_descriptors.return_value = [descriptor1, descriptor2]

            initializer = ConfigInitializer(
                assets_path=str(temp_assets_dir),
                registry_host=REGISTRY_HOST,
                registry_namespace=REGISTRY_NAMESPACE,
            )
            initializer.initialize_all()

            assert mock_init.call_count == 2
            mock_init.assert_any_call(descriptor1)
            mock_init.assert_any_call(descriptor2)


class TestCiBaseImageConfig:
    @pytest.mark.parametrize(("accelerator", "case"), ACCELERATOR_CASES, ids=["instinct", "epyc", "radeon", "cpu"])
    def test_legacy_target_from_resolve_ci_base_image_targets(self, tmp_path, monkeypatch, accelerator, case):
        """Test CiBaseImageConfig creation via resolve_ci_base_image_targets for legacy target."""
        monkeypatch.chdir(tmp_path)
        write_base_config(tmp_path, accelerator, case)

        ci_targets = resolve_ci_base_image_targets(accelerator)
        legacy_target = next((t for t in ci_targets if t.target_id == LEGACY_VLLM_BASE_TARGET_ID), None)
        assert legacy_target is not None

        ci_config = CiBaseImageConfig(
            base_target_id=legacy_target.target_id,
            image_name=legacy_target.image_name,
            dockerfile=legacy_target.dockerfile,
            run_validation=legacy_target.model_service_validation_supported,
            upstream_image_ref=legacy_target.upstream_image_ref,
        )

        assert ci_config.repository == case["expected_repository"]
        assert ci_config.public_repository == case["expected_public_repository"]
        assert ci_config.has_alias == (case["expected_canonical_repository"] != case["expected_public_repository"])
        assert ci_config.image_name == ImageName(
            canonical=case["expected_canonical_repository"], public=case["expected_public_repository"]
        )
        assert ci_config.dockerfile == case["expected_dockerfile"]
        assert ci_config.run_validation is case["expected_run_validation"]
        assert legacy_target.model_service_validation_supported is case["expected_model_service_validation_supported"]
        assert legacy_target.integration_validation_supported is case["expected_integration_validation_supported"]
        assert ci_config.upstream_image_ref == case["expected_upstream_image_ref"]

    def test_named_target_wins_over_colliding_specialized_target(self, tmp_path, monkeypatch, caplog):
        """A specialized image/ target sharing a named base/ target's id is skipped (no duplicates)."""
        monkeypatch.chdir(tmp_path)
        case = get_accelerator_case("instinct")
        write_base_config(tmp_path, "instinct", case)
        write_named_base_target_config(
            tmp_path,
            "instinct",
            "monai",
            registry_host="docker.io",
            base_registry_namespace="rocm",
            base_repository="vllm",
            base_tag="named",
        )
        # Specialized engine target with the same id ("monai").
        image_dir = tmp_path / "assets" / "instinct" / "engines" / "monai" / "image"
        image_dir.mkdir(parents=True)
        (image_dir / "Dockerfile").write_text("FROM rocm/pytorch:latest\n")

        with caplog.at_level("WARNING"):
            ci_targets = resolve_ci_base_image_targets("instinct")

        monai_targets = [t for t in ci_targets if t.target_id == "monai"]
        assert len(monai_targets) == 1
        # The named base/ target wins: it has a fixed upstream, not Layer 1 metadata.
        assert monai_targets[0].upstream_image_ref != ""
        assert monai_targets[0].layer1_repository == ""
        assert any("Skipping specialized base target 'monai'" in r.message for r in caplog.records)

    def test_specialized_target_run_validation_independent_of_named_targets(self, tmp_path, monkeypatch):
        """Specialized targets derive run_validation from the accelerator, not a leftover loop value."""
        monkeypatch.chdir(tmp_path)
        case = get_accelerator_case("instinct")
        write_base_config(tmp_path, "instinct", case)
        image_dir = tmp_path / "assets" / "instinct" / "engines" / "monai" / "image"
        image_dir.mkdir(parents=True)
        (image_dir / "Dockerfile").write_text("FROM rocm/pytorch:latest\n")

        ci_targets = resolve_ci_base_image_targets("instinct")
        specialized = next(t for t in ci_targets if t.target_id == "monai")
        # instinct enables validation by default.
        assert specialized.model_service_validation_supported is True

    def test_model_dump_json(self):
        """Test JSON serialization of CiBaseImageConfig."""
        ci_config = CiBaseImageConfig(
            base_target_id=LEGACY_VLLM_BASE_TARGET_ID,
            image_name=ImageName(canonical="aim-instinct-base", public="aim-base"),
            dockerfile="docker/Dockerfile.aim-instinct-base",
            run_validation=True,
            upstream_image_ref="docker.io/rocm/vllm:test",
        )

        json_output = ci_config.model_dump_json()
        parsed = json.loads(json_output)

        assert parsed["base_target_id"] == LEGACY_VLLM_BASE_TARGET_ID
        assert parsed["repository"] == "aim-instinct-base"
        assert parsed["public_repository"] == "aim-base"
        assert parsed["has_alias"] is True
        assert parsed["dockerfile"] == "docker/Dockerfile.aim-instinct-base"
        assert parsed["run_validation"] is True  # Boolean, not string
        assert parsed["upstream_image_ref"] == "docker.io/rocm/vllm:test"


class TestInstallBenchmarkClient:
    """The base config owns whether an image ships vLLM's benchmark client in its own virtualenv."""

    CARRIERS = (BaseImageConfigFile, BaseImageTargetConfig, CiBaseImageTarget, CiBaseImageConfig)

    def test_one_mixin_declares_the_opt_in_for_every_config(self):
        for carrier in self.CARRIERS:
            assert issubclass(carrier, BenchmarkClientMixin)
            field = carrier.model_fields["install_benchmark_client"]
            assert field.default is False
            assert not field.is_required()

    def test_the_build_config_carries_the_opt_in(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
        config_file = write_base_config(tmp_path, "instinct", get_accelerator_case("instinct"))
        config_file.write_text(config_file.read_text() + "install_benchmark_client: true\n")

        result = CliRunner().invoke(cli, ["resolve-build-config", "--accelerator-family", "instinct"])

        assert result.exit_code == 0, result.output
        assert json.loads(result.output)["install_benchmark_client"] is True


class TestInstallEvaluationDeps:
    """The base config owns whether an image ships the evaluation backend."""

    CARRIERS = (BaseImageConfigFile, BaseImageTargetConfig, CiBaseImageTarget, CiBaseImageConfig)

    def test_one_mixin_declares_the_flag_for_every_config(self):
        """A second declaration would let the four descriptions drift apart."""
        for carrier in self.CARRIERS:
            assert issubclass(carrier, EvaluationDepsMixin)
            assert "install_evaluation_deps" not in vars(carrier).get("__annotations__", {})

        descriptions = {c.model_fields["install_evaluation_deps"].description for c in self.CARRIERS}
        assert len(descriptions) == 1

    def test_every_config_still_defaults_the_flag_to_false(self):
        """Inheritance must not turn the opt-in into a required field."""
        for carrier in self.CARRIERS:
            field = carrier.model_fields["install_evaluation_deps"]
            assert field.default is False
            assert not field.is_required()

    def test_the_opt_in_nested_under_base_image_is_reported(self, tmp_path, monkeypatch, caplog):
        """The nested key installs nothing, so the warning names the correct place."""
        monkeypatch.chdir(tmp_path)
        config_file = write_base_config(tmp_path, "instinct", get_accelerator_case("instinct"))
        config_file.write_text(config_file.read_text() + "  install_evaluation_deps: true\n")

        with caplog.at_level(logging.WARNING):
            target = next(
                t for t in resolve_ci_base_image_targets("instinct") if t.target_id == LEGACY_VLLM_BASE_TARGET_ID
            )

        assert target.install_evaluation_deps is False
        assert "has no effect" in caplog.text
        assert "top level" in caplog.text

    def test_the_opt_in_at_the_top_level_says_nothing(self, tmp_path, monkeypatch, caplog):
        monkeypatch.chdir(tmp_path)
        write_base_config(tmp_path, "instinct", get_accelerator_case("instinct"), install_evaluation_deps="true")

        with caplog.at_level(logging.WARNING):
            resolve_ci_base_image_targets("instinct")

        assert "install_evaluation_deps" not in caplog.text

    def test_defaults_to_false_when_the_key_is_absent(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        write_base_config(tmp_path, "instinct", get_accelerator_case("instinct"))

        target = next(t for t in resolve_ci_base_image_targets("instinct") if t.target_id == LEGACY_VLLM_BASE_TARGET_ID)

        assert target.install_evaluation_deps is False

    def test_reaches_the_ci_target_when_opted_in(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        write_base_config(tmp_path, "instinct", get_accelerator_case("instinct"), install_evaluation_deps="true")

        target = next(t for t in resolve_ci_base_image_targets("instinct") if t.target_id == LEGACY_VLLM_BASE_TARGET_ID)

        assert target.install_evaluation_deps is True

    def test_a_named_target_opts_in_independently_of_the_legacy_one(self, tmp_path, monkeypatch):
        """Each base target decides for itself, so one opting in doesn't drag the others along."""
        monkeypatch.chdir(tmp_path)
        write_base_config(tmp_path, "instinct", get_accelerator_case("instinct"), install_evaluation_deps="true")
        write_named_base_target_config(
            tmp_path,
            "instinct",
            "bentoml",
            registry_host="docker.io",
            base_registry_namespace="rocm",
            base_repository="vllm",
            base_tag="named",
        )

        targets = {t.target_id: t for t in resolve_ci_base_image_targets("instinct")}

        assert targets[LEGACY_VLLM_BASE_TARGET_ID].install_evaluation_deps is True
        assert targets["bentoml"].install_evaluation_deps is False

    def test_normalization_carries_the_flag_onto_the_legacy_target(self):
        normalized = normalize_base_image_targets(
            {
                "base_image": {
                    "registry_host": "docker.io",
                    "base_registry_namespace": "vllm",
                    "base_repository": "vllm-openai-rocm",
                    "base_tag": "v0.25.1",
                },
                "install_evaluation_deps": True,
            }
        )

        assert normalized[LEGACY_VLLM_BASE_TARGET_ID].install_evaluation_deps is True

    def test_the_ci_config_serializes_the_flag_as_a_boolean(self):
        """The workflow reads it with `jq -r` and compares against "true"."""
        ci_config = CiBaseImageConfig(
            base_target_id=LEGACY_VLLM_BASE_TARGET_ID,
            image_name=ImageName(canonical="aim-instinct-base", public="aim-base"),
            dockerfile="docker/Dockerfile.aim-instinct-base",
            run_validation=True,
            upstream_image_ref="docker.io/vllm/vllm-openai-rocm:v0.25.1",
            install_evaluation_deps=True,
        )

        assert json.loads(ci_config.model_dump_json())["install_evaluation_deps"] is True


class TestPerTargetCiFlags:
    """Each base target declares its build options; CI derives its flags in one place."""

    @staticmethod
    def _targets(tmp_path, monkeypatch, **named):
        monkeypatch.chdir(tmp_path)
        write_base_config(tmp_path, "instinct", get_accelerator_case("instinct"))
        for target_id, (tag, extra) in named.items():
            write_named_base_target_config(
                tmp_path,
                "instinct",
                target_id,
                registry_host="docker.io",
                base_registry_namespace="lmsysorg",
                base_repository="sglang",
                base_tag=tag,
                extra=extra,
            )
        return {t.target_id: t for t in resolve_ci_base_image_targets("instinct")}

    def test_a_base_can_run_the_smoke_test_without_the_aiter_prebuild(self, tmp_path, monkeypatch):
        targets = self._targets(
            tmp_path, monkeypatch, **{"sglang-gfx942": ("v1-mi30x", "prebuilt_aiter_kernels: false\n")}
        )

        assert targets[LEGACY_VLLM_BASE_TARGET_ID].aiter_supported is True
        assert targets[LEGACY_VLLM_BASE_TARGET_ID].model_service_validation_supported is True
        assert targets["sglang-gfx942"].aiter_supported is False
        assert targets["sglang-gfx942"].model_service_validation_supported is True

    def test_an_excluded_base_skips_both(self, tmp_path, monkeypatch):
        targets = self._targets(tmp_path, monkeypatch, bentoml=("v1", ""))

        assert targets["bentoml"].aiter_supported is False
        assert targets["bentoml"].model_service_validation_supported is False

    def test_gpu_architectures_follow_the_upstream_tag(self, tmp_path, monkeypatch):
        targets = self._targets(
            tmp_path,
            monkeypatch,
            **{
                "sglang-gfx942": ("v1-rocm10-mi30x-20261028", ""),
                "sglang-gfx950": ("v1-rocm10-mi35x-20261028", ""),
            },
        )

        assert targets[LEGACY_VLLM_BASE_TARGET_ID].gfx_archs == []
        assert targets["sglang-gfx942"].gfx_archs == ["gfx942"]
        assert targets["sglang-gfx950"].gfx_archs == ["gfx950"]

    @pytest.mark.parametrize(
        "key",
        [
            field
            for mixin in (BenchmarkClientMixin, EvaluationDepsMixin, AiterPrebuildMixin)
            for field in mixin.model_fields
        ],
    )
    def test_a_build_option_nested_under_base_image_is_reported(self, tmp_path, monkeypatch, caplog, key):
        monkeypatch.chdir(tmp_path)
        config_file = write_base_config(tmp_path, "instinct", get_accelerator_case("instinct"))
        config_file.write_text(config_file.read_text() + f"  {key}: false\n")

        with caplog.at_level(logging.WARNING):
            resolve_ci_base_image_targets("instinct")

        assert f"'{key}' under 'base_image:' has no effect" in caplog.text


class TestProfilesMatchImageTag:
    def _base(self, tmp_path: Path, *accelerators: str) -> Path:
        base = tmp_path / "base" / "sglang-gfx942"
        general = base / "profiles" / "general"
        general.mkdir(parents=True)
        for accelerator in accelerators:
            profile = {"metadata": {"accelerator_model": accelerator}}
            (general / f"sglang-{accelerator.lower()}.yaml").write_text(yaml.safe_dump(profile))
        return base / "config.yaml"

    def test_profiles_of_the_tag_architecture_pass(self, tmp_path):
        config = self._base(tmp_path, "MI350X", "MI355X")
        assert _check_profiles_match_image_tag(config, "v1-mi35x") == []

    def test_a_profile_for_another_architecture_is_reported(self, tmp_path):
        config = self._base(tmp_path, "MI300X", "MI355X")
        assert _check_profiles_match_image_tag(config, "v1-mi30x") == [
            f"{config}: image tag 'v1-mi30x' is built for gfx942 only, but profiles target gfx950"
        ]

    @pytest.mark.parametrize("spelling", ["mi300x", "0x74a1"])
    def test_a_profile_is_checked_in_any_spelling_the_schema_accepts(self, tmp_path, spelling):
        config = self._base(tmp_path, "MI355X", spelling)
        assert _check_profiles_match_image_tag(config, "v1-mi35x") == [
            f"{config}: image tag 'v1-mi35x' is built for gfx950 only, but profiles target gfx942"
        ]

    @pytest.mark.parametrize("accelerator", ["V710", "MI999X"])
    def test_a_profile_without_a_known_architecture_is_reported(self, tmp_path, accelerator):
        config = self._base(tmp_path, "MI355X", accelerator)
        assert _check_profiles_match_image_tag(config, "v1-mi35x") == [
            f"{config}: image tag 'v1-mi35x' is built for gfx950 only, but sglang-{accelerator.lower()}.yaml "
            f"targets {accelerator!r}, which has no known GPU architecture"
        ]

    def test_a_tag_without_an_architecture_is_not_checked(self, tmp_path):
        config = self._base(tmp_path, "MI300X", "MI355X")
        assert _check_profiles_match_image_tag(config, "v0.28.0") == []

    _TEMPLATES = "templates:\n  deployment: docs/templates/DEPLOYMENT.md\n  readme: docs/templates/README.md\n"
    _GFX950_BASE_CONFIG = (
        "base_image:\n"
        "  registry_host: docker.io\n"
        "  base_registry_namespace: lmsysorg\n"
        "  base_repository: sglang-rocm\n"
        "  base_tag: v0.5.22-rocm10-mi35x-20261028\n" + _TEMPLATES
    )

    def _model_on_gfx950_base(self, tmp_path: Path, *accelerators: str) -> Path:
        """A model AIM built on the gfx950 SGLang base, with one profile per accelerator."""
        base = tmp_path / "instinct" / "base" / "sglang-gfx950"
        base.mkdir(parents=True)
        (base / "config.yaml").write_text(self._GFX950_BASE_CONFIG)
        model = tmp_path / "instinct" / "Org" / "Model"
        (model / "profiles").mkdir(parents=True)
        (model / "config.yaml").write_text(
            "base_image:\n"
            "  registry_host: docker.io\n"
            "  base_registry_namespace: silogenai\n"
            "  base_repository: aim-instinct-sglang-gfx950-base\n"
            '  base_tag: "2026.17.0-pr1789-rc3"\n' + self._TEMPLATES
        )
        for accelerator in accelerators:
            profile = {"metadata": {"accelerator_model": accelerator}}
            (model / "profiles" / f"sglang-{accelerator.lower()}-bf16-tp1-latency.yaml").write_text(
                yaml.safe_dump(profile)
            )
        return model / "config.yaml"

    def test_validate_fails_on_a_profile_for_another_architecture(self, runner, tmp_path):
        config = self._base(tmp_path, "MI300X")
        config.write_text(self._GFX950_BASE_CONFIG)

        result = runner.invoke(cli, ["validate", str(config)])

        assert result.exit_code == 1
        assert (
            f"ERROR: {config}: image tag 'v0.5.22-rocm10-mi35x-20261028' is built for gfx950 only, "
            "but profiles target gfx942"
        ) in result.output

    def test_validate_fails_on_a_model_profile_for_another_architecture_than_its_base(self, runner, tmp_path):
        config = self._model_on_gfx950_base(tmp_path, "MI355X", "MI300X")

        result = runner.invoke(cli, ["validate", str(config)])

        assert result.exit_code == 1
        assert (
            f"ERROR: {config} (base image aim-instinct-sglang-gfx950-base): image tag "
            "'v0.5.22-rocm10-mi35x-20261028' is built for gfx950 only, but profiles target gfx942"
        ) in result.output

    def test_validate_passes_a_model_whose_profiles_match_its_base(self, runner, tmp_path):
        config = self._model_on_gfx950_base(tmp_path, "MI350X", "MI355X")

        result = runner.invoke(cli, ["validate", str(config)])

        assert result.exit_code == 0, result.output


class TestBaseImageTargetNormalization:
    def test_normalize_legacy_base_image_to_legacy_vllm_target(self):
        normalized = normalize_base_image_targets(
            {
                "base_image": {
                    "registry_host": "docker.io",
                    "base_registry_namespace": "vllm",
                    "base_repository": "vllm-openai-rocm",
                    "base_tag": "v0.16.0",
                },
                "templates": {
                    "readme": "docs/templates/README.md",
                    "deployment": "docs/templates/DEPLOYMENT.md",
                },
            }
        )

        assert list(normalized.keys()) == [LEGACY_VLLM_BASE_TARGET_ID]
        assert normalized[LEGACY_VLLM_BASE_TARGET_ID] == BaseImageTargetConfig(
            target_id=LEGACY_VLLM_BASE_TARGET_ID,
            registry_host="docker.io",
            base_registry_namespace="vllm",
            base_repository="vllm-openai-rocm",
            base_tag="v0.16.0",
        )

    def test_normalize_empty_config_returns_empty_mapping(self):
        normalized = normalize_base_image_targets({})
        assert normalized == {}

    def test_normalize_rejects_inline_base_images_mapping(self):
        with pytest.raises(ValueError, match="inline 'base_images' mapping is not supported"):
            normalize_base_image_targets(
                {
                    "base_images": {
                        "bentoml": {
                            "registry_host": "docker.io",
                            "base_registry_namespace": "rocm",
                            "base_repository": "pytorch",
                            "base_tag": "rocm7.0",
                        }
                    }
                }
            )

    def test_normalize_rejects_base_image_plus_inline_base_images(self):
        with pytest.raises(ValueError, match="inline 'base_images' mapping is not supported"):
            normalize_base_image_targets(
                {
                    "base_image": {
                        "registry_host": "docker.io",
                        "base_registry_namespace": "vllm",
                        "base_repository": "vllm-openai-rocm",
                        "base_tag": "v0.16.0",
                    },
                    "base_images": {
                        "bentoml": {
                            "registry_host": "docker.io",
                            "base_registry_namespace": "rocm",
                            "base_repository": "pytorch",
                            "base_tag": "rocm7.0",
                        }
                    },
                }
            )

    def test_normalize_requires_base_image_required_fields(self):
        with pytest.raises(ValidationError, match="base_tag"):
            normalize_base_image_targets(
                {
                    "base_image": {
                        "registry_host": "docker.io",
                        "base_registry_namespace": "vllm",
                        "base_repository": "vllm-openai-rocm",
                    }
                }
            )

    def test_normalize_allows_extra_top_level_fields(self):
        normalized = normalize_base_image_targets(
            {
                "metadata": {"owner": "team-ai"},
                "base_image": {
                    "registry_host": "docker.io",
                    "base_registry_namespace": "vllm",
                    "base_repository": "vllm-openai-rocm",
                    "base_tag": "v0.16.0",
                },
                "templates": {
                    "readme": "docs/templates/README.md",
                    "deployment": "docs/templates/DEPLOYMENT.md",
                },
            }
        )

        assert list(normalized.keys()) == [LEGACY_VLLM_BASE_TARGET_ID]
        assert normalized[LEGACY_VLLM_BASE_TARGET_ID].base_repository == "vllm-openai-rocm"


class TestCiBaseImageTarget:
    def test_model_dump_json(self):
        target = CiBaseImageTarget(
            target_id=LEGACY_VLLM_BASE_TARGET_ID,
            image_name=ImageName(canonical="aim-instinct-base", public="aim-base"),
            dockerfile="docker/Dockerfile.aim-instinct-base",
            upstream_image_ref="docker.io/rocm/vllm:test",
        )

        parsed = json.loads(target.model_dump_json())

        assert parsed["target_id"] == LEGACY_VLLM_BASE_TARGET_ID
        assert parsed["repository"] == "aim-instinct-base"
        assert parsed["public_repository"] == "aim-base"
        assert parsed["has_alias"] is True


class TestResolveBuildConfigCommand:
    @pytest.mark.parametrize(("accelerator", "case"), ACCELERATOR_CASES, ids=["instinct", "epyc", "radeon", "cpu"])
    def test_resolve_build_config(self, runner, tmp_path, monkeypatch, accelerator, case):
        """Test resolve-build-config command for supported accelerators."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
        write_base_config(tmp_path, accelerator, case)

        result = runner.invoke(cli, ["resolve-build-config", "--accelerator-family", accelerator])

        assert result.exit_code == 0
        output = json.loads(result.output.strip())
        assert output["base_target_id"] == LEGACY_VLLM_BASE_TARGET_ID
        assert output["repository"] == case["expected_repository"]
        assert output["dockerfile"] == case["expected_dockerfile"]
        assert output["run_validation"] is case["expected_run_validation"]
        assert output["upstream_image_ref"] == case["expected_upstream_image_ref"]

    @pytest.mark.parametrize(("accelerator", "case"), ACCELERATOR_CASES, ids=["instinct", "epyc", "radeon", "cpu"])
    def test_resolve_build_config_with_github_output(self, runner, tmp_path, monkeypatch, accelerator, case):
        """Test resolve-build-config writes to GITHUB_OUTPUT when set."""
        monkeypatch.chdir(tmp_path)
        write_base_config(tmp_path, accelerator, case)

        github_output_file = tmp_path / "github_output"
        github_output_file.touch()

        with patch.dict(os.environ, {"GITHUB_OUTPUT": str(github_output_file)}):
            result = runner.invoke(cli, ["resolve-build-config", "--accelerator-family", accelerator])

            assert result.exit_code == 0

            # Verify GITHUB_OUTPUT file content
            content = github_output_file.read_text()
            assert content.startswith("config=")
            json_part = content.replace("config=", "").strip()
            parsed = json.loads(json_part)
            assert parsed["base_target_id"] == LEGACY_VLLM_BASE_TARGET_ID
            assert parsed["repository"] == case["expected_repository"]
            assert parsed["dockerfile"] == case["expected_dockerfile"]
            assert parsed["run_validation"] is case["expected_run_validation"]
            assert parsed["upstream_image_ref"] == case["expected_upstream_image_ref"]

    def test_resolve_build_config_missing_accelerator_family(self, runner):
        """Test resolve-build-config fails without accelerator type."""
        result = runner.invoke(cli, ["resolve-build-config"])
        assert result.exit_code != 0
        assert "Missing option" in result.output or "required" in result.output.lower()

    def test_resolve_build_config_invalid_accelerator_family(self, runner):
        """Test resolve-build-config rejects unsupported accelerator values at CLI parsing."""
        result = runner.invoke(cli, ["resolve-build-config", "--accelerator-family", "invalid"])
        assert result.exit_code != 0
        assert "Invalid value for '--accelerator-family'" in result.output

    def test_resolve_build_config_uses_legacy_target_when_named_targets_exist(self, runner, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
        case = get_accelerator_case("instinct")
        write_base_config(tmp_path, "instinct", case)
        write_named_base_target_config(
            tmp_path,
            "instinct",
            "bentoml",
            registry_host="docker.io",
            base_registry_namespace="rocm",
            base_repository="pytorch",
            base_tag="rocm7.0_ubuntu24.04_py3.12_pytorch_release_2.8.0",
        )

        result = runner.invoke(cli, ["resolve-build-config", "--accelerator-family", "instinct"])

        assert result.exit_code == 0
        output = json.loads(result.output.strip())
        assert output["base_target_id"] == LEGACY_VLLM_BASE_TARGET_ID
        assert output["upstream_image_ref"] == case["expected_upstream_image_ref"]

    def test_resolve_build_config_with_explicit_target_id(self, runner, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
        case = get_accelerator_case("instinct")
        write_base_config(tmp_path, "instinct", case)
        write_named_base_target_config(
            tmp_path,
            "instinct",
            "bentoml",
            registry_host="docker.io",
            base_registry_namespace="rocm",
            base_repository="pytorch",
            base_tag="rocm7.0_ubuntu24.04_py3.12_pytorch_release_2.8.0",
        )

        result = runner.invoke(
            cli, ["resolve-build-config", "--accelerator-family", "instinct", "--base-target-id", "bentoml"]
        )

        assert result.exit_code == 0
        output = json.loads(result.output.strip())
        assert output["base_target_id"] == "bentoml"
        assert output["upstream_image_ref"] == "docker.io/rocm/pytorch:rocm7.0_ubuntu24.04_py3.12_pytorch_release_2.8.0"

    def test_resolve_build_config_with_unknown_target_id(self, runner, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
        case = get_accelerator_case("instinct")
        write_base_config(tmp_path, "instinct", case)

        result = runner.invoke(
            cli, ["resolve-build-config", "--accelerator-family", "instinct", "--base-target-id", "nonexistent"]
        )

        assert result.exit_code != 0
        assert "nonexistent" in result.output
        assert LEGACY_VLLM_BASE_TARGET_ID in result.output

    def test_resolve_build_config_engine_specialized_target(self, runner, tmp_path, monkeypatch):
        """A specialized engine target resolves with Layer 1 metadata and an empty upstream."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
        case = get_accelerator_case("instinct")
        write_base_config(tmp_path, "instinct", case)
        image_dir = tmp_path / "assets" / "instinct" / "engines" / "monai" / "image"
        image_dir.mkdir(parents=True)
        (image_dir / "Dockerfile").write_text("FROM rocm/pytorch:latest\n")

        result = runner.invoke(
            cli, ["resolve-build-config", "--accelerator-family", "instinct", "--base-target-id", "monai"]
        )

        assert result.exit_code == 0, result.output
        output = json.loads(result.output.strip())
        assert output["base_target_id"] == "monai"
        assert output["repository"] == "aim-instinct-monai-base"
        assert output["layer1_repository"] == "aim-instinct-specialized-monai"
        # Paths are repo-relative (matching the dockerfile convention), not absolute.
        assert output["layer1_context_path"] == "assets/instinct/engines/monai/image"
        assert output["layer1_dockerfile"] == "assets/instinct/engines/monai/image/Dockerfile"
        assert output["upstream_image_ref"] == ""

    def test_resolve_build_config_legacy_target_is_not_specialized(self, runner, tmp_path, monkeypatch):
        """The standard legacy target has empty Layer 1 fields (not specialized)."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
        case = get_accelerator_case("instinct")
        write_base_config(tmp_path, "instinct", case)

        result = runner.invoke(cli, ["resolve-build-config", "--accelerator-family", "instinct"])

        assert result.exit_code == 0, result.output
        output = json.loads(result.output.strip())
        assert output["layer1_repository"] == ""
        assert output["layer1_context_path"] == ""
        assert output["layer1_dockerfile"] == ""

    def test_resolve_build_config_fails_without_legacy_target(self, runner, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
        write_named_base_target_config(
            tmp_path,
            "instinct",
            "bentoml",
            registry_host="docker.io",
            base_registry_namespace="rocm",
            base_repository="pytorch",
            base_tag="rocm7.0_ubuntu24.04_py3.12_pytorch_release_2.8.0",
        )

        result = runner.invoke(cli, ["resolve-build-config", "--accelerator-family", "instinct"])

        assert result.exit_code != 0
        assert LEGACY_VLLM_BASE_TARGET_ID in result.output


class TestResolveBuildTargetsCommand:
    def test_resolve_build_targets_legacy_only(self, runner, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
        case = get_accelerator_case("instinct")
        write_base_config(tmp_path, "instinct", case)

        result = runner.invoke(cli, ["resolve-build-targets", "--accelerator-family", "instinct"])

        assert result.exit_code == 0
        targets = json.loads(result.output.strip())
        assert len(targets) == 1
        assert targets[0]["target_id"] == LEGACY_VLLM_BASE_TARGET_ID
        assert targets[0]["upstream_image_ref"] == case["expected_upstream_image_ref"]

    def test_resolve_build_targets_discovers_named_target_folder(self, runner, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
        case = get_accelerator_case("instinct")
        write_base_config(tmp_path, "instinct", case)
        write_named_base_target_config(
            tmp_path,
            "instinct",
            "bentoml",
            registry_host="docker.io",
            base_registry_namespace="rocm",
            base_repository="pytorch",
            base_tag="rocm7.0_ubuntu24.04_py3.12_pytorch_release_2.8.0",
        )

        result = runner.invoke(cli, ["resolve-build-targets", "--accelerator-family", "instinct"])

        assert result.exit_code == 0
        targets = json.loads(result.output.strip())
        assert [target["target_id"] for target in targets] == [LEGACY_VLLM_BASE_TARGET_ID, "bentoml"]

        bentoml_target = targets[1]

        assert bentoml_target["upstream_image_ref"] == (
            "docker.io/rocm/pytorch:rocm7.0_ubuntu24.04_py3.12_pytorch_release_2.8.0"
        )

    def test_resolve_build_targets_with_github_output(self, runner, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        case = get_accelerator_case("instinct")
        write_base_config(tmp_path, "instinct", case)

        github_output_file = tmp_path / "github_output"
        github_output_file.touch()

        with patch.dict(os.environ, {"GITHUB_OUTPUT": str(github_output_file)}):
            result = runner.invoke(cli, ["resolve-build-targets", "--accelerator-family", "instinct"])

            assert result.exit_code == 0

            content = github_output_file.read_text()
            assert content.startswith("targets=")
            json_part = content.replace("targets=", "").strip()
            targets = json.loads(json_part)
            assert len(targets) == 1
            assert targets[0]["target_id"] == LEGACY_VLLM_BASE_TARGET_ID

    def test_legacy_target_gets_legacy_vllm_image_name(self, runner, tmp_path, monkeypatch):
        """legacy_vllm target uses the backward-compatible per-accelerator name (no target discriminator)."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
        case = get_accelerator_case("instinct")
        write_base_config(tmp_path, "instinct", case)

        result = runner.invoke(cli, ["resolve-build-targets", "--accelerator-family", "instinct"])

        assert result.exit_code == 0
        targets = json.loads(result.output.strip())
        legacy = targets[0]
        assert legacy["target_id"] == LEGACY_VLLM_BASE_TARGET_ID
        assert legacy["repository"] == "aim-instinct-base"
        assert legacy["public_repository"] == "aim-base"
        assert legacy["has_alias"] is True

    def test_named_target_gets_discriminated_image_name(self, runner, tmp_path, monkeypatch):
        """Named targets include target_id in repository name with no public alias."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
        case = get_accelerator_case("instinct")
        write_base_config(tmp_path, "instinct", case)
        write_named_base_target_config(
            tmp_path,
            "instinct",
            "bentoml",
            registry_host="docker.io",
            base_registry_namespace="rocm",
            base_repository="pytorch",
            base_tag="rocm7.0_ubuntu24.04_py3.12_pytorch_release_2.8.0",
        )

        result = runner.invoke(cli, ["resolve-build-targets", "--accelerator-family", "instinct"])

        assert result.exit_code == 0
        targets = json.loads(result.output.strip())
        bentoml = next(t for t in targets if t["target_id"] == "bentoml")
        assert bentoml["repository"] == "aim-instinct-bentoml-base"
        assert bentoml["public_repository"] == "aim-instinct-bentoml-base"
        assert bentoml["has_alias"] is False

    def test_each_target_gets_independent_image_name(self, runner, tmp_path, monkeypatch):
        """Different targets in the same accelerator family get different repository names."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
        case = get_accelerator_case("instinct")
        write_base_config(tmp_path, "instinct", case)
        write_named_base_target_config(
            tmp_path,
            "instinct",
            "sglang",
            registry_host="docker.io",
            base_registry_namespace="rocm",
            base_repository="pytorch",
            base_tag="rocm7.0_ubuntu24.04_py3.12_pytorch_release_2.8.0",
        )

        result = runner.invoke(cli, ["resolve-build-targets", "--accelerator-family", "instinct"])

        assert result.exit_code == 0
        targets = json.loads(result.output.strip())
        repos = {t["target_id"]: t["repository"] for t in targets}
        assert repos[LEGACY_VLLM_BASE_TARGET_ID] == "aim-instinct-base"
        assert repos["sglang"] == "aim-instinct-sglang-base"


# ---------------------------------------------------------------------------
# Tests for BaseImageConfig field validators
# ---------------------------------------------------------------------------


class TestBaseImageConfigRegistryValidator:
    """Validate the registry_host field_validator on BaseImageConfig."""

    @pytest.mark.parametrize("host", sorted(BaseImageConfig.ALLOWED_REGISTRY_HOSTS))
    def test_allowed_registries_accepted(self, host):
        config = BaseImageConfig(
            registry_host=host,
            base_registry_namespace="ns",
            base_repository="repo",
            base_tag="some-upstream-tag",
        )
        assert config.registry_host == host

    @pytest.mark.parametrize("host", ["evil.io", "", "quay.io", "localhost:5000", "ghcr.io"])
    def test_disallowed_registries_rejected(self, host):
        with pytest.raises(Exception, match="Invalid registry host"):
            BaseImageConfig(
                registry_host=host,
                base_registry_namespace="ns",
                base_repository="repo",
                base_tag="some-tag",
            )


class TestBaseImageConfigRepositoryValidator:
    """Validate the base_repository field_validator on BaseImageConfig."""

    def test_aliased_canonical_repository_rejected(self):
        """The private canonical name is rejected in favour of its public alias."""
        with pytest.raises(Exception, match="Use the public name 'aim-base'"):
            BaseImageConfig(
                registry_host="docker.io",
                base_registry_namespace="amdenterpriseai",
                base_repository="aim-instinct-base",
                base_tag="0.13",
            )

    @pytest.mark.parametrize("base_repository", ["aim-base", "aim-epyc-base", "aim-radeon-base", "aim-cpu-base"])
    def test_public_base_names_accepted(self, base_repository):
        config = BaseImageConfig(
            registry_host="docker.io",
            base_registry_namespace="amdenterpriseai",
            base_repository=base_repository,
            base_tag="0.13",
        )
        assert config.base_repository == base_repository

    @pytest.mark.parametrize(
        "base_repository",
        [
            "aim-instinct-mit-boltz2-base",
            "aim-instinct-monai-swinunetr-base",
            "aim-instinct-monai-wholebrainseg-large-unest-segmentation-base",
            "aim-instinct-openfold-openfold3-base",
        ],
    )
    def test_specialized_instinct_base_names_accepted(self, base_repository):
        """Specialized bases have no public alias, so the 'aim-instinct-' prefix is legitimate.

        Guards against rejecting on a substring/prefix match instead of the alias rule.
        """
        config = BaseImageConfig(
            registry_host="docker.io",
            base_registry_namespace="amdenterpriseai",
            base_repository=base_repository,
            base_tag="0.13.0",
        )
        assert config.base_repository == base_repository

    @pytest.mark.parametrize("base_repository", ["vllm-openai-rocm", "pytorch", "python"])
    def test_upstream_repositories_accepted(self, base_repository):
        """Upstream images are not AIM-named and are not subject to the alias rule."""
        config = BaseImageConfig(
            registry_host="docker.io",
            base_registry_namespace="vllm",
            base_repository=base_repository,
            base_tag="v0.25.1",
        )
        assert config.base_repository == base_repository


class TestBaseImageConfigTagValidator:
    """Validate the base_tag field_validator on BaseImageConfig."""

    @pytest.mark.parametrize("base_repository", ["aim-base", "aim-radeon-base", "aim-epyc-base", "aim-cpu-base"])
    def test_aim_repo_valid_base_version(self, base_repository):
        """When base_repository starts with 'aim', base_tag must be a valid AIM base version."""
        config = BaseImageConfig(
            registry_host="docker.io",
            base_registry_namespace="amdenterpriseai",
            base_repository=base_repository,
            base_tag="0.11",
        )
        assert config.base_tag == "0.11"

    @pytest.mark.parametrize(
        "tag",
        # Two-part legacy tags plus three-part tags emitted since PR #1188.
        ["0.11-rc1", "0.11-preview", "1.0", "0.11.0", "0.11.0-rc1", "0.11.0-preview"],
    )
    @pytest.mark.parametrize("base_repository", ["aim-base", "aim-radeon-base", "aim-epyc-base", "aim-cpu-base"])
    def test_aim_repo_valid_base_version_with_suffix(self, tag, base_repository):
        config = BaseImageConfig(
            registry_host="docker.io",
            base_registry_namespace="amdenterpriseai",
            base_repository=base_repository,
            base_tag=tag,
        )
        assert config.base_tag == tag

    @pytest.mark.parametrize("tag", ["BROKEN", "0.11.0.1", "0.11-rc0", "0.11.0-rc0", "abc"])
    @pytest.mark.parametrize("base_repository", ["aim-base", "aim-radeon-base", "aim-epyc-base", "aim-cpu-base"])
    def test_aim_repo_invalid_base_version_rejected(self, tag, base_repository):
        with pytest.raises(Exception, match="Invalid version format"):
            BaseImageConfig(
                registry_host="docker.io",
                base_registry_namespace="amdenterpriseai",
                base_repository=base_repository,
                base_tag=tag,
            )

    def test_non_aim_repo_allows_freeform_tag(self):
        """Upstream repos (e.g. docker.io/rocm/vllm) can have arbitrary tags."""
        config = BaseImageConfig(
            registry_host="docker.io",
            base_registry_namespace="rocm",
            base_repository="vllm",
            base_tag="rocm7.0.0_vllm_0.11.2_20251210",
        )
        assert config.base_tag == "rocm7.0.0_vllm_0.11.2_20251210"


class TestValidateConfigCommand:
    """Tests for the 'validate' CLI command."""

    _TEMPLATES_BLOCK = (
        "templates:\n" "  deployment: docs/templates/DEPLOYMENT.md\n" "  readme: docs/templates/README.md\n"
    )

    def test_valid_config_file(self, runner, tmp_path):
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            "base_image:\n"
            "  registry_host: docker.io\n"
            "  base_registry_namespace: amdenterpriseai\n"
            "  base_repository: aim-base\n"
            '  base_tag: "0.11"\n' + self._TEMPLATES_BLOCK
        )
        result = runner.invoke(cli, ["validate", str(config_file)])
        assert result.exit_code == 0

    def test_invalid_registry_reports_error(self, runner, tmp_path):
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            "base_image:\n"
            "  registry_host: evil.io\n"
            "  base_registry_namespace: ns\n"
            "  base_repository: aim-base\n"
            '  base_tag: "0.11"\n' + self._TEMPLATES_BLOCK
        )
        result = runner.invoke(cli, ["validate", str(config_file)])
        assert result.exit_code != 0

    def test_aliased_canonical_repository_reports_error(self, runner, tmp_path):
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            "base_image:\n"
            "  registry_host: docker.io\n"
            "  base_registry_namespace: amdenterpriseai\n"
            "  base_repository: aim-instinct-base\n"
            '  base_tag: "0.13"\n'
        )
        result = runner.invoke(cli, ["validate", str(config_file)])
        assert result.exit_code != 0

    def test_invalid_tag_reports_error(self, runner, tmp_path):
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            "base_image:\n"
            "  registry_host: docker.io\n"
            "  base_registry_namespace: amdenterpriseai\n"
            "  base_repository: aim-base\n"
            "  base_tag: BROKEN\n" + self._TEMPLATES_BLOCK
        )
        result = runner.invoke(cli, ["validate", str(config_file)])
        assert result.exit_code != 0

    def test_missing_templates_reports_error(self, runner, tmp_path):
        """A leaf without a templates: block fails validation (no fallback)."""
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            "base_image:\n"
            "  registry_host: docker.io\n"
            "  base_registry_namespace: amdenterpriseai\n"
            "  base_repository: aim-base\n"
            '  base_tag: "0.11"\n'
        )
        result = runner.invoke(cli, ["validate", str(config_file)])
        assert result.exit_code != 0
        assert "templates" in result.output

    def test_unreferenced_local_template_reports_error(self, runner, tmp_path, monkeypatch):
        """A leaf shipping a local template it does not point at fails validation.

        The templates: block correctly references its two local documents, so the
        failure is driven purely by the unreferenced third file rather than by any
        path-base mismatch — this keeps the test discriminating against the rule
        under test, not against a broken path comparison.
        """
        # tmp_path stands in for the repo root the declared paths are relative to.
        monkeypatch.setattr("aim_utils.config_utils._REPO_ROOT", tmp_path)
        monkeypatch.chdir(tmp_path)
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            "base_image:\n"
            "  registry_host: docker.io\n"
            "  base_registry_namespace: amdenterpriseai\n"
            "  base_repository: aim-base\n"
            '  base_tag: "0.11"\n'
            "templates:\n"
            "  deployment: templates/DEPLOYMENT.md\n"
            "  readme: templates/README.md\n"
        )
        local_templates = tmp_path / "templates"
        local_templates.mkdir()
        (local_templates / "README.md").write_text("# local readme\n")
        (local_templates / "DEPLOYMENT.md").write_text("# local deployment\n")
        (local_templates / "EXTRA.md").write_text("# stray unreferenced template\n")

        result = runner.invoke(cli, ["validate", "config.yaml"])
        assert result.exit_code != 0
        assert "not referenced" in result.output
        assert "EXTRA.md" in result.output

    def test_referenced_local_template_passes(self, runner, tmp_path, monkeypatch):
        """A leaf that points at its own local template validates cleanly."""
        monkeypatch.setattr("aim_utils.config_utils._REPO_ROOT", tmp_path)
        monkeypatch.chdir(tmp_path)
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            "base_image:\n"
            "  registry_host: docker.io\n"
            "  base_registry_namespace: amdenterpriseai\n"
            "  base_repository: aim-base\n"
            '  base_tag: "0.11"\n'
            "templates:\n"
            "  deployment: templates/DEPLOYMENT.md\n"
            "  readme: templates/README.md\n"
        )
        local_templates = tmp_path / "templates"
        local_templates.mkdir()
        (local_templates / "README.md").write_text("# local readme\n")
        (local_templates / "DEPLOYMENT.md").write_text("# local deployment\n")

        result = runner.invoke(cli, ["validate", "config.yaml"])
        assert result.exit_code == 0

    def test_referenced_local_template_absolute_config_path_passes(self, runner, tmp_path, monkeypatch):
        """Absolute config path + correctly-referenced local templates validates cleanly.

        Guards two path-base bugs at once: the declared (repo-root-relative) paths and
        the on-disk files must resolve to the same absolute path (1) whether the config
        path handed to the CLI is relative or absolute, and (2) regardless of the process
        working directory. The validator is invoked from an unrelated directory here — the
        old ``Path.cwd()``-anchored comparison raised spurious "not referenced" errors in
        exactly this case.
        """
        # tmp_path is the "repo root"; run from an unrelated cwd to prove independence.
        monkeypatch.setattr("aim_utils.config_utils._REPO_ROOT", tmp_path)
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            "base_image:\n"
            "  registry_host: docker.io\n"
            "  base_registry_namespace: amdenterpriseai\n"
            "  base_repository: aim-base\n"
            '  base_tag: "0.11"\n'
            "templates:\n"
            "  deployment: templates/DEPLOYMENT.md\n"
            "  readme: templates/README.md\n"
        )
        local_templates = tmp_path / "templates"
        local_templates.mkdir()
        (local_templates / "README.md").write_text("# local readme\n")
        (local_templates / "DEPLOYMENT.md").write_text("# local deployment\n")

        result = runner.invoke(cli, ["validate", str(config_file)])
        assert result.exit_code == 0

    def test_local_template_partials_and_assets_allowed(self, runner, tmp_path, monkeypatch):
        """Underscore-prefixed Jinja partials (by filename OR parent directory) and
        non-document assets (images) in a leaf templates/ dir are exempt from the
        must-be-referenced rule.
        """
        monkeypatch.setattr("aim_utils.config_utils._REPO_ROOT", tmp_path)
        monkeypatch.chdir(tmp_path)
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            "base_image:\n"
            "  registry_host: docker.io\n"
            "  base_registry_namespace: amdenterpriseai\n"
            "  base_repository: aim-base\n"
            '  base_tag: "0.11"\n'
            "templates:\n"
            "  deployment: templates/DEPLOYMENT.md\n"
            "  readme: templates/README.md\n"
        )
        local_templates = tmp_path / "templates"
        local_templates.mkdir()
        (local_templates / "README.md").write_text("# local readme\n")
        (local_templates / "DEPLOYMENT.md").write_text("# local deployment\n")
        (local_templates / "_macros.md.j2").write_text("{% macro x() %}{% endmacro %}\n")
        (local_templates / "_shared.md").write_text("shared include\n")
        (local_templates / "diagram.png").write_bytes(b"\x89PNG\r\n")
        # A document nested under a ``_``-prefixed directory is a grouped include
        # and must be exempt even though its own filename is not ``_``-prefixed.
        partials_dir = local_templates / "_partials"
        partials_dir.mkdir()
        (partials_dir / "intro.md").write_text("# grouped include\n")

        result = runner.invoke(cli, ["validate", "config.yaml"])
        assert result.exit_code == 0

    def test_unreferenced_document_still_reported(self, runner, tmp_path, monkeypatch):
        """A stray, non-partial document (e.g. EXTRA.md) is still rejected."""
        monkeypatch.setattr("aim_utils.config_utils._REPO_ROOT", tmp_path)
        monkeypatch.chdir(tmp_path)
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            "base_image:\n"
            "  registry_host: docker.io\n"
            "  base_registry_namespace: amdenterpriseai\n"
            "  base_repository: aim-base\n"
            '  base_tag: "0.11"\n'
            "templates:\n"
            "  deployment: templates/DEPLOYMENT.md\n"
            "  readme: templates/README.md\n"
        )
        local_templates = tmp_path / "templates"
        local_templates.mkdir()
        (local_templates / "README.md").write_text("# local readme\n")
        (local_templates / "DEPLOYMENT.md").write_text("# local deployment\n")
        (local_templates / "EXTRA.md").write_text("# stray doc, not referenced\n")

        result = runner.invoke(cli, ["validate", "config.yaml"])
        assert result.exit_code != 0
        assert "not referenced" in result.output
        assert "EXTRA.md" in result.output

    @pytest.mark.parametrize("extra_template", [None, "EXTRA.md", "api.md", "API.markdown", "nested/API.md"])
    def test_named_api_include(self, runner, tmp_path, monkeypatch, extra_template):
        """Only allowlisted names such as templates/API.md are named includes, not declared output pages."""
        monkeypatch.setattr("aim_utils.config_utils._REPO_ROOT", tmp_path)
        elsewhere = tmp_path / "elsewhere"
        elsewhere.mkdir()
        monkeypatch.chdir(elsewhere)
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            "base_image:\n"
            "  registry_host: docker.io\n"
            "  base_registry_namespace: amdenterpriseai\n"
            "  base_repository: aim-base\n"
            '  base_tag: "0.11"\n'
            "templates:\n"
            "  deployment: docs/templates/DEPLOYMENT.bentoml.md\n"
            "  readme: docs/templates/README.md\n"
        )
        local_templates = tmp_path / "templates"
        local_templates.mkdir()
        (local_templates / "API.md").write_text("### 4.2 Model API\n")
        if extra_template:
            extra_path = local_templates / extra_template
            extra_path.parent.mkdir(parents=True, exist_ok=True)
            extra_path.write_text("# Undeclared page\n")

        result = runner.invoke(cli, ["validate", str(config_file)])

        if extra_template:
            assert result.exit_code != 0
            assert "not referenced" in result.output
            assert str(extra_path) in result.output
        else:
            assert result.exit_code == 0, result.output
        assert f"local template '{local_templates / 'API.md'}'" not in result.output

    @pytest.mark.parametrize(
        "asset_path",
        [
            "assets/instinct/openfold/openfold3",
            "assets/instinct/monai/swinunetr",
            "assets/instinct/monai/wholeBrainSeg_Large_UNEST_segmentation",
            "assets/instinct/Wan-AI/Wan2.2-T2V-A14B-Diffusers",
        ],
    )
    def test_shipped_model_api_include_passes(self, runner, asset_path):
        config_file = Path(__file__).resolve().parents[2] / asset_path / "config.yaml"

        result = runner.invoke(cli, ["validate", str(config_file)])

        assert result.exit_code == 0, result.output

    def test_docs_standalone_false_passes(self, runner, tmp_path):
        """A leaf may declare docs.standalone: false (non-runnable base)."""
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            "base_image:\n"
            "  registry_host: docker.io\n"
            "  base_registry_namespace: amdenterpriseai\n"
            "  base_repository: aim-base\n"
            '  base_tag: "0.11"\n' + self._TEMPLATES_BLOCK + "docs:\n  standalone: false\n"
        )
        result = runner.invoke(cli, ["validate", str(config_file)])
        assert result.exit_code == 0

    def test_docs_unknown_key_reports_error(self, runner, tmp_path):
        """An unknown key under docs: fails validation (extra=forbid)."""
        config_file = tmp_path / "config.yaml"
        config_file.write_text(
            "base_image:\n"
            "  registry_host: docker.io\n"
            "  base_registry_namespace: amdenterpriseai\n"
            "  base_repository: aim-base\n"
            '  base_tag: "0.11"\n' + self._TEMPLATES_BLOCK + "docs:\n  standalon: false\n"
        )
        result = runner.invoke(cli, ["validate", str(config_file)])
        assert result.exit_code != 0


_UPSTREAM_PYTORCH = """base_image:
  registry_host: docker.io
  base_registry_namespace: rocm
  base_repository: pytorch
  base_tag: rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.7.1
"""


def _write_engine_leaf(root: Path, engine_id: str = "aifs", *, dockerfile_key: bool = True, dockerfile: bool = True):
    leaf = root / "assets" / "instinct" / "engine" / engine_id
    leaf.mkdir(parents=True)
    config = _UPSTREAM_PYTORCH
    if dockerfile_key:
        config += f"dockerfile: assets/instinct/engine/{engine_id}/Dockerfile\n"
    (leaf / "config.yaml").write_text(config)
    if dockerfile:
        (leaf / "Dockerfile").write_text("ARG BASE_IMAGE\nFROM ${BASE_IMAGE}\n")


class TestResolveCiEngineConfig:
    def test_builds_from_declared_dockerfile_with_its_directory_as_context(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        _write_engine_leaf(tmp_path)

        config = resolve_ci_engine_config("instinct", "aifs")

        assert config.repository == "aim-instinct-engine-aifs"
        assert config.dockerfile == "assets/instinct/engine/aifs/Dockerfile"
        assert config.context_path == "assets/instinct/engine/aifs"
        assert config.base_image_ref == "docker.io/rocm/pytorch:rocm7.2.4_ubuntu24.04_py3.12_pytorch_release_2.7.1"

    def test_dockerfile_under_image_dir_sets_the_context_to_image_dir(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        leaf = tmp_path / "assets" / "instinct" / "engine" / "monai-bentoml"
        (leaf / "image").mkdir(parents=True)
        (leaf / "image" / "Dockerfile").write_text("FROM rocm/pytorch\n")
        (leaf / "config.yaml").write_text(
            _UPSTREAM_PYTORCH + "dockerfile: assets/instinct/engine/monai-bentoml/image/Dockerfile\n"
        )

        config = resolve_ci_engine_config("instinct", "monai-bentoml")

        assert config.context_path == "assets/instinct/engine/monai-bentoml/image"

    def test_engine_without_config_fails(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        (tmp_path / "assets" / "instinct" / "engine" / "stormcast").mkdir(parents=True)

        with pytest.raises(click.UsageError, match="has no config.yaml"):
            resolve_ci_engine_config("instinct", "stormcast")

    def test_engine_without_dockerfile_key_fails(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        _write_engine_leaf(tmp_path, dockerfile_key=False)

        with pytest.raises(click.UsageError, match="must declare its Dockerfile"):
            resolve_ci_engine_config("instinct", "aifs")

    def test_declared_dockerfile_must_exist(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        _write_engine_leaf(tmp_path, dockerfile=False)

        with pytest.raises(click.UsageError, match="does not exist"):
            resolve_ci_engine_config("instinct", "aifs")

    def test_cli_prints_the_config(self, runner, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
        _write_engine_leaf(tmp_path)

        result = runner.invoke(
            cli, ["resolve-engine-build-config", "--accelerator-family", "instinct", "--engine-id", "aifs"]
        )

        assert result.exit_code == 0, result.output
        assert json.loads(result.output)["repository"] == "aim-instinct-engine-aifs"


class TestBaseLeafWithOwnDockerfile:
    def _write_base_leaf(self, root: Path, target_id: str, extra: str = "") -> None:
        leaf = root / "assets" / "instinct" / "base" / target_id
        leaf.mkdir(parents=True)
        (leaf / "config.yaml").write_text(
            "base_image:\n"
            "  registry_host: docker.io\n"
            "  base_registry_namespace: silogenai\n"
            "  base_repository: aim-instinct-engine-aifs\n"
            '  base_tag: "2026.24.0-pr1909-rc1"\n' + extra
        )

    def test_declared_dockerfile_is_used_and_skips_the_vllm_smoke_test(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        write_base_config(tmp_path, "instinct", get_accelerator_case("instinct"))
        self._write_base_leaf(tmp_path, "aifs", "dockerfile: assets/instinct/base/aifs/Dockerfile\n")
        (tmp_path / "assets" / "instinct" / "base" / "aifs" / "Dockerfile").write_text("FROM scratch\n")

        targets = {t.target_id: t for t in resolve_ci_base_image_targets("instinct")}

        assert targets["aifs"].dockerfile == "assets/instinct/base/aifs/Dockerfile"
        assert targets["aifs"].model_service_validation_supported is False
        assert targets["aifs"].upstream_image_ref == "docker.io/silogenai/aim-instinct-engine-aifs:2026.24.0-pr1909-rc1"
        assert targets[LEGACY_VLLM_BASE_TARGET_ID].dockerfile == "docker/Dockerfile.aim-instinct-base"

    def test_base_leaf_without_dockerfile_key_keeps_the_shared_dockerfile(self, tmp_path, monkeypatch):
        monkeypatch.chdir(tmp_path)
        write_base_config(tmp_path, "instinct", get_accelerator_case("instinct"))
        self._write_base_leaf(tmp_path, "aifs")

        targets = {t.target_id: t for t in resolve_ci_base_image_targets("instinct")}

        assert targets["aifs"].dockerfile == "docker/Dockerfile.aim-instinct-base"

    def _with_a_broken_aifs_leaf(self, tmp_path, monkeypatch) -> None:
        """The default base plus a base leaf whose declared Dockerfile does not exist."""
        monkeypatch.chdir(tmp_path)
        monkeypatch.delenv("GITHUB_OUTPUT", raising=False)
        write_base_config(tmp_path, "instinct", get_accelerator_case("instinct"))
        self._write_base_leaf(tmp_path, "aifs", "dockerfile: assets/instinct/base/aifs/Dockerfile\n")

    def test_a_missing_declared_dockerfile_does_not_stop_target_discovery(self, tmp_path, monkeypatch):
        self._with_a_broken_aifs_leaf(tmp_path, monkeypatch)

        targets = {t.target_id: t.dockerfile for t in resolve_ci_base_image_targets("instinct")}

        assert targets == {
            LEGACY_VLLM_BASE_TARGET_ID: "docker/Dockerfile.aim-instinct-base",
            "aifs": "assets/instinct/base/aifs/Dockerfile",
        }

    def test_a_missing_declared_dockerfile_fails_only_that_target(self, runner, tmp_path, monkeypatch):
        self._with_a_broken_aifs_leaf(tmp_path, monkeypatch)

        broken = runner.invoke(
            cli, ["resolve-build-config", "--accelerator-family", "instinct", "--base-target-id", "aifs"]
        )
        default = runner.invoke(cli, ["resolve-build-config", "--accelerator-family", "instinct"])

        assert broken.exit_code != 0
        assert "declares dockerfile 'assets/instinct/base/aifs/Dockerfile', which does not exist" in broken.output
        assert default.exit_code == 0, default.output
        assert json.loads(default.output)["base_target_id"] == LEGACY_VLLM_BASE_TARGET_ID


class TestValidateDeclaredDockerfile:
    """A declared dockerfile is repo-root-relative, so validate checks it against the repository."""

    def _config(self, tmp_path: Path, dockerfile: str) -> Path:
        config = tmp_path / "config.yaml"
        config.write_text(
            "base_image:\n"
            "  registry_host: docker.io\n"
            "  base_registry_namespace: rocm\n"
            "  base_repository: pytorch\n"
            "  base_tag: latest\n"
            "templates:\n"
            "  readme: docs/templates/README.md\n"
            "  deployment: docs/templates/DEPLOYMENT.md\n"
            f"dockerfile: {dockerfile}\n"
        )
        return config

    def test_a_missing_declared_dockerfile_fails_validation(self, runner, tmp_path):
        result = runner.invoke(cli, ["validate", str(self._config(tmp_path, "docker/Dockerfile.missing"))])

        assert result.exit_code != 0
        assert "declared dockerfile 'docker/Dockerfile.missing' does not exist" in result.output

    def test_an_existing_declared_dockerfile_passes_validation(self, runner, tmp_path):
        result = runner.invoke(cli, ["validate", str(self._config(tmp_path, "docker/Dockerfile.aim"))])

        assert result.exit_code == 0, result.output


@pytest.mark.parametrize(
    "dockerfile_text, expected",
    [
        ("FROM x\nCOPY docker/aiter-jit-prebuilt/kernels/ /workspace/aiter-jit-prebuilt/\n", True),
        ("FROM x\nCOPY --chown=1000 docker/aiter-jit-prebuilt/kernels /workspace/aiter-jit-prebuilt/\n", True),
        ("FROM x\n# COPY docker/aiter-jit-prebuilt/kernels/ /workspace/aiter-jit-prebuilt/\n", False),
        ("FROM x\nCOPY src/ /workspace/src/\n", False),
    ],
)
def test_dockerfile_installs_aiter_kernels_reads_a_base_leaf_dockerfile(tmp_path, dockerfile_text, expected):
    dockerfile = tmp_path / "Dockerfile"
    dockerfile.write_text(dockerfile_text)
    assert dockerfile_installs_aiter_kernels(str(dockerfile), "instinct") is expected


def test_dockerfile_installs_aiter_kernels_for_the_shared_base_and_not_a_missing_file(tmp_path):
    assert dockerfile_installs_aiter_kernels("docker/Dockerfile.aim-instinct-base", "instinct") is True
    assert dockerfile_installs_aiter_kernels(str(tmp_path / "missing" / "Dockerfile"), "instinct") is False
