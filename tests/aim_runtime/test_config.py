# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Tests for AIM configuration module."""

import os
from unittest.mock import patch

import pytest

from aim_common import AcceleratorModel, Engine
from aim_runtime.config import AIMConfig
from aim_runtime.engine_config import EngineSelectionError


class TestAcceleratorModelConfig:
    """Tests for AIM_ACCELERATOR_MODEL environment variable handling."""

    def test_valid_accelerator_model(self):
        """Test that valid accelerator model is accepted."""
        env_vars = {
            "AIM_MODEL_ID": "test/model",
            "AIM_ACCELERATOR_MODEL": "MI300X",
        }
        with patch.dict(os.environ, env_vars, clear=False):
            config = AIMConfig.from_environment()
            assert config.accelerator_model == AcceleratorModel.MI300X

    def test_accelerator_model_case_insensitive(self):
        """Test that accelerator model is case-insensitive."""
        env_vars = {
            "AIM_MODEL_ID": "test/model",
            "AIM_ACCELERATOR_MODEL": "mi300x",
        }
        with patch.dict(os.environ, env_vars, clear=False):
            config = AIMConfig.from_environment()
            assert config.accelerator_model == AcceleratorModel.MI300X

    def test_invalid_accelerator_model(self):
        """Test that invalid accelerator model logs warning and defaults to None."""
        env_vars = {
            "AIM_MODEL_ID": "test/model",
            "AIM_ACCELERATOR_MODEL": "INVALID_GPU",
        }
        with patch.dict(os.environ, env_vars, clear=False):
            config = AIMConfig.from_environment()
            assert config.accelerator_model is None

    def test_no_accelerator_model(self):
        """Test that missing accelerator model defaults to None."""
        env_vars = {
            "AIM_MODEL_ID": "test/model",
        }
        clean_env = {k: v for k, v in os.environ.items() if k not in ("AIM_ACCELERATOR_MODEL", "AIM_GPU_MODEL")}
        with patch.dict(os.environ, clean_env, clear=True):
            with patch.dict(os.environ, env_vars, clear=False):
                config = AIMConfig.from_environment()
                assert config.accelerator_model is None

    def test_all_accelerator_models_valid(self):
        """Test that all AcceleratorModel enum values are valid."""
        for model in AcceleratorModel:
            env_vars = {
                "AIM_MODEL_ID": "test/model",
                "AIM_ACCELERATOR_MODEL": model.value,
            }
            with patch.dict(os.environ, env_vars, clear=False):
                config = AIMConfig.from_environment()
                assert config.accelerator_model == model

    def test_accelerator_model_in_to_dict(self):
        """Test that accelerator_model appears in to_dict output."""
        config = AIMConfig(
            aim_id="test/aim",
            accelerator_model=AcceleratorModel.MI300X,
        )
        config_dict = config.to_dict()
        assert "accelerator_model" in config_dict
        assert config_dict["accelerator_model"] == AcceleratorModel.MI300X

    def test_deprecated_gpu_model_env_var(self):
        """Test that deprecated AIM_GPU_MODEL env var still works as fallback."""
        env_vars = {
            "AIM_MODEL_ID": "test/model",
            "AIM_GPU_MODEL": "MI300X",
        }
        clean_env = {k: v for k, v in os.environ.items() if k != "AIM_ACCELERATOR_MODEL"}
        with patch.dict(os.environ, clean_env, clear=True):
            with patch.dict(os.environ, env_vars, clear=False):
                config = AIMConfig.from_environment()
                assert config.accelerator_model == AcceleratorModel.MI300X

    def test_new_env_var_takes_precedence_over_deprecated(self):
        """Test that AIM_ACCELERATOR_MODEL takes precedence over AIM_GPU_MODEL."""
        env_vars = {
            "AIM_MODEL_ID": "test/model",
            "AIM_ACCELERATOR_MODEL": "MI325X",
            "AIM_GPU_MODEL": "MI300X",
        }
        with patch.dict(os.environ, env_vars, clear=False):
            config = AIMConfig.from_environment()
            assert config.accelerator_model == AcceleratorModel.MI325X


class TestLogLevelConfig:
    """Tests for AIM_LOG_LEVEL_ROOT and AIM_LOG_LEVEL environment variables."""

    def test_default_log_levels(self):
        """Test that log levels default to INFO for root and aim_runtime."""
        env_vars = {
            "AIM_MODEL_ID": "test/model",
        }
        # Clear log level env vars if they exist
        clean_env = {k: v for k, v in os.environ.items() if k not in ["AIM_LOG_LEVEL_ROOT", "AIM_LOG_LEVEL"]}
        with patch.dict(os.environ, clean_env, clear=True):
            with patch.dict(os.environ, env_vars, clear=False):
                config = AIMConfig.from_environment()
                assert config.log_level_root == "INFO"
                assert config.log_level == "INFO"

    def test_custom_log_levels(self):
        """Test that custom log levels are read from environment."""
        env_vars = {
            "AIM_MODEL_ID": "test/model",
            "AIM_LOG_LEVEL_ROOT": "ERROR",
            "AIM_LOG_LEVEL": "DEBUG",
        }
        with patch.dict(os.environ, env_vars, clear=False):
            config = AIMConfig.from_environment()
            assert config.log_level_root == "ERROR"
            assert config.log_level == "DEBUG"

    def test_all_log_levels_valid(self):
        """Test that all standard Python log levels are accepted."""
        valid_levels = ["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]

        for level in valid_levels:
            env_vars = {
                "AIM_MODEL_ID": "test/model",
                "AIM_LOG_LEVEL_ROOT": level,
                "AIM_LOG_LEVEL": level,
            }
            with patch.dict(os.environ, env_vars, clear=False):
                config = AIMConfig.from_environment()
                assert config.log_level_root == level
                assert config.log_level == level

    def test_log_levels_case_sensitivity(self):
        """Test that log levels are accepted as-is (case preserved)."""
        env_vars = {
            "AIM_MODEL_ID": "test/model",
            "AIM_LOG_LEVEL_ROOT": "error",
            "AIM_LOG_LEVEL": "debug",
        }
        with patch.dict(os.environ, env_vars, clear=False):
            config = AIMConfig.from_environment()
            # Values are stored as-is; configure_logging handles case conversion
            assert config.log_level_root == "error"
            assert config.log_level == "debug"

    def test_log_levels_in_to_dict(self):
        """Test that log levels appear in to_dict output."""
        config = AIMConfig(
            aim_id="test/aim",
            log_level_root="ERROR",
            log_level="DEBUG",
        )
        config_dict = config.to_dict()
        assert "log_level_root" in config_dict
        assert config_dict["log_level_root"] == "ERROR"
        assert "log_level" in config_dict
        assert config_dict["log_level"] == "DEBUG"


class TestAIMIDValidation:
    """Tests for AIM_ID and AIM_MODEL_ID validation."""

    def test_aim_model_id_only(self):
        """Test that AIM_MODEL_ID alone is valid."""
        env_vars = {
            "AIM_MODEL_ID": "test/model",
        }
        # Clear AIM_ID if it exists
        clean_env = {k: v for k, v in os.environ.items() if k != "AIM_ID"}
        with patch.dict(os.environ, clean_env, clear=True):
            with patch.dict(os.environ, env_vars, clear=False):
                config = AIMConfig.from_environment()
                assert config.model_id == "test/model"
                assert config.aim_id is None

    def test_aim_id_only(self):
        """Test that AIM_ID alone is valid."""
        env_vars = {
            "AIM_ID": "test/aim-container",
        }
        # Clear AIM_MODEL_ID if it exists
        clean_env = {k: v for k, v in os.environ.items() if k != "AIM_MODEL_ID"}
        with patch.dict(os.environ, clean_env, clear=True):
            with patch.dict(os.environ, env_vars, clear=False):
                config = AIMConfig.from_environment()
                assert config.aim_id == "test/aim-container"
                assert config.model_id is None

    def test_model_id_param_only(self):
        """Test that model_id_param alone is valid."""
        env_vars = {}
        model_id_param = "test/aim-container"
        # Clear AIM_MODEL_ID and AIM_ID if they exist
        clean_env = {k: v for k, v in os.environ.items() if k not in ("AIM_MODEL_ID", "AIM_ID")}
        with patch.dict(os.environ, clean_env, clear=True):
            with patch.dict(os.environ, env_vars, clear=False):
                config = AIMConfig.from_environment(model_id_param)
                assert config.aim_id is None
                assert config.model_id == "test/aim-container"

    def test_both_aim_id_and_model_id_raises_error(self):
        """Test that setting both AIM_ID and AIM_MODEL_ID raises ValueError."""
        env_vars = {
            "AIM_ID": "test/aim-container",
            "AIM_MODEL_ID": "test/model",
        }
        with patch.dict(os.environ, env_vars, clear=False):
            with pytest.raises(ValueError, match="Cannot set both AIM_ID and AIM_MODEL_ID"):
                AIMConfig.from_environment()

    def test_neither_aim_id_nor_model_id_raises_error(self):
        """Test that missing both AIM_ID and AIM_MODEL_ID raises ValueError."""
        # Clear both env vars if they exist
        clean_env = {k: v for k, v in os.environ.items() if k not in ["AIM_ID", "AIM_MODEL_ID"]}
        with patch.dict(os.environ, clean_env, clear=True):
            with pytest.raises(ValueError, match="Either AIM_MODEL_ID or AIM_ID environment variable is required"):
                AIMConfig.from_environment()


class TestAllowGeneralProfileFallbackConfig:
    """Tests for AIM_ALLOW_GENERAL_PROFILE_FALLBACK environment variable handling."""

    def test_default_allow_general_profile_fallback(self):
        """Test that allow_general_profile_fallback defaults to True."""
        env_vars = {
            "AIM_MODEL_ID": "test/model",
        }
        # Clear AIM_ALLOW_GENERAL_PROFILE_FALLBACK if it exists
        clean_env = {k: v for k, v in os.environ.items() if k != "AIM_ALLOW_GENERAL_PROFILE_FALLBACK"}
        with patch.dict(os.environ, clean_env, clear=True):
            with patch.dict(os.environ, env_vars, clear=False):
                config = AIMConfig.from_environment()
                assert config.allow_general_profile_fallback is True

    def test_allow_general_profile_fallback_true(self):
        """Test that AIM_ALLOW_GENERAL_PROFILE_FALLBACK=true is accepted."""
        env_vars = {
            "AIM_MODEL_ID": "test/model",
            "AIM_ALLOW_GENERAL_PROFILE_FALLBACK": "true",
        }
        with patch.dict(os.environ, env_vars, clear=False):
            config = AIMConfig.from_environment()
            assert config.allow_general_profile_fallback is True

    def test_allow_general_profile_fallback_false(self):
        """Test that AIM_ALLOW_GENERAL_PROFILE_FALLBACK=false is accepted."""
        env_vars = {
            "AIM_MODEL_ID": "test/model",
            "AIM_ALLOW_GENERAL_PROFILE_FALLBACK": "false",
        }
        with patch.dict(os.environ, env_vars, clear=False):
            config = AIMConfig.from_environment()
            assert config.allow_general_profile_fallback is False

    def test_allow_general_profile_fallback_case_insensitive(self):
        """Test that AIM_ALLOW_GENERAL_PROFILE_FALLBACK is case-insensitive."""
        for value in ["TRUE", "True", "FALSE", "False"]:
            env_vars = {
                "AIM_MODEL_ID": "test/model",
                "AIM_ALLOW_GENERAL_PROFILE_FALLBACK": value,
            }
            with patch.dict(os.environ, env_vars, clear=False):
                config = AIMConfig.from_environment()
                assert config.allow_general_profile_fallback == (value.lower() == "true")

    def test_allow_general_profile_fallback_yes_no(self):
        """Test that AIM_ALLOW_GENERAL_PROFILE_FALLBACK accepts yes/no."""
        env_vars_yes = {
            "AIM_MODEL_ID": "test/model",
            "AIM_ALLOW_GENERAL_PROFILE_FALLBACK": "yes",
        }
        with patch.dict(os.environ, env_vars_yes, clear=False):
            config = AIMConfig.from_environment()
            assert config.allow_general_profile_fallback is True

        env_vars_no = {
            "AIM_MODEL_ID": "test/model",
            "AIM_ALLOW_GENERAL_PROFILE_FALLBACK": "no",
        }
        with patch.dict(os.environ, env_vars_no, clear=False):
            config = AIMConfig.from_environment()
            assert config.allow_general_profile_fallback is False

    def test_allow_general_profile_fallback_numeric(self):
        """Test that AIM_ALLOW_GENERAL_PROFILE_FALLBACK accepts 1/0."""
        env_vars_one = {
            "AIM_MODEL_ID": "test/model",
            "AIM_ALLOW_GENERAL_PROFILE_FALLBACK": "1",
        }
        with patch.dict(os.environ, env_vars_one, clear=False):
            config = AIMConfig.from_environment()
            assert config.allow_general_profile_fallback is True

        env_vars_zero = {
            "AIM_MODEL_ID": "test/model",
            "AIM_ALLOW_GENERAL_PROFILE_FALLBACK": "0",
        }
        with patch.dict(os.environ, env_vars_zero, clear=False):
            config = AIMConfig.from_environment()
            assert config.allow_general_profile_fallback is False

    def test_allow_general_profile_fallback_invalid_value(self):
        """Test that invalid values default to True with a warning."""
        env_vars = {
            "AIM_MODEL_ID": "test/model",
            "AIM_ALLOW_GENERAL_PROFILE_FALLBACK": "invalid",
        }
        with patch.dict(os.environ, env_vars, clear=False):
            config = AIMConfig.from_environment()
            # Should default to True due to invalid value
            assert config.allow_general_profile_fallback is True

    def test_allow_general_profile_fallback_in_to_dict(self):
        """Test that allow_general_profile_fallback appears in to_dict output."""
        config = AIMConfig(
            aim_id="test/aim",
            allow_general_profile_fallback=False,
        )
        config_dict = config.to_dict()
        assert "allow_general_profile_fallback" in config_dict
        assert config_dict["allow_general_profile_fallback"] is False


class TestAllowUnoptimizedConfig:
    """Tests for AIM_ALLOW_UNOPTIMIZED environment variable handling."""

    def test_default_allow_unoptimized(self):
        """Test that allow_unoptimized defaults to False."""
        env_vars = {
            "AIM_MODEL_ID": "test/model",
        }
        clean_env = {k: v for k, v in os.environ.items() if k != "AIM_ALLOW_UNOPTIMIZED"}
        with patch.dict(os.environ, clean_env, clear=True):
            with patch.dict(os.environ, env_vars, clear=False):
                config = AIMConfig.from_environment()
                assert config.allow_unoptimized is False

    def test_allow_unoptimized_true(self):
        """Test that AIM_ALLOW_UNOPTIMIZED=true is accepted."""
        env_vars = {
            "AIM_MODEL_ID": "test/model",
            "AIM_ALLOW_UNOPTIMIZED": "true",
        }
        with patch.dict(os.environ, env_vars, clear=False):
            config = AIMConfig.from_environment()
            assert config.allow_unoptimized is True

    def test_allow_unoptimized_false(self):
        """Test that AIM_ALLOW_UNOPTIMIZED=false is accepted."""
        env_vars = {
            "AIM_MODEL_ID": "test/model",
            "AIM_ALLOW_UNOPTIMIZED": "false",
        }
        with patch.dict(os.environ, env_vars, clear=False):
            config = AIMConfig.from_environment()
            assert config.allow_unoptimized is False

    def test_allow_unoptimized_case_insensitive(self):
        """Test that AIM_ALLOW_UNOPTIMIZED is case-insensitive."""
        for value in ["TRUE", "True", "FALSE", "False"]:
            env_vars = {
                "AIM_MODEL_ID": "test/model",
                "AIM_ALLOW_UNOPTIMIZED": value,
            }
            with patch.dict(os.environ, env_vars, clear=False):
                config = AIMConfig.from_environment()
                assert config.allow_unoptimized == (value.lower() == "true")

    def test_allow_unoptimized_yes_no(self):
        """Test that AIM_ALLOW_UNOPTIMIZED accepts yes/no."""
        env_vars_yes = {
            "AIM_MODEL_ID": "test/model",
            "AIM_ALLOW_UNOPTIMIZED": "yes",
        }
        with patch.dict(os.environ, env_vars_yes, clear=False):
            config = AIMConfig.from_environment()
            assert config.allow_unoptimized is True

        env_vars_no = {
            "AIM_MODEL_ID": "test/model",
            "AIM_ALLOW_UNOPTIMIZED": "no",
        }
        with patch.dict(os.environ, env_vars_no, clear=False):
            config = AIMConfig.from_environment()
            assert config.allow_unoptimized is False

    def test_allow_unoptimized_numeric(self):
        """Test that AIM_ALLOW_UNOPTIMIZED accepts 1/0."""
        env_vars_one = {
            "AIM_MODEL_ID": "test/model",
            "AIM_ALLOW_UNOPTIMIZED": "1",
        }
        with patch.dict(os.environ, env_vars_one, clear=False):
            config = AIMConfig.from_environment()
            assert config.allow_unoptimized is True

        env_vars_zero = {
            "AIM_MODEL_ID": "test/model",
            "AIM_ALLOW_UNOPTIMIZED": "0",
        }
        with patch.dict(os.environ, env_vars_zero, clear=False):
            config = AIMConfig.from_environment()
            assert config.allow_unoptimized is False

    def test_allow_unoptimized_invalid_value(self):
        """Test that invalid values default to False with a warning."""
        env_vars = {
            "AIM_MODEL_ID": "test/model",
            "AIM_ALLOW_UNOPTIMIZED": "invalid",
        }
        with patch.dict(os.environ, env_vars, clear=False):
            config = AIMConfig.from_environment()
            # Should default to False due to invalid value
            assert config.allow_unoptimized is False

    def test_allow_unoptimized_in_to_dict(self):
        """Test that allow_unoptimized appears in to_dict output."""
        config = AIMConfig(
            aim_id="test/aim",
            allow_unoptimized=True,
        )
        config_dict = config.to_dict()
        assert "allow_unoptimized" in config_dict
        assert config_dict["allow_unoptimized"] is True

    def test_serve_supervisor_false(self):
        with patch.dict(
            os.environ,
            {"AIM_MODEL_ID": "test/model", "AIM_SERVE_SUPERVISOR": "false"},
            clear=False,
        ):
            config = AIMConfig.from_environment()

        assert config.serve_supervisor is False


class TestAcceleratorCountConfig:
    """Tests for AIM_ACCELERATOR_COUNT env-var parsing (and deprecated AIM_GPU_COUNT).

    The accelerator count is the only operator-supplied input to profile
    selection that drives multi-GPU profile matching (profile_selector compares
    ``metadata.gpu_count`` against this value).  Service-side code (e.g. the
    OpenFold3 BentoML service) may also read this env var directly.
    """

    @pytest.fixture(autouse=True)
    def _clear_count_env(self):
        """Strip both count env vars before each test for deterministic state."""
        clean = {k: v for k, v in os.environ.items() if k not in ("AIM_ACCELERATOR_COUNT", "AIM_GPU_COUNT")}
        with patch.dict(os.environ, clean, clear=True):
            yield

    @pytest.mark.parametrize("count", [1, 2, 4, 8])
    def test_accelerator_count_integer_values(self, count):
        """AIM_ACCELERATOR_COUNT=N is parsed as int N for canonical multi-GPU values."""
        env_vars = {"AIM_MODEL_ID": "test/model", "AIM_ACCELERATOR_COUNT": str(count)}
        with patch.dict(os.environ, env_vars, clear=False):
            config = AIMConfig.from_environment()
            assert config.accelerator_count == count

    def test_accelerator_count_auto(self):
        """AIM_ACCELERATOR_COUNT=auto is preserved as the string 'auto' for detector fallback."""
        env_vars = {"AIM_MODEL_ID": "test/model", "AIM_ACCELERATOR_COUNT": "auto"}
        with patch.dict(os.environ, env_vars, clear=False):
            config = AIMConfig.from_environment()
            assert config.accelerator_count == "auto"

    def test_accelerator_count_default_is_auto(self):
        """Missing AIM_ACCELERATOR_COUNT defaults to 'auto'."""
        env_vars = {"AIM_MODEL_ID": "test/model"}
        with patch.dict(os.environ, env_vars, clear=False):
            config = AIMConfig.from_environment()
            assert config.accelerator_count == "auto"

    def test_accelerator_count_invalid_falls_back_to_auto(self):
        """Non-integer, non-'auto' values fall back to 'auto' with a warning."""
        env_vars = {"AIM_MODEL_ID": "test/model", "AIM_ACCELERATOR_COUNT": "not-a-number"}
        with patch.dict(os.environ, env_vars, clear=False):
            config = AIMConfig.from_environment()
            assert config.accelerator_count == "auto"

    @pytest.mark.parametrize("count", [1, 2, 4, 8])
    def test_deprecated_gpu_count_env_var(self, count):
        """Deprecated AIM_GPU_COUNT is honored when AIM_ACCELERATOR_COUNT is unset."""
        env_vars = {"AIM_MODEL_ID": "test/model", "AIM_GPU_COUNT": str(count)}
        with patch.dict(os.environ, env_vars, clear=False):
            config = AIMConfig.from_environment()
            assert config.accelerator_count == count

    def test_accelerator_count_takes_precedence_over_deprecated(self):
        """When both env vars are set, AIM_ACCELERATOR_COUNT wins."""
        env_vars = {"AIM_MODEL_ID": "test/model", "AIM_ACCELERATOR_COUNT": "4", "AIM_GPU_COUNT": "2"}
        with patch.dict(os.environ, env_vars, clear=False):
            config = AIMConfig.from_environment()
            assert config.accelerator_count == 4


class TestEngineDefault:
    """AIM_ENGINE when set; otherwise the image's only engine, so a vLLM-Omni image starts vLLM-Omni."""

    @pytest.fixture
    def image_config(self, tmp_path, monkeypatch):
        import aim_runtime.config as runtime_config

        monkeypatch.setattr(runtime_config, "DEFAULT_CONFIG_PATH", str(tmp_path))
        monkeypatch.setenv("AIM_MODEL_ID", "org/model")
        monkeypatch.delenv("AIM_ID", raising=False)
        monkeypatch.delenv("AIM_ENGINE", raising=False)
        return tmp_path

    def test_unset_takes_the_image_engine(self, image_config):
        (image_config / "engines.yaml").write_text("vllm_omni:\n  launch: vllm serve --omni\n")
        assert AIMConfig.from_environment().engine == Engine.VLLM_OMNI

    def test_explicit_engine_wins(self, image_config, monkeypatch):
        (image_config / "engines.yaml").write_text("vllm_omni:\n  launch: vllm serve --omni\n")
        monkeypatch.setenv("AIM_ENGINE", "vllm")
        assert AIMConfig.from_environment().engine == Engine.VLLM

    def test_vllm_image_keeps_vllm(self, image_config):
        (image_config / "engines.yaml").write_text("vllm:\n  launch: vllm serve\n")
        assert AIMConfig.from_environment().engine == Engine.VLLM

    def test_no_engines_file_keeps_vllm(self, image_config):
        assert AIMConfig.from_environment().engine == Engine.VLLM

    def test_unknown_aim_engine_is_an_error_not_vllm(self, image_config, monkeypatch):
        (image_config / "engines.yaml").write_text("vllm_omni:\n  launch: vllm serve --omni\n")
        monkeypatch.setenv("AIM_ENGINE", "vllm-omni")
        with pytest.raises(ValueError, match="AIM_ENGINE must be one of .*got 'vllm-omni'"):
            AIMConfig.from_environment()

    def test_the_job_engine_is_not_an_aim_engine_choice(self, image_config, monkeypatch):
        """Job containers run their own entrypoint, so aim-runtime starts only serving engines."""
        (image_config / "engines.yaml").write_text("vllm_omni:\n  launch: vllm serve --omni\n")
        monkeypatch.setenv("AIM_ENGINE", "job")
        with pytest.raises(
            ValueError, match=r"AIM_ENGINE must be one of \['bentoml', 'sglang', 'vllm', 'vllm_omni'\]; got 'job'"
        ):
            AIMConfig.from_environment()

    def test_an_image_whose_only_engine_is_job_is_an_error(self, image_config):
        """The image's engine must be a serving engine too, as AIM_ENGINE and --engine must be."""
        (image_config / "engines.yaml").write_text("job:\n  launch: run-job\n")
        with pytest.raises(EngineSelectionError, match="job, which is not a serving engine"):
            AIMConfig.from_environment()

    def test_an_image_with_several_engines_needs_an_explicit_engine(self, image_config, monkeypatch):
        (image_config / "engines.yaml").write_text(
            "vllm:\n  launch: vllm serve\nvllm_omni:\n  launch: vllm serve --omni\n"
        )
        with pytest.raises(ValueError, match="set AIM_ENGINE or --engine"):
            AIMConfig.from_environment()
        monkeypatch.setenv("AIM_ENGINE", "vllm_omni")
        assert AIMConfig.from_environment().engine == Engine.VLLM_OMNI

    @pytest.mark.parametrize(
        ("engines_yaml", "aim_engine", "expected"),
        [
            ("vllm_omni:\n  launch: vllm serve --omni\n", None, "Engine: vllm_omni (from {path}/engines.yaml)"),
            ("vllm_omni:\n  launch: vllm serve --omni\n", "vllm", "Engine: vllm (set by AIM_ENGINE or --engine)"),
            (None, None, "Engine: vllm (default: no {path}/engines.yaml)"),
        ],
    )
    def test_the_log_names_where_the_engine_came_from(
        self, image_config, monkeypatch, caplog, engines_yaml, aim_engine, expected
    ):
        if engines_yaml:
            (image_config / "engines.yaml").write_text(engines_yaml)
        if aim_engine:
            monkeypatch.setenv("AIM_ENGINE", aim_engine)
        with caplog.at_level("INFO", logger="aim_runtime.config"):
            AIMConfig.from_environment()
        assert expected.format(path=image_config) in caplog.text
