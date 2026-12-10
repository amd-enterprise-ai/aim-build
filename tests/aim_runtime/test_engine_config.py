# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""
Tests for engine_config.py — YAML-driven engine launch configuration.
"""

import importlib.util

import pytest
from pydantic import ValidationError

from aim_common import Engine
from aim_runtime.engine_config import EngineConfig, EngineSelectionError, load_engine_config, sole_engine
from aim_runtime.engines import (
    VllmEngineArgsModel,
    engine_args_to_cli_list,
)
from aim_runtime.engines.vllm import VLLM_CLI_ARGS_MODULES, vllm_cli_args_module

_VLLM_AVAILABLE = bool(VllmEngineArgsModel._vllm_parser())
from aim_utils.yaml_utils import dump_yaml  # noqa: E402


def _vllm_importable() -> bool:
    if importlib.util.find_spec("vllm") is None:
        return False
    try:
        import vllm  # noqa: F401
    except Exception:
        return False
    return True


_VLLM_IMPORTABLE = _vllm_importable()


class TestEngineConfig:
    """Test EngineConfig model (pure engines.yaml launch data)."""

    def test_create_with_all_fields(self):
        config = EngineConfig(
            launch="python -m vllm.entrypoints.openai.api_server",
            model_arg="--model",
        )
        assert config.launch == "python -m vllm.entrypoints.openai.api_server"
        assert config.model_arg == "--model"

    def test_create_with_defaults(self):
        config = EngineConfig(launch="llama-server", model_arg="-m")
        assert config.model_arg == "-m"

    def test_unknown_keys_ignored(self):
        """Legacy engines.yaml keys (e.g. validator) are ignored, not errors."""
        config = EngineConfig(launch="x", model_arg="--model", validator="vllm")
        assert not hasattr(config, "validator")

    def test_frozen(self):
        config = EngineConfig(launch="test", model_arg="--model")
        with pytest.raises(ValidationError):
            config.launch = "changed"


class TestLoadEngineConfig:
    """Test load_engine_config from engines.yaml."""

    def test_load_vllm(self, tmp_path):
        engines_yaml = tmp_path / "engines.yaml"
        engines_yaml.write_text(
            dump_yaml(
                {
                    "vllm": {
                        "launch": "python -m vllm.entrypoints.openai.api_server",
                        "model_arg": "--model",
                        "validator": "vllm",
                    }
                }
            )
        )

        config = load_engine_config(Engine.VLLM, str(tmp_path))

        assert config.launch == "python -m vllm.entrypoints.openai.api_server"
        assert config.model_arg == "--model"

    def test_load_minimal_engine(self, tmp_path):
        engines_yaml = tmp_path / "engines.yaml"
        engines_yaml.write_text(
            dump_yaml(
                {
                    "vllm": {
                        "launch": "python -m vllm.entrypoints.openai.api_server",
                        "model_arg": "--model",
                    }
                }
            )
        )

        config = load_engine_config(Engine.VLLM, str(tmp_path))

        assert config.model_arg == "--model"

    def test_load_missing_engine_raises(self, tmp_path):
        engines_yaml = tmp_path / "engines.yaml"
        engines_yaml.write_text(
            dump_yaml(
                {
                    "sglang": {
                        "launch": "python -m sglang.launch_server",
                        "model_arg": "--model-path",
                    }
                }
            )
        )

        with pytest.raises(ValueError, match="No configuration for engine 'vllm'"):
            load_engine_config(Engine.VLLM, str(tmp_path))

    def test_load_missing_file_raises(self, tmp_path):
        with pytest.raises(ValueError, match="YAML file does not exist"):
            load_engine_config(Engine.VLLM, str(tmp_path))

    @pytest.mark.parametrize(
        "accelerator,engine,config_subpath,expected_model_arg",
        [
            ("instinct", Engine.VLLM, "base/config", "--model"),
            ("radeon", Engine.VLLM, "base/config", "--model"),
            ("instinct", Engine.BENTOML, "base/bentoml/config", ""),
        ],
    )
    def test_load_from_test_config(self, assets_path, accelerator, engine, config_subpath, expected_model_arg):
        """Test loading engine configs from the test engines.yaml fixture."""
        config_dir = str(assets_path / accelerator / config_subpath)
        config = load_engine_config(engine, config_dir)

        assert engine.value in config.launch
        assert config.model_arg == expected_model_arg

    def test_load_vllm_omni_from_yaml(self, tmp_path):
        """Load vllm_omni engine config from YAML."""
        engines_yaml = tmp_path / "engines.yaml"
        engines_yaml.write_text(
            dump_yaml(
                {
                    "vllm_omni": {
                        "launch": "vllm serve --omni",
                        "model_arg": "--model",
                    }
                }
            )
        )
        config = load_engine_config(Engine.VLLM_OMNI, str(tmp_path))
        assert "serve" in config.launch and "--omni" in config.launch
        assert config.model_arg == "--model"


class TestEngineArgsToCli:
    """Test engine_args_to_cli_list conversion."""

    def test_none_value_becomes_flag(self):
        assert engine_args_to_cli_list({"disable-uvicorn-access-log": None}) == ["--disable-uvicorn-access-log"]

    def test_string_value(self):
        assert engine_args_to_cli_list({"dtype": "auto"}) == ["--dtype", "auto"]

    def test_numeric_value(self):
        assert engine_args_to_cli_list({"gpu-memory-utilization": 0.9}) == [
            "--gpu-memory-utilization",
            "0.9",
        ]

    def test_bool_true_becomes_flag(self):
        assert engine_args_to_cli_list({"enforce-eager": True}) == ["--enforce-eager"]

    def test_bool_false_is_skipped(self):
        assert engine_args_to_cli_list({"enforce-eager": False}) == []

    def test_list_value(self):
        result = engine_args_to_cli_list({"served-model-name": ["a", "b"]})
        assert result == ["--served-model-name", "a", "b"]

    def test_dict_value_becomes_json(self):
        result = engine_args_to_cli_list({"rope-scaling": {"type": "linear"}})
        assert result == ["--rope-scaling", '{"type": "linear"}']

    def test_mixed_args(self):
        result = engine_args_to_cli_list(
            {
                "dtype": "auto",
                "disable-uvicorn-access-log": None,
                "gpu-memory-utilization": 0.9,
            }
        )
        assert result == [
            "--dtype",
            "auto",
            "--disable-uvicorn-access-log",
            "--gpu-memory-utilization",
            "0.9",
        ]

    def test_snake_case_keys_become_kebab_case_flags(self):
        """Snake_case keys must be normalized to --kebab-case flags.

        Profiles use snake_case (e.g. distributed_executor_backend); the engine
        CLI expects --distributed-executor-backend.  Without normalization the
        flag would be passed verbatim and silently ignored or rejected.
        """
        result = engine_args_to_cli_list(
            {
                "distributed_executor_backend": "mp",
                "gpu_memory_utilization": 0.9,
                "max_model_len": 4096,
            }
        )
        assert result == [
            "--distributed-executor-backend",
            "mp",
            "--gpu-memory-utilization",
            "0.9",
            "--max-model-len",
            "4096",
        ]


# ---------------------------------------------------------------------------
# Integration tests — vLLM parser contract
# ---------------------------------------------------------------------------

_SKIP_VLLM = pytest.mark.skipif(
    not _VLLM_AVAILABLE,
    reason="vLLM not installed",
)


def _flags_defined_by_installed_vllm() -> set[str]:
    """Option strings the vLLM build in the running image defines."""
    parser = VllmEngineArgsModel._vllm_parser()
    return {option for action in parser._actions for option in action.option_strings}


class TestVllmCliArgsModule:
    """Resolving vLLM's CLI-args module across the layouts vLLM has used."""

    @staticmethod
    def _fake_import(available: set[str], missing_as: str = "module", broken: dict[str, str] | None = None):
        """Fake ``importlib.import_module``.

        ``missing_as`` names what an unavailable candidate reports as missing:
        ``module`` (its package exists, only ``cli_args`` is absent), ``package``
        (the parent package is absent) or ``vllm`` (vLLM is not installed).
        """

        def _import(name):
            if broken and name in broken:
                raise ModuleNotFoundError(f"No module named {broken[name]!r}", name=broken[name])
            if name in available:
                return name
            missing = {"module": name, "package": name.rsplit(".", 1)[0], "vllm": "vllm"}[missing_as]
            raise ModuleNotFoundError(f"No module named {missing!r}", name=missing)

        return _import

    @pytest.mark.parametrize("missing_as", ["module", "package"])
    @pytest.mark.parametrize("found", VLLM_CLI_ARGS_MODULES)
    def test_first_existing_layout_wins(self, monkeypatch, found, missing_as):
        monkeypatch.setattr("importlib.import_module", self._fake_import({found}, missing_as))
        assert vllm_cli_args_module() == found

    def test_newest_layout_preferred(self, monkeypatch):
        monkeypatch.setattr("importlib.import_module", self._fake_import(set(VLLM_CLI_ARGS_MODULES)))
        assert vllm_cli_args_module() == VLLM_CLI_ARGS_MODULES[0]

    @pytest.mark.parametrize("missing_as", ["module", "package", "vllm"])
    def test_no_layout_raises(self, monkeypatch, missing_as):
        monkeypatch.setattr("importlib.import_module", self._fake_import(set(), missing_as))
        with pytest.raises(ModuleNotFoundError, match="none of"):
            vllm_cli_args_module()

    @pytest.mark.parametrize("dependency", ["transformers", f"{VLLM_CLI_ARGS_MODULES[0].rsplit('.', 1)[0]}.cli"])
    def test_broken_dependency_is_not_skipped(self, monkeypatch, dependency):
        """A module missing inside an existing candidate must not fall back to an older layout."""
        broken = {VLLM_CLI_ARGS_MODULES[0]: dependency}
        monkeypatch.setattr(
            "importlib.import_module",
            self._fake_import(set(VLLM_CLI_ARGS_MODULES), broken=broken),
        )
        with pytest.raises(ModuleNotFoundError, match=dependency):
            vllm_cli_args_module()


@pytest.mark.skipif(not _VLLM_IMPORTABLE, reason="vLLM not importable")
class TestVllmParserAvailable:
    """With vLLM installed, native validation must not silently switch off.

    A relocated CLI-args module makes ``_vllm_parser`` return None, which would
    also skip every contract test below.
    """

    def test_cli_args_module_resolves(self):
        module = vllm_cli_args_module()
        assert callable(module.make_arg_parser)
        assert hasattr(module, "FrontendArgs")

    def test_parser_builds(self):
        if VllmEngineArgsModel._vllm_parser() is not None:
            return
        from vllm.utils.argparse_utils import FlexibleArgumentParser

        try:
            vllm_cli_args_module().make_arg_parser(FlexibleArgumentParser())
        except RuntimeError as exc:
            # vLLM 0.33.0 resolves the device while building its parser and
            # cannot on a host without a GPU, such as the unit-test runner.
            if "infer device type" in str(exc):
                pytest.skip(f"vLLM cannot build its CLI parser on this host: {exc}")
            raise
        pytest.fail("vLLM imports and its parser builds, but _vllm_parser() returned None")


@_SKIP_VLLM
class TestVllmParserIntegration:
    """Integration tests verifying vLLM's CLI parser API surface.

    These tests validate that the vLLM imports and parser behaviour we depend on
    for validation still work as expected.  They act as a contract test to catch
    breaking changes in vLLM across upgrades.
    """

    def test_make_arg_parser_importable(self):
        """make_arg_parser and FlexibleArgumentParser must be importable."""
        from vllm.utils.argparse_utils import FlexibleArgumentParser  # noqa: F811

        make_arg_parser = vllm_cli_args_module().make_arg_parser
        parser = make_arg_parser(FlexibleArgumentParser())
        assert parser is not None

    def test_frontend_args_has_expected_fields(self):
        """FrontendArgs must contain the fields that appear in AIM profiles."""
        import dataclasses

        FrontendArgs = vllm_cli_args_module().FrontendArgs

        fields = {f.name for f in dataclasses.fields(FrontendArgs)}
        # Fields commonly used in AIM profiles
        assert "disable_uvicorn_access_log" in fields
        assert "host" in fields
        assert "port" in fields

    def test_parser_accepts_engine_args(self):
        """Parser must accept standard engine args."""
        VllmEngineArgsModel.model_validate(
            {
                "dtype": "auto",
                "max-model-len": 4096,
                "tensor-parallel-size": 1,
                "gpu-memory-utilization": 0.9,
            }
        )

    def test_parser_accepts_frontend_args(self):
        """Parser must accept server/frontend args from FrontendArgs."""
        VllmEngineArgsModel.model_validate(
            {
                "disable-uvicorn-access-log": None,
                "enable-auto-tool-choice": None,
                "tool-call-parser": "hermes",
            }
        )

    def test_parser_accepts_no_prefixed_bool_flags(self):
        """Parser must accept --no-<flag> negation via BooleanOptionalAction."""
        VllmEngineArgsModel.model_validate(
            {
                "no-async-scheduling": None,
                "no-enable-prefix-caching": None,
                "no-trust-remote-code": None,
            }
        )

    def test_parser_rejects_unknown_args(self):
        """Parser must reject completely unknown arguments."""
        with pytest.raises(ValueError, match="unrecognized arguments: --totally-bogus-flag"):
            VllmEngineArgsModel.model_validate({"totally-bogus-flag": None})

    def test_parser_rejects_typos(self):
        """Parser must reject misspelled engine args."""
        with pytest.raises(ValueError, match="unrecognized arguments: --dtyep"):
            VllmEngineArgsModel.model_validate({"dtyep": "auto"})

    def test_typical_profile_validates(self):
        """A representative set of args from an actual AIM profile must validate."""
        profile_args = {
            "attention-backend": "ROCM_AITER_FA",
            "disable-uvicorn-access-log": None,
            "dtype": "auto",
            "gpu-memory-utilization": 0.9,
            "max-model-len": 32768,
            "max-num-batched-tokens": 2048,
            "max-num-seqs": 512,
            "no-async-scheduling": None,
            "no-enable-log-requests": None,
            "no-enable-prefix-caching": None,
            "no-trust-remote-code": None,
            "tensor-parallel-size": 1,
        }
        # Which flags exist depends on the image's vLLM build (ROCm, CPU, zentorch) and version.
        defined = _flags_defined_by_installed_vllm()
        supported = {key: value for key, value in profile_args.items() if f"--{key}" in defined}
        assert {"dtype", "max-model-len", "tensor-parallel-size"} <= supported.keys()

        VllmEngineArgsModel.model_validate(supported)

    def test_engine_args_with_overrides(self):
        """Profile args merged with AIM_ENGINE_ARGS overrides must validate."""
        # Simulate: profile has dtype=auto, user overrides to float16
        VllmEngineArgsModel.model_validate(
            {
                "disable-uvicorn-access-log": None,
                "dtype": "float16",
                "max-model-len": 4096,
                "gpu-memory-utilization": 0.85,
            }
        )

    def test_snake_case_keys_validate(self):
        """Snake_case keys must be accepted and treated identically to kebab-case.

        Real YAML profiles use snake_case for some args (e.g. distributed_executor_backend).
        The validator must normalize underscore→hyphen before invoking vLLM's argparse.
        """
        VllmEngineArgsModel.model_validate(
            {
                "dtype": "auto",
                "max_model_len": 4096,
                "tensor_parallel_size": 1,
                "gpu_memory_utilization": 0.9,
                "distributed_executor_backend": "mp",
            }
        )


class TestSoleEngine:
    """sole_engine names the engine an image serves, and refuses to guess for an ambiguous image."""

    @staticmethod
    def _write(tmp_path, engines):
        (tmp_path / "engines.yaml").write_text(dump_yaml(engines))
        return str(tmp_path)

    def test_one_engine(self, tmp_path):
        assert sole_engine(self._write(tmp_path, {"vllm_omni": {"launch": "vllm serve --omni"}})) == Engine.VLLM_OMNI

    def test_several_engines_are_an_error(self, tmp_path):
        engines = {"vllm": {"launch": "vllm"}, "vllm_omni": {"launch": "vllm serve --omni"}}
        with pytest.raises(ValueError, match="defines 2 engines .*vllm, vllm_omni.*set AIM_ENGINE or --engine"):
            sole_engine(self._write(tmp_path, engines))

    def test_unknown_engine_is_an_error(self, tmp_path):
        with pytest.raises(ValueError, match="unknown engine 'llama_cpp'"):
            sole_engine(self._write(tmp_path, {"llama_cpp": {"launch": "llama-server"}}))

    def test_unreadable_file_is_an_error(self, tmp_path):
        (tmp_path / "engines.yaml").write_text("- not\n- a mapping\n")
        with pytest.raises(EngineSelectionError, match="top-level mapping"):
            sole_engine(str(tmp_path))

    def test_a_yaml_syntax_error_is_an_engine_selection_error(self, tmp_path):
        (tmp_path / "engines.yaml").write_text("vllm: [unclosed\n")
        with pytest.raises(EngineSelectionError, match="cannot be read"):
            sole_engine(str(tmp_path))

    def test_no_engines_is_an_error(self, tmp_path):
        with pytest.raises(EngineSelectionError, match=r"defines 0 engines \(none\)"):
            sole_engine(self._write(tmp_path, {}))

    def test_missing_file_names_none(self, tmp_path):
        assert sole_engine(str(tmp_path)) is None
