# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""HTTP status mapping of /v1/inference errors, against a minimal BentoML stub."""

import importlib
import os
import sys
import types

import pytest
from errors import BadRequest


class _InvalidArgument(Exception):
    error_code = 400


def _passthrough(*_args, **_kwargs):
    return lambda target: target


def _canonical_api():
    try:
        return importlib.import_module("canonical_api")
    except ImportError:
        stub = types.ModuleType("canonical_api")
        setattr(stub, "resolve_model_id", lambda default: default)
        return stub


@pytest.fixture
def service(monkeypatch, tmp_path):
    bentoml = types.ModuleType("bentoml")
    setattr(bentoml, "use_arguments", lambda cls: cls())
    setattr(bentoml, "service", _passthrough)
    setattr(bentoml, "asgi_app", _passthrough)
    setattr(bentoml, "api", _passthrough)
    exceptions = types.ModuleType("bentoml.exceptions")
    setattr(exceptions, "InvalidArgument", _InvalidArgument)
    setattr(bentoml, "exceptions", exceptions)
    monkeypatch.setitem(sys.modules, "bentoml", bentoml)
    monkeypatch.setitem(sys.modules, "bentoml.exceptions", exceptions)
    canonical = _canonical_api()
    monkeypatch.setitem(sys.modules, "canonical_api", canonical)
    monkeypatch.setattr(canonical, "build_canonical_app", lambda *a: None, raising=False)
    monkeypatch.delitem(sys.modules, "service", raising=False)
    module = importlib.import_module("service")
    monkeypatch.setattr(module.config, "DEFAULT_OUTPUT_DIR", str(tmp_path / "output"))
    return module


def _service_with_runner(module, forecast):
    svc = module.StormCastService.__new__(module.StormCastService)
    svc._runner = types.SimpleNamespace(forecast_to_file=forecast)
    return svc


def _never(**_kwargs):
    pytest.fail("the runner must not be called")


def config_max_seed():
    import config

    return config.MAX_SEED


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ({"forecast_steps": 0}, "forecast_steps must be in"),
        ({"forecast_steps": 49}, "forecast_steps must be in"),
        ({"seed": -1}, "seed must be an integer"),
        ({"seed": config_max_seed() + 1}, "seed must be an integer"),
        ({"num_samples": 0}, "num_samples must be"),
        ({"num_samples": 9}, "num_samples must be"),
        ({"num_samples": 8, "forecast_steps": 48}, "byte limit"),
        ({"init_time": "not-a-date"}, "init_time must be a valid ISO 8601"),
        ({"output_format": "zarr"}, "only supports output_format"),
        ({"output_dir": "/etc"}, "outside allowed roots"),
    ],
)
def test_invalid_request_answers_400_before_the_runner(service, body, match):
    svc = _service_with_runner(service, _never)
    with pytest.raises(_InvalidArgument, match=match):
        svc.predict(synthetic=True, **body)


def test_runner_bad_request_answers_400_with_its_message(service):
    def _forecast(**_kwargs):
        raise BadRequest("input NetCDF is missing 3 of 99 required StormCast channels: u10m, v10m, t2m")

    svc = _service_with_runner(service, _forecast)
    with pytest.raises(_InvalidArgument, match="missing 3 of 99") as info:
        svc.predict(synthetic=False, input_netcdf_b64="x", conditioning_netcdf_b64="y")
    assert isinstance(info.value.__cause__, BadRequest)


def test_response_includes_sample_diagnostics_and_device(service):
    seen = {}

    def _forecast(**kwargs):
        seen.update(kwargs)
        return {
            "dims": {
                "time": 1,
                "lead_time": 2,
                "sample": 2,
                "hrrr_y": 512,
                "hrrr_x": 640,
            },
            "variables": ["t2m"],
            "all_finite": True,
            "device": "cpu",
            "sample_diagnostics": {
                "axis_len": 2,
                "members_distinct": True,
                "max_abs_pairwise_diff": 1.0,
            },
        }

    svc = _service_with_runner(service, _forecast)
    response = svc.predict(synthetic=True, num_samples=2, seed=4)
    assert seen["num_samples"] == 2
    assert seen["seed"] == 4
    assert seen["forecast_steps"] == 1
    assert response["device"] == "cpu"
    assert response["sample_diagnostics"]["axis_len"] == 2
    assert response["dims"]["sample"] == 2


def test_symlinked_output_root_is_accepted(service, tmp_path, monkeypatch):
    target = tmp_path / "real"
    target.mkdir()
    root = tmp_path / "linked-output"
    root.symlink_to(target)
    monkeypatch.setattr(service.config, "DEFAULT_OUTPUT_DIR", str(root))

    def _forecast(**_kwargs):
        return {"dims": {}, "variables": [], "all_finite": True}

    response = _service_with_runner(service, _forecast).predict(synthetic=True)
    assert response["output_path"].startswith(str(target) + "/")


def test_output_root_retargeted_after_it_is_created_is_rejected(service, tmp_path, monkeypatch):
    first = tmp_path / "first"
    second = tmp_path / "second"
    first.mkdir()
    second.mkdir()
    root = tmp_path / "linked-output"
    root.symlink_to(first)
    monkeypatch.setattr(service.config, "DEFAULT_OUTPUT_DIR", str(root))
    makedirs = os.makedirs

    def _makedirs_then_retarget(path, exist_ok=False):
        makedirs(path, exist_ok=exist_ok)
        root.unlink()
        root.symlink_to(second)

    monkeypatch.setattr(service.os, "makedirs", _makedirs_then_retarget)
    with pytest.raises(_InvalidArgument, match="changed while the request was being prepared"):
        _service_with_runner(service, _never).predict(synthetic=True)


def test_runner_internal_value_error_stays_a_server_error(service):
    def _forecast(**_kwargs):
        raise ValueError("loaded StormCast model lat grid has shape (1, 1), expected (512, 640)")

    svc = _service_with_runner(service, _forecast)
    with pytest.raises(ValueError, match="loaded StormCast model") as info:
        svc.predict(synthetic=True)
    assert not isinstance(info.value, _InvalidArgument)
