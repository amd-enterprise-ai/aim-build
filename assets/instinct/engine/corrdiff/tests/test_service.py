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


def _recording_service(*_args, **kwargs):
    def deco(target):
        target._bentoml_service_kwargs = kwargs
        return target

    return deco


@pytest.fixture
def service(monkeypatch, tmp_path):
    bentoml = types.ModuleType("bentoml")
    setattr(bentoml, "use_arguments", lambda cls: cls())
    setattr(bentoml, "service", _recording_service)
    setattr(bentoml, "asgi_app", _passthrough)
    setattr(bentoml, "api", _passthrough)
    exceptions = types.ModuleType("bentoml.exceptions")
    setattr(exceptions, "InvalidArgument", _InvalidArgument)
    setattr(bentoml, "exceptions", exceptions)
    monkeypatch.setitem(sys.modules, "bentoml", bentoml)
    monkeypatch.setitem(sys.modules, "bentoml.exceptions", exceptions)
    monkeypatch.setattr(sys.modules["canonical_api"], "build_canonical_app", lambda *a: None, raising=False)
    monkeypatch.delitem(sys.modules, "service", raising=False)
    module = importlib.import_module("service")
    monkeypatch.setattr(module.config, "DEFAULT_OUTPUT_DIR", str(tmp_path / "output"))
    return module


def _service_with_runner(module, forecast):
    svc = module.CorrDiffService.__new__(module.CorrDiffService)
    svc._runner = types.SimpleNamespace(forecast_to_file=forecast)
    return svc


def _never(**_kwargs):
    pytest.fail("the runner must not be called")


@pytest.mark.parametrize(
    ("body", "match"),
    [
        ({"num_samples": 17}, "num_samples must be in"),
        ({"num_samples": 0}, "num_samples must be in"),
        ({"seed": -1}, "seed must be in"),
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
        raise BadRequest("init_time must be a valid ISO 8601 datetime (got 'x')")

    svc = _service_with_runner(service, _forecast)
    with pytest.raises(_InvalidArgument, match="init_time must be a valid ISO 8601") as info:
        svc.predict(synthetic=True, num_samples=1, init_time="x")
    assert isinstance(info.value.__cause__, BadRequest)


def _written(**_kwargs):
    return {"dims": {}, "variables": [], "all_finite": True}


def test_symlinked_output_root_is_accepted(service, tmp_path, monkeypatch):
    target = tmp_path / "real"
    target.mkdir()
    root = tmp_path / "linked-output"
    root.symlink_to(target)
    monkeypatch.setattr(service.config, "DEFAULT_OUTPUT_DIR", str(root))
    response = _service_with_runner(service, _written).predict(synthetic=True, num_samples=1)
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
        _service_with_runner(service, _never).predict(synthetic=True, num_samples=1)


def test_optimizations_report_the_requested_num_samples(service):
    configured = dict(service.config.OPT_SUMMARY)
    response = _service_with_runner(service, _written).predict(synthetic=True, num_samples=5)
    assert response["optimizations"] == {**configured, "num_samples": 5}
    assert service.config.OPT_SUMMARY == configured


def test_service_admits_one_request_at_a_time(service):
    assert service.CorrDiffService._bentoml_service_kwargs["traffic"]["max_concurrency"] == 1


def test_runner_internal_value_error_stays_a_server_error(service):
    def _forecast(**_kwargs):
        raise ValueError("model returned an unexpected grid")

    svc = _service_with_runner(service, _forecast)
    with pytest.raises(ValueError, match="unexpected grid") as info:
        svc.predict(synthetic=True, num_samples=1)
    assert not isinstance(info.value, _InvalidArgument)
