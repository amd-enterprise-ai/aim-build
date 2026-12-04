# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""HTTP status mapping, admission limit, startup load, and output containment
and retention of /v1/inference, against a minimal BentoML stub."""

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


def _canonical_api():
    try:
        return importlib.import_module("canonical_api")
    except ImportError:
        stub = types.ModuleType("canonical_api")
        setattr(stub, "resolve_model_id", lambda default: default)
        return stub


@pytest.fixture
def service(monkeypatch, tmp_path, request):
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
    canonical = _canonical_api()
    monkeypatch.setitem(sys.modules, "canonical_api", canonical)
    monkeypatch.setattr(canonical, "build_canonical_app", lambda *a: None, raising=False)
    monkeypatch.delitem(sys.modules, "service", raising=False)
    module = importlib.import_module("service")
    # Runs before monkeypatch's undo, so tests against real BentoML re-import service.
    request.addfinalizer(lambda: sys.modules.pop("service", None))
    monkeypatch.setattr(module.config, "DEFAULT_OUTPUT_DIR", str(tmp_path / "output"))
    return module


def _result():
    return {
        "dims": {"lat": 6, "lon": 12},
        "variables": ["total_precipitation_24hr"],
        "all_finite": True,
        "synthetic_input": True,
        "device": "cpu",
        "input_grid": {"lat": 6, "lon": 12, "resolution_deg": 30.0, "resolution_km": 3330},
        "tiling": {"div": 1, "tiles": 1, "tile_shape": [6, 12], "overlap": 0},
        "pos_embed_interpolated": True,
    }


def _writing_runner(out_path, **_kwargs):
    with open(out_path, "wb") as fh:
        fh.write(b"nc")
    return _result()


def _service_with_runner(module, downscale):
    svc = module.Orbit2Service.__new__(module.Orbit2Service)
    svc._runner = types.SimpleNamespace(downscale_to_file=downscale)
    return svc


def _never(**_kwargs):
    pytest.fail("the runner must not be called")


@pytest.mark.parametrize(
    "body, match",
    [
        ({"synthetic": True, "input_netcdf_b64": "Zm9v"}, "conflicting inference modes"),
        ({}, "no input"),
        ({"synthetic": True, "output_format": "zarr"}, "only supports output_format"),
        ({"synthetic": True, "output_dir": "/etc"}, "outside allowed roots"),
    ],
)
def test_invalid_request_answers_400_before_the_runner(service, body, match):
    with pytest.raises(_InvalidArgument, match=match):
        _service_with_runner(service, _never).predict(**body)


def test_runner_bad_request_answers_400_with_its_message(service):
    def reject(**_kwargs):
        raise BadRequest("longitude axis is neither 0..360 nor -180..180")

    with pytest.raises(_InvalidArgument, match="longitude axis") as excinfo:
        _service_with_runner(service, reject).predict(input_netcdf_b64="Zm9v")
    assert isinstance(excinfo.value.__cause__, BadRequest)


def test_runner_internal_value_error_stays_a_server_error(service):
    def broken(**_kwargs):
        raise ValueError("rmse shape mismatch")

    with pytest.raises(ValueError, match="rmse shape mismatch") as excinfo:
        _service_with_runner(service, broken).predict(synthetic=True)
    assert not isinstance(excinfo.value, _InvalidArgument)


def test_output_directory_keeps_only_the_newest_fields(service, monkeypatch, tmp_path):
    monkeypatch.setattr(service.config, "OUTPUT_KEEP", 2)
    svc = _service_with_runner(service, _writing_runner)
    paths = [svc.predict(synthetic=True)["output_path"] for _ in range(4)]
    out_dir = os.path.dirname(paths[-1])
    remaining = sorted(n for n in os.listdir(out_dir) if n.startswith("downscaled_"))
    assert len(remaining) == 2
    assert os.path.basename(paths[-1]) in remaining


def test_symlinked_output_root_is_accepted(service, tmp_path, monkeypatch):
    target = tmp_path / "real"
    target.mkdir()
    root = tmp_path / "linked-output"
    root.symlink_to(target)
    monkeypatch.setattr(service.config, "DEFAULT_OUTPUT_DIR", str(root))
    response = _service_with_runner(service, _writing_runner).predict(synthetic=True)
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


def test_service_admits_one_request_at_a_time(service):
    assert service.Orbit2Service._bentoml_service_kwargs["traffic"]["max_concurrency"] == 1


def _construct(service, monkeypatch, warmup):
    calls = []

    class _Runner:
        def ensure_loaded(self):
            calls.append("loaded")

    runner_module = types.ModuleType("model_runner")
    setattr(runner_module, "Orbit2Runner", _Runner)
    monkeypatch.setitem(sys.modules, "model_runner", runner_module)
    monkeypatch.setattr(service.config, "WARMUP_ON_STARTUP", warmup)
    service.Orbit2Service()
    return calls


def test_service_loads_weights_before_reporting_ready(service, monkeypatch):
    assert _construct(service, monkeypatch, True) == ["loaded"]


def test_warmup_off_defers_the_load(service, monkeypatch):
    assert _construct(service, monkeypatch, False) == []
