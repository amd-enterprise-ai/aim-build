# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Service wiring — importing service.py is cheap (the runner, and therefore torch,
is only imported when a service instance is constructed). Skipped when bentoml is
not installed. The NetCDF round-trip test also needs xarray."""

import base64
import inspect
import pathlib
import types

import pytest

pytest.importorskip("bentoml")


def _raw_predict():
    """The unwrapped ``predict`` function (bypasses the @bentoml.api wrapper) so a
    unit test can drive it with a fake ``self`` and no real model load."""
    import service

    inner = getattr(service.Orbit2Service, "inner", service.Orbit2Service)
    return getattr(inner.predict, "func", inner.predict)


def test_service_imports_and_exposes_class():
    import service

    assert hasattr(service, "Orbit2Service")
    svc = service.Orbit2Service
    inner = getattr(svc, "inner", svc)
    assert "predict" in getattr(svc, "apis", {}) or hasattr(inner, "predict")


def test_predict_signature_is_the_deterministic_diagnostic_shape():
    sig = inspect.signature(_raw_predict())
    assert sig.parameters["synthetic"].default is False
    assert sig.parameters["input_netcdf_b64"].default == ""
    # Inline-bytes delivery is opt-in: the default keeps the path-only shape.
    assert sig.parameters["return_data_base64"].default is False
    # ORBIT-2 has no roll-out and no ensemble, so these fields must NOT exist —
    # accepting them would advertise behaviour the model does not have.
    assert "forecast_steps" not in sig.parameters
    assert "num_samples" not in sig.parameters
    assert "conditioning_netcdf_b64" not in sig.parameters


_OUTPUT_BYTES = b"orbit2 test output"


def _runner_extras(synthetic_input):
    return {
        "device": "cpu",
        "synthetic_input": synthetic_input,
        "input_grid": {"lat": 6, "lon": 12, "resolution_deg": 30.0, "resolution_km": 3330},
        "tiling": {"div": 1, "tiles": 1, "tile_shape": [6, 12], "overlap": 0},
        "pos_embed_interpolated": True,
    }


class _BytesWritingRunner:
    """Fake runner: writes fixed bytes where the NetCDF would go and returns the
    uniform result dict, so the service wiring runs without xarray."""

    def __init__(self, synthetic_input=True):
        self._synthetic = synthetic_input

    def downscale_to_file(self, out_path, synthetic=False, input_netcdf_b64="", **_kw):
        with open(out_path, "wb") as fh:
            fh.write(_OUTPUT_BYTES)
        return {
            "dims": {"lat": 6, "lon": 12},
            "variables": ["total_precipitation_24hr"],
            "all_finite": True,
            **_runner_extras(self._synthetic),
        }


class _FileWritingRunner:
    """Fake runner: writes a real (tiny) NetCDF through the shared save_netcdf and
    returns the uniform result dict — no torch, no weights, no model load."""

    def __init__(self, synthetic_input=True):
        self._synthetic = synthetic_input

    def downscale_to_file(self, out_path, synthetic=False, input_netcdf_b64="", **_kw):
        import data_utils
        import model_runner as mr
        import numpy as np

        lat, lon = mr.model_grid(30.0)  # 6 x 12
        data_vars = {
            "total_precipitation_24hr": (
                ("lat", "lon"),
                np.ones((lat.size, lon.size), dtype="float32"),
                {"units": "mm/day"},
            )
        }
        res = data_utils.save_netcdf(out_path, data_vars, {"lat": lat, "lon": lon})
        res.update(_runner_extras(self._synthetic))
        return res


def _fake_service(runner_cls=_BytesWritingRunner, **kw):
    return types.SimpleNamespace(_runner=runner_cls(**kw))


def test_predict_default_mode_returns_path_not_base64(tmp_path, monkeypatch):
    monkeypatch.setattr(service_module().config, "DEFAULT_OUTPUT_DIR", str(tmp_path))
    resp = _raw_predict()(_fake_service(), synthetic=True)
    assert "data_base64" not in resp
    assert pathlib.Path(resp["output_path"]).read_bytes() == _OUTPUT_BYTES
    assert resp["output_format"] == "netcdf"
    assert resp["all_finite"] is True
    assert resp["dims"] == {"lat": 6, "lon": 12}
    assert resp["variables"] == ["total_precipitation_24hr"]
    assert resp["synthetic_input"] is True
    assert set(resp["optimizations"]) == {"autocast", "compile"}
    # The resolved device is echoed so a CPU fallback is visible, never silent.
    assert resp["device"] == "cpu"
    # ...and so is the tile decomposition that served the request, plus whether the
    # learned pos_embed had to be resampled. Both are reported, never inferred.
    assert resp["tiling"] == {"div": 1, "tiles": 1, "tile_shape": [6, 12], "overlap": 0}
    assert resp["pos_embed_interpolated"] is True


def test_predict_rejects_output_escape_before_creating_directories(tmp_path, monkeypatch):
    def mkdir(*args, **kwargs):
        raise AssertionError("mkdir must not run")

    from bentoml.exceptions import InvalidArgument

    monkeypatch.setattr(service_module().os, "makedirs", mkdir)
    with pytest.raises(InvalidArgument, match="outside allowed roots"):
        _raw_predict()(_fake_service(), synthetic=True, output_dir="/etc")


def service_module():
    import service

    return service


def test_predict_base64_mode_returns_the_output_file_bytes(tmp_path, monkeypatch):
    monkeypatch.setattr(service_module().config, "DEFAULT_OUTPUT_DIR", str(tmp_path))
    resp = _raw_predict()(_fake_service(), synthetic=True, return_data_base64=True)
    assert resp["output_path"]  # additive: the path is still there
    assert resp["dims"] == {"lat": 6, "lon": 12}
    assert base64.b64decode(resp["data_base64"]) == _OUTPUT_BYTES
    assert pathlib.Path(resp["output_path"]).read_bytes() == _OUTPUT_BYTES


def test_predict_base64_mode_returns_decodable_netcdf(tmp_path, monkeypatch):
    xr = pytest.importorskip("xarray")

    monkeypatch.setattr(service_module().config, "DEFAULT_OUTPUT_DIR", str(tmp_path))
    resp = _raw_predict()(_fake_service(_FileWritingRunner), synthetic=True, return_data_base64=True)
    decoded = base64.b64decode(resp["data_base64"])
    with open(resp["output_path"], "rb") as fh:
        assert decoded == fh.read()
    roundtrip = tmp_path / "roundtrip.nc"
    roundtrip.write_bytes(decoded)
    with xr.open_dataset(roundtrip) as ds:
        assert dict(ds.sizes) == {"lat": 6, "lon": 12}
        assert "total_precipitation_24hr" in ds.data_vars


def test_predict_rejects_conflicting_modes_before_creating_output(tmp_path, monkeypatch):
    def mkdir(*args, **kwargs):
        raise AssertionError("mkdir must not run")

    monkeypatch.setattr(service_module().os, "makedirs", mkdir)
    from bentoml.exceptions import InvalidArgument

    with pytest.raises(InvalidArgument, match="conflicting inference modes"):
        _raw_predict()(_fake_service(), synthetic=True, input_netcdf_b64="Zm9v")


def test_predict_rejects_empty_body_before_creating_output(tmp_path, monkeypatch):
    def mkdir(*args, **kwargs):
        raise AssertionError("mkdir must not run")

    from bentoml.exceptions import InvalidArgument

    monkeypatch.setattr(service_module().os, "makedirs", mkdir)
    with pytest.raises(InvalidArgument, match="no input"):
        _raw_predict()(_fake_service())
    assert not any(tmp_path.iterdir())


def test_real_payload_reports_synthetic_input_false(tmp_path, monkeypatch):
    monkeypatch.setattr(service_module().config, "DEFAULT_OUTPUT_DIR", str(tmp_path))
    resp = _raw_predict()(
        _fake_service(synthetic_input=False),
        synthetic=False,
        input_netcdf_b64="Zm9v",
    )
    assert resp["synthetic_input"] is False


def test_bentofile_names_service_class():
    import yaml

    bf = pathlib.Path(__file__).parents[1] / "bentofile.yaml"
    assert yaml.safe_load(bf.read_text())["service"] == "src.service:Orbit2Service"
