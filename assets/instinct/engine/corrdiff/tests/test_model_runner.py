# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Model assembly and request handling. No earth2studio import."""

import base64
import sys
import types

import model_runner
import numpy as np
import pytest
import taiwan_metadata
from errors import BadRequest


def test_ensure_loaded_delegates_to_ensure_model(monkeypatch):
    runner = model_runner.WeatherRunner()
    monkeypatch.setattr(runner, "_ensure_model", lambda: "loaded")
    assert runner.ensure_loaded() == "loaded"


def _install_fake_modules(monkeypatch, **classes):
    paths = {
        "CorrDiffTaiwan": "earth2studio.models.dx",
        "EDMPrecondSR": "physicsnemo.diffusion.preconditioners.legacy",
        "UNet": "physicsnemo.models.diffusion_unets",
    }
    for cls_name, path in paths.items():
        module = types.ModuleType(path)
        setattr(module, cls_name, classes[cls_name])
        monkeypatch.setitem(sys.modules, path, module)


def test_build_model_uses_the_checkpoints_and_public_metadata(tmp_path, monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.setattr(torch._dynamo.config, "cache_size_limit", torch._dynamo.config.cache_size_limit)
    monkeypatch.setattr(model_runner.checkpoints, "resolve", lambda cache_dir: str(tmp_path))
    loaded = []

    class _Net:
        @classmethod
        def from_checkpoint(cls, path, override_args=None):
            loaded.append((cls.__name__, path, override_args))
            return cls()

        def eval(self):
            return self

        def to(self, memory_format=None):
            self.memory_format = memory_format
            return self

    class EDMPrecondSR(_Net):
        pass

    class UNet(_Net):
        pass

    class CorrDiffTaiwan:
        def __init__(self, *args):
            self.args = args

    _install_fake_modules(monkeypatch, CorrDiffTaiwan=CorrDiffTaiwan, EDMPrecondSR=EDMPrecondSR, UNet=UNet)
    model = model_runner._build_model()
    assert loaded == [
        ("EDMPrecondSR", str(tmp_path / "diffusion.mdlus"), {"use_apex_gn": False}),
        ("UNet", str(tmp_path / "regression.mdlus"), {"use_apex_gn": False}),
    ]
    residual, regression, in_center, in_scale, out_center, out_scale, lat, lon = model.args
    assert isinstance(residual, EDMPrecondSR) and isinstance(regression, UNet)
    assert residual.use_fp16 and not residual.profile_mode
    assert residual.memory_format is torch.channels_last
    assert in_center.shape == in_scale.shape == (12, 1, 1)
    assert out_center.shape == out_scale.shape == (4, 1, 1)
    assert torch.allclose(in_scale.flatten(), torch.tensor(taiwan_metadata.INPUT_SCALE))
    assert torch.allclose(out_center.flatten(), torch.tensor(taiwan_metadata.OUTPUT_CENTER))
    assert lat.shape == lon.shape == (450, 450)
    assert torch._dynamo.config.cache_size_limit == 264


def test_resolve_init_time_rejects_malformed_explicit_value():
    runner = model_runner.WeatherRunner()
    with pytest.raises(BadRequest, match="init_time must be a valid ISO 8601"):
        runner._resolve_init_time(None, "not-a-date")


def test_resolve_init_time_accepts_explicit_value():
    runner = model_runner.WeatherRunner()
    resolved = runner._resolve_init_time(None, "2026-09-22T00:00:00")
    assert resolved == np.datetime64("2026-09-22T00:00:00", "ns")


def test_resolve_init_time_falls_back_to_epoch_when_omitted():
    runner = model_runner.WeatherRunner()
    assert runner._resolve_init_time(None, "") == np.datetime64("1970-01-01T00:00:00", "ns")


@pytest.mark.parametrize("init_time", ["NaT", "nat"])
def test_resolve_init_time_rejects_not_a_time(init_time):
    runner = model_runner.WeatherRunner()
    with pytest.raises(BadRequest, match="init_time must be a valid ISO 8601"):
        runner._resolve_init_time(None, init_time)


def test_resolve_init_time_skips_a_missing_input_time():
    xr = pytest.importorskip("xarray")
    runner = model_runner.WeatherRunner()
    ds = xr.Dataset(coords={"time": [np.datetime64("NaT", "ns")]})
    assert runner._resolve_init_time(ds, "") == np.datetime64("1970-01-01T00:00:00", "ns")


def _input_dataset(lat=None, lon=None):
    xr = pytest.importorskip("xarray")
    want_lat, want_lon = model_runner._input_grid()
    lat = want_lat if lat is None else lat
    lon = want_lon if lon is None else lon
    field = np.add.outer(lat, lon / 1000.0).astype("float32")
    variables = {name: (("lat", "lon"), field + i) for i, name in enumerate(model_runner.INPUT_VARS)}
    return xr.Dataset(variables, coords={"lat": lat, "lon": lon})


def _b64(ds, tmp_path):
    path = tmp_path / "input.nc"
    ds.to_netcdf(path)
    return base64.b64encode(path.read_bytes()).decode()


@pytest.mark.parametrize(
    "layout",
    [
        lambda ds: ds,
        lambda ds: ds.isel(lat=slice(None, None, -1)),
        lambda ds: ds.transpose("lon", "lat"),
        lambda ds: ds.expand_dims("time"),
    ],
    ids=["as-is", "descending-lat", "lon-before-lat", "length-1-time"],
)
def test_coarse_from_netcdf_puts_the_input_on_the_model_grid(tmp_path, layout):
    ds = _input_dataset()
    expected = np.stack([ds[name].values for name in model_runner.INPUT_VARS])
    arr, _ = model_runner.WeatherRunner()._coarse_from_netcdf_b64(_b64(layout(ds), tmp_path))
    assert arr.shape == (12, model_runner.IN_NY, model_runner.IN_NX)
    np.testing.assert_array_equal(arr, expected)


@pytest.mark.parametrize(
    ("lat", "lon"),
    [
        (np.linspace(90, -90, 181), np.linspace(0, 360, 360, endpoint=False)),
        (model_runner._input_grid()[0] + 0.5, None),
        (model_runner._input_grid()[0][:-1], None),
    ],
    ids=["global-grid", "shifted-lat", "missing-row"],
)
def test_coarse_from_netcdf_rejects_input_off_the_model_grid(tmp_path, lat, lon):
    ds = _input_dataset(lat=lat, lon=lon)
    with pytest.raises(BadRequest, match="not on CorrDiff's 36x40 input grid"):
        model_runner.WeatherRunner()._coarse_from_netcdf_b64(_b64(ds, tmp_path))


@pytest.mark.parametrize(
    ("replacement", "match"),
    [
        ((("lat", "lon"), np.full((36, 40), "abc")), "must be numeric"),
        ((("y", "x"), np.ones((10, 10), "float32")), "needs lat and lon dimensions"),
        ((("time", "lat", "lon"), np.ones((2, 36, 40), "float32")), "not length 1"),
    ],
    ids=["text", "no-lat-lon", "two-times"],
)
def test_coarse_from_netcdf_rejects_an_unusable_variable(tmp_path, replacement, match):
    ds = _input_dataset()
    ds["tcwv"] = replacement
    with pytest.raises(BadRequest, match=match):
        model_runner.WeatherRunner()._coarse_from_netcdf_b64(_b64(ds, tmp_path))


def _fake_forward(seen):
    def _run(coarse, num_samples, seed):
        seen.update(shape=coarse.shape, num_samples=num_samples, seed=seed)
        arr = np.zeros((num_samples, 4, 6, 6), dtype="float32")
        return arr, np.zeros((6, 6)), np.zeros((6, 6))

    return _run


def test_forecast_to_file_forwards_num_samples_and_seed(monkeypatch):
    runner = model_runner.WeatherRunner()
    seen = {}
    monkeypatch.setattr(runner, "_run_forward", _fake_forward(seen))
    saved = {}

    def _save(out_path, data_vars, coords):
        saved.update(out_path=out_path, coords=coords)
        return {"dims": {}, "variables": list(data_vars), "all_finite": True}

    monkeypatch.setattr(model_runner.data_utils, "save_netcdf", _save)
    result = runner.forecast_to_file(synthetic=True, num_samples=3, out_path="forecast.nc", seed=5)
    assert seen == {"shape": (12, model_runner.IN_NY, model_runner.IN_NX), "num_samples": 3, "seed": 5}
    assert saved["out_path"] == "forecast.nc"
    assert "lat" in saved["coords"] and "lon" in saved["coords"]
    assert result["sample_diagnostics"]["axis_len"] == 3


@pytest.mark.parametrize("num_samples", [0, model_runner.config.MAX_NUM_SAMPLES + 1])
def test_forecast_to_file_rejects_ensemble_size_before_forward(monkeypatch, num_samples):
    runner = model_runner.WeatherRunner()
    monkeypatch.setattr(runner, "_run_forward", lambda *a: pytest.fail("forward must not run"))
    with pytest.raises(BadRequest, match="num_samples must be in"):
        runner.forecast_to_file(synthetic=True, num_samples=num_samples, out_path="forecast.nc")


def test_forecast_to_file_rejects_negative_seed_before_forward(monkeypatch):
    runner = model_runner.WeatherRunner()
    monkeypatch.setattr(runner, "_run_forward", lambda *a: pytest.fail("forward must not run"))
    with pytest.raises(BadRequest, match="seed must be in"):
        runner.forecast_to_file(synthetic=True, num_samples=2, out_path="forecast.nc", seed=-1)


def test_forecast_to_file_rejects_real_request_without_input(monkeypatch):
    runner = model_runner.WeatherRunner()
    monkeypatch.setattr(runner, "_run_forward", lambda *a: pytest.fail("forward must not run"))
    with pytest.raises(BadRequest, match="requires input_netcdf_b64"):
        runner.forecast_to_file(synthetic=False, num_samples=1, out_path="forecast.nc")


def test_coarse_from_netcdf_rejects_unreadable_payload():
    pytest.importorskip("xarray")
    runner = model_runner.WeatherRunner()
    with pytest.raises(BadRequest, match="could not be read as NetCDF"):
        runner._coarse_from_netcdf_b64(model_runner.base64.b64encode(b"not a netcdf file").decode())


def test_coarse_from_netcdf_rejects_bad_base64():
    pytest.importorskip("xarray")
    runner = model_runner.WeatherRunner()
    with pytest.raises(BadRequest, match="not valid base64"):
        runner._coarse_from_netcdf_b64("abc")


def test_run_forward_sets_request_knobs_on_shared_model(monkeypatch):
    torch = pytest.importorskip("torch")
    runner = model_runner.WeatherRunner()
    runner._device = "cpu"

    class _Model:
        out_lat = torch.zeros((6, 6))
        out_lon = torch.zeros((6, 6))

        def _forward(self, x):
            self.seen = (self.number_of_samples, self.seed, tuple(x.shape))
            return torch.zeros((self.number_of_samples, 4, 6, 6))

    model = _Model()
    runner._model = model
    arr, lat2d, _ = runner._run_forward(np.zeros((12, 36, 40), dtype="float32"), 2, 9)
    assert model.seen == (2, 9, (12, 36, 40))
    assert arr.shape == (2, 4, 6, 6)
    assert lat2d.shape == (6, 6)
