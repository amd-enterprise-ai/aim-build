# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Weights resolution and real-forecast cleanup. No earth2studio import."""

import base64
import os
import sys
import types

import model_runner
import numpy as np
import pytest
from errors import BadRequest


def test_ensure_loaded_delegates_to_ensure_model(monkeypatch):
    runner = model_runner.WeatherRunner()

    def _fake_ensure_model():
        return "loaded"

    monkeypatch.setattr(runner, "_ensure_model", _fake_ensure_model)
    assert runner.ensure_loaded() == "loaded"


def test_resolve_weights_dir_prefers_stormcast_weights_dir(tmp_path, monkeypatch):
    preferred = tmp_path / "preferred"
    fallback = tmp_path / "data" / "weights"
    preferred.mkdir()
    fallback.mkdir(parents=True)
    monkeypatch.setenv("STORMCAST_WEIGHTS_DIR", str(preferred))
    monkeypatch.setenv("AIM_DATA_DIR", str(tmp_path / "data"))
    assert model_runner._resolve_weights_dir() == str(preferred)


def test_resolve_weights_dir_falls_back_to_aim_data_dir(tmp_path, monkeypatch):
    weights = tmp_path / "weights"
    weights.mkdir()
    monkeypatch.setenv("STORMCAST_WEIGHTS_DIR", str(tmp_path / "missing"))
    monkeypatch.setenv("AIM_DATA_DIR", str(tmp_path))
    assert model_runner._resolve_weights_dir() == str(weights)


def test_resolve_weights_dir_none_when_unmounted(tmp_path, monkeypatch):
    monkeypatch.delenv("STORMCAST_WEIGHTS_DIR", raising=False)
    monkeypatch.setenv("AIM_DATA_DIR", str(tmp_path))
    real_isdir = os.path.isdir

    def _isdir(path):
        if path in {"/workspace/data/weights", "/workspace/weights"}:
            return False
        return real_isdir(path)

    monkeypatch.setattr(model_runner.os.path, "isdir", _isdir)
    assert model_runner._resolve_weights_dir() is None


def _install_fake_earth2studio(monkeypatch, package_cls, stormcast_cls):
    package_mod = types.ModuleType("earth2studio.models.auto.package")
    package_mod.Package = package_cls
    px_mod = types.ModuleType("earth2studio.models.px")
    px_mod.StormCast = stormcast_cls
    for name in (
        "earth2studio",
        "earth2studio.models",
        "earth2studio.models.auto",
        "earth2studio.models.auto.package",
        "earth2studio.models.px",
    ):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
    monkeypatch.setitem(sys.modules, "earth2studio.models.auto.package", package_mod)
    monkeypatch.setitem(sys.modules, "earth2studio.models.px", px_mod)


def test_load_package_uses_mounted_dir_without_hf_download(tmp_path, monkeypatch):
    weights = tmp_path / "weights"
    weights.mkdir()
    monkeypatch.setenv("STORMCAST_WEIGHTS_DIR", str(weights))
    calls = {}

    class _Package:
        def __init__(self, root, cache=None):
            calls["root"] = root
            calls["cache"] = cache

    class _StormCast:
        @staticmethod
        def load_default_package():
            raise AssertionError("mounted weights must not download the Hugging Face package")

    _install_fake_earth2studio(monkeypatch, _Package, _StormCast)
    model_runner._load_stormcast_package()
    assert calls == {"root": str(weights), "cache": False}


def test_load_package_uses_hf_default_when_unmounted(tmp_path, monkeypatch):
    monkeypatch.delenv("STORMCAST_WEIGHTS_DIR", raising=False)
    monkeypatch.setenv("AIM_DATA_DIR", str(tmp_path))
    real_isdir = os.path.isdir

    def _isdir(path):
        if path in {"/workspace/data/weights", "/workspace/weights"}:
            return False
        return real_isdir(path)

    monkeypatch.setattr(model_runner.os.path, "isdir", _isdir)
    sentinel = object()

    class _Package:
        def __init__(self, root, cache=None):
            raise AssertionError("no local package when nothing is mounted")

    class _StormCast:
        @staticmethod
        def load_default_package():
            return sentinel

    _install_fake_earth2studio(monkeypatch, _Package, _StormCast)
    assert model_runner._load_stormcast_package() is sentinel


def test_forecast_real_removes_state_file_when_conditioning_decode_fails(tmp_path, monkeypatch):
    runner = model_runner.WeatherRunner()
    runner._ensure_model = lambda: None
    state = tmp_path / "state.nc"

    def _decode(b64):
        if b64 == "state":
            state.write_bytes(b"state")
            return str(state)
        raise ValueError("bad conditioning")

    monkeypatch.setattr(model_runner, "_decode_b64_to_tempfile", _decode)
    with pytest.raises(ValueError, match="bad conditioning"):
        runner._forecast_real("state", "cond", 1, "", 0, 1, str(tmp_path / "out.nc"))
    assert not state.exists()


def test_forecast_real_closes_state_dataset_when_conditioning_load_fails(tmp_path, monkeypatch):
    runner = model_runner.WeatherRunner()
    runner._ensure_model = lambda: None
    state = tmp_path / "state.nc"
    cond = tmp_path / "cond.nc"
    state.write_bytes(b"state")
    cond.write_bytes(b"cond")

    def _decode(b64):
        return str(state if b64 == "state" else cond)

    class _Dataset:
        def __init__(self):
            self.closed = False
            self.variables = {}
            self.coords = {}

        def close(self):
            self.closed = True

    state_ds = _Dataset()

    def _load_state(_path, _names):
        return state_ds, "tensor"

    def _load_conditioning(_path, _names, _steps, _expected):
        raise ValueError("bad channels")

    monkeypatch.setattr(model_runner, "_decode_b64_to_tempfile", _decode)
    runner._load_state = _load_state
    runner._load_conditioning = _load_conditioning
    with pytest.raises(ValueError, match="bad channels"):
        runner._forecast_real("state", "cond", 1, "", 0, 1, str(tmp_path / "out.nc"))
    assert state_ds.closed is True
    assert not state.exists()
    assert not cond.exists()


class _EmptyDataset:
    variables: dict = {}
    coords: dict = {}


def test_resolve_init_time_rejects_malformed_explicit_value():
    runner = model_runner.WeatherRunner()
    with pytest.raises(BadRequest, match="valid ISO 8601"):
        runner._resolve_init_time(_EmptyDataset(), "not-a-date")


def test_resolve_init_time_falls_back_to_epoch_when_omitted():
    runner = model_runner.WeatherRunner()
    resolved = runner._resolve_init_time(_EmptyDataset(), "")
    assert resolved == np.datetime64("1970-01-01T00:00:00", "ns")


def test_coords_from_uses_loaded_model_grid_when_input_omits_latlon(monkeypatch):
    monkeypatch.setattr(model_runner, "NY", 2)
    monkeypatch.setattr(model_runner, "NX", 3)
    runner = model_runner.WeatherRunner()
    runner._model = types.SimpleNamespace(
        lat=np.arange(6, dtype="float64").reshape(2, 3),
        lon=np.arange(10, 16, dtype="float64").reshape(2, 3),
    )

    coords = runner._coords_from(_EmptyDataset())

    np.testing.assert_array_equal(coords["lat"][1], runner._model.lat)
    np.testing.assert_array_equal(coords["lon"][1], runner._model.lon)


def test_forecast_to_file_forwards_seed_to_synthetic_rollout():
    runner = model_runner.WeatherRunner()
    runner._device = "cpu"
    seen = {}

    def _forecast(steps, num_samples, seed, out_path, init_time=""):
        seen.update(
            steps=steps,
            num_samples=num_samples,
            seed=seed,
            out_path=out_path,
            init_time=init_time,
        )
        return {}

    runner._forecast_synthetic = _forecast
    runner.forecast_to_file(
        synthetic=True,
        input_netcdf_b64="",
        forecast_steps=1,
        conditioning_netcdf_b64="",
        num_samples=2,
        out_path="forecast.nc",
        seed=3,
        init_time="2024-06-01T00:00:00",
    )

    assert seen == {
        "steps": 1,
        "num_samples": 2,
        "seed": 3,
        "out_path": "forecast.nc",
        "init_time": "2024-06-01T00:00:00",
    }


def test_forecast_to_file_rejects_real_request_without_input():
    runner = model_runner.WeatherRunner()
    with pytest.raises(BadRequest, match="requires input_netcdf_b64"):
        runner.forecast_to_file(
            synthetic=False,
            input_netcdf_b64="",
            forecast_steps=1,
            conditioning_netcdf_b64="",
            num_samples=1,
            out_path="forecast.nc",
        )


def test_forecast_real_rejects_missing_conditioning_before_loading_the_model():
    runner = model_runner.WeatherRunner()
    runner._ensure_model = lambda: pytest.fail("the model must not load for a malformed request")
    with pytest.raises(BadRequest, match="conditioning_netcdf_b64 was empty"):
        runner._forecast_real("state", "", 1, "", 0, 1, "forecast.nc")


def test_decode_rejects_bad_base64():
    with pytest.raises(BadRequest, match="not valid base64"):
        model_runner._decode_b64_to_tempfile("abc")
    payload = base64.b64encode(b"netcdf-bytes").decode("ascii")
    dirty = payload[:4] + "!" + payload[4:]
    with pytest.raises(BadRequest, match="not valid base64"):
        model_runner._decode_b64_to_tempfile(dirty)


def test_lead_hours_rejects_non_finite_floats():
    with pytest.raises(BadRequest, match="whole hours"):
        model_runner._lead_hours(np.array([np.nan]))
    with pytest.raises(BadRequest, match="whole hours"):
        model_runner._lead_hours(np.array([np.inf]))


def test_load_state_rejects_unreadable_netcdf(tmp_path):
    pytest.importorskip("xarray")
    pytest.importorskip("torch")
    path = tmp_path / "state.nc"
    path.write_bytes(b"not a netcdf file")
    with pytest.raises(BadRequest, match="could not be read"):
        model_runner.WeatherRunner()._load_state(str(path), model_runner.STATE_VARS)


def test_output_budget_uses_the_stormcast_grid():
    assert model_runner.config.OUTPUT_NY == model_runner.NY
    assert model_runner.config.OUTPUT_NX == model_runner.NX
    assert model_runner.config.OUTPUT_CHANNELS == len(model_runner.OUTPUT_VARS)


def test_forecast_lock_serializes_overlapping_requests():
    import threading
    import time

    runner = model_runner.WeatherRunner()
    runner._device = "cpu"
    order = []
    started = threading.Event()

    def _forecast(steps, num_samples, seed, out_path, init_time=""):
        del init_time
        order.append(("enter", seed))
        if seed == 1:
            started.set()
            time.sleep(0.15)
        order.append(("exit", seed))
        return {}

    runner._forecast_synthetic = _forecast

    def _run(seed):
        runner.forecast_to_file(
            synthetic=True,
            input_netcdf_b64="",
            forecast_steps=1,
            conditioning_netcdf_b64="",
            num_samples=1,
            out_path="forecast.nc",
            seed=seed,
        )

    first = threading.Thread(target=_run, args=(1,))
    second = threading.Thread(target=_run, args=(2,))
    first.start()
    assert started.wait(2)
    second.start()
    first.join()
    second.join()
    assert order == [("enter", 1), ("exit", 1), ("enter", 2), ("exit", 2)]


def _use_tiny_grid(monkeypatch):
    monkeypatch.setattr(model_runner, "NY", 2)
    monkeypatch.setattr(model_runner, "NX", 3)


def _plane(value, y=2, x=3):
    return np.full((y, x), value, dtype="float32")


class _DataArray:
    """The slice of the xarray API the conditioning loader uses."""

    def __init__(self, values, dims=()):
        self.values = np.asarray(values)
        self.dims = tuple(dims)
        self.sizes = {dim: int(self.values.shape[i]) for i, dim in enumerate(self.dims)}

    def isel(self, **index):
        data = self.values
        dims = list(self.dims)
        for key, position in index.items():
            axis = dims.index(key)
            data = np.take(data, position, axis=axis)
            del dims[axis]
        return _DataArray(data, dims)


class _Dataset:
    def __init__(self, data_vars, coords=None):
        self.coords = coords or {}
        self.variables = dict(data_vars)
        self.variables.update(self.coords)
        self.dims = {}
        for array in data_vars.values():
            self.dims.update(array.sizes)
        self._vars = data_vars

    def __getitem__(self, key):
        if key in self._vars:
            return self._vars[key]
        return self.coords[key]


def _conditioning_dataset(leads, values, times=None, with_lead=True, with_time_dim=False):
    stacked = np.stack(values, axis=0)
    coords = {}
    if with_lead:
        coords["lead_time"] = _DataArray(np.asarray(leads))
        if with_time_dim:
            data = stacked[None, ...]
            dims = ("time", "lead_time", "hrrr_y", "hrrr_x")
        else:
            data = stacked
            dims = ("lead_time", "hrrr_y", "hrrr_x")
    else:
        data = stacked[0]
        dims = ("time", "hrrr_y", "hrrr_x") if with_time_dim else ("hrrr_y", "hrrr_x")
    if times is not None:
        coords["time"] = _DataArray(np.asarray(times, dtype="datetime64[ns]"))
    return _Dataset({"u10m": _DataArray(data, dims)}, coords)


def test_conditioning_series_selects_unordered_hourly_leads(monkeypatch):
    _use_tiny_grid(monkeypatch)
    leads = np.array([2, 0, 1], dtype="timedelta64[h]")
    ds = _conditioning_dataset(leads, [_plane(20), _plane(0), _plane(10)], times=["2024-01-01T00:00:00"])
    series, analysis = model_runner.conditioning_series(ds, ["u10m"], 3, np.datetime64("2024-01-01T00:00:00"))
    assert series.shape == (3, 1, 2, 3)
    assert float(series[0, 0, 0, 0]) == 0.0
    assert float(series[1, 0, 0, 0]) == 10.0
    assert float(series[2, 0, 0, 0]) == 20.0
    assert analysis == np.datetime64("2024-01-01T00:00:00", "ns")


def test_conditioning_series_rejects_duplicate_missing_and_fractional_leads(
    monkeypatch,
):
    _use_tiny_grid(monkeypatch)
    duplicate = _conditioning_dataset(
        np.array([0, 0], dtype="timedelta64[h]"),
        [_plane(1), _plane(2)],
    )
    with pytest.raises(BadRequest, match="must be unique"):
        model_runner.conditioning_series(duplicate, ["u10m"], 1, None)

    missing = _conditioning_dataset(np.array([0, 2], dtype="timedelta64[h]"), [_plane(1), _plane(2)])
    with pytest.raises(BadRequest, match="missing required leads"):
        model_runner.conditioning_series(missing, ["u10m"], 3, None)

    fractional = _conditioning_dataset(
        np.array([np.timedelta64(0, "h"), np.timedelta64(30, "m")]),
        [_plane(1), _plane(2)],
    )
    with pytest.raises(BadRequest, match="whole hours"):
        model_runner.conditioning_series(fractional, ["u10m"], 2, None)


def test_conditioning_time_must_be_one_matching_analysis_time(monkeypatch):
    _use_tiny_grid(monkeypatch)
    leads = np.array([0], dtype="timedelta64[h]")
    mismatched = _conditioning_dataset(leads, [_plane(1)], times=["2024-01-01T00:00:00"])
    with pytest.raises(BadRequest, match="does not match"):
        model_runner.conditioning_series(mismatched, ["u10m"], 1, np.datetime64("2024-01-02T00:00:00"))

    # The last stamp matches the request. A multi-valued axis is still rejected.
    both = _Dataset(
        {
            "u10m": _DataArray(
                np.zeros((2, 1, 2, 3), dtype="float32"),
                ("time", "lead_time", "hrrr_y", "hrrr_x"),
            )
        },
        coords={
            "time": _DataArray(
                np.array(
                    ["2020-01-01T00:00:00", "2024-01-01T00:00:00"],
                    dtype="datetime64[ns]",
                )
            ),
            "lead_time": _DataArray(leads),
        },
    )
    with pytest.raises(BadRequest, match="single analysis time"):
        model_runner.conditioning_series(both, ["u10m"], 1, np.datetime64("2024-01-01T00:00:00"))


def test_one_step_plane_does_not_require_hrrr_dimension_names(monkeypatch):
    _use_tiny_grid(monkeypatch)
    plane = _DataArray(_plane(4), ("y", "x"))
    series, _analysis = model_runner.conditioning_series(_Dataset({"u10m": plane}), ["u10m"], 1, None)
    assert series.shape == (1, 1, 2, 3)
    assert float(series[0, 0, 0, 0]) == 4.0
    with pytest.raises(BadRequest, match="single conditioning plane"):
        model_runner.conditioning_series(_Dataset({"u10m": plane}), ["u10m"], 2, None)


def test_legacy_plane_is_only_valid_for_one_step(monkeypatch):
    _use_tiny_grid(monkeypatch)
    legacy = _conditioning_dataset(None, [_plane(4)], with_lead=False, times=["2024-01-01T00:00:00"])
    series, _analysis = model_runner.conditioning_series(legacy, ["u10m"], 1, np.datetime64("2024-01-01T00:00:00"))
    assert series.shape == (1, 1, 2, 3)
    assert float(series[0, 0, 0, 0]) == 4.0
    with pytest.raises(BadRequest, match="single conditioning plane"):
        model_runner.conditioning_series(legacy, ["u10m"], 2, np.datetime64("2024-01-01T00:00:00"))


class _Tensor:
    def __init__(self, values):
        self._values = np.asarray(values, dtype="float32")

    @property
    def shape(self):
        return self._values.shape

    @property
    def dtype(self):
        return self._values.dtype

    def repeat(self, *reps):
        return _Tensor(np.tile(self._values, reps))

    def __getitem__(self, item):
        return _Tensor(self._values[item])

    def __setitem__(self, item, value):
        if isinstance(value, _Tensor):
            value = value._values
        self._values[item] = value

    def detach(self):
        return self

    def cpu(self):
        return self

    def float(self):
        return _Tensor(self._values.astype("float32"))

    def numpy(self):
        return np.array(self._values, copy=True)

    def view(self, *shape):
        return _Tensor(self._values.reshape(shape))

    def __add__(self, other):
        if isinstance(other, _Tensor):
            other = other._values
        return _Tensor(self._values + other)

    def __float__(self):
        return float(self._values)


class _InferenceMode:
    def __enter__(self):
        return self

    def __exit__(self, *_args):
        return False


def _install_fake_torch(monkeypatch, seeds):
    torch = types.ModuleType("torch")

    def _manual_seed(seed):
        seeds.append(int(seed))

    def _arange(n, dtype=None):
        del dtype
        return _Tensor(np.arange(n, dtype="float32"))

    def _zeros(*shape):
        return _Tensor(np.zeros(shape, dtype="float32"))

    def _ones(*shape):
        return _Tensor(np.ones(shape, dtype="float32"))

    torch.manual_seed = _manual_seed
    torch.arange = _arange
    torch.zeros = _zeros
    torch.ones = _ones
    torch.inference_mode = _InferenceMode
    torch.cuda = types.SimpleNamespace(is_available=lambda: False, manual_seed_all=lambda _seed: None)
    monkeypatch.setitem(sys.modules, "torch", torch)
    return torch


def _capture_netcdf(monkeypatch):
    captured = {}

    def _save(_path, data_vars, coords):
        captured["data_vars"] = data_vars
        captured["coords"] = coords
        name, (dims, values) = next(iter(data_vars.items()))
        return {
            "dims": {dim: int(values.shape[i]) for i, dim in enumerate(dims)},
            "variables": list(data_vars),
            "all_finite": bool(np.isfinite(values).all()),
            "first_variable": name,
        }

    monkeypatch.setattr(model_runner.data_utils, "save_netcdf", _save)
    return captured


def test_rollout_steps_each_member_and_selects_each_conditioning_lead(tmp_path, monkeypatch):
    seeds = []
    torch = _install_fake_torch(monkeypatch, seeds)
    captured = _capture_netcdf(monkeypatch)
    runner = model_runner.WeatherRunner()
    runner._device = "cpu"
    calls = []

    class _Model:
        sampler_steps = None

        def _forward(self, state, conditioning):
            calls.append((tuple(state.shape), float(conditioning[0, 0, 0, 0].detach())))
            return state + len(calls)

    runner._model = _Model()
    steps, members, y, x = 3, 2, 2, 3
    state = torch.zeros(1, len(model_runner.OUTPUT_VARS), y, x)
    conditioning = torch.zeros(steps, 4, y, x)
    for lead in range(steps):
        conditioning[lead] = 10 * (lead + 1)
    saved = runner._roll_and_save(
        state,
        conditioning,
        steps,
        {"hrrr_y": np.arange(y), "hrrr_x": np.arange(x)},
        np.datetime64("2024-01-01T00:00:00"),
        11,
        members,
        str(tmp_path / "forecast.nc"),
    )
    assert seeds == [11]
    assert calls == [
        ((1, len(model_runner.OUTPUT_VARS), y, x), 10.0 * (lead + 1))
        for lead in range(steps)
        for _member in range(members)
    ]
    assert saved["dims"] == {
        "time": 1,
        "lead_time": steps + 1,
        "sample": members,
        "hrrr_y": y,
        "hrrr_x": x,
    }
    assert saved["sample_diagnostics"]["axis_len"] == members
    assert saved["sample_diagnostics"]["members_distinct"] is True
    dims, values = captured["data_vars"]["u10m"]
    assert dims == ("time", "lead_time", "sample", "hrrr_y", "hrrr_x")
    np.testing.assert_array_equal(values[0, 0, 0], values[0, 0, 1])


def test_rollout_reports_identical_members(tmp_path, monkeypatch):
    torch = _install_fake_torch(monkeypatch, [])
    _capture_netcdf(monkeypatch)
    runner = model_runner.WeatherRunner()
    runner._device = "cpu"

    class _Model:
        sampler_steps = None

        def _forward(self, state, conditioning):
            return state

    runner._model = _Model()
    saved = runner._roll_and_save(
        torch.ones(1, len(model_runner.OUTPUT_VARS), 2, 2),
        torch.zeros(1, 2, 2, 2),
        1,
        {"hrrr_y": np.arange(2), "hrrr_x": np.arange(2)},
        np.datetime64("1970-01-01"),
        0,
        2,
        str(tmp_path / "forecast.nc"),
    )
    assert saved["sample_diagnostics"]["members_distinct"] is False
    assert saved["sample_diagnostics"]["axis_len"] == 2


def test_noise_trace_checksums_each_draw_and_restores_torch(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("STORMCAST_TRACE_NOISE", "1")
    monkeypatch.delenv("STORMCAST_CPU_NOISE", raising=False)
    torch = _install_fake_torch(monkeypatch, [])
    _capture_netcdf(monkeypatch)

    def _randn_like(inp, *args, **kwargs):
        del args, kwargs
        return _Tensor(np.full(inp.shape, 3.0, dtype="float32"))

    torch.randn_like = _randn_like
    torch.randn = _randn_like
    runner = model_runner.WeatherRunner()
    runner._device = "cpu"

    class _Model:
        sampler_steps = None

        def _forward(self, state, conditioning):
            del conditioning
            return state + torch.randn_like(state)

    runner._model = _Model()
    runner._roll_and_save(
        torch.zeros(1, len(model_runner.OUTPUT_VARS), 2, 2),
        torch.zeros(1, 2, 2, 2),
        1,
        {"hrrr_y": np.arange(2), "hrrr_x": np.arange(2)},
        np.datetime64("1970-01-01"),
        7,
        2,
        str(tmp_path / "forecast.nc"),
    )
    printed = capsys.readouterr().out
    assert "stormcast noise randn_like call=1" in printed
    assert "sha=" in printed
    assert torch.randn_like is _randn_like
    assert torch.randn is _randn_like
