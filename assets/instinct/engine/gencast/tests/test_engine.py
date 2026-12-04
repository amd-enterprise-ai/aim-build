# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Tests for the GenCast engine helpers that need no GPU, JAX or model."""

import base64
import datetime
import hashlib
import importlib.util
import os
import sys
import types
from pathlib import Path

import numpy as np
import pytest

ENGINE_SRC = Path(__file__).resolve().parents[1] / "src"

# Other assets' tests in the same run have their own config and data_utils modules.
_NAMES = ("canonical_api", "config", "data_utils", "model_runner", "scoring")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ENGINE_SRC / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_displaced = {name: sys.modules.pop(name, None) for name in _NAMES}
try:
    try:
        _load("canonical_api")
    except ImportError:
        # The engine's config imports canonical_api, which needs starlette.
        _stub = types.ModuleType("canonical_api")
        _stub.resolve_model_id = lambda default="": os.environ.get("AIM_ID") or default  # type: ignore[attr-defined]
        sys.modules["canonical_api"] = _stub
    config = _load("config")
    data_utils = _load("data_utils")
    model_runner = _load("model_runner")
    scoring = _load("scoring")
finally:
    for _name, _original in _displaced.items():
        if _original is None:
            sys.modules.pop(_name, None)
        else:
            sys.modules[_name] = _original


def _md5_b64(data):
    return base64.b64encode(hashlib.md5(data).digest()).decode("ascii")  # noqa: S324 -- GCS publishes MD5


@pytest.fixture
def cache(tmp_path, monkeypatch):
    """A cache directory, a table with one pinned file, and a fake download that writes the good bytes."""
    good = b"pinned checkpoint bytes"
    table = {"ckpt.npz": ("gencast/params/ckpt.npz", "1", _md5_b64(good), len(good))}
    calls = []

    def fake_download(object_path, generation, md5, size, dest):
        calls.append(dest)
        Path(dest).write_bytes(good)

    monkeypatch.setattr(config, "WEIGHTS_DIR", "")
    monkeypatch.setattr(config, "weights_candidates", lambda name: [])
    monkeypatch.setattr(config, "download_dir", lambda: str(tmp_path))
    monkeypatch.setattr(config, "local_name", lambda name: name)
    monkeypatch.setattr(model_runner, "_download", fake_download)
    return types.SimpleNamespace(dir=tmp_path, table=table, good=good, calls=calls)


def test_cached_file_with_the_pinned_md5_is_reused(cache):
    (cache.dir / "ckpt.npz").write_bytes(cache.good)
    assert model_runner.resolve_file("ckpt.npz", cache.table) == str(cache.dir / "ckpt.npz")
    assert cache.calls == []


def test_cached_file_of_the_right_size_but_wrong_md5_is_downloaded_again(cache):
    (cache.dir / "ckpt.npz").write_bytes(b"x" * len(cache.good))
    path = model_runner.resolve_file("ckpt.npz", cache.table)
    assert cache.calls == [path]
    assert Path(path).read_bytes() == cache.good


def test_corrupt_cached_file_counts_as_missing_without_download(cache):
    (cache.dir / "ckpt.npz").write_bytes(b"x" * len(cache.good))
    assert model_runner.resolve_file("ckpt.npz", cache.table, download=False) is None
    assert cache.calls == []


SST = data_utils.MASKED_VARIABLE


def _sst(land, members=2, leads=3, value=290.0):
    """Sea-surface temperature, (member, lead, lat, lon), finite over the sea and NaN over land."""
    a = np.full((members, leads) + land.shape, value, dtype=np.float32)
    a[..., land] = np.nan
    return a


@pytest.fixture
def land():
    mask = np.zeros((4, 5), dtype=bool)
    mask[1:3, 2:4] = True
    return mask


def test_all_finite_with_sea_finite_and_land_masked(land):
    fields = {SST: _sst(land), "2m_temperature": np.ones((2, 3, 4, 5), dtype=np.float32)}
    assert data_utils.fields_all_finite(fields, land)
    assert data_utils.fields_all_finite(fields)


def test_all_nan_sea_surface_temperature_is_not_finite(land):
    sst = np.full((2, 3) + land.shape, np.nan, dtype=np.float32)
    assert not data_utils.fields_all_finite({SST: sst}, land)
    # Without the initial condition's mask, a mask covering the whole grid does not count as finite.
    assert not data_utils.fields_all_finite({SST: sst})


def test_non_finite_sea_point_in_a_later_member_or_lead_is_caught(land):
    sst = _sst(land)
    sst[1, 2, 0, 0] = np.inf
    assert not data_utils.fields_all_finite({SST: sst}, land)


def test_land_point_that_is_finite_breaks_the_masking(land):
    sst = _sst(land)
    sst[0, 1, 1, 2] = 280.0
    assert not data_utils.fields_all_finite({SST: sst}, land)


def test_any_non_finite_value_in_another_field_is_caught(land):
    t2m = np.ones((2, 3, 4, 5), dtype=np.float32)
    t2m[0, 0, 0, 0] = np.nan
    assert not data_utils.fields_all_finite({SST: _sst(land), "2m_temperature": t2m}, land)


def test_scorable_names_keep_only_held_variables_and_levels():
    names = ["2m_temperature", "mean_sea_level_pressure", "temperature_850", "temperature_500", "geopotential_500"]
    got = data_utils.scorable_names(names, {"2m_temperature", "temperature"}, np.array([500]))
    assert got == ["2m_temperature", "temperature_500"]


def test_scorable_names_with_no_levels_keep_surface_names_only():
    got = data_utils.scorable_names(["2m_temperature", "temperature_850"], {"2m_temperature", "temperature"}, [])
    assert got == ["2m_temperature"]


def _initial_condition(xr, with_precipitation):
    dims = ("batch", "time", "lat", "lon")
    shape = (1, 2, 4, 5)
    sst = np.full(shape, 290.0, dtype=np.float32)
    sst[0, :, 1, 2] = np.nan  # land at both times
    sst[0, 0, 3, 4] = np.nan  # not finite at one input time only
    data = {"2m_temperature": (dims, np.ones(shape, dtype=np.float32)), SST: (dims, sst)}
    if with_precipitation:
        data[data_utils.PRECIPITATION_VARIABLE] = (dims, np.zeros(shape, dtype=np.float32))
    return xr.Dataset(data, coords={"lat": np.linspace(-90, 90, 4), "lon": np.linspace(0, 288, 5)})


def test_precipitation_placeholder_is_added_with_the_surface_shape():
    xr = pytest.importorskip("xarray")
    out = data_utils.with_precipitation_placeholder(_initial_condition(xr, with_precipitation=False))
    tp = out[data_utils.PRECIPITATION_VARIABLE]
    assert tp.dims == out["2m_temperature"].dims
    assert np.isnan(tp.values).all()


def test_precipitation_in_the_input_is_kept():
    xr = pytest.importorskip("xarray")
    ds = _initial_condition(xr, with_precipitation=True)
    out = data_utils.with_precipitation_placeholder(ds)
    assert (out[data_utils.PRECIPITATION_VARIABLE].values == 0).all()


def test_land_mask_counts_points_not_finite_at_any_input_time():
    xr = pytest.importorskip("xarray")
    mask = data_utils.land_mask(_initial_condition(xr, with_precipitation=True))
    assert mask.shape == (4, 5)
    assert mask[1, 2] and mask[3, 4]
    assert mask.sum() == 2


def _gencast_input(xr, hours, drop=()):
    """A tiny input in the GenCast example layout: every variable the model reads, at ``hours`` after 2019-03-29T00."""
    n_t, n_lev, n_lat, n_lon = len(hours), 2, 3, 4
    start = np.datetime64("2019-03-29T00:00", "ns")
    data = {}
    for name in data_utils.OUTPUT_VARIABLES:
        if name in drop:
            continue
        if name in data_utils.ATMOSPHERIC_VARIABLES:
            data[name] = (("batch", "time", "level", "lat", "lon"), np.ones((1, n_t, n_lev, n_lat, n_lon), np.float32))
        else:
            data[name] = (("batch", "time", "lat", "lon"), np.ones((1, n_t, n_lat, n_lon), np.float32))
    for name in ("geopotential_at_surface", "land_sea_mask"):
        if name not in drop:
            data[name] = (("lat", "lon"), np.zeros((n_lat, n_lon), np.float32))
    coords = {
        "time": np.array(hours, dtype="timedelta64[h]").astype("timedelta64[ns]"),
        "datetime": (("batch", "time"), (start + np.array(hours, dtype="timedelta64[h]"))[None, :]),
        "level": np.array([500, 850], np.int32),
        "lat": np.linspace(-90, 90, n_lat),
        "lon": np.linspace(0, 270, n_lon),
    }
    return xr.Dataset(data, coords=coords)


def test_initial_condition_from_descending_times_pairs_the_right_fields():
    xr = pytest.importorskip("xarray")
    ds = _gencast_input(xr, [24, 12, 0])
    picked, when = data_utils.select_initial_condition(ds)
    assert when == datetime.datetime(2019, 3, 30, 0)
    assert data_utils.file_times(picked) == [datetime.datetime(2019, 3, 29, 12), datetime.datetime(2019, 3, 30, 0)]


def test_missing_variables_names_what_the_model_reads():
    xr = pytest.importorskip("xarray")
    assert data_utils.missing_variables(_gencast_input(xr, [0, 12])) == []
    assert data_utils.missing_variables(_gencast_input(xr, [0, 12], drop=("specific_humidity",))) == [
        "specific_humidity"
    ]
    # Precipitation is not read; a placeholder stands in for it.
    assert data_utils.missing_variables(_gencast_input(xr, [0, 12], drop=(data_utils.PRECIPITATION_VARIABLE,))) == []


def test_warmup_input_skips_a_file_that_lacks_a_variable(tmp_path):
    xr = pytest.importorskip("xarray")
    _gencast_input(xr, [0, 12], drop=("specific_humidity",)).to_netcdf(tmp_path / "a_incomplete.nc")
    _gencast_input(xr, [0, 12]).to_netcdf(tmp_path / "b_complete.nc")
    assert model_runner._first_input(str(tmp_path)) == str(tmp_path / "b_complete.nc")


def test_warmup_input_is_none_when_no_file_qualifies(tmp_path):
    xr = pytest.importorskip("xarray")
    _gencast_input(xr, [0, 12], drop=("temperature",)).to_netcdf(tmp_path / "only.nc")
    assert model_runner._first_input(str(tmp_path)) is None


def test_output_grid_follows_the_checkpoint():
    assert config.grid_for("GenCast 0p25deg Operational <2022.npz") == (721, 1440)
    assert config.grid_for("GenCast 1p0deg Mini <2019.npz") == (181, 360)
