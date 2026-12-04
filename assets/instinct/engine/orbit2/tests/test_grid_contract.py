# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""CPU grid + variable contract for ORBIT-2 — pure numpy, no torch import.

This is the cheap gate that catches a mis-shaped grid or a mis-ordered variable
list before any GPU time. It pins three things the model is unforgiving about:
the 23-variable input order (it sizes the per-variable patch embeddings), the
pole-exclusive ascending grid, and the fixed 4x magnification.
"""

import base64
import os
import pathlib
import socket
import sys
import threading
import time
import types

import data_utils
import model_runner as mr
import numpy as np
import pytest
from errors import BadRequest


def test_variable_sets():
    # Upstream's default_vars for the global fine-tune (dataset ERA5-IMERG-FUSED):
    # 23 inputs, 1 output. Order is load-bearing — token_embeds is one PatchEmbed
    # per default variable, so a reordering silently misroutes trained weights.
    assert len(mr.DEFAULT_VARS) == 23
    assert mr.IN_VARIABLES == mr.DEFAULT_VARS
    assert mr.DEFAULT_VARS[:4] == ("land_sea_mask", "orography", "lattitude", "landcover")
    assert mr.DEFAULT_VARS[-1] == "volumetric_soil_water_layer_1"
    assert mr.OUT_VARIABLES == ("total_precipitation_24hr",)


def test_output_set_is_subset_of_input_set_and_statics_present():
    # find_var_index() looks every OUTPUT variable up in the input list and then
    # appends the four static fields, so both must hold or the model raises.
    assert set(mr.OUT_VARIABLES) <= set(mr.IN_VARIABLES)
    assert set(mr.STATIC_VARS) <= set(mr.IN_VARIABLES)
    assert mr.STATIC_VARS == ("land_sea_mask", "orography", "lattitude", "landcover")


def test_model_grid_is_pole_exclusive_ascending():
    lat, lon = mr.model_grid(0.25)
    # Must reproduce upstream's shipped 0.25 deg static arrays exactly.
    assert (lat.size, lon.size) == (720, 1440)
    assert lat[0] == -90.0 and lat[-1] == 89.75
    assert lon[0] == 0.0 and lon[-1] == 359.75
    lat1, lon1 = mr.model_grid(1.0)
    assert (lat1.size, lon1.size) == (180, 360)
    assert lat1[0] == -90.0 and lat1[-1] == 89.0


def test_pack_synthetic_grid_adapts_onto_the_model_grid():
    # The synthetic grid is ERA5-convention (pole-INCLUSIVE, descending); the model
    # is pole-exclusive ascending. The adapter must land exactly on model_grid.
    for res in (1.0, 0.25, 2.0):
        pack_lat, pack_lon = data_utils.make_latlon(res)
        assert pack_lat[0] > pack_lat[-1]  # descending, as documented
        flip, drop, lat_model = mr.Orbit2Runner._grid_ops(pack_lat)
        assert flip is True
        assert drop is (pack_lat.size % 2 == 1)
        expected_lat, expected_lon = mr.model_grid(res)
        assert np.allclose(lat_model, expected_lat)
        assert np.allclose(pack_lon, expected_lon)


def test_grid_ops_preserve_field_orientation():
    # A field that ascends with the (descending) pack latitude must end up
    # descending with the (ascending) model latitude — i.e. rows really are flipped.
    pack_lat, pack_lon = data_utils.make_latlon(2.0)
    field = np.arange(pack_lat.size, dtype="float64")[:, None] * np.ones((1, pack_lon.size))
    flip, drop, lat_model = mr.Orbit2Runner._grid_ops(pack_lat)
    adapted = mr.Orbit2Runner._apply_grid_ops(field, flip, drop)
    assert adapted.shape == (lat_model.size, pack_lon.size)
    assert adapted[0, 0] == pack_lat.size - 1  # the old south pole is now row 0
    assert adapted[-1, 0] == 1.0  # the +90 row was dropped, leaving row index 1


def test_grid_ops_reject_an_odd_longitude_count():
    # patch_size=2 divides both axes; an odd longitude count cannot be fixed by
    # dropping a pole row, so it must fail loudly rather than silently truncate.
    lat = mr.model_grid(2.0)[0]
    bad = np.zeros((lat.size, 181))
    flip, drop, _ = mr.Orbit2Runner._grid_ops(lat)
    try:
        mr.Orbit2Runner._apply_grid_ops(bad, flip, drop)
    except ValueError as exc:
        assert "patch size" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("an odd longitude count must be rejected")


def test_token_count_and_output_grid_arithmetic():
    # Sequence length grows with the grid: (720/2)*(1440/2) = 259,200 tokens at the
    # native 0.25 deg grid vs 16,200 at 1.0 deg.
    def tokens(res):
        lat, lon = mr.model_grid(res)
        return (lat.size // mr.PATCH_SIZE) * (lon.size // mr.PATCH_SIZE)

    assert tokens(1.0) == 16_200
    assert tokens(0.25) == 259_200
    assert tokens(0.25) == 16 * tokens(1.0)
    # Fixed 4x magnification: the output grid of a 1.0 deg input is the 0.25 deg grid.
    in_lat, in_lon = mr.model_grid(1.0)
    out_lat, out_lon = mr.model_grid(1.0 / mr.SUPERRES_MAG)
    assert (out_lat.size, out_lon.size) == (in_lat.size * 4, in_lon.size * 4)
    assert (out_lat.size, out_lon.size) == (720, 1440)


def test_save_netcdf_round_trip_on_the_model_grid():
    import tempfile

    xr = pytest.importorskip("xarray")

    lat, lon = mr.model_grid(30.0)  # 6 x 12 — tiny, same code path
    values = np.ones((lat.size, lon.size), dtype="float32")
    data_vars = {"total_precipitation_24hr": (("lat", "lon"), values, {"units": "mm/day"})}
    with tempfile.NamedTemporaryFile(suffix=".nc") as fh:
        envelope = data_utils.save_netcdf(fh.name, data_vars, {"lat": lat, "lon": lon})
        assert envelope["dims"] == {"lat": 6, "lon": 12}
        assert envelope["variables"] == ["total_precipitation_24hr"]
        assert envelope["all_finite"] is True
        with xr.open_dataset(fh.name) as ds:
            # Units ride along as a variable attribute (the output is expm1 of the
            # model's log1p(mm/day) prediction).
            assert ds["total_precipitation_24hr"].attrs["units"] == "mm/day"


def test_normalization_families():
    # Precipitation uses upstream's LogTransform, not mean/std: metres -> mm,
    # drizzle at or below 0.25 mm/day suppressed to 0, then log1p.
    runner = mr.Orbit2Runner.__new__(mr.Orbit2Runner)  # no torch/device needed
    runner._stats = ({"2m_temperature": 280.0}, {"2m_temperature": 20.0})
    precip = runner._normalize("total_precipitation_24hr", np.array([0.0, 0.0002, 0.010]))
    assert precip[0] == 0.0
    assert precip[1] == 0.0  # 0.2 mm/day is below the 0.25 threshold
    assert np.isclose(precip[2], np.log1p(10.0))
    assert mr.PRECIP_VARS == ("total_precipitation_24hr",)
    # Everything else is the scalar (x - mean) / std.
    temp = runner._normalize("2m_temperature", np.array([300.0]))
    assert np.isclose(temp[0], 1.0)
    # And the precipitation output is inverted analytically back to mm/day.
    assert np.allclose(mr.Orbit2Runner._denormalize_precip(np.log1p(np.array([0.0, 7.5]))), [0.0, 7.5])
    # Negative log-space predictions must not become negative mm/day.
    assert np.allclose(mr.Orbit2Runner._denormalize_precip(np.array([-1.0, 0.0])), [0.0, 0.0])


def test_serving_config_key_includes_resolution():
    tile = (184, 368)
    assert mr.Orbit2Runner._serving_config_key(tile, 28) != mr.Orbit2Runner._serving_config_key(tile, 56)
    assert mr.Orbit2Runner._serving_config_key(tile, 28) == ((184, 368), 28)


def test_runner_rejects_conflicting_modes(tmp_path):
    runner = mr.Orbit2Runner.__new__(mr.Orbit2Runner)
    with pytest.raises(BadRequest, match="conflicting inference modes"):
        runner.downscale_to_file(True, "Zm9v", str(tmp_path / "unused.nc"))
    out = tmp_path / "empty.nc"
    with pytest.raises(BadRequest, match="no input"):
        runner.downscale_to_file(False, "", str(out))
    assert not out.exists()


@pytest.mark.parametrize("res_deg, tile_hw, resolution_km", [(0.25, (184, 368), 28), (1.0, (180, 360), 111)])
def test_ensure_loaded_prepares_the_profile_grid(monkeypatch, res_deg, tile_hw, resolution_km):
    import threading

    runner = mr.Orbit2Runner.__new__(mr.Orbit2Runner)
    runner._infer_lock = threading.Lock()
    calls = []
    monkeypatch.setattr(mr.config, "INPUT_RES_DEG", res_deg)
    monkeypatch.setattr(runner, "_load_stats", lambda: calls.append("stats"), raising=False)
    monkeypatch.setattr(runner, "_ensure_model", lambda tile, km: calls.append((tile, km)), raising=False)
    runner.ensure_loaded()
    assert calls == ["stats", (tile_hw, resolution_km)]


def _marked_field(nlat, nlon, column):
    field = np.zeros((nlat, nlon), dtype="float64")
    field[:, column] = 1.0
    return field


def test_real_input_accepts_0_to_360_and_rolled_180_longitude():
    runner = mr.Orbit2Runner.__new__(mr.Orbit2Runner)
    expected_lat, expected_lon = mr.model_grid(30.0)
    era_lat = expected_lat[::-1]
    flip, drop, lat_model = mr.Orbit2Runner._grid_ops(era_lat)
    native = {
        "land_sea_mask": mr.Orbit2Runner._apply_grid_ops(_marked_field(era_lat.size, expected_lon.size, 0), flip, drop)
    }
    runner._align_and_fill(lat_model, expected_lon, native, [])
    assert native["land_sea_mask"][0, 0] == 1.0
    assert native["land_sea_mask"][0, 1] == 0.0

    shifted = expected_lon - 180.0
    zero_col = int(np.where(np.isclose(shifted, 0.0))[0][0])
    rolled = {"land_sea_mask": _marked_field(expected_lat.size, expected_lon.size, zero_col)}
    runner._align_and_fill(expected_lat, shifted, rolled, [])
    assert rolled["land_sea_mask"][0, 0] == 1.0
    assert rolled["land_sea_mask"][0, zero_col] == 0.0

    def filled_in_model_order(name, nlat, nlon):
        field = np.zeros((nlat, nlon))
        field[:, 0] = 7.0
        return field

    runner._static_on_grid = filled_in_model_order
    present = {"orography": _marked_field(expected_lat.size, expected_lon.size, zero_col)}
    runner._align_and_fill(expected_lat, shifted, present, ["land_sea_mask"])
    assert present["orography"][0, 0] == 1.0
    assert present["land_sea_mask"][0, 0] == 7.0
    assert present["land_sea_mask"][0, expected_lon.size // 2] == 0.0


def test_real_input_rejects_a_shifted_longitude_axis():
    runner = mr.Orbit2Runner.__new__(mr.Orbit2Runner)
    expected_lat, expected_lon = mr.model_grid(30.0)
    present = {"land_sea_mask": _marked_field(expected_lat.size, expected_lon.size, 0)}
    with pytest.raises(BadRequest, match="longitude axis"):
        runner._align_and_fill(expected_lat, expected_lon + 10.0, dict(present), [])
    with pytest.raises(BadRequest, match="latitude axis"):
        runner._align_and_fill(expected_lat + 1.0, expected_lon, dict(present), [])


def test_real_input_rejects_base64_outside_the_alphabet():
    runner = mr.Orbit2Runner.__new__(mr.Orbit2Runner)
    with pytest.raises(BadRequest, match="not valid base64"):
        runner._real_input("Zm9v!!!")


def _stub_dataset(monkeypatch, coords, sizes, data_vars=None):
    class _Coord:
        def __init__(self, values):
            self.values = values

    class _DS:
        def __init__(self):
            self.coords = {name: _Coord(values) for name, values in coords.items()}
            self.sizes = sizes
            self.data_vars = {name: _Coord(values) for name, values in (data_vars or {}).items()}

        def load(self):
            return self

        def __getitem__(self, name):
            return self.coords[name] if name in self.coords else self.data_vars[name]

    class _Opened:
        def __enter__(self):
            return _DS()

        def __exit__(self, *_args):
            return False

    xarray = types.ModuleType("xarray")
    xarray.open_dataset = lambda _path: _Opened()
    monkeypatch.setitem(sys.modules, "xarray", xarray)


def test_real_input_rejects_a_curvilinear_latitude(monkeypatch):
    _stub_dataset(
        monkeypatch,
        {"lat": np.zeros((2, 3)), "lon": np.arange(3, dtype="float64")},
        {"y": 2, "x": 3},
    )
    runner = mr.Orbit2Runner.__new__(mr.Orbit2Runner)
    with pytest.raises(BadRequest, match="not a dimension axis"):
        runner._real_input(base64.b64encode(b"nc").decode("ascii"))


def test_real_input_rejects_an_empty_latitude_axis(monkeypatch):
    _stub_dataset(
        monkeypatch,
        {"lat": np.zeros((0,)), "lon": np.arange(4, dtype="float64")},
        {"lat": 0, "lon": 4},
    )
    runner = mr.Orbit2Runner.__new__(mr.Orbit2Runner)
    with pytest.raises(BadRequest, match="non-empty 1-D axis"):
        runner._real_input(base64.b64encode(b"nc").decode("ascii"))


@pytest.mark.parametrize("axis", ["lat", "lon"])
@pytest.mark.parametrize(
    "values",
    [np.array(["a", "b", "c", "d"]), np.array([object() for _ in range(4)], dtype=object)],
    ids=["strings", "objects"],
)
def test_real_input_rejects_a_non_numeric_coordinate(monkeypatch, axis, values):
    coords = {"lat": np.arange(4, dtype="float64"), "lon": np.arange(4, dtype="float64")}
    coords[axis] = values
    _stub_dataset(monkeypatch, coords, {"lat": 4, "lon": 4})
    runner = mr.Orbit2Runner.__new__(mr.Orbit2Runner)
    with pytest.raises(BadRequest, match="%s coordinate is not numeric" % axis):
        runner._real_input(base64.b64encode(b"nc").decode("ascii"))


def test_real_input_rejects_a_non_numeric_variable(monkeypatch):
    _stub_dataset(
        monkeypatch,
        {"lat": np.arange(4, dtype="float64"), "lon": np.arange(4, dtype="float64")},
        {"lat": 4, "lon": 4},
        {"2m_temperature": np.full((4, 4), "warm")},
    )
    runner = mr.Orbit2Runner.__new__(mr.Orbit2Runner)
    with pytest.raises(BadRequest, match="variable '2m_temperature' is not numeric"):
        runner._real_input(base64.b64encode(b"nc").decode("ascii"))


def test_process_group_starts_while_the_rendezvous_port_is_taken(monkeypatch):
    dist = pytest.importorskip("torch.distributed")
    if not dist.is_available() or dist.is_initialized():
        pytest.skip("needs torch.distributed with no live process group")
    with socket.socket() as taken:
        taken.bind(("127.0.0.1", 0))
        taken.listen()
        monkeypatch.setenv("MASTER_ADDR", "127.0.0.1")
        monkeypatch.setenv("MASTER_PORT", str(taken.getsockname()[1]))
        try:
            mr.Orbit2Runner._ensure_process_group()
            assert (dist.get_rank(), dist.get_world_size()) == (0, 1)
        finally:
            if dist.is_initialized():
                dist.destroy_process_group()


def _weightless_runner(tmp_path, monkeypatch, download):
    runner = mr.Orbit2Runner.__new__(mr.Orbit2Runner)
    runner._weights_dir = None
    runner._init_lock = threading.Lock()
    monkeypatch.setattr(mr.config, "WEIGHTS_DIR", "")
    monkeypatch.setattr(mr.config, "CHECKPOINT", "9.5m")
    monkeypatch.setattr(mr.config, "WEIGHT_LINK_DIR", str(tmp_path))
    monkeypatch.setattr(mr.config, "HF_HUB_CACHE", str(tmp_path / "hub"))
    monkeypatch.setattr(mr.Orbit2Runner, "_weights_mount_complete", staticmethod(lambda _root: False))
    hub = types.ModuleType("huggingface_hub")
    hub.hf_hub_download = download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    return runner


def _blob(tmp_path, filename):
    path = tmp_path / "blobs" / filename.replace("/", "_")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"w")
    return str(path)


def test_weight_links_tolerate_another_service_on_the_same_cache(tmp_path, monkeypatch):
    names = [
        os.path.basename(rel)
        for rel in [mr.CHECKPOINT_FILES["9.5m"], *mr.STATS_FILES.values(), *mr.STATIC_NPY.values()]
    ]
    # An earlier run left the first link broken. The other service publishes
    # every other link while this one is still downloading.
    os.symlink(tmp_path / "gone", tmp_path / names[0])

    def download_while_another_service_links(**kwargs):
        blob = _blob(tmp_path, kwargs["filename"])
        dest = tmp_path / os.path.basename(kwargs["filename"])
        if not os.path.lexists(dest):
            os.symlink(blob, dest)
        return blob

    runner = _weightless_runner(tmp_path, monkeypatch, download_while_another_service_links)
    assert runner._resolve_weights_dir() == str(tmp_path)
    assert all((tmp_path / name).is_file() for name in names)
    assert list(tmp_path.glob("*.tmp")) == []


def test_concurrent_weight_resolution_links_each_file_once(tmp_path, monkeypatch):
    runner = _weightless_runner(tmp_path, monkeypatch, lambda **kwargs: _blob(tmp_path, kwargs["filename"]))

    active = {"n": 0, "max": 0}
    guard = threading.Lock()
    link = os.symlink

    def slow_symlink(src, dest):
        with guard:
            active["n"] += 1
            active["max"] = max(active["max"], active["n"])
        time.sleep(0.02)
        link(src, dest)
        with guard:
            active["n"] -= 1

    monkeypatch.setattr(mr.os, "symlink", slow_symlink)

    errors = []

    def resolve():
        try:
            runner._resolve_weights_dir()
        except Exception as exc:  # noqa: BLE001
            errors.append(exc)

    threads = [threading.Thread(target=resolve) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join()
    assert errors == []
    assert active["max"] == 1
    assert runner._weights_dir == str(tmp_path)


def test_data_contract_readme_is_shipped():
    readme = pathlib.Path(__file__).parents[1] / "data" / "README.md"
    text = readme.read_text()
    assert "DEFAULT_VARS" in text
    assert "200" in text and "500" in text and "850" in text
    assert "mean-sea-level-pressure" in text
