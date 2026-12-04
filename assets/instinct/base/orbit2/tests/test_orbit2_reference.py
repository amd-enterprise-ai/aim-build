# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Reduction, scoring, serialisation, and capture of the committed ORBIT-2 reference."""

import json
import pathlib
import sys
import types

import pytest

np = pytest.importorskip("numpy")

import capture_orbit2_reference as capture  # noqa: E402
import orbit2_reference as ref  # noqa: E402

_SRC = pathlib.Path(__file__).parents[1] / "src"


@pytest.fixture
def small_geometry(monkeypatch):
    monkeypatch.setattr(ref, "BLOCK", 2)
    monkeypatch.setattr(ref, "CROP_HALF", 1)
    monkeypatch.setattr(ref, "CROP_CENTERS", ((2, 4),))


def _field():
    return np.arange(32, dtype="float64").reshape(4, 8) / 10.0


def test_reduce_field_takes_block_means_and_seam_crops():
    reduced = ref.reduce_field(_field(), block=2, crop_half=1, crop_centers=[(2, 4)])
    assert reduced["coarse"].shape == (2, 4)
    assert reduced["coarse"][0, 0] == pytest.approx((0.0 + 0.1 + 0.8 + 0.9) / 4)
    np.testing.assert_allclose(reduced["seam_crops"][0], [[1.1, 1.2], [1.9, 2.0]])


def test_reduce_field_rejects_partial_blocks_and_crops_off_the_grid():
    with pytest.raises(ValueError, match="whole number"):
        ref.reduce_field(np.zeros((4, 6)), block=4, crop_half=1, crop_centers=[(2, 2)])
    with pytest.raises(ValueError, match="leaves"):
        ref.reduce_field(np.zeros((4, 8)), block=2, crop_half=2, crop_centers=[(1, 4)])


def test_score_is_zero_on_the_reference_and_grows_with_error(small_geometry):
    document = ref.build(_field())
    assert ref.score(_field(), document) == {"coarse": 0.0, "seam_crops": 0.0}
    shifted = ref.score(np.roll(_field(), 1, axis=1), document)
    assert shifted["coarse"] > 0 and shifted["seam_crops"] > 0
    scaled = ref.score(_field() * 1.1, document)
    assert scaled["coarse"] == pytest.approx(0.1 * np.sqrt(np.mean(document["coarse"] ** 2)))


def test_score_rejects_another_grid(small_geometry):
    with pytest.raises(ValueError, match="does not match the reference grid"):
        ref.score(np.zeros((8, 16)), ref.build(_field()))


def test_dumps_round_trips_with_one_row_per_line(small_geometry):
    document = ref.build(_field() + 0.00049, init_time="2020-07-01T00:00:00")
    text = ref.dumps(document)
    loaded = json.loads(text)
    assert loaded["init_time"] == "2020-07-01T00:00:00"
    np.testing.assert_allclose(loaded["coarse"], np.round(document["coarse"], 3))
    assert ref.score(_field(), loaded)["coarse"] < 1e-3
    rows = [line.strip() for line in text.splitlines() if line.strip().startswith("[") and line.strip() != "["]
    assert len(rows) == 2 + 2


def test_committed_reference_matches_the_gate_geometry():
    path = _SRC / "orbit2_reference.json"
    document = ref.load(path)
    golden = json.loads((_SRC / "golden_rmse.json").read_text())
    assert path.stat().st_size < 250_000
    assert document["variable"] == "total_precipitation_24hr"
    assert document["grid"] == [2880, 5760]
    assert (document["block"], document["crop_half_size"]) == (ref.BLOCK, ref.CROP_HALF)
    assert [tuple(c) for c in document["crop_centers"]] == list(ref.CROP_CENTERS)
    assert document["init_time"] == golden["init_time"]
    assert (document["source"], document["attribution"]) == (capture.SOURCE, capture.attribution(golden["init_time"]))
    coarse = np.asarray(document["coarse"])
    crops = np.asarray(document["seam_crops"])
    assert coarse.shape == (90, 180)
    assert crops.shape == (len(ref.CROP_CENTERS), 64, 64)
    assert np.isfinite(coarse).all() and np.isfinite(crops).all()
    assert coarse.min() >= 0 and crops.min() >= 0


def _fake_engine(monkeypatch, field, autocast=False, device="cuda"):
    written = []

    class Runner:
        def downscale_to_file(self, synthetic, input_netcdf_b64, out_path):
            written.append((synthetic, input_netcdf_b64, out_path))
            return {"device": device}

    modules = {
        "config": types.SimpleNamespace(AUTOCAST=autocast, CHECKPOINT="9.5m"),
        "model_runner": types.SimpleNamespace(Orbit2Runner=Runner, HF_REVISION="abc123"),
        "metrics": types.SimpleNamespace(
            load_forecast=lambda path, variables=None: ({variables[0]: field}, "deterministic")
        ),
        "torch": types.SimpleNamespace(
            __version__="2.8.0+rocm7.0.2",
            cuda=types.SimpleNamespace(get_device_name=lambda index: "Test GPU 0"),
        ),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(capture, "_init_time", lambda path: "2020-07-01T00:00:00")
    return written


def test_capture_runs_the_evaluate_payload_and_records_provenance(tmp_path, monkeypatch, small_geometry):
    written = _fake_engine(monkeypatch, _field())
    input_path = tmp_path / "era5_input.nc"
    input_path.write_bytes(b"era5 bytes")
    output = tmp_path / "orbit2_reference.json"

    capture.main(["--input", str(input_path), "--output", str(output)])

    assert [(s, b) for s, b, _ in written] == [(False, "ZXJhNSBieXRlcw==")]
    document = ref.load(output)
    assert document["captured_on"] == {"device": "Test GPU 0", "torch": "2.8.0+rocm7.0.2"}
    assert (document["checkpoint"], document["hf_revision"]) == ("9.5m", "abc123")
    assert document["source"] == capture.SOURCE
    assert document["attribution"].startswith("Contains modified Copernicus Climate Change Service information 2020.")
    assert ref.score(_field(), document) == pytest.approx({"coarse": 0.0, "seam_crops": 0.0}, abs=1e-12)


def test_capture_refuses_autocast(tmp_path, monkeypatch, small_geometry):
    _fake_engine(monkeypatch, _field(), autocast=True)
    with pytest.raises(SystemExit, match="fp32"):
        capture.capture(tmp_path / "missing.nc", tmp_path / "out.json")
