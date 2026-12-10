# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Tests for the GenCast harness against a stand-in HTTP service; no GPU, JAX or model."""

import base64
import datetime
import importlib.util
import json
import os
import random
import socket
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np
import pytest

BASE_SRC = Path(__file__).resolve().parents[1] / "src"
ENGINE_SRC = Path(__file__).resolve().parents[3] / "engine" / "gencast" / "src"
if not (ENGINE_SRC / "config.py").is_file():
    pytest.skip("the GenCast harness tests need the engine sources in %s" % ENGINE_SRC, allow_module_level=True)

# Other assets' tests in the same run have their own config, data_utils and harness modules.
_SOURCES = {
    "canonical_api": ENGINE_SRC,
    "config": ENGINE_SRC,
    "data_utils": ENGINE_SRC,
    "model_runner": ENGINE_SRC,
    "scoring": ENGINE_SRC,
    "harness": BASE_SRC,
}


def _load(name):
    spec = importlib.util.spec_from_file_location(name, _SOURCES[name] / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_displaced = {name: sys.modules.pop(name, None) for name in _SOURCES}
try:
    try:
        _load("canonical_api")
    except ImportError:
        # The engine's config imports canonical_api, which needs starlette.
        _stub = types.ModuleType("canonical_api")
        _stub.resolve_model_id = lambda default="": os.environ.get("AIM_ID") or default  # type: ignore[attr-defined]
        sys.modules["canonical_api"] = _stub
    GENCAST_MODULES = {name: sys.modules.get(name) or _load(name) for name in _SOURCES}
finally:
    for _name, _original in _displaced.items():
        if _original is None:
            sys.modules.pop(_name, None)
        else:
            sys.modules[_name] = _original

gencast_config = GENCAST_MODULES["config"]
data_utils = GENCAST_MODULES["data_utils"]
model_runner = GENCAST_MODULES["model_runner"]
harness = GENCAST_MODULES["harness"]

from aim_runtime.harness import CheckScope, HarnessConfig  # noqa: E402

INPUT_FILE = "example.nc"
START = datetime.datetime(2019, 3, 29, 0)
INIT = "2019-03-29T12:00"
GRID = (3, 4)


def _times(n):
    return [START + datetime.timedelta(hours=12 * i) for i in range(n)]


@pytest.fixture(autouse=True)
def _gencast_modules(monkeypatch):
    # The harness imports config, data_utils, model_runner and scoring inside its methods.
    for name, module in GENCAST_MODULES.items():
        monkeypatch.setitem(sys.modules, name, module)


@pytest.fixture
def input_dir(tmp_path, monkeypatch):
    """An input directory whose one file holds six 12-hourly times; reading it is stubbed."""
    d = tmp_path / "inputs"
    d.mkdir()
    (d / INPUT_FILE).write_bytes(b"CDF\x01")
    monkeypatch.setenv("AIM_INPUT_PATH", str(d))
    monkeypatch.setattr(harness.GenCastHarness, "_input_times", lambda self: {INPUT_FILE: _times(6)})
    return d


@pytest.fixture
def decode(monkeypatch):
    """Decode the stand-in's inline forecasts, which are JSON rather than NetCDF."""

    def _decode(raw, names):
        data = json.loads(raw[3:].decode())
        return {n: np.asarray(data[n], dtype=np.float64) for n in names if n in data}

    monkeypatch.setattr(harness.GenCastHarness, "_decode_fields", staticmethod(_decode))


class _Service(BaseHTTPRequestHandler):
    """Answers like the GenCast service: validates the request, writes a file, returns the envelope."""

    honest = True
    honour_seed = True
    distinct_members = True
    valid_base64 = True
    output_dir = ""
    seen: list = []

    def log_message(self, *args):
        pass

    def _send(self, status, body):
        raw = json.dumps(body).encode()
        self.send_response(status)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(raw)))
        self.end_headers()
        self.wfile.write(raw)

    def do_GET(self):
        self._send(200 if self.path == "/health" else 404, {"status": "ok"})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        self.seen.append(body)
        error = None if not self.honest else self._invalid(body)
        if error:
            return self._send(400, {"error": error})
        steps = body.get("forecast_steps", 1)
        steps = steps if isinstance(steps, int) and steps > 0 else 1
        members = body.get("num_samples", 1)
        members = members if isinstance(members, int) and members > 0 else 1
        # Only the subdirectory the harness asks for is honoured, so no request text reaches the path; a
        # dishonest stand-in accepts an escaping output_dir but still writes inside its own directory.
        out = self.output_dir
        if body.get("output_dir") == "aim_harness_out":
            out = os.path.join(out, "aim_harness_out")
        os.makedirs(out, exist_ok=True)
        path = os.path.join(out, "forecast_%d_%d.nc" % (threading.get_ident(), random.randrange(10**9)))
        with open(path, "wb") as fh:
            fh.write(b"CDF\x01")
        names = body.get("variables") or list(harness.EXPECTED_VARIABLES)
        levels = body.get("levels") or list(data_utils.DEFAULT_PRESSURE_LEVELS)
        seed = body.get("seed")
        seed = int(seed) if seed is not None else random.randrange(2**31)
        reply = {
            "output_path": path,
            "output_format": "netcdf",
            "dims": dict(harness._grid(), time=1, member=members, lead_time=steps, level=len(levels)),
            "variables": sorted(names),
            "all_finite": True,
            "optimizations": {"attention": "triblockdiag_mha"},
            "init_time": str(body.get("init_time", "")) + ":00Z",
            "lead_time_hours": [12 * (k + 1) for k in range(steps)],
            "num_samples": members,
            "seed": seed,
            "timings_s": {"prepare_input": 0.01, "forecast": 0.02},
        }
        if body.get("return_data_base64"):
            payload = self._fields(harness.MEMBER_FIELDS, steps, members, seed)
            reply["data_base64"] = (
                base64.b64encode(b"CDF" + json.dumps(payload).encode()).decode() if self.valid_base64 else "a"
            )
        self._send(200, reply)

    def _fields(self, names, steps, members, seed):
        """Each member's leads are noise drawn from (seed, member)."""
        out = {}
        for k, name in enumerate(names):
            per_member = []
            for m in range(members):
                s = seed if self.honour_seed else random.randrange(2**31)
                rng = np.random.default_rng([s, 0 if not self.distinct_members else m, k])
                per_member.append([(100.0 + k + rng.normal(size=GRID)).tolist() for _ in range(steps)])
            out[name] = per_member
        return out

    def _invalid(self, body):
        has_b64, has_path = bool(body.get("input_netcdf_b64")), bool(body.get("input_netcdf_path"))
        if has_b64 == has_path:
            return "exactly one input"
        if has_b64:
            try:
                raw = base64.b64decode(body["input_netcdf_b64"], validate=True)
            except ValueError:
                return "bad base64"
            if raw[:3] != b"CDF":
                return "not NetCDF"
        if has_path and body["input_netcdf_path"] != INPUT_FILE:
            return "no such input"
        try:
            when = datetime.datetime.strptime(body.get("init_time", ""), "%Y-%m-%dT%H:%M")
        except (TypeError, ValueError):
            return "bad init_time"
        times = set(_times(6))
        if when not in times or when - datetime.timedelta(hours=12) not in times:
            return "no input"
        steps = body.get("forecast_steps", 1)
        if not isinstance(steps, int) or not 1 <= steps <= gencast_config.MAX_FORECAST_STEPS:
            return "bad forecast_steps"
        members = body.get("num_samples", 1)
        if not isinstance(members, int) or not 1 <= members <= gencast_config.MAX_MEMBERS:
            return "bad num_samples"
        if body.get("output_format", "netcdf") != "netcdf":
            return "bad output_format"
        if ".." in (body.get("output_dir") or ""):
            return "bad output_dir"
        if set(body.get("variables") or []) - set(harness.EXPECTED_VARIABLES):
            return "unknown variables"
        if set(body.get("levels") or []) - set(data_utils.DEFAULT_PRESSURE_LEVELS):
            return "unknown levels"
        return None


@pytest.fixture
def service(tmp_path, input_dir, decode):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    handler = type("Handler", (_Service,), {"output_dir": str(tmp_path / "out"), "seen": []})
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    yield handler, "http://127.0.0.1:%d" % port
    server.shutdown()


@pytest.fixture
def weights(tmp_path, monkeypatch):
    d = tmp_path / "weights"
    d.mkdir()
    monkeypatch.setattr(gencast_config, "WEIGHTS_DIR", str(d))
    for name in [gencast_config.CHECKPOINT, *gencast_config.STATS_FILES]:
        (d / name).write_bytes(b"x")
    return d


def _config(url=None, scopes=None, **profile):
    return HarnessConfig(profile=profile, service_url=url, timeout_seconds=30, check_scopes=scopes or CheckScope.all())


def _scores(members=4, spread_factor=1.0, identical=False):
    """Scores shaped like scoring.score_file: every scored field at every lead, all values finite."""
    leads = ("12", "24", "36", "48")
    z500 = {"12": 30.0, "24": 60.0, "36": 90.0, "48": 120.0}
    scale = {"geopotential_500": 1.0, "mean_sea_level_pressure": 0.5, "temperature_850": 0.005}
    base = {n: {h: v * scale.get(n, 0.01) for h, v in z500.items()} for n in data_utils.SCORE_VARIABLES}
    persistence = {n: {h: v * 5 for h, v in by.items()} for n, by in base.items()}
    out = {"init_time": "2019-03-29T12:00:00Z", "members": members, "units": {}, "skipped_leads": []}
    out["finite_fraction"] = {n: 1.0 for n in base}
    for key in ("rmse_members", "ens_mean_rmse", "crps", "spread", "spread_skill"):
        out[key] = {n: {} for n in base}
    out["persistence_rmse"] = persistence
    for n, by_lead in base.items():
        for h in leads:
            member = [by_lead[h] * (1 + 0.02 * i) for i in range(members)]
            ens_mean = member[0] if identical else by_lead[h] * 0.8
            out["rmse_members"][n][h] = member
            out["ens_mean_rmse"][n][h] = ens_mean
            out["crps"][n][h] = ens_mean * 0.45
            out["spread"][n][h] = 0.0 if identical else ens_mean * 0.9 * spread_factor
            out["spread_skill"][n][h] = None
    return out


# ----- discovery and runtime ------------------------------------------- #


def test_checks_are_unique():
    names = [c.name for c in harness.GenCastHarness().list_checks()]
    assert len(names) == len(set(names))


def test_initial_times_need_the_earlier_input(input_dir):
    h = harness.GenCastHarness()
    assert h.smoke_input() == (INPUT_FILE, INIT, "")
    assert h.eval_input() == (INPUT_FILE, INIT, "")


def test_no_initial_time_without_two_times(input_dir, monkeypatch):
    monkeypatch.setattr(harness.GenCastHarness, "_input_times", lambda self: {INPUT_FILE: [START]})
    source, init, reason = harness.GenCastHarness().smoke_input()
    assert init is None and "12 h apart" in reason


def test_eval_input_needs_the_analysis_48h_later(input_dir, monkeypatch):
    monkeypatch.setattr(harness.GenCastHarness, "_input_times", lambda self: {INPUT_FILE: _times(4)})
    source, init, reason = harness.GenCastHarness().eval_input()
    assert init is None and "48" in reason


def test_runtime_scope_does_not_contact_the_service(input_dir, weights):
    result = harness.GenCastHarness().validate(_config("http://127.0.0.1:9", {CheckScope.RUNTIME}))
    names = [c.name for c in result.checks]
    assert names == ["accelerator_visible", "weights_resolvable", "input_data"]
    by_name = {c.name: c for c in result.checks}
    assert by_name["input_data"].success and by_name["weights_resolvable"].success


def test_weights_dir_without_the_checkpoint_fails(weights):
    os.remove(weights / gencast_config.CHECKPOINT)
    check = harness.GenCastHarness().check_weights_resolvable()
    assert not check.success and gencast_config.CHECKPOINT in check.detail


def test_weights_download_is_reported_without_downloading(tmp_path, monkeypatch):
    monkeypatch.setattr(gencast_config, "WEIGHTS_DIR", "")
    monkeypatch.setattr(gencast_config, "CACHE_DIR", str(tmp_path / "cache"))
    monkeypatch.setattr(model_runner, "_download", lambda *a: pytest.fail("must not download"))
    check = harness.GenCastHarness().check_weights_resolvable()
    assert check.success and "will download" in check.detail


def test_unhealthy_service_skips_inference_checks(input_dir):
    h = harness.GenCastHarness()
    h.health_check = lambda url, timeout_seconds=60: False
    result = h.validate(_config("http://127.0.0.1:9", {CheckScope.OFFLINE}))
    assert not result.success
    assert all(c.skipped for c in result.checks if c.name != "service_health")


def test_every_result_name_is_declared(service, weights, monkeypatch):
    handler, url = service
    monkeypatch.setitem(sys.modules, "scoring", types.SimpleNamespace(score_file=lambda *a, **k: _scores()))
    h = harness.GenCastHarness()
    produced = set()
    for result in (
        h.validate(_config(url)),
        h.benchmark(_config(url, benchmark_n_requests=1)),
        h.evaluate(_config(url)),
    ):
        produced |= {c.name for c in result.checks}
    assert produced == {c.name for c in h.list_checks()}


# ----- validate -------------------------------------------------------- #


def test_offline_validate_passes_against_a_correct_service(service):
    handler, url = service
    result = harness.GenCastHarness().validate(_config(url, {CheckScope.OFFLINE}))
    by_name = {c.name: c for c in result.checks}
    assert result.success, result.to_dict()
    assert set(by_name) == {
        "service_health",
        "predict_smoke",
        "forecast_sanity",
        "bad_input",
        "concurrent_requests",
        "request_fields",
        "ensemble_members",
        "seed_reproducible",
    }
    assert by_name["request_fields"].value == 1.0 and not by_name["request_fields"].gating
    smoke = handler.seen[0]
    assert smoke["variables"] == [] and smoke["levels"] == [] and smoke["input_netcdf_path"] == INPUT_FILE
    json.dumps(result.to_dict())


def test_bad_input_fails_when_invalid_requests_get_a_forecast(service):
    handler, url = service
    handler.honest = False
    check = harness.GenCastHarness().check_bad_input(url, INPUT_FILE, INIT, 30)
    assert not check.success and "answered with a forecast" in check.detail


def test_bad_input_covers_the_earlier_input(service):
    handler, url = service
    check = harness.GenCastHarness().check_bad_input(url, INPUT_FILE, INIT, 30)
    assert check.success, check.detail
    assert any(b.get("init_time") == "2019-03-29T00:00" for b in handler.seen)


def test_forecast_sanity_flags_wrong_dims(service):
    _, url = service
    _, payload = harness.GenCastHarness().run_predict_smoke(url, INPUT_FILE, INIT, 30)
    payload["dims"]["lat"] = 181
    check = harness.GenCastHarness().check_forecast_sanity(payload, INIT)
    assert not check.success and "lat" in check.detail


def test_seed_that_is_not_honoured_fails(service):
    handler, url = service
    handler.honour_seed = False
    check = harness.GenCastHarness().check_seed_reproducible(url, INPUT_FILE, INIT, 30)
    assert not check.success and "same seed differs" in check.detail


def test_identical_members_fail(service):
    handler, url = service
    handler.distinct_members = False
    check = harness.GenCastHarness().check_ensemble_members(url, INPUT_FILE, INIT, 30)
    assert not check.success and "identical at 12 h" in check.detail


def test_expected_grid_follows_the_checkpoint(service, monkeypatch):
    _, url = service
    monkeypatch.setattr(gencast_config, "GRID", gencast_config.grid_for("GenCast 1p0deg Mini <2019.npz"))
    h = harness.GenCastHarness()
    _, payload = h.run_predict_smoke(url, INPUT_FILE, INIT, 30)
    assert payload["dims"]["lat"] == 181 and payload["dims"]["lon"] == 360
    check = h.check_forecast_sanity(payload, INIT)
    assert check.success, check.detail
    check = h.check_ensemble_members(url, INPUT_FILE, INIT, 30)
    assert check.success, check.detail


def test_malformed_inline_forecast_is_a_failed_check(service):
    handler, url = service
    handler.valid_base64 = False
    h = harness.GenCastHarness()
    check = h.check_ensemble_members(url, INPUT_FILE, INIT, 30)
    assert not check.success and "cannot read the inline forecast" in check.detail
    check = h.check_request_fields(url, INPUT_FILE, INIT, 30)
    assert "return_data_base64=no" in check.detail


def test_earlier_input_request_uses_the_earliest_time(input_dir, monkeypatch):
    monkeypatch.setattr(harness.GenCastHarness, "_input_times", lambda self: {INPUT_FILE: _times(6)[::-1]})
    assert harness.GenCastHarness()._first_time(INPUT_FILE) == "2019-03-29T00:00"


def test_inputs_without_every_model_field_are_skipped(tmp_path, monkeypatch):
    d = tmp_path / "inputs"
    d.mkdir()
    for name in ("a_incomplete.nc", "b_complete.nc"):
        (d / name).write_bytes(b"CDF\x01")
    monkeypatch.setenv("AIM_INPUT_PATH", str(d))
    monkeypatch.setattr(data_utils, "open_input", lambda path: types.SimpleNamespace(path=path, close=lambda: None))
    monkeypatch.setattr(data_utils, "missing_variables", lambda ds: ["temperature"] if "incomplete" in ds.path else [])
    monkeypatch.setattr(data_utils, "file_times", lambda ds: _times(6))
    h = harness.GenCastHarness()
    assert h._input_times() == {"b_complete.nc": _times(6)}
    assert h.smoke_input() == ("b_complete.nc", INIT, "")


# ----- benchmark and evaluate ------------------------------------------ #


def test_benchmark_reports_latency_and_server_timings(service):
    handler, url = service
    result = harness.GenCastHarness().benchmark(_config(url, benchmark_n_requests=3))
    assert result.success
    assert result.metrics["n_requests"] == 3 and result.metrics["forecast_steps"] == harness.BENCH_FORECAST_STEPS
    assert result.metrics["forecast_p50_ms"] == 20.0
    assert result.checks[0].name == "latency"
    assert all(b["num_samples"] == 1 and b["seed"] == harness.BENCH_SEED for b in handler.seen)
    json.dumps(result.to_dict())


def test_evaluate_scores_the_forecast_file(service, monkeypatch):
    handler, url = service
    seen = {}

    def score_file(path, truth, names):
        seen.update(path=path, truth=truth, names=names)
        return _scores(members=3)

    monkeypatch.setitem(sys.modules, "scoring", types.SimpleNamespace(score_file=score_file))
    result = harness.GenCastHarness().evaluate(_config(url, evaluate_num_samples=3))
    assert result.success, result.to_dict()
    assert [c.name for c in result.checks] == [
        "forecast_skill",
        "ensemble_skill",
        "spread_skill",
        harness.ENS_MEAN_METRIC,
        harness.CRPS_METRIC,
    ]
    assert result.metrics[harness.ENS_MEAN_METRIC] == 96.0
    request = handler.seen[-1]
    assert request["num_samples"] == 3 and request["seed"] == harness.EVAL_SEED and request["forecast_steps"] == 4
    assert request["levels"] == [500, 850]
    assert seen["names"] == list(data_utils.SCORE_VARIABLES)
    assert seen["truth"].endswith(INPUT_FILE)
    assert not os.path.exists(seen["path"])
    json.dumps(result.to_dict())


def test_eval_members_default_and_floor(monkeypatch):
    monkeypatch.delenv("AIM_HARNESS_NUM_SAMPLES", raising=False)
    assert harness.GenCastHarness._eval_members(_config()) == harness.DEFAULT_EVAL_MEMBERS
    assert harness.GenCastHarness._eval_members(_config(evaluate_num_samples=1)) == harness.DEFAULT_EVAL_MEMBERS
    monkeypatch.setenv("AIM_HARNESS_NUM_SAMPLES", "6")
    assert harness.GenCastHarness._eval_members(_config()) == 6


def test_a_member_worse_than_persistence_fails():
    scores = _scores()
    scores["rmse_members"]["mean_sea_level_pressure"]["48"][2] = 600.0
    check = harness.GenCastHarness.check_forecast_skill(scores)
    assert not check.success and "mean_sea_level_pressure member 2 at 48 h" in check.detail


def test_ensemble_mean_worse_than_members_fails():
    scores = _scores()
    scores["ens_mean_rmse"]["temperature_850"] = {
        h: v * 3 for h, v in scores["ens_mean_rmse"]["temperature_850"].items()
    }
    check = harness.GenCastHarness.check_ensemble_skill(scores)
    assert not check.success and "temperature_850: ensemble-mean RMSE" in check.detail


def test_crps_no_better_than_persistence_fails():
    scores = _scores()
    scores["crps"]["geopotential_500"]["36"] = 950.0
    check = harness.GenCastHarness.check_ensemble_skill(scores)
    assert not check.success and "geopotential_500 CRPS at 36 h" in check.detail


def _drop_field(scores):
    for key in ("rmse_members", "ens_mean_rmse", "crps", "spread", "spread_skill", "persistence_rmse"):
        scores[key].pop("10m_u_component_of_wind")


def _drop_lead(scores):
    for key in ("rmse_members", "ens_mean_rmse", "crps", "spread", "spread_skill", "persistence_rmse"):
        scores[key]["temperature_850"].pop("36")


def _drop_member(scores):
    scores["rmse_members"]["2m_temperature"]["48"].pop()


def _drop_persistence(scores):
    scores["persistence_rmse"]["mean_sea_level_pressure"].pop("24")


def _non_finite(scores):
    scores["finite_fraction"]["geopotential_500"] = 0.2


@pytest.mark.parametrize(
    "spoil, expect",
    [
        (_drop_field, "10m_u_component_of_wind not scored at 24, 36, 48 h"),
        (_drop_lead, "temperature_850 not scored at 36 h"),
        (_drop_member, "2m_temperature not scored at 48 h"),
        (_drop_persistence, "mean_sea_level_pressure not scored at 24 h"),
        (_non_finite, "geopotential_500 finite fraction 0.2"),
    ],
)
def test_incomplete_scores_fail_forecast_skill(spoil, expect):
    scores = _scores()
    assert harness.GenCastHarness.check_forecast_skill(scores, 4).success
    spoil(scores)
    check = harness.GenCastHarness.check_forecast_skill(scores, 4)
    assert not check.success and expect in check.detail, check.detail


def test_fewer_members_than_requested_fail_forecast_skill():
    check = harness.GenCastHarness.check_forecast_skill(_scores(members=3), 4)
    assert not check.success and "3 members scored, 4 requested" in check.detail


@pytest.mark.parametrize("factor, ok", [(1.0, True), (0.1, False), (5.0, False)])
def test_spread_skill_band(factor, ok):
    check = harness.GenCastHarness.check_spread_skill(_scores(spread_factor=factor))
    assert check.success is ok, check.detail


# ----- engine helpers the harness relies on ---------------------------- #


def test_ensemble_scores_fair_crps_matches_the_pairwise_definition():
    rng = np.random.default_rng(0)
    members, truth = rng.normal(size=(5, 3, 4)), rng.normal(size=(3, 4))
    weights = data_utils.area_weights(np.array([60.0, 0.0, -60.0]), 4)
    got = data_utils.ensemble_scores(members, truth, weights)
    m = members.shape[0]
    pair = np.abs(members[:, None] - members[None, :]).sum(axis=(0, 1))
    crps = np.abs(members - truth).mean(axis=0) - pair / (2 * m * (m - 1))
    assert got["crps"] == pytest.approx(float(np.sum(weights * crps) / np.sum(weights)))


def test_split_field_name():
    assert data_utils.split_field_name("geopotential_500") == ("geopotential", 500)
    assert data_utils.split_field_name("2m_temperature") == ("2m_temperature", None)
    assert data_utils.split_field_name("total_precipitation_12hr") == ("total_precipitation_12hr", None)


def test_scoring_reads_a_forecast_written_by_the_engine(tmp_path):
    """A forecast file written by save_netcdf scores against an input-layout truth file."""
    xr = pytest.importorskip("xarray")
    pytest.importorskip("netCDF4")
    scoring = GENCAST_MODULES["scoring"]
    lat, lon, levels = np.array([-45.0, 0.0, 45.0]), np.arange(4) * 90.0, np.array([500, 850])
    times = _times(4)
    rng = np.random.default_rng(1)
    shape = (1, len(times), len(lat), len(lon))
    truth = xr.Dataset(
        {
            "2m_temperature": (("batch", "time", "lat", "lon"), 280 + rng.normal(size=shape)),
            "geopotential": (
                ("batch", "time", "level", "lat", "lon"),
                5e4 + rng.normal(size=shape[:2] + (2,) + shape[2:]),
            ),
        },
        coords={
            "lat": lat,
            "lon": lon,
            "level": levels,
            "time": [np.timedelta64(12 * i, "h") for i in range(len(times))],
            "datetime": (("batch", "time"), np.array([times], dtype="datetime64[ns]")),
        },
    )
    truth_path = tmp_path / "truth.nc"
    truth.to_netcdf(truth_path)
    fields = {
        "2m_temperature": 280 + rng.normal(size=(3, 2, 3, 4)),
        "geopotential": 5e4 + rng.normal(size=(3, 2, 2, 3, 4)),
    }
    fc_path = str(tmp_path / "forecast.nc")
    data_utils.save_netcdf(fc_path, times[1], [12, 24], fields, lat, lon, levels, 0, "test")
    scores = scoring.score_file(fc_path, str(truth_path), ["2m_temperature", "geopotential_500"])
    assert scores["init_time"] == "2019-03-29T12:00:00Z" and scores["members"] == 3
    assert set(scores["ens_mean_rmse"]["geopotential_500"]) == {"12", "24"}
    assert len(scores["rmse_members"]["2m_temperature"]["24"]) == 3
    assert scores["skipped_leads"] == []


def test_lead_hours_accepts_decoded_and_stored_lead_times():
    # xarray releases differ in whether an integer coordinate with units "hours" is decoded to timedelta64.
    assert data_utils.lead_hours(np.array([12, 24], dtype=np.int32)) == [12, 24]
    assert data_utils.lead_hours(np.array([12, 24], dtype="timedelta64[h]").astype("timedelta64[ns]")) == [12, 24]
