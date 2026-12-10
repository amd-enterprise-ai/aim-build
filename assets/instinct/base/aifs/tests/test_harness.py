# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Tests for the AIFS harness against a stand-in HTTP service; no GPU, torch or model."""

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
ENGINE_SRC = Path(__file__).resolve().parents[3] / "engine" / "aifs" / "src"
if not (ENGINE_SRC / "config.py").is_file():
    pytest.skip("the AIFS harness tests need the engine sources in %s" % ENGINE_SRC, allow_module_level=True)

# Other assets' tests in the same run have their own config, data_utils and harness modules.
_SOURCES = {
    "anemoi_variant": ENGINE_SRC,
    "canonical_api": ENGINE_SRC,
    "config": ENGINE_SRC,
    "data_utils": ENGINE_SRC,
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
    _load("anemoi_variant")
    try:
        _load("canonical_api")
    except ImportError:
        # The engine's config imports canonical_api, which needs starlette.
        _stub = types.ModuleType("canonical_api")
        _stub.resolve_model_id = lambda default="": os.environ.get("AIM_ID") or default  # type: ignore[attr-defined]
        sys.modules["canonical_api"] = _stub
    AIFS_MODULES = {name: sys.modules.get(name) or _load(name) for name in _SOURCES}
finally:
    for _name, _original in _displaced.items():
        if _original is None:
            sys.modules.pop(_name, None)
        else:
            sys.modules[_name] = _original

aifs_config = AIFS_MODULES["config"]
harness = AIFS_MODULES["harness"]

from aim_runtime.harness import CheckScope, HarnessConfig  # noqa: E402


@pytest.fixture(autouse=True)
def _aifs_modules(monkeypatch):
    # The harness imports config, data_utils and scoring inside its methods.
    for name, module in AIFS_MODULES.items():
        monkeypatch.setitem(sys.modules, name, module)


START = datetime.datetime(2026, 10, 1, 0)
FULL_VARIABLES = sorted(set(harness.EXPECTED_VARIABLES) | {"10u", "10v", "2t", "msl", "t_850", "z_500", "tp"})
MEMBER_TIMES = [datetime.datetime(2026, 10, 1, 18), datetime.datetime(2026, 10, 2, 0)]
POINTS = 16


def _times(n):
    return [START + datetime.timedelta(hours=6 * i) for i in range(n)]


@pytest.fixture
def input_dir(tmp_path, monkeypatch):
    d = tmp_path / "inputs"
    d.mkdir()
    for t in _times(24):
        (d / (t.strftime("%Y%m%d%H") + ".grib2")).write_bytes(b"GRIB")
    for member in ("pf01", "pf02"):
        m = d / aifs_config.MEMBERS_SUBDIR / member
        m.mkdir(parents=True)
        for t in MEMBER_TIMES:
            (m / (t.strftime("%Y%m%d%H") + ".grib2")).write_bytes(b"GRIB")
    monkeypatch.setenv("AIM_INPUT_PATH", str(d))
    return d


@pytest.fixture
def ens(monkeypatch):
    """Run the harness as AIFS_VARIANT=ens; decode the stand-in's inline forecasts."""
    monkeypatch.setattr(aifs_config, "ENSEMBLE", True)

    def decode(raw, names):
        data = json.loads(raw[3:].decode())
        return {n: np.asarray(data[n], dtype=np.float64) for n in names if n in data}

    monkeypatch.setattr(harness.AifsHarness, "_decode_fields", staticmethod(decode))


class _Service(BaseHTTPRequestHandler):
    """Answers like the AIFS service: validates the request, writes a file, returns the envelope."""

    honest = True
    ensemble = False
    honour_seed = True
    distinct_members = True
    input_dir = ""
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
        # A dishonest stand-in accepts an escaping output_dir but still writes inside its own directory.
        out = os.path.realpath(self.output_dir)
        requested = os.path.realpath(os.path.join(out, body.get("output_dir") or ""))
        if requested.startswith(out + os.sep):
            out = requested
        os.makedirs(out, exist_ok=True)
        path = os.path.realpath(os.path.join(out, "forecast_%d_%d.nc" % (threading.get_ident(), steps)))
        if not path.startswith(os.path.realpath(self.output_dir) + os.sep):
            return self._send(500, {"error": "output path outside the output directory"})
        with open(path, "wb") as fh:
            fh.write(b"CDF\x01")
        members = int(body.get("num_samples", 1)) if self.ensemble else 1
        dims = {"time": 1, "lead_time": steps + 1, "values": harness.N320_POINTS}
        if members > 1:
            dims = {"time": 1, "member": members, "lead_time": steps + 1, "values": harness.N320_POINTS}
        reply = {
            "output_path": path,
            "output_format": "netcdf",
            "dims": dims,
            "variables": sorted(body.get("variables") or FULL_VARIABLES),
            "all_finite": True,
            "optimizations": {"precision": "checkpoint", "num_chunks": "default"},
            "init_time": str(body.get("init_time", "")) + ":00Z",
            "timings_s": {"prepare_input": 0.01, "forecast": 0.02},
        }
        seeds = None
        if self.ensemble:
            seed = body.get("seed")
            base = int(seed) if seed is not None else random.randrange(2**31)
            seeds = [base + i for i in range(members)]
            reply.update(num_samples=members, seeds=seeds, initial_states=body.get("initial_states", "analysis"))
        if body.get("return_data_base64"):
            payload = self._fields(reply["variables"], steps, seeds) if self.ensemble else {}
            reply["data_base64"] = base64.b64encode(b"CDF" + json.dumps(payload).encode()).decode()
        self._send(200, reply)

    def _fields(self, names, steps, seeds):
        """Lead 0 is the analysis; later leads add noise drawn from each member's seed."""
        out = {}
        for k, name in enumerate(names):
            per_member = []
            for i, seed in enumerate(seeds):
                if not self.honour_seed:
                    seed = random.randrange(2**31)
                if not self.distinct_members:
                    seed = seeds[0]
                rng = np.random.default_rng([seed, k])
                leads = [np.full(POINTS, 100.0 + k)]
                for _ in range(steps):
                    leads.append(leads[-1] + rng.normal(size=POINTS))
                per_member.append(np.stack(leads).tolist())
            out[name] = per_member if len(seeds) > 1 else per_member[0]
        return out

    def _invalid(self, body):
        try:
            when = datetime.datetime.strptime(body.get("init_time", ""), "%Y-%m-%dT%H:%M")
        except (TypeError, ValueError):
            return "bad init_time"
        times = set(_times(24))
        if when not in times or when - datetime.timedelta(hours=6) not in times:
            return "no input"
        steps = body.get("forecast_steps", 1)
        if not isinstance(steps, int) or not 1 <= steps <= 40:
            return "bad forecast_steps"
        if body.get("input_dir") or body.get("output_format", "netcdf") != "netcdf":
            return "bad input_dir or output_format"
        if ".." in (body.get("output_dir") or ""):
            return "bad output_dir"
        if set(body.get("variables") or []) - set(FULL_VARIABLES):
            return "unknown variables"
        if self.ensemble:
            if not 1 <= int(body.get("num_samples", 1)) <= aifs_config.MAX_MEMBERS:
                return "bad num_samples"
            start = body.get("initial_states", "analysis")
            if start not in ("analysis", "perturbed"):
                return "bad initial_states"
            if start == "perturbed" and (when not in MEMBER_TIMES[1:] or int(body.get("num_samples", 1)) > 2):
                return "no perturbed members"
        return None


@pytest.fixture
def service(tmp_path, input_dir, monkeypatch):
    # The server has just started when the first request races in, so a health check can lose that
    # race and sleep a full HEALTH_POLL_S before its retry succeeds. Shrink it for every test here.
    monkeypatch.setattr(harness, "HEALTH_POLL_S", 0.05)
    # check_concurrent_requests always sleeps once before its first done-check, so this is a floor
    # on every validate() call here regardless of how fast the stub service answers.
    monkeypatch.setattr(harness, "CONCURRENT_POLL_S", 0.05)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    handler = type(
        "Handler", (_Service,), {"input_dir": str(input_dir), "output_dir": str(tmp_path / "out"), "seen": []}
    )
    server = ThreadingHTTPServer(("127.0.0.1", port), handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    yield handler, "http://127.0.0.1:%d" % port
    server.shutdown()


@pytest.fixture
def ens_service(service, ens):
    handler, url = service
    handler.ensemble = True
    return handler, url


@pytest.fixture
def weights(tmp_path, monkeypatch):
    monkeypatch.setattr(aifs_config, "WEIGHTS_DIR", str(tmp_path))
    (tmp_path / aifs_config.LSM_FILE).write_bytes(b"x")


def _config(url=None, scopes=None, **profile):
    return HarnessConfig(profile=profile, service_url=url, timeout_seconds=30, check_scopes=scopes or CheckScope.all())


def _scores(rmse_120=230.0, worse=False):
    leads = ("0", "24", "120")
    rmse = {n: {"0": 1e-5, "24": 1.0, "120": 2.0} for n in ("2t", "msl")}
    rmse["z_500"] = {"0": 1e-3, "24": 40.0, "120": rmse_120}
    persistence = {n: {lead: 10.0 for lead in leads} for n in ("2t", "msl")}
    persistence["z_500"] = {"0": 1e-3, "24": 680.0, "120": 1030.0}
    if worse:
        rmse["msl"]["120"] = 11.0
    return {"init_time": "2026-10-01T06:00:00Z", "units": {}, "rmse": rmse, "persistence_rmse": persistence}


def _ens_scores(members=4, spread_factor=1.0, identical=False):
    """Ensemble scores shaped like scoring.score_file for a file with a member dimension."""
    leads = ("0", "24", "72", "120")
    persistence = {"z_500": {"0": 1e-3, "24": 680.0, "72": 900.0, "120": 1030.0}, "msl": {}, "t_850": {}}
    persistence["msl"] = {h: v / 2 for h, v in persistence["z_500"].items()}
    persistence["t_850"] = {h: v / 200 for h, v in persistence["z_500"].items()}
    base = {"z_500": {"0": 0.0, "24": 50.0, "72": 150.0, "120": 280.0}}
    base["msl"] = {h: v / 2 for h, v in base["z_500"].items()}
    base["t_850"] = {h: v / 200 for h, v in base["z_500"].items()}
    out = {"init_time": "2026-10-01T06:00:00Z", "members": members, "units": {}, "skipped_leads": []}
    for key in ("rmse", "rmse_members", "ens_mean_rmse", "crps", "spread", "spread_skill"):
        out[key] = {n: {} for n in base}
    out["persistence_rmse"] = persistence
    for n, by_lead in base.items():
        for h in leads:
            member = [by_lead[h] * (1 + 0.02 * i) for i in range(members)]
            ens_mean = by_lead[h] if identical else by_lead[h] * 0.8
            spread = 0.0 if identical else ens_mean * 0.9 * spread_factor
            out["rmse_members"][n][h] = member
            out["rmse"][n][h] = float(np.mean(member))
            out["ens_mean_rmse"][n][h] = ens_mean
            out["crps"][n][h] = ens_mean * 0.45
            out["spread"][n][h] = spread
            out["spread_skill"][n][h] = None
    return out


# ----- shared ---------------------------------------------------------- #


def test_checks_are_unique():
    names = [c.name for c in harness.AifsHarness().list_checks()]
    assert len(names) == len(set(names))


def test_initial_times_need_the_earlier_input(input_dir):
    h = harness.AifsHarness()
    assert h.smoke_init_time() == ("2026-10-01T06:00", "")
    assert h.eval_init_time() == ("2026-10-01T06:00", "")


def test_no_initial_time_without_consecutive_inputs(tmp_path, monkeypatch):
    for name in ("2026100100.grib2", "2026100112.grib2"):
        (tmp_path / name).write_bytes(b"GRIB")
    monkeypatch.setenv("AIM_INPUT_PATH", str(tmp_path))
    init, reason = harness.AifsHarness().smoke_init_time()
    assert init is None and "consecutive" in reason


def test_eval_init_time_needs_the_analysis_120h_later(tmp_path, monkeypatch):
    for t in _times(20):
        (tmp_path / (t.strftime("%Y%m%d%H") + ".grib2")).write_bytes(b"GRIB")
    monkeypatch.setenv("AIM_INPUT_PATH", str(tmp_path))
    init, reason = harness.AifsHarness().eval_init_time()
    assert init is None and "120" in reason


def test_runtime_scope_does_not_contact_the_service(input_dir):
    result = harness.AifsHarness().validate(_config("http://127.0.0.1:9", {CheckScope.RUNTIME}))
    names = [c.name for c in result.checks]
    assert names == ["accelerator_visible", "weights_resolvable", "input_data"]
    assert next(c for c in result.checks if c.name == "input_data").success


def test_weights_dir_without_the_checkpoint_fails(tmp_path, monkeypatch):
    monkeypatch.setattr(aifs_config, "WEIGHTS_DIR", str(tmp_path))
    (tmp_path / aifs_config.LSM_FILE).write_bytes(b"x")
    check = harness.AifsHarness().check_weights_resolvable()
    assert not check.success and aifs_config.CHECKPOINT in check.detail


def test_unhealthy_service_skips_inference_checks(input_dir):
    h = harness.AifsHarness()
    h.health_check = lambda url, timeout_seconds=60: False
    result = h.validate(_config("http://127.0.0.1:9", {CheckScope.OFFLINE}))
    assert not result.success
    assert all(c.skipped for c in result.checks if c.name != "service_health")


def test_lead_zero_far_from_the_analysis_fails():
    scores = _scores()
    scores["rmse"]["z_500"]["0"] = 50.0
    check = harness.AifsHarness.check_lead_zero(scores)
    assert not check.success and "z_500" in check.detail


def test_every_result_name_is_declared(service, weights, monkeypatch):
    handler, url = service
    produced = set()
    for variant_scores, ensemble in ((_scores, False), (_ens_scores, True)):
        monkeypatch.setitem(
            sys.modules, "scoring", types.SimpleNamespace(score_file=lambda *a, s=variant_scores, **k: s())
        )
        monkeypatch.setattr(aifs_config, "ENSEMBLE", ensemble)
        handler.ensemble = ensemble
        if ensemble:
            monkeypatch.setattr(
                harness.AifsHarness,
                "_decode_fields",
                staticmethod(lambda raw, names: {n: np.asarray(v) for n, v in json.loads(raw[3:]).items()}),
            )
        h = harness.AifsHarness()
        for result in (
            h.validate(_config(url)),
            h.benchmark(_config(url, benchmark_n_requests=1)),
            h.evaluate(_config(url)),
        ):
            produced |= {c.name for c in result.checks}
    assert produced == {c.name for c in h.list_checks()}


# ----- Single ---------------------------------------------------------- #


def test_offline_validate_passes_against_a_correct_service(service):
    handler, url = service
    result = harness.AifsHarness().validate(_config(url, {CheckScope.OFFLINE}))
    by_name = {c.name: c for c in result.checks}
    assert result.success, result.to_dict()
    assert set(by_name) == {
        "service_health",
        "predict_smoke",
        "forecast_sanity",
        "bad_input",
        "concurrent_requests",
        "request_fields",
    }
    assert by_name["request_fields"].value == 1.0 and not by_name["request_fields"].gating
    assert not any("seed" in body or "initial_states" in body for body in handler.seen)
    json.dumps(result.to_dict())


def test_bad_input_fails_when_invalid_requests_get_a_forecast(service):
    handler, url = service
    handler.honest = False
    check = harness.AifsHarness().check_bad_input(url, "2026-10-01T06:00", 30)
    assert not check.success and "answered with a forecast" in check.detail


def test_single_harness_flags_an_ens_service(service):
    handler, url = service
    handler.ensemble = True
    _, payload = harness.AifsHarness().run_predict_smoke(url, "2026-10-01T06:00", 30)
    check = harness.AifsHarness().check_forecast_sanity(payload, "2026-10-01T06:00")
    assert not check.success and "ENS" in check.detail


def test_benchmark_reports_latency_and_server_timings(service):
    handler, url = service
    result = harness.AifsHarness().benchmark(_config(url, benchmark_n_requests=3))
    assert result.success
    assert result.metrics["n_requests"] == 3 and result.metrics["forecast_steps"] == 20
    assert result.metrics["forecast_p50_ms"] == 20.0
    assert "num_samples" not in result.metrics
    assert result.checks[0].name == "latency"
    assert not any("num_samples" in body for body in handler.seen)
    json.dumps(result.to_dict())


def test_evaluate_scores_the_forecast_file(service, weights, monkeypatch):
    handler, url = service
    seen = {}

    def score_file(path, input_dir, lsm, names, matrix_source=None):
        seen.update(path=path, names=names)
        return _scores()

    monkeypatch.setitem(sys.modules, "scoring", types.SimpleNamespace(score_file=score_file))
    result = harness.AifsHarness().evaluate(_config(url))
    assert result.success, result.to_dict()
    assert [c.name for c in result.checks] == ["lead_zero", "forecast_skill", harness.ACCURACY_METRIC]
    assert result.metrics[harness.ACCURACY_METRIC] == 230.0
    assert seen["names"] == ["2t", "msl", "z_500", "t_850", "10u", "10v"]
    assert "num_samples" not in handler.seen[-1]
    assert not os.path.exists(seen["path"])
    json.dumps(result.to_dict())


def test_forecast_no_better_than_persistence_fails():
    check = harness.AifsHarness.check_forecast_skill(_scores(worse=True))
    assert not check.success and "msl at 120 h" in check.detail


# ----- ENS ------------------------------------------------------------- #


def test_member_init_times(input_dir):
    h = harness.AifsHarness()
    assert h._member_init_times(2) == ["2026-10-02T00:00"]
    assert h._member_init_times(3) == []


def test_ens_offline_validate_passes_against_a_correct_service(ens_service):
    handler, url = ens_service
    result = harness.AifsHarness().validate(_config(url, {CheckScope.OFFLINE}))
    by_name = {c.name: c for c in result.checks}
    assert result.success, result.to_dict()
    assert {"ensemble_members", "seed_reproducible"} <= set(by_name)
    assert by_name["request_fields"].value == 1.0
    assert "num_samples=yes" in by_name["request_fields"].detail
    assert "initial_states=yes" in by_name["request_fields"].detail
    json.dumps(result.to_dict())


def test_ens_bad_input_covers_members_and_starts(ens_service):
    handler, url = ens_service
    check = harness.AifsHarness().check_bad_input(url, "2026-10-01T06:00", 30)
    assert check.success, check.detail
    sent = [b for b in handler.seen if b.get("num_samples") in (0, aifs_config.MAX_MEMBERS + 1)]
    assert len(sent) == 2
    assert any(b.get("initial_states") == "perturbed" for b in handler.seen)
    handler.honest = False
    assert not harness.AifsHarness().check_bad_input(url, "2026-10-01T06:00", 30).success


def test_seed_that_is_not_honoured_fails(ens_service):
    handler, url = ens_service
    handler.honour_seed = False
    check = harness.AifsHarness().check_seed_reproducible(url, "2026-10-01T06:00", 30)
    assert not check.success and "same seed differs" in check.detail


def test_identical_members_fail(ens_service):
    handler, url = ens_service
    handler.distinct_members = False
    check = harness.AifsHarness().check_ensemble_members(url, "2026-10-01T06:00", 30)
    assert not check.success and "identical at 6 h" in check.detail


def test_ens_harness_flags_a_single_service(service, ens):
    _, url = service
    _, payload = harness.AifsHarness().run_predict_smoke(url, "2026-10-01T06:00", 30)
    check = harness.AifsHarness().check_forecast_sanity(payload, "2026-10-01T06:00")
    assert not check.success and "Single" in check.detail


def test_ens_benchmark_sends_one_seeded_member(ens_service):
    handler, url = ens_service
    result = harness.AifsHarness().benchmark(_config(url, benchmark_n_requests=2))
    assert result.success
    assert result.metrics["num_samples"] == 1 and result.metrics["seed"] == harness.BENCH_SEED
    assert all(b["num_samples"] == 1 and b["seed"] == harness.BENCH_SEED for b in handler.seen)


def test_ens_evaluate_adds_ensemble_scores(ens_service, weights, monkeypatch):
    handler, url = ens_service
    monkeypatch.setitem(sys.modules, "scoring", types.SimpleNamespace(score_file=lambda *a, **k: _ens_scores()))
    result = harness.AifsHarness().evaluate(_config(url, evaluate_num_samples=3))
    assert result.success, result.to_dict()
    assert handler.seen[-1]["num_samples"] == 3 and handler.seen[-1]["seed"] == harness.EVAL_SEED
    by_name = {c.name: c for c in result.checks}
    assert set(by_name) == {
        "lead_zero",
        "forecast_skill",
        harness.ACCURACY_METRIC,
        "ensemble_skill",
        "spread_skill",
        harness.ENS_MEAN_METRIC,
        harness.CRPS_METRIC,
    }
    assert result.metrics[harness.ENS_MEAN_METRIC] == 224.0
    assert result.metrics[harness.ACCURACY_METRIC] == pytest.approx(280.0 * 1.03)
    assert "triples" in by_name["forecast_skill"].detail
    json.dumps(result.to_dict())


def test_ens_evaluate_needs_a_member_dimension(ens_service, weights, monkeypatch):
    _, url = ens_service
    monkeypatch.setitem(sys.modules, "scoring", types.SimpleNamespace(score_file=lambda *a, **k: _scores()))
    result = harness.AifsHarness().evaluate(_config(url))
    assert not result.success
    assert "member dimension" in next(c for c in result.checks if c.name == "ensemble_skill").detail


def test_eval_members_default_and_floor(monkeypatch):
    monkeypatch.delenv("AIM_HARNESS_NUM_SAMPLES", raising=False)
    assert harness.AifsHarness._eval_members(_config()) == harness.DEFAULT_EVAL_MEMBERS
    assert harness.AifsHarness._eval_members(_config(evaluate_num_samples=1)) == harness.DEFAULT_EVAL_MEMBERS
    monkeypatch.setenv("AIM_HARNESS_NUM_SAMPLES", "6")
    assert harness.AifsHarness._eval_members(_config()) == 6


def test_a_member_worse_than_persistence_fails():
    scores = _ens_scores()
    scores["rmse_members"]["msl"]["120"][2] = 600.0
    check = harness.AifsHarness.check_forecast_skill(scores)
    assert not check.success and "msl member 2 at 120 h" in check.detail


def test_identical_members_fail_ensemble_skill():
    check = harness.AifsHarness.check_ensemble_skill(_ens_scores(identical=True))
    assert not check.success and "members barely differ" in check.detail


def test_crps_no_better_than_persistence_fails():
    scores = _ens_scores()
    scores["crps"]["z_500"]["72"] = 950.0
    check = harness.AifsHarness.check_ensemble_skill(scores)
    assert not check.success and "z_500 CRPS at 72 h" in check.detail


@pytest.mark.parametrize("factor, ok", [(1.0, True), (0.1, False), (5.0, False)])
def test_spread_skill_band(factor, ok):
    check = harness.AifsHarness.check_spread_skill(_ens_scores(spread_factor=factor))
    assert check.success is ok, check.detail
