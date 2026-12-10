# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Tests for the MatterGen harness against a stand-in HTTP service; no GPU, torch or checkpoint."""

import importlib.util
import json
import os
import random
import sys
import threading
import time
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

BASE_SRC = Path(__file__).resolve().parents[1] / "src"
ENGINE_SRC = Path(__file__).resolve().parents[3] / "engine" / "mattergen" / "src"
if not (ENGINE_SRC / "config.py").is_file():
    pytest.skip("the MatterGen harness tests need the engine sources in %s" % ENGINE_SRC, allow_module_level=True)

# Other assets' tests in the same run have their own config, runner and harness modules.
_SOURCES = {
    "canonical_api": ENGINE_SRC,
    "config": ENGINE_SRC,
    "model_runner": ENGINE_SRC,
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
    MODULES = {name: sys.modules.get(name) or _load(name) for name in _SOURCES}
finally:
    for _name, _original in _displaced.items():
        if _original is None:
            sys.modules.pop(_name, None)
        else:
            sys.modules[_name] = _original

config = MODULES["config"]
model_runner = MODULES["model_runner"]
harness = MODULES["harness"]

from aim_runtime.harness import CheckResultType, CheckScope, HarnessConfig  # noqa: E402

ELEMENTS = ["Li", "O", "Mg", "Si", "Fe", "Cu", "Na", "Cl"]


@pytest.fixture(autouse=True)
def _engine_modules(monkeypatch):
    # The harness imports config inside its methods.
    for name, module in MODULES.items():
        monkeypatch.setitem(sys.modules, name, module)


class _Service(BaseHTTPRequestHandler):
    """Answers like the MatterGen service: checks the request, returns seeded fake structures."""

    honest = True
    honour_seed = True
    honour_conditioning = True
    short_by = 0  # return this many structures fewer than asked for
    drop_stat = None  # leave this key out of stats
    stall_s = 0.0  # wait this long before answering a POST, like a hung service
    model_id = "microsoft/mattergen"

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
        if self.path == "/health":
            return self._send(200, {"status": "ok"})
        if self.path == "/v1/models":
            return self._send(200, {"object": "list", "data": [{"id": self.model_id, "object": "model"}]})
        return self._send(404, {})

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        time.sleep(self.stall_s)
        seed = body.get("seed", 0)
        if self.honest:
            try:
                req = model_runner.normalize_request(
                    body.get("checkpoint", ""),
                    body.get("num_samples", 16),
                    body.get("batch_size", 0),
                    body.get("properties"),
                    body.get("guidance"),
                    seed,
                )
            except (ValueError, TypeError) as exc:
                return self._send(400, {"error": str(exc)})
            n, checkpoint, props = req.num_samples, req.checkpoint, req.properties_dict
        else:
            n = body.get("num_samples") if isinstance(body.get("num_samples"), int) and body["num_samples"] > 0 else 1
            checkpoint, props = body.get("checkpoint") or "mattergen_base", {}
        rng = random.Random(seed if self.honour_seed else None)
        pool = ELEMENTS
        if self.honour_conditioning and "chemical_system" in props:
            pool = props["chemical_system"].split("-")
        structures = []
        for _ in range(max(0, min(n, 2000) - self.short_by)):
            elements = sorted(set(rng.sample(pool, min(len(pool), rng.randint(1, 3)))))
            sg = props.get("space_group") if rng.random() < 0.5 else 1
            structures.append(
                {
                    "cif": "data_x\n_cell_length_a 4.0\n",
                    "formula": "".join(elements),
                    "num_atoms": rng.randint(2, 20),
                    "elements": elements,
                    "space_group": sg,
                    "valid": True,
                }
            )
        stats = {
            "generated": len(structures),
            "valid": len(structures),
            "unique_formulas": len({s["formula"] for s in structures}),
            "unique_structures": len(structures),
        }
        if "chemical_system" in props:
            wanted = set(props["chemical_system"].split("-"))
            stats["chemical_system_within"] = sum(1 for s in structures if set(s["elements"]) <= wanted)
            stats["chemical_system_exact"] = sum(1 for s in structures if set(s["elements"]) == wanted)
        if "space_group" in props:
            stats["space_group_match"] = sum(1 for s in structures if s["space_group"] == props["space_group"])
        stats.pop(self.drop_stat, None)
        self._send(
            200,
            {
                "structures": structures,
                "stats": stats,
                "checkpoint": checkpoint,
                "seed": seed,
                "device": "cuda",
                "optimizations": {"precision": "fp32"},
                "timings_s": {"generate": 0.5, "score": 0.0},
            },
        )


@pytest.fixture
def service():
    handler = type("Handler", (_Service,), {})
    server = ThreadingHTTPServer(("127.0.0.1", 0), handler)
    thread = threading.Thread(target=server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True)
    thread.start()
    yield types.SimpleNamespace(url="http://127.0.0.1:%d" % server.server_port, handler=handler)
    server.shutdown()
    server.server_close()


def _config(url, scopes, **extra):
    return HarnessConfig(profile={}, service_url=url, check_scopes=set(scopes), timeout_seconds=30, extra=extra)


def _by_name(result):
    return {c.name: c for c in result.checks}


def test_catalog_names_every_check_the_harness_reports(service):
    names = {c.name for c in harness.MatterGenHarness().list_checks()}
    assert len(names) == len(harness.MatterGenHarness.CHECKS)
    reported = set()
    for method in ("validate", "evaluate", "benchmark"):
        result = getattr(harness.MatterGenHarness(), method)(
            _config(service.url, {CheckScope.RUNTIME, CheckScope.OFFLINE}, benchmark_n_requests=1)
        )
        reported |= {c.name for c in result.checks}
    assert reported == names


def test_offline_validate_passes_against_an_honest_service(service):
    result = harness.MatterGenHarness().validate(_config(service.url, {CheckScope.OFFLINE}))
    assert result.success, [(c.name, c.detail) for c in result.checks if not c.success]
    assert len(result.checks) == 7
    json.dumps(result.to_dict())


def test_service_that_answers_bad_input_fails_validate(service):
    service.handler.honest = False
    checks = _by_name(harness.MatterGenHarness().validate(_config(service.url, {CheckScope.OFFLINE})))
    assert not checks["bad_input"].success


def test_service_that_ignores_the_seed_fails_seed_reproducible(service):
    service.handler.honour_seed = False
    checks = _by_name(harness.MatterGenHarness().validate(_config(service.url, {CheckScope.OFFLINE})))
    assert not checks["seed_reproducible"].success


def test_service_that_ignores_the_chemical_system_fails(service):
    service.handler.honour_conditioning = False
    checks = _by_name(harness.MatterGenHarness().validate(_config(service.url, {CheckScope.OFFLINE})))
    assert not checks["chemical_system_conditioning"].success
    evaluated = _by_name(harness.MatterGenHarness().evaluate(_config(service.url, {CheckScope.OFFLINE})))
    assert not evaluated["chemical_system_adherence"].success


def test_wrong_model_id_fails_models_endpoint(service, monkeypatch):
    monkeypatch.setenv("AIM_ID", "someone/else")
    checks = _by_name(harness.MatterGenHarness().validate(_config(service.url, {CheckScope.OFFLINE})))
    assert not checks["models_endpoint"].success


def test_unreachable_service_skips_the_later_checks(monkeypatch):
    monkeypatch.setattr(harness, "HEALTH_POLL_S", 0.05)
    config = _config("http://127.0.0.1:9", {CheckScope.OFFLINE})
    config.timeout_seconds = 1
    result = harness.MatterGenHarness().validate(config)
    checks = _by_name(result)
    assert not result.success
    assert not checks["service_health"].success
    assert checks["predict_smoke"].skipped


def test_benchmark_reports_latency_and_structures_per_second(service):
    result = harness.MatterGenHarness().benchmark(
        _config(service.url, {CheckScope.OFFLINE}, benchmark_n_requests=3, benchmark_num_samples=8)
    )
    assert result.success
    assert result.metrics["n_requests"] == 3
    assert result.metrics["num_samples"] == 8
    assert result.metrics["structures_per_sec"] == pytest.approx(16.0)
    json.dumps(result.to_dict())


def test_evaluate_scores_validity_and_conditioning(service):
    result = harness.MatterGenHarness().evaluate(
        _config(service.url, {CheckScope.OFFLINE}, evaluate_num_samples=40, evaluate_num_conditional=20)
    )
    checks = _by_name(result)
    assert result.success, [(c.name, c.detail) for c in result.checks]
    assert checks["validity"].value == 1.0
    assert checks["chemical_system_adherence"].value == 1.0
    assert 0.0 <= checks["space_group_match"].value <= 1.0
    assert result.metrics["num_samples"] == 40
    json.dumps(result.to_dict())


def _checkpoint_files(directory):
    (directory / "checkpoints").mkdir(parents=True)
    (directory / "config.yaml").write_text("{}")
    (directory / "checkpoints" / "last.ckpt").write_bytes(b"x")


def test_runtime_checkpoint_check_reports_what_is_cached(tmp_path, monkeypatch):
    # The engine's cache, not HF_HOME (fixed when the image is built), is where checkpoints are looked for.
    monkeypatch.setattr(config, "HF_CACHE_DIR", str(tmp_path / "hub"))
    monkeypatch.setattr(config, "LOCAL_REPO_DIR", str(tmp_path / "microsoft" / "mattergen"))
    monkeypatch.setenv("HF_HOME", str(tmp_path / "build-time-hf-home"))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    check = harness.MatterGenHarness().check_checkpoints_resolvable()
    assert check.success and "cached: none" in check.detail
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert not harness.MatterGenHarness().check_checkpoints_resolvable().success
    snapshot = tmp_path / "hub" / "models--microsoft--mattergen" / "snapshots" / config.HF_REVISION
    _checkpoint_files(snapshot / "checkpoints" / "mattergen_base")
    check = harness.MatterGenHarness().check_checkpoints_resolvable()
    assert check.success and "cached: mattergen_base (Hugging Face cache)" in check.detail


def test_runtime_checkpoint_check_recognises_the_download_to_cache_layout(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "HF_CACHE_DIR", str(tmp_path / "hub"))
    monkeypatch.setattr(config, "LOCAL_REPO_DIR", str(tmp_path / "microsoft" / "mattergen"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    for name in ("mattergen_base", "chemical_system"):
        _checkpoint_files(tmp_path / "microsoft" / "mattergen" / "checkpoints" / name)
    check = harness.MatterGenHarness().check_checkpoints_resolvable()
    assert check.success
    assert "mattergen_base (plain directory)" in check.detail and "chemical_system (plain directory)" in check.detail


def test_runtime_checkpoint_check_ignores_the_plain_directory_under_another_revision(tmp_path, monkeypatch):
    # The engine uses that layout only at the pinned revision, so the check must not count it otherwise.
    monkeypatch.setattr(config, "HF_CACHE_DIR", str(tmp_path / "hub"))
    monkeypatch.setattr(config, "LOCAL_REPO_DIR", str(tmp_path / "microsoft" / "mattergen"))
    monkeypatch.setattr(config, "HF_REVISION", "f" * 40)
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    _checkpoint_files(tmp_path / "microsoft" / "mattergen" / "checkpoints" / "mattergen_base")
    check = harness.MatterGenHarness().check_checkpoints_resolvable()
    assert not check.success and "mattergen_base" in check.detail


@pytest.mark.parametrize("value", ["TRUE", "on", "Yes"])
def test_runtime_checkpoint_check_reads_hf_hub_offline_like_huggingface_hub(tmp_path, monkeypatch, value):
    monkeypatch.setattr(config, "HF_CACHE_DIR", str(tmp_path / "hub"))
    monkeypatch.setattr(config, "LOCAL_REPO_DIR", str(tmp_path / "microsoft" / "mattergen"))
    monkeypatch.setenv("HF_HUB_OFFLINE", value)
    assert not harness.MatterGenHarness().check_checkpoints_resolvable().success


def test_runtime_checkpoint_check_needs_every_preloaded_checkpoint_offline(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "HF_CACHE_DIR", str(tmp_path / "hub"))
    monkeypatch.setattr(config, "LOCAL_REPO_DIR", str(tmp_path / "microsoft" / "mattergen"))
    monkeypatch.setattr(config, "PRELOAD", ["mattergen_base", "chemical_system"])
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    _checkpoint_files(tmp_path / "microsoft" / "mattergen" / "checkpoints" / "mattergen_base")
    check = harness.MatterGenHarness().check_checkpoints_resolvable()
    assert not check.success and "chemical_system" in check.detail
    _checkpoint_files(tmp_path / "microsoft" / "mattergen" / "checkpoints" / "chemical_system")
    assert harness.MatterGenHarness().check_checkpoints_resolvable().success


def test_evaluate_sample_count_does_not_reach_benchmark(service, monkeypatch):
    # AIM_HARNESS_NUM_SAMPLES sizes evaluate; benchmark keeps its own size, and its batch stays within the limit.
    monkeypatch.setenv("AIM_HARNESS_NUM_SAMPLES", "300")
    result = harness.MatterGenHarness().benchmark(_config(service.url, {CheckScope.OFFLINE}, benchmark_n_requests=1))
    assert result.success and result.metrics["num_samples"] == harness.DEFAULT_BENCH_SAMPLES
    monkeypatch.setenv("AIM_HARNESS_BENCHMARK_NUM_SAMPLES", "300")
    result = harness.MatterGenHarness().benchmark(_config(service.url, {CheckScope.OFFLINE}, benchmark_n_requests=1))
    assert result.success, result.metrics.get("failures")
    assert result.metrics["num_samples"] == 300


def test_structure_problems_spots_mismatches():
    good = {
        "structures": [{"cif": "_cell_length_a 1", "num_atoms": 2, "valid": True}],
        "stats": {"generated": 1, "valid": 1},
    }
    assert harness.structure_problems(good, 1) == []
    assert harness.structure_problems(good, 2)
    assert harness.structure_problems(dict(good, stats={"generated": 1, "valid": 0}), 1)
    assert harness.structure_problems("x", 1) == ["response is not an object"]


def test_requests_name_mattergen_base_whatever_the_default_checkpoint(service, monkeypatch):
    # The engine's default checkpoint is configurable; the harness must still test mattergen_base.
    monkeypatch.setattr(config, "DEFAULT_CHECKPOINT", "mp_20_base")
    result = harness.MatterGenHarness().validate(_config(service.url, {CheckScope.OFFLINE}))
    assert result.success, [(c.name, c.detail) for c in result.checks if not c.success]
    monkeypatch.setattr(config, "DEFAULT_CHECKPOINT", "dft_band_gap")
    assert _by_name(harness.MatterGenHarness().validate(_config(service.url, {CheckScope.OFFLINE})))[
        "bad_input"
    ].success


def test_evaluate_fails_a_short_response_as_a_score_without_a_value(service):
    service.handler.short_by = 3
    result = harness.MatterGenHarness().evaluate(_config(service.url, {CheckScope.OFFLINE}))
    checks = _by_name(result)
    assert not result.success
    assert checks["validity"].result_type == CheckResultType.SCORE and checks["validity"].value is None
    assert "61 structures, 64 requested" in checks["validity"].detail
    assert result.metrics["validity"] is None
    json.dumps(result.to_dict())


def test_evaluate_fails_a_missing_stat_instead_of_crashing(service):
    service.handler.drop_stat = "chemical_system_within"
    checks = _by_name(harness.MatterGenHarness().evaluate(_config(service.url, {CheckScope.OFFLINE})))
    assert not checks["chemical_system_adherence"].success
    assert checks["chemical_system_adherence"].result_type == CheckResultType.SCORE
    assert checks["chemical_system_adherence"].value is None
    assert checks["validity"].success


def test_bad_input_gives_up_quickly_on_a_service_that_does_not_answer(service, monkeypatch):
    # Invalid requests are refused before the GPU, so they get a short timeout, not the generation one.
    # check_bad_input posts every case in cases (10 today) in sequence, each timing out against the
    # stalled service, so this constant is paid once per case.
    monkeypatch.setattr(harness, "BAD_INPUT_TIMEOUT_S", 0.05)
    service.handler.stall_s = 1.0
    start = time.monotonic()
    check = harness.MatterGenHarness().check_bad_input(service.url, timeout=1200)
    assert not check.success and "no answer" in check.detail
    assert time.monotonic() - start < 25
