# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Tests for the GP-MoLFormer harness against a stand-in HTTP service; no GPU, torch or model."""

import importlib.util
import json
import os
import random
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

BASE_SRC = Path(__file__).resolve().parents[1] / "src"
ENGINE_SRC = Path(__file__).resolve().parents[3] / "engine" / "gp-molformer" / "src"
if not (ENGINE_SRC / "config.py").is_file():
    pytest.skip("the GP-MoLFormer harness tests need the engine sources in %s" % ENGINE_SRC, allow_module_level=True)

# Other assets' tests in the same run have their own config, scoring and harness modules.
_SOURCES = {
    "canonical_api": ENGINE_SRC,
    "config": ENGINE_SRC,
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
    MODULES = {name: sys.modules.get(name) or _load(name) for name in _SOURCES}
finally:
    for _name, _original in _displaced.items():
        if _original is None:
            sys.modules.pop(_name, None)
        else:
            sys.modules[_name] = _original

model_runner = MODULES["model_runner"]
harness = MODULES["harness"]

from aim_runtime.harness import CheckScope, HarnessConfig  # noqa: E402

MOLECULES = ["CCO", "c1ccccc1", "CC(=O)O", "CCN", "c1ccncc1", "ClCC", "OCC(O)CO", "CC(C)O"]


@pytest.fixture(autouse=True)
def _engine_modules(monkeypatch):
    # The harness imports config and scoring inside its methods.
    for name, module in MODULES.items():
        monkeypatch.setitem(sys.modules, name, module)


class _Service(BaseHTTPRequestHandler):
    """Answers like the GP-MoLFormer service: checks the request, returns seeded SMILES."""

    honest = True
    honour_seed = True
    # Misbehaviours: return this many SMILES fewer than asked; empty replies for one seed; fail scaffold requests.
    short_by = 0
    empty_for_seed = None
    scaffold_status = 200
    model_id = "ibm-research/gp-molformer-uniq"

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
        seed = body.get("seed", 0)
        if self.honest:
            try:
                if any(c not in "CNOclnc1()=[]@+-#" for c in body.get("scaffold", "")):
                    raise ValueError("scaffold holds unknown characters")
                req = model_runner.normalize_request(
                    body.get("num_samples", 100),
                    body.get("scaffold", ""),
                    seed,
                    body.get("temperature", 1.0),
                    body.get("top_k", 0),
                    body.get("max_length", 0),
                    body.get("batch_size", 0),
                )
            except (ValueError, TypeError) as exc:
                return self._send(400, {"error": str(exc)})
            n, scaffold = req.num_samples, req.scaffold
        else:
            n, scaffold = max(int(body.get("num_samples", 1)) if isinstance(body.get("num_samples"), int) else 1, 1), ""
        if scaffold and self.scaffold_status != 200:
            return self._send(self.scaffold_status, {"error": "scaffold generation failed"})
        rng = random.Random(seed if self.honour_seed else None)
        smiles = [
            (scaffold + "c1" if scaffold else rng.choice(MOLECULES)) + "C" * rng.randrange(6)
            for _ in range(max(min(n, 5000) - self.short_by, 0))
        ]
        if seed == self.empty_for_seed:
            smiles = []
        valid = [True] * len(smiles)
        self._send(
            200,
            {
                "smiles": smiles,
                "valid": valid,
                "stats": {"generated": len(smiles), "valid": len(smiles)},
                "seed": seed,
                "device": "cuda",
                "optimizations": {"precision": "fp32"},
                "timings_s": {"generate": 0.01, "score": 0.0},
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


def test_catalog_names_every_check_the_harness_reports():
    names = {c.name for c in harness.GPMolFormerHarness().list_checks()}
    assert len(names) == len(harness.GPMolFormerHarness.CHECKS)
    assert {"service_health", "predict_smoke", "seed_reproducible", "validity", "latency"} <= names


def test_offline_validate_passes_against_an_honest_service(service):
    result = harness.GPMolFormerHarness().validate(_config(service.url, {CheckScope.OFFLINE}))
    checks = _by_name(result)
    assert result.success, [(c.name, c.detail) for c in result.checks]
    assert all(checks[n].success for n in ("bad_input", "seed_reproducible", "scaffold_generation"))
    json.dumps(result.to_dict())


def test_service_that_answers_bad_input_fails_validate(service):
    service.handler.honest = False
    checks = _by_name(harness.GPMolFormerHarness().validate(_config(service.url, {CheckScope.OFFLINE})))
    assert not checks["bad_input"].success
    assert not checks["scaffold_generation"].success


def test_service_that_ignores_the_seed_fails_seed_reproducible(service):
    service.handler.honour_seed = False
    checks = _by_name(harness.GPMolFormerHarness().validate(_config(service.url, {CheckScope.OFFLINE})))
    assert not checks["seed_reproducible"].success


def test_wrong_model_id_fails_models_endpoint(service, monkeypatch):
    monkeypatch.setenv("AIM_ID", "someone/else")
    checks = _by_name(harness.GPMolFormerHarness().validate(_config(service.url, {CheckScope.OFFLINE})))
    assert not checks["models_endpoint"].success


def test_unreachable_service_skips_the_later_checks(monkeypatch):
    monkeypatch.setattr(harness, "HEALTH_POLL_S", 0.05)
    config = _config("http://127.0.0.1:9", {CheckScope.OFFLINE})
    config.timeout_seconds = 1
    result = harness.GPMolFormerHarness().validate(config)
    checks = _by_name(result)
    assert not result.success
    assert not checks["service_health"].success
    assert checks["predict_smoke"].skipped


def test_benchmark_reports_latency_and_molecules_per_second(service):
    result = harness.GPMolFormerHarness().benchmark(
        _config(service.url, {CheckScope.OFFLINE}, benchmark_n_requests=3, benchmark_num_samples=50)
    )
    assert result.success
    assert result.metrics["n_requests"] == 3
    assert result.metrics["num_samples"] == 50
    assert result.metrics["molecules_per_sec"] > 0
    json.dumps(result.to_dict())


def test_evaluate_scores_validity_and_uniqueness(service):
    pytest.importorskip("rdkit")
    result = harness.GPMolFormerHarness().evaluate(_config(service.url, {CheckScope.OFFLINE}, evaluate_num_samples=200))
    checks = _by_name(result)
    assert checks["validity"].value == 1.0
    assert checks["scaffold_validity"].value > 0
    assert result.metrics["num_samples"] == 200
    json.dumps(result.to_dict())


def test_runtime_weights_check_reports_a_download_when_not_cached(tmp_path, monkeypatch):
    monkeypatch.setenv("AIM_CACHE_PATH", str(tmp_path))
    monkeypatch.delenv("HF_HUB_OFFLINE", raising=False)
    check = harness.GPMolFormerHarness().check_weights_resolvable()
    assert check.success
    assert "downloaded at startup" in check.detail
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    assert not harness.GPMolFormerHarness().check_weights_resolvable().success


def test_match_fraction():
    assert harness.match_fraction(["a", "b"], ["a", "c"]) == 0.5
    assert harness.match_fraction([], []) == 0.0
    assert harness.match_fraction(["a"], ["a", "b"]) == 0.0


def test_evaluate_fails_a_truncated_reply(service):
    service.handler.short_by = 199
    result = harness.GPMolFormerHarness().evaluate(_config(service.url, {CheckScope.OFFLINE}, evaluate_num_samples=200))
    checks = _by_name(result)
    assert not result.success
    assert not checks["validity"].success
    assert "1 SMILES for 200 requested" in checks["validity"].detail


def test_evaluate_fails_when_the_scaffold_request_fails(service):
    pytest.importorskip("rdkit")
    service.handler.scaffold_status = 500
    result = harness.GPMolFormerHarness().evaluate(_config(service.url, {CheckScope.OFFLINE}, evaluate_num_samples=50))
    checks = _by_name(result)
    assert not result.success
    assert not checks["scaffold_validity"].success and not checks["scaffold_validity"].skipped
    assert checks["validity"].success


def test_benchmark_does_not_count_a_truncated_reply(service):
    service.handler.short_by = 1
    result = harness.GPMolFormerHarness().benchmark(
        _config(service.url, {CheckScope.OFFLINE}, benchmark_n_requests=2, benchmark_num_samples=20)
    )
    assert not result.success
    assert "19 SMILES for 20 requested" in result.metrics["failures"][0]


def test_seed_check_fails_when_a_reply_is_empty(service):
    service.handler.empty_for_seed = harness.SEED_B
    check = harness.GPMolFormerHarness().check_seed_reproducible(service.url, 30)
    assert not check.success
    assert "0 SMILES for 64 requested" in check.detail


def test_offline_weights_check_needs_the_files_not_just_the_snapshot(tmp_path, monkeypatch):
    config = MODULES["config"]
    monkeypatch.setenv("AIM_CACHE_PATH", str(tmp_path))
    # The check follows AIM_CACHE_PATH, not the HF_HOME the image was built with.
    monkeypatch.setenv("HF_HOME", str(tmp_path / "build-time-hf-home"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    snaps = {}
    for repo, rev in ((config.MODEL_REPO, config.MODEL_REVISION), (config.TOKENIZER_REPO, config.TOKENIZER_REVISION)):
        snaps[repo] = tmp_path / "hub" / ("models--" + repo.replace("/", "--")) / "snapshots" / rev
        snaps[repo].mkdir(parents=True)
    check = harness.GPMolFormerHarness().check_weights_resolvable()
    assert not check.success
    assert "model.safetensors" in check.detail
    for repo, files in ((config.MODEL_REPO, harness.MODEL_FILES), (config.TOKENIZER_REPO, harness.TOKENIZER_FILES)):
        for f in files:
            (snaps[repo] / f).write_text("x")
    assert harness.GPMolFormerHarness().check_weights_resolvable().success
    # A dangling symlink to a missing blob counts as missing.
    target = snaps[config.MODEL_REPO] / "model.safetensors"
    target.unlink()
    target.symlink_to(tmp_path / "blobs" / "missing")
    assert not harness.GPMolFormerHarness().check_weights_resolvable().success


@pytest.mark.parametrize("configured,expected", [(10, 10), (0, harness.DEFAULT_REQUEST_TIMEOUT_S), (1200, 1200)])
def test_request_timeout_honours_the_configured_value(configured, expected):
    config = HarnessConfig(profile={}, service_url="http://x", timeout_seconds=configured)
    assert harness.GPMolFormerHarness._request_timeout(config) == expected
