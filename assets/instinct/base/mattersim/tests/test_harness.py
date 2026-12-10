# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Tests for the MatterSim harness against a stand-in HTTP service; no GPU, torch or checkpoint."""

import importlib.util
import json
import os
import sys
import threading
import types
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

BASE_SRC = Path(__file__).resolve().parents[1] / "src"
ENGINE_SRC = Path(__file__).resolve().parents[3] / "engine" / "mattersim" / "src"
if not (ENGINE_SRC / "config.py").is_file():
    pytest.skip("the MatterSim harness tests need the engine sources in %s" % ENGINE_SRC, allow_module_level=True)

# Other assets' tests in the same run have their own config, fixtures and harness modules.
_SOURCES = {
    "canonical_api": ENGINE_SRC,
    "config": ENGINE_SRC,
    "model_runner": ENGINE_SRC,
    "fixtures": BASE_SRC,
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
fixtures = MODULES["fixtures"]
harness = MODULES["harness"]

from aim_runtime.harness import CheckScope, HarnessConfig  # noqa: E402


@pytest.fixture(autouse=True)
def _engine_modules(monkeypatch):
    # The harness imports config and model_runner inside its methods.
    for name, module in MODULES.items():
        monkeypatch.setitem(sys.modules, name, module)


def _zeros(n):
    return [[0.0, 0.0, 0.0] for _ in range(n)]


def _scaled(atoms, volume_per_atom):
    """``atoms`` with its cell and positions scaled to the given volume per atom."""
    n = len(atoms["symbols"])
    f = (volume_per_atom * n / fixtures.volume(atoms["cell"])) ** (1.0 / 3.0)
    return {k: [[x * f for x in row] for row in atoms[k]] for k in ("cell", "positions")}


class _Service(BaseHTTPRequestHandler):
    """Answers like the MatterSim service, from the fixtures' reference values.

    The rattled silicon cell gets an energy linear in the positions, so its
    forces are the reference forces and agree with a finite difference.
    """

    honest = True
    honour_model = True
    energy_offset = 0.0
    model_id = "microsoft/mattersim"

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

    def _check(self, body):
        structs = body.get("structures")
        if not isinstance(structs, list) or not structs:
            raise ValueError("structures must be a non-empty list")
        for s in structs:
            data = s.get("data") if isinstance(s, dict) else None
            if not isinstance(s, dict) or s.get("format") != "atoms" or not isinstance(data, dict):
                raise ValueError("only the atoms format is understood here")
            if data.get("pbc", True) is not True or fixtures.volume(data["cell"]) < 0.1:
                raise ValueError("bad cell")
            if any(sym not in ("Si", "Ga", "As", "Na", "Cl", "Mg", "O", "Cu", "Al", "Fe") for sym in data["symbols"]):
                raise ValueError("unknown element")
        return model_runner.normalize_request(
            body.get("task", "predict"),
            body.get("model", ""),
            body.get("compute_forces", True),
            body.get("compute_stress", True),
            body.get("relax"),
        )

    def _predict(self, model, data):
        ref = fixtures.REFERENCE[model]
        n = len(data["symbols"])
        for name, crystal in fixtures.CRYSTALS.items():
            if data == crystal:
                c = ref["crystals"][name]
                stress = [[c["stress_GPa"][i] if i == j else 0.0 for j in range(3)] for i in range(3)]
                return n * c["energy_per_atom_eV"], _zeros(n), stress
        base = fixtures.RATTLED_SI
        if n != len(base["symbols"]):
            # A benchmark supercell.
            return -5.0 * n, _zeros(n), _zeros(3)
        forces = ref["rattled_si"]["forces_first8_eV_per_A"] + _zeros(n - 8)
        energy = n * ref["rattled_si"]["energy_per_atom_eV"]
        for p, p0, f in zip(data["positions"], base["positions"], forces, strict=True):
            energy -= sum(fi * (x - x0) for fi, x, x0 in zip(f, p, p0, strict=True))
        return energy, forces, _zeros(3)

    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])) or b"{}")
        if self.honest:
            try:
                req = self._check(body)
            except (ValueError, TypeError, KeyError) as exc:
                return self._send(400, {"error": str(exc)})
            task, model = req.task, req.model
        else:
            task, model = body.get("task", "predict"), "1M"
            if not isinstance(body.get("structures"), list) or not body["structures"]:
                body["structures"] = [fixtures.as_request(fixtures.CRYSTALS["Si-diamond"])]
        model = model if self.honour_model else "1M"
        results = []
        for s in body["structures"]:
            data = s.get("data") if isinstance(s, dict) and isinstance(s.get("data"), dict) else None
            data = data or fixtures.CRYSTALS["Si-diamond"]
            n = len(data["symbols"])
            if task == "relax":
                relaxed = dict(data)
                energy = n * fixtures.REFERENCE[model]["rattled_si"]["energy_per_atom_eV"] - 1.0
                for name, strained in fixtures.STRAINED.items():
                    if data == strained:
                        relaxed.update(_scaled(data, fixtures.REFERENCE[model]["relaxed"][name]["volume_per_atom_A3"]))
                        energy = n * fixtures.REFERENCE[model]["relaxed"][name]["energy_per_atom_eV"]
                item = {"energy_eV": energy, "forces_eV_per_A": _zeros(n), "stress_GPa": _zeros(3)}
                item["initial_energy_eV"] = energy + 1.0
                item["relaxed"] = {
                    "cif": "data_x\n_cell_length_a 1\n",
                    "cell": relaxed["cell"],
                    "steps": 10,
                    "converged": True,
                }
            else:
                energy, forces, stress = self._predict(model, data)
                item = {"energy_eV": energy, "forces_eV_per_A": forces, "stress_GPa": stress}
            item["energy_eV"] += self.energy_offset * n
            item.update(num_atoms=n, energy_per_atom_eV=item["energy_eV"] / n, max_force_eV_per_A=0.0)
            results.append(item)
        self._send(
            200,
            {
                "results": results,
                "task": task,
                "model": model,
                "device": "cuda",
                "optimizations": {"precision": "fp32"},
                "timings_s": {"parse": 0.0, "compute": 0.01},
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
    names = {c.name for c in harness.MatterSimHarness().list_checks()}
    assert len(names) == len(harness.MatterSimHarness.CHECKS)
    reported = set()
    for method in ("validate", "evaluate", "benchmark"):
        result = getattr(harness.MatterSimHarness(), method)(
            _config(service.url, {CheckScope.RUNTIME, CheckScope.OFFLINE}, benchmark_n_requests=1)
        )
        reported |= {c.name for c in result.checks}
    assert reported == names


def test_offline_validate_passes_against_an_honest_service(service):
    result = harness.MatterSimHarness().validate(_config(service.url, {CheckScope.OFFLINE}))
    assert result.success, [(c.name, c.detail) for c in result.checks if not c.success]
    assert len(result.checks) == 9
    json.dumps(result.to_dict())


def test_service_that_answers_bad_input_fails_validate(service):
    service.handler.honest = False
    checks = _by_name(harness.MatterSimHarness().validate(_config(service.url, {CheckScope.OFFLINE})))
    assert not checks["bad_input"].success


def test_service_that_ignores_the_model_fails_model_selection(service):
    service.handler.honour_model = False
    checks = _by_name(harness.MatterSimHarness().validate(_config(service.url, {CheckScope.OFFLINE})))
    assert not checks["model_selection"].success


def test_wrong_model_id_fails_models_endpoint(service, monkeypatch):
    monkeypatch.setenv("AIM_ID", "someone/else")
    checks = _by_name(harness.MatterSimHarness().validate(_config(service.url, {CheckScope.OFFLINE})))
    assert not checks["models_endpoint"].success


def test_unreachable_service_skips_the_later_checks(monkeypatch):
    monkeypatch.setattr(harness, "HEALTH_POLL_S", 0.05)
    config = _config("http://127.0.0.1:9", {CheckScope.OFFLINE})
    config.timeout_seconds = 1
    result = harness.MatterSimHarness().validate(config)
    checks = _by_name(result)
    assert not result.success
    assert not checks["service_health"].success
    assert checks["predict_smoke"].skipped
    assert checks["relax_converges"].skipped


def test_benchmark_reports_latency_and_atoms_per_second(service):
    result = harness.MatterSimHarness().benchmark(
        _config(
            service.url,
            {CheckScope.OFFLINE},
            benchmark_n_requests=3,
            benchmark_num_structures=2,
            benchmark_supercell=1,
        )
    )
    assert result.success
    assert result.metrics["n_requests"] == 3
    assert result.metrics["atoms_per_structure"] == 8
    assert result.metrics["atoms_per_sec"] == pytest.approx(16 / 0.01)
    json.dumps(result.to_dict())


def test_evaluate_passes_when_the_service_matches_the_reference(service):
    result = harness.MatterSimHarness().evaluate(_config(service.url, {CheckScope.OFFLINE}))
    assert result.success, [(c.name, c.detail) for c in result.checks]
    assert result.metrics["energy_error_eV_per_atom"] == {"1M": 0.0, "5M": 0.0}
    json.dumps(result.to_dict())


def test_evaluate_fails_on_an_energy_shift(service):
    service.handler.energy_offset = 0.01
    checks = _by_name(harness.MatterSimHarness().evaluate(_config(service.url, {CheckScope.OFFLINE})))
    assert not checks["energy_error"].success
    assert checks["energy_error"].value == pytest.approx(0.01)
    assert checks["force_error"].success


def test_runtime_checkpoint_check_reports_a_download_when_not_cached(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", str(tmp_path))
    check = harness.MatterSimHarness().check_checkpoints_resolvable()
    assert check.success
    assert "downloaded from GitHub at startup" in check.detail
    for model in config.CHECKPOINTS:
        path = Path(model_runner.checkpoint_path(model))
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"x")
    assert "in the cache" in harness.MatterSimHarness().check_checkpoints_resolvable().detail


def test_fixtures_are_consistent():
    assert fixtures.supercell_atoms(2) == len(fixtures.RATTLED_SI["symbols"]) == 64
    assert fixtures.diamond_supercell("Si", 5.43, 2, rattle=0.08, seed=7) == fixtures.RATTLED_SI
    for model in harness.MODELS:
        ref = fixtures.REFERENCE[model]
        assert set(ref["crystals"]) == set(fixtures.CRYSTALS)
        assert set(ref["relaxed"]) == set(fixtures.STRAINED)
        assert len(ref["rattled_si"]["forces_first8_eV_per_A"]) == 8
    for index, _axis in fixtures.FD_PROBES:
        assert index < 64


def test_result_problems_spots_missing_and_misshapen_fields():
    good = {
        "energy_eV": -10.0,
        "energy_per_atom_eV": -5.0,
        "num_atoms": 2,
        "forces_eV_per_A": _zeros(2),
        "stress_GPa": _zeros(3),
    }
    assert harness.result_problems(good, 2) == []
    assert harness.result_problems(dict(good, forces_eV_per_A=_zeros(1)), 2)
    assert harness.result_problems(dict(good, energy_eV=float("nan")), 2)
    assert harness.result_problems(dict(good, stress_GPa=[[0.0]]), 2)
    assert harness.result_problems("x", 2) == ["result is not an object"]
