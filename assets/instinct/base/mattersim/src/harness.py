# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# No `from __future__ import annotations` here; postponed annotations break
# harness discovery.

"""Harness for MatterSim served over HTTP via BentoML.

Checks talk to the running service; the CLI starts and stops it. ``fixtures``
(the structures and their CPU reference values) sits in the same directory and
uses the standard library only; the engine's ``config`` and ``model_runner`` are
imported only inside the runtime checks, so ``list-checks`` stays free of torch
and MatterSim.
"""

import json
import logging
import math
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import fixtures

from aim_runtime.harness import (
    CheckInfo,
    CheckResult,
    CheckResultType,
    CheckScope,
    HarnessResult,
    ModelHarness,
    failed,
    passed,
    skipped,
)

logger = logging.getLogger(__name__)

HEALTH_PATH = "/health"
MODELS_PATH = "/v1/models"
PREDICT_PATH = "/v1/inference"
HEALTH_POLL_S = 2.0
MIN_REQUEST_TIMEOUT_S = 600

MODELS = ("1M", "5M")
DEFAULT_BENCH_REQUESTS = 5
DEFAULT_BENCH_STRUCTURES = 16
DEFAULT_BENCH_REPEAT = 3

# Served results against the fp32 CPU reference. A GPU differs from the CPU in
# summation order only, far below these.
ENERGY_TOL_EV_PER_ATOM = 0.001
STRESS_TOL_GPA = 0.05
FORCE_TOL_EV_PER_A = 0.005
VOLUME_TOL_FRACTION = 0.005
# A symmetric crystal has zero force on every atom.
SYMMETRIC_FORCE_TOL = 0.001
# Same structure alone or in a batch of others.
BATCH_TOL_EV_PER_ATOM = 1e-4
# Force against the central difference of the energy: absolute plus relative.
FD_TOL_ABS = 0.02
FD_TOL_REL = 0.02


def latency_stats(latencies_ms: list[float]) -> dict[str, float]:
    """Summary statistics over wall-clock millisecond samples; ``{}`` for none."""
    if not latencies_ms:
        return {}
    s = sorted(latencies_ms)
    n = len(s)
    total_s = sum(s) / 1000.0
    return {
        "mean_ms": round(statistics.fmean(s), 1),
        "p50_ms": round(s[n // 2], 1),
        "p95_ms": round(s[min(n - 1, int(n * 0.95))], 1),
        "min_ms": round(s[0], 1),
        "max_ms": round(s[-1], 1),
        "throughput_req_per_sec": round(n / total_s, 4) if total_s > 0 else 0.0,
    }


def _finite_matrix(value, rows, cols):
    return (
        isinstance(value, list)
        and len(value) == rows
        and all(
            isinstance(r, list) and len(r) == cols and all(isinstance(x, int | float) and math.isfinite(x) for x in r)
            for r in value
        )
    )


def result_problems(result: Any, num_atoms: int) -> list[str]:
    """What is wrong with one entry of ``results`` from a predict with forces and stress."""
    if not isinstance(result, dict):
        return ["result is not an object"]
    problems = []
    for key in ("energy_eV", "energy_per_atom_eV"):
        value = result.get(key)
        if not isinstance(value, int | float) or not math.isfinite(value):
            problems.append("%s=%r" % (key, value))
    if result.get("num_atoms") != num_atoms:
        problems.append("num_atoms=%r, expected %d" % (result.get("num_atoms"), num_atoms))
    if not _finite_matrix(result.get("forces_eV_per_A"), num_atoms, 3):
        problems.append("forces are not %d finite 3-vectors" % num_atoms)
    if not _finite_matrix(result.get("stress_GPa"), 3, 3):
        problems.append("stress is not a finite 3x3 matrix")
    return problems


def mean_abs(pairs) -> float:
    pairs = list(pairs)
    return sum(abs(a - b) for a, b in pairs) / len(pairs) if pairs else 0.0


class MatterSimHarness(ModelHarness):
    ENGINE = "bentoml"
    ENV_PREFIX = "MATTERSIM"

    CHECKS = [
        CheckInfo(
            name="accelerator_visible",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.RUNTIME,
            description="torch sees a GPU inside the container, and its name is reported.",
        ),
        CheckInfo(
            name="checkpoints_resolvable",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.RUNTIME,
            description="Reports whether the cache already holds the 1M and 5M checkpoints of the pinned commit, "
            "or the service will download them from GitHub at startup.",
        ),
        CheckInfo(
            name="service_health",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="HTTP GET /health answers 200; it forwards to BentoML's /healthz.",
        ),
        CheckInfo(
            name="models_endpoint",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="HTTP GET /v1/models lists one model whose id is AIM_ID when that is set.",
        ),
        CheckInfo(
            name="predict_smoke",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="HTTP POST /v1/inference with seven small crystals answers 200 with one result each: finite "
            "energy, one force per atom and a 3x3 stress, and every force below 0.001 eV/Å, as symmetry requires.",
        ),
        CheckInfo(
            name="model_selection",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="The 1M and 5M checkpoints both answer, echo the model asked for, and give different "
            "energies for the same crystal.",
        ),
        CheckInfo(
            name="bad_input",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="Invalid /v1/inference requests (no structures, unknown format, unparsable CIF, a 2D or "
            "zero-volume cell, unknown element, unknown task or model, relax options out of range, wrong types). "
            "Fails if any is answered with results, or the service stops answering; a 500 rather than a 4xx is a "
            "warning.",
        ),
        CheckInfo(
            name="concurrent_requests",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="Two requests of 2 and 5 structures at once: each answer holds its own number of results, "
            "and /health stays 200 throughout.",
        ),
        CheckInfo(
            name="batch_consistency",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="Each crystal's energy is the same, to 1e-4 eV/atom, predicted alone and in one request with "
            "the others.",
        ),
        CheckInfo(
            name="force_consistency",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="On a rattled 64-atom silicon cell, four force components match the central difference of "
            "the energy (step 0.01 Å) to within 0.02 eV/Å plus 2%.",
        ),
        CheckInfo(
            name="relax_converges",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="Relaxing the rattled silicon cell (atoms only) to fmax 0.01 eV/Å converges, lowers the "
            "energy, and returns a parsable CIF of the relaxed structure.",
        ),
        CheckInfo(
            name="latency",
            result_type=CheckResultType.SCORE,
            scope=CheckScope.OFFLINE,
            description="Median wall-clock latency (ms) of predict requests on silicon supercells. The number of "
            "requests, structures per request and supercell size come from --config (benchmark_n_requests, "
            "benchmark_num_structures, benchmark_supercell) or AIM_HARNESS_NUM_REQUESTS, AIM_HARNESS_NUM_STRUCTURES "
            "and AIM_HARNESS_SUPERCELL; by default 5 requests of 16 3x3x3 cells.",
        ),
        CheckInfo(
            name="energy_error",
            result_type=CheckResultType.SCORE,
            scope=CheckScope.OFFLINE,
            description="Largest difference (eV/atom) from the fp32 CPU reference over seven crystals and a rattled "
            "silicon cell, for both checkpoints; above 0.001 fails.",
        ),
        CheckInfo(
            name="stress_error",
            result_type=CheckResultType.SCORE,
            scope=CheckScope.OFFLINE,
            description="Largest difference (GPa) of a diagonal stress component from the fp32 CPU reference over "
            "seven crystals, for both checkpoints; above 0.05 fails.",
        ),
        CheckInfo(
            name="force_error",
            result_type=CheckResultType.SCORE,
            scope=CheckScope.OFFLINE,
            description="Mean absolute difference (eV/Å) of the forces on eight atoms of a rattled silicon cell from "
            "the fp32 CPU reference, worse of both checkpoints; above 0.005 fails.",
        ),
        CheckInfo(
            name="relaxed_volume_error",
            result_type=CheckResultType.SCORE,
            scope=CheckScope.OFFLINE,
            description="Largest relative difference of the volume after a cell relaxation of three strained "
            "crystals from the fp32 CPU reference, for both checkpoints; above 0.005 fails.",
        ),
    ]

    def list_checks(self):
        return list(self.CHECKS)

    def health_check(self, service_url, timeout_seconds=60):
        """Poll ``GET /health`` until it answers 200, or the timeout expires."""
        deadline = time.monotonic() + timeout_seconds
        while True:
            if self._health_ok(service_url):
                return True
            if time.monotonic() >= deadline:
                return False
            time.sleep(HEALTH_POLL_S)

    @staticmethod
    def _health_ok(service_url):
        """One ``GET /health``; True only for a 200."""
        try:
            with urlopen(Request(service_url + HEALTH_PATH), timeout=5) as resp:
                return resp.status == 200
        except (HTTPError, URLError, OSError) as exc:
            logger.debug("health probe failed: %s", exc)
            return False

    # ----- validate ----------------------------------------------------- #

    def validate(self, config):
        checks: list[CheckResult] = []
        if CheckScope.RUNTIME in config.check_scopes:
            checks += [self.check_accelerator_visible(), self.check_checkpoints_resolvable()]

        if CheckScope.OFFLINE in config.check_scopes:
            url = config.resolve_service_url()
            timeout = self._request_timeout(config)
            healthy = self.health_check(url, timeout_seconds=min(config.timeout_seconds, 60))
            checks.append(
                passed("service_health", url + HEALTH_PATH)
                if healthy
                else failed("service_health", "no 200 from " + url + HEALTH_PATH)
            )
            later = (
                "models_endpoint",
                "predict_smoke",
                "model_selection",
                "bad_input",
                "concurrent_requests",
                "batch_consistency",
                "force_consistency",
                "relax_converges",
            )
            if not healthy:
                checks += [skipped(name, "service is not healthy") for name in later]
            else:
                checks.append(self.check_models_endpoint(url))
                smoke = self.check_predict_smoke(url, timeout)
                checks.append(smoke)
                if smoke.success:
                    checks.append(self.check_model_selection(url, timeout))
                    checks.append(self.check_bad_input(url, timeout))
                    checks.append(self.check_concurrent_requests(url, timeout))
                    checks.append(self.check_batch_consistency(url, timeout))
                    checks.append(self.check_force_consistency(url, timeout))
                    checks.append(self.check_relax_converges(url, timeout))
                else:
                    checks += [skipped(name, "predict_smoke failed") for name in later[2:]]

        if not checks:
            return HarnessResult(success=False, summary="mattersim validation: no check scope selected")
        ran = [c for c in checks if not c.skipped]
        ok = all(c.success for c in checks if c.gating)
        return HarnessResult(
            success=ok,
            summary="mattersim validation: %d/%d checks passed, %d skipped"
            % (sum(c.success for c in ran), len(ran), len(checks) - len(ran)),
            checks=checks,
        )

    # ----- benchmark ---------------------------------------------------- #

    def benchmark(self, config):
        """Wall-clock latency of predict requests on rattled silicon supercells.

        Requests, structures per request and supercell size come from ``--config`` (``benchmark_n_requests``,
        ``benchmark_num_structures``, ``benchmark_supercell``), then ``AIM_HARNESS_NUM_REQUESTS``,
        ``AIM_HARNESS_NUM_STRUCTURES`` and ``AIM_HARNESS_SUPERCELL``, then the defaults; the profile cannot set
        them, because the runtime passes only fixed profile keys.
        """
        url = config.resolve_service_url()
        if not self.health_check(url, timeout_seconds=min(config.timeout_seconds, 60)):
            return HarnessResult(success=False, summary="Cannot benchmark: service unreachable at " + url)

        n = self._positive(config, "benchmark_n_requests", "AIM_HARNESS_NUM_REQUESTS", DEFAULT_BENCH_REQUESTS)
        count = self._positive(
            config, "benchmark_num_structures", "AIM_HARNESS_NUM_STRUCTURES", DEFAULT_BENCH_STRUCTURES
        )
        repeat = self._positive(config, "benchmark_supercell", "AIM_HARNESS_SUPERCELL", DEFAULT_BENCH_REPEAT)
        atoms = fixtures.as_request(fixtures.diamond_supercell("Si", 5.43, repeat, rattle=0.05, seed=11))
        per_structure = fixtures.supercell_atoms(repeat)
        body = {"structures": [atoms] * count}
        timeout = self._request_timeout(config)
        latencies_ms: list[float] = []
        compute_ms: list[float] = []
        failures: list[str] = []
        optimizations: dict[str, Any] = {}
        device = None
        for i in range(n):
            t0 = time.perf_counter()
            status, payload = self._post(url, body, timeout)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if status != 200 or not isinstance(payload, dict):
                failures.append("req %d: %s %s" % (i, status, str(payload)[:160]))
                continue
            latencies_ms.append(elapsed_ms)
            timings = payload.get("timings_s") or {}
            if "compute" in timings:
                compute_ms.append(float(timings["compute"]) * 1000.0)
            optimizations = payload.get("optimizations") or optimizations
            device = payload.get("device") or device

        if not latencies_ms:
            return HarnessResult(
                success=False, summary="All %d benchmark requests failed" % n, metrics={"failures": failures}
            )
        stats = latency_stats(latencies_ms)
        compute_p50 = latency_stats(compute_ms).get("p50_ms")
        total_atoms = count * per_structure
        ok = not failures
        detail = "%d/%d ok; p50=%.1f ms p95=%.1f ms for %d structures of %d atoms per request" % (
            len(latencies_ms),
            n,
            stats["p50_ms"],
            stats["p95_ms"],
            count,
            per_structure,
        )
        metrics = dict(
            stats,
            compute_p50_ms=compute_p50,
            atoms_per_sec=round(total_atoms / (compute_p50 / 1000.0), 1) if compute_p50 else None,
            structures_per_request=count,
            atoms_per_structure=per_structure,
            n_requests=n,
            succeeded=len(latencies_ms),
            failures=failures,
            device=device,
            optimizations=optimizations,
        )
        return HarnessResult(
            success=ok,
            summary="mattersim benchmark: p50=%.1f ms over %d/%d requests of %d atoms"
            % (stats["p50_ms"], len(latencies_ms), n, total_atoms),
            checks=[CheckResult("latency", CheckResultType.SCORE, ok, stats["p50_ms"], detail)],
            metrics=metrics,
        )

    # ----- evaluate ----------------------------------------------------- #

    def evaluate(self, config):
        """Energies, stresses, forces and relaxed volumes of both checkpoints against the fp32 CPU reference."""
        url = config.resolve_service_url()
        if not self.health_check(url, timeout_seconds=min(config.timeout_seconds, 60)):
            return HarnessResult(success=False, summary="Cannot evaluate: service unreachable at " + url)
        timeout = self._request_timeout(config)
        names = list(fixtures.CRYSTALS)
        energy, stress, force, volume = {}, {}, {}, {}
        problems = []
        device = None
        for model in MODELS:
            ref = fixtures.REFERENCE[model]
            structs = [fixtures.as_request(fixtures.CRYSTALS[n]) for n in names] + [
                fixtures.as_request(fixtures.RATTLED_SI)
            ]
            status, payload = self._post(url, {"structures": structs, "model": model}, timeout)
            results = payload.get("results") if isinstance(payload, dict) else None
            if status != 200 or not isinstance(results, list) or len(results) != len(structs):
                problems.append("%s predict -> %s %s" % (model, status, str(payload)[:160]))
                continue
            device = payload.get("device") or device
            try:
                diffs = [
                    abs(r["energy_per_atom_eV"] - ref["crystals"][n]["energy_per_atom_eV"])
                    for n, r in zip(names, results, strict=False)
                ]
                diffs.append(abs(results[-1]["energy_per_atom_eV"] - ref["rattled_si"]["energy_per_atom_eV"]))
                energy[model] = max(diffs)
                stress[model] = max(
                    abs(r["stress_GPa"][i][i] - ref["crystals"][n]["stress_GPa"][i])
                    for n, r in zip(names, results, strict=False)
                    for i in range(3)
                )
                got = [x for row in results[-1]["forces_eV_per_A"][:8] for x in row]
                want = [x for row in ref["rattled_si"]["forces_first8_eV_per_A"] for x in row]
                force[model] = mean_abs(zip(got, want, strict=True))
            except (KeyError, IndexError, TypeError) as exc:
                problems.append("%s predict response is malformed: %s" % (model, exc))
                continue
            relaxed_names = list(fixtures.STRAINED)
            status, payload = self._post(
                url,
                {
                    "structures": [fixtures.as_request(fixtures.STRAINED[n]) for n in relaxed_names],
                    "model": model,
                    "task": "relax",
                    "relax": {"fmax": fixtures.RELAX_FMAX, "max_steps": fixtures.RELAX_STEPS, "relax_cell": True},
                },
                timeout,
            )
            results = payload.get("results") if isinstance(payload, dict) else None
            if status != 200 or not isinstance(results, list) or len(results) != len(relaxed_names):
                problems.append("%s relax -> %s %s" % (model, status, str(payload)[:160]))
                continue
            try:
                volume[model] = max(
                    abs(
                        fixtures.volume(r["relaxed"]["cell"]) / r["num_atoms"] / ref["relaxed"][n]["volume_per_atom_A3"]
                        - 1
                    )
                    for n, r in zip(relaxed_names, results, strict=True)
                )
            except (KeyError, TypeError, ZeroDivisionError) as exc:
                problems.append("%s relax response is malformed: %s" % (model, exc))

        def score(name, values, tol, unit, digits):
            if len(values) != len(MODELS):
                return failed(name, "; ".join(problems) or "no result")
            worst = max(values.values())
            detail = "worst %.*g %s (%s), tolerance %g" % (
                digits,
                worst,
                unit,
                ", ".join("%s %.*g" % (m, digits, v) for m, v in values.items()),
                tol,
            )
            return CheckResult(name, CheckResultType.SCORE, worst <= tol, round(worst, 6), detail)

        checks = [
            score("energy_error", energy, ENERGY_TOL_EV_PER_ATOM, "eV/atom", 3),
            score("stress_error", stress, STRESS_TOL_GPA, "GPa", 3),
            score("force_error", force, FORCE_TOL_EV_PER_A, "eV/Å", 3),
            score("relaxed_volume_error", volume, VOLUME_TOL_FRACTION, "relative", 3),
        ]
        metrics = {
            "energy_error_eV_per_atom": {m: round(v, 6) for m, v in energy.items()},
            "stress_error_GPa": {m: round(v, 5) for m, v in stress.items()},
            "force_error_eV_per_A": {m: round(v, 6) for m, v in force.items()},
            "relaxed_volume_error": {m: round(v, 6) for m, v in volume.items()},
            "models": list(MODELS),
            "num_crystals": len(names),
            "problems": problems,
            "device": device,
        }
        ok = all(c.success for c in checks if c.gating)
        return HarnessResult(
            success=ok,
            summary="mattersim evaluation against the fp32 CPU reference: %d/%d checks within tolerance"
            % (sum(c.success for c in checks), len(checks)),
            checks=checks,
            metrics=metrics,
        )

    # ----- runtime checks ----------------------------------------------- #

    def check_accelerator_visible(self):
        try:
            import torch  # noqa: PLC0415

            ok = torch.cuda.is_available()
            detail = (
                "%d GPU(s): %s" % (torch.cuda.device_count(), torch.cuda.get_device_name(0))
                if ok
                else "torch sees no GPU; map /dev/kfd and /dev/dri into the container"
            )
        except Exception as exc:  # noqa: BLE001
            ok, detail = False, "torch import failed: %s" % exc
        return CheckResult("accelerator_visible", CheckResultType.PASS_FAIL, ok, ok, detail)

    def check_checkpoints_resolvable(self):
        """Whether the pinned checkpoints are cached, without downloading them."""
        try:
            import config as engine_config  # noqa: PLC0415
            import model_runner  # noqa: PLC0415

            missing = [
                m for m in sorted(engine_config.CHECKPOINTS) if not os.path.isfile(model_runner.checkpoint_path(m))
            ]
        except Exception as exc:  # noqa: BLE001
            return failed("checkpoints_resolvable", "could not read the engine config: %s" % exc)
        if not missing:
            return passed("checkpoints_resolvable", "1M and 5M checkpoints are in the cache")
        return passed(
            "checkpoints_resolvable",
            "not cached yet, downloaded from GitHub at startup: %s at %s"
            % (", ".join(missing), engine_config.CHECKPOINT_REVISION[:12]),
        )

    # ----- offline checks ----------------------------------------------- #

    def check_models_endpoint(self, url):
        try:
            with urlopen(Request(url + MODELS_PATH), timeout=10) as resp:
                body = json.loads(resp.read().decode())
        except (HTTPError, URLError, OSError, ValueError) as exc:
            return failed("models_endpoint", "GET %s failed: %s" % (MODELS_PATH, exc))
        ids = [m.get("id") for m in body.get("data", []) if isinstance(m, dict)] if isinstance(body, dict) else []
        want = os.environ.get("AIM_ID")
        if len(ids) != 1 or (want and ids[0] != want):
            return failed("models_endpoint", "ids %r, expected one%s" % (ids, " equal to %r" % want if want else ""))
        return passed("models_endpoint", ids[0])

    def _predict(self, url, structures, timeout, **fields):
        """POST a predict; ``(results, error)`` with results None on any failure."""
        status, payload = self._post(url, dict(fields, structures=structures), timeout)
        results = payload.get("results") if isinstance(payload, dict) else None
        if status != 200 or not isinstance(results, list) or len(results) != len(structures):
            return None, "POST %s -> %s %s" % (PREDICT_PATH, status, str(payload)[:200])
        return results, payload

    def check_predict_smoke(self, url, timeout):
        names = list(fixtures.CRYSTALS)
        structs = [fixtures.as_request(fixtures.CRYSTALS[n]) for n in names]
        results, payload = self._predict(url, structs, timeout)
        if results is None:
            return failed("predict_smoke", payload)
        problems = []
        worst = 0.0
        for n, r in zip(names, results, strict=True):
            bad = result_problems(r, len(fixtures.CRYSTALS[n]["symbols"]))
            if bad:
                problems.append("%s: %s" % (n, ", ".join(bad)))
                continue
            worst = max(worst, max(abs(x) for row in r["forces_eV_per_A"] for x in row))
        if not problems and worst > SYMMETRIC_FORCE_TOL:
            problems.append("largest force on a symmetric crystal is %.2g eV/Å" % worst)
        if problems:
            return failed("predict_smoke", "; ".join(problems))
        return passed(
            "predict_smoke",
            "%d crystals, largest force %.1e eV/Å, model %s on %s"
            % (len(names), worst, payload.get("model"), payload.get("device")),
        )

    def check_model_selection(self, url, timeout):
        si = [fixtures.as_request(fixtures.CRYSTALS["Si-diamond"])]
        energies = {}
        for model in MODELS:
            results, payload = self._predict(url, si, timeout, model=model)
            if results is None:
                return failed("model_selection", "%s: %s" % (model, payload))
            if payload.get("model") != model:
                return failed("model_selection", "asked for %s, response says %r" % (model, payload.get("model")))
            energies[model] = results[0].get("energy_per_atom_eV")
        detail = ", ".join("%s %.5f eV/atom" % (m, e) for m, e in energies.items())
        if energies["1M"] == energies["5M"]:
            return failed("model_selection", "same energy from both checkpoints: " + detail)
        return passed("model_selection", detail)

    def check_bad_input(self, url, timeout):
        si = fixtures.as_request(fixtures.CRYSTALS["Si-diamond"])
        si_data = fixtures.CRYSTALS["Si-diamond"]
        cases = [
            ("no structures", {"structures": []}),
            ("structures missing", {}),
            ("structures not a list", {"structures": "Si"}),
            ("unknown format", {"structures": [{"format": "xyz", "data": "Si 0 0 0"}]}),
            ("unparsable CIF", {"structures": [{"format": "cif", "data": "data_x\n_cell_length_a 1\n"}]}),
            ("2D cell", {"structures": [{"format": "atoms", "data": dict(si_data, pbc=[True, True, False])}]}),
            (
                "zero-volume cell",
                {"structures": [{"format": "atoms", "data": dict(si_data, cell=[[1, 0, 0], [0, 1, 0], [0, 0, 0]])}]},
            ),
            ("unknown element", {"structures": [{"format": "atoms", "data": dict(si_data, symbols=["Si", "Og"])}]}),
            ("unknown task", {"structures": [si], "task": "md"}),
            ("unknown model", {"structures": [si], "model": "50M"}),
            ("relax options on predict", {"structures": [si], "relax": {"fmax": 0.1}}),
            ("fmax 0", {"structures": [si], "task": "relax", "relax": {"fmax": 0}}),
            ("max_steps 0", {"structures": [si], "task": "relax", "relax": {"max_steps": 0}}),
            ("compute_forces not a boolean", {"structures": [si], "compute_forces": "maybe"}),
        ]
        answered, unanswered, unhandled = [], [], []
        for name, body in cases:
            status, payload = self._post(url, body, timeout)
            if status == 200:
                answered.append(name)
            elif status == 0:
                unanswered.append("%s: %s" % (name, payload))
            elif status >= 500:
                unhandled.append("%s -> %s" % (name, status))
        if not self.health_check(url, timeout_seconds=30):
            return failed("bad_input", "service stopped answering after bad input")
        if answered:
            return failed("bad_input", "answered with results: " + "; ".join(answered))
        if unanswered:
            return failed("bad_input", "no answer: " + "; ".join(unanswered))
        warnings = ["refused with 500 rather than 4xx: " + "; ".join(unhandled)] if unhandled else []
        return passed("bad_input", "%d invalid requests, all refused" % len(cases), warnings=warnings)

    def check_concurrent_requests(self, url, timeout):
        si = fixtures.as_request(fixtures.RATTLED_SI)
        sizes = [2, 5]
        with ThreadPoolExecutor(max_workers=len(sizes) + 1) as pool:
            futures = [pool.submit(self._post, url, {"structures": [si] * n}, timeout) for n in sizes]
            health = pool.submit(self._health_during, url, futures)
            results = [f.result() for f in futures]
            health_ok = health.result()
        problems = []
        for n, (status, payload) in zip(sizes, results, strict=True):
            got = len(payload.get("results") or []) if isinstance(payload, dict) else None
            if status != 200 or got != n:
                problems.append("%d structures -> %s, %s results" % (n, status, got))
        if not health_ok:
            problems.append("/health stopped answering 200 during the requests")
        if problems:
            return failed("concurrent_requests", "; ".join(problems))
        return passed("concurrent_requests", "requests of %s structures answered together" % sizes)

    def _health_during(self, url, futures):
        ok = True
        while not all(f.done() for f in futures):
            ok = ok and self._health_ok(url)
            time.sleep(0.5)
        return ok

    def check_batch_consistency(self, url, timeout):
        names = list(fixtures.CRYSTALS)
        structs = [fixtures.as_request(fixtures.CRYSTALS[n]) for n in names]
        together, err = self._predict(url, structs, timeout)
        if together is None:
            return failed("batch_consistency", err)
        worst, where = 0.0, ""
        for n, s, r in zip(names, structs, together, strict=True):
            alone, err = self._predict(url, [s], timeout)
            if alone is None:
                return failed("batch_consistency", "%s alone: %s" % (n, err))
            diff = abs(alone[0]["energy_per_atom_eV"] - r["energy_per_atom_eV"])
            if diff >= worst:
                worst, where = diff, n
        detail = "largest difference %.2g eV/atom (%s)" % (worst, where)
        if worst > BATCH_TOL_EV_PER_ATOM:
            return failed("batch_consistency", detail)
        return passed("batch_consistency", detail)

    def check_force_consistency(self, url, timeout):
        base = fixtures.RATTLED_SI
        structs = [fixtures.as_request(base)]
        for index, axis in fixtures.FD_PROBES:
            for sign in (1, -1):
                structs.append(fixtures.as_request(fixtures.displaced(base, index, axis, sign * fixtures.FD_STEP)))
        results, err = self._predict(url, structs, timeout, compute_stress=False)
        if results is None:
            return failed("force_consistency", err)
        forces = results[0]["forces_eV_per_A"]
        problems, lines = [], []
        for k, (index, axis) in enumerate(fixtures.FD_PROBES):
            plus, minus = results[1 + 2 * k]["energy_eV"], results[2 + 2 * k]["energy_eV"]
            fd = -(plus - minus) / (2 * fixtures.FD_STEP)
            got = forces[index][axis]
            lines.append("F[%d][%d] %.4f vs %.4f" % (index, axis, got, fd))
            if abs(got - fd) > FD_TOL_ABS + FD_TOL_REL * abs(fd):
                problems.append(lines[-1])
        if problems:
            return failed("force_consistency", "force differs from -dE/dx: " + "; ".join(problems))
        return passed("force_consistency", "; ".join(lines))

    def check_relax_converges(self, url, timeout):
        body = {
            "structures": [fixtures.as_request(fixtures.RATTLED_SI)],
            "task": "relax",
            "relax": {"fmax": fixtures.RELAX_FMAX, "max_steps": fixtures.RELAX_STEPS},
        }
        status, payload = self._post(url, body, timeout)
        results = payload.get("results") if isinstance(payload, dict) else None
        if status != 200 or not isinstance(results, list) or len(results) != 1:
            return failed("relax_converges", "POST -> %s %s" % (status, str(payload)[:200]))
        r = results[0]
        relaxed = r.get("relaxed") or {}
        problems = result_problems(r, len(fixtures.RATTLED_SI["symbols"]))
        if relaxed.get("converged") is not True:
            problems.append("not converged after %s steps" % relaxed.get("steps"))
        energy, initial = r.get("energy_eV"), r.get("initial_energy_eV")
        if not problems and (not isinstance(initial, int | float) or not energy < initial):
            problems.append("energy %r is not below the initial %r" % (energy, initial))
        if "_cell_length_a" not in str(relaxed.get("cif", "")):
            problems.append("no CIF of the relaxed structure in the response")
        detail = "%s steps, energy %.4f -> %.4f eV, largest force %.4f eV/Å" % (
            relaxed.get("steps"),
            r.get("initial_energy_eV") or 0.0,
            r.get("energy_eV") or 0.0,
            r.get("max_force_eV_per_A") or 0.0,
        )
        if problems:
            return failed("relax_converges", "; ".join(problems) + "; " + detail)
        return passed("relax_converges", detail)

    # ----- helpers ------------------------------------------------------ #

    @staticmethod
    def _positive(config, key, env, default):
        for raw in (config.get(key), os.environ.get(env)):
            try:
                n = int(raw)
            except (TypeError, ValueError):
                continue
            if n >= 1:
                return n
        return default

    @staticmethod
    def _request_timeout(config):
        return max(int(config.timeout_seconds or 0), MIN_REQUEST_TIMEOUT_S)

    @staticmethod
    def _post(url: str, body: dict, timeout: int) -> tuple[int, Any]:
        """POST ``/v1/inference``; ``(status, decoded body)``, status 0 when nothing answered."""
        req = Request(url + PREDICT_PATH, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
        try:
            with urlopen(req, timeout=timeout) as resp:
                raw, status = resp.read(), resp.status
        except HTTPError as exc:
            raw, status = exc.read(), exc.code
        except (URLError, OSError) as exc:
            return 0, str(exc)
        try:
            return status, json.loads(raw.decode())
        except ValueError:
            return status, raw[:200].decode(errors="replace")
