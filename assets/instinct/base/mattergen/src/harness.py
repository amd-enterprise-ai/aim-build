# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# No `from __future__ import annotations` here; postponed annotations break
# harness discovery.

"""Harness for MatterGen served over HTTP via BentoML.

Checks talk to the running service; the CLI starts and stops it. ``config`` is
the engine's module in the same directory, imported only inside the runtime
checks, so ``list-checks`` stays free of torch and MatterGen.
"""

import json
import logging
import os
import statistics
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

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
# The CLI's default --timeout is 300 s. Every structure goes through the full reverse diffusion, and the
# first request for a conditional checkpoint downloads it first, so the larger requests here (evaluate's
# 64 structures) can outlast that; generation requests get at least this long.
MIN_REQUEST_TIMEOUT_S = 1200
# The service checks a request before it waits for the GPU, so it refuses invalid input at once. A short
# timeout for those requests keeps a hung service from holding validate for ten long timeouts in a row.
BAD_INPUT_TIMEOUT_S = 30

# Unconditional requests name this checkpoint, so MATTERGEN_DEFAULT_CHECKPOINT cannot change what they test.
BASE_CHECKPOINT = "mattergen_base"
SMOKE_SAMPLES = 8
SEED_A, SEED_B = 7, 8
CHEMICAL_SYSTEM = "Li-O"
SPACE_GROUP = 225
BENCH_SEED = 100
EVAL_SEED = 1000
DEFAULT_BENCH_REQUESTS = 3
DEFAULT_BENCH_SAMPLES = 16
# The engine's default MATTERGEN_MAX_BATCH_SIZE, used when its config cannot be read.
DEFAULT_MAX_BATCH_SIZE = 256
DEFAULT_EVAL_SAMPLES = 64
DEFAULT_EVAL_CONDITIONAL = 32

# Below this share of structurally valid unconditional samples the model or the
# scatter operations are broken; MatterGen's own samples are almost all valid.
MIN_VALIDITY = 0.8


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


def structure_problems(payload: Any, n: int) -> list[str]:
    """What is wrong with a generation response that should hold ``n`` structures."""
    if not isinstance(payload, dict):
        return ["response is not an object"]
    structures = payload.get("structures")
    if not isinstance(structures, list) or len(structures) != n:
        return ["%s structures, expected %d" % (len(structures) if isinstance(structures, list) else structures, n)]
    problems = []
    for i, s in enumerate(structures):
        if not isinstance(s, dict) or "_cell_length_a" not in str(s.get("cif", "")):
            problems.append("structure %d has no CIF" % i)
        elif not isinstance(s.get("num_atoms"), int) or s["num_atoms"] < 1:
            problems.append("structure %d has num_atoms %r" % (i, s.get("num_atoms")))
    stats = payload.get("stats") or {}
    if stats.get("generated") != n or stats.get("valid") != sum(
        1 for s in structures if isinstance(s, dict) and s.get("valid")
    ):
        problems.append("stats %r disagree with the structures" % {k: stats.get(k) for k in ("generated", "valid")})
    return problems[:5]


class MatterGenHarness(ModelHarness):
    ENGINE = "bentoml"
    ENV_PREFIX = "MATTERGEN"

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
            description="Reports which MatterGen checkpoints of the pinned Hugging Face commit are already in the "
            "cache; the others are downloaded on first use. Fails only when HF_HUB_OFFLINE is set and a checkpoint "
            "the service loads at startup (the default and MATTERGEN_PRELOAD) is not cached.",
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
            description="HTTP POST /v1/inference for 8 unconditional structures answers 200 with one CIF per "
            "structure, stats that agree with them, and the requested seed and checkpoint.",
        ),
        CheckInfo(
            name="bad_input",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="Invalid /v1/inference requests (unknown checkpoint, num_samples 0 or too many, a property "
            "the checkpoint does not condition on, an unknown element, a space group out of range, guidance without "
            "properties, wrong types). Fails if any is answered with structures, or the service stops answering; a "
            "500 rather than a 4xx is a warning.",
        ),
        CheckInfo(
            name="concurrent_requests",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="Two requests of 2 and 4 structures at once: each answer holds its own number of "
            "structures, and /health stays 200 throughout.",
        ),
        CheckInfo(
            name="seed_reproducible",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="Two 8-structure requests with the same seed give the same number of atoms per structure "
            "(drawn before sampling), and a different seed does not. Formulas that differ for the same seed are a "
            "warning: GPU reductions are not bit-reproducible, and the diffusion amplifies that.",
        ),
        CheckInfo(
            name="chemical_system_conditioning",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="The chemical_system checkpoint, asked for 8 structures in Li-O, returns only structures "
            "made of Li and O. Also loads a second checkpoint on demand.",
        ),
        CheckInfo(
            name="latency",
            result_type=CheckResultType.SCORE,
            scope=CheckScope.OFFLINE,
            description="Median wall-clock latency (ms) of unconditional mattergen_base requests. The number of "
            "requests and structures per request come from --config (benchmark_n_requests, benchmark_num_samples) "
            "or AIM_HARNESS_NUM_REQUESTS and AIM_HARNESS_BENCHMARK_NUM_SAMPLES; by default 3 requests of 16.",
        ),
        CheckInfo(
            name="validity",
            result_type=CheckResultType.SCORE,
            scope=CheckScope.OFFLINE,
            description="Share of unconditional mattergen_base structures that are structurally valid (no two atoms "
            "closer than 0.5 Å); below 0.8 fails.",
        ),
        CheckInfo(
            name="formula_uniqueness",
            result_type=CheckResultType.SCORE,
            scope=CheckScope.OFFLINE,
            description="Share of distinct reduced formulas among the unconditional structures. Does not gate.",
        ),
        CheckInfo(
            name="chemical_system_adherence",
            result_type=CheckResultType.SCORE,
            scope=CheckScope.OFFLINE,
            description="Share of chemical_system structures asked for Li-O that contain only Li and O; below 1.0 "
            "fails (the element mask guarantees it).",
        ),
        CheckInfo(
            name="space_group_match",
            result_type=CheckResultType.SCORE,
            scope=CheckScope.OFFLINE,
            description="Share of space_group structures asked for space group 225 whose symmetry (symprec 0.1) is "
            "225. Does not gate.",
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
                "bad_input",
                "concurrent_requests",
                "seed_reproducible",
                "chemical_system_conditioning",
            )
            if not healthy:
                checks += [skipped(name, "service is not healthy") for name in later]
            else:
                checks.append(self.check_models_endpoint(url))
                smoke = self.check_predict_smoke(url, timeout)
                checks.append(smoke)
                if smoke.success:
                    checks.append(self.check_bad_input(url, timeout))
                    checks.append(self.check_concurrent_requests(url, timeout))
                    checks.append(self.check_seed_reproducible(url, timeout))
                    checks.append(self.check_chemical_system_conditioning(url, timeout))
                else:
                    checks += [skipped(name, "predict_smoke failed") for name in later[2:]]

        if not checks:
            return HarnessResult(success=False, summary="mattergen validation: no check scope selected")
        ran = [c for c in checks if not c.skipped]
        ok = all(c.success for c in checks if c.gating)
        return HarnessResult(
            success=ok,
            summary="mattergen validation: %d/%d checks passed, %d skipped"
            % (sum(c.success for c in ran), len(ran), len(checks) - len(ran)),
            checks=checks,
        )

    # ----- benchmark ---------------------------------------------------- #

    def benchmark(self, config):
        """Wall-clock latency of unconditional generation.

        Requests and structures per request come from ``--config`` (``benchmark_n_requests``,
        ``benchmark_num_samples``), then ``AIM_HARNESS_NUM_REQUESTS`` and ``AIM_HARNESS_BENCHMARK_NUM_SAMPLES``,
        then the defaults; the profile cannot set them, because the runtime passes only fixed profile keys.
        """
        url = config.resolve_service_url()
        if not self.health_check(url, timeout_seconds=min(config.timeout_seconds, 60)):
            return HarnessResult(success=False, summary="Cannot benchmark: service unreachable at " + url)

        n = self._positive(config, "benchmark_n_requests", "AIM_HARNESS_NUM_REQUESTS", DEFAULT_BENCH_REQUESTS)
        # Not AIM_HARNESS_NUM_SAMPLES: that sizes evaluate, and a value meant for it must not reach benchmark.
        samples = self._positive(
            config, "benchmark_num_samples", "AIM_HARNESS_BENCHMARK_NUM_SAMPLES", DEFAULT_BENCH_SAMPLES
        )
        body = {
            "checkpoint": BASE_CHECKPOINT,
            "num_samples": samples,
            "batch_size": min(samples, self._max_batch_size()),
            "seed": BENCH_SEED,
            "uniqueness": False,
        }
        timeout = self._request_timeout(config)
        latencies_ms: list[float] = []
        generate_ms: list[float] = []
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
            if "generate" in timings:
                generate_ms.append(float(timings["generate"]) * 1000.0)
            optimizations = payload.get("optimizations") or optimizations
            device = payload.get("device") or device

        if not latencies_ms:
            return HarnessResult(
                success=False, summary="All %d benchmark requests failed" % n, metrics={"failures": failures}
            )
        stats = latency_stats(latencies_ms)
        gen_p50 = latency_stats(generate_ms).get("p50_ms")
        ok = not failures
        detail = "%d/%d ok; p50=%.1f ms p95=%.1f ms for %d structures per request" % (
            len(latencies_ms),
            n,
            stats["p50_ms"],
            stats["p95_ms"],
            samples,
        )
        metrics = dict(
            stats,
            generate_p50_ms=gen_p50,
            structures_per_sec=round(samples / (gen_p50 / 1000.0), 3) if gen_p50 else None,
            num_samples=samples,
            seed=BENCH_SEED,
            n_requests=n,
            succeeded=len(latencies_ms),
            failures=failures,
            device=device,
            optimizations=optimizations,
        )
        return HarnessResult(
            success=ok,
            summary="mattergen benchmark: p50=%.1f ms over %d/%d requests of %d structures"
            % (stats["p50_ms"], len(latencies_ms), n, samples),
            checks=[CheckResult("latency", CheckResultType.SCORE, ok, stats["p50_ms"], detail)],
            metrics=metrics,
        )

    # ----- evaluate ----------------------------------------------------- #

    def evaluate(self, config):
        """Validity and uniqueness of unconditional samples, and adherence of two conditional checkpoints."""
        url = config.resolve_service_url()
        if not self.health_check(url, timeout_seconds=min(config.timeout_seconds, 60)):
            return HarnessResult(success=False, summary="Cannot evaluate: service unreachable at " + url)
        n = self._positive(config, "evaluate_num_samples", "AIM_HARNESS_NUM_SAMPLES", DEFAULT_EVAL_SAMPLES)
        nc = self._positive(config, "evaluate_num_conditional", "AIM_HARNESS_NUM_CONDITIONAL", DEFAULT_EVAL_CONDITIONAL)
        timeout = self._request_timeout(config)
        runs = {}
        for name, body in (
            ("unconditional", {"checkpoint": BASE_CHECKPOINT, "num_samples": n, "seed": EVAL_SEED}),
            (
                "chemical_system",
                {
                    "checkpoint": "chemical_system",
                    "properties": {"chemical_system": CHEMICAL_SYSTEM},
                    "num_samples": nc,
                    "seed": EVAL_SEED,
                    "uniqueness": False,
                },
            ),
            (
                "space_group",
                {
                    "checkpoint": "space_group",
                    "properties": {"space_group": SPACE_GROUP},
                    "num_samples": nc,
                    "seed": EVAL_SEED,
                    "uniqueness": False,
                },
            ),
        ):
            status, payload = self._post(url, body, timeout)
            stats = payload.get("stats") if isinstance(payload, dict) else None
            runs[name] = (status, stats, payload)

        requested = {"unconditional": n, "chemical_system": nc, "space_group": nc}

        def score(name, run, key, gate, fmt):
            # Every failure is still a SCORE check, with no value, so the result keeps the catalog's types.
            status, stats, payload = runs[run]
            if status != 200 or not isinstance(stats, dict):
                detail = "%s request -> %s %s" % (run, status, str(payload)[:160])
                return CheckResult(name, CheckResultType.SCORE, False, None, detail)
            count, generated = stats.get(key), stats.get("generated")
            if not isinstance(count, int) or not isinstance(generated, int):
                detail = "%s response has no stats %r" % (run, key if not isinstance(count, int) else "generated")
                return CheckResult(name, CheckResultType.SCORE, False, None, detail)
            if generated != requested[run]:
                detail = "%s returned %d structures, %d requested" % (run, generated, requested[run])
                return CheckResult(name, CheckResultType.SCORE, False, None, detail)
            value = count / generated
            ok = gate is None or value >= gate
            return CheckResult(name, CheckResultType.SCORE, ok, round(value, 4), fmt % (count, generated))

        checks = [
            score("validity", "unconditional", "valid", MIN_VALIDITY, "%d/%d structurally valid (need >= 80%%)"),
            score("formula_uniqueness", "unconditional", "unique_formulas", None, "%d distinct formulas of %d"),
            score(
                "chemical_system_adherence",
                "chemical_system",
                "chemical_system_within",
                1.0,
                "%d/%d contain only Li and O",
            ),
            score("space_group_match", "space_group", "space_group_match", None, "%d/%d have space group 225"),
        ]
        unconditional = runs["unconditional"][1] or {}
        metrics = {
            "num_samples": n,
            "num_conditional": nc,
            "seed": EVAL_SEED,
            "validity": checks[0].value if not checks[0].skipped else None,
            "unique_structures": unconditional.get("unique_structures"),
            "chemical_system": CHEMICAL_SYSTEM,
            "chemical_system_exact": (runs["chemical_system"][1] or {}).get("chemical_system_exact"),
            "space_group": SPACE_GROUP,
            "device": (
                (runs["unconditional"][2] or {}).get("device") if isinstance(runs["unconditional"][2], dict) else None
            ),
        }
        ok = all(c.success for c in checks if c.gating)
        return HarnessResult(
            success=ok,
            summary="mattergen evaluation: %d/%d checks within their gates"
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
        """Which checkpoints are cached, in either layout the engine reads, without downloading or hashing."""
        try:
            import config as engine_config  # noqa: PLC0415

            # The engine reads AIM_CACHE_PATH/<repo>/checkpoints/<name> (what download-to-cache writes; its
            # SHA-256 is checked when it loads, and it is ignored unless HF_REVISION is the pinned one) and the
            # Hugging Face cache under AIM_CACHE_PATH/hub, whatever HF_HOME says.
            snap = os.path.join(
                engine_config.HF_CACHE_DIR,
                "models--" + engine_config.HF_REPO.replace("/", "--"),
                "snapshots",
                engine_config.HF_REVISION,
            )
            layouts = [("Hugging Face cache", snap)]
            if engine_config.HF_REVISION == engine_config.PINNED_REVISION:
                layouts.insert(0, ("plain directory", engine_config.LOCAL_REPO_DIR))
            cached = {}
            for c in engine_config.CHECKPOINTS:
                for layout, root in layouts:
                    directory = os.path.join(root, "checkpoints", c)
                    if os.path.isfile(os.path.join(directory, "config.yaml")) and os.path.isfile(
                        os.path.join(directory, "checkpoints", "last.ckpt")
                    ):
                        cached[c] = layout
                        break
            # Startup loads every checkpoint in MATTERGEN_PRELOAD, not only the default one.
            needed = list(dict.fromkeys([engine_config.DEFAULT_CHECKPOINT, *engine_config.PRELOAD]))
        except Exception as exc:  # noqa: BLE001
            return failed("checkpoints_resolvable", "could not read the engine config: %s" % exc)
        listed = ", ".join("%s (%s)" % item for item in cached.items()) or "none"
        detail = "cached: %s; the rest download on first use" % listed
        # huggingface_hub reads HF_HUB_OFFLINE case-insensitively and accepts 1, true, yes and on.
        offline = os.environ.get("HF_HUB_OFFLINE", "").strip().lower() in ("1", "true", "yes", "on")
        missing = [c for c in needed if c not in cached]
        if offline and missing:
            return failed(
                "checkpoints_resolvable",
                "HF_HUB_OFFLINE is set and %s, which the service loads at startup, is not cached" % ", ".join(missing),
            )
        return passed("checkpoints_resolvable", detail)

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

    def check_predict_smoke(self, url, timeout):
        status, payload = self._post(
            url, {"checkpoint": BASE_CHECKPOINT, "num_samples": SMOKE_SAMPLES, "seed": SEED_A}, timeout
        )
        if status != 200:
            return failed("predict_smoke", "POST %s -> %s %s" % (PREDICT_PATH, status, str(payload)[:200]))
        problems = structure_problems(payload, SMOKE_SAMPLES)
        if payload.get("seed") != SEED_A:
            problems.append("seed %r, expected %d" % (payload.get("seed"), SEED_A))
        if payload.get("checkpoint") != BASE_CHECKPOINT:
            problems.append("checkpoint %r, expected %s" % (payload.get("checkpoint"), BASE_CHECKPOINT))
        if problems:
            return failed("predict_smoke", "; ".join(problems))
        stats = payload.get("stats") or {}
        return passed(
            "predict_smoke",
            "%d structures, %d valid, on %s" % (SMOKE_SAMPLES, stats.get("valid"), payload.get("device")),
        )

    def check_bad_input(self, url, timeout):
        cases = [
            ("unknown checkpoint", {"checkpoint": "mattergen_huge"}),
            ("num_samples=0", {"num_samples": 0}),
            ("num_samples=100000", {"num_samples": 100000}),
            ("num_samples='many'", {"num_samples": "many"}),
            (
                "property on an unconditional checkpoint",
                {"checkpoint": BASE_CHECKPOINT, "num_samples": 1, "properties": {"dft_band_gap": 1.0}},
            ),
            (
                "property the checkpoint does not condition on",
                {"num_samples": 1, "checkpoint": "dft_band_gap", "properties": {"space_group": 225}},
            ),
            (
                "unknown element",
                {"num_samples": 1, "checkpoint": "chemical_system", "properties": {"chemical_system": "Li-Xx"}},
            ),
            ("space group 500", {"num_samples": 1, "checkpoint": "space_group", "properties": {"space_group": 500}}),
            ("guidance without properties", {"num_samples": 1, "guidance": 2.0}),
            ("properties not an object", {"num_samples": 1, "properties": [1]}),
        ]
        answered, unanswered, unhandled = [], [], []
        for name, body in cases:
            status, payload = self._post(url, body, min(timeout, BAD_INPUT_TIMEOUT_S))
            if status == 200:
                answered.append(name)
            elif status == 0:
                unanswered.append("%s: %s" % (name, payload))
            elif status >= 500:
                unhandled.append("%s -> %s" % (name, status))
        if not self.health_check(url, timeout_seconds=30):
            return failed("bad_input", "service stopped answering after bad input")
        if answered:
            return failed("bad_input", "answered with structures: " + "; ".join(answered))
        if unanswered:
            return failed("bad_input", "no answer: " + "; ".join(unanswered))
        warnings = ["refused with 500 rather than 4xx: " + "; ".join(unhandled)] if unhandled else []
        return passed("bad_input", "%d invalid requests, all refused" % len(cases), warnings=warnings)

    def check_concurrent_requests(self, url, timeout):
        sizes = [2, 4]
        with ThreadPoolExecutor(max_workers=len(sizes) + 1) as pool:
            futures = [
                pool.submit(
                    self._post,
                    url,
                    {"checkpoint": BASE_CHECKPOINT, "num_samples": n, "seed": SEED_A + n, "uniqueness": False},
                    timeout,
                )
                for n in sizes
            ]
            health = pool.submit(self._health_during, url, futures)
            results = [f.result() for f in futures]
            health_ok = health.result()
        problems = []
        for n, (status, payload) in zip(sizes, results, strict=True):
            got = len(payload.get("structures") or []) if isinstance(payload, dict) else None
            if status != 200 or got != n:
                problems.append("%d structures -> %s, %s returned" % (n, status, got))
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

    def check_seed_reproducible(self, url, timeout):
        body = {"checkpoint": BASE_CHECKPOINT, "num_samples": 8, "batch_size": 8, "uniqueness": False}
        runs = []
        for seed in (SEED_A, SEED_A, SEED_B):
            status, payload = self._post(url, dict(body, seed=seed), timeout)
            if status != 200 or not isinstance(payload, dict):
                return failed("seed_reproducible", "seed %d -> %s %s" % (seed, status, str(payload)[:160]))
            runs.append(payload.get("structures") or [])
        sizes = [[s.get("num_atoms") for s in r] for r in runs]
        formulas = [[s.get("formula") for s in r] for r in runs]
        same_formula = sum(a == b for a, b in zip(formulas[0], formulas[1], strict=False))
        detail = "atoms per structure, same seed %s; other seed %s; same-seed formulas %d/%d" % (
            "identical" if sizes[0] == sizes[1] else "differ",
            "identical" if sizes[0] == sizes[2] else "differs",
            same_formula,
            len(formulas[0]),
        )
        if sizes[0] != sizes[1] or sizes[0] == sizes[2]:
            return failed("seed_reproducible", detail)
        warnings = ["same-seed structures are not identical"] if same_formula < len(formulas[0]) else []
        return passed("seed_reproducible", detail, warnings=warnings)

    def check_chemical_system_conditioning(self, url, timeout):
        body = {
            "checkpoint": "chemical_system",
            "properties": {"chemical_system": CHEMICAL_SYSTEM},
            "num_samples": 8,
            "seed": SEED_A,
            "uniqueness": False,
        }
        status, payload = self._post(url, body, timeout)
        if status != 200:
            return failed("chemical_system_conditioning", "POST -> %s %s" % (status, str(payload)[:200]))
        problems = structure_problems(payload, 8)
        allowed = set(CHEMICAL_SYSTEM.split("-"))
        outside = [
            s.get("formula") for s in payload.get("structures") or [] if not set(s.get("elements") or []) <= allowed
        ]
        if outside:
            problems.append("structures outside %s: %s" % (CHEMICAL_SYSTEM, ", ".join(map(str, outside[:5]))))
        if problems:
            return failed("chemical_system_conditioning", "; ".join(problems))
        formulas = sorted({s.get("formula") for s in payload["structures"]})
        return passed("chemical_system_conditioning", "8 structures in %s: %s" % (CHEMICAL_SYSTEM, ", ".join(formulas)))

    # ----- helpers ------------------------------------------------------ #

    @staticmethod
    def _max_batch_size():
        """The engine's MATTERGEN_MAX_BATCH_SIZE; a larger batch_size is refused with 400."""
        try:
            import config as engine_config  # noqa: PLC0415

            return max(1, int(engine_config.MAX_BATCH_SIZE))
        except Exception:  # noqa: BLE001 -- the harness also runs where the engine config cannot load
            return DEFAULT_MAX_BATCH_SIZE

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
