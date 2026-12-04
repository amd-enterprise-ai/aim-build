# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# No `from __future__ import annotations` here; postponed annotations break
# harness discovery.

"""Harness for GP-MoLFormer served over HTTP via BentoML.

Checks talk to the running service; the CLI starts and stops it. ``config`` and
``scoring`` are the engine's modules in the same directory, imported only inside
the methods that need them so ``list-checks`` stays free of torch and RDKit.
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
# Per-request timeout when the run sets none.
DEFAULT_REQUEST_TIMEOUT_S = 600

# Files the service loads from each pinned repository; a snapshot without them cannot start offline.
MODEL_FILES = ("config.json", "configuration_molformer.py", "modeling_molformer.py", "model.safetensors")
TOKENIZER_FILES = ("tokenizer.json", "tokenizer_config.json")

SMOKE_SAMPLES = 32
SCAFFOLD = "c1cccc"
SEED_A, SEED_B = 7, 8
BENCH_SEED = 100
EVAL_SEED = 1000
DEFAULT_BENCH_REQUESTS = 5
DEFAULT_BENCH_SAMPLES = 1000
DEFAULT_EVAL_SAMPLES = 1000

# Same-seed runs may differ where a GPU kernel is not bit-reproducible, and one
# different logit changes the rest of that sequence. At least this share of
# positions must match for the same seed, and at most the second share for
# different seeds.
SAME_SEED_MIN_MATCH = 0.9
OTHER_SEED_MAX_MATCH = 0.5

# Unconditional samples below these shares point at a broken model or tokenizer.
MIN_VALIDITY = 0.9
MIN_UNIQUENESS = 0.9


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


def smiles_of(payload: Any, n: int) -> list[str] | None:
    """The response's SMILES when it holds exactly ``n`` strings; None for a short, long or malformed reply."""
    smiles = payload.get("smiles") if isinstance(payload, dict) else None
    if isinstance(smiles, list) and len(smiles) == n and all(isinstance(x, str) for x in smiles):
        return smiles
    return None


def count_of(payload: Any) -> str:
    """How many SMILES a reply held, for a failure detail."""
    smiles = payload.get("smiles") if isinstance(payload, dict) else None
    return str(len(smiles)) if isinstance(smiles, list) else "no"


def match_fraction(a: list[str], b: list[str]) -> float:
    """Share of positions where two equally long SMILES lists agree."""
    if not a or len(a) != len(b):
        return 0.0
    return sum(x == y for x, y in zip(a, b, strict=True)) / len(a)


class GPMolFormerHarness(ModelHarness):
    ENGINE = "bentoml"
    ENV_PREFIX = "GPMOLFORMER"

    CHECKS = [
        CheckInfo(
            name="accelerator_visible",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.RUNTIME,
            description="torch sees a GPU inside the container, and its name is reported.",
        ),
        CheckInfo(
            name="weights_resolvable",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.RUNTIME,
            description="Reports whether the Hugging Face cache already holds the files the service loads from the "
            "pinned model and tokenizer commits, or the service will download them at startup. Fails only when "
            "HF_HUB_OFFLINE is set and any of those files is missing.",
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
            description="HTTP POST /v1/inference for 32 unconditional samples answers 200 with one SMILES string "
            "and one validity flag per sample, stats whose counts agree with them, and the requested seed.",
        ),
        CheckInfo(
            name="bad_input",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="Invalid /v1/inference requests (num_samples 0 or too many, temperature 0, negative "
            "top_k, max_length out of range, a scaffold with whitespace or unknown characters, wrong types). "
            "Fails if any is answered with molecules, or the service stops answering; a 500 rather than a 4xx "
            "is a warning.",
        ),
        CheckInfo(
            name="concurrent_requests",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="Two requests of 8 and 16 samples at once: each answer holds its own number of SMILES, "
            "and /health stays 200 throughout.",
        ),
        CheckInfo(
            name="seed_reproducible",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="Two 64-sample requests with the same seed agree in at least 90% of positions, and a "
            "different seed agrees in at most 50%.",
        ),
        CheckInfo(
            name="scaffold_generation",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="64 samples completing the scaffold 'c1cccc' all start with it, and at least one is a "
            "valid molecule.",
        ),
        CheckInfo(
            name="latency",
            result_type=CheckResultType.SCORE,
            scope=CheckScope.OFFLINE,
            description="Median wall-clock latency (ms) of unconditional generation requests; the number of "
            "requests and samples per request come from the profile.",
        ),
        CheckInfo(
            name="validity",
            result_type=CheckResultType.SCORE,
            scope=CheckScope.OFFLINE,
            description="Share of 1000 unconditional samples RDKit parses; below 0.9 fails.",
        ),
        CheckInfo(
            name="uniqueness",
            result_type=CheckResultType.SCORE,
            scope=CheckScope.OFFLINE,
            description="Share of the valid unconditional samples with a distinct canonical SMILES; below 0.9 "
            "fails.",
        ),
        CheckInfo(
            name="internal_diversity",
            result_type=CheckResultType.SCORE,
            scope=CheckScope.OFFLINE,
            description="1 - mean pairwise Tanimoto similarity (Morgan radius 2, 1024 bits) of the unique valid "
            "unconditional samples. Does not gate.",
        ),
        CheckInfo(
            name="scaffold_validity",
            result_type=CheckResultType.SCORE,
            scope=CheckScope.OFFLINE,
            description="Share of 1000 samples completing 'c1cccc' that RDKit parses. The share does not gate; a "
            "scaffold request that fails or returns the wrong number of SMILES fails the check.",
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
            checks += [self.check_accelerator_visible(), self.check_weights_resolvable()]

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
                "scaffold_generation",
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
                    checks.append(self.check_scaffold_generation(url, timeout))
                else:
                    checks += [skipped(name, "predict_smoke failed") for name in later[2:]]

        if not checks:
            return HarnessResult(success=False, summary="gp-molformer validation: no check scope selected")
        ran = [c for c in checks if not c.skipped]
        ok = all(c.success for c in checks if c.gating)
        return HarnessResult(
            success=ok,
            summary="gp-molformer validation: %d/%d checks passed, %d skipped"
            % (sum(c.success for c in ran), len(ran), len(checks) - len(ran)),
            checks=checks,
        )

    # ----- benchmark ---------------------------------------------------- #

    def benchmark(self, config):
        """Wall-clock latency of unconditional generation; N and samples per request come from the profile."""
        url = config.resolve_service_url()
        if not self.health_check(url, timeout_seconds=min(config.timeout_seconds, 60)):
            return HarnessResult(success=False, summary="Cannot benchmark: service unreachable at " + url)

        n = self._positive(config, "benchmark_n_requests", "AIM_HARNESS_NUM_REQUESTS", DEFAULT_BENCH_REQUESTS)
        samples = self._positive(config, "benchmark_num_samples", "AIM_HARNESS_NUM_SAMPLES", DEFAULT_BENCH_SAMPLES)
        body = {"num_samples": samples, "seed": BENCH_SEED}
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
            if smiles_of(payload, samples) is None:
                failures.append("req %d: %s SMILES for %d requested" % (i, count_of(payload), samples))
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
        detail = "%d/%d ok; p50=%.1f ms p95=%.1f ms for %d samples per request" % (
            len(latencies_ms),
            n,
            stats["p50_ms"],
            stats["p95_ms"],
            samples,
        )
        metrics = dict(
            stats,
            generate_p50_ms=gen_p50,
            molecules_per_sec=round(samples / (gen_p50 / 1000.0), 1) if gen_p50 else None,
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
            summary="gp-molformer benchmark: p50=%.1f ms over %d/%d requests of %d samples"
            % (stats["p50_ms"], len(latencies_ms), n, samples),
            checks=[CheckResult("latency", CheckResultType.SCORE, ok, stats["p50_ms"], detail)],
            metrics=metrics,
        )

    # ----- evaluate ----------------------------------------------------- #

    def evaluate(self, config):
        """RDKit validity, uniqueness and diversity of unconditional samples, and validity with a scaffold."""
        url = config.resolve_service_url()
        if not self.health_check(url, timeout_seconds=min(config.timeout_seconds, 60)):
            return HarnessResult(success=False, summary="Cannot evaluate: service unreachable at " + url)
        samples = self._positive(config, "evaluate_num_samples", "AIM_HARNESS_NUM_SAMPLES", DEFAULT_EVAL_SAMPLES)
        timeout = self._request_timeout(config)

        status, uncond = self._post(url, {"num_samples": samples, "seed": EVAL_SEED}, timeout)
        uncond_smiles = smiles_of(uncond, samples) if status == 200 else None
        if uncond_smiles is None:
            detail = "POST %s -> %s, %s SMILES for %d requested: %s" % (
                PREDICT_PATH,
                status,
                count_of(uncond),
                samples,
                str(uncond)[:160],
            )
            return HarnessResult(
                success=False,
                summary="Evaluate generation failed",
                checks=[CheckResult("validity", CheckResultType.SCORE, False, 0.0, detail)],
            )
        scaf_status, scaf = self._post(url, {"num_samples": samples, "seed": EVAL_SEED, "scaffold": SCAFFOLD}, timeout)
        scaf_smiles = smiles_of(scaf, samples) if scaf_status == 200 else None

        import scoring  # noqa: PLC0415

        stats = scoring.full_stats(uncond_smiles)
        scaf_stats = scoring.basic_stats(scaf_smiles, SCAFFOLD)[0] if scaf_smiles is not None else None

        validity = round(stats["validity"], 4)
        uniqueness = round(stats["uniqueness"], 4)
        diversity = stats["internal_diversity"]
        checks = [
            CheckResult(
                "validity",
                CheckResultType.SCORE,
                validity >= MIN_VALIDITY,
                validity,
                "%d/%d unconditional samples parse (need >= %.0f%%)" % (stats["valid"], samples, MIN_VALIDITY * 100),
            ),
            CheckResult(
                "uniqueness",
                CheckResultType.SCORE,
                uniqueness >= MIN_UNIQUENESS,
                uniqueness,
                "%d distinct of %d valid (need >= %.0f%%)"
                % (stats["unique_valid"], stats["valid"], MIN_UNIQUENESS * 100),
            ),
            CheckResult(
                "internal_diversity",
                CheckResultType.SCORE,
                True,
                round(diversity, 4) if diversity is not None else 0.0,
                "over %d unique valid molecules" % stats["unique_valid"],
            ),
            (
                CheckResult(
                    "scaffold_validity",
                    CheckResultType.SCORE,
                    True,
                    round(scaf_stats["validity"], 4),
                    "%d/%d completions of %s parse, %d distinct"
                    % (scaf_stats["valid"], samples, SCAFFOLD, scaf_stats["unique_valid"]),
                )
                if scaf_stats
                else CheckResult(
                    "scaffold_validity",
                    CheckResultType.SCORE,
                    False,
                    0.0,
                    "scaffold request -> %s, %s SMILES for %d requested" % (scaf_status, count_of(scaf), samples),
                )
            ),
        ]
        metrics = {
            "num_samples": samples,
            "seed": EVAL_SEED,
            "validity": validity,
            "uniqueness": uniqueness,
            "internal_diversity": round(diversity, 4) if diversity is not None else None,
            "qed_mean": round(stats["qed_mean"], 4) if stats["qed_mean"] is not None else None,
            "mw_mean": round(stats["mw_mean"], 2) if stats["mw_mean"] is not None else None,
            "scaffold": SCAFFOLD,
            "scaffold_validity": round(scaf_stats["validity"], 4) if scaf_stats else None,
            "scaffold_unique_valid": scaf_stats["unique_valid"] if scaf_stats else None,
            "device": uncond.get("device"),
            "optimizations": uncond.get("optimizations") or {},
        }
        return HarnessResult(
            success=all(c.success for c in checks if c.gating),
            summary="gp-molformer evaluation over %d samples: validity=%s uniqueness=%s diversity=%s"
            % (samples, validity, uniqueness, metrics["internal_diversity"]),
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

    def check_weights_resolvable(self):
        """Whether the pinned commits are cached, without downloading them."""
        try:
            import config as engine_config  # noqa: PLC0415

            # The engine loads from AIM_CACHE_PATH/hub, not from HF_HOME, which the
            # base image fixes at build time.
            cache = os.environ.get("AIM_CACHE_PATH", "").strip() or engine_config.CACHE_DIR
            hub = os.path.join(cache, "hub")
            missing = []
            for repo, rev, files in (
                (engine_config.MODEL_REPO, engine_config.MODEL_REVISION, MODEL_FILES),
                (engine_config.TOKENIZER_REPO, engine_config.TOKENIZER_REVISION, TOKENIZER_FILES),
            ):
                root = (
                    repo
                    if os.path.isdir(repo)
                    else os.path.join(hub, "models--" + repo.replace("/", "--"), "snapshots", rev)
                )
                # isfile follows the snapshot's symlinks, so a dangling link to a missing blob counts as missing.
                lacking = [f for f in files if not os.path.isfile(os.path.join(root, f))]
                if lacking:
                    missing.append("%s@%s (%s)" % (repo, rev[:12], ", ".join(lacking)))
        except Exception as exc:  # noqa: BLE001
            return failed("weights_resolvable", "could not read the engine config: %s" % exc)
        if not missing:
            return passed("weights_resolvable", "model and tokenizer commits are in the cache")
        if os.environ.get("HF_HUB_OFFLINE", "").strip() in ("1", "true", "yes"):
            return failed("weights_resolvable", "HF_HUB_OFFLINE is set and the cache lacks " + ", ".join(missing))
        return passed("weights_resolvable", "not cached yet, downloaded at startup: " + ", ".join(missing))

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
        status, payload = self._post(url, {"num_samples": SMOKE_SAMPLES, "seed": SEED_A}, timeout)
        if status != 200 or not isinstance(payload, dict):
            return failed("predict_smoke", "POST %s -> %s %s" % (PREDICT_PATH, status, str(payload)[:200]))
        smiles, valid, stats = payload.get("smiles"), payload.get("valid"), payload.get("stats") or {}
        problems = []
        if not isinstance(smiles, list) or len(smiles) != SMOKE_SAMPLES:
            problems.append(
                "%s SMILES, expected %d" % (len(smiles) if isinstance(smiles, list) else smiles, SMOKE_SAMPLES)
            )
        elif not all(isinstance(s, str) for s in smiles):
            problems.append("SMILES are not all strings")
        if not isinstance(valid, list) or len(valid) != SMOKE_SAMPLES:
            problems.append("valid flags do not match the samples")
        elif stats.get("valid") != sum(bool(v) for v in valid) or stats.get("generated") != SMOKE_SAMPLES:
            problems.append("stats %r disagree with the flags" % stats)
        if payload.get("seed") != SEED_A:
            problems.append("seed %r, expected %d" % (payload.get("seed"), SEED_A))
        if problems:
            return failed("predict_smoke", "; ".join(problems))
        return passed(
            "predict_smoke",
            "%d samples, %d valid, on %s" % (SMOKE_SAMPLES, stats.get("valid"), payload.get("device")),
        )

    def check_bad_input(self, url, timeout):
        cases = [
            ("num_samples=0", {"num_samples": 0}),
            ("num_samples=10000000", {"num_samples": 10000000}),
            ("num_samples='many'", {"num_samples": "many"}),
            ("temperature=0", {"num_samples": 1, "temperature": 0}),
            ("top_k=-1", {"num_samples": 1, "top_k": -1}),
            ("max_length=1", {"num_samples": 1, "max_length": 1}),
            ("max_length=1000", {"num_samples": 1, "max_length": 1000}),
            ("batch_size=-5", {"num_samples": 1, "batch_size": -5}),
            ("scaffold with whitespace", {"num_samples": 1, "scaffold": "c1c cc"}),
            ("scaffold with unknown characters", {"num_samples": 1, "scaffold": "c1cc☃"}),
            ("scaffold too long", {"num_samples": 1, "scaffold": "C" * 1000}),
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
            return failed("bad_input", "answered with molecules: " + "; ".join(answered))
        if unanswered:
            return failed("bad_input", "no answer: " + "; ".join(unanswered))
        warnings = ["refused with 500 rather than 4xx: " + "; ".join(unhandled)] if unhandled else []
        return passed("bad_input", "%d invalid requests, all refused" % len(cases), warnings=warnings)

    def check_concurrent_requests(self, url, timeout):
        sizes = [8, 16]
        with ThreadPoolExecutor(max_workers=len(sizes) + 1) as pool:
            futures = [pool.submit(self._post, url, {"num_samples": n, "seed": SEED_A + n}, timeout) for n in sizes]
            health = pool.submit(self._health_during, url, futures)
            results = [f.result() for f in futures]
            health_ok = health.result()
        problems = []
        for n, (status, payload) in zip(sizes, results, strict=True):
            got = len(payload.get("smiles") or []) if isinstance(payload, dict) else None
            if status != 200 or got != n:
                problems.append("%d samples -> %s, %s SMILES" % (n, status, got))
        if not health_ok:
            problems.append("/health stopped answering 200 during the requests")
        if problems:
            return failed("concurrent_requests", "; ".join(problems))
        return passed("concurrent_requests", "requests of %s samples answered together" % sizes)

    def _health_during(self, url, futures):
        ok = True
        while not all(f.done() for f in futures):
            ok = ok and self._health_ok(url)
            time.sleep(0.5)
        return ok

    def check_seed_reproducible(self, url, timeout):
        body = {"num_samples": 64, "batch_size": 64}
        runs = []
        for seed in (SEED_A, SEED_A, SEED_B):
            status, payload = self._post(url, dict(body, seed=seed), timeout)
            smiles = smiles_of(payload, body["num_samples"]) if status == 200 else None
            if smiles is None:
                return failed(
                    "seed_reproducible",
                    "seed %d -> %s, %s SMILES for %d requested"
                    % (seed, status, count_of(payload), body["num_samples"]),
                )
            runs.append(smiles)
        same = match_fraction(runs[0], runs[1])
        other = match_fraction(runs[0], runs[2])
        detail = "same seed agrees in %.0f%% of positions, other seed in %.0f%%" % (same * 100, other * 100)
        if same < SAME_SEED_MIN_MATCH or other > OTHER_SEED_MAX_MATCH:
            return failed("seed_reproducible", detail)
        warnings = ["same-seed runs are not identical"] if same < 1.0 else []
        return passed("seed_reproducible", detail, warnings=warnings)

    def check_scaffold_generation(self, url, timeout):
        status, payload = self._post(url, {"num_samples": 64, "seed": SEED_A, "scaffold": SCAFFOLD}, timeout)
        if status != 200 or not isinstance(payload, dict):
            return failed("scaffold_generation", "POST -> %s %s" % (status, str(payload)[:200]))
        smiles = payload.get("smiles") or []
        kept = sum(1 for s in smiles if isinstance(s, str) and s.startswith(SCAFFOLD))
        valid = sum(bool(v) for v in payload.get("valid") or [])
        detail = "%d/%d start with %s, %d valid" % (kept, len(smiles), SCAFFOLD, valid)
        if len(smiles) != 64 or kept != len(smiles) or valid == 0:
            return failed("scaffold_generation", detail)
        return passed("scaffold_generation", detail)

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
        configured = int(config.timeout_seconds or 0)
        return configured if configured > 0 else DEFAULT_REQUEST_TIMEOUT_S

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
