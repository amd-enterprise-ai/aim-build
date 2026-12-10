# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# No `from __future__ import annotations` here; postponed annotations break
# harness discovery.

"""Harness for ECMWF AIFS models served over HTTP via BentoML.

Checks talk to the running service; the CLI starts and stops it. Initial
conditions and the truth forecasts are scored against are the Open Data files
in ``AIM_INPUT_PATH``. ``config``, ``data_utils`` and ``scoring`` are the
engine's modules in the same directory, imported only inside the methods that
need them so ``list-checks`` stays free of numpy and torch.

``AIFS_VARIANT`` must be set in the harness's own environment, not only in the
profile: ``ens`` adds the ensemble checks and scores.
"""

import base64
import datetime
import json
import logging
import math
import os
import statistics
import tempfile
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
PREDICT_PATH = "/v1/inference"
HEALTH_POLL_S = 2.0
#: Poll interval while concurrent requests are in flight. The loop always sleeps once before
#: re-checking, so this is a floor on check_concurrent_requests's runtime even when every request
#: finishes instantly.
CONCURRENT_POLL_S = 1.0

TIMESTEP_HOURS = 6
N320_POINTS = 542080

# Input preparation runs before every forecast, so no forecast request
# gets less than this many seconds, whatever --timeout says.
MIN_REQUEST_TIMEOUT_S = 300

# Output fields that must be in a full forecast: surface, upper-air, wave and land.
EXPECTED_VARIABLES = ("2t", "10u", "10v", "msl", "z_500", "t_850", "swh", "sd")
# Few small fields, for the checks that send many requests.
LIGHT_VARIABLES = ("2t", "msl", "z_500")

DEFAULT_BENCH_REQUESTS = 10
# 120 h, the lead the accuracy metric is read at.
BENCH_FORECAST_STEPS = 20
EVAL_LEAD_HOURS = 120
ACCURACY_METRIC = "z_500_rmse_120h"
ENS_MEAN_METRIC = "z_500_ens_mean_rmse_120h"
CRPS_METRIC = "z_500_crps_120h"

# Ensemble only. Fixed seeds keep runs comparable; the bounds below still allow
# for non-deterministic GPU kernels.
MEMBER_VARIABLES = ("z_500", "2t")
SEED_A, SEED_B = 7, 8
BENCH_SEED = 100
EVAL_SEED = 1000
DEFAULT_EVAL_MEMBERS = 4
# Same-seed difference allowed, as a fraction of the different-seed difference.
SEED_TOLERANCE = 0.05
# Ensemble-mean RMSE over the RMS of member RMSEs, pooled over leads 72 h to
# 120 h; about sqrt((M+1)/2M) for a reliable ensemble and 1 when members are equal.
ENS_MEAN_RATIO_MAX = 0.95
RATIO_FIELDS = ("z_500", "t_850", "msl")
# Pooled spread/skill outside this band means a collapsed or exploding ensemble.
SPREAD_SKILL_BAND = (0.3, 3.0)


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


class AifsHarness(ModelHarness):
    ENGINE = "bentoml"
    ENV_PREFIX = "AIFS"

    CHECKS = [
        CheckInfo(
            name="accelerator_visible",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.RUNTIME,
            description="torch.cuda.is_available() is True inside the container, and the device name is reported.",
        ),
        CheckInfo(
            name="weights_resolvable",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.RUNTIME,
            description="The checkpoint and lsm.grib exist in AIFS_WEIGHTS_DIR when it is set; otherwise reports "
            "whether the HuggingFace cache holds them or the service will download them at startup.",
        ),
        CheckInfo(
            name="input_data",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.RUNTIME,
            description="AIM_INPUT_PATH holds Open Data files for at least two consecutive 6-hourly times, so "
            "there is an initial time with its 6 h earlier input.",
        ),
        CheckInfo(
            name="service_health",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="HTTP GET /health answers 200; it forwards to BentoML's /healthz.",
        ),
        CheckInfo(
            name="predict_smoke",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="HTTP POST /v1/inference for one 6-hour step from the first baked initial time, all output "
            "fields; the response carries output_path, dims and all_finite=true.",
        ),
        CheckInfo(
            name="forecast_sanity",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="The smoke response has dims time=1, lead_time=2 and values=542080 (N320), the expected "
            "surface, upper-air, wave and land fields, and init_time equal to the requested time.",
        ),
        CheckInfo(
            name="bad_input",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="Invalid /v1/inference requests (bad or missing init_time, times without input, paths "
            "outside the input or output directory, bad forecast_steps, unknown fields to write, unsupported "
            "output_format). Fails if any is answered with a forecast or not answered at all, or the service "
            "stops answering; a 500 rather than a 4xx is a warning.",
        ),
        CheckInfo(
            name="concurrent_requests",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="Three forecasts of 1, 2 and 3 steps at once: each answer has its own lead_time count and "
            "output file, and /health stays 200 throughout.",
        ),
        CheckInfo(
            name="request_fields",
            result_type=CheckResultType.SCORE,
            scope=CheckScope.OFFLINE,
            description="Fraction of request fields the service honours (forecast_steps, variables, "
            "return_data_base64, output_dir). Single: num_samples is accepted and ignored. ENS: num_samples=2 "
            "adds a member dimension of 2, seed is echoed per member, and initial_states=perturbed is accepted "
            "at an initial time with baked perturbed members. Does not gate.",
        ),
        CheckInfo(
            name="ensemble_members",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="ENS only: a 2-member, one-step forecast from the analysis has dims member=2, the "
            "requested seeds, finite values, identical members at lead 0 h and different members at 6 h.",
        ),
        CheckInfo(
            name="seed_reproducible",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="ENS only: two one-member forecasts with the same seed differ by at most 5% of the "
            "difference between two different seeds, for z_500 and 2t at 6 h, and different seeds do differ.",
        ),
        CheckInfo(
            name="latency",
            result_type=CheckResultType.SCORE,
            scope=CheckScope.OFFLINE,
            description="Wall-clock p50 in ms of N /v1/inference requests, each a 120 h (20-step) forecast of "
            "three fields including input preparation (ENS: one member with a fixed seed unless the profile "
            "sets benchmark_num_samples); the server's own forecast and preparation times are reported "
            "alongside.",
        ),
        CheckInfo(
            name="lead_zero",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="Lead 0 h of a forecast is the analysis at the initial time: its RMSE against that "
            "analysis is under 1% of the 24 h persistence RMSE for every scored field.",
        ),
        CheckInfo(
            name="forecast_skill",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="A 120 h forecast from the first baked initial time beats persistence (area-weighted RMSE "
            "against the baked analyses) for 2t, msl, z_500, t_850, 10u and 10v at every lead from 24 h on; "
            "for ENS, every member does.",
        ),
        CheckInfo(
            name="ensemble_skill",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="ENS only: ensemble-mean RMSE and fair CRPS beat persistence at every lead from 24 h on, "
            "and the ensemble-mean RMSE is below 0.95 of the RMS member RMSE for z_500, t_850 and msl pooled over "
            "72 h to 120 h.",
        ),
        CheckInfo(
            name="spread_skill",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="ENS only: spread/skill ratio per scored field, pooled over 24 h to 120 h, lies between 0.3 "
            "and 3; 1 is a reliable ensemble.",
        ),
        CheckInfo(
            name=ACCURACY_METRIC,
            result_type=CheckResultType.SCORE,
            scope=CheckScope.OFFLINE,
            description="Area-weighted RMSE of z_500 (m2 s-2) at 120 h against the baked analysis (ENS: mean over "
            "members); lower is better.",
        ),
        CheckInfo(
            name=ENS_MEAN_METRIC,
            result_type=CheckResultType.SCORE,
            scope=CheckScope.OFFLINE,
            description="ENS only: area-weighted RMSE of the ensemble-mean z_500 (m2 s-2) at 120 h; lower is "
            "better. Falls as the member count grows.",
        ),
        CheckInfo(
            name=CRPS_METRIC,
            result_type=CheckResultType.SCORE,
            scope=CheckScope.OFFLINE,
            description="ENS only: area-weighted fair CRPS of z_500 (m2 s-2) at 120 h; lower is better.",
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
        init_time, input_reason = self.smoke_init_time()
        if CheckScope.RUNTIME in config.check_scopes:
            checks += [self.check_accelerator_visible(), self.check_weights_resolvable(), self.check_input_data()]

        if CheckScope.OFFLINE in config.check_scopes:
            url = config.resolve_service_url()
            timeout = self._request_timeout(config)
            healthy = self.health_check(url, timeout_seconds=min(config.timeout_seconds, 60))
            checks.append(
                passed("service_health", url + HEALTH_PATH)
                if healthy
                else failed("service_health", "no 200 from " + url + HEALTH_PATH)
            )
            ensemble = self.ensemble()
            later = ("predict_smoke", "forecast_sanity", "bad_input", "concurrent_requests", "request_fields")
            if ensemble:
                later += ("ensemble_members", "seed_reproducible")
            if not healthy:
                checks += [skipped(name, "service is not healthy") for name in later]
            elif init_time is None:
                checks.append(failed("predict_smoke", "no input: " + input_reason))
                checks += [skipped(name, "no input: " + input_reason) for name in later[1:]]
            else:
                smoke, payload = self.run_predict_smoke(url, init_time, timeout)
                checks.append(smoke)
                if smoke.success:
                    checks.append(self.check_forecast_sanity(payload, init_time))
                    checks.append(self.check_bad_input(url, init_time, timeout))
                    checks.append(self.check_concurrent_requests(url, init_time, timeout))
                    checks.append(self.check_request_fields(url, init_time, timeout))
                    if ensemble:
                        checks.append(self.check_ensemble_members(url, init_time, timeout))
                        checks.append(self.check_seed_reproducible(url, init_time, timeout))
                else:
                    checks += [skipped(name, "predict_smoke failed") for name in later[1:]]

        if not checks:
            return HarnessResult(success=False, summary="aifs validation: no check scope selected")
        ran = [c for c in checks if not c.skipped]
        ok = all(c.success for c in checks if c.gating)
        return HarnessResult(
            success=ok,
            summary="aifs validation: %d/%d checks passed, %d skipped"
            % (sum(c.success for c in ran), len(ran), len(checks) - len(ran)),
            checks=checks,
        )

    # ----- benchmark ---------------------------------------------------- #

    def benchmark(self, config):
        """Wall-clock latency of 120 h forecasts, N comes from the profile, then AIM_HARNESS_NUM_REQUESTS."""
        init_time, reason = self.smoke_init_time()
        if init_time is None:
            return HarnessResult(success=False, summary="Cannot benchmark: " + reason)
        url = config.resolve_service_url()
        if not self.health_check(url, timeout_seconds=min(config.timeout_seconds, 60)):
            return HarnessResult(success=False, summary="Cannot benchmark: service unreachable at " + url)

        n = self._bench_requests(config)
        steps = int(config.get("benchmark_forecast_steps", BENCH_FORECAST_STEPS))
        body = self._request(init_time, forecast_steps=steps)
        members = None
        if self.ensemble():
            members = max(1, int(config.get("benchmark_num_samples", 1)))
            body.update(num_samples=members, seed=BENCH_SEED)
        timeout = self._request_timeout(config)
        latencies_ms: list[float] = []
        forecast_ms: list[float] = []
        prepare_ms: list[float] = []
        failures: list[str] = []
        optimizations: dict[str, Any] = {}
        for i in range(n):
            t0 = time.perf_counter()
            status, payload = self._post(url, body, timeout)
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            if status != 200 or not isinstance(payload, dict):
                failures.append("req %d: %s %s" % (i, status, str(payload)[:160]))
                continue
            latencies_ms.append(elapsed_ms)
            timings = payload.get("timings_s") or {}
            if "forecast" in timings:
                forecast_ms.append(float(timings["forecast"]) * 1000.0)
            if "prepare_input" in timings:
                prepare_ms.append(float(timings["prepare_input"]) * 1000.0)
            optimizations = payload.get("optimizations") or optimizations
            self._discard(payload)

        if not latencies_ms:
            return HarnessResult(
                success=False, summary="All %d benchmark requests failed" % n, metrics={"failures": failures}
            )
        stats = latency_stats(latencies_ms)
        ok = not failures
        detail = "%d/%d ok; p50=%.1f ms p95=%.1f ms for %d-step forecasts" % (
            len(latencies_ms),
            n,
            stats["p50_ms"],
            stats["p95_ms"],
            steps,
        )
        metrics = dict(
            stats,
            forecast_p50_ms=latency_stats(forecast_ms).get("p50_ms"),
            prepare_input_p50_ms=latency_stats(prepare_ms).get("p50_ms"),
            forecast_steps=steps,
            init_time=init_time,
            n_requests=n,
            succeeded=len(latencies_ms),
            failures=failures,
            optimizations=optimizations,
        )
        if members is not None:
            detail += " of %d member(s)" % members
            metrics.update(num_samples=members, seed=BENCH_SEED)
        return HarnessResult(
            success=ok,
            summary="aifs benchmark: p50=%.1f ms over %d/%d %d-step forecasts"
            % (stats["p50_ms"], len(latencies_ms), n, steps),
            checks=[CheckResult("latency", CheckResultType.SCORE, ok, stats["p50_ms"], detail)],
            metrics=metrics,
        )

    # ----- evaluate ----------------------------------------------------- #

    def evaluate(self, config):
        """Score a 120 h forecast against the baked analyses."""
        init_time, reason = self.eval_init_time()
        if init_time is None:
            return HarnessResult(success=False, summary="Cannot evaluate: " + reason)
        url = config.resolve_service_url()
        if not self.health_check(url, timeout_seconds=min(config.timeout_seconds, 60)):
            return HarnessResult(success=False, summary="Cannot evaluate: service unreachable at " + url)

        import config as aifs_config  # noqa: PLC0415
        import data_utils  # noqa: PLC0415

        names = list(data_utils.SCORE_VARIABLES)
        body = self._request(init_time, forecast_steps=EVAL_LEAD_HOURS // TIMESTEP_HOURS, variables=names)
        ensemble = self.ensemble()
        if ensemble:
            body.update(num_samples=self._eval_members(config), seed=EVAL_SEED)
        status, payload = self._post(url, body, self._request_timeout(config))
        if status != 200 or not isinstance(payload, dict):
            return HarnessResult(
                success=False,
                summary="Evaluate forecast failed",
                checks=[failed("forecast_skill", "POST %s -> %s %s" % (PREDICT_PATH, status, str(payload)[:200]))],
            )
        path = payload.get("output_path") or ""
        if not os.path.isfile(path):
            return HarnessResult(
                success=False,
                summary="Evaluate needs the forecast file",
                checks=[failed("forecast_skill", "%s is not readable here; run evaluate inside the container" % path)],
            )
        try:
            import scoring  # noqa: PLC0415

            scores = scoring.score_file(
                path, aifs_config.INPUT_DIR, self._lsm_path(), names, aifs_config.REGRID_DB or None
            )
        finally:
            self._discard(payload)
        checks = [
            self.check_lead_zero(scores),
            self.check_forecast_skill(scores),
            self.check_accuracy_metric(scores),
        ]
        metrics = {
            ACCURACY_METRIC: checks[2].value,
            "init_time": scores.get("init_time"),
            "units": scores.get("units"),
            "rmse": _rounded(scores.get("rmse")),
            "persistence_rmse": _rounded(scores.get("persistence_rmse")),
            "skipped_leads": scores.get("skipped_leads"),
            "optimizations": payload.get("optimizations") or {},
        }
        summary = "aifs evaluation from %s: %s=%s, skill over persistence %s" % (
            init_time,
            ACCURACY_METRIC,
            checks[2].value,
            "yes" if checks[1].success else "no",
        )
        if ensemble:
            if "rmse_members" not in scores:
                checks.append(failed("ensemble_skill", "the forecast file has no member dimension"))
            else:
                checks += [
                    self.check_ensemble_skill(scores),
                    self.check_spread_skill(scores),
                    self._score_at_120h(scores, "ens_mean_rmse", ENS_MEAN_METRIC, "ensemble-mean RMSE"),
                    self._score_at_120h(scores, "crps", CRPS_METRIC, "fair CRPS"),
                ]
                metrics.update(
                    {
                        ENS_MEAN_METRIC: checks[5].value,
                        CRPS_METRIC: checks[6].value,
                        "members": scores.get("members"),
                        "seed": EVAL_SEED,
                        "rmse_members": _rounded_lists(scores.get("rmse_members")),
                        "ens_mean_rmse": _rounded(scores.get("ens_mean_rmse")),
                        "crps": _rounded(scores.get("crps")),
                        "spread": _rounded(scores.get("spread")),
                        "spread_skill": _rounded(scores.get("spread_skill")),
                    }
                )
                summary += ", %d members: %s=%s, %s=%s" % (
                    scores.get("members"),
                    ENS_MEAN_METRIC,
                    checks[5].value,
                    CRPS_METRIC,
                    checks[6].value,
                )
        return HarnessResult(
            success=all(c.success for c in checks if c.gating),
            summary=summary,
            checks=checks,
            metrics=metrics,
        )

    # ----- runtime checks ----------------------------------------------- #

    def check_accelerator_visible(self):
        try:
            import torch  # noqa: PLC0415

            ok = bool(torch.cuda.is_available())
            detail = torch.cuda.get_device_name(0) if ok else "torch sees no GPU; map /dev/kfd and /dev/dri"
        except Exception as exc:  # noqa: BLE001
            ok, detail = False, "torch import failed: %s" % exc
        return CheckResult("accelerator_visible", CheckResultType.PASS_FAIL, ok, ok, detail)

    def check_weights_resolvable(self):
        """Where the checkpoint and lsm.grib come from, without downloading them."""
        try:
            import config as aifs_config  # noqa: PLC0415

            names = (aifs_config.CHECKPOINT, aifs_config.LSM_FILE)
            if aifs_config.WEIGHTS_DIR:
                missing = [n for n in names if not os.path.isfile(os.path.join(aifs_config.WEIGHTS_DIR, n))]
                if missing:
                    return failed(
                        "weights_resolvable", "AIFS_WEIGHTS_DIR=%s lacks %s" % (aifs_config.WEIGHTS_DIR, missing)
                    )
                return passed("weights_resolvable", "AIFS_WEIGHTS_DIR=%s" % aifs_config.WEIGHTS_DIR)
            from huggingface_hub import try_to_load_from_cache  # noqa: PLC0415

            revision = aifs_config.HF_REVISION
            cached = [
                n for n in names if isinstance(try_to_load_from_cache(aifs_config.HF_REPO, n, revision=revision), str)
            ]
            if len(cached) == len(names):
                return passed("weights_resolvable", "HuggingFace cache under %s" % os.environ.get("HF_HOME", ""))
            return passed(
                "weights_resolvable",
                "will download %s from HuggingFace %s at revision %s at startup"
                % (sorted(set(names) - set(cached)), aifs_config.HF_REPO, revision or "main"),
            )
        except Exception as exc:  # noqa: BLE001
            return failed("weights_resolvable", str(exc))

    def check_input_data(self):
        init_time, reason = self.smoke_init_time()
        if init_time is None:
            return failed("input_data", reason)
        times = self._available_times()
        return passed(
            "input_data",
            "%d times in %s, %s to %s; first initial time %s"
            % (len(times), os.environ.get("AIM_INPUT_PATH", ""), _iso(times[0]), _iso(times[-1]), init_time),
        )

    # ----- inference checks --------------------------------------------- #

    def run_predict_smoke(self, url: str, init_time: str, timeout: int) -> tuple[CheckResult, dict]:
        status, payload = self._post(url, {"init_time": init_time, "forecast_steps": 1}, timeout)
        if status != 200 or not isinstance(payload, dict):
            return failed("predict_smoke", "POST %s -> %s %s" % (PREDICT_PATH, status, str(payload)[:200])), {}
        ok = bool(payload.get("output_path")) and bool(payload.get("dims")) and payload.get("all_finite") is True
        detail = "output=%s dims=%s all_finite=%s timings_s=%s" % (
            payload.get("output_path"),
            payload.get("dims"),
            payload.get("all_finite"),
            payload.get("timings_s"),
        )
        self._discard(payload)
        return CheckResult("predict_smoke", CheckResultType.PASS_FAIL, ok, ok, detail), payload

    def check_forecast_sanity(self, payload, init_time):
        dims = payload.get("dims") or {}
        want = {"time": 1, "lead_time": 2, "values": N320_POINTS}
        wrong = {k: dims.get(k) for k, v in want.items() if dims.get(k) != v}
        variables = set(payload.get("variables") or [])
        missing = [v for v in EXPECTED_VARIABLES if v not in variables]
        echoed = _same_time(payload.get("init_time"), init_time)
        problems = []
        if wrong:
            problems.append("dims %s, want %s" % (wrong, want))
        if missing:
            problems.append("missing fields %s" % missing)
        if not echoed:
            problems.append("init_time %s, requested %s" % (payload.get("init_time"), init_time))
        if payload.get("all_finite") is not True:
            problems.append("non-finite values")
        served_ensemble = "seeds" in payload
        if served_ensemble != self.ensemble():
            problems.append(
                "service answers as the %s model but AIFS_VARIANT here is %s"
                % ("ENS" if served_ensemble else "Single", "ens" if self.ensemble() else "single")
            )
        if problems:
            return failed("forecast_sanity", "; ".join(problems))
        return passed("forecast_sanity", "dims %s, %d fields, init_time %s" % (dims, len(variables), init_time))

    def check_bad_input(self, url, init_time, timeout):
        times = self._available_times()
        first = _iso(times[0]) if times else init_time
        light = {"variables": list(LIGHT_VARIABLES)}
        cases = [
            ("no init_time", dict(light, forecast_steps=1)),
            ("init_time not a time", self._request("not-a-time")),
            ("init_time without input", self._request("1990-01-01T00:00")),
            ("init_time without the 6 h earlier input", self._request(first)),
            ("input_dir outside the input directory", self._request(init_time, input_dir="../../etc")),
            ("input_dir that does not exist", self._request(init_time, input_dir="no_such_dir")),
            ("forecast_steps=0", self._request(init_time, forecast_steps=0)),
            ("forecast_steps=-1", self._request(init_time, forecast_steps=-1)),
            ("forecast_steps='four'", self._request(init_time, forecast_steps="four")),
            ("forecast_steps=10000", self._request(init_time, forecast_steps=10000)),
            ("output_format=grib", self._request(init_time, output_format="grib")),
            ("output_dir outside the output directory", self._request(init_time, output_dir="../../../proc/x")),
            ("unknown output field", self._request(init_time, variables=["no_such_field"])),
        ]
        if self.ensemble():
            import config as aifs_config  # noqa: PLC0415

            cases += [
                ("num_samples=0", self._request(init_time, num_samples=0)),
                ("num_samples above the maximum", self._request(init_time, num_samples=aifs_config.MAX_MEMBERS + 1)),
                ("initial_states='bogus'", self._request(init_time, initial_states="bogus")),
            ]
            if init_time not in self._member_init_times(1):
                cases.append(
                    (
                        "initial_states=perturbed without perturbed members",
                        self._request(init_time, initial_states="perturbed"),
                    )
                )
        answered, unanswered, unhandled = [], [], []
        for name, body in cases:
            status, payload = self._post(url, body, timeout)
            if status == 200:
                answered.append(name)
                if isinstance(payload, dict):
                    self._discard(payload)
            elif status == 0:
                unanswered.append("%s: %s" % (name, payload))
            elif status >= 500:
                unhandled.append("%s -> %s" % (name, status))
        if not self.health_check(url, timeout_seconds=30):
            return failed("bad_input", "service stopped answering after bad input")
        if answered:
            return failed("bad_input", "answered with a forecast: " + "; ".join(answered))
        if unanswered:
            return failed("bad_input", "no answer: " + "; ".join(unanswered))
        warnings = ["refused with 500 rather than 4xx: " + "; ".join(unhandled)] if unhandled else []
        return passed("bad_input", "%d invalid requests, all refused" % len(cases), warnings=warnings)

    def check_concurrent_requests(self, url, init_time, timeout):
        steps = [1, 2, 3]
        with ThreadPoolExecutor(max_workers=len(steps)) as pool:
            futures = [pool.submit(self._post, url, self._request(init_time, forecast_steps=s), timeout) for s in steps]
            healthy = True
            while not all(f.done() for f in futures):
                healthy = self._health_ok(url) and healthy
                time.sleep(CONCURRENT_POLL_S)
            results = [(s, f.result()) for s, f in zip(steps, futures)]
        problems, paths = [], []
        for want, (status, payload) in results:
            if status != 200 or not isinstance(payload, dict):
                problems.append("steps=%d -> %s %s" % (want, status, str(payload)[:120]))
                continue
            got = (payload.get("dims") or {}).get("lead_time")
            if got != want + 1:
                problems.append("steps=%d answered with lead_time=%s" % (want, got))
            paths.append(payload.get("output_path"))
            self._discard(payload)
        if len(set(paths)) != len(paths):
            problems.append("concurrent requests shared an output_path")
        if not healthy:
            problems.append("/health was not 200 throughout")
        if problems:
            return failed("concurrent_requests", "; ".join(problems))
        return passed("concurrent_requests", "%d concurrent forecasts, each answered with its own" % len(steps))

    def check_request_fields(self, url, init_time, timeout):
        coverage: dict[str, bool] = {}
        status, baseline = self._post(url, self._request(init_time), timeout)
        if status != 200 or not isinstance(baseline, dict):
            return failed("request_fields", "baseline request -> %s" % status, gating=False)
        self._discard(baseline)
        dims = baseline.get("dims") or {}

        leads = {}
        for s in (1, 2):
            code, body = self._post(url, self._request(init_time, forecast_steps=s), timeout)
            leads[s] = (body.get("dims") or {}).get("lead_time") if code == 200 and isinstance(body, dict) else None
            if isinstance(body, dict):
                self._discard(body)
        coverage["forecast_steps"] = all(leads[s] == s + 1 for s in leads)
        coverage["variables"] = sorted(baseline.get("variables") or []) == sorted(LIGHT_VARIABLES)

        code, body = self._post(url, self._request(init_time, return_data_base64=True), timeout)
        raw = base64.b64decode(body.get("data_base64", "")) if code == 200 and isinstance(body, dict) else b""
        coverage["return_data_base64"] = raw[:3] == b"CDF" or raw[:4] == b"\x89HDF"
        if isinstance(body, dict):
            self._discard(body)

        sub = "aim_harness_out"
        code, body = self._post(url, self._request(init_time, output_dir=sub), timeout)
        path = body.get("output_path", "") if code == 200 and isinstance(body, dict) else ""
        coverage["output_dir"] = os.path.basename(os.path.dirname(path)) == sub
        if isinstance(body, dict):
            self._discard(body)
        if coverage["output_dir"]:
            try:
                os.rmdir(os.path.dirname(path))
            except OSError:
                pass

        if self.ensemble():
            coverage.update(self._ensemble_request_fields(url, init_time, timeout))
        else:
            code, body = self._post(url, self._request(init_time, num_samples=4), timeout)
            after = (body.get("dims") or {}) if code == 200 and isinstance(body, dict) else {}
            coverage["num_samples"] = code == 200 and after == dims
            if isinstance(body, dict):
                self._discard(body)

        honoured = sum(1 for ok in coverage.values() if ok)
        detail = "; ".join("%s=%s" % (f, "yes" if ok else "no") for f, ok in sorted(coverage.items()))
        return CheckResult(
            "request_fields",
            CheckResultType.SCORE,
            True,
            round(honoured / float(len(coverage)), 3),
            detail,
            gating=False,
        )

    def _ensemble_request_fields(self, url, init_time, timeout):
        coverage = {}
        code, body = self._post(url, self._request(init_time, num_samples=2, seed=SEED_A), timeout)
        ok = code == 200 and isinstance(body, dict)
        coverage["num_samples"] = ok and (body.get("dims") or {}).get("member") == 2
        coverage["seed"] = ok and body.get("seeds") == [SEED_A, SEED_A + 1]
        if isinstance(body, dict):
            self._discard(body)

        member_inits = self._member_init_times(2)
        if member_inits:
            code, body = self._post(
                url, self._request(member_inits[0], num_samples=2, initial_states="perturbed"), timeout
            )
            coverage["initial_states"] = (
                code == 200 and isinstance(body, dict) and body.get("initial_states") == "perturbed"
            )
            if isinstance(body, dict):
                self._discard(body)
        return coverage

    def check_ensemble_members(self, url, init_time, timeout):
        n = 2
        body = self._request(init_time, variables=list(MEMBER_VARIABLES), num_samples=n, seed=SEED_A)
        status, payload, fields = self._fetch_fields(url, body, timeout, MEMBER_VARIABLES)
        if fields is None:
            return failed("ensemble_members", "POST %s -> %s %s" % (PREDICT_PATH, status, str(payload)[:200]))
        import numpy as np  # noqa: PLC0415

        problems = []
        want = {"time": 1, "member": n, "lead_time": 2, "values": N320_POINTS}
        if payload.get("dims") != want:
            problems.append("dims %s, want %s" % (payload.get("dims"), want))
        if payload.get("seeds") != [SEED_A + i for i in range(n)]:
            problems.append("seeds %s, requested base %d" % (payload.get("seeds"), SEED_A))
        if payload.get("all_finite") is not True:
            problems.append("non-finite values")
        spread = {}
        for name in MEMBER_VARIABLES:
            values = fields.get(name)
            if values is None or np.shape(values)[:2] != (n, 2):
                problems.append("%s has shape %s, want (%d, 2, points)" % (name, np.shape(values), n))
                continue
            if not np.array_equal(values[0, 0], values[1, 0], equal_nan=True):
                problems.append("%s: members differ at lead 0 h although both start from the analysis" % name)
            if not np.isfinite(values[:, 1]).all():
                problems.append("%s: non-finite values at 6 h" % name)
            spread[name] = _rms_diff(values[0, 1], values[1, 1])
            if not spread[name] > 0:
                problems.append("%s: members are identical at 6 h" % name)
        if problems:
            return failed("ensemble_members", "; ".join(problems))
        return passed(
            "ensemble_members",
            "%d members, same at 0 h, RMS difference at 6 h %s"
            % (n, ", ".join("%s %.4g" % (k, v) for k, v in spread.items())),
        )

    def check_seed_reproducible(self, url, init_time, timeout):
        runs = {}
        for label, seed in (("a", SEED_A), ("b", SEED_A), ("c", SEED_B)):
            body = self._request(init_time, variables=list(MEMBER_VARIABLES), seed=seed)
            status, payload, fields = self._fetch_fields(url, body, timeout, MEMBER_VARIABLES)
            if fields is None:
                return failed("seed_reproducible", "seed %d: POST -> %s %s" % (seed, status, str(payload)[:200]))
            runs[label] = fields
        problems, parts = [], []
        for name in MEMBER_VARIABLES:
            try:
                same = _rms_diff(runs["a"][name][-1], runs["b"][name][-1])
                diff = _rms_diff(runs["a"][name][-1], runs["c"][name][-1])
            except KeyError:
                problems.append("%s missing from the forecast" % name)
                continue
            parts.append("%s same-seed %.4g, different-seed %.4g" % (name, same, diff))
            if not diff > 0:
                problems.append("%s: seeds %d and %d gave the same forecast" % (name, SEED_A, SEED_B))
            elif not same <= SEED_TOLERANCE * diff:
                problems.append(
                    "%s: same seed differs by %.4g, over %.0f%% of %.4g" % (name, same, SEED_TOLERANCE * 100, diff)
                )
        if problems:
            return failed("seed_reproducible", "; ".join(problems + parts))
        return passed("seed_reproducible", "RMS differences at 6 h: " + "; ".join(parts))

    # ----- evaluate checks ---------------------------------------------- #

    @staticmethod
    def check_lead_zero(scores):
        rmse, persistence = scores.get("rmse") or {}, scores.get("persistence_rmse") or {}
        bad = []
        for name, by_lead in rmse.items():
            r0, p24 = by_lead.get("0"), (persistence.get(name) or {}).get("24")
            if r0 is None or p24 is None:
                bad.append("%s: lead 0 or 24 h not scored" % name)
            elif r0 > 0.01 * p24:
                bad.append("%s: rmse(0 h)=%.4g > 1%% of persistence(24 h)=%.4g" % (name, r0, p24))
        if not rmse:
            return failed("lead_zero", "nothing scored")
        if bad:
            return failed("lead_zero", "; ".join(bad))
        return passed("lead_zero", "lead 0 matches the analysis for %d fields" % len(rmse))

    @staticmethod
    def check_forecast_skill(scores):
        members = "rmse_members" in scores
        rmse = scores.get("rmse_members" if members else "rmse") or {}
        persistence = scores.get("persistence_rmse") or {}
        worse, compared = [], 0
        for name, by_lead in rmse.items():
            for lead, value in by_lead.items():
                if int(lead) < 24:
                    continue
                ref = (persistence.get(name) or {}).get(lead)
                if ref is None:
                    continue
                for m, v in enumerate(value if members else [value]):
                    compared += 1
                    if not v < ref:
                        who = "%s member %d" % (name, m) if members else name
                        worse.append("%s at %s h: %.4g >= persistence %.4g" % (who, lead, v, ref))
        if not compared:
            return failed("forecast_skill", "no lead from 24 h on had an analysis to score against")
        if worse:
            return failed("forecast_skill", "no better than persistence: " + "; ".join(worse))
        what = "field/lead/member triples" if members else "field/lead pairs"
        return passed("forecast_skill", "beats persistence at all %d %s from 24 h on" % (compared, what))

    @staticmethod
    def check_ensemble_skill(scores):
        persistence = scores.get("persistence_rmse") or {}
        ens, crps, members = (
            scores.get("ens_mean_rmse") or {},
            scores.get("crps") or {},
            scores.get("rmse_members") or {},
        )
        worse, compared = [], 0
        for name, by_lead in ens.items():
            for lead, value in by_lead.items():
                ref = (persistence.get(name) or {}).get(lead)
                if int(lead) < 24 or ref is None:
                    continue
                compared += 1
                c = (crps.get(name) or {}).get(lead)
                if not value < ref:
                    worse.append("%s ensemble mean at %s h: %.4g >= persistence %.4g" % (name, lead, value, ref))
                if c is None or not c < ref:
                    worse.append("%s CRPS at %s h: %s >= persistence %.4g" % (name, lead, c, ref))
        if not compared:
            return failed("ensemble_skill", "no lead from 24 h on had an analysis to score against")
        ratios = {}
        for name in [n for n in RATIO_FIELDS if n in ens] or list(ens):
            leads = [h for h in ens[name] if 72 <= int(h) <= EVAL_LEAD_HOURS and h in members.get(name, {})]
            if not leads:
                continue
            ens_ms = statistics.fmean(ens[name][h] ** 2 for h in leads)
            member_ms = statistics.fmean(v**2 for h in leads for v in members[name][h])
            ratios[name] = math.sqrt(ens_ms / member_ms) if member_ms > 0 else 1.0
            if not ratios[name] < ENS_MEAN_RATIO_MAX:
                worse.append(
                    "%s: ensemble-mean RMSE is %.3f of the member RMSE (want < %.2f), members barely differ"
                    % (name, ratios[name], ENS_MEAN_RATIO_MAX)
                )
        if not ratios:
            worse.append("no lead from 72 h to %d h had member scores" % EVAL_LEAD_HOURS)
        detail = "ensemble-mean / member RMSE pooled over 72-%d h: %s" % (
            EVAL_LEAD_HOURS,
            ", ".join("%s %.3f" % kv for kv in ratios.items()),
        )
        if worse:
            return failed("ensemble_skill", "; ".join(worse) + "; " + detail)
        return passed(
            "ensemble_skill",
            "ensemble mean and CRPS beat persistence at all %d field/lead pairs; %s" % (compared, detail),
        )

    @staticmethod
    def check_spread_skill(scores):
        spread, ens = scores.get("spread") or {}, scores.get("ens_mean_rmse") or {}
        m = int(scores.get("members") or 0)
        if m < 2:
            return failed("spread_skill", "needs at least 2 members, got %s" % m)
        lo, hi = SPREAD_SKILL_BAND
        ratios, bad = {}, []
        for name, by_lead in spread.items():
            leads = [
                h
                for h, s in by_lead.items()
                if 24 <= int(h) <= EVAL_LEAD_HOURS and s is not None and (ens.get(name) or {}).get(h)
            ]
            if not leads:
                continue
            s2 = statistics.fmean(by_lead[h] ** 2 for h in leads)
            e2 = statistics.fmean(ens[name][h] ** 2 for h in leads)
            ratios[name] = math.sqrt((m + 1.0) / m) * math.sqrt(s2 / e2)
            if not lo < ratios[name] < hi:
                bad.append("%s %.3f" % (name, ratios[name]))
        if not ratios:
            return failed("spread_skill", "no lead from 24 h to %d h had spread and skill" % EVAL_LEAD_HOURS)
        detail = "pooled 24-%d h, %d members: %s" % (
            EVAL_LEAD_HOURS,
            m,
            ", ".join("%s %.3f" % kv for kv in ratios.items()),
        )
        if bad:
            return failed("spread_skill", "outside %.1f-%.1f: %s; %s" % (lo, hi, ", ".join(bad), detail))
        return passed("spread_skill", detail)

    @staticmethod
    def _score_at_120h(scores, key, check_name, label):
        value = ((scores.get(key) or {}).get("z_500") or {}).get(str(EVAL_LEAD_HOURS))
        if value is None:
            return CheckResult(check_name, CheckResultType.SCORE, False, None, "z_500 %s at 120 h not scored" % label)
        detail = "z_500 %s at 120 h = %.2f m2 s-2 over %s members from %s" % (
            label,
            value,
            scores.get("members"),
            scores.get("init_time"),
        )
        return CheckResult(check_name, CheckResultType.SCORE, True, round(value, 3), detail)

    @staticmethod
    def check_accuracy_metric(scores):
        value = ((scores.get("rmse") or {}).get("z_500") or {}).get(str(EVAL_LEAD_HOURS))
        if value is None:
            return CheckResult(ACCURACY_METRIC, CheckResultType.SCORE, False, None, "z_500 at 120 h not scored")
        ref = ((scores.get("persistence_rmse") or {}).get("z_500") or {}).get(str(EVAL_LEAD_HOURS))
        detail = "z_500 RMSE at 120 h = %.2f m2 s-2 (persistence %s) from %s" % (
            value,
            "%.2f" % ref if ref is not None else "n/a",
            scores.get("init_time"),
        )
        if "members" in scores:
            detail += ", mean over %s members" % scores["members"]
        return CheckResult(ACCURACY_METRIC, CheckResultType.SCORE, True, round(value, 3), detail)

    # ----- input times -------------------------------------------------- #

    def _available_times(self) -> list[datetime.datetime]:
        root = os.environ.get("AIM_INPUT_PATH", "").strip()
        if not root or not os.path.isdir(root):
            return []
        import data_utils  # noqa: PLC0415

        return data_utils.available_times(root)

    def _initial_times(self) -> list[datetime.datetime]:
        """Times whose 6 h earlier input is also present."""
        times = self._available_times()
        step = datetime.timedelta(hours=TIMESTEP_HOURS)
        have = set(times)
        return [t for t in times if t - step in have]

    def smoke_init_time(self) -> tuple[str | None, str]:
        """The first initial time the baked input supports, or ``(None, reason)``."""
        root = os.environ.get("AIM_INPUT_PATH", "").strip()
        if not root:
            return None, "AIM_INPUT_PATH is unset"
        if not os.path.isdir(root):
            return None, "AIM_INPUT_PATH=%s is not a directory" % root
        inits = self._initial_times()
        if not inits:
            return None, "%s has no two consecutive 6-hourly input times" % root
        return _iso(inits[0]), ""

    def eval_init_time(self) -> tuple[str | None, str]:
        """The first initial time with an analysis 120 h later, or ``(None, reason)``."""
        init, reason = self.smoke_init_time()
        if init is None:
            return None, reason
        have = set(self._available_times())
        lead = datetime.timedelta(hours=EVAL_LEAD_HOURS)
        for t in self._initial_times():
            if t + lead in have:
                return _iso(t), ""
        return None, "no initial time has an analysis %d h later" % EVAL_LEAD_HOURS

    def _member_init_times(self, members) -> list[str]:
        """Initial times at which perturbed members pf01..pf<members> all have both inputs."""
        root = os.environ.get("AIM_INPUT_PATH", "").strip()
        if not root:
            return []
        import config as aifs_config  # noqa: PLC0415
        import data_utils  # noqa: PLC0415

        step = datetime.timedelta(hours=TIMESTEP_HOURS)
        common = None
        for i in range(1, members + 1):
            path = os.path.join(root, aifs_config.MEMBERS_SUBDIR, "pf%02d" % i)
            if not os.path.isdir(path):
                return []
            have = set(data_utils.available_times(path))
            inits = {t for t in have if t - step in have}
            common = inits if common is None else common & inits
        return [_iso(t) for t in sorted(common or ())]

    # ----- helpers ------------------------------------------------------ #

    @staticmethod
    def ensemble() -> bool:
        """True when AIFS_VARIANT selects AIFS ENS."""
        import config as aifs_config  # noqa: PLC0415

        return bool(aifs_config.ENSEMBLE)

    def _fetch_fields(self, url, body, timeout, names):
        """POST asking for the forecast inline; ``(status, payload, {name: array})``, fields None on failure."""
        status, payload = self._post(url, dict(body, return_data_base64=True), timeout)
        if status != 200 or not isinstance(payload, dict):
            return status, payload, None
        self._discard(payload)
        raw = base64.b64decode(payload.pop("data_base64", "") or "")
        try:
            return status, payload, self._decode_fields(raw, names)
        except Exception as exc:  # noqa: BLE001
            return status, "cannot read the inline forecast: %s" % exc, None

    @staticmethod
    def _decode_fields(raw, names):
        """Fields of a NetCDF forecast held in ``raw``, without the time dimension."""
        import xarray as xr  # noqa: PLC0415

        with tempfile.NamedTemporaryFile(suffix=".nc") as fh:
            fh.write(raw)
            fh.flush()
            with xr.open_dataset(fh.name) as ds:
                return {n: ds[n].values[0] for n in names if n in ds}

    @staticmethod
    def _eval_members(config):
        for raw in (config.get("evaluate_num_samples"), os.environ.get("AIM_HARNESS_NUM_SAMPLES")):
            try:
                n = int(raw)
            except (TypeError, ValueError):
                continue
            if n >= 2:
                return n
        return DEFAULT_EVAL_MEMBERS

    @staticmethod
    def _request(init_time, **overrides):
        body = {"init_time": init_time, "forecast_steps": 1, "variables": list(LIGHT_VARIABLES)}
        body.update(overrides)
        return body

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

    @staticmethod
    def _discard(payload):
        """Delete a forecast file the service wrote, when it is reachable from here."""
        path = payload.get("output_path") if isinstance(payload, dict) else None
        if path and path.endswith(".nc") and os.path.isfile(path):
            try:
                os.remove(path)
            except OSError as exc:
                logger.debug("could not remove %s: %s", path, exc)

    @staticmethod
    def _lsm_path():
        import config as aifs_config  # noqa: PLC0415

        for path in aifs_config.weights_candidates(aifs_config.LSM_FILE):
            if os.path.isfile(path):
                return path
        from huggingface_hub import hf_hub_download  # noqa: PLC0415

        return hf_hub_download(
            repo_id=aifs_config.HF_REPO, filename=aifs_config.LSM_FILE, revision=aifs_config.HF_REVISION
        )

    @staticmethod
    def _bench_requests(config):
        for raw in (config.get("benchmark_n_requests"), os.environ.get("AIM_HARNESS_NUM_REQUESTS")):
            try:
                n = int(raw)
            except (TypeError, ValueError):
                continue
            if n >= 1:
                return n
        return DEFAULT_BENCH_REQUESTS


def _iso(when):
    return when.strftime("%Y-%m-%dT%H:%M")


def _same_time(a, b):
    try:
        parse = lambda v: datetime.datetime.strptime(str(v).rstrip("Z")[:16], "%Y-%m-%dT%H:%M")  # noqa: E731
        return parse(a) == parse(b)
    except ValueError:
        return False


def _rounded(table):
    if not isinstance(table, dict):
        return table
    return {
        k: {lead: None if v is None else round(float(v), 5) for lead, v in leads.items()} for k, leads in table.items()
    }


def _rounded_lists(table):
    if not isinstance(table, dict):
        return table
    return {k: {lead: [round(float(v), 5) for v in vs] for lead, vs in leads.items()} for k, leads in table.items()}


def _rms_diff(a, b):
    """Root-mean-square difference over points where both are finite."""
    import numpy as np  # noqa: PLC0415

    a, b = np.asarray(a, dtype=np.float64), np.asarray(b, dtype=np.float64)
    ok = np.isfinite(a) & np.isfinite(b)
    return float(np.sqrt(np.mean((a[ok] - b[ok]) ** 2))) if ok.any() else float("nan")
