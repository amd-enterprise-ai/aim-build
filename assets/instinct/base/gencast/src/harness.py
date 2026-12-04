# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# No `from __future__ import annotations` here; postponed annotations break
# harness discovery.

"""Harness for the GenCast weather models served over HTTP via BentoML.

Checks talk to the running service; the CLI starts and stops it. Initial
conditions, and the truth forecasts are scored against, come from the NetCDF
files in ``AIM_INPUT_PATH`` (this base image holds one ERA5 example).
``config``, ``data_utils``, ``model_runner`` and ``scoring`` are the engine's
modules in the same directory, imported only inside the methods that need them
so ``list-checks`` stays free of numpy, xarray and JAX.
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

TIMESTEP_HOURS = 12

# The first request compiles the model, so no forecast request gets less than
# this many seconds, whatever --timeout says.
MIN_REQUEST_TIMEOUT_S = 3600

# Every output field of a full forecast.
EXPECTED_VARIABLES = (
    "2m_temperature",
    "mean_sea_level_pressure",
    "10m_v_component_of_wind",
    "10m_u_component_of_wind",
    "total_precipitation_12hr",
    "sea_surface_temperature",
    "temperature",
    "geopotential",
    "u_component_of_wind",
    "v_component_of_wind",
    "vertical_velocity",
    "specific_humidity",
)
# Few small fields, for the checks that send many requests.
LIGHT_VARIABLES = ("2m_temperature", "mean_sea_level_pressure", "geopotential")
LIGHT_LEVELS = (500,)
MEMBER_FIELDS = ("geopotential_500", "2m_temperature")

DEFAULT_BENCH_REQUESTS = 3
BENCH_FORECAST_STEPS = 4
# 48 h, the furthest lead the image's own example holds an analysis for.
EVAL_LEAD_HOURS = 48
DEFAULT_EVAL_MEMBERS = 4
ENS_MEAN_METRIC = "geopotential_500_ens_mean_rmse_48h"
CRPS_METRIC = "geopotential_500_crps_48h"

# Fixed seeds keep runs comparable; the bound below still allows for
# non-deterministic GPU kernels.
SEED_A, SEED_B = 7, 8
BENCH_SEED = 100
EVAL_SEED = 1000
# Same-seed difference allowed, as a fraction of the different-seed difference.
SEED_TOLERANCE = 0.05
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


def _grid():
    """``{"lat": n, "lon": n}`` of the checkpoint the service runs, from GENCAST_CHECKPOINT."""
    import config as gencast_config  # noqa: PLC0415

    lat, lon = gencast_config.GRID
    return {"lat": lat, "lon": lon}


def _coverage_gaps(scores, members=None):
    """What an evaluation lacks: a member, a scored field or lead from 24 h on, or finite values.

    The scorer leaves out what it cannot score rather than failing, so a verdict
    over what remains could pass on a fraction of the forecast.
    """
    import data_utils  # noqa: PLC0415

    gaps = []
    want = scores.get("members") if members is None else members
    if scores.get("members") != want:
        gaps.append("%s members scored, %s requested" % (scores.get("members"), want))
    leads = [str(h) for h in range(2 * TIMESTEP_HOURS, EVAL_LEAD_HOURS + 1, TIMESTEP_HOURS)]
    rmse = scores.get("rmse_members") or {}
    persistence = scores.get("persistence_rmse") or {}
    finite = scores.get("finite_fraction") or {}
    for name in data_utils.SCORE_VARIABLES:
        absent = [
            h
            for h in leads
            if len((rmse.get(name) or {}).get(h) or []) != want or (persistence.get(name) or {}).get(h) is None
        ]
        if absent:
            gaps.append("%s not scored at %s h" % (name, ", ".join(absent)))
        if finite.get(name) != 1.0:
            gaps.append("%s finite fraction %s" % (name, finite.get(name)))
    return gaps


class GenCastHarness(ModelHarness):
    ENGINE = "bentoml"
    ENV_PREFIX = "GENCAST"

    CHECKS = [
        CheckInfo(
            name="accelerator_visible",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.RUNTIME,
            description="JAX's default backend is the GPU inside the container, and the device is reported.",
        ),
        CheckInfo(
            name="weights_resolvable",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.RUNTIME,
            description="The checkpoint and the four statistics files exist in GENCAST_WEIGHTS_DIR when it is set; "
            "otherwise reports whether the cache holds them or the service will download them at startup.",
        ),
        CheckInfo(
            name="input_data",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.RUNTIME,
            description="AIM_INPUT_PATH holds a NetCDF input with every field the model reads at two times 12 h "
            "apart, so there is an initial time with its 12 h earlier input.",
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
            description="HTTP POST /v1/inference for one member and one 12-hour step from the first initial time "
            "in the input, all output fields; the response carries output_path, dims and all_finite=true.",
        ),
        CheckInfo(
            name="forecast_sanity",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="The smoke response has dims time=1, member=1, lead_time=1, level=13, the lat and lon of "
            "the checkpoint's grid (721 and 1440 at 0.25 degree), every output field, lead_time_hours [12], and "
            "init_time equal to the requested time.",
        ),
        CheckInfo(
            name="bad_input",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="Invalid /v1/inference requests (no input, both inputs, bad base64, a path outside the "
            "input or output directory, a missing file, init_time without its earlier input or not a time, bad "
            "forecast_steps or num_samples, unknown fields or levels, unsupported output_format). Fails if any "
            "is answered with a forecast or not answered at all, or the service stops answering; a 500 rather "
            "than a 4xx is a warning.",
        ),
        CheckInfo(
            name="concurrent_requests",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="Two forecasts of 1 and 2 steps at once: each answer has its own lead_time count and "
            "output file, and /health stays 200 throughout.",
        ),
        CheckInfo(
            name="request_fields",
            result_type=CheckResultType.SCORE,
            scope=CheckScope.OFFLINE,
            description="Fraction of request fields the service honours (forecast_steps, variables, levels, "
            "num_samples, seed, return_data_base64, output_dir). Does not gate.",
        ),
        CheckInfo(
            name="ensemble_members",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="A 2-member, one-step forecast has dims member=2, the requested seed, finite values and "
            "different members at 12 h.",
        ),
        CheckInfo(
            name="seed_reproducible",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="Two one-member forecasts with the same seed differ by at most 5% of the difference "
            "between two different seeds, for geopotential_500 and 2m_temperature at 12 h, and different seeds "
            "do differ.",
        ),
        CheckInfo(
            name="latency",
            result_type=CheckResultType.SCORE,
            scope=CheckScope.OFFLINE,
            description="Wall-clock p50 in ms of N /v1/inference requests, each a 48 h (4-step) forecast of one "
            "member with a fixed seed and three light fields, including input preparation; the server's own "
            "forecast and preparation times are reported alongside.",
        ),
        CheckInfo(
            name="forecast_skill",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="Every member of a 48 h ensemble forecast from the first initial time beats persistence "
            "(area-weighted RMSE against the analyses in the input) for 2m_temperature, mean_sea_level_pressure, "
            "geopotential_500, temperature_850 and the 10 m winds at 24 h and later. Fails when a requested "
            "member, one of these fields at a lead from 24 h to 48 h, or its persistence score is missing, or "
            "when the forecast of a scored field holds non-finite values.",
        ),
        CheckInfo(
            name="ensemble_skill",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="Ensemble-mean RMSE and fair CRPS beat persistence at every scored lead from 24 h on, and "
            "the ensemble mean is no worse than the average member.",
        ),
        CheckInfo(
            name="spread_skill",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="Spread/skill ratio per scored field, pooled over 24 h to 48 h, lies between 0.3 and 3; "
            "1 is a reliable ensemble.",
        ),
        CheckInfo(
            name=ENS_MEAN_METRIC,
            result_type=CheckResultType.SCORE,
            scope=CheckScope.OFFLINE,
            description="Area-weighted RMSE of the ensemble-mean geopotential at 500 hPa (m2 s-2) at 48 h against "
            "the analysis in the input; lower is better. Falls as the member count grows.",
        ),
        CheckInfo(
            name=CRPS_METRIC,
            result_type=CheckResultType.SCORE,
            scope=CheckScope.OFFLINE,
            description="Area-weighted fair CRPS of geopotential at 500 hPa (m2 s-2) at 48 h; lower is better.",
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
            later = (
                "predict_smoke",
                "forecast_sanity",
                "bad_input",
                "concurrent_requests",
                "request_fields",
                "ensemble_members",
                "seed_reproducible",
            )
            source, init_time, input_reason = self.smoke_input()
            if not healthy:
                checks += [skipped(name, "service is not healthy") for name in later]
            elif init_time is None:
                checks.append(failed("predict_smoke", "no input: " + input_reason))
                checks += [skipped(name, "no input: " + input_reason) for name in later[1:]]
            else:
                smoke, payload = self.run_predict_smoke(url, source, init_time, timeout)
                checks.append(smoke)
                if smoke.success:
                    checks.append(self.check_forecast_sanity(payload, init_time))
                    checks.append(self.check_bad_input(url, source, init_time, timeout))
                    checks.append(self.check_concurrent_requests(url, source, init_time, timeout))
                    checks.append(self.check_request_fields(url, source, init_time, timeout))
                    checks.append(self.check_ensemble_members(url, source, init_time, timeout))
                    checks.append(self.check_seed_reproducible(url, source, init_time, timeout))
                else:
                    checks += [skipped(name, "predict_smoke failed") for name in later[1:]]

        if not checks:
            return HarnessResult(success=False, summary="gencast validation: no check scope selected")
        ran = [c for c in checks if not c.skipped]
        ok = all(c.success for c in checks if c.gating)
        return HarnessResult(
            success=ok,
            summary="gencast validation: %d/%d checks passed, %d skipped"
            % (sum(c.success for c in ran), len(ran), len(checks) - len(ran)),
            checks=checks,
        )

    # ----- benchmark ---------------------------------------------------- #

    def benchmark(self, config):
        """Wall-clock latency of 48 h forecasts, N comes from the profile, then AIM_HARNESS_NUM_REQUESTS."""
        source, init_time, reason = self.smoke_input()
        if init_time is None:
            return HarnessResult(success=False, summary="Cannot benchmark: " + reason)
        url = config.resolve_service_url()
        if not self.health_check(url, timeout_seconds=min(config.timeout_seconds, 60)):
            return HarnessResult(success=False, summary="Cannot benchmark: service unreachable at " + url)

        n = self._bench_requests(config)
        steps = int(config.get("benchmark_forecast_steps", BENCH_FORECAST_STEPS))
        members = max(1, int(config.get("benchmark_num_samples", 1)))
        body = self._request(source, init_time, forecast_steps=steps, num_samples=members, seed=BENCH_SEED)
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
        detail = "%d/%d ok; p50=%.1f ms p95=%.1f ms for %d-step forecasts of %d member(s)" % (
            len(latencies_ms),
            n,
            stats["p50_ms"],
            stats["p95_ms"],
            steps,
            members,
        )
        metrics = dict(
            stats,
            forecast_p50_ms=latency_stats(forecast_ms).get("p50_ms"),
            prepare_input_p50_ms=latency_stats(prepare_ms).get("p50_ms"),
            forecast_steps=steps,
            num_samples=members,
            seed=BENCH_SEED,
            init_time=init_time,
            n_requests=n,
            succeeded=len(latencies_ms),
            failures=failures,
            optimizations=optimizations,
        )
        return HarnessResult(
            success=ok,
            summary="gencast benchmark: p50=%.1f ms over %d/%d %d-step forecasts"
            % (stats["p50_ms"], len(latencies_ms), n, steps),
            checks=[CheckResult("latency", CheckResultType.SCORE, ok, stats["p50_ms"], detail)],
            metrics=metrics,
        )

    # ----- evaluate ----------------------------------------------------- #

    def evaluate(self, config):
        """Score a 48 h ensemble forecast against the analyses in the input."""
        source, init_time, reason = self.eval_input()
        if init_time is None:
            return HarnessResult(success=False, summary="Cannot evaluate: " + reason)
        url = config.resolve_service_url()
        if not self.health_check(url, timeout_seconds=min(config.timeout_seconds, 60)):
            return HarnessResult(success=False, summary="Cannot evaluate: service unreachable at " + url)

        import data_utils  # noqa: PLC0415

        names = list(data_utils.SCORE_VARIABLES)
        variables = sorted({data_utils.split_field_name(n)[0] for n in names})
        levels = sorted({lv for _, lv in map(data_utils.split_field_name, names) if lv is not None})
        members = self._eval_members(config)
        body = self._request(
            source,
            init_time,
            forecast_steps=EVAL_LEAD_HOURS // TIMESTEP_HOURS,
            variables=variables,
            levels=levels,
            num_samples=members,
            seed=EVAL_SEED,
        )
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

            scores = scoring.score_file(path, self._input_path(source), names)
        finally:
            self._discard(payload)
        checks = [
            self.check_forecast_skill(scores, members),
            self.check_ensemble_skill(scores),
            self.check_spread_skill(scores),
            self._score_at_eval_lead(scores, "ens_mean_rmse", ENS_MEAN_METRIC, "ensemble-mean RMSE"),
            self._score_at_eval_lead(scores, "crps", CRPS_METRIC, "fair CRPS"),
        ]
        metrics = {
            ENS_MEAN_METRIC: checks[3].value,
            CRPS_METRIC: checks[4].value,
            "init_time": scores.get("init_time"),
            "members": scores.get("members"),
            "seed": EVAL_SEED,
            "units": scores.get("units"),
            "rmse_members": _rounded_lists(scores.get("rmse_members")),
            "ens_mean_rmse": _rounded(scores.get("ens_mean_rmse")),
            "crps": _rounded(scores.get("crps")),
            "spread": _rounded(scores.get("spread")),
            "spread_skill": _rounded(scores.get("spread_skill")),
            "persistence_rmse": _rounded(scores.get("persistence_rmse")),
            "skipped_leads": scores.get("skipped_leads"),
            "optimizations": payload.get("optimizations") or {},
        }
        summary = "gencast evaluation from %s, %s members: %s=%s, %s=%s, skill over persistence %s" % (
            init_time,
            scores.get("members"),
            ENS_MEAN_METRIC,
            checks[3].value,
            CRPS_METRIC,
            checks[4].value,
            "yes" if checks[0].success and checks[1].success else "no",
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
            import jax  # noqa: PLC0415

            backend = jax.default_backend()
            ok = backend in ("gpu", "rocm")
            detail = (
                "%s: %s" % (backend, ", ".join(getattr(d, "device_kind", str(d)) for d in jax.devices()))
                if ok
                else "JAX backend is %r; map /dev/kfd and /dev/dri and use the jax ROCm plugin" % backend
            )
        except Exception as exc:  # noqa: BLE001
            ok, detail = False, "jax import failed: %s" % exc
        return CheckResult("accelerator_visible", CheckResultType.PASS_FAIL, ok, ok, detail)

    def check_weights_resolvable(self):
        """Where the checkpoint and statistics come from, without downloading them."""
        try:
            import config as gencast_config  # noqa: PLC0415
            import model_runner  # noqa: PLC0415

            tables = [(gencast_config.CHECKPOINT, gencast_config.CHECKPOINTS)]
            tables += [(name, gencast_config.STATS_FILES) for name in gencast_config.STATS_FILES]
            if gencast_config.WEIGHTS_DIR:
                missing = []
                for name, table in tables:
                    try:
                        model_runner.resolve_file(name, table, download=False)
                    except FileNotFoundError:
                        missing.append(name)
                if missing:
                    return failed(
                        "weights_resolvable",
                        "GENCAST_WEIGHTS_DIR=%s lacks %s" % (gencast_config.WEIGHTS_DIR, missing),
                    )
                return passed("weights_resolvable", "GENCAST_WEIGHTS_DIR=%s" % gencast_config.WEIGHTS_DIR)
            if gencast_config.CHECKPOINT not in gencast_config.CHECKPOINTS:
                return failed(
                    "weights_resolvable",
                    "GENCAST_CHECKPOINT=%r is not a known checkpoint: %s"
                    % (gencast_config.CHECKPOINT, sorted(gencast_config.CHECKPOINTS)),
                )
            absent = [name for name, table in tables if model_runner.resolve_file(name, table, download=False) is None]
            if not absent:
                return passed("weights_resolvable", "cache under %s" % gencast_config.download_dir())
            return passed(
                "weights_resolvable",
                "will download %s from %s at startup" % (sorted(absent), gencast_config.GCS_BASE_URL),
            )
        except Exception as exc:  # noqa: BLE001
            return failed("weights_resolvable", str(exc))

    def check_input_data(self):
        source, init_time, reason = self.smoke_input()
        if init_time is None:
            return failed("input_data", reason)
        return passed(
            "input_data",
            "%s in %s; first initial time %s" % (source, os.environ.get("AIM_INPUT_PATH", ""), init_time),
        )

    # ----- inference checks --------------------------------------------- #

    def run_predict_smoke(self, url: str, source: str, init_time: str, timeout: int) -> tuple[CheckResult, dict]:
        body = self._request(source, init_time, variables=[], levels=[])
        status, payload = self._post(url, body, timeout)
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
        want = dict(_grid(), time=1, member=1, lead_time=1, level=13)
        wrong = {k: dims.get(k) for k, v in want.items() if dims.get(k) != v}
        variables = set(payload.get("variables") or [])
        missing = [v for v in EXPECTED_VARIABLES if v not in variables]
        problems = []
        if wrong:
            problems.append("dims %s, want %s" % (wrong, want))
        if missing:
            problems.append("missing fields %s" % missing)
        if payload.get("lead_time_hours") != [TIMESTEP_HOURS]:
            problems.append("lead_time_hours %s, want [%d]" % (payload.get("lead_time_hours"), TIMESTEP_HOURS))
        if not _same_time(payload.get("init_time"), init_time):
            problems.append("init_time %s, requested %s" % (payload.get("init_time"), init_time))
        if payload.get("all_finite") is not True:
            problems.append("non-finite values")
        if problems:
            return failed("forecast_sanity", "; ".join(problems))
        return passed("forecast_sanity", "dims %s, %d fields, init_time %s" % (dims, len(variables), init_time))

    def check_bad_input(self, url, source, init_time, timeout):
        good = self._request(source, init_time)
        no_input = {k: v for k, v in good.items() if k != "input_netcdf_path"}
        early = self._first_time(source)
        cases = [
            ("no input", no_input),
            ("both inputs", dict(good, input_netcdf_b64=base64.b64encode(b"CDF\x01").decode())),
            ("input_netcdf_b64 not base64", dict(no_input, input_netcdf_b64="not base64!")),
            ("input_netcdf_b64 not NetCDF", dict(no_input, input_netcdf_b64=base64.b64encode(b"hello").decode())),
            ("input path outside the input directory", dict(good, input_netcdf_path="../../etc/passwd")),
            ("input path that does not exist", dict(good, input_netcdf_path="no_such_file.nc")),
            ("init_time not a time", dict(good, init_time="not-a-time")),
            ("init_time without input", dict(good, init_time="1990-01-01T00:00")),
            ("init_time without the 12 h earlier input", dict(good, init_time=early or "1990-01-01T00:00")),
            ("forecast_steps=0", dict(good, forecast_steps=0)),
            ("forecast_steps=-1", dict(good, forecast_steps=-1)),
            ("forecast_steps='four'", dict(good, forecast_steps="four")),
            ("forecast_steps=10000", dict(good, forecast_steps=10000)),
            ("num_samples=0", dict(good, num_samples=0)),
            ("num_samples=100000", dict(good, num_samples=100000)),
            ("output_format=grib", dict(good, output_format="grib")),
            ("output_dir outside the output directory", dict(good, output_dir="../../../proc/x")),
            ("unknown output field", dict(good, variables=["no_such_field"])),
            ("unknown pressure level", dict(good, levels=[123])),
        ]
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

    def check_concurrent_requests(self, url, source, init_time, timeout):
        steps = [1, 2]
        with ThreadPoolExecutor(max_workers=len(steps)) as pool:
            futures = [
                pool.submit(self._post, url, self._request(source, init_time, forecast_steps=s), timeout) for s in steps
            ]
            healthy = True
            while not all(f.done() for f in futures):
                healthy = self._health_ok(url) and healthy
                time.sleep(1.0)
            results = [(s, f.result()) for s, f in zip(steps, futures)]
        problems, paths = [], []
        for want, (status, payload) in results:
            if status != 200 or not isinstance(payload, dict):
                problems.append("steps=%d -> %s %s" % (want, status, str(payload)[:120]))
                continue
            got = (payload.get("dims") or {}).get("lead_time")
            if got != want:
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

    def check_request_fields(self, url, source, init_time, timeout):
        coverage: dict[str, bool] = {}
        status, baseline = self._post(url, self._request(source, init_time), timeout)
        if status != 200 or not isinstance(baseline, dict):
            return failed("request_fields", "baseline request -> %s" % status, gating=False)
        self._discard(baseline)
        coverage["variables"] = sorted(baseline.get("variables") or []) == sorted(LIGHT_VARIABLES)
        coverage["levels"] = (baseline.get("dims") or {}).get("level") == len(LIGHT_LEVELS)
        coverage["seed"] = baseline.get("seed") == SEED_A

        code, body = self._post(url, self._request(source, init_time, forecast_steps=2), timeout)
        ok = code == 200 and isinstance(body, dict)
        coverage["forecast_steps"] = ok and (body.get("dims") or {}).get("lead_time") == 2
        if isinstance(body, dict):
            self._discard(body)

        code, body = self._post(url, self._request(source, init_time, num_samples=2), timeout)
        ok = code == 200 and isinstance(body, dict)
        coverage["num_samples"] = ok and (body.get("dims") or {}).get("member") == 2
        if isinstance(body, dict):
            self._discard(body)

        code, body = self._post(url, self._request(source, init_time, return_data_base64=True), timeout)
        raw = b""
        if code == 200 and isinstance(body, dict):
            try:
                raw = base64.b64decode(body.get("data_base64", ""))
            except (TypeError, ValueError):
                pass
        coverage["return_data_base64"] = raw[:3] == b"CDF" or raw[:4] == b"\x89HDF"
        if isinstance(body, dict):
            self._discard(body)

        sub = "aim_harness_out"
        code, body = self._post(url, self._request(source, init_time, output_dir=sub), timeout)
        path = body.get("output_path", "") if code == 200 and isinstance(body, dict) else ""
        coverage["output_dir"] = os.path.basename(os.path.dirname(path)) == sub
        if isinstance(body, dict):
            self._discard(body)
        if coverage["output_dir"]:
            try:
                os.rmdir(os.path.dirname(path))
            except OSError:
                pass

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

    def check_ensemble_members(self, url, source, init_time, timeout):
        n = 2
        body = self._request(source, init_time, num_samples=n, seed=SEED_A)
        status, payload, fields = self._fetch_fields(url, body, timeout, MEMBER_FIELDS)
        if fields is None:
            return failed("ensemble_members", "POST %s -> %s %s" % (PREDICT_PATH, status, str(payload)[:200]))
        import numpy as np  # noqa: PLC0415

        problems = []
        want = dict(_grid(), time=1, member=n, lead_time=1, level=len(LIGHT_LEVELS))
        if payload.get("dims") != want:
            problems.append("dims %s, want %s" % (payload.get("dims"), want))
        if payload.get("seed") != SEED_A:
            problems.append("seed %s, requested %d" % (payload.get("seed"), SEED_A))
        if payload.get("all_finite") is not True:
            problems.append("non-finite values")
        spread = {}
        for name in MEMBER_FIELDS:
            values = fields.get(name)
            if values is None or np.shape(values)[:2] != (n, 1):
                problems.append("%s has shape %s, want (%d, 1, lat, lon)" % (name, np.shape(values), n))
                continue
            spread[name] = _rms_diff(values[0, 0], values[1, 0])
            if not spread[name] > 0:
                problems.append("%s: members are identical at 12 h" % name)
        if problems:
            return failed("ensemble_members", "; ".join(problems))
        return passed(
            "ensemble_members",
            "%d members, RMS difference at 12 h %s" % (n, ", ".join("%s %.4g" % (k, v) for k, v in spread.items())),
        )

    def check_seed_reproducible(self, url, source, init_time, timeout):
        runs = {}
        for label, seed in (("a", SEED_A), ("b", SEED_A), ("c", SEED_B)):
            body = self._request(source, init_time, seed=seed)
            status, payload, fields = self._fetch_fields(url, body, timeout, MEMBER_FIELDS)
            if fields is None:
                return failed("seed_reproducible", "seed %d: POST -> %s %s" % (seed, status, str(payload)[:200]))
            runs[label] = fields
        problems, parts = [], []
        for name in MEMBER_FIELDS:
            try:
                same = _rms_diff(runs["a"][name][0, -1], runs["b"][name][0, -1])
                diff = _rms_diff(runs["a"][name][0, -1], runs["c"][name][0, -1])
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
        return passed("seed_reproducible", "RMS differences at 12 h: " + "; ".join(parts))

    # ----- evaluate checks ---------------------------------------------- #

    @staticmethod
    def check_forecast_skill(scores, members=None):
        gaps = _coverage_gaps(scores, members)
        if gaps:
            return failed("forecast_skill", "incomplete scores: " + "; ".join(gaps))
        rmse = scores.get("rmse_members") or {}
        persistence = scores.get("persistence_rmse") or {}
        worse, compared = [], 0
        for name, by_lead in rmse.items():
            for lead, values in by_lead.items():
                ref = (persistence.get(name) or {}).get(lead)
                if int(lead) < 24 or ref is None:
                    continue
                for m, v in enumerate(values):
                    compared += 1
                    if not v < ref:
                        worse.append("%s member %d at %s h: %.4g >= persistence %.4g" % (name, m, lead, v, ref))
        if not compared:
            return failed("forecast_skill", "no lead from 24 h on had an analysis to score against")
        if worse:
            return failed("forecast_skill", "no better than persistence: " + "; ".join(worse))
        return passed("forecast_skill", "beats persistence at all %d field/lead/member triples from 24 h on" % compared)

    @staticmethod
    def check_ensemble_skill(scores):
        persistence = scores.get("persistence_rmse") or {}
        ens, crps, members = (
            scores.get("ens_mean_rmse") or {},
            scores.get("crps") or {},
            scores.get("rmse_members") or {},
        )
        worse, compared, ratios = [], 0, {}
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
            leads = [h for h in by_lead if int(h) >= 24 and h in members.get(name, {})]
            if leads:
                ens_ms = statistics.fmean(by_lead[h] ** 2 for h in leads)
                member_ms = statistics.fmean(v**2 for h in leads for v in members[name][h])
                ratios[name] = math.sqrt(ens_ms / member_ms) if member_ms > 0 else 1.0
                if ratios[name] > 1.0 + 1e-6:
                    worse.append("%s: ensemble-mean RMSE is %.3f of the member RMSE" % (name, ratios[name]))
        if not compared:
            return failed("ensemble_skill", "no lead from 24 h on had an analysis to score against")
        detail = "ensemble-mean / member RMSE pooled from 24 h: %s" % ", ".join("%s %.3f" % kv for kv in ratios.items())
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
    def _score_at_eval_lead(scores, key, check_name, label):
        value = ((scores.get(key) or {}).get("geopotential_500") or {}).get(str(EVAL_LEAD_HOURS))
        if value is None:
            return CheckResult(
                check_name, CheckResultType.SCORE, False, None, "geopotential_500 %s at 48 h not scored" % label
            )
        detail = "geopotential_500 %s at 48 h = %.2f m2 s-2 over %s members from %s" % (
            label,
            value,
            scores.get("members"),
            scores.get("init_time"),
        )
        return CheckResult(check_name, CheckResultType.SCORE, True, round(value, 3), detail)

    # ----- inputs ------------------------------------------------------- #

    @staticmethod
    def _input_root():
        return os.environ.get("AIM_INPUT_PATH", "").strip()

    def _input_path(self, source):
        return os.path.join(self._input_root(), source)

    def _input_times(self):
        """``{file name: [valid times]}`` for the NetCDF inputs directly under AIM_INPUT_PATH that hold every
        field the model reads; a file without them would be picked and then fail inference."""
        root = self._input_root()
        if not root or not os.path.isdir(root):
            return {}
        import data_utils  # noqa: PLC0415

        found = {}
        for name in sorted(os.listdir(root)):
            if not name.endswith(".nc"):
                continue
            try:
                ds = data_utils.open_input(os.path.join(root, name))
            except ValueError as exc:
                logger.debug("skipping %s: %s", name, exc)
                continue
            try:
                missing = data_utils.missing_variables(ds)
                if missing:
                    logger.debug("skipping %s: it lacks %s", name, ", ".join(missing))
                    continue
                found[name] = data_utils.file_times(ds)
            finally:
                ds.close()
        return found

    def smoke_input(self) -> tuple[str | None, str | None, str]:
        """``(file, first initial time, "")``, or ``(None, None, reason)``."""
        root = self._input_root()
        if not root:
            return None, None, "AIM_INPUT_PATH is unset"
        if not os.path.isdir(root):
            return None, None, "AIM_INPUT_PATH=%s is not a directory" % root
        import data_utils  # noqa: PLC0415

        for name, times in self._input_times().items():
            inits = data_utils.initial_times(times)
            if inits:
                return name, _iso(inits[0]), ""
        return None, None, "%s has no NetCDF input with two times 12 h apart" % root

    def eval_input(self) -> tuple[str | None, str | None, str]:
        """The first file and initial time with an analysis 48 h later, or ``(None, None, reason)``."""
        source, init, reason = self.smoke_input()
        if init is None:
            return None, None, reason
        import data_utils  # noqa: PLC0415

        lead = datetime.timedelta(hours=EVAL_LEAD_HOURS)
        for name, times in self._input_times().items():
            have = set(times)
            for t in data_utils.initial_times(times):
                if t + lead in have:
                    return name, _iso(t), ""
        return None, None, "no input has an analysis %d h after an initial time" % EVAL_LEAD_HOURS

    def _first_time(self, source):
        """The earliest time in ``source``, which has no earlier input; files may hold times in any order."""
        times = self._input_times().get(source) or []
        return _iso(min(times)) if times else None

    # ----- helpers ------------------------------------------------------ #

    def _fetch_fields(self, url, body, timeout, names):
        """POST asking for the forecast inline; ``(status, payload, {name: array})``, fields None on failure."""
        status, payload = self._post(url, dict(body, return_data_base64=True), timeout)
        if status != 200 or not isinstance(payload, dict):
            return status, payload, None
        self._discard(payload)
        try:
            raw = base64.b64decode(payload.pop("data_base64", "") or "")
            return status, payload, self._decode_fields(raw, names)
        except Exception as exc:  # noqa: BLE001
            return status, "cannot read the inline forecast: %s" % exc, None

    @staticmethod
    def _decode_fields(raw, names):
        """Fields of a NetCDF forecast held in ``raw`` as (member, lead_time, lat, lon)."""
        import data_utils  # noqa: PLC0415
        import xarray as xr  # noqa: PLC0415

        with tempfile.NamedTemporaryFile(suffix=".nc") as fh:
            fh.write(raw)
            fh.flush()
            with xr.open_dataset(fh.name) as ds:
                return {n: data_utils.forecast_field(ds, n) for n in names}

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
    def _request(source, init_time, **overrides):
        body = {
            "input_netcdf_path": source,
            "init_time": init_time,
            "forecast_steps": 1,
            "num_samples": 1,
            "seed": SEED_A,
            "variables": list(LIGHT_VARIABLES),
            "levels": list(LIGHT_LEVELS),
        }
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
