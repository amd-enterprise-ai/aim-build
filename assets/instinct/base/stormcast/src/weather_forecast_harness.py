# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# NOTE: deliberately NO `from __future__ import annotations` in this module.
# A weather leaf imports it module-style (``import weather_forecast_harness``)
# and subclasses ``weather_forecast_harness.WeatherForecastHarness``. aim-runtime
# discovers the harness by enumerating ``ModelHarness`` subclasses; postponed
# annotations have broken that discovery before. Keep annotations eagerly
# evaluated.

"""WeatherForecastHarness — shared ModelHarness base for global/atmospheric
weather-forecasting AIMs (BentoML, HTTP ``/v1/inference``).

The per-model leaf imports this module-style and subclasses it, declaring
``CHECKS`` + ``ENV_PREFIX`` and implementing the leaf seams (of which only the
accelerator check is framework-determined).

Why a base at all (the shared shape, proven to generalize across weather
backends — PyTorch, JAX, and ONNX-Runtime leaves all reuse it unchanged):

  * The harness **tests the running BentoML service over HTTP**. It does NOT
    re-run the model in its own process. Every check that matters runs against
    a live ``/v1/inference``.
  * ``aim-runtime validate`` discovers the harness and calls ``validate()``
    WITHOUT first standing up a server, so the Layer-1 smoke must bring the
    server up itself — hence the **embedded-server lifecycle**
    (``_ensure_server`` / ``_stop_server``). Under a real deployment the
    server is already serving and that is a no-op.
  * Readiness is BentoML's built-in ``GET /healthz``, NOT the ABC's
    ``/v1/models`` default — so ``health_check`` is overridden here. The
    mounted ``canonical_api`` app still serves ``GET /health`` as a forwarder
    for probes; the harness does not poll that forwarder.
  * The check set is a fixed ~5-step shape: an accelerator/device-visible
    prereq, ``service_health``, ``predict_smoke``, ``forecast_sanity``
    (offline), and a ``latency`` score.

What the leaf implements (a small set of seams). Of these
ONLY the accelerator check is framework-determined; everything else, including
the uniform ``/v1/inference`` JSON response envelope, is shared, so weather AIMs
look alike:

  * ``check_accelerator_visible`` — torch vs jax vs onnxruntime see the GPU
    very differently, so the device-visibility check is the one part that
    depends on the framework.
  * ``smoke_request`` — UNIFORM, not per-backend: the JSON body for ONE
    synthetic ``/v1/inference``, matching the shared service signature. The
    base POSTs it for the validate smoke check.
  * ``workload_request`` — JSON body for benchmark (and, on a leaf that
    overrides ``run_evaluate``, evaluate). Defaults to ``smoke_request``;
    a leaf that has baked real fixtures overrides this so timing is measured
    on the real path.
  * ``expected_dims`` / ``expected_dim_sizes`` / ``expected_variables`` — MODEL-specific
    (not framework): grid dimension names, optional smoke sizes, and variable
    names the model's forecast reports.

The base owns ``run_predict_smoke``, ``check_forecast_sanity`` (both over the
uniform JSON envelope), the benchmark timing loop, the
validate/benchmark/evaluate orchestration, the ``/healthz`` poll, the
embedded-server lifecycle, and OPT_SUMMARY attribution. A leaf may override
``workload_request`` and ``run_evaluate``; it must not reimplement
``validate`` / ``benchmark`` / ``evaluate``.

Profile / config sources mirror the ModelHarness convention: per-run values
(``benchmark_n_requests`` …) come from ``config`` (``--config`` overrides, then
the active profile), and the service URL from ``config.resolve_service_url()``.
Model settings the service also reads go through ``setting()``, which checks
the active profile's ``env_vars`` before the process environment.
"""

import atexit
import ipaddress
import json
import logging
import os
import statistics
import subprocess
import sys
import time
from typing import Any, ClassVar, List, Optional, Tuple
from urllib.error import HTTPError, URLError
from urllib.parse import urlparse
from urllib.request import Request, urlopen

from aim_runtime.harness import (
    CheckInfo,
    CheckResult,
    CheckResultType,
    CheckScope,
    HarnessResult,
    ModelHarness,
    skipped,
)

logger = logging.getLogger(__name__)

# Canonical surface. The harness polls READYZ_PATH (BentoML's built-in probe).
# HEALTH_PATH is the mounted canonical_api forwarder that probes may use; the
# harness does not poll it.
HEALTH_PATH = "/health"
READYZ_PATH = "/healthz"
PREDICT_PATH = "/v1/inference"
# Single source of truth for the weather service port. Under aim-runtime the
# resolved AIM_PORT (default 8000) is forwarded to the service as `--arg port=`
# and always wins; the engine's BentoArgs.port defaults to the same AIM_PORT, so
# a bare `bentoml serve` agrees with it. The harness takes its URL from
# HarnessConfig.resolve_service_url(); for a node where 8000 is also taken, pass
# --service-url or a `port` in --config. 8000 is still OFF 3000: under
# slurm-pyxis the container shares the host network namespace (no
# per-container port isolation), and GPU nodes commonly run Grafana on 3000 —
# a service left on 3000 gets a false-healthy 200 from Grafana, so
# _ensure_server skips launching BentoML and the inference route then 404s.
DEFAULT_PORT = int(os.environ.get("AIM_PORT", "8000"))
DEFAULT_BENCH_REQUESTS = 10
DEFAULT_HEALTH_POLL_S = 2.0


def latency_stats(latencies_ms: List[float]) -> dict:
    """p50/p95 + summary stats over a list of wall-clock millisecond samples.

    Shared so every weather AIM reports latency with byte-identical field
    names — a benchmarked p50 from one AIM is directly comparable to another's,
    so any downstream adapter is a passthrough rather than a remap layer.
    Empty input → ``{}``.
    """
    if not latencies_ms:
        return {}
    s = sorted(latencies_ms)
    n = len(s)
    p50 = s[n // 2]
    p95 = s[min(n - 1, int(n * 0.95))]
    total_s = sum(s) / 1000.0
    return {
        "mean_ms": round(statistics.fmean(s), 1),
        "p50_ms": round(p50, 1),
        "p95_ms": round(p95, 1),
        "min_ms": round(min(s), 1),
        "max_ms": round(max(s), 1),
        "throughput_req_per_sec": round((n / total_s), 4) if total_s > 0 else 0.0,
    }


class WeatherForecastHarness(ModelHarness):
    """HTTP harness base for weather-forecasting AIMs served via BentoML.

    A minimal leaf declares ``ENV_PREFIX`` + ``CHECKS``, implements the
    ``check_accelerator_visible`` seam, and returns its ``smoke_request`` body
    + ``expected_dims`` / ``expected_dim_sizes`` / ``expected_variables``.
    The HTTP framing, the uniform
    ``/v1/inference`` envelope handling (``run_predict_smoke`` /
    ``check_forecast_sanity``), embedded-server lifecycle, ``/healthz`` polling,
    validate/benchmark/evaluate orchestration, latency statistics, and
    OPT_SUMMARY attribution are inherited unchanged — so two weather AIMs differ
    only in their accelerator check, request body, and grid constants.
    """

    ENGINE: ClassVar[str] = "bentoml"

    # ``ENV_PREFIX`` namespaces the AIM's env vars (e.g. ``WX`` → ``WX_*``) and
    # labels the summaries. The leaf sets it; it matches the AIM's ``config.py``
    # ``ENV_PREFIX`` literal (which is read statically by ast, never imported).
    ENV_PREFIX: ClassVar[str] = ""

    # The leaf declares the per-model checks. Keep the ~5-check shape:
    # device-visible prereq, ``service_health``, ``predict_smoke``,
    # ``forecast_sanity`` (offline), ``latency`` (score). The names + scopes
    # are model-specific text; the orchestration below is not.
    CHECKS: ClassVar[List[CheckInfo]] = []

    DEFAULT_PORT: ClassVar[int] = DEFAULT_PORT
    DEFAULT_BENCH_REQUESTS: ClassVar[int] = DEFAULT_BENCH_REQUESTS

    def __init__(self) -> None:
        self._server_proc: Optional[subprocess.Popen] = None
        self._run_config: Any = None

    # ----- discovery / introspection ------------------------------------ #

    def list_checks(self):
        return list(self.CHECKS)

    # ----- model settings: profile env_vars, then the environment ------- #

    def setting(self, name, default=""):
        """Return ``name`` from the active profile's ``env_vars``, else the environment.

        aim-runtime applies the profile's ``env_vars`` over the container
        environment for the server it starts, but not for the harness process.
        Reading the profile first keeps the harness on the values that server
        runs with.
        """
        env_vars = self._profile_env_vars()
        if name in env_vars:
            return env_vars[name]
        return os.environ.get(name, default)

    def _profile_env_vars(self):
        profile = getattr(self._run_config, "profile", None) or {}
        return {str(key): str(value) for key, value in (profile.get("env_vars") or {}).items()}

    # ----- health: BentoML's built-in GET /healthz -------------------------- #

    def health_check(self, service_url, timeout_seconds=60):
        """Poll BentoML's built-in ``GET /healthz`` (200 once the checkpoint is loaded).

        The service constructor loads the weights before BentoML reports ready,
        so 200 means the checkpoint is loaded, not only that the process is bound.
        Overridden from the ABC default (``/v1/models``, which BentoML does not
        serve). Harnesses poll ``/healthz`` directly; the mounted
        ``canonical_api`` ``GET /health`` forwarder is for probes and is not
        the readiness path this method uses.
        """
        deadline = time.monotonic() + timeout_seconds
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            try:
                with urlopen(Request(service_url + READYZ_PATH), timeout=min(5, remaining)) as resp:
                    if resp.status == 200:
                        return True
            except (HTTPError, URLError, OSError) as exc:
                logger.debug("Health check retry for %s failed: %s", service_url, exc)
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                return False
            time.sleep(min(DEFAULT_HEALTH_POLL_S, remaining))

    # ----- validate ----------------------------------------------------- #

    def validate(self, config):
        """Test the running service: prereq → health → smoke → sanity.

        Runtime scope runs only the in-process prereqs and does not start a
        server. Offline scope brings the BentoML server up if it isn't already
        reachable (so ``aim-runtime validate`` is self-contained inside the
        image), then runs ``service_health`` (HTTP ``GET /healthz``),
        ``predict_smoke`` (one HTTP ``/v1/inference`` on synthetic input), and
        ``forecast_sanity`` on the returned forecast. Tears the server down
        only if this call started it.
        """
        self._run_config = config
        url = self._service_url(config)
        checks = list(self.prereq_checks(config))
        if any(not c.skipped and not c.success for c in checks):
            return HarnessResult(
                success=False,
                summary="Prerequisite checks failed",
                checks=checks,
            )

        if CheckScope.OFFLINE not in config.check_scopes:
            passed = sum(c.success for c in checks)
            return HarnessResult(
                success=all(c.success for c in checks),
                summary=self._slug() + " validation: %d/%d checks passed" % (passed, len(checks)),
                checks=checks,
            )

        started = self._ensure_server(url, startup_timeout=config.timeout_seconds)
        try:
            healthy = self.health_check(url, timeout_seconds=config.timeout_seconds)
            checks.append(
                CheckResult(
                    "service_health",
                    CheckResultType.PASS_FAIL,
                    healthy,
                    healthy,
                    "" if healthy else "Service unreachable at " + url + READYZ_PATH,
                )
            )
            if not healthy:
                return HarnessResult(success=False, summary="Health check failed", checks=checks)

            smoke_check, smoke_context = self.run_predict_smoke(url, timeout_seconds=config.timeout_seconds)
            checks.append(smoke_check)

            if smoke_check.success:
                checks.append(self.check_forecast_sanity(smoke_context))
                diagnostics = self.check_sample_diagnostics(smoke_context)
                if diagnostics is not None:
                    checks.append(diagnostics)
        finally:
            if started:
                self._stop_server()

        success = all(c.success for c in checks)
        passed = sum(c.success for c in checks)
        return HarnessResult(
            success=success,
            summary=self._slug() + " validation: %d/%d checks passed" % (passed, len(checks)),
            checks=checks,
        )

    # ----- benchmark ---------------------------------------------------- #

    def benchmark(self, config):
        """Wall-clock p50/p95 of ``/v1/inference`` over N workload requests.

        Times ``workload_request()`` (synthetic smoke by default; a leaf with
        baked fixtures overrides it). N comes from
        ``config['benchmark_n_requests']`` (default ``DEFAULT_BENCH_REQUESTS``).
        """
        self._run_config = config
        url = self._service_url(config)
        started = self._ensure_server(url, startup_timeout=config.timeout_seconds)
        try:
            if not self.health_check(url, timeout_seconds=config.timeout_seconds):
                return HarnessResult(success=False, summary="Cannot benchmark — service unreachable")

            try:
                body = self.workload_request()
            except Exception as exc:  # noqa: BLE001
                return HarnessResult(
                    success=False,
                    summary="Cannot benchmark — workload request unavailable: %s" % exc,
                )

            n = int(config.get("benchmark_n_requests", self.DEFAULT_BENCH_REQUESTS))
            latencies_ms: List[float] = []
            failures: List[str] = []
            for i in range(n):
                t0 = time.perf_counter()
                try:
                    self.post_predict(url, body, timeout_seconds=config.timeout_seconds)
                    latencies_ms.append((time.perf_counter() - t0) * 1000.0)
                except Exception as exc:  # noqa: BLE001
                    failures.append("req %d: %s" % (i, exc))
                    logger.warning("benchmark request %d/%d failed: %s", i + 1, n, exc)
        finally:
            if started:
                self._stop_server()

        if not latencies_ms:
            return HarnessResult(
                success=False,
                summary="All %d benchmark requests failed" % n,
                metrics={"failures": failures},
            )

        stats = latency_stats(latencies_ms)
        p50 = stats["p50_ms"]
        p95 = stats["p95_ms"]
        ok = len(failures) == 0 and n > 0
        check = CheckResult(
            "latency",
            CheckResultType.SCORE,
            ok,
            p50,
            "%d/%d ok; p50=%.1fms p95=%.1fms" % (len(latencies_ms), n, p50, p95),
        )
        return HarnessResult(
            success=ok,
            summary=self._slug() + " benchmark: p50=%.1fms over %d/%d requests" % (p50, len(latencies_ms), n),
            checks=[check],
            metrics=dict(
                stats,
                n_requests=n,
                succeeded=len(latencies_ms),
                failures=failures,
                optimizations=self._optimizations(),
            ),
        )

    # ----- evaluate ----------------------------------------------------- #

    def evaluation_preflight(self, config):
        """Return a result that needs no service, or None to start one.

        A CPU profile or missing baked fixtures can be decided from the config
        and the image contents. Returning that result here keeps ``evaluate``
        from requiring a healthy service first.
        """
        return None

    def evaluate(self, config):
        """Quality check against a live ``/v1/inference``.

        ``evaluation_preflight`` runs before the server starts. Scoring then
        lives in ``run_evaluate``.
        """
        self._run_config = config
        preflight = self.evaluation_preflight(config)
        if preflight is not None:
            return preflight
        url = self._service_url(config)
        started = self._ensure_server(url, startup_timeout=config.timeout_seconds)
        try:
            if not self.health_check(url, timeout_seconds=config.timeout_seconds):
                return HarnessResult(success=False, summary="Cannot evaluate — service unreachable")
            return self.run_evaluate(url, config)
        finally:
            if started:
                self._stop_server()

    def run_evaluate(self, url, config):
        """Default evaluate: forecast-sanity on one synthetic ``/v1/inference``.

        Override on the leaf when baked fixtures + numeric truth are available.
        """
        smoke_check, smoke_context = self.run_predict_smoke(url, timeout_seconds=config.timeout_seconds)
        if not smoke_check.success:
            return HarnessResult(success=False, summary="Evaluate predict failed", checks=[smoke_check])
        sanity = self.check_forecast_sanity(smoke_context)
        return HarnessResult(
            success=sanity.success,
            summary=self._slug() + " evaluation: output sanity only (synthetic input, no ground truth)",
            checks=[sanity],
        )

    # ----- prereq seam (overridable, has a sensible default) ------------ #

    def prereq_checks(self, config):
        """Offline/in-process prerequisite checks run before the server comes up.

        Default: the device-visibility check, or ``skipped`` when the active
        profile is CPU — a GPU probe must not fail ``aim-runtime validate`` for
        a profile that never claimed a GPU. Override on the leaf by *extending*
        ``super().prereq_checks(config)`` to add more (e.g. ``weights_resolvable``)
        or to gate extras on ``CheckScope.OFFLINE in config.check_scopes``.
        Do not replace this method with a list that always calls
        ``check_accelerator_visible()`` — that undoes the CPU skip.
        """
        metadata = (config.profile or {}).get("metadata") or {}
        if str(metadata.get("accelerator_type", "")).lower() == "cpu":
            return [
                skipped(
                    "accelerator_visible",
                    "CPU profile — GPU visibility is not required",
                )
            ]
        return [self.check_accelerator_visible()]

    # ----- framework seams (the leaf implements these) ------------------ #

    def check_accelerator_visible(self) -> CheckResult:
        """The one seam that depends on the framework: "is the accelerator
        visible to the model's framework inside this image?".

        A torch leaf checks ``torch.cuda.is_available()``; a jax leaf checks
        ``jax.devices()`` for a ROCm/GPU platform; an ONNX leaf checks the
        active ``onnxruntime`` execution providers. Name the check the same as
        the leaf's first ``CHECKS`` entry (``accelerator_visible`` /
        ``gpu_visible``).
        """
        raise NotImplementedError("%s must implement check_accelerator_visible()" % type(self).__name__)

    def smoke_request(self) -> dict:
        """Return the JSON body for ONE synthetic ``/v1/inference`` request.

        Only the field/knob names are model-specific (e.g. ``{"synthetic":
        True, "forecast_steps": 1}`` vs ``{"input": None, "rollout_steps":
        1}``). Used by the validate smoke check.
        """
        raise NotImplementedError("%s must implement smoke_request()" % type(self).__name__)

    def workload_request(self) -> dict:
        """JSON body timed by ``benchmark``. Defaults to the synthetic smoke.

        Override when baked real inputs exist so latency is measured on the
        production-shaped request.
        """
        return self.smoke_request()

    def expected_dims(self) -> Tuple[str, ...]:
        """Grid dimension names the forecast envelope must contain (e.g.
        ``("lat", "lon")`` or ``("sample", "time", "lat", "lon")``).

        ``check_forecast_sanity`` asserts these are present in the
        ``/v1/inference`` response ``dims``. Sizes are a separate seam
        (``expected_dim_sizes``); this tuple stays names only.
        """
        raise NotImplementedError("%s must implement expected_dims()" % type(self).__name__)

    def expected_dim_sizes(self) -> dict[str, int]:
        """Sizes the smoke envelope must report, keyed by dim name.

        Default ``{}`` leaves ``check_forecast_sanity`` name-only. A leaf
        overrides this to pin the grid and any axis its ``smoke_request`` fixes
        (a rollout horizon or an ensemble size).
        """
        return {}

    def expected_variables(self) -> Tuple[str, ...]:
        """Forecast variable names that must be present (optional override).

        Default ``()`` — the sanity check then asserts only the dims, a
        non-empty variable set, and finiteness. Override to pin specific
        variables (e.g. the surface field set).
        """
        return ()

    # ----- shared inference smoke + sanity (uniform — NOT overridden) --- #

    def run_predict_smoke(self, service_url: str, timeout_seconds: int = 1800) -> Tuple[CheckResult, Any]:
        """POST one synthetic ``/v1/inference`` and validate the uniform JSON envelope.

        The envelope carries ``output_path`` (or ``data_base64``), ``dims``,
        ``all_finite`` (plus ``variables`` / ``optimizations``). Returns
        ``(predict_smoke CheckResult, payload)``; the payload is the sanity
        context. ``timeout_seconds`` bounds the POST (the CLI ``--timeout``).
        """
        try:
            raw = self.post_predict(service_url, self.smoke_request(), timeout_seconds=timeout_seconds)
            payload = json.loads(raw.decode())
        except Exception as exc:  # noqa: BLE001
            return CheckResult("predict_smoke", CheckResultType.PASS_FAIL, False, False, str(exc)), {}
        has_output = bool(payload.get("output_path") or payload.get("data_base64"))
        ok = has_output and bool(payload.get("all_finite")) and bool(payload.get("dims"))
        detail = "output=%s dims=%s all_finite=%s" % (
            payload.get("output_path") or ("data_base64" if payload.get("data_base64") else None),
            payload.get("dims"),
            payload.get("all_finite"),
        )
        return CheckResult("predict_smoke", CheckResultType.PASS_FAIL, ok, ok, detail), payload

    def check_forecast_sanity(self, smoke_context: Any) -> CheckResult:
        """Assert the forecast envelope has the expected dims/variables + is finite.

        Uniform across backends: reads ``dims`` / ``variables`` / ``all_finite``
        from the JSON envelope and checks them against ``expected_dims`` /
        ``expected_variables``. When ``expected_dim_sizes`` is non-empty and
        ``dims`` is a name-to-size mapping, those sizes are checked too.
        """
        payload = smoke_context or {}
        dims = payload.get("dims", {})
        present = set(dims.keys()) if isinstance(dims, dict) else set(dims or [])
        missing = [d for d in self.expected_dims() if d not in present]
        expected_sizes = self.expected_dim_sizes() or {}
        if not expected_sizes:
            wrong_sizes: list[str] = []
        elif isinstance(dims, dict):
            wrong_sizes = [
                "%s=%s" % (name, dims.get(name))
                for name, size in expected_sizes.items()
                if name in dims and dims[name] != size
            ]
        else:
            wrong_sizes = ["dims-not-a-size-mapping"]
        variables = list(payload.get("variables", []) or [])
        missing_vars = [v for v in self.expected_variables() if v not in variables]
        ok = (
            not missing
            and not missing_vars
            and not wrong_sizes
            and len(variables) > 0
            and bool(payload.get("all_finite"))
        )
        detail = "dims=%s n_vars=%d missing_dims=%s missing_vars=%s wrong_sizes=%s all_finite=%s" % (
            sorted(present),
            len(variables),
            missing,
            missing_vars,
            wrong_sizes,
            payload.get("all_finite"),
        )
        return CheckResult("forecast_sanity", CheckResultType.PASS_FAIL, ok, ok, detail)

    def check_sample_diagnostics(self, smoke_context):
        """Optional ensemble check. The default leaf has nothing to add.

        A model that writes a ``sample`` axis overrides this and returns a
        ``CheckResult``. ``None`` leaves validate's check list unchanged.
        """
        del smoke_context
        return None

    @staticmethod
    def _optimizations() -> dict:
        """Active knob config for benchmark attribution — uniform across AIMs.

        Reads ``config.OPT_SUMMARY`` (every weather AIM ships one; ``{}`` if the
        model is knobless), so a benchmarked number is always attributable to
        its knob configuration. Defensive: ``{}`` if config is unavailable.
        """
        try:
            import config  # noqa: PLC0415

            opt = getattr(config, "OPT_SUMMARY", {})
            return dict(opt) if isinstance(opt, dict) else {}
        except Exception:  # noqa: BLE001
            return {}

    # ----- HTTP helper (shared) ----------------------------------------- #

    @staticmethod
    def post_predict(service_url: str, body: dict, timeout_seconds: int = 1800) -> bytes:
        """POST a JSON body to ``/v1/inference`` and return the raw response bytes.

        A thin, framework-neutral transport; the caller decodes ``raw`` as the
        JSON envelope (or a NetCDF body) without re-implementing the plumbing.
        """
        data = json.dumps(body).encode()
        req = Request(service_url + PREDICT_PATH, data=data, headers={"Content-Type": "application/json"})
        with urlopen(req, timeout=timeout_seconds) as resp:
            return resp.read()

    # ----- embedded server lifecycle (shared) --------------------------- #

    def _is_loopback(self, url):
        host = (urlparse(url).hostname or "").lower()
        if host == "localhost":
            return True
        try:
            return ipaddress.ip_address(host).is_loopback
        except ValueError:
            return False

    def _ensure_server(self, url, startup_timeout=300):
        """Start a BentoML server if a loopback ``url`` isn't already healthy.

        Returns True iff this call started it (so the caller tears it down).
        ``aim-runtime validate`` discovers the harness and calls ``validate()``
        WITHOUT starting a service, so the Layer-1 smoke must bring it up
        itself; under a real deployment the server is already serving and this
        is a no-op. A remote URL that fails the probe is left alone: the
        caller's health check reports it unreachable, and this process does
        not bind that port or load a model. The server gets the active
        profile's ``env_vars`` over the process environment, as it would
        under aim-runtime.
        """
        if self.health_check(url, timeout_seconds=3):
            return False
        if not self._is_loopback(url):
            return False
        port = self._listen_port(url)
        workdir = os.environ.get("AIM_MODEL_DIR", "/workspace/model")
        cmd = [sys.executable, "-m", "bentoml", "serve", "--working-dir", workdir, "--arg", "port=%d" % port]
        env = os.environ.copy()
        env.update(self._profile_env_vars())
        logger.info("Starting embedded BentoML server: %s", " ".join(cmd))
        self._server_proc = subprocess.Popen(cmd, env=env)
        atexit.register(self._stop_server)
        if not self.health_check(url, timeout_seconds=startup_timeout):
            self._stop_server()
            raise RuntimeError("Embedded BentoML server did not become healthy at " + url)
        return True

    def _stop_server(self):
        proc = self._server_proc
        if proc is None:
            return
        self._server_proc = None
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()

    # ----- internal helpers (shared) ------------------------------------ #

    def _listen_port(self, url):
        parsed = urlparse(url)
        if parsed.port:
            return int(parsed.port)
        if parsed.scheme == "https":
            return 443
        if parsed.scheme == "http":
            return 80
        return self.DEFAULT_PORT

    def _service_url(self, config):
        return config.resolve_service_url()

    def _slug(self):
        """Short label for summary strings; defaults to the leaf class name."""
        prefix = (self.ENV_PREFIX or type(self).__name__).strip()
        return prefix.lower() or type(self).__name__
