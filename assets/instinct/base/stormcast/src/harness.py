# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# NOTE: deliberately NO `from __future__ import annotations` (postponed
# annotations have broken aim-runtime's subclass enumeration). Base imported
# module-style so discovery picks this leaf, not the base.

import base64
import json
import os
from pathlib import Path

import weather_forecast_harness

from aim_runtime.harness import (
    CheckInfo,
    CheckResult,
    CheckResultType,
    CheckScope,
    HarnessResult,
    skipped,
)

DEFAULT_BENCHMARKS_DIR = "/workspace/model/benchmarks"
HRRR_STATE_NAME = "hrrr_state.nc"
GFS_COND_NAME = "gfs_conditioning.nc"
TRUTH_NAME = "hrrr_truth_tplus1.nc"
MANIFEST_NAME = "manifest.json"
GOLDEN_NAME = "golden_rmse.json"
GATED_VARS = ("t2m", "u10m", "v10m", "msl")
SMOKE_NUM_SAMPLES = 2
METRIC_UNITS = {
    "t2m_rmse": "t2m_rmse_k",
    "u10m_rmse": "u10m_rmse_m_s",
    "v10m_rmse": "v10m_rmse_m_s",
    "msl_rmse": "msl_rmse_pa",
}


def last_lead_plane(arr):
    """Return the 2-D field at the last lead time."""
    import numpy as np  # noqa: PLC0415

    plane = np.asarray(arr, dtype="float64")
    while plane.ndim > 2:
        plane = plane[-1]
    return plane


def compare_to_golden(live_rmses, golden):
    """Gate live RMSEs against golden values + absolute tolerances.

    Returns ``(ok, ratio_or_none, detail)``. ``ratio`` is max(live/golden)
    over gated fields with a positive golden value.
    """
    metrics = golden.get("metrics") or {}
    tols = golden.get("abs_tolerance") or {}
    parts = []
    ok = True
    ratios = []
    for var in GATED_VARS:
        key = "%s_rmse" % var
        live = live_rmses.get(key)
        expected = metrics.get(key)
        tol = float(tols.get(key, 0.0))
        if live is None or expected is None:
            ok = False
            parts.append("%s: missing live=%s golden=%s" % (key, live, expected))
            continue
        limit = float(expected) + tol
        passed = float(live) <= limit
        ok = ok and passed
        if float(expected) > 0:
            ratios.append(float(live) / float(expected))
        parts.append(
            "%s live=%.4f golden=%.4f tol=%.4f limit=%.4f %s"
            % (
                key,
                float(live),
                float(expected),
                tol,
                limit,
                "ok" if passed else "FAIL",
            )
        )
    ratio = max(ratios) if ratios else None
    return ok, ratio, "; ".join(parts)


class StormCastHarness(weather_forecast_harness.WeatherForecastHarness):
    """Leaf harness for StormCast — regional convection-allowing sub-family (PyTorch).

    Only the framework/model seams live here; the shared base owns the HTTP
    framing, the uniform /v1/inference envelope, the embedded-server lifecycle,
    /healthz polling, and validate/benchmark/evaluate orchestration. The
    sub-family shows up only as the curvilinear (hrrr_y, hrrr_x) output dims and
    the HRRR variable set — nothing the base branches on.
    """

    ENV_PREFIX = "STORMCAST"
    DEFAULT_BENCH_REQUESTS = 3

    CHECKS = [
        CheckInfo(
            name="accelerator_visible",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.RUNTIME,
            description="torch.cuda.is_available() — the StormCast diffusion step runs on GPU.",
        ),
        CheckInfo(
            name="weights_resolvable",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="Mounted weights dir first, else HF nvidia/stormcast-v1-era5-hrrr runtime download (no download in the check).",
        ),
        CheckInfo(
            name="service_health",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="HTTP GET /healthz returns 200 after the checkpoint is loaded.",
        ),
        CheckInfo(
            name="predict_smoke",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="HTTP POST /v1/inference on synthetic input returns the uniform weather envelope.",
        ),
        CheckInfo(
            name="forecast_sanity",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description=(
                "Forecast dims time=1, lead_time=2, sample=2, hrrr_y=512, hrrr_x=640"
                " + StormCast surface/refc variables present, all-finite."
            ),
        ),
        CheckInfo(
            name="sample_diagnostics",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="Smoke ensemble reports sample axis length 2 and distinct members.",
        ),
        CheckInfo(
            name="latency",
            result_type=CheckResultType.SCORE,
            scope=CheckScope.OFFLINE,
            description="p50/p95 wall-clock over N real /v1/inference requests (baked HRRR+GFS IC).",
        ),
        CheckInfo(
            name="t2m_rmse",
            result_type=CheckResultType.SCORE,
            scope=CheckScope.OFFLINE,
            description="2 m temperature RMSE (K) of lead +1h vs baked HRRR analysis.",
        ),
        CheckInfo(
            name="eval_vs_golden",
            result_type=CheckResultType.COMPARISON,
            scope=CheckScope.OFFLINE,
            description="Surface RMSE vs golden JSON + absolute tolerances (regression gate).",
        ),
    ]

    # ----- framework seam: torch device visibility ---------------------- #
    def check_accelerator_visible(self):
        try:
            import torch  # noqa: PLC0415

            ok = bool(torch.cuda.is_available())
            detail = "torch.cuda: " + (torch.cuda.get_device_name(0) if ok else "no GPU")
            return CheckResult("accelerator_visible", CheckResultType.PASS_FAIL, ok, ok, detail)
        except Exception as exc:  # noqa: BLE001
            return CheckResult("accelerator_visible", CheckResultType.PASS_FAIL, False, False, str(exc))

    # ----- uniform synthetic one-step request --------------------------- #
    # Regional sub-family is autoregressive, so forecast_steps applies. The
    # coarse conditioning is synthetic on the smoke path (runner builds it), so
    # conditioning_netcdf_b64 stays empty here.
    def smoke_request(self):
        return {
            "synthetic": True,
            "forecast_steps": 1,
            "num_samples": SMOKE_NUM_SAMPLES,
        }

    def check_sample_diagnostics(self, smoke_context):
        payload = smoke_context or {}
        diag = payload.get("sample_diagnostics") or {}
        expected = self.expected_dim_sizes().get("sample")
        axis = diag.get("axis_len")
        distinct = bool(diag.get("members_distinct"))
        ok = axis == expected and distinct
        detail = "axis_len=%s expected=%s members_distinct=%s max_abs_pairwise_diff=%s" % (
            axis,
            expected,
            diag.get("members_distinct"),
            diag.get("max_abs_pairwise_diff"),
        )
        return CheckResult("sample_diagnostics", CheckResultType.PASS_FAIL, ok, ok, detail)

    def workload_request(self):
        return self._real_inference_request()

    def evaluation_preflight(self, config):
        if self._is_cpu_profile(config):
            return HarnessResult(
                success=True,
                summary="stormcast evaluation skipped (CPU profile)",
                checks=self._skipped_eval_checks("CPU profile — real HRRR evaluate is GPU-only"),
            )
        if not self._fixtures_present():
            return HarnessResult(
                success=True,
                summary="stormcast evaluation skipped (no baked fixtures)",
                checks=self._skipped_eval_checks("baked fixtures missing; image built with SKIP_EVAL_FIXTURES"),
            )
        return None

    def run_evaluate(self, url, config):
        preflight = self.evaluation_preflight(config)
        if preflight is not None:
            return preflight

        try:
            body = self._real_inference_request()
            raw = self.post_predict(url, body, timeout_seconds=config.timeout_seconds)
            payload = json.loads(raw.decode())
        except Exception as exc:  # noqa: BLE001
            fail = CheckResult("t2m_rmse", CheckResultType.SCORE, False, None, str(exc))
            gate = CheckResult("eval_vs_golden", CheckResultType.COMPARISON, False, None, str(exc))
            return HarnessResult(
                success=False,
                summary="stormcast evaluation: inference failed",
                checks=[fail, gate],
            )

        out_path = payload.get("output_path")
        if not out_path:
            detail = "evaluate response missing output_path: %s" % payload
            fail = CheckResult("t2m_rmse", CheckResultType.SCORE, False, None, detail)
            gate = CheckResult("eval_vs_golden", CheckResultType.COMPARISON, False, None, detail)
            return HarnessResult(
                success=False,
                summary="stormcast evaluation: no forecast path",
                checks=[fail, gate],
            )

        import metrics  # noqa: PLC0415

        truth_path = str(self._benchmarks_dir() / TRUTH_NAME)
        pred = metrics.load_forecast(out_path, variables=list(GATED_VARS))
        truth = metrics.load_forecast(truth_path, variables=list(GATED_VARS))
        candidate = {v: last_lead_plane(pred[v]) for v in GATED_VARS}
        reference = {v: last_lead_plane(truth[v]) for v in GATED_VARS}
        scored = metrics.compare_forecasts(candidate, reference, variables=list(GATED_VARS))
        live = {"%s_rmse" % v: scored[v]["rmse_final"] for v in GATED_VARS}
        golden = self._load_golden()
        ok, ratio, detail = compare_to_golden(live, golden)
        t2m = live["t2m_rmse"]
        t2m_check = CheckResult(
            "t2m_rmse",
            CheckResultType.SCORE,
            True,
            round(t2m, 4),
            "t2m RMSE vs HRRR t+1h analysis = %.4f K" % t2m,
        )
        gate = CheckResult(
            "eval_vs_golden",
            CheckResultType.COMPARISON,
            ok,
            None if ratio is None else round(ratio, 4),
            detail,
        )
        metrics_out = {METRIC_UNITS[k]: round(v, 4) for k, v in live.items()}
        metrics_out["eval_vs_golden_ratio"] = None if ratio is None else round(ratio, 4)
        return HarnessResult(
            success=ok,
            summary="stormcast evaluation: t2m RMSE=%.4f K (%s golden)" % (t2m, "within" if ok else "outside"),
            checks=[t2m_check, gate],
            metrics=metrics_out,
        )

    # ----- model-specific envelope expectations ------------------------- #
    def expected_dims(self):
        # Curvilinear HRRR sub-grid + the earth2studio forecast axes: `time` is
        # the analysis (init) time (length-1 dim) and `lead_time` is the forecast
        # horizon in hours ([0h..Nh], 0h = the initial condition), over the
        # projected 2-D grid dims. (lat/lon are 2-D coords over hrrr_y/hrrr_x,
        # not dims themselves.)
        return ("time", "lead_time", "sample", "hrrr_y", "hrrr_x")

    def expected_dim_sizes(self):
        # One-step smoke: time is the length-1 analysis axis, lead_time is
        # [0h, 1h], sample is the smoke ensemble, and the grid is 512 x 640.
        return {
            "time": 1,
            "lead_time": 2,
            "sample": SMOKE_NUM_SAMPLES,
            "hrrr_y": 512,
            "hrrr_x": 640,
        }

    def expected_variables(self):
        # A representative subset of the 99-channel state that must be present:
        # the surface fields + the radar-reflectivity channel.
        return ("u10m", "v10m", "t2m", "msl", "refc")

    # ----- prereqs: device + weightless resolvability ------------------- #
    def prereq_checks(self, config):
        checks = super().prereq_checks(config)
        if CheckScope.OFFLINE in config.check_scopes:
            checks.append(self._check_weights_resolvable())
        return checks

    def _check_weights_resolvable(self):
        candidates = [
            self.setting("STORMCAST_WEIGHTS_DIR"),
            os.path.join(self.setting("AIM_DATA_DIR", "/workspace/data"), "weights"),
            "/workspace/data/weights",
            "/workspace/weights",
        ]
        mounted = next((c for c in candidates if c and os.path.isdir(c)), "")
        if mounted:
            return CheckResult(
                "weights_resolvable",
                CheckResultType.PASS_FAIL,
                True,
                True,
                "weights source: " + mounted,
            )
        return skipped(
            "weights_resolvable",
            "no mounted weights dir; HuggingFace nvidia/stormcast-v1-era5-hrrr "
            "will be downloaded at runtime if absent",
        )

    def _benchmarks_dir(self):
        return Path(os.environ.get("STORMCAST_BENCHMARKS_DIR", DEFAULT_BENCHMARKS_DIR))

    def _golden_path(self):
        override = os.environ.get("STORMCAST_GOLDEN_RMSE", "")
        if override:
            return Path(override)
        return Path(__file__).resolve().parent / GOLDEN_NAME

    def _fixtures_present(self):
        root = self._benchmarks_dir()
        return all((root / name).is_file() for name in (HRRR_STATE_NAME, GFS_COND_NAME, TRUTH_NAME))

    def _real_inference_request(self):
        root = self._benchmarks_dir()
        state_path = root / HRRR_STATE_NAME
        cond_path = root / GFS_COND_NAME
        if not state_path.is_file() or not cond_path.is_file():
            raise FileNotFoundError(
                "StormCast baked fixtures missing under %s (expected %s and %s); "
                "rebuild Layer-1 without SKIP_EVAL_FIXTURES=1" % (root, HRRR_STATE_NAME, GFS_COND_NAME)
            )
        init_time = "2026-09-20T12:00:00"
        manifest_path = root / MANIFEST_NAME
        if manifest_path.is_file():
            try:
                init_time = json.loads(manifest_path.read_text()).get("init_time", init_time)
            except json.JSONDecodeError:
                # Keep the default init_time when manifest JSON is malformed.
                print("warning: invalid manifest JSON at %s; using default init_time" % manifest_path)
        return {
            "synthetic": False,
            "forecast_steps": 1,
            "num_samples": 1,
            "init_time": str(init_time),
            "return_data_base64": False,
            "input_netcdf_b64": base64.b64encode(state_path.read_bytes()).decode("ascii"),
            "conditioning_netcdf_b64": base64.b64encode(cond_path.read_bytes()).decode("ascii"),
        }

    def _load_golden(self):
        path = self._golden_path()
        return json.loads(path.read_text())

    @staticmethod
    def _is_cpu_profile(config):
        metadata = (config.profile or {}).get("metadata") or {}
        return str(metadata.get("accelerator_type", "")).lower() == "cpu"

    @staticmethod
    def _skipped_eval_checks(detail):
        return [
            CheckResult("t2m_rmse", CheckResultType.SCORE, True, None, detail, skipped=True),
            CheckResult(
                "eval_vs_golden",
                CheckResultType.COMPARISON,
                True,
                None,
                detail,
                skipped=True,
            ),
        ]
