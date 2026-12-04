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
INPUT_NAME = "corrdiff_input.nc"
TRUTH_NAME = "gfs_truth_surface.nc"
MANIFEST_NAME = "manifest.json"
GOLDEN_NAME = "golden_rmse.json"
GATED_VARS = ("t2m", "u10m", "v10m")
METRIC_UNITS = {
    "t2m_rmse": "t2m_rmse_k",
    "u10m_rmse": "u10m_rmse_m_s",
    "v10m_rmse": "v10m_rmse_m_s",
}
WORKLOAD_NUM_SAMPLES = 2
SMOKE_NUM_SAMPLES = 3
# CorrDiffTaiwan crops its 450x450 CWB output grid by one cell on every edge.
OUTPUT_NY = 448
OUTPUT_NX = 448
# The engine's checkpoints module loads these two networks from a mount, or
# extracts them from a mounted package archive, else fetches them from NGC.
CHECKPOINTS = ("diffusion.mdlus", "regression.mdlus")
PACKAGE_ARCHIVE = "corrdiff_inference_package.zip"


def spatial_plane(arr):
    """Collapse to ``(H, W)`` — last two axes, taking the last slice of extras."""
    import numpy as np  # noqa: PLC0415

    plane = np.asarray(arr, dtype="float64")
    while plane.ndim > 2:
        plane = plane[-1]
    return plane


def resample_to_shape(arr, shape):
    """Bilinear-resize a 2-D field to ``shape`` when the CWB crop differs from 448."""
    import numpy as np  # noqa: PLC0415

    plane = np.asarray(arr, dtype="float64")
    if plane.shape == tuple(shape):
        return plane
    from scipy.ndimage import zoom  # noqa: PLC0415

    factors = (shape[0] / plane.shape[0], shape[1] / plane.shape[1])
    return zoom(plane, factors, order=1)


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
            % (key, float(live), float(expected), tol, limit, "ok" if passed else "FAIL")
        )
    ratio = max(ratios) if ratios else None
    return ok, ratio, "; ".join(parts)


class CorrDiffHarness(weather_forecast_harness.WeatherForecastHarness):
    """Leaf harness for CorrDiff (CorrDiffTaiwan) — generative-downscaling `dx`
    sub-family (PyTorch diffusion super-resolution).

    Only the framework/model seams live here; the shared base owns the HTTP
    framing, the uniform /v1/inference envelope, the embedded-server lifecycle,
    /healthz polling, and validate/benchmark/evaluate orchestration.

    CorrDiff is diagnostic: it emits a single instantaneous map per ensemble
    member with no autoregressive roll-out, so ``forecast_steps`` is ignored.
    The tunable ensemble size is ``num_samples``, which widens the output
    ``sample`` axis; the smoke requests ``num_samples=3`` so the multi-member
    posterior path is exercised at build time. Output dims are
    ``(time, sample, y, x)``. The output variable set (mrr, t2m, u10m, v10m)
    differs from the 12-var coarse input set.
    """

    ENV_PREFIX = "CORRDIFF"
    DEFAULT_BENCH_REQUESTS = 3

    CHECKS = [
        CheckInfo(
            name="accelerator_visible",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.RUNTIME,
            description="torch.cuda.is_available() — the CorrDiff diffusion sampler runs on GPU.",
        ),
        CheckInfo(
            name="weights_resolvable",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description=(
                "Mounted weights dir holding diffusion.mdlus and regression.mdlus or"
                " corrdiff_inference_package.zip first, else the AIM_CACHE_PATH cache or"
                " an NGC download at runtime (no download in the check)."
            ),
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
            description="HTTP POST /v1/inference on synthetic coarse input (num_samples=3) returns the uniform weather envelope.",
        ),
        CheckInfo(
            name="forecast_sanity",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description=(
                "Forecast dims time=1, sample=3, y=448, x=448"
                " + CorrDiff output variables (mrr, t2m, u10m, v10m) present, all-finite."
            ),
        ),
        CheckInfo(
            name="sample_diagnostics",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="Smoke ensemble reports sample axis length 3 and distinct members.",
        ),
        CheckInfo(
            name="latency",
            result_type=CheckResultType.SCORE,
            scope=CheckScope.OFFLINE,
            description="p50/p95 wall-clock over N real /v1/inference requests (baked GFS coarse IC).",
        ),
        CheckInfo(
            name="t2m_rmse",
            result_type=CheckResultType.SCORE,
            scope=CheckScope.OFFLINE,
            description="2 m temperature RMSE (K) of ensemble mean vs baked GFS analysis on the output grid.",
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
            detail = "torch.cuda: " + (torch.cuda.get_device_name(0) if ok else "no GPU (CPU fallback)")
            return CheckResult("accelerator_visible", CheckResultType.PASS_FAIL, ok, ok, detail)
        except Exception as exc:  # noqa: BLE001
            return CheckResult("accelerator_visible", CheckResultType.PASS_FAIL, False, False, str(exc))

    # ----- uniform synthetic request ------------------------------------ #
    # Diagnostic downscaler: forecast_steps is ignored by the runner.
    # num_samples is the ensemble knob; request 3 so the smoke exercises a
    # genuine N>1 multi-member posterior draw, not the trivial default of 1.
    def smoke_request(self):
        return {"synthetic": True, "num_samples": SMOKE_NUM_SAMPLES}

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
                summary="corrdiff evaluation skipped (CPU profile)",
                checks=self._skipped_eval_checks("CPU profile — real GFS evaluate is GPU-only"),
            )
        if not self._fixtures_present():
            return HarnessResult(
                success=True,
                summary="corrdiff evaluation skipped (no baked fixtures)",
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
                summary="corrdiff evaluation: inference failed",
                checks=[fail, gate],
            )

        out_path = payload.get("output_path")
        if not out_path:
            detail = "evaluate response missing output_path: %s" % payload
            fail = CheckResult("t2m_rmse", CheckResultType.SCORE, False, None, detail)
            gate = CheckResult("eval_vs_golden", CheckResultType.COMPARISON, False, None, detail)
            return HarnessResult(
                success=False,
                summary="corrdiff evaluation: no forecast path",
                checks=[fail, gate],
            )

        import metrics  # noqa: PLC0415

        truth_path = str(self._benchmarks_dir() / TRUTH_NAME)
        pred = metrics.load_forecast(out_path, variables=list(GATED_VARS))
        truth = metrics.load_forecast(truth_path, variables=list(GATED_VARS))
        import numpy as np  # noqa: PLC0415

        candidate = {}
        reference = {}
        for var in GATED_VARS:
            cand = np.asarray(pred[var], dtype="float64")
            ref = spatial_plane(truth[var])
            if cand.ndim == 3:
                ref = resample_to_shape(ref, cand.shape[-2:])
                candidate[var] = cand
                reference[var] = ref
            else:
                plane = spatial_plane(cand)
                ref = resample_to_shape(ref, plane.shape)
                candidate[var] = plane
                reference[var] = ref
        scored = metrics.compare_forecasts(candidate, reference, variables=list(GATED_VARS))
        live = {"%s_rmse" % v: scored[v]["rmse"] for v in GATED_VARS}
        golden = self._load_golden()
        ok, ratio, detail = compare_to_golden(live, golden)
        t2m = live["t2m_rmse"]
        t2m_check = CheckResult(
            "t2m_rmse",
            CheckResultType.SCORE,
            True,
            round(t2m, 4),
            "t2m RMSE vs GFS analysis on output grid = %.4f K" % t2m,
        )
        gate = CheckResult(
            "eval_vs_golden",
            CheckResultType.COMPARISON,
            ok,
            None if ratio is None else round(ratio, 4),
            detail,
        )
        metrics_out = {METRIC_UNITS[k]: round(v, 4) for k, v in live.items()}
        for var in GATED_VARS:
            metrics_out["%s_crps" % var] = round(float(scored[var]["crps"]), 4)
        metrics_out["eval_vs_golden_ratio"] = None if ratio is None else round(ratio, 4)
        return HarnessResult(
            success=ok,
            summary="corrdiff evaluation: t2m RMSE=%.4f K (%s golden)" % (t2m, "within" if ok else "outside"),
            checks=[t2m_check, gate],
            metrics=metrics_out,
        )

    # ----- model-specific envelope expectations ------------------------- #
    def expected_dims(self):
        # Length-1 analysis `time` + ensemble `sample` axis + 2-D curvilinear
        # output grid dims (lat/lon are 2-D coords over (y, x), not dims). The
        # leading `time` mirrors earth2studio's written CorrDiff output.
        return ("time", "sample", "y", "x")

    def expected_dim_sizes(self):
        # Synthetic smoke: the length-1 analysis time, the requested ensemble
        # size, and the cropped CWB output grid.
        return {"time": 1, "sample": SMOKE_NUM_SAMPLES, "y": OUTPUT_NY, "x": OUTPUT_NX}

    def expected_variables(self):
        # CorrDiffTaiwan OUT_VARIABLES — mrr (max radar reflectivity) is
        # output-only; the input set is the 12 coarse ERA5-style vars.
        return ("mrr", "t2m", "u10m", "v10m")

    # ----- prereqs: device + weightless resolvability ------------------- #
    def prereq_checks(self, config):
        checks = super().prereq_checks(config)
        if CheckScope.OFFLINE in config.check_scopes:
            checks.append(self._check_weights_resolvable())
        return checks

    def _check_weights_resolvable(self):
        candidates = [
            self.setting("CORRDIFF_WEIGHTS_DIR"),
            os.path.join(self.setting("AIM_DATA_DIR", "/workspace/data"), "weights"),
            "/workspace/data/weights",
            "/workspace/weights",
        ]
        for cand in filter(None, candidates):
            if all(os.path.isfile(os.path.join(cand, name)) for name in CHECKPOINTS):
                source = os.path.join(cand, "{%s}" % ",".join(CHECKPOINTS))
            elif os.path.isfile(os.path.join(cand, PACKAGE_ARCHIVE)):
                source = os.path.join(cand, PACKAGE_ARCHIVE)
            else:
                continue
            return CheckResult("weights_resolvable", CheckResultType.PASS_FAIL, True, True, "weights source: " + source)
        return skipped(
            "weights_resolvable",
            "no mounted weights dir holds %s or %s; the checkpoints come from the AIM_CACHE_PATH cache"
            " or are fetched from NGC at runtime" % (" and ".join(CHECKPOINTS), PACKAGE_ARCHIVE),
        )

    def _benchmarks_dir(self):
        return Path(os.environ.get("CORRDIFF_BENCHMARKS_DIR", DEFAULT_BENCHMARKS_DIR))

    def _golden_path(self):
        override = os.environ.get("CORRDIFF_GOLDEN_RMSE", "")
        if override:
            return Path(override)
        return Path(__file__).resolve().parent / GOLDEN_NAME

    def _fixtures_present(self):
        root = self._benchmarks_dir()
        return all((root / name).is_file() for name in (INPUT_NAME, TRUTH_NAME))

    def _real_inference_request(self):
        root = self._benchmarks_dir()
        input_path = root / INPUT_NAME
        if not input_path.is_file():
            raise FileNotFoundError(
                "CorrDiff baked fixtures missing under %s (expected %s); "
                "rebuild Layer-1 without SKIP_EVAL_FIXTURES=1" % (root, INPUT_NAME)
            )
        init_time = "2026-09-22T00:00:00"
        manifest_path = root / MANIFEST_NAME
        if manifest_path.is_file():
            try:
                init_time = json.loads(manifest_path.read_text()).get("init_time", init_time)
            except json.JSONDecodeError:
                # Keep the default init_time when manifest JSON is malformed.
                print("warning: invalid manifest JSON at %s; using default init_time" % manifest_path)
        return {
            "synthetic": False,
            "num_samples": WORKLOAD_NUM_SAMPLES,
            "init_time": str(init_time),
            "return_data_base64": False,
            "input_netcdf_b64": base64.b64encode(input_path.read_bytes()).decode("ascii"),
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
            CheckResult("eval_vs_golden", CheckResultType.COMPARISON, True, None, detail, skipped=True),
        ]
