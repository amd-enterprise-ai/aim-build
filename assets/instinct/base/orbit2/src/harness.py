# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# NOTE: deliberately NO `from __future__ import annotations`. Module-style base
# imports keep aim-runtime subclass discovery focused on this leaf harness.

import base64
import json
import os
from pathlib import Path

import orbit2_reference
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
INPUT_NAME = "era5_input.nc"
REFERENCE_NAME = "orbit2_reference.json"
GOLDEN_NAME = "golden_rmse.json"
GATED_VARS = ("total_precipitation_24hr",)
HEADLINE_RMSE = "tp24_rmse"
# Mirrors the engine's ORBIT2_INPUT_RES_DEG default and its fixed superres_mag.
DEFAULT_INPUT_RES_DEG = "0.25"
SUPERRES_MAG = 4
# The engine loads only the checkpoint named by ORBIT2_CHECKPOINT.
CHECKPOINT_FILES = {
    "9.5m": "global_9.5m_precipitation.ckpt",
    "126m": "global_126m_precipitation.ckpt",
}
CHECKPOINT_BASENAMES = tuple(CHECKPOINT_FILES.values())
WEIGHT_COMPANIONS = (
    "normalize_mean.npz",
    "normalize_std.npz",
    "land_sea_mask_0.25deg.npy",
    "orography_0.25deg.npy",
    "lattitude_0.25deg.npy",
    "landcover_0.25deg.npy",
)


def compare_to_golden(live_rmses, golden):
    """Gate live RMSEs against golden values + absolute tolerances.

    Returns ``(ok, ratio_or_none, detail)``. ``ratio`` is max(live/golden)
    over gated fields with a positive golden value. A zero baseline has no
    such ratio, so the value is live divided by the tolerance limit instead.
    """
    metrics = golden.get("metrics") or {}
    tols = golden.get("abs_tolerance") or {}
    parts = []
    ok = True
    ratios = []
    key = HEADLINE_RMSE
    live = live_rmses.get(key)
    expected = metrics.get(key)
    tol = float(tols.get(key, 0.0))
    if live is None or expected is None:
        ok = False
        parts.append("%s: missing live=%s golden=%s" % (key, live, expected))
    else:
        limit = float(expected) + tol
        passed = float(live) <= limit
        ok = ok and passed
        if float(expected) > 0:
            ratios.append(float(live) / float(expected))
        elif limit > 0:
            ratios.append(float(live) / limit)
        parts.append(
            "%s live=%.4f golden=%.4f tol=%.4f limit=%.4f %s"
            % (key, float(live), float(expected), tol, limit, "ok" if passed else "FAIL")
        )
    ratio = max(ratios) if ratios else None
    return ok, ratio, "; ".join(parts)


class Orbit2Harness(weather_forecast_harness.WeatherForecastHarness):
    """Leaf harness for ORBIT-2 (ORNL Res_Slim_ViT) — a DETERMINISTIC global
    downscaler.

    Only the framework/model seams live here; the shared base owns the HTTP
    framing, the uniform /v1/inference envelope, the embedded-server lifecycle,
    /healthz polling, and validate/benchmark/evaluate orchestration.

    Sub-family specifics. ORBIT-2 sits in the weather pack's downscaling
    sub-family but is NOT the generative/diffusion kind:

    * **Diagnostic** — one coarse snapshot in, one instantaneous fine map out.
      There is no time integration anywhere in the model, so ``forecast_steps``
      is meaningless and this AIM does not accept it. ``expected_dims`` therefore
      carries no ``lead_time`` axis.
    * **Deterministic** — no sampler, no noise input, no ensemble. There is no
      ``num_samples`` and no ``sample`` axis; a length-1 ensemble dimension would
      be fabricated, so none is emitted.
    * **Regular grid, both sides** — input and output are regular 1-D lat/lon.
      ORBIT-2's grid is pole-exclusive and ASCENDING in latitude
      (``lat[k] = -90 + res*k``, ``nlat = 180/res``), verified against upstream's
      own shipped static fields at 0.25 deg (720 x 1440, -90.0 .. +89.75). That
      is the opposite of the usual ERA5 north-to-south convention, so
      ``model_runner`` owns one documented adapter and both the synthetic and the
      real payload path go through it.
    * **Fixed 4x magnification** — ``superres_mag=4``, so the output grid is
      always 4x the input grid in each dimension. The default input is 0.25 deg
      (720 x 1440), giving a 0.0625 deg output (2880 x 5760); the CPU profile
      sets ``ORBIT2_INPUT_RES_DEG=1.0`` (180 x 360 in, 720 x 1440 out). A real
      payload's own grid always wins, so ``expected_dims`` lists the dimension
      names and ``expected_dim_sizes`` derives the synthetic smoke sizes from
      ``ORBIT2_INPUT_RES_DEG``, the same setting the service reads.
    """

    ENV_PREFIX = "ORBIT2"
    DEFAULT_BENCH_REQUESTS = 3

    CHECKS = [
        CheckInfo(
            name="accelerator_visible",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.RUNTIME,
            description="torch.cuda.is_available() and the base image's +rocm torch/torchvision are still in place.",
        ),
        CheckInfo(
            name="weights_resolvable",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description="Mounted weights dir first, else HuggingFace jychoi-hpc/ORBIT-2 runtime download (no download in the check).",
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
            description="HTTP POST /v1/inference on a synthetic coarse global sample returns the uniform weather envelope.",
        ),
        CheckInfo(
            name="forecast_sanity",
            result_type=CheckResultType.PASS_FAIL,
            scope=CheckScope.OFFLINE,
            description=(
                "Output dims (lat, lon) at 4x the ORBIT2_INPUT_RES_DEG grid (2880 x 5760 at 0.25 deg)"
                " with the ORBIT-2 output variable, all-finite."
            ),
        ),
        CheckInfo(
            name="latency",
            result_type=CheckResultType.SCORE,
            scope=CheckScope.OFFLINE,
            description="p50/p95 wall-clock over N real /v1/inference requests (baked WB2 ERA5 IC).",
        ),
        CheckInfo(
            name="tp24_rmse",
            result_type=CheckResultType.SCORE,
            scope=CheckScope.OFFLINE,
            description=(
                "24h total precipitation RMSE (mm/day) vs the committed ORBIT-2 reference:"
                " the larger of the 2-degree block-mean and tile-seam crop RMSEs."
            ),
        ),
        CheckInfo(
            name="eval_vs_golden",
            result_type=CheckResultType.COMPARISON,
            scope=CheckScope.OFFLINE,
            description="tp24 RMSE vs golden JSON + absolute tolerance (regression gate).",
        ),
    ]

    # ----- framework seam: torch device visibility ---------------------- #
    def check_accelerator_visible(self):
        try:
            import torch  # noqa: PLC0415

            ok = bool(torch.cuda.is_available())
            detail = "torch.cuda: " + (torch.cuda.get_device_name(0) if ok else "no GPU (CPU fallback)")
            # A PyPI wheel that quietly replaced the base ROCm torch is the
            # failure mode this guards: torch.cuda would then be False for a
            # reason that has nothing to do with the node.
            if "+rocm" not in torch.__version__:
                ok = False
                detail += "; base ROCm torch was clobbered: " + torch.__version__
            return CheckResult("accelerator_visible", CheckResultType.PASS_FAIL, ok, ok, detail)
        except Exception as exc:  # noqa: BLE001
            return CheckResult("accelerator_visible", CheckResultType.PASS_FAIL, False, False, str(exc))

    # ----- uniform synthetic request ------------------------------------ #
    # Deterministic diagnostic downscaler: no forecast_steps (no roll-out) and no
    # num_samples (no ensemble). `synthetic` is the only field the build smoke
    # needs; the served grid comes from ORBIT2_INPUT_RES_DEG.
    def smoke_request(self):
        return {"synthetic": True}

    def workload_request(self):
        return self._real_inference_request()

    def evaluation_preflight(self, config):
        if self._is_cpu_profile(config):
            return HarnessResult(
                success=True,
                summary="orbit2 evaluation skipped (CPU profile)",
                checks=self._skipped_eval_checks("CPU profile — real ERA5 evaluate is GPU-only"),
            )
        checkpoint, _ = self._selected_checkpoint()
        captured = self._reference_checkpoint()
        if captured and checkpoint != captured:
            return HarnessResult(
                success=True,
                summary="orbit2 evaluation skipped (the reference is for the %s checkpoint)" % captured,
                checks=self._skipped_eval_checks(
                    "ORBIT2_CHECKPOINT=%s, but the committed reference was captured with the %s checkpoint"
                    % (checkpoint, captured)
                ),
            )
        missing = self._missing_eval_fixtures()
        if missing:
            detail = "evaluate requires %s" % ", ".join(missing)
            fail = CheckResult("tp24_rmse", CheckResultType.SCORE, False, None, detail)
            gate = CheckResult("eval_vs_golden", CheckResultType.COMPARISON, False, None, detail)
            return HarnessResult(
                success=False,
                summary="orbit2 evaluation: baked fixtures missing",
                checks=[fail, gate],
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
            fail = CheckResult("tp24_rmse", CheckResultType.SCORE, False, None, str(exc))
            gate = CheckResult("eval_vs_golden", CheckResultType.COMPARISON, False, None, str(exc))
            return HarnessResult(
                success=False,
                summary="orbit2 evaluation: inference failed",
                checks=[fail, gate],
            )

        out_path = payload.get("output_path")
        if not out_path:
            detail = "evaluate response missing output_path: %s" % payload
            fail = CheckResult("tp24_rmse", CheckResultType.SCORE, False, None, detail)
            gate = CheckResult("eval_vs_golden", CheckResultType.COMPARISON, False, None, detail)
            return HarnessResult(
                success=False,
                summary="orbit2 evaluation: no forecast path",
                checks=[fail, gate],
            )

        try:
            import metrics  # noqa: PLC0415

            pred, _kind = metrics.load_forecast(out_path, variables=list(GATED_VARS))
            parts = orbit2_reference.score(pred[GATED_VARS[0]], self._load_reference())
            live = {HEADLINE_RMSE: max(parts.values())}
            golden = self._load_golden()
        except Exception as exc:  # noqa: BLE001
            fail = CheckResult("tp24_rmse", CheckResultType.SCORE, False, None, str(exc))
            gate = CheckResult("eval_vs_golden", CheckResultType.COMPARISON, False, None, str(exc))
            return HarnessResult(
                success=False,
                summary="orbit2 evaluation: scoring failed",
                checks=[fail, gate],
            )
        ok, ratio, detail = compare_to_golden(live, golden)
        tp24 = live[HEADLINE_RMSE]
        tp24_check = CheckResult(
            "tp24_rmse",
            CheckResultType.SCORE,
            True,
            round(tp24, 4),
            "total_precipitation_24hr RMSE vs the committed ORBIT-2 reference = %.4f mm/day "
            "(2-degree block means %.4f, tile-seam crops %.4f)" % (tp24, parts["coarse"], parts["seam_crops"]),
        )
        gate = CheckResult(
            "eval_vs_golden",
            CheckResultType.COMPARISON,
            ok,
            None if ratio is None else round(ratio, 4),
            detail,
        )
        return HarnessResult(
            success=ok,
            summary="orbit2 evaluation: tp24 RMSE=%.4f mm/day (%s golden)" % (tp24, "within" if ok else "outside"),
            checks=[tp24_check, gate],
            metrics={
                "tp24_rmse_mm_day": round(tp24, 4),
                "tp24_coarse_rmse_mm_day": round(parts["coarse"], 4),
                "tp24_seam_rmse_mm_day": round(parts["seam_crops"], 4),
                "eval_vs_golden_ratio": None if ratio is None else round(ratio, 4),
            },
        )

    # ----- model-specific envelope expectations ------------------------- #
    def expected_dims(self):
        # Regular 1-D lat/lon on the 4x fine grid. No lead_time (diagnostic) and
        # no sample (deterministic) — see the class docstring.
        return ("lat", "lon")

    def expected_dim_sizes(self):
        # The synthetic smoke spans the whole globe at ORBIT2_INPUT_RES_DEG. The
        # CPU profile sets it in env_vars, which only the server's environment gets.
        try:
            res = float(self.setting("ORBIT2_INPUT_RES_DEG", DEFAULT_INPUT_RES_DEG))
        except ValueError:
            return {}
        if res <= 0:
            return {}
        return {
            "lat": SUPERRES_MAG * int(round(180.0 / res)),
            "lon": SUPERRES_MAG * int(round(360.0 / res)),
        }

    def expected_variables(self):
        # The published global fine-tune's single output variable. It is also a
        # member of the 23-variable INPUT set, because upstream's find_var_index()
        # requires the output variables to be a subset of the inputs.
        return ("total_precipitation_24hr",)

    # ----- prereqs: device + weightless resolvability ------------------- #
    def prereq_checks(self, config):
        checks = list(super().prereq_checks(config))
        if CheckScope.OFFLINE in config.check_scopes:
            checks.append(self._check_weights_resolvable())
        return checks

    def _check_weights_resolvable(self):
        candidates = [
            self.setting("ORBIT2_WEIGHTS_DIR"),
            os.path.join(self.setting("AIM_DATA_DIR", "/workspace/data"), "weights"),
            "/workspace/data/weights",
            "/workspace/weights",
        ]
        checkpoint_key, selected = self._selected_checkpoint()
        if selected is None:
            return skipped(
                "weights_resolvable",
                "ORBIT2_CHECKPOINT=%s is not a published fine-tune (9.5m or 126m)" % checkpoint_key,
            )
        # The engine walks the same candidates and loads the first complete one.
        incomplete = ""
        empty_mount = ""
        for cand in candidates:
            if not cand or not os.path.isdir(cand):
                continue
            if os.path.isfile(os.path.join(cand, selected)):
                missing = [name for name in WEIGHT_COMPANIONS if not os.path.isfile(os.path.join(cand, name))]
                if not missing:
                    return CheckResult(
                        "weights_resolvable",
                        CheckResultType.PASS_FAIL,
                        True,
                        True,
                        "weights source: %s (%s)" % (cand, selected),
                    )
                incomplete = incomplete or "mounted dir %s is missing %s" % (cand, ", ".join(missing))
                continue
            other = next(
                (name for name in CHECKPOINT_BASENAMES if os.path.isfile(os.path.join(cand, name))),
                "",
            )
            if other:
                incomplete = incomplete or "mounted dir %s holds %s, but ORBIT2_CHECKPOINT=%s needs %s" % (
                    cand,
                    other,
                    checkpoint_key,
                    selected,
                )
                continue
            empty_mount = empty_mount or cand
        if incomplete:
            return skipped("weights_resolvable", incomplete + "; HuggingFace jychoi-hpc/ORBIT-2 at inference")
        if empty_mount:
            return skipped(
                "weights_resolvable",
                "mounted dir %s has no %s checkpoint; HuggingFace jychoi-hpc/ORBIT-2 at inference"
                % (empty_mount, selected),
            )
        return skipped(
            "weights_resolvable",
            "no mounted weights dir; HuggingFace jychoi-hpc/ORBIT-2 runtime download if absent",
        )

    def _selected_checkpoint(self):
        key = self.setting("ORBIT2_CHECKPOINT", "9.5m").strip() or "9.5m"
        return key, CHECKPOINT_FILES.get(key)

    def _benchmarks_dir(self):
        return Path(os.environ.get("ORBIT2_BENCHMARKS_DIR", DEFAULT_BENCHMARKS_DIR))

    def _golden_path(self):
        override = os.environ.get("ORBIT2_GOLDEN_RMSE", "")
        if override:
            return Path(override)
        return Path(__file__).resolve().parent / GOLDEN_NAME

    def _reference_path(self):
        return Path(__file__).resolve().parent / REFERENCE_NAME

    def _missing_eval_fixtures(self):
        paths = (self._benchmarks_dir() / INPUT_NAME, self._reference_path())
        return [str(path) for path in paths if not path.is_file()]

    def _real_inference_request(self):
        root = self._benchmarks_dir()
        input_path = root / INPUT_NAME
        if not input_path.is_file():
            raise FileNotFoundError(
                "ORBIT-2 baked fixtures missing under %s (expected %s); "
                "rebuild Layer-1 without SKIP_EVAL_FIXTURES=1" % (root, INPUT_NAME)
            )
        return {
            "synthetic": False,
            "return_data_base64": False,
            "input_netcdf_b64": base64.b64encode(input_path.read_bytes()).decode("ascii"),
        }

    def _load_golden(self):
        path = self._golden_path()
        return json.loads(path.read_text())

    def _load_reference(self):
        return orbit2_reference.load(self._reference_path())

    def _reference_checkpoint(self):
        # A missing or unreadable reference is reported by the fixture check or by scoring.
        try:
            return str(self._load_reference().get("checkpoint") or "")
        except (OSError, ValueError, AttributeError):
            return ""

    @staticmethod
    def _is_cpu_profile(config):
        metadata = (config.profile or {}).get("metadata") or {}
        return str(metadata.get("accelerator_type", "")).lower() == "cpu"

    @staticmethod
    def _skipped_eval_checks(detail):
        return [
            CheckResult("tp24_rmse", CheckResultType.SCORE, True, None, detail, skipped=True),
            CheckResult("eval_vs_golden", CheckResultType.COMPARISON, True, None, detail, skipped=True),
        ]
