# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""BentoML serving layer for the CorrDiff AIM.

Transport only: load the model runner before reporting ready, run the
downscaling forecast, and return the uniform weather /v1/inference envelope. The
canonical GETs (/health, /v1/models) come from the mounted app; /healthz stays
BentoML's built-in and is what the harness polls.
CorrDiff is a diagnostic downscaler, so `forecast_steps` is accepted-but-ignored
and `num_samples` is the meaningful knob (it widens the ensemble `sample` axis).
The envelope carries `sample_diagnostics` so a caller / the smoke can see the
observed sample-axis length and evidence the members differ. The optional,
defaulted `return_data_base64` opts into inline delivery of the forecast bytes
as the envelope's `data_base64` field (for remote callers with no shared filesystem).
The on-disk NetCDF is still written and `output_path` still names it; older
`forecast_*.nc` files in that directory are pruned to `CORRDIFF_OUTPUT_KEEP`
(default 4).
"""

import base64
import os
import time

import bentoml
import config
import data_utils
from bentoml.exceptions import InvalidArgument
from canonical_api import build_canonical_app
from errors import BadRequest
from pydantic import BaseModel

# Must agree with weather_forecast_harness.DEFAULT_PORT (same AIM_PORT default).
SERVICE_DEFAULT_PORT = int(os.environ.get("AIM_PORT", "8000"))


class BentoArgs(BaseModel):
    # aim-runtime forwards the resolved AIM_PORT as `--arg port=...` and always
    # wins; this default only applies to a bare `bentoml serve`. Single source
    # of truth is weather_forecast_harness.DEFAULT_PORT (8000, off Grafana's 3000).
    port: int = SERVICE_DEFAULT_PORT


args = bentoml.use_arguments(BentoArgs)


# traffic timeout is generous — diffusion sampling can be slow.
# The mounted app adds GET /health + GET /v1/models; it must be given
# the SAME port the service binds, because /health forwards to /healthz on it.
# max_concurrency 1 matches the single loaded model: a second in-flight call
# gets 429 immediately instead of waiting out the 1800s timeout behind _lock.
@bentoml.service(
    name="corrdiff-inference",
    traffic={"timeout": 1800, "max_concurrency": 1},
    http={"port": args.port},
)
@bentoml.asgi_app(build_canonical_app(args.port, config.MODEL_ID), path="/")
class CorrDiffService:
    def __init__(self) -> None:
        from model_runner import WeatherRunner

        self._runner = WeatherRunner()
        if config.WARMUP_ON_STARTUP:
            self._runner.ensure_loaded()

    @bentoml.api(route="/v1/inference")
    def predict(
        self,
        synthetic: bool = False,
        input_netcdf_b64: str = "",
        forecast_steps: int = 1,
        output_format: str = "",
        output_dir: str = "",
        # Sub-family fields. CorrDiff (diagnostic downscaler) reads num_samples
        # (ensemble size → output `sample` dim) and IGNORES forecast_steps /
        # conditioning_netcdf_b64 (kept for the uniform request shape).
        # Default follows config.NUM_SAMPLES (CORRDIFF_NUM_SAMPLES, 2) so an
        # omitted field matches the declared AIM default, not earth2studio's 1.
        conditioning_netcdf_b64: str = "",
        num_samples: int = config.NUM_SAMPLES,
        return_data_base64: bool = False,
        init_time: str = "",
        seed: int = 0,
    ) -> dict:
        """Run a CorrDiff downscaling forecast and return the uniform envelope.

        A DIAGNOSTIC downscaler emits a single instantaneous map per ensemble
        member, so it IGNORES ``forecast_steps`` and reads ``num_samples`` (the
        ensemble size). ``synthetic=True`` selects the weightless build-smoke
        path. An omitted ``num_samples`` uses ``config.NUM_SAMPLES``. A real
        ``input_netcdf_b64`` is downscaled only when the caller sends it with
        ``synthetic=False`` (the HTTP default); an empty payload does **not**
        fall back to synthetic.

        Output dims are ``(time, sample, y, x)`` per variable, matching
        earth2studio's CorrDiff output convention. ``time`` is the analysis
        (valid) time of the coarse input — a length-1 dimension. ``init_time``
        (ISO 8601) sets it explicitly; if empty, it falls back to a ``time``
        coord on ``input_netcdf_b64`` (else epoch on the synthetic path). A
        malformed explicit ``init_time`` is rejected.

        ``num_samples`` must be in ``1..config.MAX_NUM_SAMPLES``; each member is
        a full diffusion draw, so the ensemble size is the request's memory and
        work multiplier. ``seed`` defaults to 0 so the stochastic ensemble draws
        the same noise on every request; pass another non-negative integer to
        draw a different ensemble. ``input_netcdf_b64`` must hold the 12 input
        variables on CorrDiffTaiwan's 36 x 40 ``lat`` / ``lon`` input grid. A
        request that fails these checks, or whose input cannot be read, answers
        HTTP 400 with the reason in the body. ``optimizations`` reports the
        ``num_samples`` the request used.

        By default the forecast NetCDF is written to disk and the response carries
        only the in-container ``output_path`` — reachable only by a caller that
        shares the container filesystem. Set ``return_data_base64=True`` to ALSO
        receive the forecast bytes inline as ``data_base64`` (the base64-encoded
        NetCDF), so a remote client with no shared filesystem can decode a valid
        payload straight from the HTTP response. It is opt-in and additive: the
        default (path-only) response is byte-for-byte unchanged, and the shared
        weather harness accepts either ``output_path`` OR ``data_base64`` as a
        valid forecast carrier. Base64 inflates the payload ~33 % over the raw
        NetCDF, which can be large, so enable it only when you need the bytes over
        the wire.
        """
        requested_fmt = (output_format or config.OUTPUT_FORMAT or "netcdf").lower()
        if requested_fmt != "netcdf":
            raise InvalidArgument("CorrDiff only supports output_format='netcdf' (got %r)" % requested_fmt)
        fmt = "netcdf"
        try:
            n = config.require_num_samples(num_samples)
            seed = config.require_seed(seed)
            out_dir = data_utils.contained_output_dir(
                output_dir,
                default_output_dir=config.DEFAULT_OUTPUT_DIR,
            )
            os.makedirs(out_dir, exist_ok=True)
            # A symlink retargeted while the directory is created must not move the forecast elsewhere.
            if data_utils.contained_output_dir(output_dir, default_output_dir=config.DEFAULT_OUTPUT_DIR) != out_dir:
                raise BadRequest("output_dir %r changed while the request was being prepared" % (output_dir,))
            out_path = os.path.join(out_dir, "forecast_%d.nc" % time.time_ns())

            result = self._runner.forecast_to_file(
                synthetic=synthetic,
                input_netcdf_b64=input_netcdf_b64,
                forecast_steps=max(1, int(forecast_steps)),
                conditioning_netcdf_b64=conditioning_netcdf_b64,
                num_samples=n,
                out_path=out_path,
                init_time=init_time,
                seed=seed,
            )
        except BadRequest as exc:
            # BentoML keeps the message of a 4xx; a 5xx body is replaced with a generic one.
            raise InvalidArgument(str(exc)) from exc
        data_utils.prune_forecast_files(out_dir, config.OUTPUT_KEEP, out_path)

        response = {
            "output_path": out_path,
            "output_format": fmt,
            "dims": result["dims"],
            "variables": result["variables"],
            "all_finite": bool(result["all_finite"]),
            "optimizations": {**config.OPT_SUMMARY, "num_samples": n},
            "synthetic_input": bool(synthetic),
            # Ensemble evidence (observed axis length + member-distinctness).
            "sample_diagnostics": result.get("sample_diagnostics", {}),
            "device": result.get("device"),
        }
        if return_data_base64:
            with open(out_path, "rb") as fh:
                response["data_base64"] = base64.b64encode(fh.read()).decode("ascii")
        return response
