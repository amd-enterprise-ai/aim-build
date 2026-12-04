# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""BentoML serving layer for the StormCast AIM.

Transport only: load the model runner before reporting ready, run the forecast, and return the
uniform weather /v1/inference envelope. The canonical GETs (/health, /v1/models)
come from the mounted app; /healthz stays BentoML's built-in and is what the
harness polls. `conditioning_netcdf_b64` (StormCast's coarse-global second
input) is required when `synthetic` is false and ignored on the synthetic path.
`num_samples` defaults to 1 and repeats that same initial state across an
ensemble; each member is an independent diffusion draw. The optional, defaulted
`return_data_base64` opts into
inline delivery of the forecast bytes as the envelope's `data_base64` field (for
remote callers with no shared filesystem). The on-disk NetCDF is still written
and `output_path` still names it; older `forecast_*.nc` files in that directory
are pruned to `STORMCAST_OUTPUT_KEEP` (default 4).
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


# traffic timeout is generous — a diffusion sampler roll-out can be slow.
# The mounted app adds GET /health + GET /v1/models; it must be given
# the SAME port the service binds, because /health forwards to /healthz on it.
@bentoml.service(
    name="stormcast-inference",
    traffic={"timeout": 1800, "max_concurrency": 1},
    http={"port": args.port},
)
@bentoml.asgi_app(build_canonical_app(args.port, config.MODEL_ID), path="/")
class StormCastService:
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
        conditioning_netcdf_b64: str = "",
        num_samples: int = 1,
        return_data_base64: bool = False,
        init_time: str = "",
        seed: int = 0,
    ) -> dict:
        """Run a StormCast forecast and return the uniform weather envelope.

        The forecast retains EVERY 1-hour step following earth2studio's StormCast
        convention, plus the ensemble axis: each variable is
        ``(time, lead_time, sample, hrrr_y, hrrr_x)``. ``time`` is the ANALYSIS
        time — a length-1 dimension, NOT the per-step axis — ``lead_time`` is the
        forecast horizon in hours ``[0h, 1h, ..., forecast_steps*h]`` (lead 0h is
        the initial condition, copied onto every member), and ``sample`` indexes
        the diffusion members. The valid time of a frame is ``time + lead_time``.
        Anchor the ``time`` axis with ``init_time`` (ISO 8601 analysis time); if
        omitted, a ``time`` coordinate embedded in ``input_netcdf_b64`` is used,
        else a nominal epoch. A malformed explicit ``init_time`` is rejected.

        ``num_samples`` defaults to 1. A larger value repeats the same initial
        state and draws one stochastic member per sample. ``seed`` defaults to 0
        and seeds that whole ensemble stream once; GPU math can still differ by
        a small tolerance. For ``forecast_steps`` S, ``conditioning_netcdf_b64``
        must carry leads ``0h..S-1h`` on every variable. A legacy 2-D plane is
        accepted only for a one-step request and is treated as lead 0h.

        A request that fails these checks, asks for an unsafe output size, or
        whose input cannot be read, answers HTTP 400 with the reason in the body.

        By default the forecast NetCDF is written to disk inside the container
        and the response carries only the in-container ``output_path`` (plus
        ``dims`` / ``variables`` / ``all_finite`` / ``optimizations``). That path
        is reachable only by a caller that shares the container filesystem.

        Set ``return_data_base64=True`` to ALSO receive the forecast bytes inline
        as ``data_base64`` — the base64-encoded NetCDF file — so a remote client
        with no shared filesystem can decode a valid NetCDF payload straight from
        the HTTP response. It is opt-in and additive: the default (path-only,
        write-to-disk) response is byte-for-byte unchanged, and the uniform
        weather envelope already treats either ``output_path`` OR ``data_base64``
        as a valid forecast carrier (the shared harness accepts both). Base64
        inflates the payload ~33 % over the raw NetCDF, which can be large, so
        enable it only when you need the bytes over the wire.
        """
        requested_fmt = (output_format or config.OUTPUT_FORMAT or "netcdf").lower()
        if requested_fmt != "netcdf":
            raise InvalidArgument("StormCast only supports output_format='netcdf' (got %r)" % requested_fmt)
        fmt = "netcdf"
        try:
            steps = config.require_forecast_steps(forecast_steps)
            samples = config.require_num_samples(num_samples)
            seed = config.require_seed(seed)
            config.require_init_time(init_time)
            config.require_output_budget(samples, steps)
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
                forecast_steps=steps,
                conditioning_netcdf_b64=conditioning_netcdf_b64,
                num_samples=samples,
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
            "optimizations": config.OPT_SUMMARY,
            "synthetic_input": bool(synthetic),
            "device": result.get("device", ""),
            "sample_diagnostics": result.get("sample_diagnostics", {}),
        }
        if return_data_base64:
            with open(out_path, "rb") as fh:
                response["data_base64"] = base64.b64encode(fh.read()).decode("ascii")
        return response
