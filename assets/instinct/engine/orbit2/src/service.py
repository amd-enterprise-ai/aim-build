# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""BentoML service for the ORBIT-2 AIM.

Transport only: load the model runner before reporting ready, write the
downscaled field, and return the uniform weather /v1/inference envelope. The
canonical GETs (/health, /v1/models) come from the mounted app; /healthz stays
BentoML's built-in and is what the harness polls. Older ``downscaled_*.nc``
files in the output directory are pruned to ``ORBIT2_OUTPUT_KEEP`` (default 4).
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


# Generous traffic timeout: the native operating point runs 16 tiled forward
# passes per request rather than one. The mounted app adds the canonical GET /health +
# GET /v1/models; it must be given the SAME port the service binds, because
# /health forwards to /healthz on it.
# max_concurrency 1 matches the single loaded model: a second in-flight call
# gets 429 immediately instead of waiting out the 1800s timeout behind the
# runner's _infer_lock.
@bentoml.service(
    name="orbit2-inference",
    traffic={"timeout": 1800, "max_concurrency": 1},
    http={"port": args.port},
)
@bentoml.asgi_app(build_canonical_app(args.port, config.MODEL_ID), path="/")
class Orbit2Service:
    def __init__(self) -> None:
        from model_runner import Orbit2Runner

        self._runner = Orbit2Runner()
        if config.WARMUP_ON_STARTUP:
            self._runner.ensure_loaded()

    @bentoml.api(route="/v1/inference")
    def predict(
        self,
        synthetic: bool = False,
        input_netcdf_b64: str = "",
        output_format: str = "",
        output_dir: str = "",
        return_data_base64: bool = False,
    ) -> dict:
        """Downscale one coarse global snapshot to a 4x finer grid.

        Send ``input_netcdf_b64`` (base64 of a NetCDF holding the 23 ORBIT-2 input
        variables in raw physical units on a regular 1-D lat/lon grid — see
        ``data/README.md``) for a real payload, or ``synthetic=true`` for the
        built-in synthetic sample used by the build smoke. The two modes are
        mutually exclusive: sending both is a client error. ``synthetic_input``
        in the response echoes which path actually ran.

        ORBIT-2 is DIAGNOSTIC and DETERMINISTIC, so this route deliberately has no
        ``forecast_steps`` (no autoregressive roll-out exists in the model) and no
        ``num_samples`` (no ensemble sampler exists); the response carries a single
        instantaneous (lat, lon) map with neither a ``lead_time`` nor a ``sample``
        axis.

        Set ``return_data_base64=True`` to ALSO receive the output bytes inline as
        ``data_base64``, so a remote caller with no shared filesystem can decode a
        valid NetCDF straight from the response. It is opt-in and additive: the
        default (path-only) response is unchanged, and the shared harness accepts
        either ``output_path`` OR ``data_base64`` as the forecast carrier. Base64
        inflates the payload ~33 %, which at the native 0.25 deg operating point
        means roughly 88 MB for a 66 MB field — practical only over a fast link,
        which is why it stays off by default.

        A request that fails these checks, or whose input cannot be read or does
        not sit on a supported grid, answers HTTP 400 with the reason in the body.
        """
        if synthetic and input_netcdf_b64:
            raise InvalidArgument("conflicting inference modes: set synthetic=true or input_netcdf_b64, not both")
        if not synthetic and not input_netcdf_b64:
            raise InvalidArgument(
                "no input: POST either input_netcdf_b64 (a real payload) or synthetic=true "
                "(the built-in synthetic sample)"
            )
        requested_fmt = (output_format or config.OUTPUT_FORMAT or "netcdf").lower()
        if requested_fmt != "netcdf":
            raise InvalidArgument("ORBIT-2 only supports output_format='netcdf' (got %r)" % requested_fmt)
        fmt = "netcdf"
        try:
            out_dir = data_utils.contained_output_dir(
                output_dir,
                default_output_dir=config.DEFAULT_OUTPUT_DIR,
            )
            os.makedirs(out_dir, exist_ok=True)
            # A symlink retargeted while the directory is created must not move the output elsewhere.
            if data_utils.contained_output_dir(output_dir, default_output_dir=config.DEFAULT_OUTPUT_DIR) != out_dir:
                raise BadRequest("output_dir %r changed while the request was being prepared" % (output_dir,))
            out_path = os.path.join(out_dir, "%s%d.nc" % (data_utils.OUTPUT_PREFIX, time.time_ns()))

            result = self._runner.downscale_to_file(
                synthetic=synthetic,
                input_netcdf_b64=input_netcdf_b64,
                out_path=out_path,
            )
        except BadRequest as exc:
            # BentoML keeps the message of a 4xx; a 5xx body is replaced with a generic one.
            raise InvalidArgument(str(exc)) from exc
        data_utils.prune_output_files(out_dir, config.OUTPUT_KEEP, out_path)

        response = {
            "output_path": out_path,
            "output_format": fmt,
            "dims": result["dims"],
            "variables": result["variables"],
            "all_finite": bool(result["all_finite"]),
            "optimizations": config.OPT_SUMMARY,
            "synthetic_input": bool(result["synthetic_input"]),
            # Additive, for reporting: which device actually ran (so a CPU
            # fallback is visible rather than a silent slowdown), the coarse
            # grid the request resolved to, the tile decomposition that served
            # it, and whether the learned pos_embed had to be resampled (false
            # at the checkpoint's native operating point).
            "device": result["device"],
            "input_grid": result["input_grid"],
            "tiling": result["tiling"],
            "pos_embed_interpolated": result["pos_embed_interpolated"],
        }
        if return_data_base64:
            with open(out_path, "rb") as fh:
                response["data_base64"] = base64.b64encode(fh.read()).decode("ascii")
        return response
