# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""BentoML service for the GenCast weather models.

Transport only: load the runner, write the forecast file, and return the
response envelope. ``/health`` and ``/v1/models`` come from the mounted
``canonical_api`` app.
"""

import base64
import os
import secrets
import time

import bentoml
import config
import data_utils
from bentoml.exceptions import InvalidArgument
from canonical_api import build_canonical_app
from pydantic import BaseModel


class BentoArgs(BaseModel):
    # Overridden by AIM_PORT, or GENCAST_PORT for a hand-run service.
    port: int = config.PORT


args = bentoml.use_arguments(BentoArgs)


# A 15-day ensemble takes a long time on one GPU, far past BentoML's 60 s
# default; GENCAST_REQUEST_TIMEOUT_S sets the limit.
@bentoml.service(
    name="gencast-inference",
    traffic={"timeout": config.REQUEST_TIMEOUT_S},
    http={"port": args.port},
)
# The mounted app needs the same port the service binds, because /health
# forwards to /healthz on it.
@bentoml.asgi_app(build_canonical_app(args.port, config.MODEL_ID), path="/")
class GenCastService:
    def __init__(self) -> None:
        from model_runner import GenCastRunner  # noqa: PLC0415 -- heavy import, kept lazy

        self._runner = GenCastRunner()

        # Puts the checkpoint download and load, and the compile, inside the
        # readiness window rather than the first request.
        if config.WARMUP_ON_STARTUP:
            self._runner.ensure_loaded()
            if config.WARMUP_COMPILE:
                self._runner.warm_up()

    @bentoml.api(route="/v1/inference")
    def predict(
        self,
        # The initial condition: a NetCDF file in the layout of the GenCast example
        # datasets holding the fields at the initial time and 12 hours earlier,
        # inline or as a file under AIM_INPUT_PATH.
        input_netcdf_b64: str = "",
        input_netcdf_path: str = "",
        # Initial time, YYYY-MM-DDTHH:MM (UTC); defaults to the latest time in the
        # file that has its 12 h earlier fields.
        init_time: str = "",
        # Number of 12-hour steps.
        forecast_steps: int = 1,
        # Ensemble members; member i uses jax.random.fold_in(PRNGKey(seed), i).
        num_samples: int = 1,
        # Empty draws a random seed, echoed in the response.
        seed: int | None = None,
        # Output fields and pressure levels to write; empty writes all of them.
        variables: list[str] = [],  # noqa: B006 -- BentoML reads the default for the schema
        levels: list[int] = [],  # noqa: B006 -- BentoML reads the default for the schema
        output_format: str = "",
        output_dir: str = "",
        # Also return the forecast bytes inline, which inflates the response by
        # about a third.
        return_data_base64: bool = False,
        # Accepted and ignored, so the request shape matches the other weather AIMs.
        conditioning_netcdf_b64: str = "",
    ) -> dict:
        """Run a GenCast ensemble forecast and return the response envelope.

        The initial condition arrives either inline as ``input_netcdf_b64`` or as
        ``input_netcdf_path`` naming a file under the mounted input directory.
        One is required; both together are rejected. ``lead_time`` in the output
        holds the forecast steps, 12 h to 12 h x ``forecast_steps``; the initial
        condition is not repeated.
        """
        supplied = [
            name
            for name, value in (("input_netcdf_b64", input_netcdf_b64), ("input_netcdf_path", input_netcdf_path))
            if value
        ]
        if len(supplied) > 1:
            raise InvalidArgument("input_netcdf_b64 and input_netcdf_path are mutually exclusive")
        if not supplied:
            raise InvalidArgument("an initial condition is required: set input_netcdf_path or input_netcdf_b64")
        steps = int(forecast_steps)
        if steps < 1 or steps > config.MAX_FORECAST_STEPS:
            raise InvalidArgument("forecast_steps must be between 1 and %d" % config.MAX_FORECAST_STEPS)
        members = int(num_samples)
        if members < 1 or members > config.MAX_MEMBERS:
            raise InvalidArgument("num_samples must be between 1 and %d" % config.MAX_MEMBERS)
        base_seed = int(seed) if seed is not None else secrets.randbelow(2**31)
        fmt = (output_format or config.OUTPUT_FORMAT or "netcdf").lower()
        if fmt != "netcdf":
            raise InvalidArgument("output_format %r is not supported; only 'netcdf'" % fmt)
        try:
            names, lv = self._runner.output_names(variables, levels)
        except ValueError as exc:
            raise InvalidArgument(str(exc)) from exc
        out_dir = _resolve_output_dir(output_dir)
        size_gb = _output_gb(names, lv, steps, members)
        if size_gb > config.MAX_OUTPUT_GB:
            raise InvalidArgument(
                "forecast would hold %.1f GB (> %.0f GB); request fewer variables, levels, steps or members"
                % (size_gb, config.MAX_OUTPUT_GB)
            )

        tmp_path = None
        try:
            if input_netcdf_b64:
                from model_runner import write_inline_input  # noqa: PLC0415

                source = tmp_path = write_inline_input(input_netcdf_b64)
            else:
                source = _resolve_input_path(input_netcdf_path)
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, "forecast_%d_%s.nc" % (int(time.time() * 1000), secrets.token_hex(4)))
            result = self._runner.forecast_to_file(
                source, init_time or None, steps, members, base_seed, out_path, names, lv
            )
        except ValueError as exc:
            raise InvalidArgument(str(exc)) from exc
        finally:
            if tmp_path:
                os.unlink(tmp_path)

        response = {
            "output_path": out_path,
            "output_format": fmt,
            "dims": result["dims"],
            "variables": result["variables"],
            "all_finite": bool(result["all_finite"]),
            "optimizations": config.OPT_SUMMARY,
            "init_time": result["init_time"],
            "lead_time_hours": result["lead_time_hours"],
            "num_samples": members,
            "seed": base_seed,
            "timings_s": result["timings_s"],
            "device_memory_peak_gb": result["device_memory_peak_gb"],
        }
        if return_data_base64:
            with open(out_path, "rb") as fh:
                response["data_base64"] = base64.b64encode(fh.read()).decode("ascii")
        return response


def _output_gb(names, levels, steps, members, grid=None):
    """Size of the float32 forecast before compression, on the configured checkpoint's grid."""
    n_lat, n_lon = grid or config.GRID
    fields = sum(len(levels) if n in data_utils.ATMOSPHERIC_VARIABLES else 1 for n in names)
    return members * steps * fields * n_lat * n_lon * 4 / 1e9


def _resolve_input_path(requested):
    """Resolve ``input_netcdf_path`` inside the mounted input directory.

    The request names a file relative to ``config.INPUT_DIR``. An absolute path,
    a ``..`` segment or a symlink leading outside that directory is rejected,
    and containment is checked on the resolved path before the file is opened.
    """
    if not config.INPUT_DIR:
        raise InvalidArgument(
            "input_netcdf_path requires a mounted input directory; set "
            "AIM_INPUT_PATH to one, or send the file inline as input_netcdf_b64"
        )
    base = os.path.realpath(config.INPUT_DIR)
    resolved = os.path.realpath(os.path.join(base, requested))
    if resolved != base and not resolved.startswith(base + os.sep):
        raise InvalidArgument("input_netcdf_path must resolve within %s" % base)
    if not os.path.isfile(resolved):
        raise InvalidArgument("input_netcdf_path %r does not name a file under %s" % (requested, base))
    return resolved


def _resolve_output_dir(requested):
    """Resolve ``output_dir`` under the configured output base.

    A request picks a subdirectory of ``AIM_OUTPUT_PATH``; anything resolving
    outside it is rejected, before any filesystem access.
    """
    base = os.path.realpath(config.DEFAULT_OUTPUT_DIR)
    if not requested:
        return base
    resolved = os.path.realpath(os.path.join(base, requested))
    if resolved != base and not resolved.startswith(base + os.sep):
        raise InvalidArgument("output_dir must resolve within %s" % base)
    return resolved
