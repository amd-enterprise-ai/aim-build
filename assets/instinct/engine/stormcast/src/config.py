# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Settings for the StormCast AIM — stdlib only.

`ENV_PREFIX` is read statically (ast, no import) by the Tuner, and unit tests
import this module without torch / earth2studio / physicsnemo installed.
Declares only the `{STORMCAST}_*` knobs tuning.yaml lists — the PyTorch backend
`autocast` toggle plus the diffusion `sampler_steps` count — and exposes them via
`OPT_SUMMARY` for the /v1/inference envelope + benchmark attribution.
"""

import os
from datetime import datetime

from canonical_api import resolve_model_id
from errors import BadRequest

ENV_PREFIX = "STORMCAST"
MODEL_ID = resolve_model_id("nvidia/stormcast")


def _flag(name, default="0"):
    return os.environ.get("%s_%s" % (ENV_PREFIX, name), default).strip().lower() in (
        "1",
        "true",
        "yes",
        "on",
    )


def _val(name, default):
    return os.environ.get("%s_%s" % (ENV_PREFIX, name), default).strip()


def _int(name, default):
    try:
        return int(_val(name, str(default)))
    except ValueError:
        return int(default)


# Tunable knobs (declared in tuning.yaml).
AUTOCAST = _flag("AUTOCAST")  # torch.autocast(bf16) around the diffusion forward
SAMPLER_STEPS = _int("SAMPLER_STEPS", 18)  # EDM diffusion sampler steps (code default 18)

# Load the checkpoint while BentoML constructs the service, so /healthz means
# the weights are already loaded. Off restores the first-request load.
WARMUP_ON_STARTUP = _flag("WARMUP_ON_STARTUP", "1")

# earth2studio.Package.default_cache reads EARTH2STUDIO_CACHE at call time and
# otherwise uses ~/.cache/earth2studio. HF_HOME does not affect that path.
# Set both here, before earth2studio is imported, so a download lands in
# AIM_CACHE_PATH even when HOME is a throwaway writable directory.
DEFAULT_CACHE_PATH = "/workspace/model-cache"


def apply_weight_cache():
    """Point weight caches at AIM_CACHE_PATH, or the image default."""
    cache = os.environ.get("AIM_CACHE_PATH", "").strip() or DEFAULT_CACHE_PATH
    os.environ["HF_HOME"] = cache
    os.environ["HF_DATASETS_CACHE"] = cache
    os.environ["EARTH2STUDIO_CACHE"] = cache
    os.environ["EARTH2STUDIO_MODEL_CACHE"] = cache
    return cache


CACHE_DIR = apply_weight_cache()

# Output settings (not tuning knobs).
OUTPUT_FORMAT = _val("OUTPUT_FORMAT", "netcdf")
DEFAULT_OUTPUT_DIR = _val("OUTPUT_DIR", "/tmp/stormcast/output")
MAX_FORECAST_STEPS = 48
# Newest forecast_*.nc files kept in an output directory, including the file
# just written. Older files are deleted so a long-running service cannot fill
# the container disk. An output_path stays valid until this cap evicts it.
OUTPUT_KEEP = _int("OUTPUT_KEEP", 4)

# One HTTP request repeats the same initial state across this many diffusion
# members. The default request stays at one member. 8 is the starting cap;
# GPU measurement may lower it before the limit is documented.
MAX_NUM_SAMPLES = 8
MAX_SEED = 2**63 - 1
# Raw float32 forecast bytes: members x (lead 0h plus each step) x 99 x 512 x 640.
# 16 GiB admits 8 members through 15 steps and one member through 48 steps,
# and rejects an 8-member 48-step stack (~51 GiB) that passes each limit alone.
OUTPUT_CHANNELS = 99
OUTPUT_NY = 512
OUTPUT_NX = 640
OUTPUT_DTYPE_BYTES = 4
MAX_OUTPUT_BYTES = 16 * 1024**3


def _parse_int(value):
    """Parse an integer request field. Reject bools and non-integral floats."""
    if isinstance(value, bool):
        raise ValueError
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if not value.is_integer():
            raise ValueError
        return int(value)
    if isinstance(value, str):
        return int(value.strip())
    raise ValueError


def require_forecast_steps(value):
    """Return a supported forecast length or raise before inference starts."""
    try:
        steps = _parse_int(value)
    except (TypeError, ValueError) as exc:
        raise BadRequest("forecast_steps must be an integer in 1..%d" % MAX_FORECAST_STEPS) from exc
    if not 1 <= steps <= MAX_FORECAST_STEPS:
        raise BadRequest("forecast_steps must be in 1..%d (got %r)" % (MAX_FORECAST_STEPS, value))
    return steps


def require_num_samples(value):
    """Return a supported ensemble size. The HTTP default remains one member."""
    try:
        n = _parse_int(value)
    except (TypeError, ValueError) as exc:
        raise BadRequest("num_samples must be an integer in 1..%d" % MAX_NUM_SAMPLES) from exc
    if not 1 <= n <= MAX_NUM_SAMPLES:
        raise BadRequest("num_samples must be in 1..%d (got %r)" % (MAX_NUM_SAMPLES, value))
    return n


def require_seed(value):
    """Return a seed torch.manual_seed accepts, or raise before inference."""
    try:
        seed = _parse_int(value)
    except (TypeError, ValueError) as exc:
        raise BadRequest("seed must be an integer in 0..%d (got %r)" % (MAX_SEED, value)) from exc
    if not 0 <= seed <= MAX_SEED:
        raise BadRequest("seed must be an integer in 0..%d (got %r)" % (MAX_SEED, value))
    return seed


def output_nbytes(num_samples, forecast_steps):
    """Raw float32 bytes of one ensemble NetCDF, including the lead-0h state."""
    frames = int(forecast_steps) + 1
    return int(num_samples) * frames * OUTPUT_CHANNELS * OUTPUT_NY * OUTPUT_NX * OUTPUT_DTYPE_BYTES


def require_init_time(value):
    """Return a usable analysis-time string, or raise before inference.

    Empty means the caller did not set one. A non-empty value must be ISO 8601.
    """
    if value is None or value == "":
        return ""
    text = str(value).strip()
    if text.endswith("Z"):
        text = text[:-1]
    try:
        datetime.fromisoformat(text)
    except ValueError as exc:
        raise BadRequest("init_time must be a valid ISO 8601 datetime (got %r)" % value) from exc
    return text


def require_output_budget(num_samples, forecast_steps):
    """Reject a request whose in-memory forecast exceeds the byte guard.

    ``num_samples`` and ``forecast_steps`` must already be inside their own
    ranges. A pair that is legal individually can still be too large together.
    """
    nbytes = output_nbytes(num_samples, forecast_steps)
    if nbytes > MAX_OUTPUT_BYTES:
        raise BadRequest(
            "request output is %d bytes, above the %d byte limit "
            "(num_samples=%d, forecast_steps=%d)" % (nbytes, MAX_OUTPUT_BYTES, num_samples, forecast_steps)
        )
    return nbytes


# Required attribution surface — echoed in the /v1/inference envelope's
# `optimizations` field and attached to benchmark metrics by the shared base.
OPT_SUMMARY = {
    "autocast": AUTOCAST,
    "sampler_steps": SAMPLER_STEPS,
}
