# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Settings for the CorrDiff AIM.

`ENV_PREFIX` is a module-level string literal. `MODEL_ID` uses
`canonical_api.resolve_model_id` so Layer-2/3 `AIM_ID` wins; that import pulls
Starlette (already a BentoML dep).

Declares only the `{CORRDIFF}_*` knobs the CorrDiff-Taiwan checkpoint actually
honours — the diffusion sampler cluster `number_of_steps` / `solver` and the
ensemble size `num_samples` — and exposes them via `OPT_SUMMARY`.

Not declared: `sampler_type` and `inference_mode`. Those are constructor options
of the generic earth2studio `CorrDiff` class only; `CorrDiffTaiwan` hardcodes
the deterministic ODE sampler.

`num_samples` defaults to 2 so an omitted HTTP field is a genuine multi-member
posterior. Build smoke still sends `num_samples=3` in `smoke_request()`.
"""

import os

from canonical_api import resolve_model_id
from errors import BadRequest

ENV_PREFIX = "CORRDIFF"
MODEL_ID = resolve_model_id("nvidia/corrdiff")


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


def _choice(name, default, allowed):
    v = _val(name, default)
    return v if v in allowed else default


# Diffusion sampler knobs honoured by CorrDiffTaiwan.__init__.
# Taiwan's constructor default for number_of_steps is 8 (not the generic
# CorrDiff default of 18).
NUMBER_OF_STEPS = _int("NUMBER_OF_STEPS", 8)  # langevin diffusion steps
SOLVER = _choice("SOLVER", "euler", ("euler", "heun"))  # ODE discretization
NUM_SAMPLES = _int("NUM_SAMPLES", 2)  # ensemble size -> output `sample` dim

# Every ensemble member is a full 448x448 diffusion draw held in one batch, so
# the ensemble size is the request's GPU-memory and work multiplier.
MAX_NUM_SAMPLES = 16

# Load the checkpoint while BentoML constructs the service, so /healthz means
# the weights are already loaded. Off restores the first-request load.
WARMUP_ON_STARTUP = _flag("WARMUP_ON_STARTUP", "1")

# earth2studio reads EARTH2STUDIO_CACHE at call time and otherwise uses
# ~/.cache/earth2studio. HF_HOME does not affect that path. Set both here,
# before earth2studio is imported, so its caches land in AIM_CACHE_PATH next to
# the checkpoints even when HOME is a throwaway writable directory.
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
DEFAULT_OUTPUT_DIR = _val("OUTPUT_DIR", "/tmp/corrdiff/output")
# Newest forecast_*.nc files kept in an output directory, including the file
# just written. Older files are deleted so a long-running service cannot fill
# the container disk. An output_path stays valid until this cap evicts it.
OUTPUT_KEEP = _int("OUTPUT_KEEP", 4)


def require_num_samples(value):
    """Return a supported ensemble size or raise before inference starts."""
    try:
        n = int(value)
    except (TypeError, ValueError) as exc:
        raise BadRequest("num_samples must be an integer in 1..%d" % MAX_NUM_SAMPLES) from exc
    if not 1 <= n <= MAX_NUM_SAMPLES:
        raise BadRequest("num_samples must be in 1..%d (got %r)" % (MAX_NUM_SAMPLES, value))
    return n


MAX_SEED = 2**63 - 1


def require_seed(value):
    """Return a diffusion seed torch.Generator accepts, or raise before inference."""
    try:
        seed = int(value)
    except (TypeError, ValueError) as exc:
        raise BadRequest("seed must be an integer in 0..%d (got %r)" % (MAX_SEED, value)) from exc
    if not 0 <= seed <= MAX_SEED:
        raise BadRequest("seed must be in 0..%d (got %r)" % (MAX_SEED, value))
    return seed


# Required attribution surface — echoed in the /v1/inference envelope's
# `optimizations` field and attached to benchmark metrics by the shared base.
OPT_SUMMARY = {
    "number_of_steps": NUMBER_OF_STEPS,
    "solver": SOLVER,
    "num_samples": NUM_SAMPLES,
}
