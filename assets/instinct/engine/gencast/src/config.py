# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Settings for the GenCast AIMs.

Reads ``GENCAST_*`` variables, plus ``AIM_INPUT_PATH``, ``AIM_OUTPUT_PATH``,
``AIM_CACHE_PATH`` and ``AIM_PORT``. Standard library only, so it imports on a
host without JAX or weathernext.
"""

import os

import canonical_api

ENV_PREFIX = "GENCAST"


def _flag(name, default="0"):
    return os.environ.get("%s_%s" % (ENV_PREFIX, name), default).strip().lower() in ("1", "true", "yes", "on")


def _val(name, default):
    return os.environ.get("%s_%s" % (ENV_PREFIX, name), default).strip()


def _int(name, default):
    raw = _val(name, str(default))
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError("%s_%s=%r is not an integer" % (ENV_PREFIX, name, raw)) from exc


# Public bucket the checkpoints and normalisation statistics are read from,
# anonymously over HTTPS. Each object is pinned by its GCS generation and checked
# against its MD5 after download.
GCS_BASE_URL = _val("GCS_BASE_URL", "https://storage.googleapis.com/dm_graphcast")

# name -> (object path under GCS_BASE_URL, generation, base64 MD5, size in bytes)
CHECKPOINTS = {
    "GenCast 0p25deg Operational <2022.npz": (
        "gencast/params/GenCast 0p25deg Operational <2022.npz",
        "1733326321499473",
        "Fr9IJnncNdBKaNS8fzzknw==",
        230106083,
    ),
    "GenCast 1p0deg Mini <2019.npz": (
        "gencast/params/GenCast 1p0deg Mini <2019.npz",
        "1733326322411726",
        "OQpDxDy29J6kbX/8cQTMmQ==",
        230105815,
    ),
}
STATS_FILES = {
    "diffs_stddev_by_level.nc": (
        "gencast/stats/diffs_stddev_by_level.nc",
        "1733326300129443",
        "bc2wImcS2yMR0zjn8N+yVw==",
        2332,
    ),
    "mean_by_level.nc": ("gencast/stats/mean_by_level.nc", "1733326300552444", "czd0r3g5sPaIMQ6syTZKLQ==", 2516),
    "stddev_by_level.nc": ("gencast/stats/stddev_by_level.nc", "1733326301436445", "YiaCz6RFJUrQmPyIhEI0CA==", 2516),
    "min_by_level.nc": ("gencast/stats/min_by_level.nc", "1733326300980856", "PLexy9nk0ZZTeOPMYCBZhg==", 2180),
}

CHECKPOINT = _val("CHECKPOINT", "GenCast 0p25deg Operational <2022.npz")


def grid_for(checkpoint):
    """(lat, lon) points of a checkpoint's grid: 1 degree for the "1p0deg" checkpoints, else 0.25 degree."""
    return (181, 360) if "1p0deg" in checkpoint else (721, 1440)


GRID = grid_for(CHECKPOINT)

MODEL_ID = canonical_api.resolve_model_id("google-deepmind/gencast-0p25deg-operational")

# Directory holding an already-downloaded checkpoint and the four statistics
# files. Empty means download them at startup into the cache, the default.
WEIGHTS_DIR = _val("WEIGHTS_DIR", "")

# Where downloads and the JAX compilation cache go. The /tmp fallback lasts only
# as long as the container; mount a directory on AIM_CACHE_PATH to keep both.
CACHE_DIR = os.environ.get("AIM_CACHE_PATH", "").strip() or "/tmp/gencast-cache"

# Splash attention, the checkpoints' own setting, runs only on TPU. On GPU the
# model uses the block-diagonal formulation with a full mask, as upstream
# documents for GPUs; "mha" (dense) is the other GPU option.
ATTENTION = _val("ATTENTION", "triblockdiag_mha")

# jax_default_matmul_precision: "default", "high" or "highest".
MATMUL_PRECISION = _val("MATMUL_PRECISION", "default")

# Persist compiled XLA executables under CACHE_DIR, so a restarted container
# can skip the first-request compile. Off by default: with jax 0.8.2 on ROCm the
# 0.25 degree executable fails to serialize, so the cache stays empty.
COMPILATION_CACHE = _flag("COMPILATION_CACHE", "0")
COMPILATION_CACHE_DIR = os.path.join(CACHE_DIR, "jax-compilation-cache")

OUTPUT_FORMAT = _val("OUTPUT_FORMAT", "netcdf")

# Where forecasts are written. The /tmp default lasts only as long as the
# container; mount a directory and set AIM_OUTPUT_PATH to keep them.
DEFAULT_OUTPUT_DIR = os.environ.get("AIM_OUTPUT_PATH", "").strip() or "/tmp/weather/output"

# Directory an input_netcdf_path request resolves against. Empty refuses the
# field, so a request cannot reach a file outside a mounted directory.
INPUT_DIR = os.environ.get("AIM_INPUT_PATH", "").strip()

# Port the service binds by default; AIM_PORT overrides it.
PORT = int(_val("PORT", os.environ.get("AIM_PORT", "8000")))

# 30 twelve-hour steps is the 15-day horizon GenCast was trained and scored for.
MAX_FORECAST_STEPS = _int("MAX_FORECAST_STEPS", 30)
MAX_MEMBERS = _int("MAX_MEMBERS", 64)
# A 0.25 degree field is about 4 MB per member and step, so all variables at all
# levels for 8 members over 15 days would be about 90 GB.
MAX_OUTPUT_GB = float(_val("MAX_OUTPUT_GB", "40"))

# Longest a /v1/inference request may run before BentoML answers 504. A member
# takes the same time for every 12-hour step, so the run time grows with
# num_samples x forecast_steps; split a larger ensemble into several requests
# with different seeds.
REQUEST_TIMEOUT_S = _int("REQUEST_TIMEOUT_S", 21600)

# Load the checkpoint while the service starts rather than on the first request.
WARMUP_ON_STARTUP = _flag("WARMUP_ON_STARTUP", "1")

# Also compile the forecast step while the service starts, with a two-step
# forecast from the first input under AIM_INPUT_PATH. Compiling holds the Python
# GIL for minutes, so outside the readiness window it would stall /health.
WARMUP_COMPILE = _flag("WARMUP_COMPILE", "1")


def local_name(name):
    """``name`` with the characters some file systems refuse (``<``, ``>``, spaces) replaced."""
    return name.replace("<", "lt").replace(">", "gt").replace(" ", "_")


def weights_candidates(name):
    """Configured paths of a checkpoint or statistics file, or an empty list meaning download it."""
    if not WEIGHTS_DIR:
        return []
    return [
        os.path.join(WEIGHTS_DIR, sub, n)
        for sub in ("", "params", "stats")
        for n in dict.fromkeys((name, local_name(name)))
    ]


def download_dir():
    """Where downloaded checkpoints and statistics are kept."""
    return os.path.join(CACHE_DIR, "gencast")


# Reported in the /v1/inference response and alongside benchmark metrics.
OPT_SUMMARY = {
    "checkpoint": CHECKPOINT,
    "attention": ATTENTION,
    "matmul_precision": MATMUL_PRECISION,
    "compilation_cache": COMPILATION_CACHE,
}
