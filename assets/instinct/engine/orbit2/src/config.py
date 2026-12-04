# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Settings for the ORBIT-2 AIM.

Stdlib-only so tooling can read ``ENV_PREFIX`` statically and CPU tests can
import this module without torch or the upstream package installed.
"""

import os

from canonical_api import resolve_model_id

ENV_PREFIX = "ORBIT2"
MODEL_ID = resolve_model_id("ornl/orbit2")


def _flag(name, default="0"):
    return os.environ.get("%s_%s" % (ENV_PREFIX, name), default).strip().lower() in ("1", "true", "yes", "on")


def _val(name, default):
    return os.environ.get("%s_%s" % (ENV_PREFIX, name), default).strip()


def _int(name, default):
    try:
        return int(_val(name, str(default)))
    except ValueError:
        return int(default)


# --- Optimization knobs (these two, and only these two, are declared in tuning.yaml) ---
AUTOCAST = _flag("AUTOCAST")
COMPILE = _flag("COMPILE")

# --- Input / product semantics: read here, deliberately NOT tuning knobs -------
# Coarse input resolution in degrees for the synthetic path. ORBIT-2's grid is
# pole-exclusive, so nlat = 180/res and nlon = 360/res; the model's fixed
# superres_mag=4 makes the output resolution res/4. A real caller payload carries
# its own grid and overrides this.
#
# 0.25 is the checkpoint's NATIVE operating point and the only grid it was
# fine-tuned on: its own config declares tiled training at 0.25 deg in ->
# 0.0625 deg out (28 km -> 7 km) with div=4/overlap=4, which is a 720x1440
# input served as 16 tiles of 184x368. Any 1/div deg grid (div*180 x div*360)
# is servable outside that training data, including the CPU profile's 1.0 deg
# (180x360, div=1 = one untiled full-field pass). tiling.derive_div() rejects a
# grid that does not factorise.
INPUT_RES_DEG = float(_val("INPUT_RES_DEG", "0.25"))
# Which published checkpoint to resolve. The 9.5M global precipitation fine-tune
# is the default (43.5 MB); "126m" is the larger published global fine-tune.
CHECKPOINT = _val("CHECKPOINT", "9.5m")
WEIGHTS_DIR = _val("WEIGHTS_DIR", "")

# Load the checkpoint while BentoML constructs the service, so /healthz means
# the weights are already loaded. Off restores the first-request load.
WARMUP_ON_STARTUP = _flag("WARMUP_ON_STARTUP", "1")

DEFAULT_CACHE_PATH = "/workspace/model-cache"


def apply_weight_cache():
    """Point the Hugging Face cache at AIM_CACHE_PATH, or the image default."""
    cache = os.environ.get("AIM_CACHE_PATH", "").strip() or DEFAULT_CACHE_PATH
    os.environ["HF_HOME"] = cache
    return cache


CACHE_DIR = apply_weight_cache()
# huggingface_hub reads HF_HOME when it is first imported, which BentoML may do
# before this module runs, so downloads name the hub cache explicitly.
HF_HUB_CACHE = os.path.join(CACHE_DIR, "hub")
# Flat directory of symlinks to the downloaded files, the layout a weights
# mount uses.
WEIGHT_LINK_DIR = _val("HF_CACHE", "") or os.path.join(CACHE_DIR, "orbit2-weights")

OUTPUT_FORMAT = _val("OUTPUT_FORMAT", "netcdf")
DEFAULT_OUTPUT_DIR = _val("OUTPUT_DIR", "/tmp/orbit2/output")
# Newest downscaled_*.nc files kept in an output directory, including the file
# just written. Older files are deleted so a long-running service cannot fill
# the container disk. An output_path stays valid until this cap evicts it.
OUTPUT_KEEP = _int("OUTPUT_KEEP", 4)

# Required attribution surface, echoed in the /v1/inference response.
OPT_SUMMARY = {
    "autocast": AUTOCAST,
    "compile": COMPILE,
}
