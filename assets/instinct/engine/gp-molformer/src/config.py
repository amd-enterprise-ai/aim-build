# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Settings for the GP-MoLFormer AIMs.

Reads ``GPMOLFORMER_*`` variables, plus ``AIM_CACHE_PATH`` and ``AIM_PORT``.
Standard library only, so it imports on a host without torch or transformers.
"""

import os

import canonical_api

ENV_PREFIX = "GPMOLFORMER"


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


# The model and its tokenizer live in two Hugging Face repositories. Both are
# pinned by commit, and the model's remote code (modeling_molformer.py) is read
# from the same commit. A local directory in place of a repository id loads from
# disk instead.
MODEL_REPO = _val("MODEL_REPO", "ibm-research/GP-MoLFormer-Uniq")
MODEL_REVISION = _val("MODEL_REVISION", "6eca879581e2302b4e1ab07bb02908636bddb4a2")
TOKENIZER_REPO = _val("TOKENIZER_REPO", "ibm-research/MoLFormer-XL-both-10pct")
TOKENIZER_REVISION = _val("TOKENIZER_REVISION", "361063d0ad524ef77cf39b08469f6be770dc550f")

MODEL_ID = canonical_api.resolve_model_id("ibm-research/gp-molformer-uniq")

# Hugging Face downloads go under AIM_CACHE_PATH, which the base image sets to
# /workspace/model-cache. The /tmp fallback lasts only as long as the container.
CACHE_DIR = os.environ.get("AIM_CACHE_PATH", "").strip() or "/tmp/gp-molformer-cache"
# The hub cache, in the layout HF_HOME gives it. The loaders pass it explicitly:
# the base image fixes HF_HOME at build time, so HF_HOME does not follow an
# AIM_CACHE_PATH set when the container starts.
HF_HUB_CACHE = os.path.join(CACHE_DIR, "hub")

# Upstream's --deterministic: keep the linear attention's random features fixed
# between calls. Sampling stays random; a request's seed still makes it repeatable.
DETERMINISTIC_EVAL = _flag("DETERMINISTIC_EVAL", "0")

# The checkpoint's positional embeddings cover 202 tokens, the longest sequence
# the model can produce, including the start token.
MAX_LENGTH = 202

# Sequences generated per model.generate() call. IBM's scripts use 1000.
BATCH_SIZE = _int("BATCH_SIZE", 1000)
MAX_BATCH_SIZE = _int("MAX_BATCH_SIZE", 4000)
MAX_SAMPLES = _int("MAX_SAMPLES", 100000)
MAX_SCAFFOLD_CHARS = _int("MAX_SCAFFOLD_CHARS", 150)

# Port the service binds by default; AIM_PORT overrides it.
PORT = int(_val("PORT", os.environ.get("AIM_PORT", "8000")))

# Longest a /v1/inference request may run before BentoML answers 504.
REQUEST_TIMEOUT_S = _int("REQUEST_TIMEOUT_S", 3600)

# Load the model, and run one small generation, while the service starts rather
# than on the first request.
WARMUP_ON_STARTUP = _flag("WARMUP_ON_STARTUP", "1")

# Reported in the /v1/inference response and alongside benchmark metrics.
OPT_SUMMARY = {
    "model_revision": MODEL_REVISION,
    "tokenizer_revision": TOKENIZER_REVISION,
    "precision": "fp32",
    "deterministic_eval": DETERMINISTIC_EVAL,
}
