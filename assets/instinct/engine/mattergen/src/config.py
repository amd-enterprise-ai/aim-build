# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Settings for the MatterGen AIMs.

Reads ``MATTERGEN_*`` variables, plus ``AIM_CACHE_PATH`` and ``AIM_PORT``.
Standard library only, so it imports on a host without torch or MatterGen.
"""

import os

import canonical_api

ENV_PREFIX = "MATTERGEN"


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


# The checkpoints are in one Hugging Face repository, pinned by commit. A
# checkpoint is looked for when a request first names it, in this order
# (model_runner.checkpoint_dir):
#   1. AIM_CACHE_PATH/<HF_REPO>/checkpoints/<name>, the plain-directory layout
#      that `entrypoint.py download-to-cache` writes, if its last.ckpt matches
#      CHECKPOINT_SHA256;
#   2. the Hugging Face cache under AIM_CACHE_PATH/hub at HF_REVISION, read
#      without a network call;
#   3. otherwise it is downloaded at HF_REVISION into that cache.
HF_REPO = _val("HF_REPO", "microsoft/mattergen")
PINNED_REVISION = "5244495dd9a979ff71abc7548a0b14b9deb0069a"
HF_REVISION = _val("HF_REVISION", PINNED_REVISION)

# Checkpoint name -> the properties it was fine-tuned to condition on, with the
# type of each value. Read from each checkpoint's config.yaml at HF_REVISION
# (property_embeddings_adapt). A checkpoint with no properties samples
# unconditionally; a conditional checkpoint asked for no properties does too.
CHECKPOINTS = {
    "mattergen_base": (),
    "mp_20_base": (),
    "chemical_system": ("chemical_system",),
    "space_group": ("space_group",),
    "dft_mag_density": ("dft_mag_density",),
    "dft_band_gap": ("dft_band_gap",),
    "ml_bulk_modulus": ("ml_bulk_modulus",),
    "dft_mag_density_hhi_score": ("dft_mag_density", "hhi_score"),
    "chemical_system_energy_above_hull": ("chemical_system", "energy_above_hull"),
}

# SHA-256 of each checkpoints/<name>/checkpoints/last.ckpt at PINNED_REVISION:
# the LFS object ids from the Hugging Face API. download-to-cache fetches the
# repository's main branch, so a plain-directory checkpoint is used only if it
# matches; with another HF_REVISION it is not used at all.
CHECKPOINT_SHA256 = {
    "mattergen_base": "81668ee12afc1ee1b037f362420730de3460bfd2d36e547585fdcb911a3dfdef",
    "mp_20_base": "ffb80e4425a6f99f479a67b8cd111885d45117234e8947ff77eb3a55df420b9a",
    "chemical_system": "4ad21d977c2b776a31c92498c4d1c88d3e1e286deeb941e997af8e082310b80e",
    "space_group": "1b6ab06739f4319d75f4a19960840ec3c8d3d32ee842c996876ef9d8b188e4bb",
    "dft_mag_density": "01dd3e86805165412e0810e2a77a4756f8e1020f3ff2707c74af0a3f88a1bb8e",
    "dft_band_gap": "864ebbfd360e0a8287287d290a552da6b6bd92d67418a6a40be419ed3acd5e7e",
    "ml_bulk_modulus": "67f7f5e28695776ed285a293b30160f8b546063cbac4a763a36f6ca3f6242db6",
    "dft_mag_density_hhi_score": "98a4f2f9263b013d7d94a04c08e6928f90933d5f02c75f9b58c12609dddef016",
    "chemical_system_energy_above_hull": "50d4a51b109b178db98de82849d0ad14397b663526b2387caee3a643f27e326a",
}

# Units and the range a request may ask for. The ranges only refuse values
# that make no physical sense; the model was trained on Materials Project and
# Alexandria data, and how far it extrapolates is the caller's call.
PROPERTIES = {
    "chemical_system": ("str", "hyphen-separated element symbols, for example 'Li-O'", None, None),
    "space_group": ("int", "international space group number", 1, 230),
    "dft_mag_density": ("float", "magnetic density from DFT, μB/Å³", 0.0, 1.0),
    "dft_band_gap": ("float", "band gap from DFT, eV", 0.0, 20.0),
    "ml_bulk_modulus": ("float", "bulk modulus from an ML predictor, GPa", 0.0, 1000.0),
    "hhi_score": ("float", "Herfindahl-Hirschman index of the elements", 0.0, 10000.0),
    "energy_above_hull": ("float", "energy above the convex hull from DFT, eV/atom", 0.0, 10.0),
}

# Elements MatterGen can generate (upstream's SELECTED_ATOMIC_NUMBERS).
ALLOWED_ATOMIC_NUMBERS = (
    1, 3, 4, 5, 6, 7, 8, 9, 11, 12, 13, 14, 15, 16, 17, 19, 20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30,
    31, 32, 33, 34, 35, 37, 38, 39, 40, 41, 42, 44, 45, 46, 47, 48, 49, 50, 51, 52, 53, 55, 56, 57, 58,
    59, 60, 62, 63, 64, 65, 66, 67, 68, 69, 70, 71, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 83,
)  # fmt: skip

DEFAULT_CHECKPOINT = _val("DEFAULT_CHECKPOINT", "mattergen_base")
if DEFAULT_CHECKPOINT not in CHECKPOINTS:
    raise ValueError(
        "%s_DEFAULT_CHECKPOINT=%r is not one of %s" % (ENV_PREFIX, DEFAULT_CHECKPOINT, sorted(CHECKPOINTS))
    )

# Checkpoints downloaded and loaded while the service starts; the others load
# on first use.
PRELOAD = [c.strip() for c in _val("PRELOAD", DEFAULT_CHECKPOINT).split(",") if c.strip()]
for _c in PRELOAD:
    if _c not in CHECKPOINTS:
        raise ValueError("%s_PRELOAD names %r, not one of %s" % (ENV_PREFIX, _c, sorted(CHECKPOINTS)))

# How many loaded checkpoints stay on the GPU; the least recently used one is
# dropped when another is loaded. Each takes well under a gigabyte.
MAX_LOADED = max(1, _int("MAX_LOADED", 3))

MODEL_ID = canonical_api.resolve_model_id("microsoft/mattergen")

# Checkpoints are downloaded into the Hugging Face cache layout under
# AIM_CACHE_PATH/hub. The path is passed to the download explicitly: HF_HOME is
# fixed when the image is built, so it would not follow an AIM_CACHE_PATH set
# at run time. The /tmp fallback lasts only as long as the container.
CACHE_DIR = os.environ.get("AIM_CACHE_PATH", "").strip() or "/tmp/mattergen-cache"
HF_CACHE_DIR = os.path.join(CACHE_DIR, "hub")
LOCAL_REPO_DIR = os.path.join(CACHE_DIR, HF_REPO)

# Level of the engine's own log lines (which cache a checkpoint came from,
# downloads, loads), from the runtime's AIM_LOG_LEVEL; INFO if unset or unknown.
LOG_LEVEL = os.environ.get("AIM_LOG_LEVEL", "").strip().upper()
if LOG_LEVEL not in ("DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"):
    LOG_LEVEL = "INFO"

# Without a GPU the service refuses to start, unless this is set (tests and
# debugging only; the CPU is far slower).
ALLOW_CPU = _flag("ALLOW_CPU", "0")

# Structures sampled in one reverse-diffusion pass, and per request.
BATCH_SIZE = _int("BATCH_SIZE", 64)
MAX_BATCH_SIZE = _int("MAX_BATCH_SIZE", 256)
MAX_SAMPLES = _int("MAX_SAMPLES", 1024)
# Upstream's README uses guidance 2.0 for conditional sampling.
DEFAULT_GUIDANCE = 2.0
MAX_GUIDANCE = 20.0

# Port the service binds by default; AIM_PORT overrides it.
PORT = int(_val("PORT", os.environ.get("AIM_PORT", "8000")))

# Longest a /v1/inference request may run before BentoML answers 504.
REQUEST_TIMEOUT_S = _int("REQUEST_TIMEOUT_S", 3600)

# Download and load the PRELOAD checkpoints, and sample one structure with
# each, while the service starts rather than on the first request.
WARMUP_ON_STARTUP = _flag("WARMUP_ON_STARTUP", "1")

# Reported in the /v1/inference response and alongside benchmark metrics.
OPT_SUMMARY = {
    "hf_revision": HF_REVISION,
    "precision": "fp32",
    "scatter_ops": "pure-pytorch",
}
