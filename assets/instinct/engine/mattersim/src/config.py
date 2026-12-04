# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Settings for the MatterSim AIMs.

Reads ``MATTERSIM_*`` variables, plus ``AIM_CACHE_PATH`` and ``AIM_PORT``.
Standard library only, so it imports on a host without torch or MatterSim.
"""

import os

import canonical_api

ENV_PREFIX = "MATTERSIM"


def _flag(name, default="0"):
    return os.environ.get("%s_%s" % (ENV_PREFIX, name), default).strip().lower() in ("1", "true", "yes", "on")


def _val(name, default):
    return os.environ.get("%s_%s" % (ENV_PREFIX, name), default).strip()


def _float(name, default):
    raw = _val(name, str(default))
    try:
        return float(raw)
    except ValueError as exc:
        raise ValueError("%s_%s=%r is not a number" % (ENV_PREFIX, name, raw)) from exc


def _int(name, default):
    raw = _val(name, str(default))
    try:
        return int(raw)
    except ValueError as exc:
        raise ValueError("%s_%s=%r is not an integer" % (ENV_PREFIX, name, raw)) from exc


# The two checkpoints live in the pretrained_models/ directory of the MatterSim
# repository. They are downloaded from the pinned commit, the same commit the
# engine installs the code from, and checked against these SHA-256 digests.
CHECKPOINT_BASE_URL = _val("CHECKPOINT_BASE_URL", "https://raw.githubusercontent.com/microsoft/mattersim")
CHECKPOINT_REVISION = _val("CHECKPOINT_REVISION", "e59b088ee621cafe0df1b399a27299f3e9092ede")
CHECKPOINTS = {
    "1M": ("mattersim-v1.0.0-1M.pth", "28b0b0b0f13efefee06b47ea4c9105a26bd3e2c8396da193430da96b3b49a8be"),
    "5M": ("mattersim-v1.0.0-5M.pth", "e3df9fa708725e3d453140646c7d1838324b347a3d1214cf1440522146f872b5"),
}

# Checkpoint used when a request names none.
DEFAULT_MODEL = _val("DEFAULT_MODEL", "1M")
if DEFAULT_MODEL not in CHECKPOINTS:
    raise ValueError("%s_DEFAULT_MODEL=%r is not one of %s" % (ENV_PREFIX, DEFAULT_MODEL, sorted(CHECKPOINTS)))

# Checkpoints downloaded and loaded while the service starts; others load on
# first use.
PRELOAD = [m.strip() for m in _val("PRELOAD", "1M,5M").split(",") if m.strip()]
for _m in PRELOAD:
    if _m not in CHECKPOINTS:
        raise ValueError("%s_PRELOAD names %r, not one of %s" % (ENV_PREFIX, _m, sorted(CHECKPOINTS)))

MODEL_ID = canonical_api.resolve_model_id("microsoft/mattersim")

# Checkpoints go under AIM_CACHE_PATH. The /tmp fallback lasts only as long as
# the container.
CACHE_DIR = os.environ.get("AIM_CACHE_PATH", "").strip() or "/tmp/mattersim-cache"

# Without a GPU the service refuses to start, unless this is set (tests and
# debugging only; the CPU is far slower).
ALLOW_CPU = _flag("ALLOW_CPU", "0")

# Request limits. MAX_BATCH_ATOMS bounds the atoms in one forward pass, so no
# structure may be larger than it.
MAX_STRUCTURES = _int("MAX_STRUCTURES", 1000)
MAX_ATOMS_PER_STRUCTURE = _int("MAX_ATOMS_PER_STRUCTURE", 2000)
MAX_TOTAL_ATOMS = _int("MAX_TOTAL_ATOMS", 200000)
MAX_BATCH_ATOMS = _int("MAX_BATCH_ATOMS", 4000)
MAX_TEXT_CHARS = _int("MAX_TEXT_CHARS", 1000000)
if MAX_ATOMS_PER_STRUCTURE > MAX_BATCH_ATOMS:
    raise ValueError(
        "%s_MAX_ATOMS_PER_STRUCTURE (%d) must not exceed %s_MAX_BATCH_ATOMS (%d)"
        % (ENV_PREFIX, MAX_ATOMS_PER_STRUCTURE, ENV_PREFIX, MAX_BATCH_ATOMS)
    )

# Cell-shape limits. MatterSim finds neighbours within 5 Å of every atom across
# periodic images, so a cell thinner than MIN_CELL_HEIGHT_A in some direction,
# or packed more densely than MAX_ATOM_DENSITY atoms/Å³ (several times any
# solid, even under extreme pressure), would make that search, and the
# three-body terms after it, explode in time and memory.
MIN_CELL_HEIGHT_A = _float("MIN_CELL_HEIGHT_A", 1.0)
MAX_ATOM_DENSITY = _float("MAX_ATOM_DENSITY", 0.6)

# Relaxation defaults and limits. FIRE and fmax 0.05 eV/Å follow MatterSim's
# BatchRelaxer defaults.
DEFAULT_FMAX = 0.05
DEFAULT_RELAX_STEPS = _int("DEFAULT_RELAX_STEPS", 500)
MAX_RELAX_STEPS = _int("MAX_RELAX_STEPS", 5000)

# The checkpoints cover elements up to plutonium.
MAX_ATOMIC_NUMBER = 94

# Port the service binds by default; AIM_PORT overrides it.
PORT = int(_val("PORT", os.environ.get("AIM_PORT", "8000")))

# Longest a /v1/inference request may run before BentoML answers 504.
REQUEST_TIMEOUT_S = _int("REQUEST_TIMEOUT_S", 3600)

# Download and load the PRELOAD checkpoints, and run one prediction with each,
# while the service starts rather than on the first request.
WARMUP_ON_STARTUP = _flag("WARMUP_ON_STARTUP", "1")

# Reported in the /v1/inference response and alongside benchmark metrics.
OPT_SUMMARY = {
    "checkpoint_revision": CHECKPOINT_REVISION,
    "precision": "fp32",
    "max_batch_atoms": MAX_BATCH_ATOMS,
}
