# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""CPU config/knob tests — stdlib only (config.py is stdlib-only, ast-readable)."""

import importlib
import os

import config


def _reload(**env):
    for k, v in env.items():
        if v is None:
            os.environ.pop(k, None)
        else:
            os.environ[k] = v
    return importlib.reload(config)


def test_env_prefix():
    assert config.ENV_PREFIX == "ORBIT2"


def test_defaults_and_opt_summary_shape():
    c = _reload(ORBIT2_AUTOCAST=None, ORBIT2_COMPILE=None, ORBIT2_INPUT_RES_DEG=None, ORBIT2_CHECKPOINT=None)
    # Upstream's published inference default is plain float32 with no compile.
    assert c.AUTOCAST is False
    assert c.COMPILE is False
    # 0.25 deg in -> 0.0625 deg out: the checkpoint's NATIVE operating point, the
    # tiled configuration it was actually fine-tuned at (div=4, 16 tiles). The
    # 1.0 deg single-pass point stays selectable through this same knob.
    assert c.INPUT_RES_DEG == 0.25
    assert c.CHECKPOINT == "9.5m"
    assert isinstance(c.OPT_SUMMARY, dict)
    # OPT_SUMMARY carries the OPTIMIZATION knobs only — the grid and checkpoint are
    # input/product semantics and are deliberately not tuning axes.
    assert set(c.OPT_SUMMARY) == {"autocast", "compile"}


def test_no_phantom_diffusion_knobs():
    # ORBIT-2 is a deterministic regression: no sampler, no solver, no ensemble.
    # The weather pack's diffusion knob cluster must not leak in.
    c = _reload()
    for phantom in ("NUMBER_OF_STEPS", "SAMPLER_TYPE", "SOLVER", "NUM_SAMPLES", "INFERENCE_MODE", "FORECAST_STEPS"):
        assert not hasattr(c, phantom), "phantom knob leaked: " + phantom
    assert not set(c.OPT_SUMMARY) & {"number_of_steps", "sampler_type", "solver", "num_samples"}


def test_knobs_parse():
    try:
        c = _reload(ORBIT2_AUTOCAST="1", ORBIT2_COMPILE="true", ORBIT2_INPUT_RES_DEG="1.0")
        assert c.AUTOCAST is True
        assert c.COMPILE is True
        # The single-pass point is still reachable from the native default.
        assert c.INPUT_RES_DEG == 1.0
        assert c.OPT_SUMMARY == {"autocast": True, "compile": True}
    finally:
        _reload(ORBIT2_AUTOCAST=None, ORBIT2_COMPILE=None, ORBIT2_INPUT_RES_DEG=None)


def test_toggle_off_forms():
    try:
        c = _reload(ORBIT2_AUTOCAST="0", ORBIT2_COMPILE="off")
        assert c.AUTOCAST is False
        assert c.COMPILE is False
    finally:
        _reload(ORBIT2_AUTOCAST=None, ORBIT2_COMPILE=None)
