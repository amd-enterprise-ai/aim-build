# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""The published checkpoint's actual layout, pinned.

Two facts about `global_9.5m_precipitation.ckpt` cost a GPU smoke failure each
time they are guessed wrong, and neither is visible from the model card:

1. It is **not** a Lightning checkpoint. Its top-level keys are
   ``{epoch, model_state_dict, optimizer_state_dict, scheduler_state_dict}``,
   and the 145 parameter names under ``model_state_dict`` carry no wrapper
   prefix. Reading ``state_dict`` finds nothing and silently yields a
   4-key dict, which surfaces as "does not cover 145 model parameters".
2. Its ``pos_embed`` holds 16,928 tokens, not the 259,200 a 720x1440 global
   input implies, because the fine-tune was trained with TILES on. The model
   must therefore be constructed at the TILE size or the parameter shapes
   disagree.

These tests run on CPU with no torch: they exercise the pure-Python key
selection and tile arithmetic against tiny stand-ins.
"""

import model_runner as mr
import numpy as np
import pytest


class _FakeTensor:
    """Just enough of a tensor for the shape-only code paths."""

    def __init__(self, shape):
        self.shape = tuple(shape)


def _state(tokens=16928, embed=256):
    return {
        "pos_embed": _FakeTensor((1, tokens, embed)),
        "var_embed": _FakeTensor((1, 23, embed)),
    }


def test_state_dict_keys_are_tried_in_published_order():
    """model_state_dict is tried before state_dict, and both are accepted."""
    assert mr.CKPT_STATE_KEYS[0] == "model_state_dict"
    assert "state_dict" in mr.CKPT_STATE_KEYS


def test_tile_size_is_derived_from_pos_embed_not_from_the_global_grid():
    """16,928 tokens decode to a 184x368 tile, matching upstream's 1:2 rule."""
    assert mr.CKPT_POS_EMBED_TOKENS == 16928
    assert mr.Orbit2Runner._ckpt_img_size(_state()) == mr.CKPT_TRAIN_IMG_SIZE
    assert mr.CKPT_TRAIN_IMG_SIZE == (184, 368)

    # The derivation must agree with interpolate_pos_embed_on_the_fly's own
    # arithmetic: orig_h = sqrt(tokens / 2), orig_w = 2 * orig_h.
    h, w = mr.CKPT_TRAIN_IMG_SIZE
    tokens = (h // mr.PATCH_SIZE) * (w // mr.PATCH_SIZE)
    assert tokens == mr.CKPT_POS_EMBED_TOKENS
    assert w == 2 * h


def test_tile_size_is_not_the_global_grid():
    """Guard the exact mistake that failed the first GPU smoke."""
    global_tokens = (720 // mr.PATCH_SIZE) * (1440 // mr.PATCH_SIZE)
    assert global_tokens == 259200
    assert mr.CKPT_TRAIN_IMG_SIZE != (720, 1440)
    assert mr.Orbit2Runner._ckpt_img_size(_state(tokens=global_tokens)) == (720, 1440)


def test_odd_pos_embed_token_count_is_rejected_not_rounded():
    """A token count that is not 2*h^2 cannot be decoded, so it must raise."""
    with pytest.raises(RuntimeError, match="1:2 grid"):
        mr.Orbit2Runner._ckpt_img_size(_state(tokens=16929))


def test_var_embed_width_matches_the_declared_input_variable_count():
    """The checkpoint's var_embed is (1, 23, embed_dim) — the 23-name contract."""
    assert _state()["var_embed"].shape[1] == len(mr.IN_VARIABLES) == 23


def test_head_width_matches_the_superres_contract():
    """head's last Linear emits out_channels * (superres_mag * patch_size)^2."""
    expected = len(mr.OUT_VARIABLES) * (mr.SUPERRES_MAG * mr.PATCH_SIZE) ** 2
    assert expected == 64


def test_served_grids_need_pos_embed_interpolation():
    """Every profile default lands on a token grid unequal to the tile's.

    Upstream only interpolates when the HEIGHT differs, so a served grid whose
    height in tokens happened to equal 92 would silently reuse the tile's
    pos_embed with the wrong width. Neither profile default does that.
    """
    tile_h_tokens = mr.CKPT_TRAIN_IMG_SIZE[0] // mr.PATCH_SIZE
    assert tile_h_tokens == 92
    for res_deg in (2.0, 1.0, 0.25):
        lat, lon = mr.model_grid(res_deg)
        assert isinstance(lat, np.ndarray) and isinstance(lon, np.ndarray)
        assert lat.size // mr.PATCH_SIZE != tile_h_tokens, (
            "served grid at %s deg has the tile's token height; pos_embed would not " "be interpolated" % res_deg
        )
