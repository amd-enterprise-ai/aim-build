# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Pixel coverage of the tiled path: every output pixel written EXACTLY once.

This is the test that catches an off-by-the-halo window, and it exists because
of how the stitch works. ``tiling.stitch`` writes each tile's *core* by direct
assignment with no blending — the same semantics as upstream's ``stitch_tiles``.
So a wrong halo does **not** produce averaged duplicates or an obvious error: it
produces gaps (pixels no tile ever writes) or double writes (one tile silently
overwriting another's answer), and in both cases the result is a smooth-looking
precipitation field that a human reviewer would accept.

Three independent things are asserted here:

1. **No gaps** — the stitch canvas starts as NaN and no NaN survives.
2. **No double writes** — a write count accumulated independently of ``stitch``
   is exactly 1 on every pixel of the full output grid.
3. **The right core** — each pixel carries the marker of the tile that owns it,
   which fails if a tile's *internal* core window (``*t``) drifts relative to its
   *placement* window (``*r``).

Pure CPU: numpy only, no torch, no model, no GPU.
"""

import numpy as np
import pytest
import tiling

SUPERRES_MAG = 4
# The grids the two profiles serve: the native operating point (0.25 deg, div=4)
# and the CPU profile's single-pass point (1.0 deg, div=1).
GRIDS = [(720, 1440), (180, 360)]


def _windows(nlat, nlon):
    div = tiling.derive_div(nlat, nlon)
    return div, tiling.tile_windows(nlat, nlon, SUPERRES_MAG, div=div)


@pytest.mark.parametrize(("nlat", "nlon"), GRIDS)
def test_input_windows_are_all_one_tile_shape(nlat, nlon):
    """Every tile is cut to the same shape, and it is the shape the model wants."""
    div, windows = _windows(nlat, nlon)
    expected = tiling.tile_shape(div)
    assert len(windows) == div * div
    for w in windows:
        assert w.input_shape() == expected, "tile (v=%d,h=%d) is %r" % (w.vindex, w.hindex, w.input_shape())
        # No window may leave the field — upstream grows the first/last tile
        # inward precisely so this holds.
        assert 0 <= w.yi1 < w.yi2 <= nlat
        assert 0 <= w.xi1 < w.xi2 <= nlon


@pytest.mark.parametrize(("nlat", "nlon"), GRIDS)
def test_every_output_pixel_is_written_exactly_once(nlat, nlon):
    """No gaps and no double writes over the whole output grid."""
    div, windows = _windows(nlat, nlon)
    out_shape = (nlat * SUPERRES_MAG, nlon * SUPERRES_MAG)

    # (a) Write count, accumulated independently of stitch().
    counts = np.zeros(out_shape, dtype="int32")
    for w in windows:
        counts[w.yo1r : w.yo2r, w.xo1r : w.xo2r] += 1
    assert (
        counts.min() == 1 and counts.max() == 1
    ), "coverage is not exactly-once: %d unwritten and %d multiply-written pixels" % (
        int((counts == 0).sum()),
        int((counts > 1).sum()),
    )
    assert int(counts.sum()) == out_shape[0] * out_shape[1]

    # (b) Drive the REAL stitch with per-tile markers on a NaN canvas.
    tile_h, tile_w = tiling.tile_shape(div)
    pieces = [
        (w, np.full((tile_h * SUPERRES_MAG, tile_w * SUPERRES_MAG), float(i), dtype="float32"))
        for i, w in enumerate(windows)
    ]
    stitched = tiling.stitch(out_shape, pieces)
    assert stitched.shape == out_shape
    assert np.isfinite(
        stitched
    ).all(), "%d output pixels were never written — the tile cores do not cover the grid" % int(
        (~np.isfinite(stitched)).sum()
    )

    # (c) Each pixel must carry the marker of the tile that OWNS it.
    owner = np.empty(out_shape, dtype="float32")
    for i, w in enumerate(windows):
        owner[w.yo1r : w.yo2r, w.xo1r : w.xo2r] = float(i)
    assert np.array_equal(stitched, owner)


@pytest.mark.parametrize(("nlat", "nlon"), GRIDS)
def test_core_window_inside_the_tile_matches_its_placement(nlat, nlon):
    """The sub-window taken from a tile must be the size of the hole it fills.

    These are two different coordinate systems (upstream's ``*t`` and ``*r``) and
    nothing but arithmetic keeps them in step, so a halo change that updated one
    and not the other would land here rather than in a silently seamed field.
    """
    div, windows = _windows(nlat, nlon)
    tile_h, tile_w = tiling.tile_shape(div)
    for w in windows:
        assert (w.yo2t - w.yo1t, w.xo2t - w.xo1t) == w.core_shape()
        # ...and it must lie inside the tile's own output extent.
        assert 0 <= w.yo1t < w.yo2t <= tile_h * SUPERRES_MAG
        assert 0 <= w.xo1t < w.xo2t <= tile_w * SUPERRES_MAG
        # The core is exactly the pre-halo block, magnified.
        assert w.core_shape() == (
            nlat // div * SUPERRES_MAG,
            nlon // div * SUPERRES_MAG,
        )


def test_native_tile_is_the_pos_embed_tile():
    """184x368 at patch_size 2 is exactly the checkpoint's 16,928 tokens.

    This is why the native operating point may use the learned position embedding
    UNCHANGED: upstream's interpolate_pos_embed_on_the_fly compares token heights
    and returns pos_embed untouched when they match.
    """
    import model_runner as mr

    div = tiling.derive_div(720, 1440)
    assert div == 4
    tile = tiling.tile_shape(div)
    assert tile == (184, 368) == mr.CKPT_TRAIN_IMG_SIZE
    tokens = (tile[0] // mr.PATCH_SIZE) * (tile[1] // mr.PATCH_SIZE)
    assert tokens == mr.CKPT_POS_EMBED_TOKENS == 16928
    # The halo asymmetry that produces it: 2 rows but 4 columns.
    left, right, top, bottom = tiling.halo_widths(tiling.DEFAULT_OVERLAP)
    assert (top, bottom) == (2, 2) and (left, right) == (4, 4)
    assert tile == (180 + top + bottom, 360 + left + right)


def test_non_decomposing_grids_fail_loudly():
    """div is derived, not configured — a grid that does not factorise must raise."""
    assert tiling.derive_div(720, 1440) == 4
    assert tiling.derive_div(180, 360) == 1
    for bad in [(90, 180), (721, 1440), (720, 1441), (360, 1440), (0, 0)]:
        with pytest.raises(ValueError):
            tiling.derive_div(*bad)


def test_stitch_rejects_a_tile_whose_core_is_the_wrong_size():
    """A mis-sized tile output is an error, never a silent partial write."""
    div, windows = _windows(720, 1440)
    tile_h, tile_w = tiling.tile_shape(div)
    bad = np.zeros((tile_h * SUPERRES_MAG, tile_w * SUPERRES_MAG - 8), dtype="float32")
    with pytest.raises(ValueError, match="halo arithmetic"):
        tiling.stitch((2880, 5760), [(windows[0], bad)])


def test_stitch_preserves_leading_axes():
    """The served path stitches a (variables, lat, lon) stack, not a bare map."""
    div, windows = _windows(180, 360)
    tile_h, tile_w = tiling.tile_shape(div)
    pieces = [(w, np.ones((2, tile_h * SUPERRES_MAG, tile_w * SUPERRES_MAG), dtype="float32")) for w in windows]
    stitched = tiling.stitch((720, 1440), pieces)
    assert stitched.shape == (2, 720, 1440)
    assert np.isfinite(stitched).all()
