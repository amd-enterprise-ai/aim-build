# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Seam continuity of the tiled path, on an analytic field.

The coverage test proves every output pixel is written exactly once. That is not
enough: a window can be exactly-once and still be *shifted*, which puts the right
number of pixels in the wrong place. What catches that is continuity.

The idea is to push a field whose smoothness is known **by construction** through
the same decomposition + stitch the service uses, with a stand-in operator that
behaves like the model in the one respect that matters here — it is LOCAL, i.e.
each output pixel depends only on input pixels within a small neighbourhood. The
halo exists precisely so that a tile's core can be computed without seeing
outside the tile. If the halo arithmetic is right, the stitched result is
identical to applying the operator to the whole field at once, and therefore as
smooth as the input. If it is wrong, the error shows up as a discontinuity at a
tile boundary — which is exactly the failure the direct-assignment stitch cannot
detect on its own.

Two quantitative assertions, no eyeballing:

* **Reference equality** — stitched == globally-applied operator, to float32
  precision.
* **Seam jump** — the largest absolute first difference measured ACROSS an
  internal tile boundary is no larger than the largest one measured strictly
  INSIDE the tiles. A geometry bug makes the seam jump the largest gradient in
  the field by orders of magnitude.

Pure CPU: numpy only, no torch, no model, no GPU.
"""

import numpy as np
import pytest
import tiling

SUPERRES_MAG = 4
SMOOTH_PASSES = 3  # receptive field: 3 fine pixels each way, well inside an 8-px halo


def analytic_field(nlat, nlon):
    """A smooth, bounded, non-separable analytic function on the input grid.

    Deliberately varies fast enough in longitude that a misplaced tile is a large
    error, but is continuous and differentiable everywhere, so every gradient in
    the exact result is bounded.
    """
    lat = np.linspace(-90.0, 90.0, nlat, endpoint=False)
    lon = np.linspace(0.0, 360.0, nlon, endpoint=False)
    la, lo = np.meshgrid(np.deg2rad(lat), np.deg2rad(lon), indexing="ij")
    return (np.sin(3.0 * lo) * np.cos(2.0 * la) + 0.5 * np.cos(5.0 * lo + 2.0 * la)).astype("float64")


def _smooth(a):
    """One 3-point separable smoothing pass with edge replication."""
    p = np.pad(a, ((1, 1), (1, 1)), mode="edge")
    return (p[:-2, 1:-1] + p[2:, 1:-1] + p[1:-1, :-2] + p[1:-1, 2:] + 4.0 * p[1:-1, 1:-1]) / 8.0


def local_operator(a):
    """A LOCAL 4x upscaler standing in for the model.

    Nearest-neighbour magnification followed by a few bounded smoothing passes.
    Its receptive field is ``SMOOTH_PASSES`` fine pixels, i.e. one coarse pixel —
    far inside the 2-row / 4-column halo, so a tile can compute its own core
    exactly. That is the property the real model relies on too; the halo would be
    pointless otherwise.
    """
    out = np.repeat(np.repeat(a, SUPERRES_MAG, axis=0), SUPERRES_MAG, axis=1)
    for _ in range(SMOOTH_PASSES):
        out = _smooth(out)
    return out


def _through_tiles(field):
    nlat, nlon = field.shape
    div = tiling.derive_div(nlat, nlon)
    windows = tiling.tile_windows(nlat, nlon, SUPERRES_MAG, div=div)
    pieces = [(w, local_operator(field[w.yi1 : w.yi2, w.xi1 : w.xi2])) for w in windows]
    return div, tiling.stitch((nlat * SUPERRES_MAG, nlon * SUPERRES_MAG), pieces, dtype="float64")


def _seam_report(stitched, div, core_h, core_w):
    """Max |first difference| across internal seams vs strictly inside tiles."""
    seam_rows = [core_h * k for k in range(1, div)]
    seam_cols = [core_w * k for k in range(1, div)]

    dy = np.abs(np.diff(stitched, axis=0))  # dy[i] spans rows i -> i+1
    dx = np.abs(np.diff(stitched, axis=1))
    seam_dy = np.array([dy[r - 1].max() for r in seam_rows]) if seam_rows else np.array([0.0])
    seam_dx = np.array([dx[:, c - 1].max() for c in seam_cols]) if seam_cols else np.array([0.0])

    interior_dy = np.delete(dy, [r - 1 for r in seam_rows], axis=0)
    interior_dx = np.delete(dx, [c - 1 for c in seam_cols], axis=1)
    return {
        "seam_dy_max": float(seam_dy.max()),
        "seam_dx_max": float(seam_dx.max()),
        "interior_dy_max": float(interior_dy.max()),
        "interior_dx_max": float(interior_dx.max()),
    }


def test_tiled_path_reproduces_the_global_operator_exactly():
    """Stitched == the same local operator applied to the whole field at once."""
    field = analytic_field(720, 1440)
    div, stitched = _through_tiles(field)
    assert div == 4
    reference = local_operator(field)
    assert stitched.shape == reference.shape == (2880, 5760)

    err = np.abs(stitched - reference)
    scale = float(np.abs(reference).max())
    assert scale > 0.1, "the analytic field is degenerate; the test would prove nothing"
    assert float(err.max()) <= 1e-12 * scale, (
        "tiled path diverges from the global operator: max abs error %.3e on a field of "
        "scale %.3f (%d pixels above 1e-12 relative)" % (float(err.max()), scale, int((err > 1e-12 * scale).sum()))
    )


def test_no_discontinuity_at_any_internal_tile_boundary():
    """Seam gradients must not exceed the field's own interior gradients."""
    field = analytic_field(720, 1440)
    div, stitched = _through_tiles(field)
    core_h = 720 // div * SUPERRES_MAG
    core_w = 1440 // div * SUPERRES_MAG
    r = _seam_report(stitched, div, core_h, core_w)

    assert r["seam_dy_max"] <= r["interior_dy_max"], (
        "latitude seam discontinuity: max |d/dy| across a tile boundary is %.3e but the "
        "largest interior gradient is only %.3e" % (r["seam_dy_max"], r["interior_dy_max"])
    )
    assert r["seam_dx_max"] <= r["interior_dx_max"], (
        "longitude seam discontinuity: max |d/dx| across a tile boundary is %.3e but the "
        "largest interior gradient is only %.3e" % (r["seam_dx_max"], r["interior_dx_max"])
    )


def test_a_deliberately_wrong_halo_is_detected():
    """Negative control: the seam metric must actually FAIL on a broken geometry.

    Without this, a seam test that passes proves nothing — it could be measuring a
    quantity that is small no matter what. Here the longitude halo is halved
    (4 -> 2 columns), which is exactly the kind of error the doubled-for-aspect-
    ratio rule invites, and the tile cores end up cut from the wrong place.
    """
    field = analytic_field(720, 1440)
    div = 4
    windows = tiling.tile_windows(720, 1440, SUPERRES_MAG, div=div)
    broken = []
    for w in windows:
        # Shift the input window by the halo we "forgot", keeping it in range.
        shift = 0 if w.hindex == 0 else 2
        x1, x2 = w.xi1 + shift, w.xi2 + shift
        if x2 > 1440:
            x1, x2 = x1 - shift, x2 - shift
        broken.append((w, local_operator(field[w.yi1 : w.yi2, x1:x2])))
    stitched = tiling.stitch((2880, 5760), broken, dtype="float64")

    r = _seam_report(stitched, div, 720 // div * SUPERRES_MAG, 1440 // div * SUPERRES_MAG)
    assert r["seam_dx_max"] > r["interior_dx_max"], (
        "the seam metric did not notice a halved longitude halo — it is not measuring "
        "what it claims (seam %.3e vs interior %.3e)" % (r["seam_dx_max"], r["interior_dx_max"])
    )


def test_single_pass_point_has_no_internal_seams():
    """At 1.0 deg there is one tile, so the tiled path is the identity on geometry."""
    field = analytic_field(180, 360)
    div, stitched = _through_tiles(field)
    assert div == 1
    reference = local_operator(field)
    assert stitched.shape == (720, 1440)
    assert np.allclose(stitched, reference, rtol=0, atol=1e-12)


@pytest.mark.parametrize("nlat", [720, 180])
def test_analytic_field_is_actually_smooth(nlat):
    """Guard the premise: the input's own gradients are bounded and small."""
    field = analytic_field(nlat, nlat * 2)
    dy = np.abs(np.diff(field, axis=0)).max()
    dx = np.abs(np.diff(field, axis=1)).max()
    span = float(field.max() - field.min())
    assert span > 1.0
    assert dy < 0.2 * span and dx < 0.2 * span
