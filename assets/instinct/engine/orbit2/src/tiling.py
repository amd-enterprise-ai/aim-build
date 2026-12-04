# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Tile decomposition and stitching for ORBIT-2's native operating point.

The published global fine-tune was trained **tile-wise**: its own config
(``global_9.5m_precipitation.yaml``) declares ``tiling: {do_tiling: True, div: 4,
overlap: 4}`` over a 0.25 deg input, and its ``pos_embed`` carries 16,928 tokens
— one tile, not the globe. Serving that checkpoint at its native point therefore
means cutting the 720x1440 input into 16 overlapping 184x368 tiles, running one
forward per tile, and writing each tile's *core* back into the 2880x5760 output.

Source of truth
---------------
The geometry below is upstream's ``TileProcessor``
(``climate_learn/utils/visualize.py``), reproduced exactly. Upstream carries a
*second*, independent implementation of the same arithmetic —
``calculate_tile_bounds`` in ``climate_learn/data/iterdataset.py`` — which is used
by the training data loader. The two can drift. ``TileProcessor`` is the source of
truth for this served path because it is the one that also produces the
placement windows a stitch needs; ``calculate_tile_bounds`` is cross-checked
against it in ``app/tests/unit/test_tiling_upstream_parity.py``.

Why this is a reimplementation rather than an import
----------------------------------------------------
Upstream's own code is **not modified** — but it is also not importable here.
``TileProcessor`` and ``stitch_tiles`` live in ``climate_learn.utils.visualize``,
whose module scope imports ``matplotlib``, ``skimage``, ``scipy`` and ``torch``;
``calculate_tile_bounds`` lives in a module that imports ``torch``. The two
mandated tile tests are pure-CPU and must run in the host pre-gate, where none of
those are installed. Separately, upstream's ``stitch_tiles`` is hard-wired to a
single 2-D field and a fixed ``{input, prediction, ground_truth}`` dict, which is
not the shape the served path produces. So the arithmetic is reproduced here, in
the AIM's own source, and pinned to upstream by an exact parity test.

Halo asymmetry
--------------
``overlap`` is split by upstream as: even overlap -> ``top = bottom = overlap//2``
and ``left = right = (overlap//2)*2``. The longitude halo is **doubled** for the
2:1 lon:lat aspect ratio of a global grid. At ``overlap=4`` that is 2 rows top and
bottom but 4 columns left and right, which is why a 180x360 core becomes a
184x368 tile and not a 184x364.

Stitching is by **direct assignment of each tile's core**, exactly as upstream's
``stitch_tiles`` does — there is no blending, no feathering and no averaging.
Cores are disjoint and tile the output exactly, so a halo arithmetic error
produces gaps or double writes rather than a numerically softened seam. That is
what ``test_tiling_coverage.py`` exists to catch.
"""

# Core tile size in the input grid. This is not a free parameter: it is what
# makes the halo'd tile 184x368, which is exactly the 16,928-token pos_embed the
# checkpoint carries.
CORE_LAT = 180
CORE_LON = 360
# Upstream's tiling.overlap for this fine-tune.
DEFAULT_OVERLAP = 4


def halo_widths(overlap):
    """Upstream's overlap split — ``(left, right, top, bottom)``.

    Verbatim from ``TileProcessor.__init__`` (and from
    ``iterdataset.calculate_tile_overlap``, which agrees). The horizontal halo
    is twice the vertical one because a global lat/lon grid is 2:1 in lon:lat.
    """
    if overlap % 2 == 0:
        top = bottom = overlap // 2
        left = right = overlap // 2 * 2
    else:
        left = overlap // 2 * 2
        right = (overlap // 2 + 1) * 2
        top = overlap // 2
        bottom = overlap // 2 + 1
    return left, right, top, bottom


def derive_div(nlat, nlon):
    """Number of tiles per dimension implied by an input grid.

    A servable ORBIT-2 grid is ``div*180`` by ``div*360`` — the core tile is one
    180x360 block and the grid is an integer number of them in each direction.
    ``720x1440`` therefore yields ``div = 4`` and ``180x360`` yields ``div = 1``
    (one untiled full-field pass). Anything that does not decompose exactly is a
    hard error: silently rounding would serve a different field than the caller
    asked for, and the pos_embed contract would no longer hold.
    """
    if nlat <= 0 or nlon <= 0:
        raise ValueError("input grid must be positive, got %dx%d" % (nlat, nlon))
    if nlat % CORE_LAT or nlon % CORE_LON:
        raise ValueError(
            "input grid %dx%d does not decompose into %dx%d tile cores: a servable "
            "ORBIT-2 grid is div*%d by div*%d for integer div >= 1 (e.g. 180x360 at "
            "1.0 deg, 720x1440 at 0.25 deg)" % (nlat, nlon, CORE_LAT, CORE_LON, CORE_LAT, CORE_LON)
        )
    div_lat = nlat // CORE_LAT
    div_lon = nlon // CORE_LON
    if div_lat != div_lon:
        raise ValueError(
            "input grid %dx%d implies div=%d in latitude but div=%d in longitude — "
            "ORBIT-2 tiles a 2:1 global grid squarely, so the two must agree" % (nlat, nlon, div_lat, div_lon)
        )
    return div_lat


def tile_shape(div, overlap=DEFAULT_OVERLAP):
    """Pixel shape of one halo'd input tile, ``(height, width)``.

    ``div == 1`` is upstream's untiled case: the tile *is* the whole field, with
    no halo at all.
    """
    if div == 1:
        return (CORE_LAT, CORE_LON)
    left, right, top, bottom = halo_widths(overlap)
    return (CORE_LAT + top + bottom, CORE_LON + left + right)


class TileWindow:
    """One tile's three coordinate systems, named as upstream names them.

    * ``yi1:yi2, xi1:xi2`` — where to cut this tile out of the global INPUT
      (upstream's ``yi1..xi2``, after the overlap adjustment).
    * ``yo1t:yo2t, xo1t:xo2t`` — which sub-window of this tile's OUTPUT is its
      core (upstream's ``*t`` "tile internal" coordinates).
    * ``yo1r:yo2r, xo1r:xo2r`` — where that core lands in the global OUTPUT
      (upstream's ``*r`` "result" coordinates, which are the pre-halo base
      coordinates and therefore disjoint across tiles).
    """

    __slots__ = (
        "vindex",
        "hindex",
        "mag",
        "yi1",
        "yi2",
        "xi1",
        "xi2",
        "yo1t",
        "yo2t",
        "xo1t",
        "xo2t",
        "yo1r",
        "yo2r",
        "xo1r",
        "xo2r",
    )

    def __init__(self, **kwargs):
        for key in self.__slots__:
            setattr(self, key, kwargs[key])

    def input_shape(self):
        return (self.yi2 - self.yi1, self.xi2 - self.xi1)

    def core_shape(self):
        return (self.yo2r - self.yo1r, self.xo2r - self.xo1r)

    def tile_output_shape(self):
        """What the model must return for this tile: the input window, magnified."""
        return ((self.yi2 - self.yi1) * self.mag, (self.xi2 - self.xi1) * self.mag)

    def __repr__(self):  # pragma: no cover - diagnostics only
        return "TileWindow(v=%d, h=%d, in=[%d:%d, %d:%d], core=[%d:%d, %d:%d])" % (
            self.vindex,
            self.hindex,
            self.yi1,
            self.yi2,
            self.xi1,
            self.xi2,
            self.yo1r,
            self.yo2r,
            self.xo1r,
            self.xo2r,
        )


def tile_windows(nlat, nlon, superres_mag, div=None, overlap=DEFAULT_OVERLAP):
    """Every tile window for a ``nlat x nlon`` input, in ``(vindex, hindex)`` order.

    Mirrors ``TileProcessor.get_tile_coordinates`` for every ``(hindex, vindex)``
    pair, including its ``div == 1`` early return (full field, no halo, no
    adjustment — the branch that keeps the 1.0 deg single-pass point selectable).
    """
    if div is None:
        div = derive_div(nlat, nlon)
    yout, xout = nlat * superres_mag, nlon * superres_mag
    vmul = hmul = superres_mag

    if div == 1:
        return [
            TileWindow(
                vindex=0,
                hindex=0,
                mag=superres_mag,
                yi1=0,
                yi2=nlat,
                xi1=0,
                xi2=nlon,
                yo1t=0,
                yo2t=yout,
                xo1t=0,
                xo2t=xout,
                yo1r=0,
                yo2r=yout,
                xo1r=0,
                xo2r=xout,
            )
        ]

    left, right, top, bottom = halo_widths(overlap)
    ycore, xcore = nlat // div, nlon // div
    yocore, xocore = yout // div, xout // div

    windows = []
    for vindex in range(div):
        for hindex in range(div):
            # Base (pre-halo) coordinates. These are also the RESULT coordinates:
            # upstream never adjusts *r, which is precisely why the cores are
            # disjoint and cover the output exactly once.
            xi1, xi2 = xcore * hindex, xcore * (hindex + 1)
            yi1, yi2 = ycore * vindex, ycore * (vindex + 1)
            xo1r, xo2r = xocore * hindex, xocore * (hindex + 1)
            yo1r, yo2r = yocore * vindex, yocore * (vindex + 1)

            # Overlap adjustment on the INPUT window only. The first/last tile in
            # a dimension grows inward instead of outward, so every tile has the
            # same shape and no window leaves the field.
            if hindex == 0:
                xi2 += left
            else:
                xi1 -= left
            if hindex == div - 1:
                xi1 -= right
            else:
                xi2 += right

            if vindex == 0:
                yi2 += top
            else:
                yi1 -= top
            if vindex == div - 1:
                yi1 -= bottom
            else:
                yi2 += bottom

            # Which part of this tile's OUTPUT is the core. Interior tiles carry
            # a full halo on the leading side; the last tile carries both halos
            # there because its window grew inward.
            if hindex == 0:
                xo1t = 0
            elif hindex == div - 1:
                xo1t = (left + right) * hmul
            else:
                xo1t = left * hmul
            if vindex == 0:
                yo1t = 0
            elif vindex == div - 1:
                yo1t = (top + bottom) * vmul
            else:
                yo1t = top * vmul

            windows.append(
                TileWindow(
                    vindex=vindex,
                    hindex=hindex,
                    mag=superres_mag,
                    yi1=yi1,
                    yi2=yi2,
                    xi1=xi1,
                    xi2=xi2,
                    yo1t=yo1t,
                    yo2t=yo1t + yocore,
                    xo1t=xo1t,
                    xo2t=xo1t + xocore,
                    yo1r=yo1r,
                    yo2r=yo2r,
                    xo1r=xo1r,
                    xo2r=xo2r,
                )
            )
    return windows


def stitch(out_shape, pieces, dtype="float32", fill=None):
    """Assemble tile outputs into one field by direct assignment of each core.

    ``pieces`` is an iterable of ``(window, tile_output)`` where ``tile_output``
    is ``(..., tile_h*mag, tile_w*mag)`` — any leading axes (e.g. an output
    variable axis) are preserved. ``out_shape`` is the trailing 2-D shape of the
    result.

    No blending: this is upstream's ``stitch_tiles`` semantics. ``fill`` defaults
    to NaN so an unwritten pixel is detectable rather than a plausible zero.
    """
    import numpy as np  # noqa: PLC0415

    pieces = list(pieces)
    if not pieces:
        raise ValueError("stitch() needs at least one (window, tile) pair")
    lead = np.asarray(pieces[0][1]).shape[:-2]
    canvas = np.full(tuple(lead) + tuple(out_shape), np.nan if fill is None else fill, dtype=dtype)
    for window, tile in pieces:
        tile = np.asarray(tile)
        if tile.shape[:-2] != lead:
            raise ValueError("tile leading shape %r differs from %r" % (tile.shape[:-2], lead))
        # Check the WHOLE tile, not just the slice: a numpy slice of a too-small
        # array silently returns fewer rows, so validating only the core would
        # miss a short tile wherever the core does not touch the far edge.
        if tile.shape[-2:] != window.tile_output_shape():
            raise ValueError(
                "tile (v=%d,h=%d) output is %r but its input window %r at %dx "
                "magnification requires %r — the halo arithmetic and the tile output disagree"
                % (
                    window.vindex,
                    window.hindex,
                    tile.shape[-2:],
                    window.input_shape(),
                    window.mag,
                    window.tile_output_shape(),
                )
            )
        core = tile[..., window.yo1t : window.yo2t, window.xo1t : window.xo2t]
        if core.shape[-2:] != window.core_shape():
            raise ValueError(
                "tile (v=%d,h=%d) core is %r but its placement window is %r — the "
                "halo arithmetic and the tile output disagree"
                % (window.vindex, window.hindex, core.shape[-2:], window.core_shape())
            )
        canvas[..., window.yo1r : window.yo2r, window.xo1r : window.xo2r] = core
    return canvas
