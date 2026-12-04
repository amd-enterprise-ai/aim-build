# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Synthetic grid builders for the non-global weather sub-families.

Copied into ``app/src/`` (like ``data_utils.py``) and imported by the model
runner of a regional or downscaling AIM. Which lib module the runner imports is
what selects the sub-family — the global forecaster keeps using
``data_utils.make_synthetic_sample`` (regular lat/lon + pressure levels); a
regional or downscaling leaf imports the matching builder here instead. This
module owns only the *inputs*: it does not write NetCDF — the runner still uses
``data_utils.save_netcdf`` (grid-agnostic) for the output, so the uniform
``/v1/inference`` envelope is unchanged.

Two builders plus a shared coordinate helper, each deterministic and finite so a
build-smoke exercises real serving wiring without a dataset download or an
earth2studio data source:

  * ``make_curvilinear_latlon`` — 2-D ``(lat, lon)`` for a projected/curvilinear
    regional grid (e.g. an HRRR Lambert-conformal sub-grid). Genuinely
    curvilinear (lat varies along x, lon along y), not a regular grid stored as
    2-D.
  * ``make_regional_sample`` — regional convection-allowing sample: the
    high-res model *state* PLUS a matching coarse-global *conditioning* tensor
    (already on the high-res grid, as the model regrids it internally) PLUS
    static invariants. A model whose forward needs a second (conditioning)
    input builds all three here.
  * ``make_downscale_pair`` — a coarse-in / fine-out downscaling pair. The
    coarse input is a regular (1-D) lat/lon grid; the fine output is 2-D
    curvilinear and carries the ensemble ``sample`` dimension. Input and output
    variable sets are independent (a downscaler's outputs are not its inputs).

numpy is imported lazily so ``import grids`` stays cheap for the CPU unit tier.
"""


def make_curvilinear_latlon(ny, nx, lat_range=(21.14, 52.62), lon_range=(-134.10, -60.92), skew=0.06):
    """Return 2-D ``(lat, lon)`` arrays of shape ``(ny, nx)`` for a curvilinear grid.

    The defaults span a CONUS-like box (the StormCast HRRR sub-grid region); any
    projected regional grid passes its own ranges. A small ``skew`` makes lat
    vary along the x-axis and lon along the y-axis, so the result is a true
    curvilinear grid — not a rectilinear grid accidentally stored as 2-D, which
    some downscalers reject.
    """
    import numpy as np  # noqa: PLC0415

    y = np.linspace(0.0, 1.0, ny)
    x = np.linspace(0.0, 1.0, nx)
    xx, yy = np.meshgrid(x, y)  # (ny, nx)
    lat0, lat1 = lat_range
    lon0, lon1 = lon_range
    lat2d = lat0 + (lat1 - lat0) * (yy + skew * (xx - 0.5))
    lon2d = lon0 + (lon1 - lon0) * (xx + skew * (yy - 0.5))
    return lat2d.astype("float64"), lon2d.astype("float64")


def _finite_field(shape, seed, dtype, amp=0.01):
    """A smooth, finite, deterministic field: a row cosine plus bounded noise.

    Mirrors ``data_utils.make_synthetic_sample`` — physical realism is not the
    point; this just exercises the serving wiring with values that are finite
    for a given ``seed``.
    """
    import numpy as np  # noqa: PLC0415

    rng = np.random.default_rng(seed)
    ny, nx = shape[-2], shape[-1]
    base = np.cos(np.linspace(-1.0, 1.0, ny))[:, None] * np.ones((ny, nx))
    field = np.broadcast_to(base, shape).copy()
    return (field + rng.standard_normal(shape) * amp).astype(dtype)


def make_regional_sample(
    state_vars,
    conditioning_vars,
    invariant_vars,
    ny=512,
    nx=640,
    history=1,
    seed=0,
    dtype="float32",
):
    """Build a synthetic regional convection-allowing sample.

    Returns ``(state, conditioning, invariants, coords)``:

      * ``state``        — ``{var: ndarray (history, ny, nx)}`` high-res model
        state (e.g. HRRR hybrid-level + surface fields, plus a radar channel).
      * ``conditioning`` — ``{var: ndarray (history, ny, nx)}`` coarse-global
        conditioning already regridded onto the high-res grid (the model
        interpolates its coarse conditioning to the fine grid internally, so the
        synthetic conditioning is built at the fine resolution for the low-level
        forward).
      * ``invariants``   — ``{var: ndarray (ny, nx)}`` static fields
        (land-sea mask, orography).
      * ``coords``       — ``{"hrrr_y", "hrrr_x", "lat", "lon"}`` where ``lat`` /
        ``lon`` are 2-D ``(("hrrr_y","hrrr_x"), arr)`` curvilinear coordinates
        ready for ``data_utils.save_netcdf``.

    The runner stacks the per-variable arrays into the model's channel order and
    feeds ``state`` + ``conditioning`` (+ invariants) straight to the model's
    low-level forward, bypassing the earth2studio conditioning data source.
    """
    import numpy as np  # noqa: PLC0415

    state = {v: _finite_field((history, ny, nx), seed + i, dtype) for i, v in enumerate(state_vars)}
    conditioning = {
        v: _finite_field((history, ny, nx), seed + 1000 + i, dtype) for i, v in enumerate(conditioning_vars)
    }
    invariants = {v: _finite_field((ny, nx), seed + 2000 + i, dtype) for i, v in enumerate(invariant_vars)}

    lat2d, lon2d = make_curvilinear_latlon(ny, nx)
    coords = {
        "hrrr_y": np.arange(ny),
        "hrrr_x": np.arange(nx),
        "lat": (("hrrr_y", "hrrr_x"), lat2d),
        "lon": (("hrrr_y", "hrrr_x"), lon2d),
    }
    return state, conditioning, invariants, coords


def make_downscale_pair(
    input_vars,
    output_vars,
    in_ny=36,
    in_nx=40,
    out_ny=448,
    out_nx=448,
    num_samples=1,
    seed=0,
    dtype="float32",
):
    """Build a synthetic coarse-in / fine-out downscaling pair.

    Returns ``(coarse, coarse_coords, fine, fine_coords)``:

      * ``coarse``        — ``{var: ndarray (in_ny, in_nx)}`` coarse-resolution
        input on a regular lat/lon grid.
      * ``coarse_coords`` — ``{"lat": 1-D, "lon": 1-D}`` both strictly
        INCREASING (south→north, west→east): diagnostic downscalers commonly
        require a monotonically-increasing regular input grid, the opposite of
        the ERA5 north→south convention the global builder uses.
      * ``fine``          — ``{var: ndarray (num_samples, out_ny, out_nx)}``
        high-res output carrying the ensemble ``sample`` dimension. The output
        variable set is independent of the input set.
      * ``fine_coords``   — ``{"sample", "y", "x", "lat", "lon"}`` where ``lat``
        / ``lon`` are 2-D ``(("y","x"), arr)`` curvilinear output coordinates.

    ``num_samples`` is the ensemble knob: it only widens the ``sample`` axis of
    the output. There is no roll-out — a downscaler emits a single instantaneous
    map (per sample), so a ``forecast_steps`` request field is ignored.
    """
    import numpy as np  # noqa: PLC0415

    coarse = {v: _finite_field((in_ny, in_nx), seed + i, dtype) for i, v in enumerate(input_vars)}
    coarse_coords = {
        "lat": np.linspace(21.0, 25.0, in_ny),  # ascending south -> north
        "lon": np.linspace(116.0, 126.0, in_nx),  # ascending west -> east
    }

    n = max(1, int(num_samples))
    fine = {v: _finite_field((n, out_ny, out_nx), seed + 3000 + i, dtype) for i, v in enumerate(output_vars)}
    lat2d, lon2d = make_curvilinear_latlon(out_ny, out_nx, lat_range=(21.0, 25.5), lon_range=(115.5, 126.5))
    fine_coords = {
        "sample": np.arange(n),
        "y": np.arange(out_ny),
        "x": np.arange(out_nx),
        "lat": (("y", "x"), lat2d),
        "lon": (("y", "x"), lon2d),
    }
    return coarse, coarse_coords, fine, fine_coords
