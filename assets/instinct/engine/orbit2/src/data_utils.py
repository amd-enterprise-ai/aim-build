# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Synthetic input and NetCDF output helpers for weather-forecasting AIMs.

Used by the model runner:

  * ``make_synthetic_sample`` — build a deterministic, finite synthetic input
    from the variables you pass in. This is the single source of build-time
    input: no ERA5 download and no API key. The model runner converts these
    plain numpy arrays into its framework tensors (torch / jax / onnx). Real
    ERA5 data is the user's later step.
  * ``save_netcdf`` — write a forecast to a NetCDF file and report its
    structure for the uniform ``/v1/inference`` envelope.
  * ``contained_output_dir`` — reject caller paths outside approved roots
    lexically first, then again after following existing symlinks.
  * ``prune_output_files`` — keep only the newest downscaled fields in an
    output directory.

numpy + xarray are imported lazily so ``import data_utils`` stays cheap for the
CPU unit tier.
"""

import os

from errors import BadRequest

OUTPUT_PREFIX = "downscaled_"

# WeatherBench / ERA5 standard 13 pressure levels (hPa). A model with a
# different set passes its own ``levels``.
DEFAULT_PRESSURE_LEVELS = (
    50,
    100,
    150,
    200,
    250,
    300,
    400,
    500,
    600,
    700,
    850,
    925,
    1000,
)


def _is_under(path, root):
    try:
        return os.path.commonpath((path, root)) == root
    except ValueError:
        return False


def contained_output_dir(output_dir="", default_output_dir=""):
    """Resolve an output directory contained by the default or AIM data root.

    Lexical normalization runs before filesystem inspection, preventing a
    rejected caller path from probing the host. Paths that pass that gate are
    checked again after following existing symlinks, and the resolved path is
    returned so the write goes to the directory that was checked.
    """

    def normalize(path):
        normalized = os.path.normpath(path)
        return normalized if os.path.isabs(normalized) else os.path.abspath(normalized)

    default = normalize(default_output_dir or "/tmp/orbit2/output")
    roots = [default]
    if os.environ.get("AIM_DATA_DIR"):
        roots.append(normalize(os.environ["AIM_DATA_DIR"]))

    requested = output_dir or default
    if not os.path.isabs(requested):
        requested = os.path.join(default, requested)
    resolved = normalize(requested)

    if not any(_is_under(resolved, root) for root in roots):
        raise BadRequest("output_dir %r is outside allowed roots %s" % (output_dir, roots))

    real_requested = os.path.realpath(resolved)
    real_roots = [os.path.realpath(root) for root in roots]
    if not any(_is_under(real_requested, root) for root in real_roots):
        raise BadRequest("output_dir %r is outside allowed roots %s" % (output_dir, roots))
    return real_requested


def prune_output_files(directory, keep, protect_path):
    """Delete older ``downscaled_*.nc`` files, always retaining ``protect_path``.

    ``keep`` is how many output files may remain, including the file just
    written. Newest mtime wins, with the filename as a tie-break (names are
    ``downscaled_<ns>.nc``). A non-positive ``keep`` still retains ``protect_path``.
    """
    if not directory or not os.path.isdir(directory):
        return
    names = [name for name in os.listdir(directory) if name.startswith(OUTPUT_PREFIX) and name.endswith(".nc")]

    def _rank(name):
        try:
            mtime = os.path.getmtime(os.path.join(directory, name))
        except OSError:
            mtime = 0
        return (mtime, name)

    ranked = sorted(names, key=_rank, reverse=True)
    retain = set(ranked[: max(int(keep), 0)])
    if protect_path:
        retain.add(os.path.basename(protect_path))
    for name in ranked:
        if name in retain:
            continue
        path = os.path.join(directory, name)
        try:
            os.remove(path)
        except OSError as exc:
            # The field already written must not fail because an old one could not be removed.
            print("Warning: failed to remove output file %s: %s" % (path, exc))


def make_latlon(resolution_deg=0.25):
    """Return ``(lat, lon)`` 1-D numpy arrays for a global grid.

    Latitude runs 90 -> -90 (north-to-south, ERA5 convention); longitude runs
    0 -> 360 exclusive.
    """
    import numpy as np  # noqa: PLC0415

    nlat = int(round(180.0 / resolution_deg)) + 1
    nlon = int(round(360.0 / resolution_deg))
    lat = np.linspace(90.0, -90.0, nlat)
    lon = np.linspace(0.0, 360.0, nlon, endpoint=False)
    return lat, lon


def make_synthetic_sample(
    surface_vars,
    atmos_vars=(),
    levels=DEFAULT_PRESSURE_LEVELS,
    resolution_deg=0.25,
    history=1,
    seed=0,
    dtype="float32",
):
    """Build a synthetic input sample as plain numpy arrays.

    Returns ``(data, coords)``:

      * ``data``   — ``{var_name: ndarray}``. Surface vars are shaped
        ``(history, nlat, nlon)``; atmospheric (upper-air) vars are shaped
        ``(history, nlevel, nlat, nlon)``.
      * ``coords`` — ``{"lat": lat, "lon": lon}`` plus ``"level"`` when
        ``atmos_vars`` is given.

    Values are smooth (a latitude cosine) plus small bounded noise — finite and
    deterministic for a given ``seed``. Physical realism is not the point; this
    just exercises the serving wiring end to end.
    """
    import numpy as np  # noqa: PLC0415

    lat, lon = make_latlon(resolution_deg)
    ny, nx, nt = len(lat), len(lon), history
    rng = np.random.default_rng(seed)
    base = np.cos(np.deg2rad(lat))[None, :, None] * np.ones((nt, ny, nx))

    data = {}
    for v in surface_vars:
        data[v] = (base + rng.standard_normal((nt, ny, nx)) * 0.01).astype(dtype)
    if atmos_vars:
        nlev = len(levels)
        field = base[:, None, :, :] * np.ones((nt, nlev, ny, nx))
        for v in atmos_vars:
            data[v] = (field + rng.standard_normal((nt, nlev, ny, nx)) * 0.01).astype(dtype)

    coords = {"lat": lat, "lon": lon}
    if atmos_vars:
        coords["level"] = np.asarray(levels)
    return data, coords


def save_netcdf(out_path, data_vars, coords):
    """Write a forecast to NetCDF and return its structure for the envelope.

    ``data_vars`` is ``{name: (dims_tuple, ndarray)}`` and ``coords`` is
    ``{dim_name: 1-D array}`` — the same shape ``xarray.Dataset`` takes. Returns
    ``{"dims": {...}, "variables": [...], "all_finite": bool}`` for the uniform
    ``/predict`` response.
    """
    import numpy as np  # noqa: PLC0415
    import xarray as xr  # noqa: PLC0415

    ds = xr.Dataset(data_vars=data_vars, coords=coords)
    ds.to_netcdf(out_path)
    all_finite = all(bool(np.isfinite(np.asarray(var.values)).all()) for var in ds.data_vars.values())
    dims = {str(d): int(ds.sizes[d]) for d in ds.dims}
    return {"dims": dims, "variables": list(ds.data_vars), "all_finite": all_finite}
