# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Synthetic input + NetCDF output helpers for weather-forecasting AIMs.

Copied into ``app/src/`` and used by the model runner. Two simple jobs:

  * ``make_synthetic_sample`` — build a deterministic, finite synthetic input
    from the variables you pass in. This is the single source of build-time
    input: no ERA5 download and no API key. The model runner converts these
    plain numpy arrays into its framework tensors (torch / jax / onnx). Real
    ERA5 data is the user's later step.
  * ``save_netcdf`` — write a forecast to a NetCDF file and report its
    structure for the uniform ``/v1/inference`` envelope.
  * ``contained_output_dir`` — reject caller paths that escape the allowed roots.

numpy + xarray are imported lazily so ``import data_utils`` stays cheap for the
CPU unit tier.
"""

import os

from errors import BadRequest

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


def prune_forecast_files(directory, keep, protect_path):
    """Delete older ``forecast_*.nc`` files, always retaining ``protect_path``.

    ``keep`` is how many forecast files may remain, including the file just
    written. Newest mtime wins, with the filename as a tie-break (names are
    ``forecast_<ns>.nc``). A non-positive ``keep`` still retains ``protect_path``.
    """
    if not directory or not os.path.isdir(directory):
        return
    names = [name for name in os.listdir(directory) if name.startswith("forecast_") and name.endswith(".nc")]

    def _rank(name):
        path = os.path.join(directory, name)
        try:
            mtime = os.path.getmtime(path)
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
            # Best-effort: a file that disappears or cannot be removed should not
            # fail the forecast that was already written.
            print("Warning: failed to remove forecast file %s: %s" % (path, exc))


def _within(path, roots):
    normalized = os.path.normpath(path)
    for root in roots:
        if os.path.commonpath([normalized, root]) == root:
            return True
    return False


def _resolve_existing_prefix(path):
    """Resolve symlinks on the longest existing prefix and rejoin the rest.

    Components that do not exist yet are appended by name, so a missing
    directory is not created here.
    """
    current = path
    pending = []
    while not os.path.lexists(current):
        parent = os.path.dirname(current)
        if parent == current:
            break
        pending.append(os.path.basename(current))
        current = parent
    resolved = os.path.realpath(current)
    for name in reversed(pending):
        resolved = os.path.join(resolved, name)
    return os.path.normpath(resolved)


def contained_output_dir(output_dir="", default_output_dir="", extra_roots=None):
    """Return an output directory that stays inside an allowed root.

    A path outside every root is rejected from the path string alone, before
    any existence probe, so the endpoint cannot be used as a filesystem oracle.
    A path that is lexically inside a root is then resolved through any
    existing symlink and rejected when that target leaves the roots.
    """
    default = os.path.normpath(default_output_dir or "/tmp/stormcast/output")
    if not os.path.isabs(default):
        default = os.path.abspath(default)
    roots = [default]
    for root in extra_roots or ():
        if root:
            normalized = os.path.normpath(root)
            if not os.path.isabs(normalized):
                normalized = os.path.abspath(normalized)
            roots.append(normalized)
    data_dir = os.environ.get("AIM_DATA_DIR")
    if data_dir:
        normalized = os.path.normpath(data_dir)
        if not os.path.isabs(normalized):
            normalized = os.path.abspath(normalized)
        roots.append(normalized)

    requested = output_dir or default
    if not os.path.isabs(requested):
        requested = os.path.join(default, requested)
    resolved = os.path.normpath(requested)
    if not os.path.isabs(resolved):
        resolved = os.path.abspath(resolved)

    if not _within(resolved, roots):
        raise BadRequest("output_dir %r is outside allowed roots %s" % (output_dir, roots))

    real_roots = [_resolve_existing_prefix(root) for root in roots]
    real_resolved = _resolve_existing_prefix(resolved)
    if not _within(real_resolved, real_roots):
        raise BadRequest("output_dir %r escapes an allowed root through a symlink" % (output_dir,))
    return real_resolved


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
    ``/v1/inference`` response.
    """
    import numpy as np  # noqa: PLC0415
    import xarray as xr  # noqa: PLC0415

    ds = xr.Dataset(data_vars=data_vars, coords=coords)
    ds.to_netcdf(out_path)
    all_finite = all(bool(np.isfinite(np.asarray(var.values)).all()) for var in ds.data_vars.values())
    dims = {str(d): int(ds.sizes[d]) for d in ds.dims}
    return {"dims": dims, "variables": list(ds.data_vars), "all_finite": all_finite}
