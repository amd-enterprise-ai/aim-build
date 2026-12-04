# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Input, output and scoring helpers for the GenCast AIMs.

The input is a NetCDF file in the layout of the ERA5 and HRES example datasets
that Google DeepMind publishes for GenCast: dims ``batch`` (1), ``time``,
``level``, ``lat`` and ``lon``, a ``datetime`` coordinate on ``(batch, time)``,
12-hourly times, and the GenCast variable names (``2m_temperature``,
``geopotential`` and so on). A forecast needs the fields at the initial time and
12 hours earlier; later times in the file, when present, are the truth a
forecast is scored against.

numpy and xarray are imported lazily so ``list-checks`` stays free of them.
"""

import datetime
import os

TIMESTEP_HOURS = 12

# The 13 pressure levels of the 0.25 degree checkpoints (hPa).
DEFAULT_PRESSURE_LEVELS = (50, 100, 150, 200, 250, 300, 400, 500, 600, 700, 850, 925, 1000)

SURFACE_VARIABLES = (
    "2m_temperature",
    "mean_sea_level_pressure",
    "10m_v_component_of_wind",
    "10m_u_component_of_wind",
    "total_precipitation_12hr",
    "sea_surface_temperature",
)
ATMOSPHERIC_VARIABLES = (
    "temperature",
    "geopotential",
    "u_component_of_wind",
    "v_component_of_wind",
    "vertical_velocity",
    "specific_humidity",
)
OUTPUT_VARIABLES = SURFACE_VARIABLES + ATMOSPHERIC_VARIABLES

# Derived from the time coordinate; dropped from an input and recomputed for
# every lead time, so a file that carries them for its own times only still works.
DERIVED_VARIABLES = (
    "year_progress",
    "year_progress_sin",
    "year_progress_cos",
    "day_progress",
    "day_progress_sin",
    "day_progress_cos",
    "toa_incident_solar_radiation",
)

# Sea surface temperature is undefined over land: NaN in the input and, by
# design, in the forecast.
MASKED_VARIABLE = "sea_surface_temperature"
# A target GenCast predicts but does not take as an input.
PRECIPITATION_VARIABLE = "total_precipitation_12hr"

# Fields the evaluation scores, with units. A name ending in _<level> is that
# pressure level of an atmospheric variable.
SCORE_VARIABLES = {
    "2m_temperature": "K",
    "mean_sea_level_pressure": "Pa",
    "10m_u_component_of_wind": "m s-1",
    "10m_v_component_of_wind": "m s-1",
    "geopotential_500": "m2 s-2",
    "temperature_850": "K",
}


def parse_time(value):
    """A naive UTC datetime from ``YYYY-MM-DDTHH[:MM[:SS]]`` with an optional ``Z``."""
    text = str(value).strip().rstrip("Z")
    for fmt in ("%Y-%m-%dT%H:%M:%S", "%Y-%m-%dT%H:%M", "%Y-%m-%dT%H"):
        try:
            return datetime.datetime.strptime(text[:19], fmt)
        except ValueError:
            continue
    raise ValueError("init_time %r is not a time like 2019-03-29T12:00" % (value,))


def iso(when):
    return when.strftime("%Y-%m-%dT%H:%M:%SZ")


def split_field_name(name):
    """``geopotential_500`` -> ``("geopotential", 500)``; a surface name -> ``(name, None)``."""
    base, _, suffix = name.rpartition("_")
    if base in ATMOSPHERIC_VARIABLES and suffix.isdigit():
        return base, int(suffix)
    return name, None


def open_input(path):
    """Open an input file lazily; raises ValueError when it is not a GenCast input."""
    import xarray as xr  # noqa: PLC0415

    try:
        ds = xr.open_dataset(path, decode_timedelta=True)
    except Exception as exc:  # noqa: BLE001 -- any decode failure is the caller's file
        raise ValueError("cannot read the NetCDF input: %s" % exc) from exc
    missing = [c for c in ("time", "lat", "lon", "level", "datetime") if c not in ds.coords and c not in ds.dims]
    if missing:
        ds.close()
        raise ValueError("the input lacks %s; expected the layout of the GenCast example datasets" % missing)
    return ds


def file_times(ds):
    """The valid times of an input, from its ``datetime`` coordinate."""
    import numpy as np  # noqa: PLC0415

    values = ds.coords["datetime"].values
    values = np.asarray(values).reshape(-1) if "batch" not in ds.coords["datetime"].dims else values[0]
    epoch = datetime.datetime(1970, 1, 1)
    ns = np.asarray(values, dtype="datetime64[ns]").astype("int64")
    return [epoch + datetime.timedelta(microseconds=int(v) // 1000) for v in ns]


def initial_times(times):
    """Times in ``times`` whose 12 h earlier field is also present."""
    have = set(times)
    step = datetime.timedelta(hours=TIMESTEP_HOURS)
    return [t for t in times if t - step in have]


def missing_variables(ds):
    """The variables the model reads that ``ds`` lacks (precipitation is not read; a placeholder stands in)."""
    return [
        v
        for v in OUTPUT_VARIABLES + ("geopotential_at_surface", "land_sea_mask")
        if v not in ds.data_vars and v != PRECIPITATION_VARIABLE
    ]


def select_initial_condition(ds, init_time=None):
    """The two input times ending at ``init_time`` (default: the latest possible) and the static fields.

    Returns ``(dataset, init_time)``. Raises ValueError when the file does not hold
    both times or lacks a variable the model reads.
    """
    times = file_times(ds)
    inits = initial_times(times)
    if not inits:
        raise ValueError("the input holds no two times 12 h apart; it holds %s" % ", ".join(iso(t) for t in times))
    when = parse_time(init_time) if init_time else max(inits)
    if when not in inits:
        raise ValueError(
            "the input must hold fields at %s and %s; it holds %s"
            % (iso(when - datetime.timedelta(hours=TIMESTEP_HOURS)), iso(when), ", ".join(iso(t) for t in times))
        )
    # By timestamp, not position: the file's times need not be in order.
    i = times.index(when)
    j = times.index(when - datetime.timedelta(hours=TIMESTEP_HOURS))
    missing = missing_variables(ds)
    if missing:
        raise ValueError("the input lacks the variables %s" % missing)
    picked = ds.isel(time=[j, i]).drop_vars([v for v in DERIVED_VARIABLES if v in ds.data_vars]).load()
    picked = with_precipitation_placeholder(picked)
    if "batch" not in picked.dims:
        picked = picked.expand_dims("batch")
        picked = picked.assign_coords(datetime=picked.coords["datetime"].expand_dims("batch"))
    return picked, when


def with_precipitation_placeholder(ds):
    """``ds`` with a NaN ``total_precipitation_12hr`` shaped like ``2m_temperature`` when it has none.

    GenCast does not take precipitation as an input, so an initial condition may leave it out; but it is a
    target, and the upstream extractor takes every target from the roll-out template. The NaN field only
    gives the template that shape.
    """
    if PRECIPITATION_VARIABLE in ds.data_vars:
        return ds
    out = ds.copy()
    out[PRECIPITATION_VARIABLE] = ds["2m_temperature"] * float("nan")
    return out


def land_mask(ds):
    """Boolean (lat, lon) land mask of an initial condition: where its sea-surface temperature is not finite.

    Points not finite at any input time count, as in the upstream ``NaNCleaner``, which sets the forecast's
    sea-surface temperature to NaN at exactly these points.
    """
    import numpy as np  # noqa: PLC0415

    da = ds[MASKED_VARIABLE]
    if "batch" in da.dims:
        da = da.isel(batch=0)
    values = np.asarray(da.transpose("time", "lat", "lon").values)
    return ~np.isfinite(values).all(axis=0)


def extend_for_rollout(inputs, steps):
    """Append ``steps`` 12-hourly times of NaN to ``inputs`` for a roll-out template.

    The forcings for every lead are recomputed from the extended ``datetime``
    coordinate, and the NaN target fields only give the output its shape.
    """
    import numpy as np  # noqa: PLC0415
    import pandas as pd  # noqa: PLC0415
    import xarray as xr  # noqa: PLC0415

    step = np.timedelta64(TIMESTEP_HOURS, "h")
    last_t = inputs.coords["time"].values[-1]
    last_dt = inputs.coords["datetime"].values[..., -1]
    future = inputs.isel(time=[-1] * steps).copy()
    for name, var in future.data_vars.items():
        if "time" in var.dims:
            future[name] = var * np.nan
    offsets = np.arange(1, steps + 1) * step
    future = future.assign_coords(
        time=pd.to_timedelta(last_t + offsets),
        datetime=(("batch", "time"), (last_dt[..., None] + offsets[None, :]).astype("datetime64[ns]")),
    )
    static = [n for n, v in inputs.data_vars.items() if "time" not in v.dims]
    out = xr.concat([inputs.drop_vars(static), future.drop_vars(static)], dim="time")
    for name in static:
        out[name] = inputs[name]
    return out


def area_weights(latitudes, n_lon):
    """Area weights on a regular lat/lon grid, shape (lat, lon), mean 1."""
    import numpy as np  # noqa: PLC0415

    w = np.cos(np.deg2rad(np.asarray(latitudes, dtype=np.float64)))
    w = np.clip(w, 0.0, None)[:, None] * np.ones((1, int(n_lon)))
    return w / w.mean()


def weighted_rmse(forecast, truth, weights):
    """Area-weighted RMSE over the points where both values are finite."""
    import numpy as np  # noqa: PLC0415

    f = np.asarray(forecast, dtype=np.float64)
    t = np.asarray(truth, dtype=np.float64)
    ok = np.isfinite(f) & np.isfinite(t)
    w = weights[ok]
    return float(np.sqrt(np.sum(w * (f[ok] - t[ok]) ** 2) / np.sum(w)))


def weighted_mean(values, weights):
    """Area-weighted mean over finite points."""
    import numpy as np  # noqa: PLC0415

    v = np.asarray(values, dtype=np.float64)
    ok = np.isfinite(v)
    return float(np.sum(weights[ok] * v[ok]) / np.sum(weights[ok]))


def ensemble_scores(members, truth, weights):
    """Area-weighted ensemble scores of ``members`` (M, lat, lon) against ``truth`` (lat, lon).

    Uses points where the truth and every member are finite. Returns
    ``ens_mean_rmse``; ``crps``, the fair CRPS (Ferro 2014, Zamo and Naveau 2018),
    per point (1/M) sum_i |x_i - y| - 1/(2M(M-1)) sum_i sum_j |x_i - x_j|, area-averaged;
    ``spread``, the root of the area-mean unbiased member variance; and
    ``spread_skill``, sqrt((M+1)/M) * spread / ens_mean_rmse (Fortin et al. 2014),
    which is 1 for a reliable ensemble. With M = 1, ``crps`` is the absolute error
    and the spread terms are None.
    """
    import numpy as np  # noqa: PLC0415

    x = np.asarray(members, dtype=np.float64)
    y = np.asarray(truth, dtype=np.float64)
    m = x.shape[0]
    ok = np.isfinite(y) & np.isfinite(x).all(axis=0)
    x, y, w = x[:, ok], y[ok], np.asarray(weights, dtype=np.float64)[ok]
    wsum = np.sum(w)
    mean = x.mean(axis=0)
    out = {"members": m, "ens_mean_rmse": float(np.sqrt(np.sum(w * (mean - y) ** 2) / wsum))}
    mae = np.abs(x - y).mean(axis=0)
    if m == 1:
        out.update(crps=float(np.sum(w * mae) / wsum), spread=None, spread_skill=None)
        return out
    # sum_i sum_j |x_i - x_j| = 2 sum_k (2k - M + 1) x_(k) over the sorted members, k = 0..M-1.
    ranks = (2 * np.arange(m) - m + 1).astype(np.float64)[:, None]
    pair_sum = 2.0 * np.sum(ranks * np.sort(x, axis=0), axis=0)
    crps = mae - pair_sum / (2.0 * m * (m - 1))
    spread = float(np.sqrt(np.sum(w * x.var(axis=0, ddof=1)) / wsum))
    out.update(
        crps=float(np.sum(w * crps) / wsum),
        spread=spread,
        spread_skill=(
            float(np.sqrt((m + 1.0) / m) * spread / out["ens_mean_rmse"]) if out["ens_mean_rmse"] > 0 else None
        ),
    )
    return out


def truth_field(ds, name, valid_time):
    """``name`` (``2m_temperature`` or ``geopotential_500``) at ``valid_time`` from an input file, or None."""
    import numpy as np  # noqa: PLC0415

    times = file_times(ds)
    if valid_time not in times:
        return None
    base, level = split_field_name(name)
    if base not in ds.data_vars:
        return None
    da = ds[base].isel(time=times.index(valid_time))
    if "batch" in da.dims:
        da = da.isel(batch=0)
    if level is not None:
        da = da.sel(level=level)
    return np.asarray(da.values)


def scorable_names(names, variables, levels):
    """The score names the forecast can be scored on.

    A surface name needs its variable in ``variables``; a pressure-level name such as ``temperature_850`` also
    needs its level in ``levels``, the forecast's pressure levels.
    """
    levels = {int(v) for v in levels}
    out = []
    for name in names:
        base, level = split_field_name(name)
        if base in variables and (level is None or level in levels):
            out.append(name)
    return out


def lead_hours(values):
    """Lead times as integer hours, whether xarray decoded them to timedeltas or kept the stored integers."""
    import numpy as np  # noqa: PLC0415

    values = np.asarray(values)
    if np.issubdtype(values.dtype, np.timedelta64):
        return [int(v // np.timedelta64(1, "h")) for v in values]
    return [int(v) for v in values]


def forecast_field(ds, name):
    """``name`` from a forecast file as (member, lead_time, lat, lon)."""
    import numpy as np  # noqa: PLC0415

    base, level = split_field_name(name)
    da = ds[base].isel(time=0)
    if level is not None:
        da = da.sel(level=level)
    return np.asarray(da.transpose("member", "lead_time", "lat", "lon").values)


def save_netcdf(out_path, init_time, leads, fields, lat, lon, levels, seed, model, land=None):
    """Write the forecast with dims (time, member, lead_time[, level], lat, lon) and return its structure.

    ``fields`` maps name -> array (member, lead_time, lat, lon), or
    (member, lead_time, level, lat, lon) for an atmospheric variable. The file is
    written under a temporary name and renamed, so a reader never sees a
    half-written forecast. ``all_finite`` ignores the land points where sea
    surface temperature is undefined.
    """
    import numpy as np  # noqa: PLC0415
    import xarray as xr  # noqa: PLC0415

    data_vars = {}
    for name, arr in fields.items():
        arr = np.asarray(arr, dtype=np.float32)
        dims = (
            ("time", "member", "lead_time", "level", "lat", "lon")
            if arr.ndim == 5
            else (
                "time",
                "member",
                "lead_time",
                "lat",
                "lon",
            )
        )
        data_vars[name] = (dims, arr[None, ...])
    n_members = next(iter(fields.values())).shape[0]
    coords = {
        "time": ("time", [np.datetime64(init_time, "ns")]),
        "member": ("member", np.arange(n_members, dtype=np.int32)),
        "lead_time": ("lead_time", np.asarray(leads, dtype=np.int32), {"units": "hours"}),
        "lat": ("lat", np.asarray(lat, dtype=np.float32), {"units": "degrees_north"}),
        "lon": ("lon", np.asarray(lon, dtype=np.float32), {"units": "degrees_east"}),
    }
    if any(np.ndim(a) == 5 for a in fields.values()):
        coords["level"] = ("level", np.asarray(levels, dtype=np.int32), {"units": "hPa"})
    ds = xr.Dataset(data_vars, coords=coords, attrs={"model": model, "seed": int(seed)})
    partial = "%s.partial" % out_path
    ds.to_netcdf(partial)
    os.replace(partial, out_path)
    dims = {str(d): int(ds.sizes[d]) for d in ds.dims}
    return {"dims": dims, "variables": list(ds.data_vars), "all_finite": fields_all_finite(fields, land)}


def fields_all_finite(fields, land=None):
    """True when every forecast value is finite, apart from sea-surface temperature over land.

    ``fields`` maps name -> array whose last two axes are (lat, lon). ``land`` is the boolean (lat, lon)
    land mask of the initial condition (``land_mask``): sea-surface temperature must then be finite over the
    sea and not finite over land, in every member and lead. Without ``land`` the mask is taken from the
    forecast's first member and lead, and a mask covering the whole grid does not count as finite.
    """
    import numpy as np  # noqa: PLC0415

    for name, arr in fields.items():
        a = np.asarray(arr)
        if name != MASKED_VARIABLE:
            if not np.isfinite(a).all():
                return False
            continue
        mask = np.asarray(land, dtype=bool) if land is not None else ~np.isfinite(a.reshape((-1,) + a.shape[-2:])[0])
        if mask.all() or not np.isfinite(a[..., ~mask]).all() or np.isfinite(a[..., mask]).any():
            return False
    return True
