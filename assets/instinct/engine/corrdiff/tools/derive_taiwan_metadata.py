# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Derive the public CorrDiff-Taiwan statistics in ``src/taiwan_metadata.py``.

Not part of the image. Run it in the engine image, which has every dependency,
with a writable work directory:

    docker run --rm --user "$(id -u):$(id -g)" -e HOME=/tmp \\
      -v "$PWD/assets/instinct/engine/corrdiff:/corrdiff:ro" -v "$WORK:/work" \\
      --entrypoint python3 <engine image> \\
      /corrdiff/tools/derive_taiwan_metadata.py <step> --work /work

Steps, in order:

- ``input-stats``: ERA5 from 2018 to 2021 (WeatherBench 2, anonymous GCS) on the
  output grid, giving ``INPUT_CENTER`` and ``INPUT_SCALE``.
- ``cwa-surface``: the latest CWA WRF 3 km cycle (M-A0064, anonymous S3) on the
  served grid. CWA keeps only the latest cycle.
- ``radar``: CWA radar composites (O-A0059-001) every 6 h from ``--start`` to
  ``--end``. CWA's archive reaches back about two weeks.
- ``forward``: CorrDiff on GFS at every CWA and radar time, with the public grid
  and input statistics and identity output scaling, so it saves the normalized
  output. The checkpoints are fetched the way the engine fetches them. Split the
  work with ``--shard i/n`` across processes; on CPU one time takes about two
  minutes with 24 threads.
- ``fit``: ``OUTPUT_CENTER`` and ``OUTPUT_SCALE`` from the saved forwards.

The committed values came from the CWA cycle of 2026-11-12 06 UTC and the radar
composites from 2026-10-29 00 UTC to 2026-11-12 06 UTC, so a rerun with later
data gives somewhat different output statistics. No step reads the sample
dataset in NVIDIA's package.
"""

import argparse
import json
import os
import re
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

for src in (Path(__file__).resolve().parents[1] / "src", Path("/workspace/model/src")):
    if (src / "taiwan_metadata.py").is_file():
        sys.path.insert(0, str(src))
        break
import checkpoints  # noqa: E402
import taiwan_metadata  # noqa: E402

INPUT_VARS = ("tcwv", "z500", "t500", "u500", "v500", "z850", "t850", "u850", "v850", "t2m", "u10m", "v10m")
OUTPUT_VARS = ("mrr", "t2m", "u10m", "v10m")
SURFACE_VARS = ("t2m", "u10m", "v10m")

ERA5_ZARR = "weatherbench2/datasets/era5/1959-2023_01_10-wb13-6h-1440x721_with_derived_variables.zarr"
ERA5_FIELDS = {
    "tcwv": ("total_column_water_vapour", None),
    "z500": ("geopotential", 500),
    "t500": ("temperature", 500),
    "u500": ("u_component_of_wind", 500),
    "v500": ("v_component_of_wind", 500),
    "z850": ("geopotential", 850),
    "t850": ("temperature", 850),
    "u850": ("u_component_of_wind", 850),
    "v850": ("v_component_of_wind", 850),
    "t2m": ("2m_temperature", None),
    "u10m": ("10m_u_component_of_wind", None),
    "v10m": ("10m_v_component_of_wind", None),
}
ERA5_PERIOD = ("2018-01-01T00", "2022-01-01T00")
ERA5_STEP = 11  # 6-hourly records, so one every 66 h: 532 times that cycle through 00, 06, 12 and 18 UTC.

CWA_BUCKET = "cwaopendata"
CWA_LEADS = range(0, 85, 6)
RADAR_GRID = dict(nx=921, ny=881, res=0.0125, lon0=115.0, lat0=18.0)
RADAR_PERIOD = ("2026-10-29T00", "2026-11-12T06")

# CorrDiffTaiwan.input_coords: the regular 36 x 40 coarse grid.
IN_LAT = np.linspace(19.25, 28.0, 36)
IN_LON = np.linspace(116.0, 126.0, 40, endpoint=False)
NUM_SAMPLES = 2
SEED = 1234
MRR_THRESHOLD_DBZ = 20.0


def _bilinear(field, src_lat, src_lon, lat, lon):
    """Bilinear values of ``field`` on the ascending regular ``(src_lat, src_lon)`` grid at ``(lat, lon)``."""
    i = np.clip(np.searchsorted(src_lat, lat) - 1, 0, src_lat.size - 2)
    j = np.clip(np.searchsorted(src_lon, lon) - 1, 0, src_lon.size - 2)
    wy = (lat - src_lat[i]) / (src_lat[i + 1] - src_lat[i])
    wx = (lon - src_lon[j]) / (src_lon[j + 1] - src_lon[j])
    return (
        field[..., i, j] * (1 - wy) * (1 - wx)
        + field[..., i + 1, j] * wy * (1 - wx)
        + field[..., i, j + 1] * (1 - wy) * wx
        + field[..., i + 1, j + 1] * wy * wx
    )


def input_stats(work):
    """Mean and standard deviation of each ERA5 input over the output grid, pooled over pixels and times."""
    import xarray as xr  # noqa: PLC0415

    ds = xr.open_zarr("gs://" + ERA5_ZARR, storage_options={"token": "anon"}, consolidated=True, chunks=None)
    lat, lon = taiwan_metadata.output_grid()
    all_lat, all_lon = ds["latitude"].values, ds["longitude"].values
    box = ds.isel(
        latitude=np.flatnonzero((all_lat >= 17.0) & (all_lat <= 30.0)),
        longitude=np.flatnonzero((all_lon >= 114.0) & (all_lon <= 128.0)),
    ).sortby("latitude")
    src_lat = box["latitude"].values.astype(np.float64)
    src_lon = box["longitude"].values.astype(np.float64)
    times = ds["time"].values
    times = times[(times >= np.datetime64(ERA5_PERIOD[0])) & (times < np.datetime64(ERA5_PERIOD[1]))][::ERA5_STEP]
    sums = np.zeros((2, len(INPUT_VARS)))

    def one(t):
        snap = box.sel(time=t)
        out = np.zeros((2, len(INPUT_VARS)))
        for k, name in enumerate(INPUT_VARS):
            var, level = ERA5_FIELDS[name]
            field = snap[var] if level is None else snap[var].sel(level=level)
            field = field.transpose("latitude", "longitude").values.astype(np.float64)
            values = _bilinear(field, src_lat, src_lon, lat, lon)
            if not np.isfinite(values).all():
                raise ValueError("non-finite ERA5 %s at %s" % (name, t))
            out[:, k] = values.sum(), np.square(values).sum()
        return out

    with ThreadPoolExecutor(8) as pool:
        for n, part in enumerate(pool.map(one, times), start=1):
            sums += part
            if n % 50 == 0:
                print("ERA5 %d/%d times" % (n, len(times)), flush=True)
    count = len(times) * lat.size
    mean = sums[0] / count
    std = np.sqrt(sums[1] / count - mean**2)
    result = {
        "source": ERA5_ZARR,
        "times": [str(times[0]), str(times[-1]), len(times)],
        "center": dict(zip(INPUT_VARS, mean.tolist())),
        "scale": dict(zip(INPUT_VARS, std.tolist())),
    }
    _write_json(work / "input_stats.json", result)
    print("INPUT_CENTER =", tuple(float("%.7g" % v) for v in mean))
    print("INPUT_SCALE =", tuple(float("%.7g" % v) for v in std))


def cwa_surface(work):
    """t2m, u10m and v10m of the latest CWA WRF 3 km cycle on the served grid, one file per lead."""
    import pygrib  # noqa: PLC0415
    import pyproj  # noqa: PLC0415
    import s3fs  # noqa: PLC0415
    from scipy.ndimage import map_coordinates  # noqa: PLC0415

    out_dir = work / "cwa3km"
    out_dir.mkdir(parents=True, exist_ok=True)
    fs = s3fs.S3FileSystem(anon=True)
    lat, lon = taiwan_metadata.served_grid()

    def one(lead):
        local = out_dir / ("M-A0064-%03d.grb2" % lead)
        fs.get("%s/Model/%s" % (CWA_BUCKET, local.name), str(local))
        grbs = pygrib.open(str(local))
        fields, g = {}, None
        for msg in grbs:
            name = {"2t": "t2m", "10u": "u10m", "10v": "v10m"}.get(msg.shortName)
            if name:
                fields[name], g = np.asarray(msg.values, dtype=np.float64), msg
        if g is None or set(fields) != set(SURFACE_VARS):
            raise ValueError("%s lacks one of %s" % (local.name, SURFACE_VARS))
        if g["jScansPositively"] != 1 or g["iScansNegatively"] != 0:
            raise ValueError("unexpected scan order in %s" % local.name)
        lat1, lat2, lov = g["Latin1InDegrees"], g["Latin2InDegrees"], g["LoVInDegrees"]
        proj = pyproj.Proj(proj="lcc", lat_1=lat1, lat_2=lat2, lat_0=g["LaDInDegrees"], lon_0=lov, R=g["radius"])
        x0, y0 = proj(g["longitudeOfFirstGridPointInDegrees"], g["latitudeOfFirstGridPointInDegrees"])
        x, y = proj(lon, lat)
        rows, cols = (y - y0) / g["DyInMetres"], (x - x0) / g["DxInMetres"]
        out = {k: map_coordinates(v, [rows, cols], order=1, mode="nearest") for k, v in fields.items()}
        if g["uvRelativeToGrid"]:
            n = np.log(np.cos(np.deg2rad(lat1)) / np.cos(np.deg2rad(lat2))) / np.log(
                np.tan(np.deg2rad(45 + lat2 / 2)) / np.tan(np.deg2rad(45 + lat1 / 2))
            )
            alpha = np.deg2rad(n * (lon - lov))
            u, v = out["u10m"], out["v10m"]
            out["u10m"], out["v10m"] = u * np.cos(alpha) + v * np.sin(alpha), v * np.cos(alpha) - u * np.sin(alpha)
        init = np.datetime64("%04d-%02d-%02dT%02d" % (g.year, g.month, g.day, g.hour))
        valid = str(init + np.timedelta64(int(g["forecastTime"]), "h"))[:13]
        np.savez_compressed(out_dir / ("%s.npz" % valid), **{k: v.astype(np.float32) for k, v in out.items()})
        local.unlink()
        return dict(init=str(init)[:13], lead=lead, valid=valid)

    with ThreadPoolExecutor(4) as pool:
        rows = list(pool.map(one, CWA_LEADS))
    _write_json(out_dir / "index.json", rows)
    print("CWA cycle %s, %d leads" % (rows[0]["init"], len(rows)))


def radar(work, start, end):
    """CWA composite reflectivity in dBZ on the served grid: 0 for no echo, NaN outside radar coverage."""
    import s3fs  # noqa: PLC0415

    out_dir = work / "radar"
    out_dir.mkdir(parents=True, exist_ok=True)
    fs = s3fs.S3FileSystem(anon=True)
    lat, lon = taiwan_metadata.served_grid()
    g = RADAR_GRID
    rows_idx = np.rint((lat - g["lat0"]) / g["res"]).astype(int)
    cols_idx = np.rint((lon - g["lon0"]) / g["res"]).astype(int)
    header = {"StartPointLongitude": g["lon0"], "StartPointLatitude": g["lat0"], "GridResolution": g["res"]}

    def one(utc):
        # Files are named in Taiwan local time, UTC+8.
        local = str((np.datetime64(utc) + np.timedelta64(8, "h")).astype("datetime64[m]"))
        stamp = local.replace("-", "").replace("T", "").replace(":", "")
        text = fs.cat("%s/history/Observation/%scompref_mosaic.xml" % (CWA_BUCKET, stamp)).decode()
        for tag, expected in header.items():
            found = float(re.search("<%s>([^<]+)</%s>" % (tag, tag), text).group(1))
            if found != expected:
                raise ValueError("radar %s %s is %s, expected %s" % (utc, tag, found, expected))
        body = text[text.index("<content>") + len("<content>") : text.index("</content>")]
        raw = np.array(body.split(","), dtype=np.float32).reshape(g["ny"], g["nx"])
        # -999: no coverage or removed by quality control; -99: no echo.
        dbz = np.where(raw <= -998, np.nan, np.where(raw <= -98, 0.0, np.maximum(raw, 0.0)))
        np.save(out_dir / ("%s.npy" % utc), dbz[rows_idx, cols_idx].astype(np.float16))
        return dict(utc=utc)

    times = np.arange(np.datetime64(start), np.datetime64(end) + np.timedelta64(1, "h"), np.timedelta64(6, "h"))
    with ThreadPoolExecutor(8) as pool:
        rows = list(pool.map(one, [str(t)[:13] for t in times]))
    _write_json(out_dir / "index.json", rows)
    print("radar: %d times" % len(rows))


def _cases(work):
    cases = []
    for r in _read_json(work / "cwa3km" / "index.json"):
        cases.append(dict(id="cwa_%s" % r["valid"], init=r["init"], lead=r["lead"]))
    for r in _read_json(work / "radar" / "index.json"):
        cases.append(dict(id="radar_%s" % r["utc"], init=r["utc"], lead=0))
    return cases


def forward(work, shard):
    """Normalized CorrDiff output on GFS for every CWA and radar time: ``runs/<case>.npz``, key ``z``."""
    import torch  # noqa: PLC0415
    from earth2studio.data import GFS, GFS_FX, fetch_data  # noqa: PLC0415
    from earth2studio.models.dx import CorrDiffTaiwan  # noqa: PLC0415
    from physicsnemo.diffusion.preconditioners.legacy import EDMPrecondSR  # noqa: PLC0415
    from physicsnemo.models.diffusion_unets import UNet  # noqa: PLC0415

    index, count = (int(x) for x in shard.split("/"))
    out_dir = work / "runs"
    out_dir.mkdir(parents=True, exist_ok=True)
    todo = [c for k, c in enumerate(_cases(work)) if k % count == index and not (out_dir / (c["id"] + ".npz")).exists()]
    if not todo:
        return
    ckpt = checkpoints.resolve(str(work / "cache"))
    nets = []
    for cls, name in ((EDMPrecondSR, "diffusion.mdlus"), (UNet, "regression.mdlus")):
        net = cls.from_checkpoint(os.path.join(ckpt, name), override_args={"use_apex_gn": False})
        net.use_fp16, net.profile_mode = False, False
        nets.append(net.eval().to(memory_format=torch.channels_last))

    def column(values):
        return torch.as_tensor(np.asarray(values, dtype=np.float32)).view(-1, 1, 1)

    lat, lon = taiwan_metadata.output_grid()
    model = CorrDiffTaiwan(
        nets[0],
        nets[1],
        column(taiwan_metadata.INPUT_CENTER),
        column(taiwan_metadata.INPUT_SCALE),
        column(np.zeros(len(OUTPUT_VARS))),
        column(np.ones(len(OUTPUT_VARS))),
        torch.as_tensor(lat, dtype=torch.float32),
        torch.as_tensor(lon, dtype=torch.float32),
        number_of_samples=NUM_SAMPLES,
        number_of_steps=8,
        solver="euler",
        seed=SEED,
    )
    for case in todo:
        t0 = time.time()
        source = GFS() if case["lead"] == 0 else GFS_FX()
        x, _ = fetch_data(
            source,
            np.array([np.datetime64(case["init"])]),
            np.array(INPUT_VARS),
            lead_time=np.array([np.timedelta64(case["lead"], "h")]),
            device=torch.device("cpu"),
            interp_to={"_lat": IN_LAT, "_lon": IN_LON},
            interp_method="linear",
        )
        with torch.no_grad():
            z = model._forward(x.reshape(len(INPUT_VARS), IN_LAT.size, IN_LON.size).float())
        np.savez_compressed(out_dir / (case["id"] + ".npz"), z=z.float().numpy().astype(np.float16))
        print("%s: %.0f s" % (case["id"], time.time() - t0), flush=True)


def fit_surface(z, target):
    """Center and scale that give the normalized output ``z`` the mean and standard deviation of ``target``."""
    scale = target.std() / z.std()
    return float(target.mean() - scale * z.mean()), float(scale)


def fit_mrr(z, dbz, threshold=MRR_THRESHOLD_DBZ):
    """Center and scale for mrr.

    0 dBZ, the floor of the training target, is the clear-sky peak ``z0`` of the
    normalized output. The scale makes the mean echo above ``threshold`` dBZ
    match the radar's.
    """
    hist, edges = np.histogram(z, bins=4000, range=(-1.0, 1.0))
    k = int(hist.argmax())
    z0 = float((edges[k] + edges[k + 1]) / 2)
    target = dbz[dbz > threshold].mean()

    def model_mean(scale):
        x = scale * (z - z0)
        return x[x > threshold].mean() if (x > threshold).any() else 0.0

    lo, hi = 1.0, 100.0
    for _ in range(60):
        mid = 0.5 * (lo + hi)
        lo, hi = (mid, hi) if model_mean(mid) < target else (lo, mid)
    scale = 0.5 * (lo + hi)
    return float(-scale * z0), float(scale), z0


def fit(work):
    runs = work / "runs"
    z_surf, target = {v: [] for v in SURFACE_VARS}, {v: [] for v in SURFACE_VARS}
    cwa = [r for r in _read_json(work / "cwa3km" / "index.json") if (runs / ("cwa_%s.npz" % r["valid"])).exists()]
    for r in cwa:
        z = np.load(runs / ("cwa_%s.npz" % r["valid"]))["z"].astype(np.float64)
        truth = np.load(work / "cwa3km" / ("%s.npz" % r["valid"]))
        for v in SURFACE_VARS:
            k = OUTPUT_VARS.index(v)
            z_surf[v].append(z[:, k].ravel())
            target[v].append(np.tile(truth[v].astype(np.float64).ravel(), z.shape[0]))
    z_mrr, dbz = [], []
    radar_rows = [r for r in _read_json(work / "radar" / "index.json") if (runs / ("radar_%s.npz" % r["utc"])).exists()]
    for r in radar_rows:
        z = np.load(runs / ("radar_%s.npz" % r["utc"]))["z"].astype(np.float64)[:, OUTPUT_VARS.index("mrr")]
        observed = np.load(work / "radar" / ("%s.npy" % r["utc"])).astype(np.float64)
        covered = np.isfinite(observed)
        z_mrr.append(z[:, covered].ravel())
        dbz.append(observed[covered])
    stats = {"cwa_times": len(cwa), "radar_times": len(radar_rows)}
    stats["mrr"] = dict(zip(("center", "scale", "z0"), fit_mrr(np.concatenate(z_mrr), np.concatenate(dbz))))
    for v in SURFACE_VARS:
        stats[v] = dict(zip(("center", "scale"), fit_surface(np.concatenate(z_surf[v]), np.concatenate(target[v]))))
    _write_json(work / "output_stats.json", stats)
    print("from %d CWA times and %d radar times" % (len(cwa), len(radar_rows)))
    print("OUTPUT_CENTER =", tuple(float("%.7g" % stats[v]["center"]) for v in OUTPUT_VARS))
    print("OUTPUT_SCALE =", tuple(float("%.7g" % stats[v]["scale"]) for v in OUTPUT_VARS))


def _read_json(path):
    return json.loads(Path(path).read_text())


def _write_json(path, obj):
    Path(path).write_text(json.dumps(obj, indent=1) + "\n")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("step", choices=("input-stats", "cwa-surface", "radar", "forward", "fit"))
    parser.add_argument("--work", type=Path, required=True, help="Writable work directory shared by the steps")
    parser.add_argument("--start", default=RADAR_PERIOD[0], help="First radar time, UTC (radar)")
    parser.add_argument("--end", default=RADAR_PERIOD[1], help="Last radar time, UTC (radar)")
    parser.add_argument("--shard", default="0/1", help="i/n: run every n-th case from the i-th (forward)")
    args = parser.parse_args(argv)
    args.work.mkdir(parents=True, exist_ok=True)
    os.environ["EARTH2STUDIO_CACHE"] = str(args.work / "e2s-cache")
    if args.step == "input-stats":
        input_stats(args.work)
    elif args.step == "cwa-surface":
        cwa_surface(args.work)
    elif args.step == "radar":
        radar(args.work, args.start, args.end)
    elif args.step == "forward":
        forward(args.work, args.shard)
    else:
        fit(args.work)


if __name__ == "__main__":
    main()
