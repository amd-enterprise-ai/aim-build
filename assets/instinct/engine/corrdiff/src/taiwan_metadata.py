# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""CorrDiff-Taiwan output grid and normalization statistics, from public data.

``CorrDiffTaiwan.load_model`` reads these from the sample dataset in NVIDIA's
NGC package, which is CC BY-NC-ND 4.0. The AIM derives its own instead, so it
never downloads or reads that dataset. NumPy only.

Output grid: the 450 x 450 CWA WRF domain at 2 km on a Lambert conformal
projection. The cone (true latitudes 10N and 40N, origin 10N, orientation
120E) is the one in the grid definition of CWA's open-data WRF forecast
(M-A0064). The sphere is WRF's, radius 6370 km, since the training target is
CWA's WRF reanalysis. The domain is centred on the corner cells given in
Mardani et al. (2023), arXiv:2309.15214v3: 116.371E to 125.568E and 19.5483N to
27.8446N. The model crops one cell on each edge, so the served grid is
448 x 448.

Input statistics: the mean and standard deviation of each input channel in
ERA5 (WeatherBench 2 copy, 6-hourly, 0.25 deg), bilinearly interpolated onto the
output grid and pooled over every pixel of 532 times, one every 66 hours from
2018-01-01 to 2021-12-31.

Output statistics: the network emits normalized fields, so these were fitted
by running it on GFS input with the grid and input statistics above, paired
with CWA open data at the same times.
- t2m, u10m, v10m: matched to the mean and standard deviation of the CWA WRF
  3 km forecast (M-A0064), 2026-11-12 06 UTC cycle, 0 to 84 h every 6 h.
- mrr: 0 dBZ is the floor of the training target, which shows as the
  clear-sky peak of the normalized output; the scale matches the mean echo
  intensity above 20 dBZ to the CWA radar composite (O-A0059) at 58
  analysis times, every 6 h from 2026-10-29 00 UTC to 2026-11-12 06 UTC.
  No public source has the reflectivity climatology of the training target,
  so mrr is approximate: echoes come out about 1.6 times as strong in dBZ as
  with the statistics the model was trained with.

``tools/derive_taiwan_metadata.py``, beside ``src/`` in the aim-build
repository and not in the image, derives the statistics.
"""

import numpy as np

EARTH_RADIUS_M = 6370000.0
TRUE_LAT_1 = 10.0
TRUE_LAT_2 = 40.0
ORIGIN_LAT = 10.0
ORIGIN_LON = 120.0
GRID_POINTS = 450
GRID_SPACING_M = 2000.0
SOUTH_WEST = (19.5483, 116.371)
NORTH_EAST = (27.8446, 125.568)

# Order of earth2studio's CorrDiffTaiwan VARIABLES:
# tcwv, z500, t500, u500, v500, z850, t850, u850, v850, t2m, u10m, v10m.
INPUT_CENTER = (
    40.61802,
    57381.11,
    267.3287,
    10.49173,
    1.403222,
    14834.68,
    288.5959,
    -0.3975607,
    0.6113303,
    296.6446,
    -2.408889,
    -1.581378,
)
INPUT_SCALE = (
    14.74914,
    450.4835,
    2.994472,
    11.54146,
    5.138998,
    347.0594,
    4.905623,
    5.929929,
    4.995332,
    5.310216,
    4.220397,
    5.183515,
)
# Order of OUT_VARIABLES: mrr, t2m, u10m, v10m.
OUTPUT_CENTER = (4.768463, 296.9391, -2.512010, -1.261136)
OUTPUT_SCALE = (12.04918, 5.406633, 4.550553, 5.443628)


def _cone():
    lat1, lat2 = np.deg2rad(TRUE_LAT_1), np.deg2rad(TRUE_LAT_2)
    n = np.log(np.cos(lat1) / np.cos(lat2)) / np.log(np.tan(np.pi / 4 + lat2 / 2) / np.tan(np.pi / 4 + lat1 / 2))
    f = np.cos(lat1) * np.tan(np.pi / 4 + lat1 / 2) ** n / n
    rho0 = EARTH_RADIUS_M * f / np.tan(np.pi / 4 + np.deg2rad(ORIGIN_LAT) / 2) ** n
    return n, f, rho0


def project(lat, lon):
    """Lambert conformal ``(x, y)`` in metres of ``(lat, lon)`` in degrees."""
    n, f, rho0 = _cone()
    rho = EARTH_RADIUS_M * f / np.tan(np.pi / 4 + np.deg2rad(lat) / 2) ** n
    theta = n * np.deg2rad(np.asarray(lon, dtype=np.float64) - ORIGIN_LON)
    return rho * np.sin(theta), rho0 - rho * np.cos(theta)


def unproject(x, y):
    """``(lat, lon)`` in degrees of Lambert conformal ``(x, y)`` in metres."""
    n, f, rho0 = _cone()
    rho = np.hypot(x, rho0 - y)
    lat = np.rad2deg(2 * np.arctan((EARTH_RADIUS_M * f / rho) ** (1 / n)) - np.pi / 2)
    lon = ORIGIN_LON + np.rad2deg(np.arctan2(x, rho0 - y) / n)
    return lat, lon


def output_grid():
    """``(lat, lon)`` float64 arrays of shape ``(450, 450)``, south to north by west to east."""
    x_sw, y_sw = project(*SOUTH_WEST)
    x_ne, y_ne = project(*NORTH_EAST)
    offsets = (np.arange(GRID_POINTS) - (GRID_POINTS - 1) / 2) * GRID_SPACING_M
    x, y = np.meshgrid((x_sw + x_ne) / 2 + offsets, (y_sw + y_ne) / 2 + offsets)
    return unproject(x, y)


def served_grid():
    """The 448 x 448 grid of the model output, one cell in from each edge."""
    lat, lon = output_grid()
    return lat[1:-1, 1:-1], lon[1:-1, 1:-1]
