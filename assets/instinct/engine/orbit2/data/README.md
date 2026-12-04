<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# ORBIT-2 `/v1/inference` input contract

`POST /v1/inference` accepts either:

- `{"synthetic": true}` — built-in smoke sample, or
- `{"input_netcdf_b64": "<base64 NetCDF>"}` — a real coarse global snapshot.

Do not send both. The two modes are mutually exclusive.

## Real NetCDF payload

The file is a regular 1-D `lat`/`lon` grid in **raw physical units**. Variable
names and order must match `model_runner.DEFAULT_VARS` (23 fields):

| Group | Names |
| --- | --- |
| Static (4) | `land_sea_mask`, `orography`, `lattitude` (upstream spelling), `landcover` |
| Surface (7) | `2m_temperature`, `2m_temperature_max`, `2m_temperature_min`, `10m_u_component_of_wind`, `10m_v_component_of_wind`, `total_precipitation_24hr`, `volumetric_soil_water_layer_1` |
| Upper-air (12) | `temperature_*`, `u_component_of_wind_*`, `v_component_of_wind_*`, `specific_humidity_*` at **200, 500, and 850 hPa** |

There is no mean-sea-level-pressure input.

The four static fields may be omitted. The runner fills them from the
checkpoint's shipped 0.25° `.npy` arrays (and coarsens them if the payload grid
is a whole-number multiple of that grid).

Latitude is adapted onto ORBIT-2's pole-exclusive **ascending** grid
(`lat[k] = -90 + res*k`). ERA5 north-to-south, pole-inclusive 721×1440 cubes are
flipped and the extra pole row is dropped to 720×1440. After that, the axis
must match the model grid; irregular or shifted latitude is rejected.

Longitude is accepted in either of two conventions, both regular and on that
same resolution:

- `0 … 360-res` (`lon[k] = res*k`), ORBIT-2's own axis, used as-is;
- `-180 … 180-res` (`lon[k] = -180 + res*k`). Every field supplied in the file,
  including statics, is rolled onto `0 … 360` before any omitted statics are
  filled. The shipped `.npy` arrays are already in model order, so they are
  applied only after that roll.

Any other longitude axis is rejected.

A servable grid is `div*180` by `div*360` (for example 720×1440 at 0.25°,
180×360 at 1.0°). Output is 4× finer `total_precipitation_24hr` in mm/day,
clamped at zero.

Both published checkpoints are fine-tuned on one grid: global 0.25° input,
downscaled to 0.0625°. Every other servable grid, the CPU profile's 1.0° among
them, is outside that training data and may give less accurate output.
