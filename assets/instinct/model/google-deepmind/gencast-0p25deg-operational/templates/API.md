<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

### 4.2 The forecast endpoint

This AIM serves one forecast endpoint and two read-only endpoints:

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/inference` | Run an ensemble forecast from an initial condition sent as a NetCDF file. |
| `GET` | `/health` | HTTP 200 when the service is ready. Forwards to `/healthz`. |
| `GET` | `/v1/models` | The model this container serves, as `data[0].id`. |

### 4.3 Request body

| Field | Type | Default | Purpose |
|---|---|---|---|
| `input_netcdf_b64` | string | `""` | The initial condition inline: a base64-encoded NetCDF file in the layout of the GenCast example datasets, holding the 0.25-degree fields at the initial time and 12 hours earlier. |
| `input_netcdf_path` | string | `""` | The same file, named relative to `AIM_INPUT_PATH`. Preferred: a 0.25-degree file is about 0.7 GB for two times. |
| `init_time` | string | latest possible time in the file | Initial time, `YYYY-MM-DDTHH:MM` in UTC. The file must also hold the fields 12 hours earlier. |
| `forecast_steps` | integer | `1` | Number of 12-hour steps, from 1 to 30 (15 days). |
| `num_samples` | integer | `1` | Ensemble members, from 1 to 64. Members run one after another on the GPU. |
| `seed` | integer | random | Member `i` is drawn with `jax.random.fold_in(PRNGKey(seed), i)`, so the first members of a larger ensemble match a smaller one with the same seed. The seed used is returned. |
| `variables` | list of strings | all outputs | Output fields to write, for example `["2m_temperature", "geopotential"]`. |
| `levels` | list of integers | all 13 | Pressure levels (hPa) to write for the atmospheric fields, for example `[500, 850]`. |
| `output_dir` | string | `""` | Subdirectory of `AIM_OUTPUT_PATH` to write the forecast to. |
| `output_format` | string | `"netcdf"` | Only `"netcdf"` is supported. |
| `return_data_base64` | boolean | `false` | Also return the forecast file inline. Ask only for a few fields: each field is about 4 MB per member and lead time. |
| `conditioning_netcdf_b64` | string | `""` | Accepted and ignored. |

Send exactly one of `input_netcdf_b64` and `input_netcdf_path`. The file needs the dims `batch` (1), `time`, `level`,
`lat` (721, -90 to 90) and `lon` (1440), a `datetime` coordinate on `(batch, time)`, the static fields
`geopotential_at_surface` and `land_sea_mask`, the surface fields `2m_temperature`, `mean_sea_level_pressure`,
`10m_u_component_of_wind`, `10m_v_component_of_wind` and `sea_surface_temperature` (NaN over land), and `temperature`,
`geopotential`, `u_component_of_wind`, `v_component_of_wind`, `vertical_velocity` and `specific_humidity` on the 13
levels 50 to 1000 hPa. The GenCast example datasets in `gs://dm_graphcast/gencast/dataset/` have this layout.
Fields at later times in the file are not read by the forecast.

For testing, the image holds the ERA5 example of 2019-03-29 in `/workspace/inputs`
(`source-era5_date-2019-03-29_res-0.25_levels-13_steps-04.nc`, six 12-hourly times from 2019-03-29T00:00); the
earliest `init_time` there is `2019-03-29T12:00`. The operational checkpoint was fine-tuned on HRES-fc0 data, so
HRES initial conditions match it best; ERA5 inputs also work.

### 4.4 Example request

With the file under `AIM_INPUT_PATH`, a 4-member, 5-day forecast of three fields:

```bash
curl http://localhost:8000/v1/inference \
  -H "Content-Type: application/json" \
  -d '{"input_netcdf_path": "source-era5_date-2019-03-29_res-0.25_levels-13_steps-04.nc",
       "init_time": "2019-03-29T12:00", "forecast_steps": 10, "num_samples": 4, "seed": 0,
       "variables": ["2m_temperature", "mean_sea_level_pressure", "geopotential"], "levels": [500]}'
```

With the file sent inline, from a request body written to disk, since the encoded file is too large for a shell
argument:

```bash
python3 -c 'import base64, json, sys; print(json.dumps({"input_netcdf_b64": base64.b64encode(open(sys.argv[1], "rb").read()).decode(), "forecast_steps": 2}))' input.nc > request.json
curl http://localhost:8000/v1/inference -H "Content-Type: application/json" -d @request.json
```

### 4.5 Response

```json
{
  "output_path": "/tmp/weather/output/forecast_1791800000000_3f9c2a1b.nc",
  "output_format": "netcdf",
  "dims": {"time": 1, "member": 4, "lead_time": 10, "level": 1, "lat": 721, "lon": 1440},
  "variables": ["2m_temperature", "mean_sea_level_pressure", "geopotential"],
  "all_finite": true,
  "optimizations": {"checkpoint": "GenCast 0p25deg Operational <2022.npz", "attention": "triblockdiag_mha", "matmul_precision": "default", "compilation_cache": false},
  "init_time": "2019-03-29T12:00:00Z",
  "lead_time_hours": [12, 24, "...", 120],
  "num_samples": 4,
  "seed": 0,
  "timings_s": {"prepare_input": 0.0, "forecast": 0.0, "first_step": 0.0, "step_median": 0.0, "write": 0.0},
  "device_memory_peak_gb": 0.0
}
```

| Key | Purpose |
|---|---|
| `output_path` | The NetCDF forecast inside the container. Fields have dims `(time, member, lead_time, lat, lon)`, with `level` after `lead_time` for the atmospheric fields. |
| `lead_time_hours` | The forecast steps, 12 h to 12 h × `forecast_steps`. The initial condition is not repeated. |
| `all_finite` | `false` if a field holds a NaN or inf, apart from sea-surface temperature over land, which is undefined there. |
| `timings_s` | Input preparation, the forecast (the first step includes compilation on a cold start), and writing the file, in seconds. |
| `device_memory_peak_gb` | Peak GPU memory JAX reports, when the device reports it. |
| `data_base64` | Present only with `return_data_base64: true`. |

### 4.6 Status codes

| Code | Meaning | Retry |
|---|---|---|
| `200` | Success. | — |
| `400` | Invalid request: no initial condition or both, a file that is not NetCDF or lacks the two times or a field the model reads, an unreadable `init_time`, `forecast_steps` or `num_samples` out of range, an unknown field or level, an output above `GENCAST_MAX_OUTPUT_GB`, or a path outside the input or output directory. | No. Correct the request. |
| `504` | The forecast ran longer than `GENCAST_REQUEST_TIMEOUT_S`. | With fewer members or steps per request. |

### 4.7 What to know before you deploy

**The checkpoint is not in the image.** The checkpoint and its four normalisation-statistics files, about 230 MB
together, are downloaded from Google DeepMind's public bucket (`https://storage.googleapis.com/dm_graphcast/gencast/`)
at the first start, checked against the bucket's MD5, and kept in `$AIM_CACHE_PATH`. Mount a persistent volume there,
as described in section 2, or mount a directory holding the five files and set `GENCAST_WEIGHTS_DIR` to it.

**Start-up compiles the model.** At every start, after loading the checkpoint, the service compiles the 12-hour
step with a short forecast from the first input under `AIM_INPUT_PATH` (the image's ERA5 example unless a directory
is mounted there). This takes minutes and a few hundred GB of host memory, and `/health` answers 200 only once it is
done; allow for it in readiness probes. With `GENCAST_WARMUP_COMPILE=0`, or no input under `AIM_INPUT_PATH`, the
first request compiles instead and needs a long client timeout. An input on a different grid or level set compiles
again on first use.

**Members run one after another.** A forecast's run time grows with `num_samples` × `forecast_steps`. Requests are
served one at a time; a second request waits for the first to finish. A request that runs longer than
`GENCAST_REQUEST_TIMEOUT_S` (6 hours by default) is answered with 504; run a larger ensemble as several requests
with different seeds, or raise the limit.

**Forecasts are written inside the container.** Each request writes one file to `AIM_OUTPUT_PATH`, which defaults to
`/tmp/weather/output`. Mount a volume and set `AIM_OUTPUT_PATH` to keep them, and remove old files. Every field at
every level for one member and step is about 350 MB; use `variables` and `levels` to keep files small.

**The example input is Copernicus data.** The ERA5 file in `/workspace/inputs` contains modified Copernicus Climate
Change Service information 2019, under the
[Licence to Use Copernicus Products](https://apps.ecmwf.int/datasets/licences/copernicus/). Keep this attribution if
you pass the file on. The full attribution is in `/workspace/NOTICE.md`.

**Profiles.** This AIM has one profile, `bentoml-mi300x-fp32-tp1-latency`, of type `optimized`. It is selected
automatically on MI300X.
