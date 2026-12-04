<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

### 4.2 The forecast endpoint

This AIM serves one forecast endpoint and two read-only endpoints:

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/inference` | Run an ensemble forecast from an initial condition sent as a GRIB2 file. |
| `GET` | `/health` | HTTP 200 when the service is ready. Forwards to `/healthz`. |
| `GET` | `/v1/models` | The model this container serves, as `data[0].id`. |

### 4.3 Request body

| Field | Type | Default | Purpose |
|---|---|---|---|
| `input_grib_b64` | string | `""` | The initial condition inline: a base64-encoded GRIB2 file with the 0.25-degree step-0 fields at the initial time and 6 hours earlier, as ECMWF Open Data publishes them. |
| `input_grib_path` | string | `""` | The same file, named relative to `AIM_INPUT_PATH`. Preferred for large files. |
| `init_time` | string | latest time in the file | Initial time, `YYYY-MM-DDTHH:MM` in UTC. Only needed when the file holds more than two times, or with `input_dir`. |
| `forecast_steps` | integer | `1` | Number of 6-hour steps, from 1 to 40. |
| `num_samples` | integer | `1` | Ensemble members, from 1 to 16. Members run one after another, so time grows with the count. |
| `seed` | integer | random | Member `i` uses seed `seed + i`. The same seed gives the same forecast. |
| `initial_states` | string | `"analysis"` | `"analysis"` starts every member from the same input files. `"perturbed"` starts member `i` from perturbed member `pf<i+1>` under `members/` in the input directory. |
| `variables` | list of strings | all outputs | Output fields to write, for example `["2t", "msl", "z_500"]`. |
| `input_dir` | string | `""` | Instead of a file: a subdirectory of `AIM_INPUT_PATH` with one `YYYYMMDDHH.grib2` file per time, read at `init_time`. |
| `output_dir` | string | `""` | Subdirectory of `AIM_OUTPUT_PATH` to write the forecast to. |
| `output_format` | string | `"netcdf"` | Only `"netcdf"` is supported. |
| `return_data_base64` | boolean | `false` | Also return the forecast file inline. Ask only for a few fields: each field is about 2 MB per member and lead time. |

Send exactly one of `input_grib_b64`, `input_grib_path` and `input_dir`. The file needs every field the model reads:
surface, soil, wave and pressure-level fields on 14 levels, about 112 GRIB messages per time. Concatenating two ECMWF
Open Data step-0 files 6 hours apart (`cat 2026100118.grib2 2026100200.grib2`) gives a valid input.

For testing, the image also holds ECMWF Open Data analyses from 2026-10-01T00:00 to 2026-10-10T18:00 every 6 hours, in
`/workspace/inputs`, which `input_dir` reads; the earliest `init_time` there is `2026-10-01T06:00`. It also holds perturbed members 1
and 2 of the ECMWF ensemble at 2026-10-01T18:00, 2026-10-02T00:00, 2026-10-02T18:00 and 2026-10-03T00:00, so
`initial_states: "perturbed"`, which needs `input_dir`, works with up to 2 members at `2026-10-02T00:00` and `2026-10-03T00:00`. To forecast from
other times with `input_dir`, mount a directory of files in the same layout over `AIM_INPUT_PATH`: one `YYYYMMDDHH.grib2` file per time
with the 0.25-degree step-0 fields, and `members/pf01/`, `members/pf02/`, ... in the same layout for perturbed starts.

### 4.4 Example request

With the file mounted under `AIM_INPUT_PATH`:

```bash
curl http://localhost:8000/v1/inference \
  -H "Content-Type: application/json" \
  -d '{"input_grib_path": "input.grib2", "forecast_steps": 20, "variables": ["2t", "msl", "z_500"], "num_samples": 4, "seed": 1000}'
```

With the file sent inline, from a request body written to disk, since the encoded file is too large for a shell argument:

```bash
python3 -c 'import base64, json, sys; print(json.dumps({"input_grib_b64": base64.b64encode(open(sys.argv[1], "rb").read()).decode(), "forecast_steps": 20, "variables": ["2t", "msl", "z_500"], "num_samples": 4, "seed": 1000}))' input.grib2 > request.json
curl http://localhost:8000/v1/inference -H "Content-Type: application/json" -d @request.json
```

### 4.5 Response

```json
{
  "output_path": "/tmp/weather/output/forecast_1791800000000_3f9c2a1b.nc",
  "output_format": "netcdf",
  "dims": {"time": 1, "member": 4, "lead_time": 21, "values": 542080},
  "variables": ["2t", "msl", "z_500"],
  "all_finite": true,
  "optimizations": {"precision": "checkpoint", "num_chunks": "default"},
  "init_time": "2026-10-01T06:00:00Z",
  "lead_time_hours": [0, 6, 12, "...", 120],
  "timings_s": {"prepare_input": 0.0, "forecast": 0.0, "per_member": [0.0, 0.0, 0.0, 0.0]},
  "num_samples": 4,
  "seeds": [1000, 1001, 1002, 1003],
  "initial_states": "analysis"
}
```

| Key | Purpose |
|---|---|
| `output_path` | The NetCDF forecast inside the container. Fields have dims `(time, member, lead_time, values)` on the N320 grid, with `latitude` and `longitude` per point. With one member there is no `member` dimension. |
| `lead_time_hours` | Every step, starting with the initial condition at 0 h. |
| `seeds` | The seed each member used; send `seed` again to repeat the forecast. |
| `all_finite` | `false` if a step holds a NaN or inf, apart from wave fields over land and snow and soil fields over sea, which are undefined there. |
| `data_base64` | Present only with `return_data_base64: true`. |

### 4.6 Status codes

| Code | Meaning | Retry |
|---|---|---|
| `200` | Success. | — |
| `400` | Invalid request: no initial condition or more than one, a file that is not GRIB or lacks the two times or a field the model reads, an unreadable `init_time`, `forecast_steps` or `num_samples` out of range, an unknown `initial_states`, no perturbed member for a member, an unknown field, a forecast too large to hold, or a path outside the input or output directory. | No. Correct the request. |

### 4.7 What to know before you deploy

**The checkpoint is not in the image.** The checkpoint `aifs-ens-crps-2.0.ckpt` and `lsm.grib`, about 2.6 GB together,
are downloaded from Hugging Face at the first start and kept in `$AIM_CACHE_PATH`. Mount a persistent volume there, as
described in section 2, or mount a directory holding both files and set `AIFS_WEIGHTS_DIR` to it. They are © ECMWF,
licensed [CC-BY-4.0](https://creativecommons.org/licenses/by/4.0/).

**The example inputs are ECMWF data.** The files in `/workspace/inputs`, including the perturbed members under
`members/`, are ECMWF IFS forecast data (Open Data, 0.25 degree), © European Centre for Medium-Range Weather Forecasts
(ECMWF), 2026, accessed via Google Cloud and Amazon Web Services, licensed under CC-BY-4.0, with selected GRIB messages
joined into one file per time. Keep this attribution if you pass the files on. The full notice is in
`/workspace/NOTICE.md`.

**Forecasts are written inside the container.** Each request writes one file to `AIM_OUTPUT_PATH`, which defaults to
`/tmp/weather/output`. Mount a volume and set `AIM_OUTPUT_PATH` to keep them, and remove old files: each field takes
about 2 MB per member and lead time.

**The shipped profile (MI300X) is of type `optimized`.** It is selected automatically.
