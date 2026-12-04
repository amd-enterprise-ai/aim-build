<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

### 4.2 The endpoints

This AIM forecasts weather. It does not serve an OpenAI-compatible chat API.

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/inference` | Run one StormCast forecast. |
| `GET` | `/v1/models` | Report the served model id. |
| `GET` | `/health` | Forward readiness to BentoML's `GET /healthz`. |

`/v1/inference` accepts `POST` only. `/v1/models` and `/health` accept `GET`. `GET /healthz` is the readiness probe in section 4.1. The harness polls `/healthz` directly. `/health` forwards to that probe and returns `{"status":"ok"}` when it answers 200.

`GET /v1/models` returns:

```json
{
  "object": "list",
  "data": [
    {"id": "nvidia/stormcast", "object": "model"}
  ]
}
```

### 4.3 Request body

`POST /v1/inference` takes these top-level fields:

| Field | Type | Default | Purpose |
|---|---|---|---|
| `synthetic` | boolean | `false` | Build a synthetic state and conditioning instead of reading NetCDF. |
| `input_netcdf_b64` | string | `""` | Base64 NetCDF of the 99-channel HRRR state. Required when `synthetic` is false. |
| `conditioning_netcdf_b64` | string | `""` | Base64 NetCDF of the 26-channel coarse-global conditioning, already on the HRRR grid. Required when `synthetic` is false. Ignored when `synthetic` is true. |
| `forecast_steps` | integer | `1` | One-hour steps to roll forward, from 1 to 48. Lead 0h in the output is the initial condition. |
| `init_time` | string | `""` | ISO 8601 analysis time for the output `time` axis. If empty, a `time` coordinate on the state NetCDF is used, otherwise a nominal epoch. |
| `output_dir` | string | `/tmp/stormcast/output` | Directory inside the container for the forecast NetCDF. A relative path is resolved under the default directory. The result must stay inside that directory or `AIM_DATA_DIR`. |
| `output_format` | string | `"netcdf"` | Only `"netcdf"` is accepted. |
| `return_data_base64` | boolean | `false` | Also return the forecast bytes as `data_base64`. The file named by `output_path` is still written. |
| `num_samples` | integer | `1` | Ensemble size, from 1 to 8. The same initial state is repeated and each member is an independent diffusion draw. |
| `seed` | integer | `0` | Seeds the whole ensemble once, from 0 through 2^63-1. The same seed and input draw the same diffusion noise. It does not pin member 0 when `num_samples` changes. Repeats are not guaranteed to match bit for bit. |

A real request is a 99-channel HRRR state on the 512 by 640 Lambert-conformal sub-grid, plus 26-channel conditioning on that same grid. For `forecast_steps` S, every conditioning variable must provide hourly leads `0h` through `S-1h`. Step k uses lead k to produce forecast lead `k+1` h. A legacy 2-D plane is accepted only for a one-step request and is treated as lead 0h. A multi-step request with one plane is rejected.

Work and output size grow linearly with `num_samples` and with `forecast_steps + 1` (the extra frame is lead 0h). The raw float32 size is `num_samples × (forecast_steps + 1) × 99 × 512 × 640 × 4` bytes. A request over 16 GiB is rejected even when `num_samples` and `forecast_steps` are each inside their own limits. The service runs one forecast at a time.

The service answers HTTP 400 with the reason in the body, before it writes a forecast, when:

* `output_format` is anything other than `netcdf`.
* `forecast_steps` is outside 1 to 48.
* `num_samples` is outside 1 to 8, or `seed` is outside 0 to 2^63-1.
* The combined output size is above 16 GiB.
* `init_time` is not empty and is not a valid ISO 8601 datetime.
* `synthetic` is false and `input_netcdf_b64` or `conditioning_netcdf_b64` is empty.
* A payload is not valid base64 or cannot be read as NetCDF.
* A NetCDF is missing a required channel, or a channel is not a 512 by 640 plane.
* Conditioning leads are missing, duplicated, or not whole hours. Leads may arrive in any order; each required hour must be present once.
* Conditioning `time` is not a single analysis time, or that time does not match the request or state analysis time.
* A multi-step request supplies a single 2-D conditioning plane.
* `output_dir` resolves outside the default output directory and `AIM_DATA_DIR`.

### 4.4 Example request

Synthetic one-step forecast, after the container is listening on port 8000:

```bash
curl http://localhost:8000/v1/inference \
  -H "Content-Type: application/json" \
  -d '{"synthetic": true, "forecast_steps": 1}'
```

The same request in Python:

```python
import requests

response = requests.post(
    "http://localhost:8000/v1/inference",
    json={"synthetic": True, "forecast_steps": 1},
    timeout=1800,
)

print(response.json()["output_path"])
```

The service timeout is 1800 seconds. Set the client timeout at least that high. The checkpoint is downloaded or loaded at startup, before `GET /healthz` returns 200. Wait for that probe. A later start that reuses a mounted cache is faster.

### 4.5 Request with a real HRRR state

`input_netcdf_b64` and `conditioning_netcdf_b64` are the base64 text of NetCDF files. The forecast file is written inside the container. Mount a directory if you need to read `output_path` from the host. Leave `return_data_base64` false unless you need the bytes in the response. Base64 makes the body about a third larger than the NetCDF.

```bash
curl http://localhost:8000/v1/inference \
  -H "Content-Type: application/json" \
  -d '{
    "synthetic": false,
    "forecast_steps": 1,
    "init_time": "2026-09-20T12:00:00",
    "input_netcdf_b64": "<base64 of the 99-channel HRRR state>",
    "conditioning_netcdf_b64": "<base64 of the 26-channel conditioning>"
  }'
```

### 4.6 Response

A successful response has this shape:

```json
{
  "output_path": "/tmp/stormcast/output/forecast_1790760224879644211.nc",
  "output_format": "netcdf",
  "dims": {"time": 1, "lead_time": 2, "sample": 1, "hrrr_y": 512, "hrrr_x": 640},
  "variables": ["u10m", "v10m", "t2m", "msl", "refc"],
  "all_finite": true,
  "optimizations": {"autocast": false, "sampler_steps": 18},
  "synthetic_input": false,
  "device": "cuda",
  "sample_diagnostics": {"axis_len": 1, "members_distinct": false, "max_abs_pairwise_diff": 0.0}
}
```

| Key | Purpose |
|---|---|
| `output_path` | Forecast NetCDF inside the container. Lead 0h is the initial condition, then one frame per requested hour. |
| `output_format` | Always `"netcdf"`. |
| `dims` | Axis order is `time`, `lead_time`, `sample`, `hrrr_y`, `hrrr_x`. `time` is the analysis time (length 1). `lead_time` is the horizon in hours, including lead 0h. `sample` is the ensemble member. `hrrr_y` and `hrrr_x` are the 512 by 640 grid. |
| `variables` | All 99 channel names in the file, in the model's channel order. The example shows five of them: the four surface channels and `refc`, the last channel. Each variable is stored on the five `dims` axes. |
| `all_finite` | `true` when every forecast value is finite. |
| `optimizations` | `autocast` and `sampler_steps` used for this process. |
| `synthetic_input` | `true` when the request set `synthetic` true. |
| `device` | Torch device that ran the forecast. ROCm reports `cuda`. |
| `sample_diagnostics` | `axis_len` is the written `sample` length. `members_distinct` is true when the final lead differs across members. `max_abs_pairwise_diff` is that difference on the first output channel. A one-member forecast reports `members_distinct: false`. |
| `data_base64` | Present only when `return_data_base64` is true. Base64 of the same NetCDF file. `output_path` is still set. |

`output_path` stays valid until retention deletes it. The service keeps the newest `STORMCAST_OUTPUT_KEEP` files named `forecast_*.nc` in that directory, always including the file just written. The default keep count is 4.

### 4.7 Status codes

| Code | Meaning | Retry |
|---|---|---|
| `200` | Forecast completed. The body is the envelope in section 4.6. | — |
| `200` | `GET /healthz`, or `GET /health` when that forward succeeds. The `/health` body is `{"status":"ok"}`. | — |
| `400` | A check in section 4.3 rejected the request. The body is `[{"error": "<reason>"}]`. | No. Correct the request. |
| `429` | A forecast is already in flight. The service admits one request at a time. | Yes, after the in-flight request finishes. |
| `503` | `GET /health` could not reach `/healthz`. The body is `{"status":"unavailable"}`. | Yes, after the service is up. |

A `400` is returned before a forecast file is written. The same body fails again. Any other server error answers `500` with BentoML's generic body, and the reason is in the server log.

### 4.8 What to know before you deploy

**Weights are not baked into the image.** Without a mounted snapshot, startup downloads `nvidia/stormcast-v1-era5-hrrr` into `$AIM_CACHE_PATH`, which defaults to `/workspace/model-cache`. Mount that path or the next start downloads again. Set `STORMCAST_WEIGHTS_DIR` to a snapshot of that package, with `model.yaml` and the `.mdlus` files at the directory root, to read the weights in place and skip the download. This model does not need a Hugging Face token.

**`GET /healthz` returns 200 only after that load.** The first start is the slow one. `STORMCAST_WARMUP_ON_STARTUP` defaults on. Later forecasts reuse the loaded model.

**One request is admitted at a time.** The service holds one loaded model. A second in-flight request gets HTTP 429 instead of waiting out the 1800-second timeout.

**The shipped profile (MI300X) is of type `optimized`.** It is selected automatically. It sets `STORMCAST_SAMPLER_STEPS=18`, the EDM diffusion step count, and `STORMCAST_AUTOCAST=0`. Both show up in `optimizations`.

**`tp1` in the profile name is one process on one accelerator.** A forecast is not split across accelerators.

**Run it on a discrete GPU.** The shipped profile targets the MI300X. MI300A APUs are not a supported target.
