<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

### 4.2 The endpoints

This AIM downscales weather fields. It does not serve an OpenAI-compatible chat API.

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/inference` | Run one CorrDiff downscaling request. |
| `GET` | `/v1/models` | Report the served model id. |
| `GET` | `/health` | Forward readiness to BentoML's `GET /healthz`. |

`/v1/inference` accepts `POST` only. `/v1/models` and `/health` accept `GET`. `GET /healthz` is the readiness probe in section 4.1. The harness polls `/healthz` directly. `/health` forwards to that probe and returns `{"status":"ok"}` when it answers 200.

`GET /v1/models` returns:

```json
{
  "object": "list",
  "data": [
    {"id": "nvidia/corrdiff", "object": "model"}
  ]
}
```

### 4.3 Request body

`POST /v1/inference` takes these top-level fields:

| Field | Type | Default | Purpose |
|---|---|---|---|
| `synthetic` | boolean | `false` | Build a synthetic coarse input instead of reading NetCDF. |
| `input_netcdf_b64` | string | `""` | Base64 NetCDF of the 12-variable coarse state. Required when `synthetic` is false. |
| `num_samples` | integer | `CORRDIFF_NUM_SAMPLES` (`2`) | Ensemble size, from 1 to 16. Each member is a separate diffusion draw and becomes one entry on the output `sample` axis. |
| `seed` | integer | `0` | Diffusion seed for the whole ensemble, from 0 to 2^63 - 1. The same seed and input draw the same noise. GPU kernels are not bit-deterministic, so repeated requests with the same seed agree closely but not exactly. The difference is small compared with the spread between seeds. |
| `init_time` | string | `""` | ISO 8601 analysis time for the output `time` axis. If empty, a `time` coordinate on the input NetCDF is used, otherwise a nominal epoch. |
| `output_dir` | string | `/tmp/corrdiff/output` | Directory inside the container for the output NetCDF. A relative path is resolved under the default directory. The result must stay inside that directory or `AIM_DATA_DIR`. |
| `output_format` | string | `"netcdf"` | Only `"netcdf"` is accepted. |
| `return_data_base64` | boolean | `false` | Also return the output bytes as `data_base64`. The file named by `output_path` is still written. |
| `forecast_steps` | integer | `1` | Accepted for a uniform signature. CorrDiff writes one instantaneous map per member and does not use the value. |
| `conditioning_netcdf_b64` | string | `""` | Accepted for a uniform signature. Not used. |

A real request is the 12 CorrDiff-Taiwan input variables, `tcwv`, `z500`, `t500`, `u500`, `v500`, `z850`, `t850`, `u850`, `v850`, `t2m`, `u10m`, `v10m`, on the regular 36 by 40 latitude-longitude grid over Taiwan at 0.25 degree spacing (latitude 19.25 to 28, longitude 116 to 125.75). Each variable is one plane. A leading length-1 axis such as `time` is accepted.

The service answers HTTP 400 with the reason in the body, before it writes an output file, when:

* `output_format` is anything other than `netcdf`.
* `num_samples` is outside 1 to 16, or `seed` is outside 0 to 2^63 - 1.
* `init_time` is not empty and is not a valid ISO 8601 datetime.
* `synthetic` is false and `input_netcdf_b64` is empty. An empty input never falls back to synthetic.
* `input_netcdf_b64` is not valid base64 or cannot be read as NetCDF.
* The input NetCDF is missing one of the 12 variables, or its fields do not stack to 12 two-dimensional planes.
* `output_dir` resolves outside the default output directory and `AIM_DATA_DIR`.

### 4.4 Example request

Synthetic three-member ensemble, after the container is listening on port 8000:

```bash
curl http://localhost:8000/v1/inference \
  -H "Content-Type: application/json" \
  -d '{"synthetic": true, "num_samples": 3}'
```

The same request in Python:

```python
import requests

response = requests.post(
    "http://localhost:8000/v1/inference",
    json={"synthetic": True, "num_samples": 3},
    timeout=1800,
)

print(response.json()["output_path"])
```

The service timeout is 1800 seconds. Set the client timeout at least that high. The checkpoint is downloaded or loaded at startup, before `GET /healthz` returns 200. Wait for that probe.

### 4.5 Request with a real coarse state

`input_netcdf_b64` is the base64 text of a NetCDF file. The output file is written inside the container. Mount a directory if you need to read `output_path` from the host. Leave `return_data_base64` false unless you need the bytes in the response. Base64 makes the body about a third larger than the NetCDF.

```bash
curl http://localhost:8000/v1/inference \
  -H "Content-Type: application/json" \
  -d '{
    "synthetic": false,
    "num_samples": 2,
    "init_time": "2026-09-22T00:00:00",
    "input_netcdf_b64": "<base64 of the 12-variable coarse state>"
  }'
```

### 4.6 Response

A successful response has this shape:

```json
{
  "output_path": "/tmp/corrdiff/output/forecast_1790939525547670286.nc",
  "output_format": "netcdf",
  "dims": {"time": 1, "sample": 3, "y": 448, "x": 448},
  "variables": ["mrr", "t2m", "u10m", "v10m"],
  "all_finite": true,
  "optimizations": {"number_of_steps": 8, "solver": "euler", "num_samples": 3},
  "synthetic_input": true,
  "sample_diagnostics": {
    "axis_len": 3,
    "per_member_mean_mrr": [16.920, 16.906, 16.910],
    "max_abs_pairwise_diff": 11.313,
    "members_distinct": true
  },
  "device": "cuda"
}
```

| Key | Purpose |
|---|---|
| `output_path` | Output NetCDF inside the container. Each variable is `(time, sample, y, x)`, with 2-D `lat` and `lon` coordinates over `(y, x)`. |
| `output_format` | Always `"netcdf"`. |
| `dims` | `time` is the analysis time (length 1). `sample` is the ensemble size of this request. `y` and `x` are the 448 by 448 curvilinear output grid. |
| `variables` | `mrr` (maximum radar reflectivity), `t2m`, `u10m`, and `v10m`. |
| `all_finite` | `true` when every output value is finite. |
| `optimizations` | The process settings `number_of_steps` and `solver`, and the `num_samples` this request used, which equals `sample_diagnostics.axis_len`. |
| `synthetic_input` | `true` when the request set `synthetic` true. |
| `sample_diagnostics` | Ensemble size, the mean `mrr` of each member, and whether the members differ. |
| `device` | Torch device that ran the forecast. ROCm reports `cuda`. |
| `data_base64` | Present only when `return_data_base64` is true. Base64 of the same NetCDF file. `output_path` is still set. |

`output_path` stays valid until retention deletes it. The service keeps the newest `CORRDIFF_OUTPUT_KEEP` files named `forecast_*.nc` in that directory, always including the file just written. The default keep count is 4.

### 4.7 Status codes

| Code | Meaning | Retry |
|---|---|---|
| `200` | Downscaling completed. The body is the envelope in section 4.6. | — |
| `200` | `GET /healthz`, or `GET /health` when that forward succeeds. The `/health` body is `{"status":"ok"}`. | — |
| `400` | A check in section 4.3 rejected the request. The body is `[{"error": "<reason>"}]`. | No. Correct the request. |
| `429` | A forecast is already in flight. The service admits one request at a time. | Yes, after the in-flight request finishes. |
| `503` | `GET /health` could not reach `/healthz`. The body is `{"status":"unavailable"}`. | Yes, after the service is up. |

A `400` is returned before an output file is written. The same body fails again. Any other server error answers `500` with BentoML's generic body, and the reason is in the server log.

### 4.8 What to know before you deploy

**Weights are not baked into the image.** Without mounted weights, startup reads `checkpoints/diffusion.mdlus` and `checkpoints/regression.mdlus`, 640 MB unpacked, out of the NGC package `nvidia/modulus/corrdiff_inference_package` version 1 with HTTP range requests. It saves them under `$AIM_CACHE_PATH/corrdiff/checkpoints`, where `$AIM_CACHE_PATH` defaults to `/workspace/model-cache`. Mount that path or the next start downloads again. To skip the download, set `CORRDIFF_WEIGHTS_DIR` to a directory that holds both `.mdlus` files, or `corrdiff_inference_package.zip`, from which the loader extracts them into the cache. A directory with neither is ignored. The loader checks the SHA-256 digest of each checkpoint and refuses others, since the statistics below are fitted to these networks. This model does not need an NGC or Hugging Face token.

**The sample dataset is never downloaded.** The NGC package also holds a sample dataset under CC BY-NC-ND 4.0, from which the upstream loader reads the output grid and the normalization statistics. This AIM uses its own instead, derived from public ERA5 and Central Weather Administration data and listed in `/workspace/NOTICE.md`. The checkpoints are under Apache 2.0.

**`GET /healthz` returns 200 only after that load.** The first start is the slow one. `CORRDIFF_WARMUP_ON_STARTUP` defaults on. Later requests reuse the loaded model.

**The first request for each ensemble size compiles GPU kernels.** That request is much slower than later ones, and more so for a larger ensemble. Repeat requests of a size already seen reuse the compiled kernels.

**One request is admitted at a time.** The ensemble settings live on the one loaded model. A second in-flight request gets HTTP 429 instead of waiting out the 1800-second timeout.

**The shipped profile (MI300X) is of type `optimized`.** It is selected automatically. It sets `CORRDIFF_NUMBER_OF_STEPS=8`, the diffusion step count, `CORRDIFF_SOLVER=euler`, the ODE solver, and `CORRDIFF_NUM_SAMPLES=2`, the ensemble size of a request that omits `num_samples`. Those are also the engine defaults. `heun` is the other accepted solver. `optimizations` reports the step count, the solver, and the ensemble size the request used.

**`tp1` in the profile name is one process on one accelerator.** An ensemble is not split across accelerators.

**Run it on a discrete GPU.** The MI300X profile is the GPU target. MI300A APUs are not supported.
