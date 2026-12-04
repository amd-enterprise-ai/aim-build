<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

### 4.2 The endpoints

This AIM downscales global weather fields. It does not serve an OpenAI-compatible chat API.

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/inference` | Run one ORBIT-2 downscaling request. |
| `GET` | `/v1/models` | Report the served model id. |
| `GET` | `/health` | Forward readiness to BentoML's `GET /healthz`. |

`/v1/inference` accepts `POST` only. `/v1/models` and `/health` accept `GET`. `GET /healthz` is the readiness probe in section 4.1. The harness polls `/healthz` directly. `/health` forwards to that probe and returns `{"status":"ok"}` when it answers 200.

`GET /v1/models` returns:

```json
{
  "object": "list",
  "data": [
    {"id": "ornl/orbit2", "object": "model"}
  ]
}
```

### 4.3 Request body

ORBIT-2 is diagnostic and deterministic. One coarse global snapshot goes in and one instantaneous map, 4 times finer in each direction, comes out. There is no roll-out and no ensemble, so the route takes no `forecast_steps` and no `num_samples`.

`POST /v1/inference` takes these top-level fields:

| Field | Type | Default | Purpose |
|---|---|---|---|
| `synthetic` | boolean | `false` | Build a synthetic global snapshot at `ORBIT2_INPUT_RES_DEG` instead of reading NetCDF. |
| `input_netcdf_b64` | string | `""` | Base64 NetCDF of the 23-variable coarse global snapshot. Required when `synthetic` is false. Send either this or `synthetic`, not both. |
| `output_dir` | string | `/tmp/orbit2/output` | Directory inside the container for the output NetCDF. A relative path is resolved under the default directory. The result must stay inside that directory or `AIM_DATA_DIR`. |
| `output_format` | string | `"netcdf"` | Only `"netcdf"` is accepted. |
| `return_data_base64` | boolean | `false` | Also return the output bytes as `data_base64`. The file named by `output_path` is still written. |

A real request holds 23 variables in raw physical units on a regular 1-D `lat` and `lon` grid:

* 4 static fields: `land_sea_mask`, `orography`, `lattitude` (the upstream spelling), and `landcover`. They may be omitted. The service then fills them from the checkpoint's 0.25 degree arrays, coarsened to the payload grid.
* 7 surface fields: `2m_temperature`, `2m_temperature_max`, `2m_temperature_min`, `10m_u_component_of_wind`, `10m_v_component_of_wind`, `total_precipitation_24hr`, and `volumetric_soil_water_layer_1`.
* 12 upper-air fields: `temperature`, `u_component_of_wind`, `v_component_of_wind`, and `specific_humidity`, each at 200, 500, and 850 hPa, named like `temperature_500`.

Each variable is one plane. A leading length-1 axis such as `time` is accepted.

The grid must be `div*180` by `div*360` at `1/div` degrees. The checkpoints are fine-tuned on 0.25 degrees (720 by 1440, served as 16 overlapping tiles). The service also accepts every other such grid, for example 1.0 degree (180 by 360, one untiled pass) or 0.5 degrees. Those grids are outside the training data and may give less accurate output (see section 4.8). ORBIT-2 uses a pole-exclusive, south-to-north latitude axis, `lat[k] = -90 + res*k`. An ERA5-style north-to-south axis is flipped, and a pole-inclusive 721 by 1440 cube loses its extra pole row. Longitude may run `0` to `360 - res` or `-180` to `180 - res`. The second form is rolled onto `0` to `360` before missing static fields are filled.

The service answers HTTP 400 with the reason in the body, before it writes an output file, when:

* `synthetic` is true and `input_netcdf_b64` is set, or neither is set. An empty input never falls back to synthetic.
* `output_format` is anything other than `netcdf`.
* `output_dir` resolves outside the default output directory and `AIM_DATA_DIR`.
* `input_netcdf_b64` is not valid base64 or cannot be read as NetCDF.
* The input has no `lat` and `lon` coordinates, or a variable is missing, has the wrong shape, or has a leading axis longer than 1.
* The latitude or longitude axis is not on ORBIT-2's regular grid, or the grid is not `div*180` by `div*360`.
* A static field is omitted on a grid that the shipped 0.25 degree array cannot be coarsened onto.

### 4.4 Example request

Synthetic global snapshot, after the container is listening on port 8000:

```bash
curl http://localhost:8000/v1/inference \
  -H "Content-Type: application/json" \
  -d '{"synthetic": true}'
```

The same request in Python:

```python
import requests

response = requests.post(
    "http://localhost:8000/v1/inference",
    json={"synthetic": True},
    timeout=1800,
)

print(response.json()["output_path"])
```

The service timeout is 1800 seconds. Set the client timeout at least that high. The checkpoint is downloaded or loaded at startup, before `GET /healthz` returns 200. Wait for that probe.

### 4.5 Request with a real coarse snapshot

`input_netcdf_b64` is the base64 text of a NetCDF file. The output file is written inside the container. Mount a directory if you need to read `output_path` from the host. Leave `return_data_base64` false unless you need the bytes in the response. At 0.25 degrees the output NetCDF is about 66 MB, and base64 makes it about a third larger.

```bash
curl http://localhost:8000/v1/inference \
  -H "Content-Type: application/json" \
  -d '{
    "input_netcdf_b64": "<base64 of the 23-variable coarse snapshot>"
  }'
```

### 4.6 Response

A successful response has this shape:

```json
{
  "output_path": "/tmp/orbit2/output/downscaled_1791373360560961239.nc",
  "output_format": "netcdf",
  "dims": {"lat": 2880, "lon": 5760},
  "variables": ["total_precipitation_24hr"],
  "all_finite": true,
  "optimizations": {"autocast": false, "compile": false},
  "synthetic_input": true,
  "device": "cuda",
  "input_grid": {"lat": 720, "lon": 1440, "resolution_deg": 0.25, "resolution_km": 28},
  "tiling": {"div": 4, "tiles": 16, "tile_shape": [184, 368], "overlap": 4},
  "pos_embed_interpolated": false
}
```

| Key | Purpose |
|---|---|
| `output_path` | Output NetCDF inside the container. The variable is `(lat, lon)` on 1-D coordinates, south to north and `0` to `360`. |
| `output_format` | Always `"netcdf"`. |
| `dims` | The output grid, 4 times the input grid in each direction. |
| `variables` | `total_precipitation_24hr` in mm/day, clamped at zero. |
| `all_finite` | `true` when every output value is finite. |
| `optimizations` | The process settings `autocast` and `compile`. |
| `synthetic_input` | `true` when the request set `synthetic` true. |
| `device` | Torch device that ran the forecast. ROCm reports `cuda`. |
| `input_grid` | The coarse grid the request was served on, in grid points, degrees, and kilometres. |
| `tiling` | How the input was split: `div` per axis, the tile count and shape, and the overlap in grid points. |
| `pos_embed_interpolated` | `true` when the learned position embedding was resampled for a tile shape the checkpoint was not trained on. It is `true` only at 1.0 degree, which runs as one untiled pass. |
| `data_base64` | Present only when `return_data_base64` is true. Base64 of the same NetCDF file. `output_path` is still set. |

`output_path` stays valid until retention deletes it. The service keeps the newest `ORBIT2_OUTPUT_KEEP` files named `downscaled_*.nc` in that directory, always including the file just written. The default keep count is 4.

### 4.7 Status codes

| Code | Meaning | Retry |
|---|---|---|
| `200` | Downscaling completed. The body is the envelope in section 4.6. | — |
| `200` | `GET /healthz`, or `GET /health` when that forward succeeds. The `/health` body is `{"status":"ok"}`. | — |
| `400` | A check in section 4.3 rejected the request. The body is `[{"error": "<reason>"}]`. | No. Correct the request. |
| `429` | A downscaling request is already in flight. The service admits one request at a time. | Yes, after the in-flight request finishes. |
| `503` | `GET /health` could not reach `/healthz`. The body is `{"status":"unavailable"}`. | Yes, after the service is up. |

A `400` is returned before an output file is written. The same body fails again. Any other server error answers `500` with BentoML's generic body, and the reason is in the server log.

An input that holds a NaN or an infinite value also answers `500`. The model carries those values into its output, and the server log reports non-finite pixels in the stitched output. Replace them before sending the request.

### 4.8 What to know before you deploy

**Weights are not baked into the image.** Without a mounted checkpoint, startup downloads it from the Hugging Face repository `jychoi-hpc/ORBIT-2` into `$AIM_CACHE_PATH`, which defaults to `/workspace/model-cache`. Mount that path or the next start downloads again. To skip the download, set `ORBIT2_WEIGHTS_DIR` to a directory that holds the checkpoint file and its six companions: `normalize_mean.npz`, `normalize_std.npz`, and the 0.25 degree `land_sea_mask`, `orography`, `lattitude`, and `landcover` `.npy` arrays. This model does not need a Hugging Face token.

**`ORBIT2_CHECKPOINT` picks the published fine-tune.** `9.5m` (the default) is the 9.5M-parameter global precipitation model. `126m` is the larger one. `aim-runtime evaluate` scores only `9.5m`, the checkpoint its reference was captured with, and is skipped with `126m`.

**`GET /healthz` returns 200 only after that load.** The first start is the slow one. `ORBIT2_WARMUP_ON_STARTUP` defaults on. Later requests reuse the loaded model.

**One request is admitted at a time.** The service holds one loaded model. A second in-flight request gets HTTP 429 instead of waiting out the 1800-second timeout.

**`ORBIT2_INPUT_RES_DEG` sets the synthetic grid.** It defaults to 0.25, the value the shipped profile sets. A real payload is always served on its own grid.

**Both fine-tunes are trained for 0.25 degree input.** They were fine-tuned to downscale daily global ERA5 fields and IMERG precipitation at 0.25 degrees (28 km) to IMERG precipitation at 0.0625 degrees (7 km), on data from 1998 to 2022, as 16 tiles of 184 by 368. Any other grid that section 4.3 accepts runs outside that training data and may give less accurate output. Send 0.25 degree input for the best results.

**The evaluate input is baked at build time.** The engine image holds a WeatherBench 2 ERA5 0.25 degree snapshot, which the build fetches over the network without a GPU. `aim-runtime benchmark` and `aim-runtime evaluate` use that snapshot. Evaluate reduces the precipitation forecast to 2 degree block means and four full-resolution crops on tile seams, and compares them with a reference that ships in the image, with a 0.05 mm/day tolerance. Runs on different devices all score 0.0003 mm/day against that reference, so evaluate does not depend on the GPU model. An image built with `SKIP_EVAL_FIXTURES=1` holds no snapshot. Benchmark and evaluate fail on it.

**The shipped profile (MI300X) is of type `optimized`.** It is selected automatically. It sets `ORBIT2_INPUT_RES_DEG=0.25`, `ORBIT2_AUTOCAST=0`, and `ORBIT2_COMPILE=0`. The last two show up in `optimizations`.

**`tp1` in the profile name is one process on one accelerator.** The tiles of one request run on that accelerator.

**Run it on a discrete GPU.** The shipped profile targets the MI300X. MI300A APUs are not a supported target.
