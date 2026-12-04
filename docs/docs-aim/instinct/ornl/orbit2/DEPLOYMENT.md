<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# AMD Inference Microservice deployment guide

This guide gives step-by-step instructions to deploy the AMD Inference Microservice (AIM) container for the
ornl/orbit2 model in different environments. Follow these instructions to run the model on AMD
accelerators. This guide assumes a MI300X accelerator on the target system.

This AIM has an API of its own, shaped by what the model takes and returns. See
[Testing your deployment](#4-testing-your-deployment) for the endpoints and payloads of this model.

## Prerequisites

* AMD Instinct™ GPU with ROCm support (e.g., MI300X, MI325X)
* Docker installed and configured with GPU support
* A host directory for the model cache, if the model downloads its weights at first start

## 1. Docker deployment

### 1.1 Running the container

Set `AIM_PROFILE_ID` to one of the profiles listed in the [README](README.md). The runtime then uses that profile
and does not select a profile from the detected hardware.

```bash
mkdir -p /path/to/model-cache

docker run \
  -e AIM_ID=ornl/orbit2 \
  -e AIM_PROFILE_ID=bentoml-mi300x-fp32-tp1-latency \
  -v /path/to/model-cache:/workspace/model-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8000:8000 \
  amdenterpriseai/aim-instinct-target-orbit2-model-ornl-orbit2:2026.26.0
```

### 1.2 Customizing deployment with environment variables

Customize your deployment with optional environment variables:

```bash
docker run \
  -e AIM_ID=ornl/orbit2 \
  -e AIM_PROFILE_ID=bentoml-mi300x-fp32-tp1-latency \
  -e AIM_CACHE_PATH=/workspace/model-cache \
  -e AIM_LOG_LEVEL=INFO \
  -e AIM_PORT=8080 \
  -v /path/to/model-cache:/workspace/model-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8080:8080 \
  amdenterpriseai/aim-instinct-target-orbit2-model-ornl-orbit2:2026.26.0
```

Without `AIM_PROFILE_ID`, the runtime selects a profile from the detected hardware.
`AIM_ACCELERATOR_COUNT` changes the accelerator count that the selection uses. The runtime does not use it when
`AIM_PROFILE_ID` is set.

## 2. Model caching for production

This AIM has no separate model download step. If the model downloads its weights, it does so at service
startup and keeps them in `$AIM_CACHE_PATH`, which defaults to `/workspace/model-cache`.

Mount a persistent volume at that path, as shown in section 1.1. Without the mount, the container downloads the
weights again at each start.

If the cache must be at a different path, set `AIM_CACHE_PATH` and mount the volume at the same path:

```bash
docker run \
  -e AIM_ID=ornl/orbit2 \
  -e AIM_PROFILE_ID=bentoml-mi300x-fp32-tp1-latency \
  -e AIM_CACHE_PATH=/mnt/aim-cache \
  -v /path/to/model-cache:/mnt/aim-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8000:8000 \
  amdenterpriseai/aim-instinct-target-orbit2-model-ornl-orbit2:2026.26.0
```

The first start is slower than later starts, because it downloads the weights. Size the volume for the model
checkpoint, and keep it writable.

## 3. Kubernetes deployment

### 3.1 Deployment

It is possible to deploy AIM with Kubernetes. This section gives a sample Kubernetes deployment manifest.

Create `deployment.yaml` with the following content:

```yaml
apiVersion: apps/v1
kind: Deployment
metadata:
  name: minimal-aim-deployment
  labels:
    app: minimal-aim-deployment
spec:
  progressDeadlineSeconds: 3600
  replicas: 1
  selector:
    matchLabels:
      app: minimal-aim-deployment
  template:
    metadata:
      labels:
        app: minimal-aim-deployment
    spec:
      containers:
        - name: minimal-aim-deployment
          image: amdenterpriseai/aim-instinct-target-orbit2-model-ornl-orbit2:2026.26.0
          imagePullPolicy: Always
          env:
            - name: AIM_ID
              value: "ornl/orbit2"
            - name: AIM_PROFILE_ID
              value: "bentoml-mi300x-fp32-tp1-latency"
            - name: AIM_CACHE_PATH
              value: "/workspace/model-cache"
            - name: AIM_LOG_LEVEL_ROOT
              value: "INFO"
            - name: AIM_LOG_LEVEL
              value: "INFO"
            - name: AIM_PORT
              value: "8000"
          ports:
            - name: http
              containerPort: 8000
          resources:
            requests:
              memory: "64Gi"
              cpu: "8"
              amd.com/gpu: "1"
            limits:
              memory: "64Gi"
              cpu: "8"
              amd.com/gpu: "1"
          startupProbe:
            httpGet:
              path: /healthz
              port: http
            periodSeconds: 10
            timeoutSeconds: 5
            failureThreshold: 360
          readinessProbe:
            httpGet:
              path: /readyz
              port: http
            periodSeconds: 10
            timeoutSeconds: 5
            failureThreshold: 3
          livenessProbe:
            httpGet:
              path: /healthz
              port: http
            periodSeconds: 10
            timeoutSeconds: 5
            failureThreshold: 30
          volumeMounts:
            - name: model-cache
              mountPath: /workspace/model-cache
            - name: ephemeral-storage
              mountPath: /tmp
            - name: dshm
              mountPath: /dev/shm
      volumes:
        - name: model-cache
          persistentVolumeClaim:
            claimName: minimal-aim-model-cache
        - name: ephemeral-storage
          emptyDir:
            sizeLimit: 256Gi
        - name: dshm
          emptyDir:
            medium: Memory
            sizeLimit: 32Gi
```

The startup probe gives the start up to one hour: 360 checks at 10-second intervals. That covers a first start that
downloads weights, as described in section 2. The pod stays out of the service endpoints until this probe succeeds,
so no request reaches a model that is still loading. A later start reads the cache and succeeds much sooner.

The readiness probe checks `/readyz` every 10 seconds. After three failed checks (30 seconds) Kubernetes takes the
pod out of the service endpoints, so a worker that fails after a successful start stops receiving requests until it
recovers. The liveness probe below is slower on purpose and only restarts the container.

Kubernetes runs the liveness probe only after the startup probe succeeds. The liveness probe then accepts 30 failed
checks, which is five minutes, before it restarts the container. This tolerates a model that does more work after the
health endpoint answers.

The `memory` and `cpu` values above are a starting point. Raise them if the profile uses more than one accelerator,
because this AIM starts one worker process per accelerator, and each worker holds its own copy of
the model.

Create the cache volume claim in `pvc.yaml`:

```yaml
apiVersion: v1
kind: PersistentVolumeClaim
metadata:
  name: minimal-aim-model-cache
spec:
  accessModes:
    - ReadWriteOnce
  resources:
    requests:
      storage: 100Gi
```

Create a service configuration in the `service.yaml` file:

```yaml
apiVersion: v1
kind: Service
metadata:
  name: minimal-aim-deployment
  labels:
    app: minimal-aim-deployment
spec:
  type: ClusterIP
  ports:
    - name: http
      port: 80
      targetPort: 8000
  selector:
    app: minimal-aim-deployment
```

Customize the deployment further to fit your needs. Apply it to the Kubernetes cluster with `kubectl`:

```bash
kubectl apply -f . -n <YOUR_K8S_NAMESPACE>
```

## 4. Testing your deployment

To test the deployment, execute an API call. First find the pod, then set up port forwarding.

```bash
kubectl port-forward service/minimal-aim-deployment 8000:80 -n <YOUR_K8S_NAMESPACE>
```

After port forwarding starts, the API is available locally at `http://localhost:8000/`.

### 4.1 Health check

```bash
curl http://localhost:8000/healthz
```

The service answers with HTTP 200 when it is ready to accept requests. The startup probe and the liveness probe in
section 3.1 use it.

`/healthz` answers a `GET`. An AIM can also give an endpoint that reports the state in more detail. That endpoint
takes a `POST`, and the section below names it if this AIM has one.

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

## 5. Advanced deployment scenarios

### 5.1 Selecting a different profile

Each profile of this AIM is pinned with `AIM_PROFILE_ID`. The profile identifier is the filename of the profile
without the `.yaml` extension. The [README](README.md) lists the available profiles and their accelerator counts.

```bash
docker run \
  -e AIM_ID=ornl/orbit2 \
  -e AIM_PROFILE_ID=<PROFILE_ID> \
  -v /path/to/model-cache:/workspace/model-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8000:8000 \
  amdenterpriseai/aim-instinct-target-orbit2-model-ornl-orbit2:2026.26.0
```

Section 1.1 describes how the runtime uses `AIM_PROFILE_ID`. If the profile uses a different number of accelerators
than the default profile, change the accelerator count under `resources` in the section 3.1 manifest to match.

## 6. Monitoring and troubleshooting

### 6.1 Getting help on the commands

A general help command is available as follows:

```bash
docker run \
  amdenterpriseai/aim-instinct-target-orbit2-model-ornl-orbit2:2026.26.0 \
  --help
```

A help command for specific subcommands is also available:

```bash
docker run \
  amdenterpriseai/aim-instinct-target-orbit2-model-ornl-orbit2:2026.26.0 \
  <subcommand> --help
```

### 6.2 Enabling detailed logging

```bash
docker run \
  -e AIM_LOG_LEVEL=DEBUG \
  -e AIM_ID=ornl/orbit2 \
  -e AIM_PROFILE_ID=bentoml-mi300x-fp32-tp1-latency \
  -v /path/to/model-cache:/workspace/model-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8000:8000 \
  amdenterpriseai/aim-instinct-target-orbit2-model-ornl-orbit2:2026.26.0
```

### 6.3 Checking profile selection results

It is possible to check which profile AIM selects from the given environment variables.

```bash
docker run \
  -e AIM_ID=ornl/orbit2 \
  -e AIM_ACCELERATOR_COUNT=1 \
  -e AIM_PRECISION=fp32 \
  -e AIM_ACCELERATOR_MODEL=MI300X \
  amdenterpriseai/aim-instinct-target-orbit2-model-ornl-orbit2:2026.26.0 \
  dry-run
```

### 6.4 List available profiles

```bash
docker run \
  amdenterpriseai/aim-instinct-target-orbit2-model-ornl-orbit2:2026.26.0 \
  list-profiles
```

### 6.5 Common problems

* **The container restarts during the first start.** The manifest in section 3.1 gives the start one hour. If the
  model needs more, raise `failureThreshold` on the startup probe. Mount a persistent cache, so that later starts
  skip the download.
* **The container restarts after it answers on `/healthz`.** The liveness probe accepts five minutes of failed
  checks. If the model does more work after the health endpoint answers, and that work takes longer, raise
  `failureThreshold` on the liveness probe.
* **The container stops with a profile selection error.** The error message gives the cause.
  * If `AIM_PROFILE_ID` is set, the ID matches no profile of this AIM. Compare it with the [README](README.md) or the
    output of `list-profiles` (see section 6.4).
  * If the error lists profile IDs, the matching profiles must be selected explicitly. Set `AIM_PROFILE_ID` to one of
    them.
  * If no profile is compatible, the error counts the profiles per reason, such as `accelerator_mismatch` or
    `precision_mismatch`. Compare the `Detected Accelerator` and `Accelerator Count` lines in the log, and any
    `AIM_PRECISION` or `AIM_METRIC` you set, with the profile table in the [README](README.md). Or set
    `AIM_PROFILE_ID` to a profile from the README (see section 1.1).
* **`/healthz` does not answer yet.** The service binds the port only after the model is loaded. Read the container
  logs to see how far startup got.

## 7. Security considerations

* Use Kubernetes secrets or environment variables for sensitive credentials
* Implement appropriate network policies to restrict access to your deployment
* The model cache holds downloaded model weights. Restrict write access to it
