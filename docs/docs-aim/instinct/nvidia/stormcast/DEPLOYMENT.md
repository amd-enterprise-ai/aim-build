<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# AMD Inference Microservice deployment guide

This guide gives step-by-step instructions to deploy the AMD Inference Microservice (AIM) container for the
nvidia/stormcast model in different environments. Follow these instructions to run the model on AMD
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
  -e AIM_ID=nvidia/stormcast \
  -e AIM_PROFILE_ID=bentoml-mi300x-fp32-tp1-latency \
  -v /path/to/model-cache:/workspace/model-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8000:8000 \
  amdenterpriseai/aim-instinct-target-stormcast-model-nvidia-stormcast:2026.26.0
```

### 1.2 Customizing deployment with environment variables

Customize your deployment with optional environment variables:

```bash
docker run \
  -e AIM_ID=nvidia/stormcast \
  -e AIM_PROFILE_ID=bentoml-mi300x-fp32-tp1-latency \
  -e AIM_CACHE_PATH=/workspace/model-cache \
  -e AIM_LOG_LEVEL=INFO \
  -e AIM_PORT=8080 \
  -v /path/to/model-cache:/workspace/model-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8080:8080 \
  amdenterpriseai/aim-instinct-target-stormcast-model-nvidia-stormcast:2026.26.0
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
  -e AIM_ID=nvidia/stormcast \
  -e AIM_PROFILE_ID=bentoml-mi300x-fp32-tp1-latency \
  -e AIM_CACHE_PATH=/mnt/aim-cache \
  -v /path/to/model-cache:/mnt/aim-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8000:8000 \
  amdenterpriseai/aim-instinct-target-stormcast-model-nvidia-stormcast:2026.26.0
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
          image: amdenterpriseai/aim-instinct-target-stormcast-model-nvidia-stormcast:2026.26.0
          imagePullPolicy: Always
          env:
            - name: AIM_ID
              value: "nvidia/stormcast"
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

## 5. Advanced deployment scenarios

### 5.1 Selecting a different profile

Each profile of this AIM is pinned with `AIM_PROFILE_ID`. The profile identifier is the filename of the profile
without the `.yaml` extension. The [README](README.md) lists the available profiles and their accelerator counts.

```bash
docker run \
  -e AIM_ID=nvidia/stormcast \
  -e AIM_PROFILE_ID=<PROFILE_ID> \
  -v /path/to/model-cache:/workspace/model-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8000:8000 \
  amdenterpriseai/aim-instinct-target-stormcast-model-nvidia-stormcast:2026.26.0
```

Section 1.1 describes how the runtime uses `AIM_PROFILE_ID`. If the profile uses a different number of accelerators
than the default profile, change the accelerator count under `resources` in the section 3.1 manifest to match.

## 6. Monitoring and troubleshooting

### 6.1 Getting help on the commands

A general help command is available as follows:

```bash
docker run \
  amdenterpriseai/aim-instinct-target-stormcast-model-nvidia-stormcast:2026.26.0 \
  --help
```

A help command for specific subcommands is also available:

```bash
docker run \
  amdenterpriseai/aim-instinct-target-stormcast-model-nvidia-stormcast:2026.26.0 \
  <subcommand> --help
```

### 6.2 Enabling detailed logging

```bash
docker run \
  -e AIM_LOG_LEVEL=DEBUG \
  -e AIM_ID=nvidia/stormcast \
  -e AIM_PROFILE_ID=bentoml-mi300x-fp32-tp1-latency \
  -v /path/to/model-cache:/workspace/model-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8000:8000 \
  amdenterpriseai/aim-instinct-target-stormcast-model-nvidia-stormcast:2026.26.0
```

### 6.3 Checking profile selection results

It is possible to check which profile AIM selects from the given environment variables.

```bash
docker run \
  -e AIM_ID=nvidia/stormcast \
  -e AIM_ACCELERATOR_COUNT=1 \
  -e AIM_PRECISION=fp32 \
  -e AIM_ACCELERATOR_MODEL=MI300X \
  amdenterpriseai/aim-instinct-target-stormcast-model-nvidia-stormcast:2026.26.0 \
  dry-run
```

### 6.4 List available profiles

```bash
docker run \
  amdenterpriseai/aim-instinct-target-stormcast-model-nvidia-stormcast:2026.26.0 \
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
