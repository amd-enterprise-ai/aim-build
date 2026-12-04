<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# AMD Inference Microservice deployment guide

This guide gives step-by-step instructions to deploy the AMD Inference Microservice (AIM) container for the
microsoft/aurora-v1-0p25deg-pretrained-large model in different environments. Follow these instructions to run the model on AMD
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
  -e AIM_ID=microsoft/aurora-v1-0p25deg-pretrained-large \
  -e AIM_PROFILE_ID=bentoml-mi300x-fp32-tp1-latency \
  -v /path/to/model-cache:/workspace/model-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8000:8000 \
  amdenterpriseai/aim-instinct-target-aurora-model-microsoft-aurora-v1-0p25deg-pretrained-large:2026.24.0
```

### 1.2 Customizing deployment with environment variables

Customize your deployment with optional environment variables:

```bash
docker run \
  -e AIM_ID=microsoft/aurora-v1-0p25deg-pretrained-large \
  -e AIM_PROFILE_ID=bentoml-mi300x-fp32-tp1-latency \
  -e AIM_CACHE_PATH=/workspace/model-cache \
  -e AIM_LOG_LEVEL=INFO \
  -e AIM_PORT=8080 \
  -v /path/to/model-cache:/workspace/model-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8080:8080 \
  amdenterpriseai/aim-instinct-target-aurora-model-microsoft-aurora-v1-0p25deg-pretrained-large:2026.24.0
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
  -e AIM_ID=microsoft/aurora-v1-0p25deg-pretrained-large \
  -e AIM_PROFILE_ID=bentoml-mi300x-fp32-tp1-latency \
  -e AIM_CACHE_PATH=/mnt/aim-cache \
  -v /path/to/model-cache:/mnt/aim-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8000:8000 \
  amdenterpriseai/aim-instinct-target-aurora-model-microsoft-aurora-v1-0p25deg-pretrained-large:2026.24.0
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
          image: amdenterpriseai/aim-instinct-target-aurora-model-microsoft-aurora-v1-0p25deg-pretrained-large:2026.24.0
          imagePullPolicy: Always
          env:
            - name: AIM_ID
              value: "microsoft/aurora-v1-0p25deg-pretrained-large"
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

### 4.2 The forecast endpoint

This AIM serves one forecast endpoint and two read-only endpoints:

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/inference` | Run a forecast from an initial condition sent as a NetCDF file. The forecast is written to a NetCDF file. |
| `GET` | `/health` | HTTP 200 once the checkpoint is loaded. Forwards to `/healthz`. |
| `GET` | `/v1/models` | The model this container serves, as `data[0].id`. |

The forecast is written to disk. A full 0.25° roll-out is large, and base64 inflates it by about a third. Set
`return_data_base64` to also return the bytes in the response.

### 4.3 Request body

| Field | Type | Default | Purpose |
|---|---|---|---|
| `input_netcdf_path` | string | `""` | Initial condition, named relative to `AIM_INPUT_PATH`. Preferred: one initial condition is about 345 MB. |
| `input_netcdf_b64` | string | `""` | The same file sent inline, base64-encoded. Small inputs only. |
| `forecast_steps` | integer | `1` | Roll-out steps. One step is 6 hours. Values below 1 are treated as 1. |
| `output_format` | string | `"netcdf"` | Only `"netcdf"`. |
| `output_dir` | string | `""` | Subdirectory of `AIM_OUTPUT_PATH`. Empty uses the output root. |
| `return_data_base64` | boolean | `false` | Also return the NetCDF bytes inline. |
| `conditioning_netcdf_b64` | string | `""` | Ignored. This checkpoint takes no conditioning field. |
| `num_samples` | integer | `1` | Ignored. This checkpoint is deterministic. |

One of `input_netcdf_path` or `input_netcdf_b64` is required. Sending both is rejected.

The file must be written by `aurora.Batch.to_netcdf()`, which prefixes the variables with `surf_`, `static_` and
`atmos_`. A plain ERA5 NetCDF does not read as an Aurora batch and is rejected. The file needs two history steps
6 hours apart, surface `2t`, `10u`, `10v`, `msl`, static `lsm`, `z`, `slt`, and upper-air `z`, `u`, `v`, `t`, `q` on
the 13 standard ERA5 pressure levels (50 to 1000 hPa), on the ERA5 0.25° grid (721×1440). The model crops the grid to
720×1440.

The service rejects these before the model runs:

* `input_netcdf_path` and `input_netcdf_b64` together.
* Neither initial-condition field.
* `output_format` set to anything other than `netcdf`.
* `input_netcdf_path` when `AIM_INPUT_PATH` is unset, when the path leaves that directory, or when it names no file there.
* `output_dir` that resolves outside `AIM_OUTPUT_PATH`.

An input that lacks a variable, or has the wrong number of history steps or pressure levels, fails with an error that
names what is missing.

### 4.4 Example request

The image holds ten days of ERA5 in `/workspace/inputs`, 1 to 10 June 2022, as `<YYYY-MM-DD>_input.nc`;
`aurora_input.nc` is the first day. Mount your own files over that directory to use them:

```bash
curl -X POST http://localhost:8000/v1/inference \
  -H 'Content-Type: application/json' \
  -d '{"input_netcdf_path": "aurora_input.nc", "forecast_steps": 4}'
```

`forecast_steps: 4` is a 24-hour forecast. The file contains lead times 0, 6, 12, 18 and 24 hours. Lead 0 is the
initial condition.

### 4.5 Response

A successful response has this shape:

```json
{
  "output_path": "/tmp/weather/output/forecast_1735689600000.nc",
  "output_format": "netcdf",
  "dims": {"time": 1, "lead_time": 5, "lat": 720, "lon": 1440, "level": 13},
  "variables": ["2t", "10u", "10v", "msl", "z", "u", "v", "t", "q"],
  "all_finite": true,
  "optimizations": {"autocast": false, "compile": true}
}
```

| Key | Purpose |
|---|---|
| `output_path` | Absolute path of the NetCDF file inside the container. |
| `output_format` | `"netcdf"`. |
| `dims` | Size of each axis. `lead_time` is `forecast_steps + 1`, because lead 0 is kept. |
| `variables` | Surface `2t`, `10u`, `10v`, `msl` and upper-air `z`, `u`, `v`, `t`, `q`. |
| `all_finite` | `true` when every value in the file is finite. |
| `optimizations` | Whether reduced precision (`AURORALG_AUTOCAST`) and graph compilation (`AURORALG_COMPILE`) were on. |
| `data_base64` | Present only with `return_data_base64: true`. The NetCDF bytes. |

Surface variables have dimensions `(time, lead_time, lat, lon)`. Upper-air variables have
`(time, lead_time, level, lat, lon)`. `time` holds one entry per initial condition in the input file. `lead_time` is
the horizon in hours.

### 4.6 What to know before you deploy

**Each roll-out step is 6 hours.** A horizon of N days takes 4N steps.

**The checkpoint is not in the image.** `aurora-0.25-pretrained.ckpt`, about 4.7 GiB, is downloaded from Hugging Face
at the first start and kept in `$AIM_CACHE_PATH`. Mount a persistent volume there, as described in section 2, or mount
a directory holding the checkpoint and set `AURORALG_WEIGHTS_DIR` to it. The weights are
[MIT](https://huggingface.co/microsoft/aurora), Copyright (c) Microsoft Corporation.

**The example inputs are Copernicus data.** The ERA5 files in `/workspace/inputs` contain modified Copernicus Climate
Change Service information 2022, from the WeatherBench 2 copy of ERA5, under the
[Licence to Use Copernicus Products](https://apps.ecmwf.int/datasets/licences/copernicus/). The full attribution is in
`/workspace/NOTICE.md`.

**Forecasts are written inside the container.** Each request writes one file to `AIM_OUTPUT_PATH`, which defaults to
`/tmp/weather/output`. Mount a volume there to keep them. Nothing prunes that directory.

**The first request is slower.** The shipped profile turns on graph compilation, which runs on the first request.

**A request may run for 30 minutes.** The service allows 1800 seconds per request. Set the client timeout at least
that high.

**This model does not need a Hugging Face token.**

**The shipped profile (MI300X) is of type `optimized`.** It is selected automatically.

### 4.7 Runtime settings

| Variable | Default | Effect |
|---|---|---|
| `AIM_INPUT_PATH` | `/workspace/inputs` | Directory `input_netcdf_path` resolves against. Empty refuses that field. |
| `AIM_OUTPUT_PATH` | `/tmp/weather/output` | Where forecasts are written. |
| `AIM_CACHE_PATH` | `/workspace/model-cache` | Where the downloaded checkpoint is kept. |
| `AIM_PORT` | `8000` | Service port. |
| `AURORALG_AUTOCAST` | off | Reduced precision (bf16). |
| `AURORALG_COMPILE` | on in the shipped profile | Graph compilation. Slower first request, faster after. |
| `AURORALG_WEIGHTS_DIR` | unset | Load the checkpoint from this directory instead of downloading it. For air-gapped hosts. |
| `AURORALG_WARMUP_ON_STARTUP` | on | Load the checkpoint during startup rather than on the first request. |
| `AURORALG_CHECKPOINT` | `aurora-0.25-pretrained.ckpt` | Checkpoint filename. |

The shipped profile also sets `TORCH_BLAS_PREFER_HIPBLASLT=1` and `TORCH_ALLOW_TF32_CUBLAS_OVERRIDE=0`, which keep the
model at fp32.

## 5. Advanced deployment scenarios

### 5.1 Selecting a different profile

Each profile of this AIM is pinned with `AIM_PROFILE_ID`. The profile identifier is the filename of the profile
without the `.yaml` extension. The [README](README.md) lists the available profiles and their accelerator counts.

```bash
docker run \
  -e AIM_ID=microsoft/aurora-v1-0p25deg-pretrained-large \
  -e AIM_PROFILE_ID=<PROFILE_ID> \
  -v /path/to/model-cache:/workspace/model-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8000:8000 \
  amdenterpriseai/aim-instinct-target-aurora-model-microsoft-aurora-v1-0p25deg-pretrained-large:2026.24.0
```

Section 1.1 describes how the runtime uses `AIM_PROFILE_ID`. If the profile uses a different number of accelerators
than the default profile, change the accelerator count under `resources` in the section 3.1 manifest to match.

## 6. Monitoring and troubleshooting

### 6.1 Getting help on the commands

A general help command is available as follows:

```bash
docker run \
  amdenterpriseai/aim-instinct-target-aurora-model-microsoft-aurora-v1-0p25deg-pretrained-large:2026.24.0 \
  --help
```

A help command for specific subcommands is also available:

```bash
docker run \
  amdenterpriseai/aim-instinct-target-aurora-model-microsoft-aurora-v1-0p25deg-pretrained-large:2026.24.0 \
  <subcommand> --help
```

### 6.2 Enabling detailed logging

```bash
docker run \
  -e AIM_LOG_LEVEL=DEBUG \
  -e AIM_ID=microsoft/aurora-v1-0p25deg-pretrained-large \
  -e AIM_PROFILE_ID=bentoml-mi300x-fp32-tp1-latency \
  -v /path/to/model-cache:/workspace/model-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8000:8000 \
  amdenterpriseai/aim-instinct-target-aurora-model-microsoft-aurora-v1-0p25deg-pretrained-large:2026.24.0
```

### 6.3 Checking profile selection results

It is possible to check which profile AIM selects from the given environment variables.

```bash
docker run \
  -e AIM_ID=microsoft/aurora-v1-0p25deg-pretrained-large \
  -e AIM_ACCELERATOR_COUNT=1 \
  -e AIM_PRECISION=fp32 \
  -e AIM_ACCELERATOR_MODEL=MI300X \
  amdenterpriseai/aim-instinct-target-aurora-model-microsoft-aurora-v1-0p25deg-pretrained-large:2026.24.0 \
  dry-run
```

### 6.4 List available profiles

```bash
docker run \
  amdenterpriseai/aim-instinct-target-aurora-model-microsoft-aurora-v1-0p25deg-pretrained-large:2026.24.0 \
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
