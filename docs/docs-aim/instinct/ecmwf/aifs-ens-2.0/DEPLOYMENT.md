<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# AMD Inference Microservice deployment guide

This guide gives step-by-step instructions to deploy the AMD Inference Microservice (AIM) container for the
ecmwf/aifs-ens-2.0 model in different environments. Follow these instructions to run the model on AMD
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
  -e AIM_ID=ecmwf/aifs-ens-2.0 \
  -e AIM_PROFILE_ID=bentoml-mi300x-bf16-tp1-latency \
  -v /path/to/model-cache:/workspace/model-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8000:8000 \
  amdenterpriseai/aim-instinct-target-aifs-model-ecmwf-aifs-ens-2-0:2026.25.0
```

### 1.2 Customizing deployment with environment variables

Customize your deployment with optional environment variables:

```bash
docker run \
  -e AIM_ID=ecmwf/aifs-ens-2.0 \
  -e AIM_PROFILE_ID=bentoml-mi300x-bf16-tp1-latency \
  -e AIM_CACHE_PATH=/workspace/model-cache \
  -e AIM_LOG_LEVEL=INFO \
  -e AIM_PORT=8080 \
  -v /path/to/model-cache:/workspace/model-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8080:8080 \
  amdenterpriseai/aim-instinct-target-aifs-model-ecmwf-aifs-ens-2-0:2026.25.0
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
  -e AIM_ID=ecmwf/aifs-ens-2.0 \
  -e AIM_PROFILE_ID=bentoml-mi300x-bf16-tp1-latency \
  -e AIM_CACHE_PATH=/mnt/aim-cache \
  -v /path/to/model-cache:/mnt/aim-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8000:8000 \
  amdenterpriseai/aim-instinct-target-aifs-model-ecmwf-aifs-ens-2-0:2026.25.0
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
          image: amdenterpriseai/aim-instinct-target-aifs-model-ecmwf-aifs-ens-2-0:2026.25.0
          imagePullPolicy: Always
          env:
            - name: AIM_ID
              value: "ecmwf/aifs-ens-2.0"
            - name: AIM_PROFILE_ID
              value: "bentoml-mi300x-bf16-tp1-latency"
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

## 5. Advanced deployment scenarios

### 5.1 Selecting a different profile

Each profile of this AIM is pinned with `AIM_PROFILE_ID`. The profile identifier is the filename of the profile
without the `.yaml` extension. The [README](README.md) lists the available profiles and their accelerator counts.

```bash
docker run \
  -e AIM_ID=ecmwf/aifs-ens-2.0 \
  -e AIM_PROFILE_ID=<PROFILE_ID> \
  -v /path/to/model-cache:/workspace/model-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8000:8000 \
  amdenterpriseai/aim-instinct-target-aifs-model-ecmwf-aifs-ens-2-0:2026.25.0
```

Section 1.1 describes how the runtime uses `AIM_PROFILE_ID`. If the profile uses a different number of accelerators
than the default profile, change the accelerator count under `resources` in the section 3.1 manifest to match.

## 6. Monitoring and troubleshooting

### 6.1 Getting help on the commands

A general help command is available as follows:

```bash
docker run \
  amdenterpriseai/aim-instinct-target-aifs-model-ecmwf-aifs-ens-2-0:2026.25.0 \
  --help
```

A help command for specific subcommands is also available:

```bash
docker run \
  amdenterpriseai/aim-instinct-target-aifs-model-ecmwf-aifs-ens-2-0:2026.25.0 \
  <subcommand> --help
```

### 6.2 Enabling detailed logging

```bash
docker run \
  -e AIM_LOG_LEVEL=DEBUG \
  -e AIM_ID=ecmwf/aifs-ens-2.0 \
  -e AIM_PROFILE_ID=bentoml-mi300x-bf16-tp1-latency \
  -v /path/to/model-cache:/workspace/model-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8000:8000 \
  amdenterpriseai/aim-instinct-target-aifs-model-ecmwf-aifs-ens-2-0:2026.25.0
```

### 6.3 Checking profile selection results

It is possible to check which profile AIM selects from the given environment variables.

```bash
docker run \
  -e AIM_ID=ecmwf/aifs-ens-2.0 \
  -e AIM_ACCELERATOR_COUNT=1 \
  -e AIM_PRECISION=bf16 \
  -e AIM_ACCELERATOR_MODEL=MI300X \
  amdenterpriseai/aim-instinct-target-aifs-model-ecmwf-aifs-ens-2-0:2026.25.0 \
  dry-run
```

### 6.4 List available profiles

```bash
docker run \
  amdenterpriseai/aim-instinct-target-aifs-model-ecmwf-aifs-ens-2-0:2026.25.0 \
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
