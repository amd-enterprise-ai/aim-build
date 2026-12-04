<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# AMD Inference Microservice deployment guide

This guide gives step-by-step instructions to deploy the AMD Inference Microservice (AIM) container for the
google-deepmind/gencast-0p25deg-operational model in different environments. Follow these instructions to run the model on AMD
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
  -e AIM_ID=google-deepmind/gencast-0p25deg-operational \
  -e AIM_PROFILE_ID=bentoml-mi300x-fp32-tp1-latency \
  -v /path/to/model-cache:/workspace/model-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8000:8000 \
  amdenterpriseai/aim-instinct-target-gencast-model-google-deepmind-gencast-0p25deg-operational:2026.25.0
```

### 1.2 Customizing deployment with environment variables

Customize your deployment with optional environment variables:

```bash
docker run \
  -e AIM_ID=google-deepmind/gencast-0p25deg-operational \
  -e AIM_PROFILE_ID=bentoml-mi300x-fp32-tp1-latency \
  -e AIM_CACHE_PATH=/workspace/model-cache \
  -e AIM_LOG_LEVEL=INFO \
  -e AIM_PORT=8080 \
  -v /path/to/model-cache:/workspace/model-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8080:8080 \
  amdenterpriseai/aim-instinct-target-gencast-model-google-deepmind-gencast-0p25deg-operational:2026.25.0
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
  -e AIM_ID=google-deepmind/gencast-0p25deg-operational \
  -e AIM_PROFILE_ID=bentoml-mi300x-fp32-tp1-latency \
  -e AIM_CACHE_PATH=/mnt/aim-cache \
  -v /path/to/model-cache:/mnt/aim-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8000:8000 \
  amdenterpriseai/aim-instinct-target-gencast-model-google-deepmind-gencast-0p25deg-operational:2026.25.0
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
          image: amdenterpriseai/aim-instinct-target-gencast-model-google-deepmind-gencast-0p25deg-operational:2026.25.0
          imagePullPolicy: Always
          env:
            - name: AIM_ID
              value: "google-deepmind/gencast-0p25deg-operational"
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
              memory: "256Gi"
              cpu: "8"
              amd.com/gpu: "1"
            limits:
              memory: "256Gi"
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

The `memory` value above is sized for this model's startup: loading the checkpoint and compiling the forecast step
need a few hundred GB of host memory (section 4.7), and a pod with a smaller limit is stopped during startup for
exceeding it. Keep at least this much. The `cpu` value is a starting point. Raise both if the profile uses more than
one accelerator, because this AIM starts one worker process per accelerator, and each worker holds its own copy of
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

## 5. Advanced deployment scenarios

### 5.1 Selecting a different profile

Each profile of this AIM is pinned with `AIM_PROFILE_ID`. The profile identifier is the filename of the profile
without the `.yaml` extension. The [README](README.md) lists the available profiles and their accelerator counts.

```bash
docker run \
  -e AIM_ID=google-deepmind/gencast-0p25deg-operational \
  -e AIM_PROFILE_ID=<PROFILE_ID> \
  -v /path/to/model-cache:/workspace/model-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8000:8000 \
  amdenterpriseai/aim-instinct-target-gencast-model-google-deepmind-gencast-0p25deg-operational:2026.25.0
```

Section 1.1 describes how the runtime uses `AIM_PROFILE_ID`. If the profile uses a different number of accelerators
than the default profile, change the accelerator count under `resources` in the section 3.1 manifest to match.

## 6. Monitoring and troubleshooting

### 6.1 Getting help on the commands

A general help command is available as follows:

```bash
docker run \
  amdenterpriseai/aim-instinct-target-gencast-model-google-deepmind-gencast-0p25deg-operational:2026.25.0 \
  --help
```

A help command for specific subcommands is also available:

```bash
docker run \
  amdenterpriseai/aim-instinct-target-gencast-model-google-deepmind-gencast-0p25deg-operational:2026.25.0 \
  <subcommand> --help
```

### 6.2 Enabling detailed logging

```bash
docker run \
  -e AIM_LOG_LEVEL=DEBUG \
  -e AIM_ID=google-deepmind/gencast-0p25deg-operational \
  -e AIM_PROFILE_ID=bentoml-mi300x-fp32-tp1-latency \
  -v /path/to/model-cache:/workspace/model-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8000:8000 \
  amdenterpriseai/aim-instinct-target-gencast-model-google-deepmind-gencast-0p25deg-operational:2026.25.0
```

### 6.3 Checking profile selection results

It is possible to check which profile AIM selects from the given environment variables.

```bash
docker run \
  -e AIM_ID=google-deepmind/gencast-0p25deg-operational \
  -e AIM_ACCELERATOR_COUNT=1 \
  -e AIM_PRECISION=fp32 \
  -e AIM_ACCELERATOR_MODEL=MI300X \
  amdenterpriseai/aim-instinct-target-gencast-model-google-deepmind-gencast-0p25deg-operational:2026.25.0 \
  dry-run
```

### 6.4 List available profiles

```bash
docker run \
  amdenterpriseai/aim-instinct-target-gencast-model-google-deepmind-gencast-0p25deg-operational:2026.25.0 \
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
