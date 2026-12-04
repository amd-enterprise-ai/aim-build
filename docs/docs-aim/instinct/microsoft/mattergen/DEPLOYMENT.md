<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# AMD Inference Microservice deployment guide

This guide gives step-by-step instructions to deploy the AMD Inference Microservice (AIM) container for the
microsoft/mattergen model in different environments. Follow these instructions to run the model on AMD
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
  -e AIM_ID=microsoft/mattergen \
  -e AIM_PROFILE_ID=bentoml-mi300x-fp32-tp1-latency \
  -v /path/to/model-cache:/workspace/model-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8000:8000 \
  amdenterpriseai/aim-instinct-target-mattergen-model-microsoft-mattergen:2026.26.0
```

### 1.2 Customizing deployment with environment variables

Customize your deployment with optional environment variables:

```bash
docker run \
  -e AIM_ID=microsoft/mattergen \
  -e AIM_PROFILE_ID=bentoml-mi300x-fp32-tp1-latency \
  -e AIM_CACHE_PATH=/workspace/model-cache \
  -e AIM_LOG_LEVEL=INFO \
  -e AIM_PORT=8080 \
  -v /path/to/model-cache:/workspace/model-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8080:8080 \
  amdenterpriseai/aim-instinct-target-mattergen-model-microsoft-mattergen:2026.26.0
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
  -e AIM_ID=microsoft/mattergen \
  -e AIM_PROFILE_ID=bentoml-mi300x-fp32-tp1-latency \
  -e AIM_CACHE_PATH=/mnt/aim-cache \
  -v /path/to/model-cache:/mnt/aim-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8000:8000 \
  amdenterpriseai/aim-instinct-target-mattergen-model-microsoft-mattergen:2026.26.0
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
          image: amdenterpriseai/aim-instinct-target-mattergen-model-microsoft-mattergen:2026.26.0
          imagePullPolicy: Always
          env:
            - name: AIM_ID
              value: "microsoft/mattergen"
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

### 4.2 The generation endpoint

This AIM serves one generation endpoint and two read-only endpoints:

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/inference` | Sample crystal structures, unconditionally or with target properties. |
| `GET` | `/health` | HTTP 200 when the service is ready. Forwards to `/healthz`. |
| `GET` | `/v1/models` | The model this container serves, as `data[0].id`. |

### 4.3 Request body

| Field | Type | Default | Purpose |
|---|---|---|---|
| `checkpoint` | string | `"mattergen_base"` | Which MatterGen checkpoint samples; see the table below. Empty means `MATTERGEN_DEFAULT_CHECKPOINT`. |
| `num_samples` | integer | `16` | Structures to sample, from 1 to `MATTERGEN_MAX_SAMPLES` (1024). |
| `batch_size` | integer | `0` | Structures per reverse-diffusion pass, up to `MATTERGEN_MAX_BATCH_SIZE` (256); `0` means `MATTERGEN_BATCH_SIZE` (64). |
| `properties` | object | `{}` | Target values for the properties the checkpoint conditions on. Empty samples unconditionally. |
| `guidance` | number | `2.0` with properties, `0` without | Classifier-free guidance factor, from 0 to 20; only with properties. |
| `seed` | integer | random | Seeds the sampler before the first pass. The seed used is returned. |
| `uniqueness` | boolean | `true` | Count distinct structures with pymatgen's StructureMatcher; turn off to save time on large requests. |

Checkpoints and the properties they condition on:

| `checkpoint` | `properties` keys |
|---|---|
| `mattergen_base` | none: unconditional, trained on Alex-MP-20 |
| `mp_20_base` | none: unconditional, trained on MP-20 |
| `chemical_system` | `chemical_system` |
| `space_group` | `space_group` |
| `dft_mag_density` | `dft_mag_density` |
| `dft_band_gap` | `dft_band_gap` |
| `ml_bulk_modulus` | `ml_bulk_modulus` |
| `dft_mag_density_hhi_score` | `dft_mag_density`, `hhi_score` |
| `chemical_system_energy_above_hull` | `chemical_system`, `energy_above_hull` |

Property values:

| Property | Value |
|---|---|
| `chemical_system` | Element symbols joined by `-`, for example `"Li-O"`. Only elements MatterGen can generate: no noble gases, no radioactive elements, nothing beyond bismuth. |
| `space_group` | International space group number, 1 to 230. |
| `dft_mag_density` | Magnetic density from DFT, μB/Å³, 0 to 1. |
| `dft_band_gap` | Band gap from DFT, eV, 0 to 20. |
| `ml_bulk_modulus` | Bulk modulus from an ML predictor, GPa, 0 to 1000. |
| `hhi_score` | Herfindahl–Hirschman index of the elements, 0 to 10000. |
| `energy_above_hull` | Energy above the convex hull from DFT, eV/atom, 0 to 10. |

### 4.4 Example requests

16 structures from the base model:

```bash
curl http://localhost:8000/v1/inference \
  -H "Content-Type: application/json" \
  -d '{"num_samples": 16, "seed": 42}'
```

8 structures in the Li–O chemical system, close to the hull:

```bash
curl http://localhost:8000/v1/inference \
  -H "Content-Type: application/json" \
  -d '{"checkpoint": "chemical_system_energy_above_hull", "num_samples": 8, "seed": 42,
       "properties": {"chemical_system": "Li-O", "energy_above_hull": 0.05}}'
```

### 4.5 Response

```json
{
  "structures": [
    {
      "cif": "# generated using pymatgen\ndata_Li2O\n...",
      "formula": "Li2O",
      "num_atoms": 0,
      "elements": ["Li", "O"],
      "lattice": {"abc": [0.0, 0.0, 0.0], "angles": [0.0, 0.0, 0.0], "volume": 0.0},
      "space_group": 0,
      "valid": true
    }
  ],
  "stats": {"generated": 8, "valid": 0, "validity": 0.0, "unique_formulas": 0, "unique_structures": 0, "chemical_system_within": 0, "chemical_system_exact": 0},
  "checkpoint": "chemical_system_energy_above_hull",
  "properties": {"chemical_system": "Li-O", "energy_above_hull": 0.05},
  "guidance": 2.0,
  "num_samples": 8,
  "batch_size": 8,
  "seed": 42,
  "device": "cuda",
  "optimizations": {"hf_revision": "5244495dd9a979ff71abc7548a0b14b9deb0069a", "precision": "fp32", "scatter_ops": "pure-pytorch"},
  "timings_s": {"generate": 0.0, "score": 0.0, "structures_per_s": 0.0}
}
```

| Key | Purpose |
|---|---|
| `structures` | The sampled structures, in order: CIF text, reduced formula, number of atoms in the cell, elements, lattice, space group (spglib, symprec 0.1; `null` if none can be assigned) and structural validity (no two atoms closer than 0.5 Å). |
| `stats` | Counts over the batch: valid structures, distinct formulas, distinct structures (StructureMatcher; `null` with `uniqueness` off), and with `chemical_system` or `space_group` properties, how many structures stay within the chemical system, use exactly its elements, or have the requested space group. |
| `timings_s` | Sampling and scoring time in seconds, and structures per second of sampling. |

### 4.6 Status codes

| Code | Meaning | Retry |
|---|---|---|
| `200` | Success. | — |
| `400` | Invalid request: an unknown checkpoint, a field out of range or of the wrong type, a property the checkpoint does not condition on, an element MatterGen cannot generate, or guidance without properties. | No. Correct the request. |
| `504` | Sampling ran longer than `MATTERGEN_REQUEST_TIMEOUT_S` (1 hour by default). | With fewer structures per request. |

### 4.7 What to know before you deploy

**The checkpoints are not in the image.** Each checkpoint, about 0.5 GB, is downloaded from Hugging Face, pinned by
commit, the first time a request names it, and kept in `$AIM_CACHE_PATH`; `mattergen_base` is downloaded at startup.
Mount a persistent volume there, as described in section 2. No Hugging Face token is needed. At most
`MATTERGEN_MAX_LOADED` (3) checkpoints stay loaded; using a fourth unloads the least recently used one.

**Pre-populating the cache.** A checkpoint already in `$AIM_CACHE_PATH` is used without a download or any call to
Hugging Face, so the service can start with `HF_HUB_OFFLINE=1`. The service looks in two places, in this order:

1. `$AIM_CACHE_PATH/microsoft/mattergen/checkpoints/<checkpoint>/`, holding `config.yaml` and
   `checkpoints/last.ckpt`. `entrypoint.py download-to-cache` writes this layout. It downloads the whole Hugging Face
   repository, which includes all nine checkpoints and about 1.8 GB of `data-release` files that the AIM does not use.
   Copying just the checkpoint directories you need from a clone of the repository works as well.
2. The Hugging Face cache layout under `$AIM_CACHE_PATH/hub`, which the service itself writes when it downloads a
   checkpoint.

A pre-downloaded checkpoint is used only if it matches the pinned commit. In the first layout, the SHA-256 of
`last.ckpt` is checked when the checkpoint is first loaded. A file from another commit is ignored with a warning, and
the checkpoint is read from the second layout or downloaded.

**Requests run one at a time.** Seeding sets global random generators, so the service samples for one request at a
time; a second request waits for the first. A request's time grows with `num_samples`: every structure goes through a
full reverse diffusion.

**CPU threads follow the container's CPU limit.** At start-up the service sets `OMP_NUM_THREADS`, `MKL_NUM_THREADS` and
`OPENBLAS_NUM_THREADS` to the number of CPUs the container may use: its CPU limit, otherwise its cpuset or CPU
affinity. It logs the value as `CPU threads set to N`. To choose another number, set `OMP_NUM_THREADS`; the service then
leaves all three as you set them. In Kubernetes, give whole CPUs in `resources.limits.cpu`, equal to the request,
because a fractional limit is rounded down. Without a CPU limit, as in a plain `docker run`, every CPU of the host is
used.

**Seeds.** Same-seed requests draw the same number of atoms per structure, but the structures themselves can differ
between runs on a GPU, whose reductions are not bit-reproducible.

**The model.** For what MatterGen was trained on, how its samples were evaluated and what it is meant for, see the
[MatterGen repository](https://github.com/microsoft/mattergen) and its
[paper](https://www.nature.com/articles/s41586-025-08628-5).

**Profiles.** The MI300X profile is of type `optimized` and uses one GPU. It is selected automatically only when the
container sees exactly one GPU, as with the Kubernetes manifest of section 3.1. When the container sees more, as with a
plain `docker run` on a host with several GPUs, set `AIM_PROFILE_ID` as in section 1.1, or `AIM_ACCELERATOR_COUNT=1`.

## 5. Advanced deployment scenarios

### 5.1 Selecting a different profile

Each profile of this AIM is pinned with `AIM_PROFILE_ID`. The profile identifier is the filename of the profile
without the `.yaml` extension. The [README](README.md) lists the available profiles and their accelerator counts.

```bash
docker run \
  -e AIM_ID=microsoft/mattergen \
  -e AIM_PROFILE_ID=<PROFILE_ID> \
  -v /path/to/model-cache:/workspace/model-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8000:8000 \
  amdenterpriseai/aim-instinct-target-mattergen-model-microsoft-mattergen:2026.26.0
```

Section 1.1 describes how the runtime uses `AIM_PROFILE_ID`. If the profile uses a different number of accelerators
than the default profile, change the accelerator count under `resources` in the section 3.1 manifest to match.

## 6. Monitoring and troubleshooting

### 6.1 Getting help on the commands

A general help command is available as follows:

```bash
docker run \
  amdenterpriseai/aim-instinct-target-mattergen-model-microsoft-mattergen:2026.26.0 \
  --help
```

A help command for specific subcommands is also available:

```bash
docker run \
  amdenterpriseai/aim-instinct-target-mattergen-model-microsoft-mattergen:2026.26.0 \
  <subcommand> --help
```

### 6.2 Enabling detailed logging

```bash
docker run \
  -e AIM_LOG_LEVEL=DEBUG \
  -e AIM_ID=microsoft/mattergen \
  -e AIM_PROFILE_ID=bentoml-mi300x-fp32-tp1-latency \
  -v /path/to/model-cache:/workspace/model-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8000:8000 \
  amdenterpriseai/aim-instinct-target-mattergen-model-microsoft-mattergen:2026.26.0
```

### 6.3 Checking profile selection results

It is possible to check which profile AIM selects from the given environment variables.

```bash
docker run \
  -e AIM_ID=microsoft/mattergen \
  -e AIM_ACCELERATOR_COUNT=1 \
  -e AIM_PRECISION=fp32 \
  -e AIM_ACCELERATOR_MODEL=MI300X \
  amdenterpriseai/aim-instinct-target-mattergen-model-microsoft-mattergen:2026.26.0 \
  dry-run
```

### 6.4 List available profiles

```bash
docker run \
  amdenterpriseai/aim-instinct-target-mattergen-model-microsoft-mattergen:2026.26.0 \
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
