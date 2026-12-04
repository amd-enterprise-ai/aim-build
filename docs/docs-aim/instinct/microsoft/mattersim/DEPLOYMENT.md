<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# AMD Inference Microservice deployment guide

This guide gives step-by-step instructions to deploy the AMD Inference Microservice (AIM) container for the
microsoft/mattersim model in different environments. Follow these instructions to run the model on AMD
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
  -e AIM_ID=microsoft/mattersim \
  -e AIM_PROFILE_ID=bentoml-mi300x-fp32-tp1-latency \
  -v /path/to/model-cache:/workspace/model-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8000:8000 \
  amdenterpriseai/aim-instinct-target-mattersim-model-microsoft-mattersim:2026.26.0
```

### 1.2 Customizing deployment with environment variables

Customize your deployment with optional environment variables:

```bash
docker run \
  -e AIM_ID=microsoft/mattersim \
  -e AIM_PROFILE_ID=bentoml-mi300x-fp32-tp1-latency \
  -e AIM_CACHE_PATH=/workspace/model-cache \
  -e AIM_LOG_LEVEL=INFO \
  -e AIM_PORT=8080 \
  -v /path/to/model-cache:/workspace/model-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8080:8080 \
  amdenterpriseai/aim-instinct-target-mattersim-model-microsoft-mattersim:2026.26.0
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
  -e AIM_ID=microsoft/mattersim \
  -e AIM_PROFILE_ID=bentoml-mi300x-fp32-tp1-latency \
  -e AIM_CACHE_PATH=/mnt/aim-cache \
  -v /path/to/model-cache:/mnt/aim-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8000:8000 \
  amdenterpriseai/aim-instinct-target-mattersim-model-microsoft-mattersim:2026.26.0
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
          image: amdenterpriseai/aim-instinct-target-mattersim-model-microsoft-mattersim:2026.26.0
          imagePullPolicy: Always
          env:
            - name: AIM_ID
              value: "microsoft/mattersim"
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

### 4.2 The inference endpoint

This AIM serves one inference endpoint and two read-only endpoints:

| Method | Path | Purpose |
|---|---|---|
| `POST` | `/v1/inference` | Energy, forces and stress of periodic structures, optionally after relaxing them. |
| `GET` | `/health` | HTTP 200 when the service is ready. Forwards to `/healthz`. |
| `GET` | `/v1/models` | The model this container serves, as `data[0].id`. |

### 4.3 Request body

| Field | Type | Default | Purpose |
|---|---|---|---|
| `structures` | array | required | Structures to compute, from 1 to `MATTERSIM_MAX_STRUCTURES` (1000), each `{"format": ..., "data": ...}` as below. |
| `task` | string | `"predict"` | `"predict"` returns energy, forces and stress. `"relax"` relaxes each structure first and returns them for the relaxed structure. |
| `model` | string | `"1M"` | Checkpoint: `"1M"` (MatterSim-v1.0.0-1M, faster) or `"5M"` (MatterSim-v1.0.0-5M, more accurate). Empty means `MATTERSIM_DEFAULT_MODEL`. |
| `compute_forces` | boolean | `true` | Return the force on every atom. |
| `compute_stress` | boolean | `true` | Return the stress tensor. |
| `relax` | object | `null` | Only for `task` `"relax"`; see below. Refused with `task` `"predict"`. |

Structure formats:

| `format` | `data` |
|---|---|
| `"cif"` | The text of a CIF file holding one ordered structure (no partial occupancies). |
| `"poscar"` | The text of a VASP POSCAR file. |
| `"atoms"` | `{"symbols": [...]}` or `{"numbers": [...]}`, plus `"positions"` (Cartesian, Å, one triple per atom) and `"cell"` (three lattice vectors, Å). |

Every structure must be periodic in all three directions, with elements up to plutonium (Z = 94) and at most
`MATTERSIM_MAX_ATOMS_PER_STRUCTURE` (2000) atoms; a request holds at most `MATTERSIM_MAX_TOTAL_ATOMS` (200000) atoms.
The cell must be at least `MATTERSIM_MIN_CELL_HEIGHT_A` (1 Å) thick in every direction (the distance between opposite
faces) and hold at most `MATTERSIM_MAX_ATOM_DENSITY` (0.6) atoms per Å³; thinner or denser cells would make the
neighbour search over periodic images explode. A left-handed cell is used as the same lattice with all three vectors
negated, which is right-handed; the atoms do not move, and a relaxed cell comes back in that form. To model a molecule
or a surface, put it in a periodic box with enough vacuum around it.

`relax` options:

| Field | Type | Default | Purpose |
|---|---|---|---|
| `fmax` | number | `0.05` | Stop when the largest force (and, with `relax_cell`, the cell's generalized force) is below this, in eV/Å. Above 0, at most 10. |
| `max_steps` | integer | `500` | Most optimizer steps per structure, from 1 to `MATTERSIM_MAX_RELAX_STEPS` (5000). |
| `relax_cell` | boolean | `false` | Relax the cell too, with ASE's `FrechetCellFilter`; otherwise only the atoms move. |
| `optimizer` | string | `"FIRE"` | `"FIRE"` or `"BFGS"`. |

### 4.4 Example requests

Energy, forces and stress of silicon and rock salt with the 5M checkpoint:

```bash
curl http://localhost:8000/v1/inference \
  -H "Content-Type: application/json" \
  -d '{
    "model": "5M",
    "structures": [
      {"format": "atoms", "data": {"symbols": ["Si", "Si"],
        "positions": [[0, 0, 0], [1.3575, 1.3575, 1.3575]],
        "cell": [[0, 2.715, 2.715], [2.715, 0, 2.715], [2.715, 2.715, 0]]}},
      {"format": "poscar", "data": "NaCl\n1.0\n0 2.82 2.82\n2.82 0 2.82\n2.82 2.82 0\nNa Cl\n1 1\ndirect\n0 0 0\n0.5 0.5 0.5\n"}
    ]
  }'
```

Relaxing atoms and cell of a strained silicon cell:

```bash
curl http://localhost:8000/v1/inference \
  -H "Content-Type: application/json" \
  -d '{
    "task": "relax",
    "relax": {"fmax": 0.01, "relax_cell": true},
    "structures": [
      {"format": "atoms", "data": {"symbols": ["Si", "Si"],
        "positions": [[0, 0, 0], [1.4, 1.4, 1.4]],
        "cell": [[0, 2.8, 2.8], [2.8, 0, 2.8], [2.8, 2.8, 0]]}}
    ]
  }'
```

### 4.5 Response

```json
{
  "results": [
    {
      "formula": "Si2",
      "num_atoms": 2,
      "energy_eV": 0.0,
      "energy_per_atom_eV": 0.0,
      "forces_eV_per_A": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
      "max_force_eV_per_A": 0.0,
      "stress_GPa": [[0.0, 0.0, 0.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]],
      "initial_energy_eV": 0.0,
      "relaxed": {
        "cif": "# generated using pymatgen\ndata_Si\n...",
        "numbers": [14, 14],
        "positions": [[0.0, 0.0, 0.0], ["..."]],
        "cell": [[0.0, 0.0, 0.0], ["..."]],
        "steps": 0,
        "converged": true
      }
    }
  ],
  "task": "relax",
  "model": "1M",
  "relax": {"fmax": 0.01, "max_steps": 500, "relax_cell": true, "optimizer": "FIRE"},
  "num_structures": 1,
  "num_atoms": 2,
  "device": "cuda",
  "optimizations": {"checkpoint_revision": "e59b088ee621cafe0df1b399a27299f3e9092ede", "precision": "fp32", "max_batch_atoms": 4000},
  "timings_s": {"parse": 0.0, "compute": 0.0, "atoms_per_s": 0.0}
}
```

| Key | Purpose |
|---|---|
| `results` | One entry per structure, in request order. |
| `energy_eV`, `energy_per_atom_eV` | Total energy, and per atom, in eV. |
| `forces_eV_per_A` | Force on each atom in eV/Å, in the order of the structure's atoms. Omitted when `compute_forces` is false. |
| `stress_GPa` | Stress tensor in GPa, with ASE's sign convention (positive is tensile). Omitted when `compute_stress` is false. |
| `initial_energy_eV`, `relaxed` | Only for `task` `"relax"`: the energy before relaxing, and the relaxed structure as CIF and as arrays (Å), the optimizer steps taken, and whether its largest force, and with `relax_cell` the cell's generalized force, is below `fmax`. The energy, forces and stress in the entry are those of the relaxed structure. |
| `timings_s` | Parsing and compute time in seconds, and atoms per second of compute. |

### 4.6 Status codes

| Code | Meaning | Retry |
|---|---|---|
| `200` | Success. A relaxation that did not reach `fmax` within `max_steps` is still a 200, with `converged` false. | — |
| `400` | Invalid request: a missing or malformed field, an unknown task, model or format, a structure that does not parse, is not periodic in three dimensions, has an element beyond Z = 94 or partial occupancies, has a cell thinner than 1 Å or denser than 0.6 atoms/Å³, or exceeds the size limits. | No. Correct the request. |
| `504` | The request ran longer than `MATTERSIM_REQUEST_TIMEOUT_S` (1 hour by default). | With fewer structures, or fewer relaxation steps, per request. |

### 4.7 What to know before you deploy

**The checkpoints are not in the image.** Both checkpoints, about 110 MB together, are downloaded from the MatterSim
GitHub repository at the first start, pinned by commit and checked against their SHA-256 digests, and kept in
`$AIM_CACHE_PATH`. Mount a persistent volume there, as described in section 2. No token is needed.
`entrypoint.py download-to-cache` does not apply to this AIM, because the checkpoints are not on Hugging Face. To fill a
cache in advance, start the container once with the volume mounted; later starts reuse the checkpoints in it.

**Requests run one at a time.** A second request waits for the first. Within a request, structures are batched into
forward passes of up to `MATTERSIM_MAX_BATCH_ATOMS` (4000) atoms.

**CPU threads follow the container's CPU limit.** MatterSim builds each structure's neighbour lists on the CPU, so the
CPUs given to the container matter as well as the GPU. At start-up the service sets `OMP_NUM_THREADS`,
`MKL_NUM_THREADS` and `OPENBLAS_NUM_THREADS` to the number of CPUs the container may use: its CPU limit, otherwise its
cpuset or CPU affinity. It logs the value as `CPU threads set to N`. To choose another number, set `OMP_NUM_THREADS`;
the service then leaves all three as you set them. In Kubernetes, give whole CPUs in `resources.limits.cpu`, equal to
the request, because a fractional limit is rounded down. Larger structures and larger requests need more CPUs. Without
a CPU limit, as in a plain `docker run`, every CPU of the host is used.

**The model.** For what MatterSim was trained on, how accurate it is and what it is meant for, see the
[MatterSim repository](https://github.com/microsoft/mattersim) and its [paper](https://arxiv.org/abs/2405.04967).

**Profiles.** The MI300X profile is of type `optimized` and uses one GPU. It is selected automatically only when the
container sees exactly one GPU, as with the Kubernetes manifest of section 3.1. When the container sees more, as with a
plain `docker run` on a host with several GPUs, set `AIM_PROFILE_ID` as in section 1.1, or `AIM_ACCELERATOR_COUNT=1`.

## 5. Advanced deployment scenarios

### 5.1 Selecting a different profile

Each profile of this AIM is pinned with `AIM_PROFILE_ID`. The profile identifier is the filename of the profile
without the `.yaml` extension. The [README](README.md) lists the available profiles and their accelerator counts.

```bash
docker run \
  -e AIM_ID=microsoft/mattersim \
  -e AIM_PROFILE_ID=<PROFILE_ID> \
  -v /path/to/model-cache:/workspace/model-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8000:8000 \
  amdenterpriseai/aim-instinct-target-mattersim-model-microsoft-mattersim:2026.26.0
```

Section 1.1 describes how the runtime uses `AIM_PROFILE_ID`. If the profile uses a different number of accelerators
than the default profile, change the accelerator count under `resources` in the section 3.1 manifest to match.

## 6. Monitoring and troubleshooting

### 6.1 Getting help on the commands

A general help command is available as follows:

```bash
docker run \
  amdenterpriseai/aim-instinct-target-mattersim-model-microsoft-mattersim:2026.26.0 \
  --help
```

A help command for specific subcommands is also available:

```bash
docker run \
  amdenterpriseai/aim-instinct-target-mattersim-model-microsoft-mattersim:2026.26.0 \
  <subcommand> --help
```

### 6.2 Enabling detailed logging

```bash
docker run \
  -e AIM_LOG_LEVEL=DEBUG \
  -e AIM_ID=microsoft/mattersim \
  -e AIM_PROFILE_ID=bentoml-mi300x-fp32-tp1-latency \
  -v /path/to/model-cache:/workspace/model-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8000:8000 \
  amdenterpriseai/aim-instinct-target-mattersim-model-microsoft-mattersim:2026.26.0
```

### 6.3 Checking profile selection results

It is possible to check which profile AIM selects from the given environment variables.

```bash
docker run \
  -e AIM_ID=microsoft/mattersim \
  -e AIM_ACCELERATOR_COUNT=1 \
  -e AIM_PRECISION=fp32 \
  -e AIM_ACCELERATOR_MODEL=MI300X \
  amdenterpriseai/aim-instinct-target-mattersim-model-microsoft-mattersim:2026.26.0 \
  dry-run
```

### 6.4 List available profiles

```bash
docker run \
  amdenterpriseai/aim-instinct-target-mattersim-model-microsoft-mattersim:2026.26.0 \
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
