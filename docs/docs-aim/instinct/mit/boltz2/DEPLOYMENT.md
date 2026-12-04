<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

# AMD Inference Microservice deployment guide

This guide gives step-by-step instructions to deploy the AMD Inference Microservice (AIM) container for the
mit/boltz2 model in different environments. Follow these instructions to run the model on AMD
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
  -e AIM_ID=mit/boltz2 \
  -e AIM_PROFILE_ID=bentoml-mi300x-bf16-tp1-latency \
  -v /path/to/model-cache:/workspace/model-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8000:8000 \
  amdenterpriseai/aim-instinct-model-mit-boltz2:2026.24.0-preview
```

### 1.2 Customizing deployment with environment variables

Customize your deployment with optional environment variables:

```bash
docker run \
  -e AIM_ID=mit/boltz2 \
  -e AIM_PROFILE_ID=bentoml-mi300x-bf16-tp1-latency \
  -e AIM_CACHE_PATH=/workspace/model-cache \
  -e AIM_LOG_LEVEL=INFO \
  -e AIM_PORT=8080 \
  -v /path/to/model-cache:/workspace/model-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8080:8080 \
  amdenterpriseai/aim-instinct-model-mit-boltz2:2026.24.0-preview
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
  -e AIM_ID=mit/boltz2 \
  -e AIM_PROFILE_ID=bentoml-mi300x-bf16-tp1-latency \
  -e AIM_CACHE_PATH=/mnt/aim-cache \
  -v /path/to/model-cache:/mnt/aim-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8000:8000 \
  amdenterpriseai/aim-instinct-model-mit-boltz2:2026.24.0-preview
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
          image: amdenterpriseai/aim-instinct-model-mit-boltz2:2026.24.0-preview
          imagePullPolicy: Always
          env:
            - name: AIM_ID
              value: "mit/boltz2"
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

### 4.2 The endpoints

| Method | Path | Purpose |
|---|---|---|
| `GET` | `/readyz` | Readiness probe built into BentoML. |
| `GET` | `/health` | The same readiness answer on the path that all AIMs share. It forwards to `/readyz`. |
| `GET` | `/healthz` | Liveness probe built into BentoML. It answers HTTP 200 while the worker runs, also after a failed warm-up. |
| `GET` | `/v1/models` | Lists the served model, `mit/boltz2`, in the OpenAI list format. |
| `POST` | `/v1/inference` | Predict the structure of one biomolecular complex. |

The service is ready when `/health` or `/readyz` answers HTTP 200. During the download of the weights, the HTTP port
is closed, and a connection is refused. During the start-up warm-up, the port accepts connections, but the worker does
not answer until the warm-up ends, so a probe times out. `/health` and `/readyz` answer HTTP 503 after a failed
warm-up, and before the first warm-up has finished if the service answers at all. See section 4.9 for the start-up and
the probe settings.

`GET /health` answers `{"status": "ok"}` when `/readyz` answers HTTP 200. Otherwise it answers
`{"status": "unavailable"}` with the status code of `/readyz`, or with HTTP 503 when it cannot reach `/readyz`.
`GET /v1/models` answers `{"object": "list", "data": [{"id": "mit/boltz2", "object": "model"}]}`.

### 4.3 Request body

The request is `POST /v1/inference` with a JSON body. The whole request is nested under a top-level `data` object:

| Field | Type | Default | Purpose |
|---|---|---|---|
| `sequences` | list of objects | required | The molecules of the complex. See the entity format below. |
| `name` | string | `"prediction"` | Name of the prediction. The service replaces each character that is not a letter, a digit, `-` or `_` with `_`, and removes `_` from the start and the end. An empty result gives `prediction`. |
| `output_format` | string | `"mmcif"` | `"mmcif"` or `"pdb"`. Other values give HTTP 400. |
| `recycling_steps` | integer | `3` | Recycling steps of the trunk. Limit 10. |
| `sampling_steps` | integer | `200` | Diffusion sampling steps. Limit 500. |
| `diffusion_samples` | integer | `1` | Number of structures to sample. Limit 4. |
| `max_parallel_samples` | integer | `5` | Samples that run in one batch. Limit 5. |
| `step_scale` | number | not set | Diffusion step scale. Not set gives the model default. |
| `seed` | integer | not set | Seed for a repeatable prediction. Range 0 to 4294967295. See the section on the seed below. |
| `use_msa_server` | boolean | `false` | Build the MSA with an MSA server. See section 4.8. |
| `msa_pairing_strategy` | string | `"greedy"` | `"greedy"` or `"complete"`. Only used with an MSA. |
| `constraints` | list of objects | not set | Boltz constraints, in the Boltz input format. |
| `templates` | list of objects | not set | Structure templates. Their `cif` or `pdb` value is inline text. |
| `properties` | list of objects | not set | Boltz properties. The service serves the `affinity` property. See section 4.11. An entry with another key goes to Boltz, which ignores it. The service gives no error and no result for it. The key `affinity` in another letter case, for example `Affinity`, gives HTTP 400. |
| `affinity_mw_correction` | boolean | `false` | Add the molecular weight correction to the affinity value. Used only with an `affinity` property. |
| `sampling_steps_affinity` | integer | `200` | Diffusion sampling steps of the affinity pass. Limit 500. Used only with an `affinity` property. |
| `diffusion_samples_affinity` | integer | `5` | Diffusion samples of the affinity pass. Limit 5. Used only with an `affinity` property. |
| `method` | string | not set | Boltz method label, for example `x-ray diffraction` or `md`. Boltz accepts a fixed list of names, in any letter case. Other values give HTTP 400. |
| `version` | integer | `1` | Version of the Boltz input format. Only `1` is accepted. |

Each entry of `sequences` has one key, the molecule type, and an object as value. The format is the input format of
Boltz:

| Molecule type | Fields |
|---|---|
| `protein` | `id`, `sequence`, optional `msa`. |
| `dna`, `rna` | `id`, `sequence`. |
| `ligand` | `id`, and either `smiles` or `ccd` (one Chemical Component Dictionary code). A `smiles` value that is not a string gives HTTP 400, and so does a molecule type that is not in this table. |

`id` is a chain identifier, or a list of identifiers for identical chains.

A protein chain without `msa` runs without an alignment unless `use_msa_server` is `true`.

#### Inline content only

The request holds file content, not file paths. `msa` is either `"empty"` or the text of an A3M alignment that starts
with `>`. A template `cif` or `pdb` value is the mmCIF or PDB text. The service answers HTTP 400 for a value that is a
file path.

An A3M alignment must have at least one sequence line. Each sequence line holds upper-case residue letters and `-` for
gaps, and lower-case letters for inserts. The aligned length of each line (without the lower-case letters) must equal
the length of the protein `sequence`. The service answers HTTP 400 for another A3M.

#### Seed

With `seed`, the service seeds all random number generators for the request and asks PyTorch for deterministic
algorithms for it. The service sets `warn_only=True`: where an operation has no deterministic kernel, PyTorch runs the
normal kernel and writes a warning. The same request with the same `seed` therefore gives the same result only where
deterministic kernels exist, and only within one service process. The result is not guaranteed to be the same in
another service process, with another image, or on another accelerator. Without `seed`, the prediction is not seeded
and the service does not request deterministic algorithms. The response has the key `seed` (`null` without a seed).
Deterministic algorithms can make a prediction slower.

The first request with a `seed` after the service started takes longer than the later ones, because the service
compiles the model once more for the deterministic setting. Requests without a `seed` do not compile after the
start-up, with the exception in section 4.11.

#### Limits

The service refuses a request above these limits with HTTP 422, before any computation starts. A value below its
minimum gives HTTP 400, not 422. The minimum is 0 for `recycling_steps` and `seed`. It is 1 for `sampling_steps`, `diffusion_samples`,
`max_parallel_samples`, `sampling_steps_affinity` and `diffusion_samples_affinity`:

| Limit | Value |
|---|---|
| Tokens of the whole request | 2364 |
| `diffusion_samples` | 4 |
| `recycling_steps` | 10 |
| `sampling_steps` | 500 |
| `max_parallel_samples` | 5 |
| `sampling_steps_affinity` | 500 |
| `diffusion_samples_affinity` | 5 |
| Heavy atoms of the affinity binder | 128 |

The service counts a token as one residue or nucleotide of a polymer chain, for each chain copy, or one heavy atom of
a ligand given as `smiles`. The service does not count a ligand given as a `ccd` code. Boltz counts its atoms, so a
request with a `ccd` ligand can have more tokens than the service counts.

### 4.4 Example request

```bash
curl http://localhost:8000/v1/inference \
  -H "Content-Type: application/json" \
  -d '{
    "data": {
      "name": "trp_cage",
      "sequences": [
        {"protein": {"id": "A", "sequence": "NLYIQWLKDGGPSSGRPPPS"}}
      ],
      "output_format": "mmcif"
    }
  }'
```

The same request in Python:

```python
import requests

response = requests.post(
    "http://localhost:8000/v1/inference",
    json={
        "data": {
            "name": "trp_cage",
            "sequences": [{"protein": {"id": "A", "sequence": "NLYIQWLKDGGPSSGRPPPS"}}],
            "output_format": "mmcif",
        }
    },
    timeout=1800,
)
response.raise_for_status()
result = response.json()
print(result["structures"][0]["content"][:200])
```

### 4.5 Request with a ligand

A `ligand` entry carries `smiles` or `ccd` instead of `sequence`. This request folds the protein together with toluene:

```bash
curl http://localhost:8000/v1/inference \
  -H "Content-Type: application/json" \
  -d '{
    "data": {
      "sequences": [
        {"protein": {"id": "A", "sequence": "NLYIQWLKDGGPSSGRPPPS"}},
        {"ligand": {"id": "L", "smiles": "Cc1ccccc1"}}
      ]
    }
  }'
```

### 4.6 Request with a precomputed MSA

To use an alignment that you have, give its text in `msa`. The alignment is inline A3M text. The service does not
contact an MSA server:

```bash
curl http://localhost:8000/v1/inference \
  -H "Content-Type: application/json" \
  -d '{
    "data": {
      "sequences": [
        {"protein": {"id": "A", "sequence": "NLYIQWLKDGGPSSGRPPPS", "msa": ">query\nNLYIQWLKDGGPSSGRPPPS\n"}}
      ]
    }
  }'
```

#### Constraints, templates and properties

These fields use the input format of Boltz. Each example below is a request body that you send to
`POST /v1/inference`, for example with `curl http://localhost:8000/v1/inference -H "Content-Type: application/json" -d @request.json`.

A `contact` constraint asks for a distance of at most `max_distance` angstrom between two tokens. A token is
`[chain id, residue number]`, and the residue number starts at 1:

```json
{
  "data": {
    "name": "trp_cage_contact",
    "sequences": [{"protein": {"id": "A", "sequence": "NLYIQWLKDGGPSSGRPPPS"}}],
    "constraints": [{"contact": {"token1": ["A", 1], "token2": ["A", 20], "max_distance": 8}}],
    "sampling_steps": 10,
    "recycling_steps": 1
  }
}
```

A template is the text of a PDB file (`pdb`) or an mmCIF file (`cif`), and `chain_id` names the chain of your
`sequences` that it describes. The text is inline. The service does not read a path. The file must list the chain
sequence: `SEQRES` records in a PDB file, `_entity_poly_seq` in an mmCIF file. A file from the PDB has them. The file
must hold a single model: a multi-model file, such as an NMR ensemble like PDB entry 1L2Y (the Trp-cage), is rejected
with HTTP 400 and `Input produced no records; check the sequences payload.` Keep one model (the lines before the first
`ENDMDL` of a PDB file) before you send it. This Python code sends the file `template.pdb`:

```python
import requests

with open("template.pdb") as template_file:
    template = template_file.read()

response = requests.post(
    "http://localhost:8000/v1/inference",
    json={
        "data": {
            "name": "peptide_with_template",
            "sequences": [{"protein": {"id": "A", "sequence": "NLYIQW"}}],
            "templates": [{"pdb": template, "chain_id": "A"}],
            "sampling_steps": 10,
            "recycling_steps": 1,
        }
    },
    timeout=1800,
)
response.raise_for_status()
```

A `properties` entry asks for the affinity of a ligand. This one names the ligand `L` as the binder. See section 4.11
for the rules of the request and for the response:

```json
{
  "data": {
    "name": "trp_cage_ligand",
    "sequences": [
      {"protein": {"id": "A", "sequence": "NLYIQWLKDGGPSSGRPPPS"}},
      {"ligand": {"id": "L", "smiles": "CCO"}}
    ],
    "properties": [{"affinity": {"binder": "L"}}],
    "sampling_steps": 10,
    "recycling_steps": 1
  }
}
```

### 4.7 Response

A successful response has this shape:

```json
{
  "structures": [
    {"record_id": "trp_cage_model_0", "format": "mmcif", "content": "data_...\n#\n..."}
  ],
  "confidence": {
    "trp_cage_model_0": {"confidence_score": 0.9, "ptm": 0.8, "iptm": 0.0, "complex_plddt": 0.9, "...": "..."}
  },
  "timing": {"runtime_s": 3.2},
  "seed": null,
  "runtime": {"mode": "affinity", "optimizations": "on", "...": "..."}
}
```

The values in the examples of this document, including the timing values, are illustrations. They are not measurements.

| Key | Purpose |
|---|---|
| `structures` | One entry per sample, best confidence first. `record_id` is `<name>_model_<rank>`, where `<name>` is the request `name` after the clean-up in section 4.3 and rank 0 is the best sample. `content` holds the mmCIF or PDB text. |
| `confidence` | Boltz-2 confidence metrics of each sample, keyed by `record_id`. `complex_plddt` is on a 0 to 1 scale. |
| `timing` | `{"runtime_s": <float>}`. The prediction time in the service. With an affinity pass, it also has `affinity_s`, the time of that pass. `runtime_s` includes it. |
| `seed` | The `seed` of the request, or `null`. |
| `affinity` | Only for a request with an `affinity` property. See section 4.11. |
| `runtime` | The serving mode (`mode`), the performance setting that answered the request, and the state of the start-up compilation. For diagnosis. |

### 4.8 Status codes and the MSA server

| Code | Meaning | Retry |
|---|---|---|
| `200` | Success. | — |
| `400` | The request is not valid, for example an unknown `output_format`, a value below its minimum, a file path in `msa`, `use_msa_server` on a deployment without an MSA server, or an affinity request that Boltz does not accept. See section 4.11. | No. Correct the request. |
| `422` | The request is above a limit. See section 4.3. | No. Reduce the request. |
| `429` | The queue is full. Each accelerator takes 3 requests at a time: one runs and two wait. | Yes. The client must retry after a delay. |
| `500` | The prediction failed. The message is generic. The service log holds the detail. | Not with the same request. |
| `503` | The MSA server did not answer within its time budget, the request waited so long in the queue that it can no longer finish, or the start-up warm-up failed. The `Retry-After` header gives the interval. | Yes. After a failed warm-up, the answer stays until you restart the service. |
| `504` | The request passed `BOLTZ2_REQUEST_TIMEOUT_SECONDS`. The service answers before this in normal use (see section 4.9). | Not with the same request. |

Every error answer of `POST /v1/inference` has the JSON body `{"error": "<text>"}`, one object. A request to an unknown path gets the plain text answer `Not Found` from BentoML.

The text of a `400` or `422` answer starts with `Invalid request.`. For an invalid request, the text has one short entry for each field, as `<field>: <message>`. It does not repeat the request. The text of a `500` answer is generic. The service log has the full detail of every error.

**With `use_msa_server: true`, the protein sequences of the request are sent to an MSA server.** The default is the
public ColabFold server at `https://api.colabfold.com`, which is a third-party service. Set
`BOLTZ2_MSA_SERVER_URL` to the address of an MSA server that you run, to keep sequences on your own network. Set it to
an empty value to turn the MSA server off: a request with `use_msa_server: true` then gets HTTP 400. A request with
`use_msa_server: false`, the default, never contacts an MSA server.

### 4.9 What to know before you deploy

**The service downloads the model weights at the first start.** It puts the structure checkpoint and the molecule
library in `$AIM_CACHE_PATH`, and it keeps the archive of the molecule library there. The default profile runs in
affinity mode. This mode also downloads the affinity checkpoint. Mount a persistent volume at that path, so that later
starts do not download again.

**The service downloads and checks the weights before it opens the HTTP port.** The download and the checks run
once, at the start of `bentoml serve`, before the workers start. During the download, the port is closed and refuses
connections. A failed download or check stops the start once with an error that names the file. A worker does not
download, and a failed start does not repeat the download in a loop.

**The service checks each downloaded file against a pinned sha256.** The digests belong to one revision of the
Hugging Face repository `boltz-community/boltz-2`. For each checkpoint, the service tries the Boltz gateway first,
then Hugging Face at that revision. The molecule archive `mols.tar` comes from Hugging Face only. The service writes a
download to a file with the extension `.part` and renames it only when the digest matches. A file that does not match counts as a failed URL, and the service tries the
next URL. A file with one URL is tried twice. When no URL gives a matching file, the start stops. The error lists the
URLs and the digests that the service received. A download that stops sending data for 60 seconds fails.

The service also checks a file that is already in the cache. With downloads on, the service deletes a checkpoint that
does not match, including one that you staged, and downloads it again. After a good check, the service
writes a marker file `<name>.sha256` next to the file. A later start then does not read the whole file again. The
service checks the file again when it cannot read the marker. In a cache that is read-only, there is no marker file,
and each start reads the file.

**The files in the `mols` directory are pickles, and the service loads them.** The service does not hash the directory.
It extracts the directory only from an archive `mols.tar` that matched, and then it writes the marker file `mols.sha256`
next to the directory. The marker names the digest of the archive. The marker shows where the directory came from. It
does not show that the files are unchanged since the extraction. With downloads on, the service uses a `mols` directory
only when the marker names the pinned digest, except in a read-only cache. The marker can be missing or name another
digest. This happens in a cache from an older version and with a directory that you staged. Then the service checks
`mols.tar` and downloads it again when it is missing or bad. It extracts the archive in place of the directory and
writes the marker. The first start after an upgrade on a shared cache replaces `mols` once. During that swap, replicas
of an older version that share the cache can briefly miss the directory. The service refuses an archive
with a symlink that does not point to a file inside `mols`. In a read-only cache the service cannot write the marker. It
keeps the `mols` directory and writes a warning to the log.

To use weights that you staged in that directory, set `BOLTZ2_DOWNLOAD_ASSETS` to `false`. The start then fails if a
file is missing. It also fails if a staged checkpoint does not match the pinned sha256 of that revision, and the
service does not delete the file. The service uses a staged `mols` directory as it is and does not read `mols.tar`.
When the directory has no marker that names the pinned digest, the service writes a warning that it is not verified.
If downloads are on, the directory is read-only and a file is missing, the start also fails once. The message names the
directory. Mount it writable, or stage the weights. This model does not need a
Hugging Face token.

**The default profile runs in affinity mode, and this mode costs more than structure mode.** The service downloads a
second checkpoint and keeps a second model loaded. It uses more accelerator memory, and the start-up is longer. A request
without an `affinity` property pays nothing extra. A deployment that needs only structure prediction can run in structure
mode: see section 4.11.

**The service becomes ready after its start-up work, and this takes longer at a first start.** The start-up work is the
download of missing weights, the load of the model and, with `BOLTZ2_OPTIMIZATIONS=on` (the default), the warm-up. The
warm-up compiles the model with test predictions. `/health` and `/readyz` answer HTTP 200 only after the warm-up. The
download time depends on the network, and affinity mode adds the download and the warm-up of the affinity model. With
`BOLTZ2_OPTIMIZATIONS=on`, the warm-up also compiles the triangle multiply path for complexes above 2048 tokens.

Set the probes of your orchestrator as follows. The start-up time includes the download and the warm-up.

* Use a `startupProbe` on `/health` or `/readyz`. Set `failureThreshold` times `periodSeconds` to a time that is
  longer than the download plus the warm-up. During the download a probe is refused. During the warm-up a probe times
  out, so set `timeoutSeconds` for this.
* Use a `readinessProbe` on `/health` or `/readyz`.
* Use a `livenessProbe` on `/healthz`. Do not use `/healthz` as the readiness probe: it only shows that the worker
  runs.

**A failed warm-up keeps the service not ready.** The service does not retry the warm-up, and the process does not
exit. In this state:

| Endpoint | Answer |
|---|---|
| `/health` and `/readyz` | HTTP 503. |
| `/healthz` | HTTP 200. The worker runs. |
| `POST /v1/inference` | HTTP 503 with `Retry-After` and the body `{"error": "..."}`. The service runs no prediction. A body that the request model refuses, for example an unknown `output_format`, still gets HTTP 400. Any other request gets 503, also a request that is above a limit. |
| `GET /v1/models` | HTTP 200. The list does not show the state. |

The service log has the error `Start-up warm-up failed` with the cause. Read the log, and restart the service to run
the warm-up again. A readiness probe on `/health` or `/readyz` keeps traffic away from the service in this state. Keep
the liveness probe on `/healthz`: a liveness probe on `/health` or `/readyz` restarts the service in a loop, and each
restart runs the warm-up again.

The `aim-runtime` commands show a failed warm-up as follows:

* `validate` stops with `Service not ready` after `--startup-timeout`. This holds also with `--service-url`.
* `benchmark` and `evaluate` stop with `Service not ready` after `--startup-timeout` when the command starts the
  service, or, for `evaluate` without `--service-url`, waits for it.
* With `--service-url`, `benchmark` stops after `--timeout-seconds` (30 seconds by default) with
  `BentoML service not reachable for benchmarking`. `evaluate` stops after `--timeout` (1800 seconds by default) with
  `BentoML service not reachable for evaluation`.

**`BOLTZ2_OPTIMIZATIONS` is the one performance setting.** `on`, the default, uses the optimized kernels and the
start-up compilation. `off` runs the upstream Boltz code without these, which is slower and has no start-up
compilation.

**Requests wait in a queue.** Each accelerator runs one prediction at a time. The service accepts 3 requests per
accelerator: one runs and two wait. A request over that gets HTTP 429 at once, and the client must retry it after a
delay. Send requests one after the other, or use more replicas.

**Each request has its own deadline.** The deadline counts from the arrival of the request and ends before
`BOLTZ2_REQUEST_TIMEOUT_SECONDS`. A request that waited so long in the queue that it can no longer finish gets HTTP
503 with `Retry-After`, and the service does not start it. This happens when the request waits longer than
`BOLTZ2_REQUEST_TIMEOUT_SECONDS` minus the time kept to send the answer minus `BOLTZ2_INFERENCE_RESERVE_SECONDS`.
The time kept to send the answer is 30 seconds, or 10 percent of `BOLTZ2_REQUEST_TIMEOUT_SECONDS` if that is less.
With the profile values (1800 and 600), the wait limit is 1170 seconds. With `use_msa_server: true`, the MSA stage has its own time
limit (`BOLTZ2_MSA_TIMEOUT_SECONDS`) inside the request deadline, and the time that remains is kept for the
prediction. The service does not start if `BOLTZ2_INFERENCE_RESERVE_SECONDS` is not smaller than
`BOLTZ2_REQUEST_TIMEOUT_SECONDS` minus the time kept to send the answer. The start-up error names both values. Set a client timeout that is not shorter than `BOLTZ2_REQUEST_TIMEOUT_SECONDS`, or the client gives up
before the service answers.

**The prediction time grows with the size of the complex.** It also grows with `sampling_steps`, `recycling_steps` and
`diffusion_samples`. A request near the limit of 2364 tokens takes the most time.

### 4.10 Environment variables

| Variable | Default | Effect |
|---|---|---|
| `BOLTZ2_MODE` | `structure` (the profile sets `affinity`) | `structure` or `affinity`. See section 4.11. |
| `BOLTZ2_OPTIMIZATIONS` | `on` | `on` or `off`. See section 4.9. |
| `BOLTZ2_AFFINITY_COMPILE` | `off` | `on` or `off`. `on` also compiles the affinity model. See section 4.11. |
| `BOLTZ2_MSA_SERVER_URL` | `https://api.colabfold.com` | MSA server for `use_msa_server` requests. An empty value turns the MSA server off. |
| `BOLTZ2_REQUEST_TIMEOUT_SECONDS` | `1800` (set by the profile) | Whole-request cap. The request deadline is set inside it. |
| `BOLTZ2_MSA_TIMEOUT_SECONDS` | `300` | Cap on the MSA-server work of one request. |
| `BOLTZ2_INFERENCE_RESERVE_SECONDS` | `600` | Time of the request deadline that the MSA stage cannot use, and the least time that a waiting request must have left to be started. |
| `BOLTZ2_MAX_CONCURRENCY` | `0` (the profile sets `3`) | Requests in the service before it answers 429. The value `0` means 3 for each accelerator. |
| `BOLTZ2_NUM_WORKERS` | `0` (the profile sets `0`) | Data loader worker processes. Keep the value `0`. A data loader fork from the worker thread of a request can deadlock. |
| `AIM_ACCELERATOR_COUNT` | `1` | Number of accelerators, a whole number. The service starts one worker for each. It also sets the default of `BOLTZ2_MAX_CONCURRENCY`. |
| `BOLTZ2_ACCELERATOR` | `gpu` (set by the profile) | `gpu` or `cuda` stops the start-up with an error when the container sees no GPU. `auto` uses a GPU when there is one and the CPU if not. `cpu` uses the CPU. |
| `BOLTZ2_DOWNLOAD_ASSETS` | `true` | Download the weights at start-up when they are not in `$AIM_CACHE_PATH`. |
| `AIM_CACHE_PATH` | `/workspace/model-cache` | Directory of the model weights. |

The profile sets `BOLTZ2_MODE` (`affinity`), `BOLTZ2_REQUEST_TIMEOUT_SECONDS` (1800), `BOLTZ2_MAX_CONCURRENCY` (3), `BOLTZ2_NUM_WORKERS` (0) and `BOLTZ2_ACCELERATOR` (`gpu`). A value that you pass with `docker run -e` does not change them. The profile does not set the other variables in this table, so `docker run -e` changes them.

### 4.11 Affinity prediction

Boltz-2 can predict the binding affinity of one ligand to the rest of the complex. The profile sets `BOLTZ2_MODE` to
`affinity`: the service loads the structure model and the affinity model, and serves both kinds of request. A request
without an `affinity` property gets the same answer as in structure mode. `BOLTZ2_MODE` is not case sensitive. Any
other value than `structure` or `affinity` stops the start-up with an error that lists the valid values.

`docker run -e BOLTZ2_MODE=structure` has no effect, because the profile value wins. To run in structure mode, mount
a copy of the profile file with `BOLTZ2_MODE: structure` over
`/workspace/aim-runtime/profiles/mit/boltz2/bentoml-mi300x-bf16-tp1-latency.yaml` in the container (`docker run -v`). The service then loads
the structure model only, does not download the affinity checkpoint, and answers a request with an `affinity` property with HTTP 400 and the text
`affinity is not served by this profile`.

The affinity model costs the following, compared with structure mode: more weights to download, more start-up time for
the warm-up, and more accelerator memory (the model stays resident). A request without an `affinity` property pays
nothing extra at run time. A request with one adds the affinity pass, `affinity_s` in `timing`.

With `BOLTZ2_OPTIMIZATIONS=on`, the start-up warm-up runs one complex with a ligand through both models. It compiles the
structure model, and it runs the affinity model with the triangle kernels and a CUDA graph of its score model. The
first affinity request then does not pay the one-time load of the kernels of the affinity model. The affinity model
is not compiled in this case. With `BOLTZ2_OPTIMIZATIONS=off`, only this one complex runs, in eager mode. In structure mode with `BOLTZ2_OPTIMIZATIONS=off`, there is no warm-up.

`BOLTZ2_AFFINITY_COMPILE=on` is an option for `BOLTZ2_MODE=affinity` with `BOLTZ2_OPTIMIZATIONS=on`. It is `off` by
default, and the profile does not set it, so `docker run -e BOLTZ2_AFFINITY_COMPILE=on` turns it on. The service
then also compiles the Transition and token-transformer modules of the affinity model with TorchInductor. The warm-up
runs 3 affinity sampling steps and a second affinity request at one crop size, so the start-up takes longer. Set the
`startupProbe` to allow for it. The warm-up covers only these crop sizes. An affinity request with another crop size
compiles on its first request, and this request takes longer. `runtime.affinity_compile_status` shows the compile status of the affinity model.
The compiles of the affinity model appear in `runtime.warmup` under the labels `affinity_<selector>`. In structure mode, or with
`BOLTZ2_OPTIMIZATIONS=off`, the service ignores the option and writes one log line. A value other than `on` or `off` stops the start-up.

#### The affinity request

Add one `affinity` entry to `properties`. `binder` is the `id` of one ligand in `sequences`:

```json
{
  "data": {
    "name": "trp_cage_aspirin",
    "sequences": [
      {"protein": {"id": "A", "sequence": "NLYIQWLKDGGPSSGRPPPS"}},
      {"ligand": {"id": "B", "smiles": "CC(=O)OC1=CC=CC=C1C(=O)O"}}
    ],
    "properties": [{"affinity": {"binder": "B"}}],
    "affinity_mw_correction": false,
    "sampling_steps_affinity": 200,
    "diffusion_samples_affinity": 5
  }
}
```

The service predicts the structure first. It takes the best sample (rank 0) and runs the affinity model on it, as
`boltz predict` does. The affinity pass uses 5 recycling steps and one parallel sample. It crops the complex to 256
tokens and 2048 atoms around the binder, and it does not use templates. The settings `recycling_steps`,
`sampling_steps`, `diffusion_samples` and `step_scale` of the request apply to the structure pass. The `step_scale`
also applies to the affinity pass.

The binder must follow these rules:

* The request has one `affinity` entry, and `binder` is one `id` string.
* The binder is a ligand with one chain, one copy and one residue.
* The service refuses a ligand with a list of `id` values for more than one copy. It also refuses a `ccd` list of
  more than one code, and another ligand entry with the same `smiles` or `ccd`.
* The binder is a ligand, not a polymer chain. Boltz supports the affinity of small molecules to protein targets.
  For an RNA or DNA target, the values are not reliable.
* The `smiles` of the binder is a string that is not empty.
* A binder that is a `smiles` ligand has at most 128 heavy atoms in its largest fragment. Above that, the service
  answers HTTP 422.
* Boltz advises against more than 56 atoms, which was the maximum in training.

The service answers HTTP 400 for a request that breaks a rule, except the atom limit (HTTP 422). The text has the
reason, for example `properties.affinity.binder must be the id of a ligand in sequences` or
`the affinity binder must be a ligand with one copy`.

#### The affinity response

The key `affinity` holds the values that `boltz predict` writes to its `affinity_<id>.json` file:

```json
{
  "affinity": {
    "affinity_pred_value": 0.42,
    "affinity_probability_binary": 0.87,
    "affinity_pred_value1": 0.40,
    "affinity_probability_binary1": 0.85,
    "affinity_pred_value2": 0.44,
    "affinity_probability_binary2": 0.89
  },
  "timing": {"runtime_s": 41.7, "affinity_s": 22.5}
}
```

| Key | Meaning |
|---|---|
| `affinity_pred_value` | Predicted binding affinity, as the base-10 logarithm of the IC50 in micromolar. A lower value means a stronger binder. Use it to compare known binders, for example in hit-to-lead work, and not to compare non-binders. |
| `affinity_probability_binary` | Probability, from 0 to 1, that the ligand binds. Use it to separate binders from decoys, for example in a screen. |
| `affinity_pred_value1`, `affinity_probability_binary1`, `affinity_pred_value2`, `affinity_probability_binary2` | The values of the first and the second member of the model ensemble. The two main keys are the values of the ensemble. |

The values in the example, including the timing values, are illustrations. They are not measurements.

If the complex cannot be featurized for the affinity model, the service answers HTTP 400 and no structure is returned.

### 4.12 Run the harness

The image has a harness for the `aim-runtime` commands `validate`, `benchmark` and `evaluate`. The examples use
`<IMAGE>` for the image name. They add the options of section 1.1: `AIM_ID`, `AIM_PROFILE_ID`, the cache mount and the
GPU devices. The `RUN_OPTS` variable holds these options, and a host directory at `/results` keeps the result files.

| Command | Result file in `--output-dir` | Service |
|---|---|---|
| `validate` | `validate_results.json` | Starts the service when you give no `--service-url`. |
| `benchmark` | `harness_benchmark_results.json` and `benchmark_records.json` | Starts the service when you give no `--service-url`. |
| `evaluate` | `evaluate_results.json` and `evaluate_records.json` | Scores a running service. Add `--start-service` to start one. |

Each command writes its result files to the directory of `--output-dir`. Without `--output-dir`, the commands write
as follows:

* `validate` and `evaluate` write no file. They print the result to the standard output.
* `benchmark` writes its files to the current directory. In a container, set `--output-dir` to keep the files.

The default `--startup-timeout` of `benchmark` and `evaluate` is 120 seconds. This is not enough for a first start of
this AIM. Set `--startup-timeout 3600`, or the time that your network needs. The default of `validate` is 3600 seconds.

```bash
RUN_OPTS="--rm \
  -e AIM_ID=mit/boltz2 -e AIM_PROFILE_ID=<PROFILE_ID> \
  -v /path/to/model-cache:/workspace/model-cache \
  -v $PWD/results:/results \
  --device=/dev/kfd --device=/dev/dri --group-add video --ipc=host"

docker run $RUN_OPTS <IMAGE> validate --output-dir /results

docker run $RUN_OPTS <IMAGE> benchmark --startup-timeout 3600 --output-dir /results

docker run $RUN_OPTS <IMAGE> evaluate --start-service --startup-timeout 3600 --output-dir /results
```

To use a service that already runs, run the entrypoint of the image in that container and give the address of the
service: `docker exec <CONTAINER> /workspace/entrypoint.py validate --service-url http://localhost:8000 --output-dir
/results`. The same form works for `benchmark` and `evaluate`. For `evaluate`, leave out `--start-service` and `--service-url`: the
command then waits for the service on the port of the profile.

#### Settings file

Give options to `benchmark` and `evaluate` with `--config <file>`. The file is YAML. Mount it into the container, for
example with `-v "$PWD/harness.yaml:/workspace/harness.yaml:ro"`, and use `--config /workspace/harness.yaml`:

```yaml
# benchmark
benchmark_set: timing-18          # default; "smoke" runs a short timing without fixtures
benchmark_recipe: fixture         # "fixture" (default) or "served"
benchmark_blocks: 3               # requests of each target; warm values need 2 or more
benchmark_reference_file: /workspace/reference_times.json

# evaluate
eval_set: accuracy-gate
eval_dir: /workspace/model/benchmarks-accuracy
```

The `served` recipe leaves `sampling_steps`, `step_scale` and `use_msa_server` to the defaults of the service. The
speed ratios need the `fixture` recipe. The warm values (the warm ratios and the warm latency) need `benchmark_blocks`
of 2 or more. The set `smoke` gives no speed ratios.

#### Reference times

With `benchmark_reference_file`, the benchmark reports speed ratios: the reference time divided by the time of this
service. A ratio above 1 means that this service is faster. The file is JSON. Each key under `targets` is the
`label` of a benchmark target. `first_s` is the reference time of the first request of the target. `warm_s` is the
reference time of a later request. `alt_warm_s` is a second reference time for later requests, and it is optional.
All times are positive numbers in seconds. The benchmark compares `first_s` with the first request, and `warm_s` and
`alt_warm_s` with the median of the later requests. Without the file, the benchmark reports only the times of this
service.

The run stops with an error when the file has no `targets` mapping, or when a time is not a positive number. A target
that is not in the file gets its times, but no ratio.

```json
{
  "targets": {
    "<label>": {"first_s": <seconds>, "warm_s": <seconds>, "alt_warm_s": <seconds>}
  }
}
```

#### Accuracy gate

`evaluate` grades the accuracy only for a set of targets that has the recipe of the gate and has reference
structures. The service predicts the targets of the default set, `fast`, but `evaluate` does not grade them. To grade
the accuracy:

1. Select the set `accuracy-gate`. Add `-e BOLTZ2_BENCHMARK_DIR=/workspace/model/benchmarks-accuracy -e
   BOLTZ2_BENCHMARK_SET=accuracy-gate` to `docker run`, or use `eval_dir` and `eval_set` in the settings file.
2. Stage the reference structures. Mount a host directory at `/workspace/data` with `-v <DIR>:/workspace/data:ro`.
   `<DIR>/references/<label>.cif` is the structure of each target. To mount at another path, set `AIM_DATA_DIR` to it.
   A target without a file is predicted, and its RMSD is not available.
3. Let the service reach an MSA server. The recipe of the gate sets `use_msa_server: true`, so the container needs
   outbound network access to `BOLTZ2_MSA_SERVER_URL`. See section 4.8: the protein sequences go to that server.

The gate passes when all of these are true:

* The mean C-alpha RMSD is not above 8.0 angstrom.
* The mean `complex_plddt` is at least 0.90.
* Each target has a `complex_plddt` of at least 0.70.

In the image, the file of each target is `/workspace/model/benchmarks-accuracy/<label>/<label>.json`. It gives the
`reference_url` (RCSB) and the `reference_sha256` of the structure. This command downloads the structures to
`./data/references` and checks each sha256:

```bash
mkdir -p data
docker run --rm --entrypoint python3 -v "$PWD/data:/data" <IMAGE> -c '
import hashlib, json, pathlib, urllib.request

for case in sorted(pathlib.Path("/workspace/model/benchmarks-accuracy").glob("*/*.json")):
    meta = json.loads(case.read_text())["metadata"]
    body = urllib.request.urlopen(meta["reference_url"]).read()
    assert hashlib.sha256(body).hexdigest() == meta["reference_sha256"], case.name
    target = pathlib.Path("/data") / meta["reference_file"]
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_bytes(body)
'
```

## 5. Advanced deployment scenarios

### 5.1 Selecting a different profile

Each profile of this AIM is pinned with `AIM_PROFILE_ID`. The profile identifier is the filename of the profile
without the `.yaml` extension. The [README](README.md) lists the available profiles and their accelerator counts.

```bash
docker run \
  -e AIM_ID=mit/boltz2 \
  -e AIM_PROFILE_ID=<PROFILE_ID> \
  -v /path/to/model-cache:/workspace/model-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8000:8000 \
  amdenterpriseai/aim-instinct-model-mit-boltz2:2026.24.0-preview
```

Section 1.1 describes how the runtime uses `AIM_PROFILE_ID`. If the profile uses a different number of accelerators
than the default profile, change the accelerator count under `resources` in the section 3.1 manifest to match.

## 6. Monitoring and troubleshooting

### 6.1 Getting help on the commands

A general help command is available as follows:

```bash
docker run \
  amdenterpriseai/aim-instinct-model-mit-boltz2:2026.24.0-preview \
  --help
```

A help command for specific subcommands is also available:

```bash
docker run \
  amdenterpriseai/aim-instinct-model-mit-boltz2:2026.24.0-preview \
  <subcommand> --help
```

### 6.2 Enabling detailed logging

```bash
docker run \
  -e AIM_LOG_LEVEL=DEBUG \
  -e AIM_ID=mit/boltz2 \
  -e AIM_PROFILE_ID=bentoml-mi300x-bf16-tp1-latency \
  -v /path/to/model-cache:/workspace/model-cache \
  --device=/dev/kfd --device=/dev/dri \
  --group-add video --ipc=host \
  -p 8000:8000 \
  amdenterpriseai/aim-instinct-model-mit-boltz2:2026.24.0-preview
```

### 6.3 Checking profile selection results

It is possible to check which profile AIM selects from the given environment variables.

```bash
docker run \
  -e AIM_ID=mit/boltz2 \
  -e AIM_ACCELERATOR_COUNT=1 \
  -e AIM_PRECISION=bf16 \
  -e AIM_ACCELERATOR_MODEL=MI300X \
  amdenterpriseai/aim-instinct-model-mit-boltz2:2026.24.0-preview \
  dry-run
```

### 6.4 List available profiles

```bash
docker run \
  amdenterpriseai/aim-instinct-model-mit-boltz2:2026.24.0-preview \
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
