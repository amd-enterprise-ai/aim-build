<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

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
