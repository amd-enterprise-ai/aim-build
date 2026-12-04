<!--
Copyright © Advanced Micro Devices, Inc., or its affiliates.

SPDX-License-Identifier: MIT
-->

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
