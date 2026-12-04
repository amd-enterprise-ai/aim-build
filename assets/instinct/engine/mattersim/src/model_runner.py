# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""MatterSimRunner: downloads and loads MatterSim checkpoints, predicts and relaxes.

``predict`` returns the energy, forces and stress of each structure, with
structures grouped into forward passes of at most ``MAX_BATCH_ATOMS`` atoms.
``relax`` runs MatterSim's ``BatchRelaxer`` (ASE FIRE or BFGS on a batch of
structures, optionally with a FrechetCellFilter so the cell relaxes too) and
returns the last structure of each trajectory.

Request checks, batching and checkpoint paths are plain Python, so tests run
without torch.
"""

import dataclasses
import hashlib
import logging
import os
import threading
import time
import urllib.request

import config

logger = logging.getLogger(__name__)

TASKS = ("predict", "relax")
OPTIMIZERS = ("FIRE", "BFGS")
DOWNLOAD_TIMEOUT_S = 300


@dataclasses.dataclass(frozen=True)
class RelaxOptions:
    fmax: float
    max_steps: int
    relax_cell: bool
    optimizer: str


@dataclasses.dataclass(frozen=True)
class InferenceRequest:
    task: str
    model: str
    compute_forces: bool
    compute_stress: bool
    relax: RelaxOptions | None


def _bool(value, name):
    if not isinstance(value, bool):
        raise ValueError("%s must be true or false" % name)
    return value


def normalize_relax(options):
    """Check the ``relax`` object of a request and fill in defaults."""
    options = {} if options is None else options
    if not isinstance(options, dict):
        raise ValueError("relax must be an object")
    unknown = set(options) - {"fmax", "max_steps", "relax_cell", "optimizer"}
    if unknown:
        raise ValueError("relax has unknown keys %s" % sorted(unknown))
    fmax = options.get("fmax", config.DEFAULT_FMAX)
    if isinstance(fmax, bool) or not isinstance(fmax, int | float) or not 0.0 < float(fmax) <= 10.0:
        raise ValueError("relax.fmax must be a number above 0 and at most 10 (eV/Å)")
    steps = options.get("max_steps", config.DEFAULT_RELAX_STEPS)
    if isinstance(steps, bool) or not isinstance(steps, int) or not 1 <= steps <= config.MAX_RELAX_STEPS:
        raise ValueError("relax.max_steps must be an integer from 1 to %d" % config.MAX_RELAX_STEPS)
    optimizer = options.get("optimizer", "FIRE")
    if not isinstance(optimizer, str) or optimizer.upper() not in OPTIMIZERS:
        raise ValueError("relax.optimizer must be one of %s" % ", ".join(OPTIMIZERS))
    return RelaxOptions(
        float(fmax), steps, _bool(options.get("relax_cell", False), "relax.relax_cell"), optimizer.upper()
    )


def normalize_request(task, model, compute_forces, compute_stress, relax):
    """Check a request's fields and fill in defaults. Raises ValueError with a message for the caller."""
    if task not in TASKS:
        raise ValueError("task must be one of %s" % ", ".join(TASKS))
    model = model or config.DEFAULT_MODEL
    if model not in config.CHECKPOINTS:
        raise ValueError("model must be one of %s" % ", ".join(sorted(config.CHECKPOINTS)))
    if task == "predict" and relax is not None:
        raise ValueError("relax options apply only to task 'relax'")
    return InferenceRequest(
        task,
        model,
        _bool(compute_forces, "compute_forces"),
        _bool(compute_stress, "compute_stress"),
        normalize_relax(relax) if task == "relax" else None,
    )


def atom_batches(sizes, max_atoms):
    """Group structure indices, in order, into batches of at most ``max_atoms`` atoms."""
    batches, current, count = [], [], 0
    for i, n in enumerate(sizes):
        if current and count + n > max_atoms:
            batches.append(current)
            current, count = [], 0
        current.append(i)
        count += n
    if current:
        batches.append(current)
    return batches


def checkpoint_path(model):
    """Where ``model``'s checkpoint is kept in the cache: one directory per pinned commit."""
    filename, _ = config.CHECKPOINTS[model]
    return os.path.join(config.CACHE_DIR, "mattersim", config.CHECKPOINT_REVISION, filename)


def _sha256(path):
    digest = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def ensure_checkpoint(model):
    """Download ``model``'s checkpoint into the cache unless a verified copy is there; return its path."""
    filename, sha = config.CHECKPOINTS[model]
    path = checkpoint_path(model)
    if os.path.isfile(path) and _sha256(path) == sha:
        return path
    os.makedirs(os.path.dirname(path), exist_ok=True)
    url = "%s/%s/pretrained_models/%s" % (config.CHECKPOINT_BASE_URL, config.CHECKPOINT_REVISION, filename)
    tmp = "%s.%d.part" % (path, os.getpid())
    logger.info("downloading %s", url)
    try:
        with urllib.request.urlopen(url, timeout=DOWNLOAD_TIMEOUT_S) as resp, open(tmp, "wb") as out:
            while chunk := resp.read(1 << 20):
                out.write(chunk)
        got = _sha256(tmp)
        if got != sha:
            raise RuntimeError("%s has SHA-256 %s, expected %s" % (url, got, sha))
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)
    return path


def _rows(array):
    return [[float(x) for x in row] for row in array]


def relax_converged(first, last, fmax, relax_cell):
    """Whether the last frame of a relaxation meets ``fmax``, judged as the optimizer judges it.

    ``first`` and ``last`` are the first and last trajectory frames of MatterSim's
    BatchRelaxer: each carries the energy, forces and stress (GPa) computed on it.
    With ``relax_cell`` the criterion includes the cell's generalized forces from a
    FrechetCellFilter referenced to the starting cell, as during the relaxation.
    """
    import numpy as np  # noqa: PLC0415
    from ase.calculators.singlepoint import SinglePointCalculator  # noqa: PLC0415
    from ase.filters import FrechetCellFilter  # noqa: PLC0415
    from ase.stress import full_3x3_to_voigt_6_stress  # noqa: PLC0415
    from ase.units import GPa  # noqa: PLC0415

    atoms = first.copy()
    target = FrechetCellFilter(atoms) if relax_cell else atoms
    atoms.set_cell(last.cell.array, scale_atoms=False)
    atoms.set_positions(last.get_positions())
    stress = np.asarray(last.info["stress"], dtype=float).reshape(3, 3) * GPa
    atoms.calc = SinglePointCalculator(
        atoms,
        energy=float(last.info["total_energy"]),
        forces=np.asarray(last.arrays["forces"], dtype=float),
        stress=full_3x3_to_voigt_6_stress(stress),
    )
    forces = np.asarray(target.get_forces(), dtype=float)
    return bool((forces**2).sum(axis=1).max() < fmax**2)


class MatterSimRunner:
    def __init__(self):
        self._lock = threading.Lock()
        self._potentials = {}
        self.load_s = {}
        # Fail here, while the service starts, rather than on the first request
        # when warm-up is off.
        self._device = self._select_device()

    @property
    def device(self):
        return self._device

    def _select_device(self):
        import torch  # noqa: PLC0415 -- heavy import, kept lazy

        if torch.cuda.is_available():
            return "cuda"
        if config.ALLOW_CPU:
            logger.warning("no GPU visible; MatterSim runs on the CPU because MATTERSIM_ALLOW_CPU is set")
            return "cpu"
        raise RuntimeError(
            "no GPU visible to torch. Map /dev/kfd and /dev/dri into the container, "
            "or set MATTERSIM_ALLOW_CPU=1 to run on the CPU."
        )

    def ensure_loaded(self, model):
        """Download (into the cache) and load ``model``'s checkpoint, once. Returns the Potential."""
        with self._lock:
            return self._load_locked(model)

    def _load_locked(self, model):
        if model in self._potentials:
            return self._potentials[model]
        import torch  # noqa: PLC0415
        from mattersim.forcefield.potential import Potential  # noqa: PLC0415

        # The checkpoints are fp32. TF32 matmuls are off by default in torch;
        # set it explicitly so a CUDA build matches.
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
        start = time.perf_counter()
        path = ensure_checkpoint(model)
        potential = Potential.from_checkpoint(path, device=self._device, load_training_state=False)
        potential.model.eval()
        self._potentials[model] = potential
        self.load_s[model] = time.perf_counter() - start
        logger.info("MatterSim %s loaded on %s in %.1f s", model, self._device, self.load_s[model])
        return potential

    def warm_up(self, model):
        from ase.build import bulk  # noqa: PLC0415

        req = normalize_request("predict", model, True, True, None)
        self.predict(req, [bulk("Si", "diamond", a=5.43)])

    def predict(self, req, atoms_list):
        """Energy, and optionally forces and stress, of every structure. Requests run one at a time."""
        from mattersim.datasets.utils.build import build_dataloader  # noqa: PLC0415

        with self._lock:
            potential = self._load_locked(req.model)
            energies, forces, stresses = [None] * len(atoms_list), [None] * len(atoms_list), [None] * len(atoms_list)
            start = time.perf_counter()
            for batch in atom_batches([len(a) for a in atoms_list], config.MAX_BATCH_ATOMS):
                loader = build_dataloader([atoms_list[i] for i in batch], batch_size=len(batch), only_inference=True)
                # MatterSim computes the stress only together with the forces.
                e, f, s = potential.predict_properties(
                    loader,
                    include_forces=req.compute_forces or req.compute_stress,
                    include_stresses=req.compute_stress,
                )
                for k, i in enumerate(batch):
                    energies[i] = float(e[k])
                    forces[i] = f[k] if req.compute_forces else None
                    stresses[i] = s[k] if req.compute_stress else None
            self._synchronize()
            elapsed = time.perf_counter() - start
        results = [
            self._properties(atoms, e, f, s)
            for atoms, e, f, s in zip(atoms_list, energies, forces, stresses, strict=True)
        ]
        return {"results": results, "compute_s": elapsed}

    def relax(self, req, atoms_list):
        """Relax every structure with MatterSim's BatchRelaxer. Requests run one at a time."""
        import structures  # noqa: PLC0415
        from mattersim.applications.batch_relax import BatchRelaxer  # noqa: PLC0415

        opts = req.relax
        with self._lock:
            potential = self._load_locked(req.model)
            relaxer = BatchRelaxer(
                potential,
                optimizer=opts.optimizer,
                filter="FRECHETCELLFILTER" if opts.relax_cell else None,
                fmax=opts.fmax,
                max_natoms_per_batch=config.MAX_BATCH_ATOMS,
                max_n_steps=opts.max_steps,
            )
            start = time.perf_counter()
            trajectories = relaxer.relax(atoms_list)
            self._synchronize()
            elapsed = time.perf_counter() - start
        results = []
        for i in range(len(atoms_list)):
            trajectory = trajectories[i]
            first, last = trajectory[0], trajectory[-1]
            # Each trajectory frame is the structure the forces were computed
            # on; the optimizer stops when that frame meets fmax or after
            # max_steps frames, so the frame count alone cannot tell which.
            item = self._properties(
                last,
                last.info["total_energy"],
                last.arrays["forces"] if req.compute_forces else None,
                last.info["stress"] if req.compute_stress else None,
            )
            item["initial_energy_eV"] = float(first.info["total_energy"])
            item["relaxed"] = dict(
                structures.describe(last),
                steps=len(trajectory),
                converged=relax_converged(first, last, opts.fmax, opts.relax_cell),
            )
            results.append(item)
        return {"results": results, "compute_s": elapsed}

    def _synchronize(self):
        if self._device == "cuda":
            import torch  # noqa: PLC0415

            torch.cuda.synchronize()

    @staticmethod
    def _properties(atoms, energy, forces, stress):
        import numpy as np  # noqa: PLC0415

        n = len(atoms)
        item = {
            "formula": atoms.get_chemical_formula(mode="hill"),
            "num_atoms": n,
            "energy_eV": float(energy),
            "energy_per_atom_eV": float(energy) / n,
        }
        if forces is not None:
            forces = np.asarray(forces, dtype=float)
            item["forces_eV_per_A"] = _rows(forces)
            item["max_force_eV_per_A"] = float(np.linalg.norm(forces, axis=1).max())
        if stress is not None:
            item["stress_GPa"] = _rows(np.asarray(stress, dtype=float).reshape(3, 3))
        return item
