# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""BentoML service for MatterSim energies, forces, stresses and relaxations.

Transport only: check the request, run the runner, and return the response
envelope. ``/health`` and ``/v1/models`` come from the mounted ``canonical_api``
app.
"""

import time
from typing import Any

import bentoml
import config
import model_runner
import structures
from bentoml.exceptions import InvalidArgument
from canonical_api import build_canonical_app
from pydantic import BaseModel


class BentoArgs(BaseModel):
    # Overridden by AIM_PORT, or MATTERSIM_PORT for a hand-run service.
    port: int = config.PORT


args = bentoml.use_arguments(BentoArgs)


@bentoml.service(
    name="mattersim-inference",
    traffic={"timeout": config.REQUEST_TIMEOUT_S},
    http={"port": args.port},
)
# The mounted app needs the same port the service binds, because /health
# forwards to /healthz on it.
@bentoml.asgi_app(build_canonical_app(args.port, config.MODEL_ID), path="/")
class MatterSimService:
    def __init__(self) -> None:
        self._runner = model_runner.MatterSimRunner()
        # Puts the downloads, the loads and the first kernel launches inside the
        # readiness window rather than the first request.
        if config.WARMUP_ON_STARTUP:
            for model in config.PRELOAD:
                self._runner.ensure_loaded(model)
                self._runner.warm_up(model)

    @bentoml.api(route="/v1/inference")
    def predict(
        self,
        # Each {"format": "cif" | "poscar" | "atoms", "data": ...}; see the API docs.
        structures: list[Any],
        # "predict" returns energy, forces and stress; "relax" relaxes each
        # structure first and returns them for the relaxed structure.
        task: str = "predict",
        # "1M" or "5M"; empty means MATTERSIM_DEFAULT_MODEL.
        model: str = "",
        compute_forces: bool = True,
        compute_stress: bool = True,
        # Only for task "relax": fmax (eV/Å), max_steps, relax_cell, optimizer.
        relax: dict[str, Any] | None = None,
    ) -> dict:
        """Predict, or relax and predict, the energy, forces and stress of periodic structures with MatterSim."""
        try:
            req = model_runner.normalize_request(task, model, compute_forces, compute_stress, relax)
            start = time.perf_counter()
            atoms_list = _parse(structures)
            parse_s = time.perf_counter() - start
            run = self._runner.relax if req.task == "relax" else self._runner.predict
            result = run(req, atoms_list)
        except ValueError as exc:
            raise InvalidArgument(str(exc)) from exc

        n_atoms = sum(len(a) for a in atoms_list)
        compute_s = result["compute_s"]
        return {
            "results": result["results"],
            "task": req.task,
            "model": req.model,
            "relax": vars(req.relax) if req.relax else None,
            "num_structures": len(atoms_list),
            "num_atoms": n_atoms,
            "device": self._runner.device,
            "optimizations": config.OPT_SUMMARY,
            "timings_s": {
                "parse": round(parse_s, 4),
                "compute": round(compute_s, 4),
                "atoms_per_s": round(n_atoms / compute_s, 2) if compute_s else None,
            },
        }


def _parse(items):
    # Inside predict() the request field `structures` hides the module.
    return structures.parse_structures(items)
