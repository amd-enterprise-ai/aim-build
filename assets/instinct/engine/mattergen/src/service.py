# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""BentoML service for MatterGen crystal-structure generation.

Transport only: check the request, run the runner, and return the response
envelope. ``/health`` and ``/v1/models`` come from the mounted ``canonical_api``
app.
"""

import secrets
import time
from typing import Any

import bentoml
import config
import model_runner
import scoring
from bentoml.exceptions import InvalidArgument
from canonical_api import build_canonical_app
from pydantic import BaseModel


class BentoArgs(BaseModel):
    # Overridden by AIM_PORT, or MATTERGEN_PORT for a hand-run service.
    port: int = config.PORT


args = bentoml.use_arguments(BentoArgs)


@bentoml.service(
    name="mattergen-inference",
    traffic={"timeout": config.REQUEST_TIMEOUT_S},
    http={"port": args.port},
)
# The mounted app needs the same port the service binds, because /health
# forwards to /healthz on it.
@bentoml.asgi_app(build_canonical_app(args.port, config.MODEL_ID), path="/")
class MatterGenService:
    def __init__(self) -> None:
        self._runner = model_runner.MatterGenRunner()
        # Puts the downloads, the loads and the first kernel launches inside the
        # readiness window rather than the first request.
        if config.WARMUP_ON_STARTUP:
            for checkpoint in config.PRELOAD:
                self._runner.ensure_loaded(checkpoint)
                self._runner.warm_up(checkpoint)

    @bentoml.api(route="/v1/inference")
    def predict(
        self,
        # One of the nine checkpoints of microsoft/mattergen; empty means
        # MATTERGEN_DEFAULT_CHECKPOINT (mattergen_base).
        checkpoint: str = "",
        # Structures to sample.
        num_samples: int = 16,
        # Structures per reverse-diffusion pass; 0 means MATTERGEN_BATCH_SIZE.
        batch_size: int = 0,
        # Target values of the properties the checkpoint conditions on, for
        # example {"chemical_system": "Li-O"}; empty samples unconditionally.
        properties: dict[str, Any] | None = None,
        # Classifier-free guidance; empty means 2.0 with properties, 0 without.
        guidance: float | None = None,
        # Empty draws a random seed, echoed in the response.
        seed: int | None = None,
        # Count distinct structures with StructureMatcher (slower for large batches).
        uniqueness: bool = True,
    ) -> dict:
        """Sample crystal structures from MatterGen, unconditionally or conditioned on properties."""
        base_seed = int(seed) if seed is not None else secrets.randbelow(2**31)
        try:
            req = model_runner.normalize_request(checkpoint, num_samples, batch_size, properties, guidance, base_seed)
            result = self._runner.generate(req)
        except ValueError as exc:
            raise InvalidArgument(str(exc)) from exc

        start = time.perf_counter()
        described = [scoring.describe(s) for s in result["structures"]]
        stats = scoring.stats(described, result["structures"], req.properties_dict, uniqueness=bool(uniqueness))
        score_s = time.perf_counter() - start
        return {
            "structures": described,
            "stats": stats,
            "checkpoint": req.checkpoint,
            "properties": req.properties_dict,
            "guidance": req.guidance,
            "num_samples": req.num_samples,
            "batch_size": req.batch_size,
            "seed": base_seed,
            "device": self._runner.device,
            "optimizations": config.OPT_SUMMARY,
            "timings_s": {
                "generate": round(result["generate_s"], 4),
                "score": round(score_s, 4),
                "structures_per_s": round(req.num_samples / result["generate_s"], 3) if result["generate_s"] else None,
            },
        }
