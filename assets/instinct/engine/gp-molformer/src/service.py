# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""BentoML service for GP-MoLFormer molecule generation.

Transport only: check the request, run the runner, and return the response
envelope. ``/health`` and ``/v1/models`` come from the mounted ``canonical_api``
app.
"""

import secrets
import time

import bentoml
import config
import model_runner
import scoring
from bentoml.exceptions import InvalidArgument
from canonical_api import build_canonical_app
from pydantic import BaseModel


class BentoArgs(BaseModel):
    # Overridden by AIM_PORT, or GPMOLFORMER_PORT for a hand-run service.
    port: int = config.PORT


args = bentoml.use_arguments(BentoArgs)


@bentoml.service(
    name="gp-molformer-inference",
    traffic={"timeout": config.REQUEST_TIMEOUT_S},
    http={"port": args.port},
)
# The mounted app needs the same port the service binds, because /health
# forwards to /healthz on it.
@bentoml.asgi_app(build_canonical_app(args.port, config.MODEL_ID), path="/")
class GPMolFormerService:
    def __init__(self) -> None:
        self._runner = model_runner.GPMolFormerRunner()
        # Puts the download, the load and the first kernel launches inside the
        # readiness window rather than the first request.
        if config.WARMUP_ON_STARTUP:
            self._runner.ensure_loaded()
            self._runner.warm_up()

    @bentoml.api(route="/v1/inference")
    def predict(
        self,
        # Molecules to sample.
        num_samples: int = 100,
        # SMILES prefix the model completes, for example "c1cccc"; empty samples
        # unconditionally.
        scaffold: str = "",
        # Empty draws a random seed, echoed in the response. The same seed and
        # batch_size give the same molecules on the same device.
        seed: int | None = None,
        # Softmax temperature; 1.0 is the model's own distribution.
        temperature: float = 1.0,
        # 0 samples from the full vocabulary, as upstream does.
        top_k: int = 0,
        # Tokens per sequence including the start token; 0 means the model's 202.
        max_length: int = 0,
        # Sequences per generate() call; 0 means GPMOLFORMER_BATCH_SIZE.
        batch_size: int = 0,
    ) -> dict:
        """Sample SMILES strings from GP-MoLFormer, with RDKit validity and uniqueness."""
        base_seed = int(seed) if seed is not None else secrets.randbelow(2**31)
        try:
            req = model_runner.normalize_request(
                num_samples, scaffold, base_seed, temperature, top_k, max_length, batch_size
            )
            result = self._runner.generate(req)
        except ValueError as exc:
            raise InvalidArgument(str(exc)) from exc

        start = time.perf_counter()
        stats, canon = scoring.basic_stats(result["smiles"], req.scaffold)
        score_s = time.perf_counter() - start
        return {
            "smiles": result["smiles"],
            "valid": [c is not None for c in canon],
            "stats": stats,
            "num_samples": req.num_samples,
            "scaffold": req.scaffold,
            "seed": base_seed,
            "temperature": req.temperature,
            "top_k": req.top_k or 0,
            "max_length": req.max_length,
            "batch_size": req.batch_size,
            "device": self._runner.device,
            "optimizations": config.OPT_SUMMARY,
            "timings_s": {
                "generate": round(result["generate_s"], 4),
                "score": round(score_s, 4),
                "molecules_per_s": round(req.num_samples / result["generate_s"], 2) if result["generate_s"] else None,
            },
        }
