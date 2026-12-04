# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# Engine leaf (Layer 1) for ORBIT-2: deps + vendored upstream + serving code.
# No aim-runtime, no harness, no serve ENTRYPOINT, no AIM_ID — those are Layer 2/3.
ARG BASE_IMAGE=docker.io/rocm/pytorch:rocm7.0.2_ubuntu24.04_py3.12_pytorch_release_2.8.0
FROM ${BASE_IMAGE}

# Ubuntu 24.04 (noble) is PEP-668 externally managed; Layer-1 installs into the
# base environment.
ENV PIP_BREAK_SYSTEM_PACKAGES=1

# Weightless image: no phone-home on the runtime HF weights download, which
# lands in AIM_CACHE_PATH when no weights directory is mounted.
ENV HF_HUB_DISABLE_TELEMETRY=1
ENV AIM_CACHE_PATH=/workspace/model-cache
ENV HF_HOME=/workspace/model-cache

# Never let importing the model initialize MPI. climate_learn.data.itermodule does
# `from climate_learn.dist.distdataset import *`, and distdataset.py evaluates
# `comm=MPI.COMM_WORLD` as a default argument at class-definition time — so
# `from mpi4py import MPI` runs, and with mpi4py's default rc that calls MPI_Init.
# Inside a Slurm step Open MPI then detects a direct srun launch, tries Slurm's
# PMIx, cannot reach it, and aborts the process before any AIM code runs
# ("OPAL ERROR: Unreachable in ext3x_client.c"). This AIM serves one process on one
# GPU and never communicates, so MPI only ever needs to be IMPORTABLE, not
# initialized. mpi4py's documented rc knobs, set here as env so every process in
# the image (server, aim-runtime, pytest) inherits them.
ENV MPI4PY_RC_INITIALIZE=false \
    MPI4PY_RC_FINALIZE=false

# System MPI for mpi4py. This is NOT because the AIM runs distributed — it serves
# one process on one GPU — but because climate_learn.data.itermodule does
# `from climate_learn.dist.distdataset import *`, and that module imports mpi4py
# at module scope and evaluates `comm=MPI.COMM_WORLD` as a default argument when
# the class body is executed. Importing the model therefore requires a working MPI.
# Distro MPI package versions are managed by Ubuntu, not this Dockerfile.
# hadolint ignore=DL3008
RUN apt-get update \
 && apt-get install -y --no-install-recommends libopenmpi-dev \
 && rm -rf /var/lib/apt/lists/*

# Layer-1 Python deps. torch/torchvision/triton == pins in requirements.txt match
# the base +rocm7.0.2 wheels (PEP 440); pip leaves the preinstalled ROCm stack
# in place.
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Canary: ensure the base image's ROCm torch survived the dependency install.
RUN python3 -c "import torch, sys; print('torch:', torch.__version__, 'hip:', torch.version.hip); sys.exit(0 if torch.version.hip is not None else 'ROCm torch not installed')"

# Vendored upstream model source (MIT; license and notice are included in the
# archive). attention.py imports xFormers only inside the unused CK arm.
# It stays outside /workspace/model/src so aim-runtime harness discovery never
# walks the model package.
COPY vendor.tar.gz /tmp/orbit2-vendor.tar.gz
RUN mkdir -p /workspace/vendor \
 && tar -xzf /tmp/orbit2-vendor.tar.gz -C /workspace/vendor \
 && rm /tmp/orbit2-vendor.tar.gz

# Application source: serving, runner, tiling, I/O. Harness lives on the named base.
COPY src/ /workspace/model/src/
COPY data/ /workspace/model/data/

# bentofile.yaml at the working-dir root. The AIM-base serve
# command is `python -m bentoml serve --working-dir /workspace/model` with no
# explicit target, so BentoML reads this file's `service:` import string.
COPY bentofile.yaml /workspace/model/bentofile.yaml

# Add /workspace/model/src and /workspace/vendor to sys.path (echo-model .pth
# pattern). Vendor stays off /workspace/model/src so harness discovery never
# walks the upstream package.
SHELL ["/bin/bash", "-o", "pipefail", "-c"]
RUN python3 -c "import sysconfig; print(sysconfig.get_path('purelib'))" \
    | xargs -I{} sh -c 'echo /workspace/model/src > {}/workspace-model.pth && echo /workspace/vendor > {}/workspace-vendor.pth'

# Build-time gate. mpi4py needs the system MPI above, and a bad resolution
# could have swapped the ROCm torch for a CUDA wheel. Fail the BUILD loudly
# rather than discovering it during GPU smoke. This imports the real model
# class, so it also proves the vendored package is complete and on the path.
# CPU-only, no weights, no network. The tiny SDPA call is the serving attention
# path (FusedAttn.DEFAULT).
RUN python3 -c "\
import torch, torchvision;\
assert '+rocm' in torch.__version__, 'base ROCm torch was clobbered: ' + torch.__version__;\
assert '+rocm' in torchvision.__version__, 'base ROCm torchvision was clobbered: ' + torchvision.__version__;\
q = torch.randn(1, 1, 2, 4);\
torch.nn.functional.scaled_dot_product_attention(q, q, q);\
from mpi4py import MPI;\
assert not MPI.Is_initialized(), 'MPI4PY_RC_INITIALIZE did not take effect';\
from climate_learn.models.hub.res_slimvit import Res_Slim_ViT;\
from climate_learn.utils.fused_attn import FusedAttn;\
assert hasattr(Res_Slim_ViT, 'data_config') and hasattr(FusedAttn, 'DEFAULT');\
import bentoml, xarray, netCDF4;\
print('layer1 import gate OK', torch.__version__, torchvision.__version__)"

# Pinned WB2 ERA5 evaluate input (not committed to git). Evaluate scores the
# served forecast on it against a reference committed with the base harness, so
# this step needs network but no GPU. SKIP_EVAL_FIXTURES=1 skips the fetch for
# builds without network; benchmark and GPU-profile evaluate then fail.
ARG SKIP_EVAL_FIXTURES=0
RUN if [ "$SKIP_EVAL_FIXTURES" = "1" ]; then \
      echo "SKIP_EVAL_FIXTURES=1 — not fetching the WB2 ERA5 evaluate input"; \
    else \
      python3 /workspace/model/src/prep_eval_fixtures.py \
        --out /workspace/model/benchmarks \
        --init-time 2020-07-01T00:00:00; \
    fi
# Attribution and licences for the ERA5 input, the weights and the vendored code.
COPY NOTICE.md /workspace/NOTICE.md

WORKDIR /workspace/model

# aim-runtime resolves AIM_ENGINE before profile selection, so the profile's
# `engine: bentoml` is not early enough.
ENV AIM_ENGINE=bentoml

# Neutral serve argv. Layer-1 hands off no serve/app command; the
# real serve ENTRYPOINT is baked at Layer-2/3 (aim-build). CMD [] clears any
# inherited default CMD so the effective serve argv is empty.
CMD []
