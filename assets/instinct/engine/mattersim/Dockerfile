# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# Engine image for MatterSim: MatterSim, ASE, pymatgen and the BentoML serving
# code on the ROCm PyTorch image. The base image at assets/instinct/base/mattersim/
# adds the AIM runtime and the harness; the model image adds profiles and config.
# Checkpoints are not in the image; they are downloaded from GitHub at startup
# into AIM_CACHE_PATH.

ARG BASE_IMAGE=docker.io/rocm/pytorch:rocm7.2_ubuntu24.04_py3.12_pytorch_release_2.9.1
FROM ${BASE_IMAGE}

ENV PYTHONUNBUFFERED=1

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# MatterSim at a pinned commit, without its dependency list: requirements.txt
# carries the packages its inference path imports. The build compiles one small
# Cython extension (three-body indices) for the CPU.
ARG MATTERSIM_COMMIT=e59b088ee621cafe0df1b399a27299f3e9092ede
RUN pip install --no-cache-dir --no-deps "mattersim @ git+https://github.com/microsoft/mattersim.git@${MATTERSIM_COMMIT}"

# Fail the build if a pip install above swapped any part of the ROCm torch stack
# for a PyPI CUDA wheel, or the serving stack does not import. The +rocm local
# build tag is checkable without a GPU.
RUN python -c "\
import importlib.metadata as md, sys;\
stack = {'torch', 'torchvision', 'torchaudio', 'triton', 'pytorch-triton', 'pytorch-triton-rocm'};\
found = {(d.metadata['Name'] or '').lower(): d.version for d in md.distributions() if (d.metadata['Name'] or '').lower() in stack};\
bad = {k: v for k, v in found.items() if 'rocm' not in v};\
'torch' in found or sys.exit('torch missing: %r' % (found,));\
not bad or sys.exit('ROCm stack clobbered by a non-ROCm wheel: %r (full: %r)' % (bad, found));\
import torch, bentoml, pymatgen.core, ase;\
from mattersim.forcefield.potential import Potential;\
from mattersim.datasets.utils.build import build_dataloader;\
from mattersim.applications.batch_relax import BatchRelaxer;\
from mattersim.datasets.utils.threebody_indices import compute_threebody;\
torch.version.hip or sys.exit('torch is not a ROCm build');\
print('deps gate OK:', found, 'hip', torch.version.hip, 'mattersim', md.version('mattersim'), 'ase', ase.__version__, 'bentoml', bentoml.__version__)"

COPY NOTICE.md /workspace/NOTICE.md

# Serving code. The base image's src/ lands in the same directory, so the
# harness imports config and structures from here.
COPY src/ /workspace/model/src/

# bentofile.yaml at the working-dir root: the serve command passes no explicit
# target, so BentoML reads its `service:` import string to find the service class.
COPY bentofile.yaml /workspace/model/bentofile.yaml

WORKDIR /workspace/model
ENV PYTHONPATH=/workspace/model/src

# Clear the upstream image's interactive CMD; the serve ENTRYPOINT comes from
# the base.
CMD []
