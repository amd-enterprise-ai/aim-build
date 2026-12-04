# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# Engine image for MatterGen: MatterGen, pymatgen and the BentoML serving code on
# the ROCm PyTorch image. The base image at assets/instinct/base/mattergen/ adds
# the AIM runtime and the harness; the model image adds profiles and config.
# Checkpoints are not in the image; they are downloaded from Hugging Face on
# first use into AIM_CACHE_PATH.

ARG BASE_IMAGE=docker.io/rocm/pytorch:rocm7.2_ubuntu24.04_py3.12_pytorch_release_2.9.1
FROM ${BASE_IMAGE}

ENV PYTHONUNBUFFERED=1

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# MatterGen at a pinned commit, without its dependency list (requirements.txt
# carries what its sampling path imports), and with two patches:
#   numpy2.patch             np.math and np.row_stack, removed in NumPy 2;
#   pure-torch-scatter.patch the torch_scatter and torch_sparse operations it
#                            uses, rewritten in plain PyTorch, so no compiled
#                            extension is needed on any GPU.
ARG MATTERGEN_COMMIT=92423660a8bd70e83679086e88f88596d484dc16
COPY patches/ /tmp/mattergen-patches/
RUN git clone --quiet https://github.com/microsoft/mattergen.git /tmp/mattergen \
    && git -C /tmp/mattergen checkout --quiet ${MATTERGEN_COMMIT} \
    && git -C /tmp/mattergen apply /tmp/mattergen-patches/numpy2.patch /tmp/mattergen-patches/pure-torch-scatter.patch \
    && pip install --no-cache-dir --no-deps /tmp/mattergen \
    && rm -rf /tmp/mattergen /tmp/mattergen-patches

# Fail the build if a pip install above swapped any part of the ROCm torch stack
# for a PyPI CUDA wheel, or the sampling stack does not import. The +rocm local
# build tag is checkable without a GPU.
RUN python -c "\
import importlib.metadata as md, importlib.util, sys;\
stack = {'torch', 'torchvision', 'torchaudio', 'triton', 'pytorch-triton', 'pytorch-triton-rocm'};\
found = {(d.metadata['Name'] or '').lower(): d.version for d in md.distributions() if (d.metadata['Name'] or '').lower() in stack};\
bad = {k: v for k, v in found.items() if 'rocm' not in v};\
'torch' in found or sys.exit('torch missing: %r' % (found,));\
not bad or sys.exit('ROCm stack clobbered by a non-ROCm wheel: %r (full: %r)' % (bad, found));\
import torch, bentoml, pymatgen.core, pytorch_lightning;\
from mattergen.generator import CrystalGenerator, draw_samples_from_sampler;\
from mattergen.common.utils.scatter_ops import scatter, triplet_rows;\
not importlib.util.find_spec('torch_scatter') and not importlib.util.find_spec('torch_sparse') or sys.exit('torch_scatter or torch_sparse got installed');\
torch.version.hip or sys.exit('torch is not a ROCm build');\
print('deps gate OK:', found, 'hip', torch.version.hip, 'mattergen', md.version('mattergen'), 'numpy', md.version('numpy'), 'bentoml', bentoml.__version__)"

COPY NOTICE.md /workspace/NOTICE.md

# Serving code. The base image's src/ lands in the same directory, so the
# harness imports config and scoring from here.
COPY src/ /workspace/model/src/

# bentofile.yaml at the working-dir root: the serve command passes no explicit
# target, so BentoML reads its `service:` import string to find the service class.
COPY bentofile.yaml /workspace/model/bentofile.yaml

WORKDIR /workspace/model
ENV PYTHONPATH=/workspace/model/src

# Clear the upstream image's interactive CMD; the serve ENTRYPOINT comes from
# the base.
CMD []
