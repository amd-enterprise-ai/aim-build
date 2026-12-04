# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# Engine image for GP-MoLFormer: transformers, RDKit and the BentoML serving code
# on the ROCm PyTorch image. The base image at assets/instinct/base/gp-molformer/
# adds the AIM runtime and the harness; the model image adds profiles and config.
# Weights are not in the image; they are downloaded from Hugging Face at startup
# into AIM_CACHE_PATH.

ARG BASE_IMAGE=docker.io/rocm/pytorch:rocm7.2_ubuntu24.04_py3.12_pytorch_release_2.9.1
FROM ${BASE_IMAGE}

ENV PYTHONUNBUFFERED=1

COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Fail the build if the pip install above swapped any part of the ROCm torch
# stack for a PyPI CUDA wheel, or the serving stack does not import. The +rocm
# local build tag is checkable without a GPU.
RUN python -c "\
import importlib.metadata as md;\
stack = {'torch', 'torchvision', 'torchaudio', 'triton', 'pytorch-triton', 'pytorch-triton-rocm'};\
found = {(d.metadata['Name'] or '').lower(): d.version for d in md.distributions() if (d.metadata['Name'] or '').lower() in stack};\
bad = {k: v for k, v in found.items() if 'rocm' not in v};\
assert not bad, 'ROCm stack clobbered by a non-ROCm wheel: %r (full: %r)' % (bad, found);\
assert 'torch' in found, 'torch missing: %r' % (found,);\
import torch, transformers, transformers.onnx, tokenizers, rdkit, bentoml;\
assert transformers.__version__ == '4.39.3', transformers.__version__;\
print('deps gate OK:', found, 'transformers', transformers.__version__, 'rdkit', rdkit.__version__, 'bentoml', bentoml.__version__)"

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
