# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# Base image for GP-MoLFormer: the AIM runtime and the GP-MoLFormer harness on
# top of the engine image at assets/instinct/engine/gp-molformer/, which holds
# the serving code.

# ARGs before FROM are used in the FROM instruction
# these must be overridden via --build-arg
ARG PARENT_REGISTRY_PREFIX=dummy_parent_registry_prefix
ARG PARENT_REPOSITORY=dummy_parent_repository
ARG PARENT_TAG=dummy_parent_tag

FROM ${PARENT_REGISTRY_PREFIX}/${PARENT_REPOSITORY}:${PARENT_TAG}

# Re-declare ARGs after FROM to use them in subsequent instructions
ARG PARENT_REGISTRY_PREFIX
ARG PARENT_REPOSITORY
ARG PARENT_TAG

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONPATH="/workspace/aim-runtime/src${PYTHONPATH:+:${PYTHONPATH}}"
ENV AIM_CACHE_PATH="/workspace/model-cache"
ENV HF_HOME="${AIM_CACHE_PATH}"
ENV HF_DATASETS_CACHE="${AIM_CACHE_PATH}"
ENV HF_HUB_DISABLE_TELEMETRY="1"
ENV AIM_UPSTREAM_IMAGE_REF=${PARENT_REGISTRY_PREFIX}/${PARENT_REPOSITORY}:${PARENT_TAG}
ENV AIM_ALLOW_GENERAL_PROFILE_FALLBACK="true"
ENV AIM_ACCELERATOR_FAMILY="instinct"
ENV AIM_ACCELERATOR_TYPE="gpu"
ENV AIM_CONFIG_PATH="/workspace/aim-runtime/config"

# AIMRuntime.__init__ resolves AIM_ENGINE against engines.yaml before profile
# selection, so it has to be set here rather than read from the profile.
ENV AIM_ENGINE=bentoml

RUN echo "AIM Upstream Image: ${AIM_UPSTREAM_IMAGE_REF}"

WORKDIR /workspace

# Copy AIM Runtime source code (only runtime packages, not developer tooling)
COPY src/aim_runtime/ /workspace/aim-runtime/src/aim_runtime/
COPY src/aim_common/ /workspace/aim-runtime/src/aim_common/
COPY requirements/requirements.txt /workspace/aim-runtime/
COPY requirements/${AIM_ACCELERATOR_FAMILY}-requirements.txt /workspace/aim-runtime/
COPY src/entrypoint.py /workspace/entrypoint.py
RUN chmod +x /workspace/entrypoint.py

COPY assets/instinct/base/gp-molformer/config /workspace/aim-runtime/config

# The runtime pins huggingface-hub 1.x, which transformers 4.39.3 (held there by
# the model's remote code) refuses at import. The runtime uses only HfApi and
# snapshot_download, which 0.36 has, so the engine's pin is put back afterwards.
RUN pip install --no-cache-dir -r /workspace/aim-runtime/requirements.txt && \
    pip install --no-cache-dir -r /workspace/aim-runtime/${AIM_ACCELERATOR_FAMILY}-requirements.txt && \
    pip install --no-cache-dir huggingface-hub==0.36.2

# Fail the build if the runtime install replaced the engine's ROCm torch or
# broke the serving stack's imports.
RUN python -c "\
import importlib.metadata as md;\
found = {(d.metadata['Name'] or '').lower(): d.version for d in md.distributions() if (d.metadata['Name'] or '').lower() in ('torch', 'triton', 'pytorch-triton-rocm')};\
bad = {k: v for k, v in found.items() if 'rocm' not in v};\
assert 'torch' in found and not bad, 'ROCm torch replaced: %r' % (found,);\
import transformers, transformers.onnx, huggingface_hub, rdkit, bentoml, aim_runtime.harness;\
from huggingface_hub import HfApi, snapshot_download;\
print('runtime gate OK:', found, 'transformers', transformers.__version__, 'huggingface-hub', huggingface_hub.__version__)"

COPY assets/instinct/base/gp-molformer/NOTICE.md /workspace/NOTICE.md

# The harness. Discovery imports /workspace/model/src/harness.py, which imports
# the engine's config and scoring modules from the same directory.
COPY assets/instinct/base/gp-molformer/src/ /workspace/model/src/

RUN mkdir -p /workspace/model-cache

# Copy License files (placed late to preserve build cache for expensive preceding layers)
COPY LICENSE /workspace/LICENSE

ENTRYPOINT ["./entrypoint.py"]
