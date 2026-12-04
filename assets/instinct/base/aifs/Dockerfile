# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# Base image for the ECMWF AIFS models: the AIM runtime and the AIFS harness on
# top of the engine image at assets/instinct/engine/aifs/. The engine already
# holds the serving code and the ten days of input data.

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

COPY assets/instinct/base/aifs/config /workspace/aim-runtime/config

RUN pip install --no-cache-dir -r /workspace/aim-runtime/requirements.txt && \
    pip install --no-cache-dir -r /workspace/aim-runtime/${AIM_ACCELERATOR_FAMILY}-requirements.txt

# Fail the build if the runtime install replaced the engine's ROCm torch or its
# numpy pin, or broke the serving stack's imports.
RUN python -c "\
import sys, importlib.metadata as md, numpy, torch;\
print('torch:', torch.__version__, 'hip:', torch.version.hip, 'numpy:', numpy.__version__, 'huggingface-hub:', md.version('huggingface-hub'));\
import anemoi.inference, bentoml, earthkit.regrid, aim_runtime.harness;\
sys.exit(0 if torch.version.hip is not None and numpy.__version__ == '1.26.4' else 'ROCm torch or the numpy 1.26.4 pin was replaced')"

# The harness. Discovery imports /workspace/model/src/harness.py, which imports
# the engine's config, data_utils and scoring modules from the same directory.
COPY assets/instinct/base/aifs/src/ /workspace/model/src/

RUN mkdir -p /workspace/model-cache

# Copy License files (placed late to preserve build cache for expensive preceding layers)
COPY LICENSE /workspace/LICENSE

ENTRYPOINT ["./entrypoint.py"]
