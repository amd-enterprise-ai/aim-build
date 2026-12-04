# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# Base image for ORBIT-2: the AIM runtime and the ORBIT-2 harness on top of the
# engine image at assets/instinct/engine/orbit2/, which already holds the
# serving code, the vendored model package and the evaluate input. Built from
# the repository root.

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
ENV HF_HOME="/workspace/model-cache"
ENV HF_DATASETS_CACHE="/workspace/model-cache"
ENV HF_HUB_DISABLE_TELEMETRY="1"
ENV AIM_UPSTREAM_IMAGE_REF=${PARENT_REGISTRY_PREFIX}/${PARENT_REPOSITORY}:${PARENT_TAG}
ENV AIM_ALLOW_GENERAL_PROFILE_FALLBACK="true"
ENV AIM_ACCELERATOR_FAMILY="instinct"
ENV AIM_ACCELERATOR_TYPE="gpu"
ENV AIM_CONFIG_PATH="/workspace/aim-runtime/config"

RUN echo "AIM Upstream Image: ${AIM_UPSTREAM_IMAGE_REF}"

WORKDIR /workspace

# Copy AIM Runtime source code (only runtime packages, not developer tooling)
COPY src/aim_runtime/ /workspace/aim-runtime/src/aim_runtime/
COPY src/aim_common/ /workspace/aim-runtime/src/aim_common/
COPY requirements/requirements.txt /workspace/aim-runtime/
COPY requirements/${AIM_ACCELERATOR_FAMILY}-requirements.txt /workspace/aim-runtime/
COPY src/entrypoint.py /workspace/entrypoint.py
RUN chmod +x /workspace/entrypoint.py

COPY assets/instinct/base/orbit2/profiles/general /workspace/aim-runtime/profiles/general
COPY assets/instinct/base/orbit2/config /workspace/aim-runtime/config

RUN pip3 install --no-cache-dir -r /workspace/aim-runtime/requirements.txt && \
    pip3 install --no-cache-dir -r /workspace/aim-runtime/${AIM_ACCELERATOR_FAMILY}-requirements.txt

# The harness. Discovery imports /workspace/model/src/harness.py, which imports
# the engine's serving modules from the same directory.
COPY assets/instinct/base/orbit2/src/ /workspace/model/src/

# The runtime install above re-pins packages the engine also pins. Fail the
# build if that broke an engine requirement, replaced the ROCm torch, or left
# the serving stack or the harness unimportable.
RUN pip3 check && python3 -c "\
import sys, torch;\
print('torch:', torch.__version__, 'hip:', torch.version.hip);\
import bentoml, climate_learn, aim_runtime.harness, harness;\
sys.exit(0 if torch.version.hip is not None else 'ROCm torch was replaced')"

RUN mkdir -p /workspace/model-cache

# Copy License files (placed late to preserve build cache for expensive preceding layers)
COPY LICENSE /workspace/LICENSE

ENTRYPOINT ["./entrypoint.py"]
