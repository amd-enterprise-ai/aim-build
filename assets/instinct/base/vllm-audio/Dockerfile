# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# Base image for speech and audio-input models, built FROM the vendor vLLM ROCm
# image with the repository root as the build context. build-media.sh replaces the
# vendor image's GPL media stack (Ubuntu's FFmpeg and SoX, and the torchcodec linked
# to them) with an LGPL-only FFmpeg and builds PyAV and torchcodec against it;
# requirements.txt adds the rest of vLLM's `audio` extra. The AIM runtime layer
# matches docker/Dockerfile.aim-instinct-base, without LMCache, which the vendor
# image ships.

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

# The media stack and the audio packages, before the AIM runtime so that a runtime
# change does not rebuild FFmpeg.
COPY assets/instinct/base/vllm-audio/build-media.sh /tmp/build-media.sh
RUN bash /tmp/build-media.sh && rm /tmp/build-media.sh

COPY assets/instinct/base/vllm-audio/requirements.txt /tmp/audio-requirements.txt
RUN pip3 install --no-cache-dir -r /tmp/audio-requirements.txt && rm /tmp/audio-requirements.txt

# Copy AIM Runtime source code (only runtime packages, not developer tooling)
COPY src/aim_runtime/ /workspace/aim-runtime/src/aim_runtime/
COPY src/aim_common/ /workspace/aim-runtime/src/aim_common/
COPY requirements/requirements.txt /workspace/aim-runtime/
COPY requirements/${AIM_ACCELERATOR_FAMILY}-requirements.txt /workspace/aim-runtime/
COPY src/entrypoint.py /workspace/entrypoint.py
RUN chmod +x /workspace/entrypoint.py

# Copy general profiles and engine config
COPY assets/instinct/base/vllm-audio/profiles/general /workspace/aim-runtime/profiles/general
COPY assets/instinct/base/vllm-audio/config /workspace/aim-runtime/config

# Install runtime dependencies
RUN pip3 install --no-cache-dir -r /workspace/aim-runtime/requirements.txt && \
    pip3 install --no-cache-dir -r /workspace/aim-runtime/${AIM_ACCELERATOR_FAMILY}-requirements.txt

# Fail the build if a pip install above swapped the ROCm torch for a PyPI wheel, or
# replaced the source-built av with a wheel that bundles its own FFmpeg.
RUN python3 -c "\
import importlib.util, pathlib, sys;\
import torch, av, soundfile, soxr, mistral_common, aim_runtime;\
print('torch:', torch.__version__, 'hip:', torch.version.hip, 'av:', av.__version__);\
torch.version.hip is not None or sys.exit('torch is not a ROCm build');\
bundled = pathlib.Path(importlib.util.find_spec('av').origin).parent.parent / 'av.libs';\
sys.exit('av was installed from a wheel that bundles FFmpeg: %s' % bundled if bundled.exists() else 0)"

# Accuracy-evaluation backend for `aim-runtime evaluate`, as in
# docker/Dockerfile.aim-instinct-base: its own virtualenv, so lm-eval's pins never
# touch the serving environment. Opt-in via install_evaluation_deps in config.yaml.
ARG INSTALL_EVALUATION_DEPS=false
COPY requirements/evaluation-requirements.txt /workspace/aim-runtime/
RUN if [ "$INSTALL_EVALUATION_DEPS" = "true" ]; then \
        python3 -m venv /workspace/tools/eval-venv && \
        /workspace/tools/eval-venv/bin/pip install --no-cache-dir --upgrade pip && \
        /workspace/tools/eval-venv/bin/pip install --no-cache-dir \
            -r /workspace/aim-runtime/evaluation-requirements.txt && \
        /workspace/tools/eval-venv/bin/lm_eval --help > /dev/null; \
    else \
        echo "Skipping evaluation dependencies (INSTALL_EVALUATION_DEPS=${INSTALL_EVALUATION_DEPS})"; \
    fi

# Must match IN_IMAGE_BACKEND_COMMAND in src/aim_runtime/evaluation/config.py.
ENV AIM_EVAL_BACKEND_COMMAND="/workspace/tools/eval-venv/bin/lm_eval"

# Pre-built AITER JIT attention kernels (per GPU architecture), as in
# docker/Dockerfile.aim-instinct-base. CI builds them in the vendor image this
# base is built FROM, and builds them only because this COPY is here. See
# docker/aiter-jit-prebuilt/README.md.
ARG AITER_KERNEL_CHECKSUM=""
ENV AITER_KERNEL_CHECKSUM=${AITER_KERNEL_CHECKSUM}
COPY docker/aiter-jit-prebuilt/kernels/ /workspace/aiter-jit-prebuilt/

# Create cache directories
RUN mkdir -p /workspace/model-cache

# Copy License files (placed late to preserve build cache for expensive preceding layers)
COPY LICENSE /workspace/LICENSE

ENTRYPOINT ["./entrypoint.py"]
