# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# Base image for the GenCast models: the AIM runtime, the GenCast harness and the
# ERA5 example the harness validates with, on top of the engine image at
# assets/instinct/engine/gencast/, which holds the serving code.

# ARGs before FROM are used in the FROM instruction
# these must be overridden via --build-arg
ARG PARENT_REGISTRY_PREFIX=dummy_parent_registry_prefix
ARG PARENT_REPOSITORY=dummy_parent_repository
ARG PARENT_TAG=dummy_parent_tag

# Downloads the ERA5 example for validate, benchmark and evaluate; only the file
# is kept.
FROM ${PARENT_REGISTRY_PREFIX}/${PARENT_REPOSITORY}:${PARENT_TAG} AS inputs
COPY assets/instinct/base/gencast/inputs/ /opt/gencast/fetch/
RUN python /opt/gencast/fetch/fetch_example_data.py /opt/gencast/inputs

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

COPY assets/instinct/base/gencast/config /workspace/aim-runtime/config

# The rocm/jax image ships a Debian-packaged pip with no RECORD file, so any pip
# step that tries to uninstall it (CI's `pip install --upgrade pip` before the
# unit tests, or a --force-reinstall) fails. --ignore-installed skips the
# uninstall and lays down a self-managed pip that later upgrades can replace.
RUN python -m pip install --no-cache-dir --ignore-installed pip==26.3

RUN pip install --no-cache-dir -r /workspace/aim-runtime/requirements.txt && \
    pip install --no-cache-dir -r /workspace/aim-runtime/${AIM_ACCELERATOR_FAMILY}-requirements.txt

# Fail the build if the runtime install replaced the engine's JAX ROCm stack or
# broke the serving stack's imports.
RUN python -c "\
import sys, importlib.metadata as md;\
names = {(d.metadata['Name'] or '').lower(): d.version for d in md.distributions()};\
plugin = {k: v for k, v in names.items() if k.startswith('jax-rocm') or k.startswith('jax_rocm')};\
print('jax:', names.get('jax'), 'jaxlib:', names.get('jaxlib'), 'plugin:', plugin, 'huggingface-hub:', names.get('huggingface-hub'));\
import haiku, xarray, bentoml, aim_runtime.harness;\
from weathernext.weathernext1_gen import gencast;\
sys.exit(0 if plugin and all('rocm' in v for v in plugin.values()) and 'rocm' in names.get('jaxlib', '') else 'the JAX ROCm stack was replaced: %r' % plugin)"

# One ERA5 example: fields at 2019-03-29T00 and T12 and four 12-hourly analyses
# after them, the initial condition and truth the harness uses. A caller mounts
# its own inputs over AIM_INPUT_PATH or sends them inline. ERA5 is under
# CC-BY-4.0; its attribution is in /workspace/NOTICE.md.
COPY --from=inputs /opt/gencast/inputs/ /workspace/inputs/
COPY assets/instinct/base/gencast/NOTICE.md /workspace/NOTICE.md
ENV AIM_INPUT_PATH=/workspace/inputs

# The harness. Discovery imports /workspace/model/src/harness.py, which imports
# the engine's config, data_utils, model_runner and scoring modules from the same
# directory.
COPY assets/instinct/base/gencast/src/ /workspace/model/src/

RUN mkdir -p /workspace/model-cache

# Copy License files (placed late to preserve build cache for expensive preceding layers)
COPY LICENSE /workspace/LICENSE

ENTRYPOINT ["./entrypoint.py"]
