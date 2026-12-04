# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# Engine image for the GenCast weather models: weathernext and its JAX
# dependencies on the ROCm JAX image, and the BentoML serving code. The base
# image at assets/instinct/base/gencast/ adds the AIM runtime, the harness and the
# data it validates with; the model image adds profiles and config. Checkpoints
# are not in the image; they are read from AIM_CACHE_PATH or downloaded at
# startup. Initial conditions come from the caller.

ARG BASE_IMAGE=docker.io/rocm/jax:rocm7.2.4-jax0.8.2-py3.12

FROM ${BASE_IMAGE}

# weathernext and gdm-xarray-jax by commit (tags v0.3.0 and v0.1.1).
ARG WEATHERNEXT_COMMIT=89c4b2a77a1c57b328b909c575550fd2e5aadc9c
ARG XARRAY_JAX_COMMIT=0291d0c8e91ca04b00f5f01ea29a53c0e575eeee

ENV PYTHONUNBUFFERED=1
ENV PIP_BREAK_SYSTEM_PACKAGES=1

# libdw is needed by the jax ROCm plugin; without it JAX falls back to the CPU.
RUN apt-get update && \
    apt-get install -y --no-install-recommends libdw1t64 && \
    rm -rf /var/lib/apt/lists/*

# Hold jax, jaxlib and the ROCm plugin at the base image's versions, so no
# dependency can swap them for PyPI's CPU or CUDA builds. weathernext is installed
# without its dependencies, which requirements.txt lists; pip check may report
# only the colabtools requirement left out on purpose.
COPY requirements.txt /tmp/requirements.txt
RUN pip list --format=freeze | grep -iE '^(jax|jaxlib|jax[-_]rocm[^=]*)==' > /tmp/jax-constraints.txt && \
    cat /tmp/jax-constraints.txt && \
    pip install --no-cache-dir -c /tmp/jax-constraints.txt -r /tmp/requirements.txt && \
    pip install --no-cache-dir --no-deps \
        "https://github.com/google-deepmind/xarray_jax/archive/${XARRAY_JAX_COMMIT}.tar.gz" \
        "https://github.com/google-deepmind/weathernext/archive/${WEATHERNEXT_COMMIT}.tar.gz" && \
    { pip check > /tmp/pip-check.txt 2>&1 || true; } && cat /tmp/pip-check.txt && \
    ! grep -v -e 'requires colabtools, which is not installed' -e 'No broken requirements found' /tmp/pip-check.txt | grep -q .

# Fail the build if the JAX ROCm stack was replaced, or the GenCast stack does
# not import, including the TPU splash-attention module weathernext imports
# unconditionally. Runs without a GPU.
RUN python -c "\
import sys, importlib.metadata as md;\
names = {(d.metadata['Name'] or '').lower(): d.version for d in md.distributions()};\
plugin = {k: v for k, v in names.items() if k.startswith('jax-rocm') or k.startswith('jax_rocm')};\
print('jax', names.get('jax'), 'jaxlib', names.get('jaxlib'), 'plugin', plugin);\
from jax.experimental.pallas.ops.tpu import splash_attention;\
import haiku, xarray, xarray_jax, dinosaur, bentoml;\
from weathernext.weathernext1_gen import gencast;\
from weathernext.utils import checkpoint, data_utils, nan_cleaning, normalization, rollout;\
print('deps gate OK: xarray', xarray.__version__, 'haiku', haiku.__version__, 'bentoml', bentoml.__version__);\
sys.exit(0 if plugin and all('rocm' in v for v in plugin.values()) else 'jax ROCm plugin missing or replaced: %r' % plugin)"

COPY NOTICE.md /workspace/NOTICE.md

# Serving code. The base image's src/ lands in the same directory, so the
# harness imports config, data_utils, model_runner and scoring from here.
COPY src/ /workspace/model/src/

# bentofile.yaml at the working-dir root: the serve command passes no explicit
# target, so BentoML reads its `service:` import string to find the service class.
COPY bentofile.yaml /workspace/model/bentofile.yaml

WORKDIR /workspace/model
ENV PYTHONPATH=/workspace/model/src

# XLA command buffers crash the first execution of a compiled program on ROCm
# (openxla/xla#46952); AMD_COMGR_NAMESPACE=1 avoids a long hang in device
# discovery on gfx950. Do not add --xla_gpu_deterministic_ops: GenCast's graph
# layers use scatter-add, which that flag makes wrong on gfx950.
ENV XLA_FLAGS=--xla_gpu_enable_command_buffer=
ENV AMD_COMGR_NAMESPACE=1
ENV LLVM_PATH=/opt/rocm/llvm
ENV XLA_PYTHON_CLIENT_PREALLOCATE=false

# Clear the upstream image's interactive CMD; the serve ENTRYPOINT comes from
# the base.
CMD []
