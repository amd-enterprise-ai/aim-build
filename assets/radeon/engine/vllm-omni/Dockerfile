# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# Engine image for the vLLM-Omni diffusion models on Radeon: vllm-omni 0.32.0 and
# its source at /app/vllm-omni on the ROCm vLLM 0.32.0 image. The base image at
# assets/radeon/base/vllm-omni/ adds the AIM runtime and the harness; the model
# images add profiles.

ARG BASE_IMAGE=docker.io/rocm/vllm:rocm10.2.0_ubuntu24.04_py3.14-pytorch_2.14.0_vllm-0.32.0

FROM ${BASE_IMAGE}

USER root

ENV PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

RUN apt-get update && \
    apt-get install -y --no-install-recommends ffmpeg && \
    apt-get install -y --no-install-recommends libgl1 && \
    apt-get clean && \
    rm -rf /var/lib/apt/lists/*

# Install vLLM-Omni 0.32.0 runtime dependencies manually.
#
# Do not use --upgrade here. Packages already supplied by the ROCm image,
# including Torch, Triton, Setuptools, and vLLM, must remain unchanged.
#
# av==16.1.0 and scipy==1.17.0 are selected because they provide normal-GIL
# CPython 3.14 manylinux x86_64 wheels.
RUN python3 -m pip install \
        --upgrade-strategy only-if-needed \
        "transformers>=5.16.1,<5.20.0" \
        "av==16.1.0" \
        "typing_extensions>=4.13" \
        "omegaconf>=2.3.0" \
        "diffusers==0.40.0" \
        "kernels==0.16.1" \
        "safetensors>=0.8.0" \
        "accelerate==1.12.0" \
        "soundfile>=0.13.1" \
        "soxr>=0.5.0.post1" \
        "cache-dit==1.5.0" \
        "tqdm>=4.66.0" \
        "torchsde>=0.2.6" \
        "openai-whisper==20250625" \
        "imageio[ffmpeg]>=2.37.2" \
        "x-transformers>=2.12.2" \
        "einops>=0.8.1" \
        "prettytable>=3.8.0" \
        "aenum==3.1.16" \
        "pyzmq>=25.0.0" \
        "janus>=1.0.0" \
        "msgpack>=1.0.0" \
        "msgspec" \
        "psutil>=5.9.0" \
        "pydantic>=2.12.0" \
        "pydantic-settings>=2.0.0" \
        "gguf>=0.10.0" \
        "scipy==1.17.0" \
        "s3tokenizer==0.3.0"

# The wheel is pure Python. Ignore its unsupported Python 3.14 declaration,
# and preserve the image's existing ROCm Torch and vLLM installations.
RUN python3 -m pip install \
    --ignore-requires-python \
    --no-deps \
    "vllm-omni==0.32.0"

# Download source for benchmarking and pin it to commit of v0.32.0
ARG VLLM_OMNI_REPO=https://github.com/vllm-project/vllm-omni.git
ARG VLLM_OMNI_SHA=5917730a4b02aedb44d374173cdc1b10484ccd52

# Clone vLLM-Omni at the pinned commit.
# `git clone --branch` only accepts ref names, so fetch the commit into an
# empty repository. `--depth 1` keeps this to a single-commit download.
RUN git init -q /app/vllm-omni \
 && cd /app/vllm-omni \
 && git fetch -q --depth 1 ${VLLM_OMNI_REPO} ${VLLM_OMNI_SHA} \
 && git checkout -q --detach FETCH_HEAD \
 && test "$(git rev-parse HEAD)" = "${VLLM_OMNI_SHA}"

ENTRYPOINT ["vllm","serve","--omni"]
