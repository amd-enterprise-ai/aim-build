# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# Engine leaf (Layer 1) for StormCast: deps + serving code. No aim-runtime,
# no harness, no serve ENTRYPOINT, no AIM_ID — those are Layer 2/3.
ARG BASE_IMAGE=docker.io/rocm/pytorch:rocm7.0.2_ubuntu24.04_py3.12_pytorch_release_2.8.0
FROM ${BASE_IMAGE}

# Ubuntu 24.04 (noble) base is PEP-668 externally-managed; Layer-1 pip needs
# this to install into the base environment.
ENV PIP_BREAK_SYSTEM_PACKAGES=1

# Weightless image: no phone-home on the runtime HF weights download.
# The download, when there is no mounted snapshot, lands in AIM_CACHE_PATH.
ENV HF_HUB_DISABLE_TELEMETRY=1
ENV AIM_CACHE_PATH=/workspace/model-cache
ENV HF_HOME=/workspace/model-cache
ENV HF_DATASETS_CACHE=/workspace/model-cache
ENV EARTH2STUDIO_CACHE=/workspace/model-cache
ENV EARTH2STUDIO_MODEL_CACHE=/workspace/model-cache

# Layer-1 Python deps — fully pinned in requirements.txt (incl. base-stack torch pins).
COPY requirements.txt /tmp/requirements.txt
RUN pip install --no-cache-dir -r /tmp/requirements.txt

# Canary: ensure the base image's ROCm torch survived the dependency install.
RUN python3 -c "import torch, sys; print('torch:', torch.__version__, 'hip:', torch.version.hip); sys.exit(0 if torch.version.hip is not None else 'ROCm torch not installed')"

# Application source.
COPY src/ /workspace/model/src/

# bentofile.yaml at the working-dir root. The AIM-base serve command is
# `python -m bentoml serve --working-dir /workspace/model` with no explicit
# target, so BentoML reads this file's `service:` import string.
COPY bentofile.yaml /workspace/model/bentofile.yaml

# Add /workspace/model/src to sys.path so BentoML and the harness can import
# sibling modules (same pattern as echo-model).
RUN python3 -c "import sysconfig; print(sysconfig.get_path('purelib'))" \
    | xargs -I{} sh -c 'echo /workspace/model/src > {}/workspace-model.pth'

# Pinned NOAA HRRR+GFS eval/benchmark fixtures (not committed to git).
# SKIP_EVAL_FIXTURES=1 skips the fetch for local engine builds without network.
# earth2studio keeps raw HRRR and GFS downloads under EARTH2STUDIO_CACHE, so the
# fetch uses a temporary cache that is removed in this layer.
ARG SKIP_EVAL_FIXTURES=0
RUN if [ "$SKIP_EVAL_FIXTURES" = "1" ]; then \
      echo "SKIP_EVAL_FIXTURES=1 — not fetching NOAA eval fixtures"; \
    else \
      fixture_cache=$(mktemp -d) \
      && EARTH2STUDIO_CACHE="$fixture_cache" python3 /workspace/model/src/prep_eval_fixtures.py \
        --out /workspace/model/benchmarks \
        --init-time 2026-09-20T12:00:00 \
      && rm -rf "$fixture_cache"; \
    fi
# Attribution and licences for the NOAA fixtures and the model weights.
COPY NOTICE.md /workspace/NOTICE.md

WORKDIR /workspace/model

# aim-runtime resolves AIM_ENGINE before profile selection, so the profile's
# `engine: bentoml` is not early enough.
ENV AIM_ENGINE=bentoml

# Neutral serve argv. Layer-1 hands off no serve/app command; the real serve
# ENTRYPOINT is baked at Layer-2/3. CMD [] clears any inherited default CMD.
CMD []
