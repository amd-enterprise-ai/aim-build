# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# Model image: profiles and environment only, no code. Instinct only; the
# profiles path sits under model/, unlike in docker/Dockerfile.aim.

# ARGs before FROM are used in the FROM instruction
# these must be overridden via --build-arg
ARG PARENT_REGISTRY_PREFIX=dummy_parent_registry_prefix
ARG PARENT_REPOSITORY=dummy_parent_repository
ARG PARENT_TAG=dummy_parent_tag
FROM ${PARENT_REGISTRY_PREFIX}/${PARENT_REPOSITORY}:${PARENT_TAG} AS final

# Re-declare ARGs after FROM to use them in subsequent instructions
ARG PARENT_REGISTRY_PREFIX
ARG PARENT_REPOSITORY
ARG PARENT_TAG
ARG ORG
ARG MODEL
ARG ACCELERATOR_FAMILY

# Validate required build arguments
RUN test -n "${ORG}" || (echo "ERROR: ORG build arg is required and cannot be empty" && exit 1)
RUN test -n "${MODEL}" || (echo "ERROR: MODEL build arg is required and cannot be empty" && exit 1)

# AIM_ID identifies this as a model-specific AIM container
ENV AIM_BASE_IMAGE_REF=${PARENT_REGISTRY_PREFIX}/${PARENT_REPOSITORY}:${PARENT_TAG}
ENV AIM_ID=${ORG}/${MODEL}
ENV AIM_ALLOW_GENERAL_PROFILE_FALLBACK="false"

# Engine variant this image serves. Set here rather than in a profile so the
# harness process sees it too.
ENV AIFS_VARIANT="single"
ENV AIFS_HF_REPO="ecmwf/aifs-single-2.0"
ENV AIFS_CHECKPOINT="aifs-single-mse-2.0.ckpt"

RUN echo "AIM Base Image: ${AIM_BASE_IMAGE_REF}" && echo "AIM ID: ${AIM_ID}"

COPY assets/${ACCELERATOR_FAMILY}/model/${ORG}/${MODEL}/profiles /workspace/aim-runtime/profiles/${ORG}/${MODEL}/

ENTRYPOINT ["./entrypoint.py"]
