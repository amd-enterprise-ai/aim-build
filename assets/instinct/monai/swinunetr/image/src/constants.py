# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Identity constants for the MONAI Swin UNETR BTCV segmentation AIM.

Free of imports and side effects so the harness can read them without
pulling in torch, logging setup, or the bundle metadata probe from config.py.

The bundle name is also hardcoded in the Dockerfile's ``monai.bundle
download`` step — the two must change together.
"""

BUNDLE_NAME = "swin_unetr_btcv_segmentation"
ENV_PREFIX = "SWINUNETR"
# Default id served by /v1/models and echoed as ``model`` by /v1/inference when
# a request omits it. The request value is not validated. Same value as the
# profile ``model_id``, the metadata canonicalName and the harness MODEL_ID.
# SWINUNETR_MODEL_ID overrides it for the service only.
MODEL_ID = "monai/swinunetr"
