# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""The canonical model id agrees with every other identifier.

That the service serves ``constants.MODEL_ID`` from /v1/models and as the
/v1/inference default is checked in test_service_endpoints_swinunetr.py.
"""

import importlib.util
import pathlib
import re

from aim_common import yaml_io

_ASSET = pathlib.Path(__file__).parents[3]
_SRC = _ASSET / "image" / "src"
EXPECTED = "monai/swinunetr"


def _constants():
    spec = importlib.util.spec_from_file_location("swinunetr_constants", _SRC / "constants.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_constant_is_the_canonical_id():
    assert _constants().MODEL_ID == EXPECTED


def test_harness_profile_and_metadata_agree():
    harness = (_SRC / "harness.py").read_text()
    assert re.search(r'MODEL_ID: ClassVar\[str\] = "' + re.escape(EXPECTED) + '"', harness)
    for prof in (_ASSET / "profiles").glob("*.yaml"):
        assert yaml_io.safe_load(prof.read_text())["model_id"] == EXPECTED
    meta = yaml_io.safe_load((_ASSET / "metadata.yaml").read_text())
    assert meta["com"]["amd"]["aim"]["model"]["canonicalName"] == EXPECTED


def test_api_doc_examples_use_the_same_id():
    doc = (_ASSET / "templates" / "API.md").read_text()
    assert '"id": "monai/swinunetr"' in doc and '"model": "monai/swinunetr"' in doc
    assert '"id": "MONAI/swin_unetr_btcv_segmentation"' not in doc
