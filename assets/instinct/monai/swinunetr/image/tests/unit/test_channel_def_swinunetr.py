# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""CHANNEL_DEF labels served by GET /v1/models.

config.py imports torch at module level, so the literal is read by AST.
"""

import ast
import json
import pathlib
import re

_ASSET = pathlib.Path(__file__).parents[3]


def _channel_def() -> dict[int, str]:
    tree = ast.parse((_ASSET / "image" / "src" / "config.py").read_text())
    for node in tree.body:
        if isinstance(node, ast.AnnAssign) and getattr(node.target, "id", "") == "CHANNEL_DEF":
            return ast.literal_eval(node.value)
    raise AssertionError("CHANNEL_DEF not found")


def test_fourteen_channels():
    assert sorted(_channel_def()) == list(range(14))


def test_deliberate_label_deviations_from_bundle():
    cd = _channel_def()
    assert cd[9] == "inferior vena cava"
    assert cd[3] == "Left Kidney"
    assert "IVC" not in cd.values()
    assert "Left Kideny" not in cd.values()


def test_other_labels_as_in_bundle():
    cd = _channel_def()
    assert cd[0] == "background" and cd[1] == "spleen" and cd[2] == "Right Kidney"
    assert cd[10] == "Portal and Splenic Veins" and cd[13] == "Left adrenal gland"


def test_api_doc_lists_the_same_labels():
    doc = (_ASSET / "templates" / "API.md").read_text()
    m = re.search(r'"channel_def": (\{.*?\})', doc, re.S)
    assert m, "channel_def example not found in API.md"
    assert {int(k): v for k, v in json.loads(m.group(1)).items()} == _channel_def()
