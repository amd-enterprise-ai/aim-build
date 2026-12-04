# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""pyproject.toml packages every module in src/."""

import tomllib
from pathlib import Path

_ENGINE = Path(__file__).resolve().parents[1]


def test_py_modules_lists_every_src_module():
    project = tomllib.loads((_ENGINE / "pyproject.toml").read_text())
    listed = set(project["tool"]["setuptools"]["py-modules"])
    present = {path.stem for path in (_ENGINE / "src").glob("*.py") if path.stem != "__init__"}
    assert listed == present
