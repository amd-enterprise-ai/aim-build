# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Give this suite its own copies of the base's src/ modules.

The repo-level pytest run collects every engine, base and image suite in one
session, and other suites ship modules with the same names (harness.py,
config.py, metrics.py). The
tests and the modules' sibling imports use the plain names, as they do inside
the image, so those names resolve to this suite's modules only while it
collects or runs a test. In between, the modules are kept as
``orbit2_base_<name>``.
"""

import sys
from contextlib import contextmanager
from pathlib import Path

import pytest

_TESTS = Path(__file__).resolve().parent
_SRC = _TESTS.parent / "src"
_PATHS = [str(_SRC)]
_PREFIX = "orbit2_base_"
# The engine's modules, which the harness imports inside the image. Here they
# are absent unless a test provides one.
_ENGINE_MODULES = ("config", "metrics", "model_runner")
_NAMES = tuple(sorted(path.stem for path in _SRC.glob("*.py") if path.stem != "__init__")) + _ENGINE_MODULES


@contextmanager
def _own_modules():
    outside = {name: sys.modules.pop(name, None) for name in _NAMES}
    for name in _NAMES:
        if _PREFIX + name in sys.modules:
            sys.modules[name] = sys.modules[_PREFIX + name]
        elif name in _ENGINE_MODULES:
            sys.modules[name] = None
    sys.path[:0] = _PATHS
    try:
        yield
    finally:
        for path in _PATHS:
            sys.path.remove(path)
        for name in _NAMES:
            mine = sys.modules.pop(name, None)
            if mine is None:
                sys.modules.pop(_PREFIX + name, None)
            else:
                sys.modules[_PREFIX + name] = mine
            if outside[name] is not None:
                sys.modules[name] = outside[name]


def _ours(path):
    return Path(path).resolve().is_relative_to(_TESTS)


@pytest.hookimpl(wrapper=True)
def pytest_make_collect_report(collector):
    if not _ours(collector.path):
        return (yield)
    with _own_modules():
        return (yield)


@pytest.hookimpl(wrapper=True)
def pytest_runtest_protocol(item, nextitem):
    if not _ours(item.path):
        return (yield)
    with _own_modules():
        return (yield)
