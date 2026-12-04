# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""load_checkpoint must pass ``weights_only`` to ``torch.load`` explicitly.

pipeline.py needs torch, monai and huggingface_hub at import, so the function
is extracted by AST and executed against a fake ``torch``.
"""

import ast
import pathlib

import pytest

_PIPELINE = pathlib.Path(__file__).parents[2] / "src" / "pipeline.py"


def _load_checkpoint_with_fake_torch(checkpoint):
    tree = ast.parse(_PIPELINE.read_text())
    fn = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "load_checkpoint")
    fn.returns = None
    for a in fn.args.args:
        a.annotation = None  # torch types are not available in the fake namespace
    calls = []

    class _Torch:
        @staticmethod
        def load(path, **kwargs):
            calls.append((path, kwargs))
            return checkpoint

    ns = {"torch": _Torch}
    module = ast.fix_missing_locations(ast.Module(body=[fn], type_ignores=[]))
    exec(compile(module, str(_PIPELINE), "exec"), ns)
    return ns["load_checkpoint"], calls


class _Net:
    def __init__(self):
        self.loaded = None

    def load_state_dict(self, sd):
        self.loaded = sd


def test_torch_load_gets_explicit_weights_only():
    load_checkpoint, calls = _load_checkpoint_with_fake_torch({"state_dict": {"w": 1}})
    net = _Net()
    load_checkpoint(net, pathlib.Path("/x/model.pt"), "cpu")
    assert net.loaded == {"w": 1}
    assert len(calls) == 1
    path, kwargs = calls[0]
    assert path == "/x/model.pt"
    assert kwargs.get("map_location") == "cpu"
    assert kwargs.get("weights_only") is True


def test_pipeline_has_no_implicit_torch_load():
    tree = ast.parse(_PIPELINE.read_text())
    loads = [
        n
        for n in ast.walk(tree)
        if isinstance(n, ast.Call)
        and isinstance(n.func, ast.Attribute)
        and n.func.attr == "load"
        and isinstance(n.func.value, ast.Name)
        and n.func.value.id == "torch"
    ]
    assert loads, "expected at least one torch.load call"
    for call in loads:
        flags = [k.value for k in call.keywords if k.arg == "weights_only"]
        assert len(flags) == 1 and isinstance(flags[0], ast.Constant) and flags[0].value is True


@pytest.mark.parametrize("key", ["state_dict", "model", "net"])
def test_wrapped_checkpoints_still_load(key):
    load_checkpoint, _ = _load_checkpoint_with_fake_torch({key: {"w": 2}})
    net = _Net()
    load_checkpoint(net, pathlib.Path("m.pt"), "cpu")
    assert net.loaded == {"w": 2}


def test_unsupported_format_raises():
    load_checkpoint, _ = _load_checkpoint_with_fake_torch([1, 2])
    with pytest.raises(ValueError):
        load_checkpoint(_Net(), pathlib.Path("m.pt"), "cpu")
