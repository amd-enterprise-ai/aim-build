# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Guards that bad requests to the spleen DeepEdit service get an HTTP 400.

BentoML answers ``bentoml.exceptions.InvalidArgument`` with a 400 carrying the
message. Any other exception, ``ValueError`` included, becomes a generic 500
"unexpected error" whose detail only reaches the server log.

monai and torch are not installed in this test environment, so the real
``service.py`` is loaded with bentoml, monai and the asset's sibling modules
stubbed, and its request-path code is called directly. The stubs are withdrawn
from ``sys.modules`` as soon as the module is loaded.
"""

from __future__ import annotations

import contextlib
import importlib.util
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import pytest

SERVICE_PATH = Path(__file__).resolve().parents[2] / "src/service.py"
STUBBED = (
    "bentoml",
    "bentoml.exceptions",
    "config",
    "constants",
    "monai",
    "monai.data",
    "monai.engines",
    "monai.handlers",
    "monai.inferers",
    "monai.utils",
    "pipeline",
    "schemas",
)


class StubInvalidArgument(Exception):
    """Stands in for ``bentoml.exceptions.InvalidArgument``."""


def _stub(name: str) -> types.ModuleType:
    """A module whose every public attribute is a fresh MagicMock."""
    module = types.ModuleType(name)

    def __getattr__(attr: str):
        if attr.startswith("__"):
            raise AttributeError(attr)
        value = MagicMock(name=f"{name}.{attr}")
        setattr(module, attr, value)
        return value

    module.__getattr__ = __getattr__  # type: ignore[method-assign]
    return module


@contextlib.contextmanager
def _stubbed_imports():
    """Register the stubs, then put ``sys.modules`` back exactly as it was."""
    saved = {name: sys.modules.get(name) for name in STUBBED}
    try:
        for name in STUBBED:
            sys.modules[name] = _stub(name)
        bentoml = sys.modules["bentoml"]
        bentoml.service = lambda *a, **kw: (lambda cls: cls)
        bentoml.api = lambda *a, **kw: (lambda fn: fn)
        bentoml.use_arguments = lambda model: model(port=0)
        bentoml.asgi_app = lambda *a, **kw: (lambda cls: cls)
        sys.modules["bentoml.exceptions"].InvalidArgument = StubInvalidArgument
        yield
    finally:
        for name, original in saved.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original


def _load_service() -> types.ModuleType:
    spec = importlib.util.spec_from_file_location("spleen_deepedit_service_under_test", SERVICE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    with _stubbed_imports():
        spec.loader.exec_module(module)
    return module


service = _load_service()
Service = service.SpleenDeepeditService


@pytest.fixture
def svc() -> MagicMock:
    """A stand-in ``self``: v1_inference checks the body before it uses any service state."""
    fake = MagicMock(name="SpleenDeepeditService")
    fake._coerce_clicks = Service._coerce_clicks
    return fake


def test_invalid_argument_is_the_one_imported_from_bentoml() -> None:
    """Every ``pytest.raises`` below relies on the service raising the stubbed class."""
    assert service.InvalidArgument is StubInvalidArgument


@pytest.mark.parametrize("body", [None, {}, {"image_path": ""}, {"image_path": None}, {"output_dir": "out"}])
def test_missing_image_path_is_a_400(svc: MagicMock, body: dict | None) -> None:
    with pytest.raises(StubInvalidArgument, match=r"input\.image_path is required"):
        Service.v1_inference(svc, input=body)
    svc._run_predict.assert_not_called()


@pytest.mark.parametrize("image_path", [5, True, ["scan.nii.gz"], {"path": "scan.nii.gz"}])
def test_non_string_image_path_is_a_400(svc: MagicMock, image_path: object) -> None:
    with pytest.raises(StubInvalidArgument, match=r"input\.image_path must be a string"):
        Service.v1_inference(svc, input={"image_path": image_path})
    svc._run_predict.assert_not_called()


@pytest.mark.parametrize("output_dir", [5, 0, True, False, ["out"], [], {"dir": "out"}, {}])
def test_non_string_output_dir_is_a_400(svc: MagicMock, output_dir: object) -> None:
    with pytest.raises(StubInvalidArgument, match=r"input\.output_dir must be a string"):
        Service.v1_inference(svc, input={"image_path": "scan.nii.gz", "output_dir": output_dir})
    svc._run_predict.assert_not_called()


@pytest.mark.parametrize("output_dir", ["out", None])
def test_valid_body_reaches_predict(svc: MagicMock, output_dir: str | None) -> None:
    body = (
        {"image_path": "scan.nii.gz"} if output_dir is None else {"image_path": "scan.nii.gz", "output_dir": output_dir}
    )
    Service.v1_inference(svc, input=body)
    svc._run_predict.assert_called_once()
    assert svc._run_predict.call_args.kwargs["image_path"] == "scan.nii.gz"
    assert svc._run_predict.call_args.kwargs["output_dir"] == output_dir


def test_path_outside_its_root_is_a_400(tmp_path: Path) -> None:
    root = tmp_path / "data"
    root.mkdir()
    outside = tmp_path / "scan.nii.gz"
    outside.touch()
    with pytest.raises(StubInvalidArgument, match="image_path"):
        service._validate_path_within(outside, root, "image_path", must_exist=True)


def test_missing_file_inside_its_root_is_a_400(tmp_path: Path) -> None:
    with pytest.raises(StubInvalidArgument, match="image_path"):
        service._validate_path_within(tmp_path / "absent.nii.gz", tmp_path, "image_path", must_exist=True)


def test_existing_file_inside_its_root_is_accepted(tmp_path: Path) -> None:
    scan = tmp_path / "scan.nii.gz"
    scan.touch()
    assert service._validate_path_within(scan, tmp_path, "image_path", must_exist=True) == scan.resolve()


@pytest.mark.parametrize(
    "clicks",
    [
        "1,2,3",
        5,
        {"i": 1},
        [7],
        [[1, 2]],
        [[1, 2, 3, 4]],
        [{"i": 1, "j": 2, "k": 3}],
        ["abc"],
        [["a", 2, 3]],
        [[None, 2, 3]],
        [[float("inf"), 2, 3]],
        [[float("nan"), 2, 3]],
    ],
)
def test_malformed_clicks_are_a_400(clicks: object) -> None:
    with pytest.raises(StubInvalidArgument, match=r"input\.foreground_clicks"):
        Service._coerce_clicks(clicks, label="foreground")


@pytest.mark.parametrize(
    "clicks, expected",
    [(None, []), ([], []), ([[1, 2, 3]], [[1, 2, 3]]), ([(4, "5", 6.0)], [[4, 5, 6]])],
)
def test_well_formed_clicks_are_coerced(clicks: object, expected: list[list[int]]) -> None:
    assert Service._coerce_clicks(clicks, label="foreground") == expected


def test_malformed_clicks_in_the_body_are_a_400(svc: MagicMock) -> None:
    with pytest.raises(StubInvalidArgument, match=r"input\.background_clicks"):
        Service.v1_inference(svc, input={"image_path": "scan.nii.gz", "background_clicks": [[1, 2]]})
    svc._run_predict.assert_not_called()
