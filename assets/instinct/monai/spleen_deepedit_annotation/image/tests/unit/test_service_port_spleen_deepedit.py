# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Guards on how the spleen DeepEdit BentoML service resolves its listening port.

aim-runtime forwards the resolved ``AIM_PORT`` as ``bentoml serve --arg port=…``
(``BentomlEngine`` is ``ARGS_FORMAT = FORWARDED``). The service therefore has to
consume that argument; binding a fixed port makes ``AIM_PORT`` a no-op and
collides on host-network nodes.

Assertions are made against the parsed AST rather than a live import: the asset's
``service.py`` pulls in torch and monai, which are not installed in this test
environment.
"""

from __future__ import annotations

import ast
import re
from pathlib import Path

import pytest

IMAGE_DIR = Path(__file__).resolve().parents[2]
SERVICE_PATH = IMAGE_DIR / "src/service.py"
DOCKERFILE_PATH = IMAGE_DIR / "Dockerfile"

SERVICE_CLASS = "SpleenDeepeditService"
ARGS_MODEL = "BentoArgs"


@pytest.fixture
def service_tree() -> ast.Module:
    """Parse ../../src/service.py without importing it."""
    return ast.parse(SERVICE_PATH.read_text(encoding="utf-8"))


def _service_decorator(tree: ast.Module) -> ast.Call:
    """Return the ``@bentoml.service(...)`` call decorating the service class."""
    for node in tree.body:
        if isinstance(node, ast.ClassDef) and node.name == SERVICE_CLASS:
            for decorator in node.decorator_list:
                if (
                    isinstance(decorator, ast.Call)
                    and isinstance(decorator.func, ast.Attribute)
                    and decorator.func.attr == "service"
                ):
                    return decorator
    raise AssertionError(f"no @bentoml.service(...) decorator found on {SERVICE_CLASS}")


def test_dockerfile_does_not_pin_bentoml_port() -> None:
    """BENTOML_PORT must not be set in the image.

    It is a click envvar on ``bentoml serve --port``, which the CLI applies after
    the service config, so it silently overrides ``http={"port": ...}`` and makes
    consuming the forwarded argument a no-op.
    """
    lines = DOCKERFILE_PATH.read_text(encoding="utf-8").splitlines()
    instructions = re.sub(r"\\\n", " ", "\n".join(line for line in lines if not line.lstrip().startswith("#")))
    offenders = re.findall(r"(?im)^\s*ENV\b.*\bBENTOML_PORT\b.*$", instructions)
    assert not offenders, f"Dockerfile must not set BENTOML_PORT: {offenders}"


def test_port_argument_has_no_local_default(service_tree: ast.Module) -> None:
    """``BentoArgs.port`` is required, so the forwarded value is the only source."""
    model = next(
        (n for n in service_tree.body if isinstance(n, ast.ClassDef) and n.name == ARGS_MODEL),
        None,
    )
    assert model is not None, f"{ARGS_MODEL} model is missing from service.py"

    port_field = next(
        (
            n
            for n in model.body
            if isinstance(n, ast.AnnAssign) and isinstance(n.target, ast.Name) and n.target.id == "port"
        ),
        None,
    )
    assert port_field is not None, f"{ARGS_MODEL} must declare a 'port' field"
    assert port_field.value is None, "BentoArgs.port must not have a default; the forwarded --arg is the only source"


def _consumed_args_name(tree: ast.Module) -> str:
    """Return the module-level name bound once to ``bentoml.use_arguments(BentoArgs)``."""
    bound = [
        node.targets[0].id
        for node in tree.body
        if isinstance(node, ast.Assign)
        and len(node.targets) == 1
        and isinstance(node.targets[0], ast.Name)
        and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Attribute)
        and node.value.func.attr == "use_arguments"
        and any(isinstance(a, ast.Name) and a.id == ARGS_MODEL for a in node.value.args)
    ]
    assert bound, f"service.py must bind bentoml.use_arguments({ARGS_MODEL}) to a module-level name"
    name = bound[0]
    rebinds = 0
    for node in tree.body:
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, (ast.AnnAssign, ast.AugAssign)):
            targets = [node.target]
        else:
            continue
        rebinds += sum(isinstance(t, ast.Name) and t.id == name for t in targets)
    assert rebinds == 1, f"'{name}' must be bound only to the use_arguments result"
    return name


def test_forwarded_port_argument_is_consumed(service_tree: ast.Module) -> None:
    """``bentoml.use_arguments(BentoArgs)`` is bound once at module scope."""
    _consumed_args_name(service_tree)


def test_service_binds_the_consumed_port(service_tree: ast.Module) -> None:
    """The decorator wires the parsed argument into the bound port.

    ``--arg`` is generic template data that BentoML does not act on by itself, so
    without ``http={"port": ...}`` the forwarded value is parsed and discarded and
    the service falls back to BentoML's own default.
    """
    decorator = _service_decorator(service_tree)

    http_kwarg = next((kw.value for kw in decorator.keywords if kw.arg == "http"), None)
    assert http_kwarg is not None, "@bentoml.service must set http={'port': ...} to bind the forwarded port"
    assert isinstance(http_kwarg, ast.Dict), "http= must be a dict literal"

    port_keys = [k for k in http_kwarg.keys if isinstance(k, ast.Constant) and k.value == "port"]
    assert port_keys, "http= must carry a 'port' entry"

    port_value = http_kwarg.values[http_kwarg.keys.index(port_keys[0])]
    args_name = _consumed_args_name(service_tree)
    assert (
        isinstance(port_value, ast.Attribute)
        and port_value.attr == "port"
        and isinstance(port_value.value, ast.Name)
        and port_value.value.id == args_name
    ), f"http['port'] must be {args_name}.port, the use_arguments result"
