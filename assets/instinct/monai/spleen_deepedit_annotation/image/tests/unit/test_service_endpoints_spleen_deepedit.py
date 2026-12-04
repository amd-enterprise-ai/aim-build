# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Guards on the GET routes of the Spleen DeepEdit service.

Every ``@bentoml.api`` route is POST-only, so ``GET /health`` and
``GET /v1/models`` are served by a Starlette app mounted at "/". The POST
``/v1/models`` route stays for existing callers and returns the same body.

monai and torch are not installed in this test environment, so the real
``service.py`` is loaded with bentoml, monai and the asset's sibling modules
stubbed; starlette and httpx are the real ones bentoml depends on. The stubs
are withdrawn from ``sys.modules`` as soon as the module is loaded.
"""

from __future__ import annotations

import contextlib
import importlib.util
import json
import sys
import types
from pathlib import Path
from unittest.mock import MagicMock

import httpx
import pytest
from starlette.testclient import TestClient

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
FORWARDED_PORT = 8765
STUB_ENV_PREFIX = "MONAI_STUB"
STUB_BUNDLE = "stub_bundle"
STUB_CHANNEL_DEF = {"0": "background", "1": "organ"}
STUB_LABEL_NAMES = {"background": 0, "organ": 1}
DEFAULT_MODEL_ID = f"monai/{STUB_BUNDLE}"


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
def _stubbed_imports(mounts: list[tuple[object, str, type]], api_routes: list[tuple[str | None, str]]):
    """Register the stubs, then put ``sys.modules`` back exactly as it was."""
    saved = {name: sys.modules.get(name) for name in STUBBED}
    try:
        for name in STUBBED:
            sys.modules[name] = _stub(name)
        bentoml = sys.modules["bentoml"]
        bentoml.service = lambda *a, **kw: (lambda cls: cls)

        def api(*_a: object, route: str | None = None, **_kw: object):
            def register(fn):
                api_routes.append((route, fn.__name__))
                return fn

            return register

        bentoml.api = api
        bentoml.use_arguments = lambda model: model(port=FORWARDED_PORT)

        def asgi_app(app: object, path: str = "/", **_kw: object):
            def mount(cls: type) -> type:
                mounts.append((app, path, cls))
                return cls

            return mount

        bentoml.asgi_app = asgi_app
        for name in ("config", "constants"):
            module = sys.modules[name]
            module.ENV_PREFIX = STUB_ENV_PREFIX
            module.BUNDLE_NAME = STUB_BUNDLE
            module.CHANNEL_DEF = STUB_CHANNEL_DEF
            module.LABEL_NAMES = STUB_LABEL_NAMES
        yield
    finally:
        for name, original in saved.items():
            if original is None:
                sys.modules.pop(name, None)
            else:
                sys.modules[name] = original


def _load_service() -> tuple[types.ModuleType, list[tuple[object, str, type]], list[tuple[str | None, str]]]:
    """Load ``service.py``; also return every asgi_app mount and every ``@bentoml.api`` route."""
    spec = importlib.util.spec_from_file_location("spleen_deepedit_endpoints_under_test", SERVICE_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    mounts: list[tuple[object, str, type]] = []
    api_routes: list[tuple[str | None, str]] = []
    with _stubbed_imports(mounts, api_routes):
        spec.loader.exec_module(module)
    return module, mounts, api_routes


service, MOUNTS, API_ROUTES = _load_service()
Service = service.SpleenDeepeditService


@pytest.fixture
def client() -> TestClient:
    return TestClient(service.canonical_app)


@pytest.fixture
def healthz(monkeypatch: pytest.MonkeyPatch) -> dict:
    """Replace ``httpx.AsyncClient``; ``outcome`` is the upstream response or the error it raises."""
    state: dict = {"outcome": httpx.Response(200), "urls": [], "client_kwargs": []}

    class FakeAsyncClient:
        def __init__(self, **kwargs: object) -> None:
            state["client_kwargs"].append(kwargs)

        async def __aenter__(self) -> FakeAsyncClient:
            return self

        async def __aexit__(self, *_exc: object) -> None:
            return None

        async def get(self, url: str) -> httpx.Response:
            state["urls"].append(url)
            if isinstance(state["outcome"], BaseException):
                raise state["outcome"]
            return state["outcome"]

    monkeypatch.setattr(service.httpx, "AsyncClient", FakeAsyncClient)
    return state


def test_get_routes_are_mounted_at_root_on_the_service() -> None:
    assert MOUNTS == [(service.canonical_app, "/", Service)]


def test_post_routes_stay_registered() -> None:
    assert sorted(API_ROUTES) == [("/v1/inference", "v1_inference"), ("/v1/models", "v1_models")]


def test_mounted_app_serves_only_get_health_and_models() -> None:
    """Nothing else is mounted, so BentoML's /healthz, /livez, /readyz and /metrics are untouched."""
    routes = {route.path: route.methods for route in service.canonical_app.routes}
    assert routes == {"/health": {"GET", "HEAD"}, "/v1/models": {"GET", "HEAD"}}


@pytest.mark.parametrize(
    ("upstream_status", "expected_body"),
    [(200, {"status": "ok"}), (503, {"status": "unavailable"}), (500, {"status": "unavailable"})],
)
def test_health_mirrors_healthz_on_the_forwarded_port(
    client: TestClient, healthz: dict, upstream_status: int, expected_body: dict
) -> None:
    healthz["outcome"] = httpx.Response(upstream_status)
    response = client.get("/health")
    assert (response.status_code, response.json()) == (upstream_status, expected_body)
    assert healthz["urls"] == [f"http://127.0.0.1:{FORWARDED_PORT}/healthz"]
    assert healthz["client_kwargs"] == [{"timeout": service._HEALTH_TIMEOUT_S, "trust_env": False}]
    assert 0 < service._HEALTH_TIMEOUT_S <= 10


@pytest.mark.parametrize("error", [httpx.ConnectError("refused"), httpx.ReadTimeout("slow")])
def test_health_is_503_when_healthz_cannot_be_reached(client: TestClient, healthz: dict, error: Exception) -> None:
    healthz["outcome"] = error
    response = client.get("/health")
    assert (response.status_code, response.json()) == (503, {"status": "unavailable"})


def test_health_is_get_only(client: TestClient, healthz: dict) -> None:
    assert client.post("/health").status_code == 405
    assert healthz["urls"] == []


def test_get_models_lists_the_served_model(client: TestClient) -> None:
    response = client.get("/v1/models")
    assert response.status_code == 200
    body = response.json()
    assert body["object"] == "list"
    assert [(entry["id"], entry["object"]) for entry in body["data"]] == [(DEFAULT_MODEL_ID, "model")]
    entry = body["data"][0]
    assert entry["owned_by"] == "MONAI"
    assert entry["channel_def"] == {str(key): name for key, name in STUB_CHANNEL_DEF.items()}
    assert entry["interactive"] == {
        "label_names": STUB_LABEL_NAMES,
        "foreground_label": "spleen",
        "background_label": "background",
        "click_coord_frame": "original_image_voxel_ijk",
    }


def test_post_models_returns_the_get_body(client: TestClient) -> None:
    post_body = json.loads(json.dumps(Service.v1_models(MagicMock(name="SpleenDeepeditService"))))
    assert post_body == client.get("/v1/models").json()


def test_inference_defaults_model_to_the_listed_id() -> None:
    svc = MagicMock(name="SpleenDeepeditService")
    Service.v1_inference(svc, input={"image_path": "scan.nii.gz"})
    assert service.InferenceResponse.call_args.kwargs["model"] == DEFAULT_MODEL_ID


def test_model_id_env_override_reaches_models_and_inference(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(f"{STUB_ENV_PREFIX}_MODEL_ID", "org/custom")
    overridden, _mounts, _routes = _load_service()
    assert TestClient(overridden.canonical_app).get("/v1/models").json()["data"][0]["id"] == "org/custom"
    overridden.SpleenDeepeditService.v1_inference(
        MagicMock(name="SpleenDeepeditService"), input={"image_path": "scan.nii.gz"}
    )
    assert overridden.InferenceResponse.call_args.kwargs["model"] == "org/custom"
