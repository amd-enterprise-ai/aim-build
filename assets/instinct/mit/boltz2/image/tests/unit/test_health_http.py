# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""CPU unit tier: readiness and liveness over HTTP, through BentoML's own routes."""

from __future__ import annotations

from types import SimpleNamespace

import httpx
import pytest

pytest.importorskip("bentoml")
pytest.importorskip("torch")
import service  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

_REQUEST = {"data": {"sequences": [{"protein": {"id": "A", "sequence": "MKTAYIAKQR"}}]}}


def _ok(**kwargs):
    return {"error": False, "structures": [], "confidence": {}, "timing": {}}


def _failing(**kwargs):
    raise RuntimeError("gpu gone")


@pytest.fixture(scope="module")
def run_box(tmp_path_factory):
    """The ASGI app, built once because BentoML registers its metrics at build time.

    Each test sets ``run_box["run"]``; every ``TestClient`` start builds a new service instance.
    """
    patch = pytest.MonkeyPatch()
    cache_dir = tmp_path_factory.mktemp("cache")
    box = {"run": _ok}
    patch.setattr(service.CONFIG, "cache", cache_dir)
    patch.setattr(service.CONFIG, "optimizations", "on")
    patch.setattr(service, "load_boltz2_model", lambda cache, **kwargs: type("FakeModel", (), {})())
    patch.setattr(service, "run_boltz2_prediction", lambda **kwargs: box["run"](**kwargs))
    patch.setattr(service, "args", SimpleNamespace(port=3000))
    box["app"] = app = service.Boltz2Prediction.to_asgi()

    # /health calls BentoML's readiness route over HTTP; route that call to the app under test.
    real_client = httpx.AsyncClient
    patch.setattr(
        service.httpx,
        "AsyncClient",
        lambda **kwargs: real_client(transport=httpx.ASGITransport(app=app), timeout=kwargs.get("timeout")),
    )
    yield box
    patch.undo()


def test_health_is_503_before_the_warmup_has_run(monkeypatch, run_box):
    monkeypatch.setattr(service.Boltz2Prediction.inner, "_warm_up", lambda self: None)
    with TestClient(run_box["app"]) as client:
        assert client.get("/health").status_code == 503
        assert client.get("/readyz").status_code == 503
        assert client.get("/healthz").status_code == 200


def test_failed_warmup_keeps_health_503_and_liveness_200(run_box):
    run_box["run"] = _failing
    with TestClient(run_box["app"]) as client:
        assert client.get("/health").status_code == 503
        assert client.get("/readyz").status_code == 503
        assert client.get("/healthz").status_code == 200
        assert client.post("/v1/inference", json=_REQUEST).status_code == 503
        assert client.get("/v1/models").status_code == 200


def test_health_is_200_after_a_successful_warmup(run_box):
    run_box["run"] = _ok
    with TestClient(run_box["app"]) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/readyz").status_code == 200
        assert client.get("/healthz").status_code == 200
