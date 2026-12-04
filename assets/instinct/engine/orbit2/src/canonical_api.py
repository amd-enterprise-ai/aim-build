# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

# NOTE: no `from __future__ import annotations` here — this module is imported
# by the AIM's service.py, which aim-runtime imports during discovery.

"""canonical_api — the two GET endpoints every AIM serves.

This module is mounted on the BentoML service to provide the canonical GET
surface alongside the model-specific inference route.

Why it exists: BentoML routes ``@bentoml.api`` methods as **POST only**, so the
canonical GETs cannot be written as service methods at all. Mounting a small
Starlette app is the only way to serve them. Starlette is already a BentoML
dependency, so this adds nothing to the image.

The four endpoints a weather AIM ends up with:

  * ``GET  /health``        — this module. 200 once the service is up. Forwards
    to BentoML's own ``/healthz`` instead of forming its own opinion, so the
    two can never disagree. Probes may use this forwarder. The harness polls
    ``/healthz`` directly.
  * ``GET  /v1/models``     — this module. OpenAI-shaped list. ``data[0].id``
    MUST be the model the container serves: that is where ``aim-build``'s
    ``aim_runtime/benchmarking.py`` reads the model id from.
  * ``POST /v1/inference``  — the service's own ``@bentoml.api(route=...)``.
  * ``GET  /healthz`` (plus ``/readyz``, ``/livez``) — BentoML built-ins,
    untouched.

**The mount must not shadow BentoML's built-in ``/healthz``.** This app is
mounted at ``/`` and defines no ``/healthz``, so if the mount ever won that
route the forward below would 404 and ``/health`` would report "unavailable"
forever — a stuck-unready service, not a crash. That is the symptom to look
for if readiness never passes; the HTTP smoke check catches this condition.

Handlers are deliberately **sync**: Starlette runs a sync endpoint in a
threadpool, so the loopback call in ``/health`` uses only the standard library
and cannot block the event loop that is serving a forecast.
"""

import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

HEALTH_PATH = "/health"
MODELS_PATH = "/v1/models"
HEALTHZ_PATH = "/healthz"
FORWARD_TIMEOUT_S = 5


def resolve_model_id(default=""):
    """The id ``GET /v1/models`` reports, resolved at import time in config.py.

    ``AIM_ID`` is set on the image at Layer 2/3 by ``aim-build`` and is the
    authoritative value there. A Layer-1 build smoke runs without it, so the
    leaf passes its own ``<org>/<model>`` as the fallback — ``data[0].id`` must
    never be empty.
    """
    return os.environ.get("AIM_ID") or default


def _forward_healthz(port):
    """Ask BentoML's own ``/healthz`` over loopback; return its status code."""
    url = "http://127.0.0.1:%d%s" % (int(port), HEALTHZ_PATH)
    try:
        with urlopen(Request(url), timeout=FORWARD_TIMEOUT_S) as resp:
            return resp.status
    except HTTPError as exc:
        return exc.code
    except (URLError, OSError):
        return 503


def build_canonical_app(port, model_id):
    """Return the Starlette app to mount with ``@bentoml.asgi_app(..., path="/")``.

    ``port`` must be the port the BentoML service binds (the same value as the
    service's ``BentoArgs.port`` / ``weather_forecast_harness.DEFAULT_PORT``), because
    ``/health`` forwards to ``/healthz`` on it.
    """
    # Imported here, not at module scope: config.py imports resolve_model_id
    # from this module and documents itself as stdlib-only, so host tests must
    # be able to import it without Starlette (a BentoML dep, image-only).
    from starlette.applications import Starlette
    from starlette.responses import JSONResponse
    from starlette.routing import Route

    def health(request):
        code = _forward_healthz(port)
        return JSONResponse(
            {"status": "ok" if code == 200 else "unavailable"},
            status_code=code,
        )

    def models(request):
        return JSONResponse({"object": "list", "data": [{"id": model_id, "object": "model"}]})

    return Starlette(
        routes=[
            Route(HEALTH_PATH, health, methods=["GET"]),
            Route(MODELS_PATH, models, methods=["GET"]),
        ]
    )
