# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""LoRA adapter checks for profiles that declare an adapter token.

The checks follow the AIM adapter contract and nothing engine-specific. An
adapter is a directory under ``AIM_ADAPTER_SOURCE``. Static mode serves the
directories present at startup. Dynamic mode serves a directory written after
the server is ready. Either way the adapter is observed only as a model id
from ``GET /v1/models``.

:func:`run_lora_checks` reports two checks. ``lora_static`` uses the server
``validate`` already started, which must serve no adapter, then restarts it
with zeroed adapters. Each adapter must be listed. The first must reproduce
the saved greedy completion, and every adapter must return one from a parallel
burst. A burst completion that differs is checked again alone: a match is a
warning, and a mismatch fails the check. ``lora_dynamic`` restarts in
dynamic mode with an empty source. An adapter written after the server is
ready must be loaded and must reproduce the completion.

``adapters-scale-only`` skips ``lora_dynamic``, because the adapter contract limits that
token to startup load and scale toggles.
"""

from __future__ import annotations

import json
import logging
import os
import tempfile
import time
from collections.abc import Callable, Collection
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import requests

from aim_common.object_model import FeatureToken, ProfileMetadata
from aim_runtime.config import MIN_ADAPTER_REFRESH_INTERVAL, AIMConfig
from aim_runtime.harness import SERVER_CONTROL_KEY, CheckResult, HarnessConfig, ServerControl, failed, passed, skipped
from aim_runtime.harness.service_checks import ServiceError

logger = logging.getLogger(__name__)

GREEDY_PROMPT = "The capital of France is"
GREEDY_MAX_TOKENS = 16
GREEDY_SEED = 1

LORA_STATIC = "lora_static"
LORA_DYNAMIC = "lora_dynamic"
LORA_CHECKS: tuple[str, ...] = (LORA_STATIC, LORA_DYNAMIC)

_SCALE_ONLY = "adapters-scale-only loads adapters only at startup"

#: How long an adapter written into the dynamic source may take to be served.
AUTOLOAD_TIMEOUT_SECONDS = 180.0
_AUTOLOAD_POLL_SECONDS = 5.0


def list_model_ids(service_url: str, timeout: float) -> list[str]:
    """Return the ids from ``GET /v1/models``."""
    body = _json(f"{service_url}/v1/models", None, timeout)
    data = body.get("data") or []
    return [item["id"] for item in data if isinstance(item, dict) and item.get("id")]


def greedy_completion(service_url: str, model_id: str, timeout: float) -> str:
    """One temperature-0 completion. The text is the identity oracle."""
    body = _json(
        f"{service_url}/v1/completions",
        {
            "model": model_id,
            "prompt": GREEDY_PROMPT,
            "max_tokens": GREEDY_MAX_TOKENS,
            "temperature": 0.0,
            "seed": GREEDY_SEED,
        },
        timeout,
    )
    choices = body.get("choices") or []
    if not choices or "text" not in choices[0]:
        raise ServiceError(f"Completion for {model_id!r} has no choices[0].text")
    text = choices[0]["text"]
    if not isinstance(text, str):
        raise ServiceError(f"Completion for {model_id!r} returned non-text choices[0].text")
    return text


def parallel_completions(service_url: str, model_ids: list[str], timeout: float) -> dict[str, str]:
    """Greedy completions for ``model_ids``, one in flight per id."""
    if not model_ids:
        return {}

    def one(model_id: str) -> tuple[str, str]:
        return model_id, greedy_completion(service_url, model_id, timeout)

    with ThreadPoolExecutor(max_workers=len(model_ids)) as pool:
        return dict(pool.map(one, model_ids))


def declared_adapter_token(profile: dict[str, Any]) -> FeatureToken | None:
    """The adapter token in ``metadata.features``, if the profile declares one."""
    features = (profile.get("metadata") or {}).get("features") or []
    if not isinstance(features, list) or not features:
        return None
    return ProfileMetadata.model_construct(features=features).adapter_token


def base_model_aliases(profile: dict[str, Any], aim_config: AIMConfig) -> set[str]:
    """Names the engine serves for the base model, as ``command_generator`` builds them."""
    model_id = profile.get("model_id") or aim_config.model_id or aim_config.aim_id
    aliases = {model_id} if model_id else set()
    if aim_config.aim_id and aim_config.aim_id != model_id:
        aliases.add(aim_config.aim_id)
    return aliases


def run_lora_checks(
    config: HarnessConfig,
    service_url: str,
    *,
    serving: bool,
    timeout: float,
    autoload_timeout: float = AUTOLOAD_TIMEOUT_SECONDS,
) -> list[CheckResult]:
    """Check the adapter contract of the profile's token against ``service_url``.

    ``serving`` says whether the unadapted server passed its health and
    endpoint checks. The server is restarted for the static and dynamic
    phases, so it is left in the last phase that ran.
    """
    token = declared_adapter_token(config.profile)
    if token is None:
        return [skipped(name, "Profile does not declare an adapter feature") for name in LORA_CHECKS]
    dynamic = token == FeatureToken.ADAPTERS

    control: ServerControl | None = config.get(SERVER_CONTROL_KEY)
    if control is None:
        reason = "Adapter checks restart the model server, so they run only on a server this command started"
        return [skipped(LORA_STATIC, reason), _dynamic_gate(dynamic, reason)]
    if not serving:
        reason = "Not run: the unadapted server failed its health or endpoint checks"
        return [failed(LORA_STATIC, reason), _dynamic_gate(dynamic, reason, failed_check=True)]

    aliases = base_model_aliases(config.profile, AIMConfig.from_environment())
    with tempfile.TemporaryDirectory(prefix="aim-lora-checks-") as root:
        adapters = _NullAdapters(config.profile, Path(root))
        static, reference = _static_check(control, adapters, service_url, aliases, timeout)
        if not reference:
            blocked = "Not run: the unadapted adapter check failed"
            return [static, _dynamic_gate(dynamic, blocked, failed_check=True)]
        dynamic_result = (
            _dynamic_check(control, adapters, reference, timeout, autoload_timeout)
            if dynamic
            else skipped(LORA_DYNAMIC, _SCALE_ONLY)
        )
    return [static, dynamic_result]


class _NullAdapters:
    """Writes zeroed adapters for the profile's checkpoint under a scratch root."""

    def __init__(self, profile: dict[str, Any], root: Path) -> None:
        self._profile = profile
        self.root = root
        self._config: dict[str, Any] | None = None
        self._model_path: Path | None = None

    def write(self, dest: Path, *, count: int | None = None, coverage: str = "full") -> list[str]:
        from aim_runtime.engines.null_adapter import NullAdapterError, generate_null_adapters

        aim_config = AIMConfig.from_environment()
        model_id = self._profile.get("model_id") or aim_config.model_id or aim_config.aim_id
        if not model_id:
            raise NullAdapterError("Neither the profile nor AIM_MODEL_ID/AIM_ID names the checkpoint")
        config, model_path = self._model_config(Path(aim_config.cache_path), model_id)
        return generate_null_adapters(
            config,
            dest,
            count=count or aim_config.adapter_max_count,
            rank=aim_config.adapter_max_rank,
            model_id=model_id,
            coverage=coverage,
            model_path=model_path,
            trust_remote_code=_trust_remote_code(self._profile),
        )

    def _model_config(self, cache: Path, model_id: str) -> tuple[dict[str, Any], Path]:
        from aim_runtime.engines.null_adapter import locate_model_config

        if self._config is None or self._model_path is None:
            path = locate_model_config(cache, model_id, revision=_engine_revision(self._profile))
            self._model_path = path.parent
            self._config = json.loads(path.read_text(encoding="utf-8"))
        return self._config, self._model_path


def _engine_revision(profile: dict[str, Any]) -> str | None:
    """The checkpoint revision the engine would pass, if the profile sets one."""
    args = profile.get("engine_args") or {}
    if not isinstance(args, dict):
        return None
    revision = args.get("revision")
    return revision if isinstance(revision, str) and revision else None


def _trust_remote_code(profile: dict[str, Any]) -> bool:
    """Whether the profile turns ``--trust-remote-code`` on.

    A present flag with a null value is the engine-args spelling of a boolean
    switch. ``no-trust-remote-code`` leaves the default, which is off.
    """
    args = profile.get("engine_args") or {}
    if not isinstance(args, dict):
        return False
    if "trust-remote-code" in args:
        value = args["trust-remote-code"]
    elif "trust_remote_code" in args:
        value = args["trust_remote_code"]
    else:
        return False
    return True if value is None else bool(value)


def _dynamic_gate(dynamic: bool, reason: str, *, failed_check: bool = False) -> CheckResult:
    """The dynamic check when it cannot run. Scale-only never runs it."""
    if not dynamic:
        return skipped(LORA_DYNAMIC, _SCALE_ONLY)
    return failed(LORA_DYNAMIC, reason) if failed_check else skipped(LORA_DYNAMIC, reason)


def _detail(exc: Exception) -> str:
    return str(exc) if isinstance(exc, ServiceError) else f"{type(exc).__name__}: {exc}"


def _from_problems(name: str, problems: list[str], ok: str, warnings: list[str] | None = None) -> CheckResult:
    if problems:
        return failed(name, "; ".join(problems))
    return passed(name, ok, warnings)


def _attempt(problems: list[str], probe: Callable[[], str | None]) -> bool:
    """Record one step. Stop the phase when it raises; a mismatch still continues."""
    try:
        problem = probe()
    except Exception as exc:
        detail = _detail(exc)
        logger.error("Adapter phase stopped: %s", detail)
        problems.append(detail)
        return False
    if problem:
        problems.append(problem)
    return True


def _static_check(
    control: ServerControl,
    adapters: _NullAdapters,
    service_url: str,
    aliases: Collection[str],
    timeout: float,
) -> tuple[CheckResult, str]:
    """The static check, plus the saved completion later phases compare against."""
    try:
        observed = _saved_reference(service_url, aliases, timeout)
    except Exception as exc:
        detail = _detail(exc)
        logger.error("Adapter phase stopped: %s", detail)
        return failed(LORA_STATIC, detail), ""
    if isinstance(observed, str):
        return failed(LORA_STATIC, observed), ""
    base_ids, reference = observed
    try:
        problems, ok, warnings = _static_assertions(control, adapters, base_ids, reference, timeout)
    except Exception as exc:
        detail = _detail(exc)
        logger.error("Adapter phase stopped: %s", detail)
        return failed(LORA_STATIC, detail), reference
    return _from_problems(LORA_STATIC, problems, ok, warnings), reference


def _saved_reference(service_url: str, aliases: Collection[str], timeout: float) -> tuple[set[str], str] | str:
    """Base ids and the unadapted completion, or the reason the server is not unadapted."""
    served = list_model_ids(service_url, timeout)
    extras = [model_id for model_id in served if aliases and model_id not in aliases]
    if not served or extras:
        return f"Expected only the base model; served={served}"
    base_model_id = next((model_id for model_id in served if model_id in aliases), served[0])
    text = greedy_completion(service_url, base_model_id, timeout)
    if not text:
        return "Unadapted greedy completion was empty"
    return set(served), text


def _static_assertions(
    control: ServerControl,
    adapters: _NullAdapters,
    base_ids: set[str],
    reference: str,
    timeout: float,
) -> tuple[list[str], str, list[str]]:
    source = adapters.root / "static"
    names = adapters.write(source)
    service_url = control.restart({"AIM_ADAPTER_SOURCE": str(source), "AIM_ADAPTER_MODE": "static"})
    problems: list[str] = []
    warnings: list[str] = []
    if not _attempt(problems, lambda: _listing_problem(service_url, names, base_ids, timeout)):
        return problems, "", warnings
    if not _attempt(problems, lambda: _mismatch(service_url, names[0], reference, timeout)):
        return problems, "", warnings
    _attempt(problems, lambda: _burst_problem(service_url, names, reference, timeout, warnings))
    ok = f"No adapter is served unadapted, and {len(names)} null adapters reproduce its greedy completion"
    return problems, ok, warnings


def _listing_problem(service_url: str, names: list[str], base_ids: set[str], timeout: float) -> str | None:
    served = list_model_ids(service_url, timeout)
    listed = {model_id for model_id in served if model_id not in base_ids}
    if base_ids & set(served) and listed == set(names):
        return None
    return f"Expected adapters {names}; served={served}"


def _dynamic_check(
    control: ServerControl,
    adapters: _NullAdapters,
    reference: str,
    timeout: float,
    autoload_timeout: float,
) -> CheckResult:
    try:
        problems, ok = _dynamic_assertions(control, adapters, reference, timeout, autoload_timeout)
    except Exception as exc:
        detail = _detail(exc)
        logger.error("Adapter phase stopped: %s", detail)
        return failed(LORA_DYNAMIC, detail)
    return _from_problems(LORA_DYNAMIC, problems, ok)


def _dynamic_assertions(
    control: ServerControl,
    adapters: _NullAdapters,
    reference: str,
    timeout: float,
    autoload_timeout: float,
) -> tuple[list[str], str]:
    source = adapters.root / "dynamic"
    source.mkdir()
    service_url = control.restart(
        {
            "AIM_ADAPTER_SOURCE": str(source),
            "AIM_ADAPTER_MODE": "dynamic",
            "AIM_ADAPTER_REFRESH_INTERVAL": str(MIN_ADAPTER_REFRESH_INTERVAL),
        }
    )
    problems: list[str] = []
    staging = adapters.root / "dynamic-staging"
    try:
        [name] = adapters.write(staging, count=1)
        # A rename is atomic, so the watcher never sees an adapter without its weights.
        os.rename(staging / name, source / name)
    except Exception as exc:
        problems.append(_detail(exc))
        return problems, ""
    if not _attempt(problems, lambda: _autoload_problem(service_url, name, timeout, autoload_timeout)):
        return problems, ""
    _attempt(problems, lambda: _mismatch(service_url, name, reference, timeout))
    return problems, f"{name} was loaded after startup and reproduces the unadapted completion"


def _autoload_problem(service_url: str, name: str, timeout: float, autoload_timeout: float) -> str | None:
    served = _poll_for_adapter(service_url, name, timeout, autoload_timeout)
    if name in served:
        return None
    return f"Expected {name} to be loaded within {int(autoload_timeout)}s; served={served}"


def _mismatch(service_url: str, adapter_id: str, reference: str, timeout: float) -> str | None:
    text = greedy_completion(service_url, adapter_id, timeout)
    if text == reference:
        return None
    return f"Unadapted text {reference!r} differs from {adapter_id} text {text!r}"


def _burst_problem(
    service_url: str, names: list[str], reference: str, timeout: float, warnings: list[str]
) -> str | None:
    """Every adapter must answer in the burst. A diverged one must still match alone.

    Requests that share a batch can round differently from the batch-size-one
    reference, so a burst text that differs is only a warning when the same
    adapter reproduces the reference on its own.
    """
    texts = parallel_completions(service_url, names, timeout)
    empty = [name for name in names if not texts.get(name)]
    if empty:
        return f"Parallel completions were empty for {empty}"
    diverged = {name: texts[name] for name in names if texts[name] != reference}
    if not diverged:
        return None
    alone = {name: greedy_completion(service_url, name, timeout) for name in diverged}
    wrong = {name: text for name, text in alone.items() if text != reference}
    if wrong:
        return f"Completions differ from {reference!r} even when sent alone: {wrong}"
    warnings.append(f"Parallel completions diverged from {reference!r} but match when sent alone: {diverged}")
    return None


def _poll_for_adapter(service_url: str, adapter_id: str, request_timeout: float, timeout: float) -> list[str]:
    deadline = time.monotonic() + timeout
    served: list[str] = []
    while True:
        try:
            served = list_model_ids(service_url, request_timeout)
        except ServiceError:
            if time.monotonic() >= deadline:
                raise
            served = []
        if adapter_id in served or time.monotonic() >= deadline:
            return served
        time.sleep(_AUTOLOAD_POLL_SECONDS)


def _json(url: str, payload: dict[str, Any] | None, timeout: float) -> dict[str, Any]:
    try:
        if payload is None:
            response = requests.get(url, timeout=timeout)
        else:
            response = requests.post(url, json=payload, timeout=timeout)
    except requests.RequestException as exc:
        raise ServiceError(f"{url} unreachable: {exc}") from exc
    if not response.ok:
        raise ServiceError(
            f"HTTP {response.status_code} from {url}: {response.text[:300]}",
            status=response.status_code,
            body=response.text,
        )
    try:
        body = response.json()
    except ValueError as exc:
        raise ServiceError(f"{url} returned non-JSON: {exc}") from exc
    if not isinstance(body, dict):
        raise ServiceError(f"{url} returned a {type(body).__name__}, expected an object")
    return body
