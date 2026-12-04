# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Tests for the live LoRA HTTP probes and the adapter phase checks."""

from types import SimpleNamespace

import pytest

from aim_runtime.engines.null_adapter import adapter_names
from aim_runtime.harness import SERVER_CONTROL_KEY, HarnessConfig
from aim_runtime.harness import lora_checks as lc
from aim_runtime.harness.lora_checks import GREEDY_PROMPT, greedy_completion, list_model_ids
from aim_runtime.harness.service_checks import ServiceError


def test_list_model_ids(mocker):
    response = mocker.Mock(ok=True)
    response.json.return_value = {"data": [{"id": "base"}, {"id": "null-01"}, {}]}
    mocker.patch("aim_runtime.harness.lora_checks.requests.get", return_value=response)

    assert list_model_ids("http://svc", 1) == ["base", "null-01"]


def test_greedy_completion_sends_a_deterministic_request(mocker):
    response = mocker.Mock(ok=True)
    response.json.return_value = {"choices": [{"text": " Paris"}]}
    post = mocker.patch("aim_runtime.harness.lora_checks.requests.post", return_value=response)

    assert greedy_completion("http://svc", "null-01", 5) == " Paris"
    payload = post.call_args.kwargs["json"]
    assert payload["model"] == "null-01"
    assert payload["prompt"] == GREEDY_PROMPT
    assert payload["temperature"] == 0.0
    assert payload["seed"] == 1


def test_greedy_completion_rejects_a_missing_choice(mocker):
    response = mocker.Mock(ok=True)
    response.json.return_value = {"choices": []}
    mocker.patch("aim_runtime.harness.lora_checks.requests.post", return_value=response)

    with pytest.raises(ServiceError, match="choices"):
        greedy_completion("http://svc", "base", 1)


class FakeServers:
    """One URL per server phase. Each phase serves what a correct runtime would."""

    def __init__(self):
        self.restarts = []
        self.models = {
            "http://unadapted": ["org/base"],
            "http://static": ["org/base", *adapter_names(8)],
            "http://dynamic": ["org/base", "null-01"],
        }
        self.texts = {}
        self.burst_texts = {}
        self.completions = []
        self.fail_restart = set()

    def restart(self, env):
        mode = env["AIM_ADAPTER_MODE"]
        self.restarts.append(dict(env))
        if mode in self.fail_restart:
            raise RuntimeError(f"Model server exited with code 1 before becoming ready ({mode})")
        return f"http://{mode}"

    def list_model_ids(self, url, timeout):
        return list(self.models[url])

    def greedy_completion(self, url, model_id, timeout):
        self.completions.append((url, model_id))
        return self.texts.get((url, model_id), " Paris")

    def parallel_completions(self, url, model_ids, timeout):
        return {
            model_id: self.burst_texts.get((url, model_id), self.texts.get((url, model_id), " Paris"))
            for model_id in model_ids
        }


@pytest.fixture
def servers(mocker):
    fake = FakeServers()
    mocker.patch.object(lc, "list_model_ids", fake.list_model_ids)
    mocker.patch.object(lc, "greedy_completion", fake.greedy_completion)
    mocker.patch.object(lc, "parallel_completions", fake.parallel_completions)

    def write(self, dest, *, count=None, coverage="full"):
        names = adapter_names(count or 8)
        for name in names:
            (dest / name).mkdir(parents=True)
        return names

    mocker.patch.object(lc._NullAdapters, "write", write)
    mocker.patch.object(lc.AIMConfig, "from_environment", return_value=SimpleNamespace(model_id=None, aim_id=None))
    return fake


def _config(servers, features=("adapters",), control=True):
    metadata = {"engine": "vllm", "features": list(features)}
    extra = {SERVER_CONTROL_KEY: servers} if control else {}
    return HarnessConfig(profile={"model_id": "org/base", "metadata": metadata}, extra=extra)


def _run(config, serving=True, autoload_timeout=1.0):
    results = lc.run_lora_checks(
        config, "http://unadapted", serving=serving, timeout=1.0, autoload_timeout=autoload_timeout
    )
    return {result.name: result for result in results}


def test_aliases_follow_the_names_the_engine_serves():
    config = SimpleNamespace(model_id="org/checkpoint", aim_id="org/container")

    assert lc.base_model_aliases({"model_id": "org/profile"}, config) == {"org/profile", "org/container"}
    assert lc.base_model_aliases({}, config) == {"org/checkpoint", "org/container"}
    assert lc.base_model_aliases({}, SimpleNamespace(model_id=None, aim_id="org/container")) == {"org/container"}


def test_full_adapters_run_every_phase(servers):
    results = _run(_config(servers))

    assert list(results) == list(lc.LORA_CHECKS)
    assert all(result.success and not result.skipped for result in results.values()), results
    assert [env["AIM_ADAPTER_MODE"] for env in servers.restarts] == ["static", "dynamic"]
    assert servers.restarts[1]["AIM_ADAPTER_REFRESH_INTERVAL"] == "5"
    assert servers.restarts[0]["AIM_ADAPTER_SOURCE"] != servers.restarts[1]["AIM_ADAPTER_SOURCE"]


def test_scale_only_stops_after_static(servers):
    results = _run(_config(servers, features=("adapters-scale-only",)))

    assert list(results) == list(lc.LORA_CHECKS)
    assert results[lc.LORA_STATIC].success and not results[lc.LORA_STATIC].skipped
    assert results[lc.LORA_DYNAMIC].skipped
    assert [env["AIM_ADAPTER_MODE"] for env in servers.restarts] == ["static"]


def test_no_adapter_feature_skips_every_check(servers):
    results = _run(_config(servers, features=()))

    assert list(results) == list(lc.LORA_CHECKS)
    assert all(result.skipped for result in results.values())
    assert servers.restarts == []


def test_external_service_skips_the_declared_checks(servers):
    results = _run(_config(servers, control=False))

    assert all(result.skipped for result in results.values())
    assert "restart" in results[lc.LORA_STATIC].detail
    assert servers.restarts == []


def test_unserving_primary_fails_without_restarting(servers):
    results = _run(_config(servers), serving=False)

    assert not any(result.success for result in results.values())
    assert servers.restarts == []


def test_unadapted_failure_stops_the_later_phases(servers):
    servers.models["http://unadapted"] = ["org/base", "already-loaded"]

    results = _run(_config(servers))

    assert not results[lc.LORA_STATIC].success
    assert "Not run" in results[lc.LORA_DYNAMIC].detail
    assert servers.restarts == []


def test_empty_unadapted_completion_fails(servers):
    servers.texts[("http://unadapted", "org/base")] = ""

    results = _run(_config(servers))

    assert "empty" in results[lc.LORA_STATIC].detail
    assert servers.restarts == []


def test_static_start_failure_still_runs_dynamic(servers):
    servers.fail_restart.add("static")

    results = _run(_config(servers))

    assert "exited with code 1" in results[lc.LORA_STATIC].detail
    assert results[lc.LORA_DYNAMIC].success and not results[lc.LORA_DYNAMIC].skipped


def test_later_phases_compare_against_the_saved_unadapted_completion(servers):
    servers.texts[("http://unadapted", "org/base")] = " from-unadapted"
    servers.texts[("http://static", "org/base")] = " from-later-base"
    for name in adapter_names(8):
        servers.texts[("http://static", name)] = " from-unadapted"
    servers.texts[("http://dynamic", "null-01")] = " drifted"

    results = _run(_config(servers))

    assert results[lc.LORA_STATIC].success
    assert not results[lc.LORA_DYNAMIC].success
    assert "' from-unadapted'" in results[lc.LORA_DYNAMIC].detail
    assert not any(model == "org/base" for url, model in servers.completions if url != "http://unadapted")


def test_static_serve_must_list_exactly_the_written_adapters(servers):
    servers.models["http://static"] = ["org/base", "null-01"]

    results = _run(_config(servers))

    assert not results[lc.LORA_STATIC].success
    assert "null-08" in results[lc.LORA_STATIC].detail


def test_burst_drift_that_matches_alone_is_a_warning(servers):
    servers.burst_texts[("http://static", "null-02")] = " drifted"

    results = _run(_config(servers))

    static = results[lc.LORA_STATIC]
    assert static.success
    assert len(static.warnings) == 1
    assert "' drifted'" in static.warnings[0]
    assert ("http://static", "null-02") in servers.completions
    assert ("http://static", "null-03") not in servers.completions


def test_burst_drift_that_persists_alone_fails(servers):
    servers.burst_texts[("http://static", "null-02")] = " drifted"
    servers.texts[("http://static", "null-02")] = " still wrong"

    results = _run(_config(servers))

    assert not results[lc.LORA_STATIC].success
    assert "' still wrong'" in results[lc.LORA_STATIC].detail


def test_empty_burst_completion_fails(servers):
    servers.burst_texts[("http://static", "null-05")] = ""

    results = _run(_config(servers))

    assert not results[lc.LORA_STATIC].success
    assert "null-05" in results[lc.LORA_STATIC].detail


def test_dynamic_adapter_that_never_loads_fails_autoload(servers, mocker):
    servers.models["http://dynamic"] = ["org/base"]
    mocker.patch.object(lc, "_AUTOLOAD_POLL_SECONDS", 0.0)

    results = _run(_config(servers), autoload_timeout=0.0)

    assert not results[lc.LORA_DYNAMIC].success
    assert "loaded within" in results[lc.LORA_DYNAMIC].detail
