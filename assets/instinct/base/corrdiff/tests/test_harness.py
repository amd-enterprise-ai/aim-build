# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Harness contract tests — import the real CorrDiffHarness, not a local twin."""

from unittest.mock import MagicMock

import pytest

pytest.importorskip("aim_runtime.harness")

import harness  # noqa: E402
import weather_forecast_harness as base  # noqa: E402

from aim_runtime.harness import (  # noqa: E402
    CheckResult,
    CheckResultType,
    CheckScope,
    HarnessConfig,
    ModelHarness,
)


def test_leaf_is_model_harness():
    assert issubclass(harness.CorrDiffHarness, ModelHarness)
    assert issubclass(harness.CorrDiffHarness, base.WeatherForecastHarness)


def test_list_checks_matches_catalog():
    names = {c.name for c in harness.CorrDiffHarness().list_checks()}
    assert names == {
        "accelerator_visible",
        "weights_resolvable",
        "service_health",
        "predict_smoke",
        "forecast_sanity",
        "sample_diagnostics",
        "latency",
        "t2m_rmse",
        "eval_vs_golden",
    }


def test_leaf_does_not_reimplement_base_flow():
    for name in ("validate", "benchmark", "evaluate", "run_predict_smoke", "check_forecast_sanity"):
        assert getattr(harness.CorrDiffHarness, name) is getattr(base.WeatherForecastHarness, name)


def test_smoke_request_and_envelope_expectations():
    h = harness.CorrDiffHarness()
    req = h.smoke_request()
    assert req.get("num_samples", 1) > 1
    assert "forecast_steps" not in req
    assert h.expected_dims() == ("time", "sample", "y", "x")
    assert h.expected_dim_sizes() == {"time": 1, "sample": req["num_samples"], "y": 448, "x": 448}
    assert base.WeatherForecastHarness.expected_dim_sizes(object()) == {}
    assert set(h.expected_variables()) == {"mrr", "t2m", "u10m", "v10m"}


def _smoke_payload(**dims):
    sizes = {"time": 1, "sample": 3, "y": 448, "x": 448}
    sizes.update(dims)
    return {"dims": sizes, "variables": ["mrr", "t2m", "u10m", "v10m"], "all_finite": True}


def test_forecast_sanity_rejects_wrong_grid_or_ensemble_size():
    h = harness.CorrDiffHarness()
    assert h.check_forecast_sanity(_smoke_payload()).success is True
    tiny = h.check_forecast_sanity(_smoke_payload(y=1, x=1))
    assert tiny.success is False
    assert "y=1" in tiny.detail and "x=1" in tiny.detail
    short = h.check_forecast_sanity(_smoke_payload(sample=1))
    assert short.success is False
    assert "sample=1" in short.detail


def _passing_prereq(_config):
    return [CheckResult("accelerator_visible", CheckResultType.PASS_FAIL, True, True, "ok")]


def test_validate_runtime_scope_does_not_start_server(monkeypatch):
    h = harness.CorrDiffHarness()
    monkeypatch.setattr(h, "prereq_checks", _passing_prereq)
    ensure = MagicMock()
    monkeypatch.setattr(h, "_ensure_server", ensure)
    result = h.validate(HarnessConfig(profile={}, check_scopes={CheckScope.RUNTIME}))
    assert result.success is True
    assert [c.name for c in result.checks] == ["accelerator_visible"]
    ensure.assert_not_called()


def test_validate_offline_scope_starts_server_and_forwards_timeout(monkeypatch):
    h = harness.CorrDiffHarness()
    monkeypatch.setattr(h, "prereq_checks", _passing_prereq)
    ensure = MagicMock(return_value=False)
    monkeypatch.setattr(h, "_ensure_server", ensure)
    monkeypatch.setattr(h, "health_check", lambda url, timeout_seconds=60: True)
    monkeypatch.setattr(h, "_stop_server", lambda: None)
    smoke = CheckResult("predict_smoke", CheckResultType.PASS_FAIL, True, True, "ok")
    seen = {}

    payload = _smoke_payload()
    payload["sample_diagnostics"] = {
        "axis_len": harness.SMOKE_NUM_SAMPLES,
        "members_distinct": True,
        "max_abs_pairwise_diff": 1.0,
    }

    def _smoke(url, timeout_seconds=1800):
        seen["timeout_seconds"] = timeout_seconds
        return smoke, payload

    monkeypatch.setattr(h, "run_predict_smoke", _smoke)
    result = h.validate(HarnessConfig(profile={}, check_scopes={CheckScope.OFFLINE}, timeout_seconds=42))
    ensure.assert_called_once()
    assert seen["timeout_seconds"] == 42
    assert [c.name for c in result.checks] == [
        "accelerator_visible",
        "service_health",
        "predict_smoke",
        "forecast_sanity",
        "sample_diagnostics",
    ]
    assert result.success is True


def test_sample_diagnostics_requires_distinct_members():
    h = harness.CorrDiffHarness()
    assert harness.SMOKE_NUM_SAMPLES == 3
    short = h.check_sample_diagnostics({"sample_diagnostics": {"axis_len": 2, "members_distinct": True}})
    assert short.success is False
    assert "axis_len=2 expected=3" in short.detail
    identical = h.check_sample_diagnostics(
        {
            "sample_diagnostics": {
                "axis_len": harness.SMOKE_NUM_SAMPLES,
                "members_distinct": False,
            }
        }
    )
    assert identical.success is False
    distinct = h.check_sample_diagnostics(
        {
            "sample_diagnostics": {
                "axis_len": harness.SMOKE_NUM_SAMPLES,
                "members_distinct": True,
                "max_abs_pairwise_diff": 0.5,
            }
        }
    )
    assert distinct.success is True
    assert h.check_sample_diagnostics({}).success is False


def test_health_check_polls_healthz(monkeypatch):
    h = harness.CorrDiffHarness()
    seen = []

    class _Resp:
        status = 200

        def __enter__(self):
            return self

        def __exit__(self, *_args):
            return False

    def _urlopen(req, timeout=5):
        seen.append(req.full_url)
        return _Resp()

    monkeypatch.setattr("weather_forecast_harness.urlopen", _urlopen)
    assert h.health_check("http://localhost:9", timeout_seconds=1) is True
    assert seen == ["http://localhost:9/healthz"]


def test_service_checks_are_offline():
    scopes = {c.name: c.scope for c in harness.CorrDiffHarness().list_checks()}
    assert scopes["accelerator_visible"] is CheckScope.RUNTIME
    assert scopes["service_health"] is CheckScope.OFFLINE
    assert scopes["predict_smoke"] is CheckScope.OFFLINE


def test_cpu_profile_skips_accelerator_visible(monkeypatch):
    h = harness.CorrDiffHarness()
    monkeypatch.setattr(
        h,
        "check_accelerator_visible",
        MagicMock(side_effect=AssertionError("GPU visibility must not run on CPU profiles")),
    )
    checks = h.prereq_checks(HarnessConfig(profile={"metadata": {"accelerator_type": "cpu"}}))
    acc = next(c for c in checks if c.name == "accelerator_visible")
    assert acc.skipped is True
    assert acc.success is True


def _isolate_weight_mounts(monkeypatch, tmp_path):
    monkeypatch.setenv("AIM_DATA_DIR", str(tmp_path / "data"))
    real_isfile = harness.os.path.isfile

    def _isfile(path):
        if path.startswith(("/workspace/data/weights", "/workspace/weights")):
            return False
        return real_isfile(path)

    monkeypatch.setattr(harness.os.path, "isfile", _isfile)


def test_weights_resolvable_skips_without_checkpoints_or_archive(tmp_path, monkeypatch):
    _isolate_weight_mounts(monkeypatch, tmp_path)
    partial = tmp_path / "partial"
    partial.mkdir()
    (partial / harness.CHECKPOINTS[0]).write_bytes(b"net")
    monkeypatch.setenv("CORRDIFF_WEIGHTS_DIR", str(partial))
    result = harness.CorrDiffHarness()._check_weights_resolvable()
    assert result.skipped is True
    assert "fetched from NGC at runtime" in result.detail
    assert harness.PACKAGE_ARCHIVE in result.detail


@pytest.mark.parametrize("names", [harness.CHECKPOINTS, (harness.PACKAGE_ARCHIVE,)])
def test_weights_resolvable_passes_with_checkpoints_or_archive(tmp_path, monkeypatch, names):
    _isolate_weight_mounts(monkeypatch, tmp_path)
    weights = tmp_path / "weights"
    weights.mkdir()
    for name in names:
        (weights / name).write_bytes(b"x")
    monkeypatch.setenv("CORRDIFF_WEIGHTS_DIR", str(weights))
    result = harness.CorrDiffHarness()._check_weights_resolvable()
    assert result.success is True
    assert result.skipped is False
    assert str(weights) in result.detail


def test_validate_does_not_start_server_when_prereq_fails(monkeypatch):
    h = harness.CorrDiffHarness()
    monkeypatch.setattr(
        h,
        "prereq_checks",
        lambda config: [
            CheckResult("accelerator_visible", CheckResultType.PASS_FAIL, False, False, "no gpu"),
        ],
    )
    ensure = MagicMock()
    monkeypatch.setattr(h, "_ensure_server", ensure)
    result = h.validate(HarnessConfig(profile={"metadata": {"accelerator_type": "gpu"}}))
    assert result.success is False
    assert result.summary == "Prerequisite checks failed"
    ensure.assert_not_called()
    serialized = result.to_dict()
    assert serialized["success"] is False


def test_service_url_honors_explicit_service_url():
    h = harness.CorrDiffHarness()
    cfg = HarnessConfig(profile={}, service_url="http://example.invalid:1234")
    assert h._service_url(cfg) == "http://example.invalid:1234"


def test_service_url_honors_config_port():
    h = harness.CorrDiffHarness()
    cfg = HarnessConfig(profile={"port": 9001})
    assert h._service_url(cfg) == "http://localhost:9001"


def test_service_url_defaults_to_the_harness_config_url(monkeypatch):
    monkeypatch.setenv("CORRDIFF_PORT", "9002")
    h = harness.CorrDiffHarness()
    cfg = HarnessConfig(profile={})
    assert h._service_url(cfg) == cfg.resolve_service_url() == "http://localhost:8000"


def test_ensure_server_leaves_a_remote_url_alone(monkeypatch):
    h = harness.CorrDiffHarness()
    monkeypatch.setattr(h, "health_check", lambda url, timeout_seconds=3: False)

    def fail_popen(*_args, **_kwargs):
        raise AssertionError("started a local server for a remote URL")

    monkeypatch.setattr("weather_forecast_harness.subprocess.Popen", fail_popen)
    assert h._ensure_server("http://example.invalid:3000", startup_timeout=5) is False


def test_ensure_server_binds_the_url_port(monkeypatch):
    h = harness.CorrDiffHarness()
    calls = []

    def health(url, timeout_seconds=3):
        calls.append((url, timeout_seconds))
        return len(calls) > 1

    popped = {}

    def fake_popen(cmd, env=None):
        popped["cmd"] = cmd
        return MagicMock(poll=lambda: 0)

    monkeypatch.setattr(h, "health_check", health)
    monkeypatch.setattr("weather_forecast_harness.subprocess.Popen", fake_popen)
    monkeypatch.setattr("weather_forecast_harness.atexit.register", lambda *_a, **_k: None)
    started = h._ensure_server("http://localhost:9001", startup_timeout=5)
    assert started is True
    assert "port=9001" in popped["cmd"]


def test_embedded_server_runs_with_the_profile_env_vars(monkeypatch):
    monkeypatch.setenv("CORRDIFF_NUMBER_OF_STEPS", "4")
    monkeypatch.setenv("CORRDIFF_SOLVER", "heun")
    h = harness.CorrDiffHarness()
    probes = []

    def health(url, timeout_seconds=60):
        probes.append(url)
        return len(probes) > 1

    popped = {}

    def fake_popen(cmd, env=None):
        popped["env"] = env
        return MagicMock(poll=lambda: 0)

    monkeypatch.setattr(h, "health_check", health)
    monkeypatch.setattr("weather_forecast_harness.subprocess.Popen", fake_popen)
    monkeypatch.setattr("weather_forecast_harness.atexit.register", lambda *_a, **_k: None)
    monkeypatch.setattr(h, "workload_request", lambda: {"synthetic": True})
    monkeypatch.setattr(h, "post_predict", lambda url, body, timeout_seconds=1800: b"{}")
    cfg = HarnessConfig(profile={"env_vars": {"CORRDIFF_NUMBER_OF_STEPS": 8}}, extra={"benchmark_n_requests": 1})
    assert h.benchmark(cfg).success is True
    assert popped["env"]["CORRDIFF_NUMBER_OF_STEPS"] == "8"
    assert popped["env"]["CORRDIFF_SOLVER"] == "heun"


def _offline_weights_check(h, monkeypatch, env_vars):
    monkeypatch.setattr(
        h,
        "check_accelerator_visible",
        lambda: CheckResult("accelerator_visible", CheckResultType.PASS_FAIL, True, True, "ok"),
    )
    monkeypatch.setattr(h, "_ensure_server", lambda url, startup_timeout=300: False)
    monkeypatch.setattr(h, "health_check", lambda url, timeout_seconds=60: False)
    result = h.validate(HarnessConfig(profile={"env_vars": env_vars}, check_scopes={CheckScope.OFFLINE}))
    return next(c for c in result.checks if c.name == "weights_resolvable")


def test_weights_check_reads_the_profile_before_the_environment(tmp_path, monkeypatch):
    _isolate_weight_mounts(monkeypatch, tmp_path)
    from_profile = tmp_path / "profile"
    from_env = tmp_path / "env"
    for root in (from_profile, from_env):
        root.mkdir()
        (root / harness.PACKAGE_ARCHIVE).write_bytes(b"x")
    monkeypatch.setenv("CORRDIFF_WEIGHTS_DIR", str(from_env))
    check = _offline_weights_check(harness.CorrDiffHarness(), monkeypatch, {"CORRDIFF_WEIGHTS_DIR": str(from_profile)})
    assert check.success is True
    assert check.detail == "weights source: " + str(from_profile / harness.PACKAGE_ARCHIVE)


def test_weights_check_falls_back_to_the_environment(tmp_path, monkeypatch):
    _isolate_weight_mounts(monkeypatch, tmp_path)
    from_env = tmp_path / "env"
    from_env.mkdir()
    (from_env / harness.PACKAGE_ARCHIVE).write_bytes(b"x")
    monkeypatch.setenv("CORRDIFF_WEIGHTS_DIR", str(from_env))
    check = _offline_weights_check(harness.CorrDiffHarness(), monkeypatch, {"CORRDIFF_SOLVER": "euler"})
    assert check.success is True
    assert check.detail == "weights source: " + str(from_env / harness.PACKAGE_ARCHIVE)


def test_health_check_uses_monotonic_deadline(monkeypatch):
    clock = {"t": 0.0}
    seen = []

    def monotonic():
        return clock["t"]

    def urlopen(req, timeout=5):
        seen.append(timeout)
        clock["t"] += 0.4
        raise OSError("down")

    def sleep(seconds):
        clock["t"] += seconds

    monkeypatch.setattr("weather_forecast_harness.time.monotonic", monotonic)
    monkeypatch.setattr("weather_forecast_harness.time.sleep", sleep)
    monkeypatch.setattr("weather_forecast_harness.urlopen", urlopen)
    assert harness.CorrDiffHarness().health_check("http://localhost:9", timeout_seconds=1) is False
    assert seen
    assert all(timeout <= 1 for timeout in seen)
    assert clock["t"] >= 1


def test_default_bench_requests_is_three():
    assert harness.CorrDiffHarness.DEFAULT_BENCH_REQUESTS == 3


def test_benchmark_forwards_request_timeout(monkeypatch):
    h = harness.CorrDiffHarness()
    seen = []
    monkeypatch.setattr(h, "_ensure_server", lambda url, startup_timeout=300: False)
    monkeypatch.setattr(h, "health_check", lambda url, timeout_seconds=60: True)
    monkeypatch.setattr(h, "workload_request", lambda: {"synthetic": True})
    monkeypatch.setattr(h, "_stop_server", lambda: None)

    def _post(url, body, timeout_seconds=1800):
        seen.append(timeout_seconds)
        return b"{}"

    monkeypatch.setattr(h, "post_predict", _post)
    result = h.benchmark(HarnessConfig(profile={}, timeout_seconds=42, extra={"benchmark_n_requests": 1}))
    assert seen == [42]
    assert result.success is True


def test_leaf_overrides_workload_and_run_evaluate_only():
    assert harness.CorrDiffHarness.workload_request is not base.WeatherForecastHarness.workload_request
    assert harness.CorrDiffHarness.run_evaluate is not base.WeatherForecastHarness.run_evaluate


def test_compare_to_golden_pass_and_fail():
    golden = {
        "metrics": {"t2m_rmse": 0.96, "u10m_rmse": 1.10, "v10m_rmse": 1.13},
        "abs_tolerance": {"t2m_rmse": 0.25, "u10m_rmse": 0.30, "v10m_rmse": 0.30},
    }
    ok, ratio, detail = harness.compare_to_golden(
        {"t2m_rmse": 0.96, "u10m_rmse": 1.10, "v10m_rmse": 1.13},
        golden,
    )
    assert ok is True
    assert ratio == pytest.approx(1.0)
    assert "ok" in detail

    ok, ratio, _ = harness.compare_to_golden(
        {"t2m_rmse": 2.0, "u10m_rmse": 1.10, "v10m_rmse": 1.13},
        golden,
    )
    assert ok is False
    assert ratio > 1.0


def _write_fixture_dir(tmp_path):
    (tmp_path / harness.INPUT_NAME).write_bytes(b"coarse")
    (tmp_path / harness.TRUTH_NAME).write_bytes(b"truth")
    (tmp_path / harness.MANIFEST_NAME).write_text('{"init_time": "2026-09-22T00:00:00"}')
    return tmp_path


def test_workload_request_encodes_baked_netcdfs(tmp_path, monkeypatch):
    root = _write_fixture_dir(tmp_path)
    monkeypatch.setenv("CORRDIFF_BENCHMARKS_DIR", str(root))
    req = harness.CorrDiffHarness().workload_request()
    assert req["synthetic"] is False
    assert req["num_samples"] == 2
    assert "forecast_steps" not in req
    assert req["init_time"] == "2026-09-22T00:00:00"
    assert req["input_netcdf_b64"]
    assert "conditioning_netcdf_b64" not in req


def test_workload_request_keeps_default_init_time_on_bad_manifest(tmp_path, monkeypatch):
    root = _write_fixture_dir(tmp_path)
    (root / harness.MANIFEST_NAME).write_text("{not json")
    monkeypatch.setenv("CORRDIFF_BENCHMARKS_DIR", str(root))
    req = harness.CorrDiffHarness().workload_request()
    assert req["init_time"] == "2026-09-22T00:00:00"


def test_workload_request_raises_without_fixtures(tmp_path, monkeypatch):
    monkeypatch.setenv("CORRDIFF_BENCHMARKS_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="baked fixtures missing"):
        harness.CorrDiffHarness().workload_request()


def test_run_evaluate_skips_without_fixtures(tmp_path, monkeypatch):
    monkeypatch.setenv("CORRDIFF_BENCHMARKS_DIR", str(tmp_path))
    result = harness.CorrDiffHarness().run_evaluate(
        "http://localhost:8000",
        HarnessConfig(profile={"metadata": {"accelerator_type": "gpu"}}),
    )
    assert result.success is True
    assert all(c.skipped for c in result.checks)
    serialized = result.to_dict()
    assert serialized["success"] is True


def test_run_evaluate_skips_cpu_profile(tmp_path, monkeypatch):
    root = _write_fixture_dir(tmp_path)
    monkeypatch.setenv("CORRDIFF_BENCHMARKS_DIR", str(root))
    result = harness.CorrDiffHarness().run_evaluate(
        "http://localhost:8000",
        HarnessConfig(profile={"metadata": {"accelerator_type": "cpu"}}),
    )
    assert result.success is True
    assert all(c.skipped for c in result.checks)


def test_evaluate_skips_before_starting_the_service(tmp_path, monkeypatch):
    monkeypatch.setenv("CORRDIFF_BENCHMARKS_DIR", str(tmp_path))
    h = harness.CorrDiffHarness()

    def _start(*_args, **_kwargs):
        raise AssertionError("evaluate started the service")

    monkeypatch.setattr(h, "_ensure_server", _start)
    missing = h.evaluate(HarnessConfig(profile={"metadata": {"accelerator_type": "gpu"}}))
    assert missing.success is True
    assert all(c.skipped for c in missing.checks)

    root = _write_fixture_dir(tmp_path)
    monkeypatch.setenv("CORRDIFF_BENCHMARKS_DIR", str(root))
    cpu = h.evaluate(HarnessConfig(profile={"metadata": {"accelerator_type": "cpu"}}))
    assert cpu.success is True
    assert all(c.skipped for c in cpu.checks)


class _FakeMetrics:
    def __init__(self, live):
        self.live = live

    def load_forecast(self, path, variables=None):
        return {v: [[0.0]] for v in (variables or [])}

    def compare_forecasts(self, candidate, reference, variables=None):
        return {v: {"rmse": self.live["%s_rmse" % v], "crps": 0.1} for v in variables}


def test_run_evaluate_pass_and_fail_vs_golden(tmp_path, monkeypatch):
    root = _write_fixture_dir(tmp_path)
    monkeypatch.setenv("CORRDIFF_BENCHMARKS_DIR", str(root))
    golden_path = tmp_path / "golden_rmse.json"
    golden_path.write_text(
        '{"metrics": {"t2m_rmse": 0.96, "u10m_rmse": 1.10, "v10m_rmse": 1.13},'
        ' "abs_tolerance": {"t2m_rmse": 0.25, "u10m_rmse": 0.30, "v10m_rmse": 0.30}}'
    )
    monkeypatch.setenv("CORRDIFF_GOLDEN_RMSE", str(golden_path))
    h = harness.CorrDiffHarness()
    seen = []

    def _post(url, body, timeout_seconds=1800):
        seen.append(timeout_seconds)
        return b'{"output_path": "/tmp/forecast.nc", "all_finite": true}'

    monkeypatch.setattr(h, "post_predict", _post)
    cfg = HarnessConfig(profile={"metadata": {"accelerator_type": "gpu"}}, timeout_seconds=42)

    import sys

    monkeypatch.setitem(sys.modules, "metrics", _FakeMetrics({"t2m_rmse": 0.96, "u10m_rmse": 1.10, "v10m_rmse": 1.13}))
    passed = h.run_evaluate("http://localhost:8000", cfg)
    assert passed.success is True
    names = {c.name: c for c in passed.checks}
    assert names["t2m_rmse"].value == pytest.approx(0.96)
    assert names["eval_vs_golden"].success is True
    serialized = passed.to_dict()
    assert serialized["metrics"]["t2m_rmse_k"] == pytest.approx(0.96)
    assert serialized["metrics"]["t2m_crps"] == pytest.approx(0.1)
    assert seen == [42]

    monkeypatch.setitem(sys.modules, "metrics", _FakeMetrics({"t2m_rmse": 5.0, "u10m_rmse": 1.10, "v10m_rmse": 1.13}))
    failed = h.run_evaluate("http://localhost:8000", cfg)
    assert failed.success is False
    gate = next(c for c in failed.checks if c.name == "eval_vs_golden")
    assert gate.success is False
    assert failed.to_dict()["success"] is False
