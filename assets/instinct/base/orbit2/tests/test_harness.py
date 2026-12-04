# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Harness leaf contract — synthetic validate, real ERA5 workload, golden evaluate."""

import importlib.util
import pathlib
from unittest.mock import MagicMock

import pytest

pytest.importorskip("aim_runtime")

from aim_runtime.harness import CheckResult, CheckResultType, CheckScope, HarnessConfig  # noqa: E402

_HARNESS_PATH = pathlib.Path(__file__).parents[1] / "src/harness.py"


def _load_harness():
    """Load this asset's ``src/harness.py`` under a name of its own.

    Every AIM calls its harness ``harness.py`` and the whole suite runs in one
    pytest process, so a bare ``import harness`` binds whichever asset's src
    directory happens to sit earliest on ``sys.path`` — not necessarily this
    one. Loading from an explicit path keeps the tests pinned to this asset.
    """
    spec = importlib.util.spec_from_file_location("_orbit2_harness", _HARNESS_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


harness = _load_harness()
base = __import__("weather_forecast_harness")


def test_leaf_subclasses_base_and_declares_seams():
    assert issubclass(harness.Orbit2Harness, base.WeatherForecastHarness)

    h = harness.Orbit2Harness()
    assert h.ENV_PREFIX == "ORBIT2"
    req = h.smoke_request()
    assert req == {"synthetic": True}
    assert h.expected_dims() == ("lat", "lon")
    assert h.expected_variables() == ("total_precipitation_24hr",)


@pytest.mark.parametrize(
    "res_deg, sizes",
    [(None, {"lat": 2880, "lon": 5760}), ("0.25", {"lat": 2880, "lon": 5760}), ("1.0", {"lat": 720, "lon": 1440})],
)
def test_expected_dim_sizes_follow_the_served_input_resolution(monkeypatch, res_deg, sizes):
    if res_deg is None:
        monkeypatch.delenv("ORBIT2_INPUT_RES_DEG", raising=False)
    else:
        monkeypatch.setenv("ORBIT2_INPUT_RES_DEG", res_deg)
    assert harness.Orbit2Harness().expected_dim_sizes() == sizes


@pytest.mark.parametrize("res_deg", ["coarse", "0"])
def test_expected_dim_sizes_fall_back_to_names_only_on_a_bad_resolution(monkeypatch, res_deg):
    monkeypatch.setenv("ORBIT2_INPUT_RES_DEG", res_deg)
    assert harness.Orbit2Harness().expected_dim_sizes() == {}
    assert base.WeatherForecastHarness.expected_dim_sizes(object()) == {}


def _smoke_payload(**dims):
    sizes = {"lat": 2880, "lon": 5760}
    sizes.update(dims)
    return {"dims": sizes, "variables": ["total_precipitation_24hr"], "all_finite": True}


@pytest.mark.parametrize(
    "environ, env_vars",
    [
        (None, {"ORBIT2_INPUT_RES_DEG": "1.0"}),
        ("0.25", {"ORBIT2_INPUT_RES_DEG": "1.0"}),
        ("1.0", {"ORBIT2_COMPILE": "0"}),
    ],
    ids=["profile-only", "profile-over-environment", "environment-fallback"],
)
def test_cpu_validate_expects_the_grid_the_server_runs(tmp_path, monkeypatch, environ, env_vars):
    if environ is None:
        monkeypatch.delenv("ORBIT2_INPUT_RES_DEG", raising=False)
    else:
        monkeypatch.setenv("ORBIT2_INPUT_RES_DEG", environ)
    monkeypatch.delenv("ORBIT2_WEIGHTS_DIR", raising=False)
    monkeypatch.setenv("AIM_DATA_DIR", str(tmp_path))
    h = harness.Orbit2Harness()
    monkeypatch.setattr(h, "_ensure_server", lambda url, startup_timeout=300: False)
    monkeypatch.setattr(h, "health_check", lambda url, timeout_seconds=60: True)
    smoke = CheckResult("predict_smoke", CheckResultType.PASS_FAIL, True, True, "ok")
    monkeypatch.setattr(
        h, "run_predict_smoke", lambda url, timeout_seconds=1800: (smoke, _smoke_payload(lat=720, lon=1440))
    )
    profile = {"metadata": {"accelerator_type": "cpu"}, "env_vars": env_vars}
    result = h.validate(HarnessConfig(profile=profile, check_scopes={CheckScope.RUNTIME, CheckScope.OFFLINE}))
    sanity = next(c for c in result.checks if c.name == "forecast_sanity")
    assert sanity.success is True, sanity.detail
    assert result.success is True


def test_forecast_sanity_rejects_a_wrong_grid(monkeypatch):
    monkeypatch.delenv("ORBIT2_INPUT_RES_DEG", raising=False)
    h = harness.Orbit2Harness()
    assert h.check_forecast_sanity(_smoke_payload()).success is True
    coarse = h.check_forecast_sanity(_smoke_payload(lat=720, lon=1440))
    assert coarse.success is False
    assert "lat=720" in coarse.detail and "lon=1440" in coarse.detail


def test_health_check_polls_healthz(monkeypatch):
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
    assert harness.Orbit2Harness().health_check("http://localhost:9", timeout_seconds=1) is True
    assert seen == ["http://localhost:9/healthz"]


def _passing_prereq(_config):
    return [CheckResult("accelerator_visible", CheckResultType.PASS_FAIL, True, True, "ok")]


def test_validate_offline_scope_starts_server_and_forwards_timeout(monkeypatch):
    monkeypatch.delenv("ORBIT2_INPUT_RES_DEG", raising=False)
    h = harness.Orbit2Harness()
    monkeypatch.setattr(h, "prereq_checks", _passing_prereq)
    ensure = MagicMock(return_value=False)
    monkeypatch.setattr(h, "_ensure_server", ensure)
    monkeypatch.setattr(h, "health_check", lambda url, timeout_seconds=60: True)
    smoke = CheckResult("predict_smoke", CheckResultType.PASS_FAIL, True, True, "ok")
    seen = {}

    def _smoke(url, timeout_seconds=1800):
        seen["timeout_seconds"] = timeout_seconds
        return smoke, _smoke_payload()

    monkeypatch.setattr(h, "run_predict_smoke", _smoke)
    result = h.validate(HarnessConfig(profile={}, check_scopes={CheckScope.OFFLINE}, timeout_seconds=42))
    ensure.assert_called_once()
    assert seen["timeout_seconds"] == 42
    assert [c.name for c in result.checks] == [
        "accelerator_visible",
        "service_health",
        "predict_smoke",
        "forecast_sanity",
    ]
    assert result.success is True


def test_benchmark_forwards_request_timeout(monkeypatch):
    h = harness.Orbit2Harness()
    seen = []
    monkeypatch.setattr(h, "_ensure_server", lambda url, startup_timeout=300: False)
    monkeypatch.setattr(h, "health_check", lambda url, timeout_seconds=60: True)
    monkeypatch.setattr(h, "workload_request", lambda: {"synthetic": True})

    def _post(url, body, timeout_seconds=1800):
        seen.append(timeout_seconds)
        return b"{}"

    monkeypatch.setattr(h, "post_predict", _post)
    result = h.benchmark(HarnessConfig(profile={}, timeout_seconds=42, extra={"benchmark_n_requests": 1}))
    assert seen == [42]
    assert result.success is True


def test_leaf_does_not_reimplement_the_shared_flow():
    for inherited in (
        "validate",
        "benchmark",
        "evaluate",
        "health_check",
        "run_predict_smoke",
        "check_forecast_sanity",
    ):
        assert getattr(harness.Orbit2Harness, inherited) is getattr(base.WeatherForecastHarness, inherited), (
            "leaf must not override " + inherited
        )


def test_leaf_overrides_workload_and_run_evaluate_only():
    assert harness.Orbit2Harness.workload_request is not base.WeatherForecastHarness.workload_request
    assert harness.Orbit2Harness.run_evaluate is not base.WeatherForecastHarness.run_evaluate


def test_check_list_covers_http_mode():
    from aim_runtime.harness import CheckResultType, CheckScope

    names = [c.name for c in harness.Orbit2Harness.CHECKS]
    assert "service_health" in names
    assert "predict_smoke" in names
    assert "tp24_rmse" in names
    assert "eval_vs_golden" in names
    runtime = [c.name for c in harness.Orbit2Harness.CHECKS if c.scope == CheckScope.RUNTIME]
    assert "accelerator_visible" in runtime
    assert "service_health" not in runtime
    assert "predict_smoke" not in runtime
    offline = [c.name for c in harness.Orbit2Harness.CHECKS if c.scope == CheckScope.OFFLINE]
    assert {"service_health", "predict_smoke", "forecast_sanity"} <= set(offline)
    latency = next(c for c in harness.Orbit2Harness.CHECKS if c.name == "latency")
    assert latency.result_type == CheckResultType.SCORE


def test_default_bench_requests_is_three():
    assert harness.Orbit2Harness.DEFAULT_BENCH_REQUESTS == 3


def test_weights_check_reports_a_source_without_downloading(tmp_path, monkeypatch):
    h = harness.Orbit2Harness()
    monkeypatch.delenv("ORBIT2_WEIGHTS_DIR", raising=False)
    monkeypatch.setenv("AIM_DATA_DIR", str(tmp_path))
    result = h._check_weights_resolvable()
    assert result.skipped is True
    assert "jychoi-hpc/ORBIT-2" in result.detail

    mounted = tmp_path / "weights"
    mounted.mkdir()
    monkeypatch.setenv("ORBIT2_WEIGHTS_DIR", str(mounted))
    empty = h._check_weights_resolvable()
    assert empty.skipped is True
    assert "global_9.5m_precipitation.ckpt" in empty.detail

    (mounted / harness.CHECKPOINT_BASENAMES[0]).write_bytes(b"ckpt")
    partial = h._check_weights_resolvable()
    assert partial.skipped is True
    assert "normalize_mean.npz" in partial.detail
    assert "land_sea_mask_0.25deg.npy" in partial.detail

    for name in harness.WEIGHT_COMPANIONS:
        (mounted / name).write_bytes(b"x")
    present = h._check_weights_resolvable()
    assert present.skipped is False
    assert present.success is True
    assert str(mounted) in present.detail
    assert "global_9.5m_precipitation.ckpt" in present.detail

    other = tmp_path / "other"
    other.mkdir()
    (other / "global_126m_precipitation.ckpt").write_bytes(b"ckpt")
    for name in harness.WEIGHT_COMPANIONS:
        (other / name).write_bytes(b"x")
    monkeypatch.setenv("ORBIT2_WEIGHTS_DIR", str(other))
    monkeypatch.setenv("AIM_DATA_DIR", str(tmp_path / "no-data"))
    wrong = h._check_weights_resolvable()
    assert wrong.skipped is True
    assert "global_126m_precipitation.ckpt" in wrong.detail
    assert "needs global_9.5m_precipitation.ckpt" in wrong.detail


def test_weights_check_reports_the_mount_the_engine_loads(tmp_path, monkeypatch):
    h = harness.Orbit2Harness()
    partial = tmp_path / "partial"
    partial.mkdir()
    (partial / harness.CHECKPOINT_BASENAMES[0]).write_bytes(b"ckpt")
    complete = tmp_path / "weights"
    complete.mkdir()
    (complete / harness.CHECKPOINT_BASENAMES[0]).write_bytes(b"ckpt")
    for name in harness.WEIGHT_COMPANIONS:
        (complete / name).write_bytes(b"x")
    monkeypatch.setenv("ORBIT2_WEIGHTS_DIR", str(partial))
    monkeypatch.setenv("AIM_DATA_DIR", str(tmp_path))
    result = h._check_weights_resolvable()
    assert result.skipped is False
    assert result.success is True
    assert str(complete) in result.detail


def test_weights_check_reads_the_profile_before_the_environment(tmp_path, monkeypatch):
    from_profile = tmp_path / "profile"
    from_env = tmp_path / "env"
    for root in (from_profile, from_env):
        root.mkdir()
        (root / harness.CHECKPOINT_FILES["126m"]).write_bytes(b"ckpt")
        for name in harness.WEIGHT_COMPANIONS:
            (root / name).write_bytes(b"x")
    monkeypatch.setenv("ORBIT2_WEIGHTS_DIR", str(from_env))
    monkeypatch.setenv("AIM_DATA_DIR", str(tmp_path / "no-data"))
    monkeypatch.delenv("ORBIT2_CHECKPOINT", raising=False)
    h = harness.Orbit2Harness()
    monkeypatch.setattr(h, "check_accelerator_visible", lambda: _passing_prereq(None)[0])
    monkeypatch.setattr(h, "_ensure_server", lambda url, startup_timeout=300: False)
    monkeypatch.setattr(h, "health_check", lambda url, timeout_seconds=60: False)
    env_vars = {"ORBIT2_WEIGHTS_DIR": str(from_profile), "ORBIT2_CHECKPOINT": "126m"}
    result = h.validate(HarnessConfig(profile={"env_vars": env_vars}, check_scopes={CheckScope.OFFLINE}))
    check = next(c for c in result.checks if c.name == "weights_resolvable")
    assert check.success is True
    assert check.skipped is False
    assert check.detail == "weights source: %s (global_126m_precipitation.ckpt)" % from_profile


def test_validate_stops_before_server_start_when_prerequisite_fails(monkeypatch):
    h = harness.Orbit2Harness()
    monkeypatch.setattr(
        h,
        "prereq_checks",
        lambda config: [
            CheckResult("accelerator_visible", CheckResultType.PASS_FAIL, False, False, "no GPU"),
        ],
    )
    ensure = MagicMock()
    monkeypatch.setattr(h, "_ensure_server", ensure)
    result = h.validate(HarnessConfig(profile={"metadata": {"accelerator_type": "gpu"}}))
    assert result.success is False
    assert result.summary == "Prerequisite checks failed"
    ensure.assert_not_called()


def test_validate_runtime_only_does_not_start_server(monkeypatch):
    h = harness.Orbit2Harness()
    monkeypatch.setattr(
        h,
        "prereq_checks",
        lambda config: [
            CheckResult("accelerator_visible", CheckResultType.PASS_FAIL, True, True, "ok"),
        ],
    )
    ensure = MagicMock()
    monkeypatch.setattr(h, "_ensure_server", ensure)
    result = h.validate(
        HarnessConfig(
            profile={"metadata": {"accelerator_type": "gpu"}},
            check_scopes={CheckScope.RUNTIME},
        )
    )
    ensure.assert_not_called()
    assert result.success is True


def test_ensure_server_leaves_a_remote_url_alone(monkeypatch):
    h = harness.Orbit2Harness()
    monkeypatch.setattr(h, "health_check", lambda url, timeout_seconds=3: False)

    def fail_popen(*_args, **_kwargs):
        raise AssertionError("started a local server for a remote URL")

    monkeypatch.setattr("weather_forecast_harness.subprocess.Popen", fail_popen)
    assert h._ensure_server("http://example.invalid:3000", startup_timeout=5) is False


def test_ensure_server_binds_the_url_port(monkeypatch):
    h = harness.Orbit2Harness()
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
    monkeypatch.setenv("ORBIT2_INPUT_RES_DEG", "0.25")
    monkeypatch.setenv("ORBIT2_COMPILE", "1")
    h = harness.Orbit2Harness()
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
    cfg = HarnessConfig(profile={"env_vars": {"ORBIT2_INPUT_RES_DEG": 1.0}}, extra={"benchmark_n_requests": 1})
    assert h.benchmark(cfg).success is True
    assert popped["env"]["ORBIT2_INPUT_RES_DEG"] == "1.0"
    assert popped["env"]["ORBIT2_COMPILE"] == "1"


def test_service_url_honors_explicit_url():
    cfg = HarnessConfig(profile={}, service_url="http://example.invalid:1234")
    assert harness.Orbit2Harness()._service_url(cfg) == "http://example.invalid:1234"


def test_service_url_honors_profile_port():
    cfg = HarnessConfig(profile={"port": 9001})
    assert harness.Orbit2Harness()._service_url(cfg) == "http://localhost:9001"


def test_service_url_defaults_to_the_harness_config_url(monkeypatch):
    monkeypatch.setenv("ORBIT2_PORT", "9002")
    cfg = HarnessConfig(profile={})
    assert harness.Orbit2Harness()._service_url(cfg) == cfg.resolve_service_url() == "http://localhost:8000"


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
    assert harness.Orbit2Harness().health_check("http://localhost:9", timeout_seconds=1) is False
    assert seen
    assert all(timeout <= 1 for timeout in seen)
    assert clock["t"] >= 1


def test_compare_to_golden_pass_and_fail():
    golden = {"metrics": {"tp24_rmse": 0.01}, "abs_tolerance": {"tp24_rmse": 0.05}}
    ok, ratio, detail = harness.compare_to_golden({"tp24_rmse": 0.01}, golden)
    assert ok is True
    assert ratio == pytest.approx(1.0)
    assert "ok" in detail

    ok, ratio, _ = harness.compare_to_golden({"tp24_rmse": 1.0}, golden)
    assert ok is False
    assert ratio > 1.0

    zero = {"metrics": {"tp24_rmse": 0.0}, "abs_tolerance": {"tp24_rmse": 0.05}}
    ok, ratio, _ = harness.compare_to_golden({"tp24_rmse": 0.0}, zero)
    assert ok is True
    assert ratio == pytest.approx(0.0)
    ok, ratio, _ = harness.compare_to_golden({"tp24_rmse": 0.06}, zero)
    assert ok is False
    assert ratio == pytest.approx(0.06 / 0.05)


def _write_fixture_dir(tmp_path):
    (tmp_path / harness.INPUT_NAME).write_bytes(b"era5")
    return tmp_path


def _field():
    import numpy as np

    return np.arange(32, dtype="float64").reshape(4, 8) / 10.0


def _use_reference(monkeypatch, tmp_path, field=None):
    """Point the harness at a small reference built from ``field`` (absent when None)."""
    path = tmp_path / "reference" / harness.REFERENCE_NAME
    if field is not None:
        np = pytest.importorskip("numpy")
        reference = harness.orbit2_reference
        document = {
            "grid": list(np.shape(field)),
            "block": 2,
            "crop_half_size": 1,
            "crop_centers": [[2, 4]],
            "decimals": 3,
        }
        document.update(reference.reduce_field(field, block=2, crop_half=1, crop_centers=[(2, 4)]))
        path.parent.mkdir()
        path.write_text(reference.dumps(document))
    monkeypatch.setattr(harness.Orbit2Harness, "_reference_path", lambda self: path)
    return path


def test_workload_request_encodes_baked_netcdf(tmp_path, monkeypatch):
    root = _write_fixture_dir(tmp_path)
    monkeypatch.setenv("ORBIT2_BENCHMARKS_DIR", str(root))
    req = harness.Orbit2Harness().workload_request()
    assert req["synthetic"] is False
    assert req["input_netcdf_b64"]


def test_workload_request_raises_without_fixtures(tmp_path, monkeypatch):
    monkeypatch.setenv("ORBIT2_BENCHMARKS_DIR", str(tmp_path))
    with pytest.raises(FileNotFoundError, match="baked fixtures missing"):
        harness.Orbit2Harness().workload_request()


def test_run_evaluate_returns_failed_checks_when_scoring_raises(tmp_path, monkeypatch):
    root = _write_fixture_dir(tmp_path)
    monkeypatch.setenv("ORBIT2_BENCHMARKS_DIR", str(root))
    _use_reference(monkeypatch, tmp_path, _field())
    h = harness.Orbit2Harness()
    monkeypatch.setattr(
        h,
        "post_predict",
        lambda url, body, timeout_seconds=1800: b'{"output_path": "/tmp/missing.nc"}',
    )

    class _Boom:
        def load_forecast(self, path, variables=None):
            raise FileNotFoundError("pruned: %s" % path)

    import sys

    monkeypatch.setitem(sys.modules, "metrics", _Boom())
    result = h.run_evaluate(
        "http://localhost:8000",
        HarnessConfig(profile={"metadata": {"accelerator_type": "gpu"}}),
    )
    assert result.success is False
    assert result.summary == "orbit2 evaluation: scoring failed"
    assert [c.name for c in result.checks] == ["tp24_rmse", "eval_vs_golden"]
    assert all(not c.skipped and c.value is None for c in result.checks)
    assert "pruned" in result.checks[0].detail


def test_run_evaluate_fails_without_fixtures(tmp_path, monkeypatch):
    monkeypatch.setenv("ORBIT2_BENCHMARKS_DIR", str(tmp_path))
    _use_reference(monkeypatch, tmp_path)
    result = harness.Orbit2Harness().run_evaluate(
        "http://localhost:8000",
        HarnessConfig(profile={"metadata": {"accelerator_type": "gpu"}}),
    )
    assert result.success is False
    assert not any(c.skipped for c in result.checks)
    assert harness.INPUT_NAME in result.checks[0].detail
    assert harness.REFERENCE_NAME in result.checks[0].detail
    serialized = result.to_dict()
    assert serialized["success"] is False


def test_run_evaluate_fails_without_the_committed_reference(tmp_path, monkeypatch):
    root = _write_fixture_dir(tmp_path)
    monkeypatch.setenv("ORBIT2_BENCHMARKS_DIR", str(root))
    _use_reference(monkeypatch, tmp_path)
    result = harness.Orbit2Harness().run_evaluate(
        "http://localhost:8000",
        HarnessConfig(profile={"metadata": {"accelerator_type": "gpu"}}),
    )
    assert result.success is False
    assert harness.REFERENCE_NAME in result.checks[0].detail
    assert harness.INPUT_NAME not in result.checks[0].detail


def test_the_committed_reference_sits_next_to_the_harness():
    assert harness.Orbit2Harness()._reference_path() == _HARNESS_PATH.parent / harness.REFERENCE_NAME
    assert (_HARNESS_PATH.parent / harness.REFERENCE_NAME).is_file()


def test_run_evaluate_skips_cpu_profile(tmp_path, monkeypatch):
    root = _write_fixture_dir(tmp_path)
    monkeypatch.setenv("ORBIT2_BENCHMARKS_DIR", str(root))
    result = harness.Orbit2Harness().run_evaluate(
        "http://localhost:8000",
        HarnessConfig(profile={"metadata": {"accelerator_type": "cpu"}}),
    )
    assert result.success is True
    assert all(c.skipped for c in result.checks)


def test_evaluate_decides_before_starting_the_service(tmp_path, monkeypatch):
    monkeypatch.setenv("ORBIT2_BENCHMARKS_DIR", str(tmp_path))
    _use_reference(monkeypatch, tmp_path)
    h = harness.Orbit2Harness()

    def _start(*_args, **_kwargs):
        raise AssertionError("evaluate started the service")

    monkeypatch.setattr(h, "_ensure_server", _start)
    missing = h.evaluate(HarnessConfig(profile={"metadata": {"accelerator_type": "gpu"}}))
    assert missing.success is False
    assert harness.INPUT_NAME in missing.checks[0].detail

    root = _write_fixture_dir(tmp_path)
    monkeypatch.setenv("ORBIT2_BENCHMARKS_DIR", str(root))
    cpu = h.evaluate(HarnessConfig(profile={"metadata": {"accelerator_type": "cpu"}}))
    assert cpu.success is True
    assert all(c.skipped for c in cpu.checks)


@pytest.mark.parametrize("source", ["profile", "environment"])
def test_evaluate_skips_a_checkpoint_the_reference_was_not_captured_with(tmp_path, monkeypatch, source):
    root = _write_fixture_dir(tmp_path)
    monkeypatch.setenv("ORBIT2_BENCHMARKS_DIR", str(root))
    env_vars = {}
    if source == "profile":
        monkeypatch.delenv("ORBIT2_CHECKPOINT", raising=False)
        env_vars["ORBIT2_CHECKPOINT"] = "126m"
    else:
        monkeypatch.setenv("ORBIT2_CHECKPOINT", "126m")
    h = harness.Orbit2Harness()

    def _start(*_args, **_kwargs):
        raise AssertionError("evaluate started the service")

    monkeypatch.setattr(h, "_ensure_server", _start)
    result = h.evaluate(HarnessConfig(profile={"metadata": {"accelerator_type": "gpu"}, "env_vars": env_vars}))
    assert result.success is True
    assert [c.name for c in result.checks] == ["tp24_rmse", "eval_vs_golden"]
    assert all(c.skipped for c in result.checks)
    assert "ORBIT2_CHECKPOINT=126m" in result.checks[0].detail
    assert "captured with the 9.5m checkpoint" in result.checks[0].detail


def test_evaluate_starts_the_service_when_the_profile_checkpoint_matches(tmp_path, monkeypatch):
    root = _write_fixture_dir(tmp_path)
    monkeypatch.setenv("ORBIT2_BENCHMARKS_DIR", str(root))
    monkeypatch.setenv("ORBIT2_CHECKPOINT", "126m")
    h = harness.Orbit2Harness()
    started = []
    monkeypatch.setattr(h, "_ensure_server", lambda url, startup_timeout=300: started.append(url) or False)
    monkeypatch.setattr(h, "health_check", lambda url, timeout_seconds=60: False)
    profile = {"metadata": {"accelerator_type": "gpu"}, "env_vars": {"ORBIT2_CHECKPOINT": "9.5m"}}
    result = h.evaluate(HarnessConfig(profile=profile))
    assert started
    assert result.summary == "Cannot evaluate — service unreachable"


class _FakeMetrics:
    def __init__(self, field):
        self.field = field

    def load_forecast(self, path, variables=None):
        return {v: self.field for v in (variables or [])}, "deterministic"


def test_run_evaluate_pass_and_fail_vs_golden(tmp_path, monkeypatch):
    root = _write_fixture_dir(tmp_path)
    monkeypatch.setenv("ORBIT2_BENCHMARKS_DIR", str(root))
    _use_reference(monkeypatch, tmp_path, _field())
    h = harness.Orbit2Harness()
    seen = []

    def _post(url, body, timeout_seconds=1800):
        seen.append(timeout_seconds)
        return b'{"output_path": "/tmp/forecast.nc", "all_finite": true}'

    monkeypatch.setattr(h, "post_predict", _post)
    cfg = HarnessConfig(profile={"metadata": {"accelerator_type": "gpu"}}, timeout_seconds=42)

    import sys

    monkeypatch.setitem(sys.modules, "metrics", _FakeMetrics(_field() + 0.01))
    passed = h.run_evaluate("http://localhost:8000", cfg)
    assert seen == [42]
    assert passed.success is True
    names = {c.name: c for c in passed.checks}
    assert names["tp24_rmse"].value == pytest.approx(0.01)
    assert names["eval_vs_golden"].success is True
    assert "tile-seam crops 0.0100" in names["tp24_rmse"].detail
    serialized = passed.to_dict()
    assert serialized["metrics"]["tp24_rmse_mm_day"] == pytest.approx(0.01)
    assert serialized["metrics"]["tp24_coarse_rmse_mm_day"] == pytest.approx(0.01)
    assert serialized["metrics"]["tp24_seam_rmse_mm_day"] == pytest.approx(0.01)

    shifted = _field()
    shifted[1:3, 3:5] += 0.5
    monkeypatch.setitem(sys.modules, "metrics", _FakeMetrics(shifted))
    failed = h.run_evaluate("http://localhost:8000", cfg)
    assert failed.success is False
    gate = next(c for c in failed.checks if c.name == "eval_vs_golden")
    assert gate.success is False
    assert failed.to_dict()["metrics"]["tp24_seam_rmse_mm_day"] == pytest.approx(0.5)
    assert failed.to_dict()["success"] is False


def test_run_evaluate_fails_scoring_on_another_grid(tmp_path, monkeypatch):
    root = _write_fixture_dir(tmp_path)
    monkeypatch.setenv("ORBIT2_BENCHMARKS_DIR", str(root))
    _use_reference(monkeypatch, tmp_path, _field())
    h = harness.Orbit2Harness()
    monkeypatch.setattr(h, "post_predict", lambda url, body, timeout_seconds=1800: b'{"output_path": "/tmp/f.nc"}')

    import sys

    import numpy as np

    monkeypatch.setitem(sys.modules, "metrics", _FakeMetrics(np.zeros((8, 16))))
    result = h.run_evaluate("http://localhost:8000", HarnessConfig(profile={"metadata": {"accelerator_type": "gpu"}}))
    assert result.summary == "orbit2 evaluation: scoring failed"
    assert "does not match the reference grid" in result.checks[0].detail
