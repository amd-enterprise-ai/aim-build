# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Tests for the GP-MoLFormer engine helpers that need no GPU, torch or model."""

import importlib.util
import json
import os
import sys
import types
from pathlib import Path

import pytest

ENGINE_SRC = Path(__file__).resolve().parents[1] / "src"

# Other assets' tests in the same run have their own config and scoring modules.
_NAMES = ("canonical_api", "config", "model_runner", "scoring")


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ENGINE_SRC / (name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


_displaced = {name: sys.modules.pop(name, None) for name in _NAMES}
try:
    try:
        _load("canonical_api")
    except ImportError:
        # The engine's config imports canonical_api, which needs starlette.
        _stub = types.ModuleType("canonical_api")
        _stub.resolve_model_id = lambda default="": os.environ.get("AIM_ID") or default  # type: ignore[attr-defined]
        sys.modules["canonical_api"] = _stub
    config = _load("config")
    model_runner = _load("model_runner")
    scoring = _load("scoring")
finally:
    for _name, _original in _displaced.items():
        if _original is None:
            sys.modules.pop(_name, None)
        else:
            sys.modules[_name] = _original


def _req(**kw):
    args = {
        "num_samples": 10,
        "scaffold": "",
        "seed": 1,
        "temperature": 1.0,
        "top_k": 0,
        "max_length": 0,
        "batch_size": 0,
    }
    args.update(kw)
    return model_runner.normalize_request(**args)


def test_defaults_follow_upstream_sampling():
    req = _req()
    assert req.top_k is None
    assert req.max_length == config.MAX_LENGTH == 202
    assert req.temperature == 1.0


def test_batch_size_is_capped_at_the_sample_count():
    assert _req(num_samples=10, batch_size=500).batch_size == 10
    assert _req(num_samples=5000).batch_size == config.BATCH_SIZE


@pytest.mark.parametrize(
    "field,value,message",
    [
        ("num_samples", 0, "num_samples"),
        ("num_samples", config.MAX_SAMPLES + 1, "num_samples"),
        ("temperature", 0, "temperature"),
        ("temperature", -1, "temperature"),
        ("top_k", -1, "top_k"),
        ("max_length", 1, "max_length"),
        ("max_length", config.MAX_LENGTH + 1, "max_length"),
        ("batch_size", config.MAX_BATCH_SIZE + 1, "batch_size"),
        ("scaffold", "c1cc cc", "whitespace"),
        ("scaffold", "C" * (config.MAX_SCAFFOLD_CHARS + 1), "scaffold"),
    ],
)
def test_bad_fields_are_refused(field, value, message):
    with pytest.raises(ValueError, match=message):
        _req(**{field: value})


def test_scaffold_is_stripped():
    assert _req(scaffold="  c1cccc ").scaffold == "c1cccc"


def test_batches_cover_every_sample():
    assert model_runner.batch_sizes(2500, 1000) == [1000, 1000, 500]
    assert model_runner.batch_sizes(1000, 1000) == [1000]
    assert model_runner.batch_sizes(7, 1000) == [7]


def test_revisions_are_pinned_commits():
    for rev in (config.MODEL_REVISION, config.TOKENIZER_REVISION):
        assert len(rev) == 40
        int(rev, 16)


def test_basic_stats_count_valid_unique_and_scaffold():
    pytest.importorskip("rdkit")
    smiles = ["c1ccccc1O", "Oc1ccccc1", "c1ccccc1N", "not-a-smiles", ""]
    stats, canon = scoring.basic_stats(smiles, scaffold="c1cccc")
    assert stats["generated"] == 5
    assert stats["valid"] == 3
    assert stats["unique_valid"] == 2
    assert canon[0] == canon[1]
    assert canon[3] is None and canon[4] is None
    assert stats["scaffold_kept"] == 2


def test_uniqueness_ignores_stereochemistry():
    pytest.importorskip("rdkit")
    stats, _ = scoring.basic_stats(["C[C@H](N)O", "C[C@@H](N)O"])
    assert stats["unique_valid"] == 1


def test_full_stats_on_identical_molecules_has_no_pairs():
    pytest.importorskip("rdkit")
    out = scoring.full_stats(["CCO", "OCC"])
    assert out["unique_valid"] == 1
    assert out["internal_diversity"] is None
    assert 0.0 < out["qed_mean"] <= 1.0


def test_internal_diversity_is_between_zero_and_one():
    pytest.importorskip("rdkit")
    d = scoring.full_stats(["CCO", "c1ccccc1", "CC(=O)Nc1ccc(O)cc1"])["internal_diversity"]
    assert 0.0 < d <= 1.0


def test_health_forwards_the_bentoml_status(monkeypatch):
    pytest.importorskip("starlette")
    from starlette.testclient import TestClient

    spec = importlib.util.spec_from_file_location("gp_molformer_canonical_api", ENGINE_SRC / "canonical_api.py")
    canonical_api = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(canonical_api)
    monkeypatch.setattr(canonical_api, "_forward_healthz", lambda port: 503)
    client = TestClient(canonical_api.build_canonical_app(8000, "ibm-research/gp-molformer-uniq"))
    assert client.get("/health").status_code == 503
    assert client.get("/v1/models").json()["data"][0]["id"] == "ibm-research/gp-molformer-uniq"


@pytest.mark.parametrize("seed", [model_runner.SEED_MIN - 1, model_runner.SEED_MAX + 1])
def test_seed_outside_torch_range_is_refused(seed):
    with pytest.raises(ValueError, match="seed"):
        _req(seed=seed)


def test_seed_at_the_torch_range_ends_is_accepted():
    assert _req(seed=model_runner.SEED_MIN).seed == model_runner.SEED_MIN
    assert _req(seed=model_runner.SEED_MAX).seed == model_runner.SEED_MAX


def test_loading_without_a_gpu_fails_loudly(monkeypatch):
    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: False),
        backends=types.SimpleNamespace(
            cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=True)),
            cudnn=types.SimpleNamespace(allow_tf32=True),
        ),
        float32="float32",
    )
    fake_transformers = types.SimpleNamespace(AutoModelForCausalLM=None, AutoTokenizer=None)
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    with pytest.raises(RuntimeError, match="no GPU visible"):
        model_runner.GPMolFormerRunner().ensure_loaded()


def _config_with(monkeypatch, **env):
    """Import a fresh copy of config.py with ``env`` set; None unsets a variable."""
    for key, value in env.items():
        if value is None:
            monkeypatch.delenv(key, raising=False)
        else:
            monkeypatch.setenv(key, value)
    stub = types.SimpleNamespace(resolve_model_id=lambda default="": default)
    monkeypatch.setitem(sys.modules, "canonical_api", stub)
    spec = importlib.util.spec_from_file_location("gp_molformer_config_under_test", ENGINE_SRC / "config.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_hub_cache_follows_aim_cache_path_not_hf_home(monkeypatch):
    c = _config_with(monkeypatch, AIM_CACHE_PATH="/mnt/aim-cache", HF_HOME="/workspace/model-cache")
    assert c.CACHE_DIR == "/mnt/aim-cache"
    assert c.HF_HUB_CACHE == "/mnt/aim-cache/hub"


def test_hub_cache_falls_back_to_tmp(monkeypatch):
    c = _config_with(monkeypatch, AIM_CACHE_PATH=None)
    assert c.HF_HUB_CACHE == "/tmp/gp-molformer-cache/hub"


def test_loaders_read_from_the_hub_cache(monkeypatch):
    calls = {}

    class _Model:
        def to(self, device):
            return self

        def eval(self):
            return self

    def _loader(name, result):
        def from_pretrained(repo, **kwargs):
            calls[name] = kwargs
            return result

        return types.SimpleNamespace(from_pretrained=from_pretrained)

    fake_torch = types.SimpleNamespace(
        cuda=types.SimpleNamespace(is_available=lambda: True),
        backends=types.SimpleNamespace(
            cuda=types.SimpleNamespace(matmul=types.SimpleNamespace(allow_tf32=True)),
            cudnn=types.SimpleNamespace(allow_tf32=True),
        ),
        float32="float32",
    )
    fake_transformers = types.SimpleNamespace(
        AutoModelForCausalLM=_loader("model", _Model()), AutoTokenizer=_loader("tokenizer", object())
    )
    monkeypatch.setitem(sys.modules, "torch", fake_torch)
    monkeypatch.setitem(sys.modules, "transformers", fake_transformers)
    monkeypatch.setattr(config, "HF_HUB_CACHE", "/mnt/aim-cache/hub")
    model_runner.GPMolFormerRunner().ensure_loaded()
    assert calls["tokenizer"]["cache_dir"] == "/mnt/aim-cache/hub"
    assert calls["model"]["cache_dir"] == "/mnt/aim-cache/hub"


def test_scoring_cli_counts_empty_samples(tmp_path, capsys):
    pytest.importorskip("rdkit")
    path = tmp_path / "smiles.txt"
    path.write_text("CCO\n\n")
    scoring.main([str(path), "--no-diversity"])
    out = json.loads(capsys.readouterr().out)
    assert out["generated"] == 2
    assert out["validity"] == 0.5
