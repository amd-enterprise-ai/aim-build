# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Tests for zeroed PEFT LoRA generation."""

import json
import os
import struct
import sys
import types

import pytest

from aim_runtime.engines.adapters import enumerate_adapters
from aim_runtime.engines.null_adapter import (
    NullAdapterError,
    generate_null_adapters,
    linear_modules_from_config,
    locate_model_config,
    select_adapter_linears,
)

_MODULES = [
    ("model.vision_tower.encoder.layers.0.mlp.fc1", 16, 32),
    ("model.layers.0.self_attn.q_proj", 32, 32),
    ("model.layers.0.mlp.down_proj", 48, 32),
    ("lm_head", 32, 128),
]


def _read_safetensors(path):
    raw = path.read_bytes()
    header_len = struct.unpack_from("<Q", raw)[0]
    header = json.loads(raw[8 : 8 + header_len])
    body = raw[8 + header_len :]
    return header, body


@pytest.fixture
def discovered_linears(monkeypatch):
    monkeypatch.setattr(
        "aim_runtime.engines.null_adapter.linear_modules_from_config",
        lambda config, **_kwargs: select_adapter_linears(_MODULES),
    )


def test_vision_modules_and_the_output_head_are_skipped():
    selected = select_adapter_linears(_MODULES)

    assert selected == [
        ("model.layers.0.self_attn.q_proj", 32, 32),
        ("model.layers.0.mlp.down_proj", 48, 32),
    ]


def test_only_a_module_named_lm_head_is_the_output_head():
    selected = select_adapter_linears([("model.layers.0.mlp.lm_head_proj", 8, 8), ("model.lm_head", 8, 16)])

    assert selected == [("model.layers.0.mlp.lm_head_proj", 8, 8)]


def test_full_adapter_is_zero_and_enumerated(tmp_path, discovered_linears):
    names = generate_null_adapters({}, tmp_path, count=2, rank=8, model_id="Qwen/Qwen3-32B", coverage="full")

    assert names == ["null-01", "null-02"]
    assert [item.name for item in enumerate_adapters(str(tmp_path), max_rank=32)] == names
    first = tmp_path / "null-01" / "adapter_model.safetensors"
    second = tmp_path / "null-02" / "adapter_model.safetensors"
    assert first.stat().st_ino == second.stat().st_ino

    header, body = _read_safetensors(first)
    assert set(body) == {0}
    assert header["base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight"]["shape"] == [8, 32]
    assert header["base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight"]["shape"] == [32, 8]
    assert header["base_model.model.model.layers.0.mlp.down_proj.lora_A.weight"]["shape"] == [8, 48]
    assert not any("vision" in key or "lm_head" in key for key in header)
    assert len(header) == 4

    config = json.loads((tmp_path / "null-01" / "adapter_config.json").read_text(encoding="utf-8"))
    assert config["r"] == 8
    assert config["peft_type"] == "LORA"
    assert config["bias"] == "none"
    assert config["target_modules"] == ["q_proj", "down_proj"]
    assert config["base_model_name_or_path"] == "Qwen/Qwen3-32B"


def test_minimal_adapter_uses_the_first_linear(tmp_path, discovered_linears):
    generate_null_adapters({}, tmp_path, count=1, rank=4, coverage="minimal")
    header, _body = _read_safetensors(tmp_path / "null-01" / "adapter_model.safetensors")

    assert list(header) == [
        "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight",
        "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight",
    ]


def test_unbuildable_architecture_is_rejected(tmp_path, monkeypatch):
    def fail(config, **_kwargs):
        raise NullAdapterError("Could not build MissingForCausalLM from config.json (no such class).")

    monkeypatch.setattr("aim_runtime.engines.null_adapter.linear_modules_from_config", fail)
    with pytest.raises(NullAdapterError, match="Could not build"):
        generate_null_adapters({"model_type": "missing"}, tmp_path, count=1, rank=4)


def test_missing_model_libraries_are_reported(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def blocked(name, *args, **kwargs):
        if name == "torch" or name.startswith("transformers"):
            raise ImportError(name)
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", blocked)
    with pytest.raises(NullAdapterError, match="AIM image"):
        linear_modules_from_config(None)


def test_concrete_config_and_model_class_are_instantiated(tmp_path, monkeypatch):
    calls = {}

    class Device:
        def __enter__(self):
            return self

        def __exit__(self, *args):
            return False

    class Linear:
        in_features = 4
        out_features = 8

    class ConcreteModel:
        def __init__(self, config):
            calls["model_config"] = config

        def named_modules(self):
            return [("decoder", Linear())]

    class AutoConfig:
        @staticmethod
        def from_pretrained(path, **kwargs):
            calls["path"] = path
            calls["kwargs"] = kwargs
            return types.SimpleNamespace(architectures=["ConcreteModel"])

    torch = types.ModuleType("torch")
    torch.device = lambda name: Device()
    torch.nn = types.SimpleNamespace(Linear=Linear)
    transformers = types.ModuleType("transformers")
    transformers.AutoConfig = AutoConfig
    transformers.ConcreteModel = ConcreteModel
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)

    model_dir = tmp_path / "model"
    model_dir.mkdir()
    assert linear_modules_from_config(model_dir, trust_remote_code=True) == [("decoder", 4, 8)]
    assert calls["path"] == model_dir
    assert calls["kwargs"] == {"local_files_only": True, "trust_remote_code": True}
    assert calls["model_config"].architectures == ["ConcreteModel"]


def test_locate_config_prefers_a_local_export_over_a_newer_hub_snapshot(tmp_path):
    local = tmp_path / "Qwen" / "Qwen3-32B"
    local.mkdir(parents=True)
    (local / "config.json").write_text("{}", encoding="utf-8")
    os.utime(local / "config.json", (1, 1))
    hub = tmp_path / "hub" / "models--Qwen--Qwen3-32B" / "snapshots" / "new"
    hub.mkdir(parents=True)
    (hub / "config.json").write_text("{}", encoding="utf-8")
    os.utime(hub / "config.json", (2, 2))

    assert locate_model_config(tmp_path, "Qwen/Qwen3-32B") == local / "config.json"


def test_a_local_export_without_config_is_not_replaced_by_a_hub_snapshot(tmp_path):
    (tmp_path / "Qwen" / "Qwen3-32B").mkdir(parents=True)
    hub = tmp_path / "hub" / "models--Qwen--Qwen3-32B"
    (hub / "snapshots" / "abc").mkdir(parents=True)
    (hub / "snapshots" / "abc" / "config.json").write_text("{}", encoding="utf-8")
    (hub / "refs").mkdir()
    (hub / "refs" / "main").write_text("abc", encoding="utf-8")

    with pytest.raises(NullAdapterError, match="do not download"):
        locate_model_config(tmp_path, "Qwen/Qwen3-32B")


def test_locate_config_follows_the_hub_ref_not_the_newest_snapshot(tmp_path):
    org = tmp_path / "hub" / "models--Qwen--Qwen3-32B"
    pinned = org / "snapshots" / "abc"
    newer = org / "snapshots" / "def"
    pinned.mkdir(parents=True)
    newer.mkdir(parents=True)
    (pinned / "config.json").write_text("{}", encoding="utf-8")
    (newer / "config.json").write_text("{}", encoding="utf-8")
    os.utime(pinned / "config.json", (1, 1))
    os.utime(newer / "config.json", (2, 2))
    (org / "refs").mkdir()
    (org / "refs" / "main").write_text("abc\n", encoding="utf-8")

    assert locate_model_config(tmp_path, "Qwen/Qwen3-32B") == pinned / "config.json"


def test_locate_config_honors_an_explicit_revision(tmp_path):
    org = tmp_path / "hub" / "models--Qwen--Qwen3-32B"
    main = org / "snapshots" / "mainsha"
    other = org / "snapshots" / "othersha"
    main.mkdir(parents=True)
    other.mkdir(parents=True)
    (main / "config.json").write_text("{}", encoding="utf-8")
    (other / "config.json").write_text("{}", encoding="utf-8")
    (org / "refs").mkdir()
    (org / "refs" / "main").write_text("mainsha", encoding="utf-8")
    (org / "refs" / "branch").write_text("othersha", encoding="utf-8")

    assert locate_model_config(tmp_path, "Qwen/Qwen3-32B", revision="branch") == other / "config.json"


def test_locate_config_refuses_to_download(tmp_path):
    with pytest.raises(NullAdapterError, match="do not download"):
        locate_model_config(tmp_path, "Qwen/Qwen3-32B")
