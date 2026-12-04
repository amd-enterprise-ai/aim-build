# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Build PEFT LoRA adapters whose A and B matrices are all zeros.

A zero ``B`` makes the LoRA delta ``B @ A`` exactly zero, so a greedy completion
against the adapter must match the base model served by the same process.

The module list comes from the architecture class in the AIM image. The model
is built from ``config.json`` on the meta device, so no parameters are
allocated, and every ``nn.Linear`` becomes a LoRA target except ``lm_head``,
which vLLM refuses as an adapter target for models such as Gemma 3, and any
module with a path component that starts with ``vision``. vLLM packs the
separate ``q``/``k``/``v`` and ``gate``/``up`` tensors itself, so those names
are written as PEFT writes them.

The adapter checks call :func:`generate_null_adapters` in-process. That call
has to run inside the AIM image, which has the torch and Transformers build
that serves the model. An architecture that image cannot construct fails the
adapter check instead of growing a per-model layout table.
"""

from __future__ import annotations

import json
import os
import shutil
import struct
from pathlib import Path
from typing import Iterable, Sequence

from aim_runtime.engines.adapters import ADAPTER_CONFIG_FILENAME, ADAPTER_NAME_RE
from aim_runtime.model_cache_resolver import ModelCacheResolver

_SAFETENSORS_NAME = "adapter_model.safetensors"
_DTYPE = "BF16"
_DTYPE_BYTES = 2
_ZERO_CHUNK = b"\x00" * (8 * 1024 * 1024)

LinearModule = tuple[str, int, int]


class NullAdapterError(ValueError):
    """The model config cannot be turned into a null adapter."""


def adapter_names(count: int, prefix: str = "null") -> list[str]:
    """Routable directory names ``{prefix}-01`` .. ``{prefix}-{count}``."""
    if count < 1:
        raise NullAdapterError(f"Adapter count must be positive, got {count}.")
    names = [f"{prefix}-{index:02d}" for index in range(1, count + 1)]
    invalid = [name for name in names if not ADAPTER_NAME_RE.match(name)]
    if invalid:
        raise NullAdapterError(f"Adapter name(s) are not routable: {invalid}")
    return names


def locate_model_config(cache_dir: Path, model_id: str, *, revision: str | None = None) -> Path:
    """Find the ``config.json`` the engine would load for ``model_id``.

    Resolution goes through :class:`ModelCacheResolver`: a local export wins,
    and otherwise the hub snapshot named by ``revision`` (default ``main``).
    The file has to be cached already. Adapter checks do not download a model.
    """
    org, sep, name = model_id.partition("/")
    if not sep or not org or not name or "/" in name:
        raise NullAdapterError(f"Model id must be org/name, got {model_id!r}.")

    found = ModelCacheResolver(str(cache_dir)).cached_config_path(model_id, revision)
    if found is None:
        raise NullAdapterError(
            f"No cached config.json for {model_id} under {cache_dir}. "
            "Adapter checks use the checkpoint already downloaded for the server and do not download one."
        )
    return Path(found)


def select_adapter_linears(modules: Iterable[LinearModule]) -> list[LinearModule]:
    """Drop vision-encoder linears and the output head. Every other linear stays."""
    selected: list[LinearModule] = []
    for name, in_features, out_features in modules:
        if _is_vision_module(name) or _is_output_head(name):
            continue
        if in_features < 1 or out_features < 1:
            raise NullAdapterError(f"Linear {name} has non-positive features: in={in_features}, out={out_features}.")
        selected.append((name, in_features, out_features))
    return selected


def generate_null_adapters(
    config: dict,
    dest: Path,
    *,
    count: int,
    rank: int,
    model_id: str | None = None,
    coverage: str = "full",
    name_prefix: str = "null",
    clean: bool = False,
    model_path: Path | None = None,
    trust_remote_code: bool = False,
) -> list[str]:
    """Write ``count`` identical zero adapters under ``dest`` and return their names.

    ``coverage="full"`` targets every selected linear. ``coverage="minimal"``
    targets the first one. The weight file is written once and hardlinked into
    the other directories.
    """
    if rank < 1:
        raise NullAdapterError(f"LoRA rank must be positive, got {rank}.")
    if coverage not in ("full", "minimal"):
        raise NullAdapterError(f"coverage must be 'full' or 'minimal', got {coverage!r}.")

    names = adapter_names(count, name_prefix)
    tensors = _tensor_specs(
        linear_modules_from_config(model_path, trust_remote_code=trust_remote_code),
        rank=rank,
        coverage=coverage,
    )
    if not tensors:
        raise NullAdapterError("Adapter would contain no tensors.")

    dest.mkdir(parents=True, exist_ok=True)
    if clean:
        _empty_directory(dest)

    first = dest / names[0]
    if first.exists():
        shutil.rmtree(first)
    first.mkdir()
    _write_config(first / ADAPTER_CONFIG_FILENAME, config, tensors, rank=rank, model_id=model_id)
    _write_zero_safetensors(first / _SAFETENSORS_NAME, tensors)

    for name in names[1:]:
        directory = dest / name
        if directory.exists():
            shutil.rmtree(directory)
        directory.mkdir()
        for filename in (ADAPTER_CONFIG_FILENAME, _SAFETENSORS_NAME):
            _link_or_copy(first / filename, directory / filename)
    return names


def linear_modules_from_config(
    model_path: Path | None,
    *,
    trust_remote_code: bool = False,
) -> list[LinearModule]:
    """Instantiate the cached model on the meta device and return its adaptable linears.

    ``model_path`` is the directory :func:`locate_model_config` resolved.
    ``from_pretrained`` uses ``local_files_only`` so a custom ``auto_map`` is
    honored and nothing is downloaded.
    """
    try:
        import torch
        from transformers import AutoConfig
    except ImportError as exc:
        raise NullAdapterError("Building a null adapter requires torch and transformers from the AIM image.") from exc

    if model_path is None:
        raise NullAdapterError("Building a null adapter requires the cached model directory.")
    try:
        hf_config = AutoConfig.from_pretrained(
            model_path,
            local_files_only=True,
            trust_remote_code=trust_remote_code,
        )
    except Exception as exc:
        raise NullAdapterError(f"Could not read config.json as a Transformers config: {exc}") from exc

    model = _build_on_meta(hf_config, torch)
    selected = select_adapter_linears(_linear_modules(model))
    if not selected:
        raise NullAdapterError("Model has no linear layers to adapt.")
    return selected


def _build_on_meta(hf_config, torch) -> object:
    import transformers

    archs = getattr(hf_config, "architectures", None) or []
    cls = getattr(transformers, archs[0], None) if archs else None
    if cls is None:
        cls = _fallback_auto(hf_config, transformers)
    try:
        with torch.device("meta"):
            if hasattr(cls, "from_config"):
                return cls.from_config(hf_config)
            return cls(hf_config)
    except Exception as exc:
        name = getattr(cls, "__name__", type(cls).__name__)
        raise NullAdapterError(
            f"Could not build {name} from config.json ({exc}). This architecture needs explicit adapter-test support."
        ) from exc


def _fallback_auto(hf_config, transformers):
    multimodal = (
        getattr(hf_config, "text_config", None) is not None or getattr(hf_config, "vision_config", None) is not None
    )
    names = ("AutoModelForImageTextToText", "AutoModelForVision2Seq") if multimodal else ()
    names += ("AutoModelForCausalLM", "AutoModel")
    for name in names:
        auto = getattr(transformers, name, None)
        if auto is not None:
            return auto
    raise NullAdapterError("transformers exposes no model class that can be built from config.")


def _linear_modules(model) -> list[LinearModule]:
    from torch import nn

    found: list[LinearModule] = []
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear):
            found.append((name, int(module.in_features), int(module.out_features)))
    return found


def _is_vision_module(name: str) -> bool:
    return any(part.startswith("vision") for part in name.split("."))


def _is_output_head(name: str) -> bool:
    return name.rsplit(".", 1)[-1] == "lm_head"


def _tensor_specs(modules: Sequence[LinearModule], *, rank: int, coverage: str) -> list[tuple[str, tuple[int, int]]]:
    chosen = modules[:1] if coverage == "minimal" else modules
    specs: list[tuple[str, tuple[int, int]]] = []
    for name, in_features, out_features in chosen:
        stem = f"base_model.model.{name}"
        specs.append((f"{stem}.lora_A.weight", (rank, in_features)))
        specs.append((f"{stem}.lora_B.weight", (out_features, rank)))
    return specs


def _target_modules(specs: Sequence[tuple[str, tuple[int, int]]]) -> list[str]:
    names: list[str] = []
    for key, _shape in specs:
        module = key.split(".")[-3]
        if module not in names:
            names.append(module)
    return names


def _write_config(
    path: Path,
    config: dict,
    specs: Sequence[tuple[str, tuple[int, int]]],
    *,
    rank: int,
    model_id: str | None,
) -> None:
    payload = {
        "peft_type": "LORA",
        "base_model_name_or_path": model_id or config.get("name_or_path") or "",
        "task_type": "CAUSAL_LM",
        "r": rank,
        "lora_alpha": rank,
        "lora_dropout": 0.0,
        "bias": "none",
        "target_modules": _target_modules(specs),
        "inference_mode": True,
    }
    path.write_text(json.dumps(payload), encoding="utf-8")


def _write_zero_safetensors(path: Path, specs: Iterable[tuple[str, tuple[int, int]]]) -> None:
    """Write a safetensors file of BF16 zeros. The header is 8-byte aligned."""
    header: dict[str, dict] = {}
    offset = 0
    total = 0
    for name, shape in specs:
        nbytes = shape[0] * shape[1] * _DTYPE_BYTES
        header[name] = {"dtype": _DTYPE, "shape": list(shape), "data_offsets": [offset, offset + nbytes]}
        offset += nbytes
        total += nbytes
    encoded = json.dumps(header, separators=(",", ":")).encode("utf-8")
    pad = (8 - (len(encoded) % 8)) % 8
    encoded += b" " * pad
    with path.open("wb") as handle:
        handle.write(struct.pack("<Q", len(encoded)))
        handle.write(encoded)
        remaining = total
        while remaining:
            chunk = _ZERO_CHUNK if remaining >= len(_ZERO_CHUNK) else _ZERO_CHUNK[:remaining]
            handle.write(chunk)
            remaining -= len(chunk)


def _empty_directory(dest: Path) -> None:
    for child in dest.iterdir():
        if child.is_symlink() or child.is_file():
            child.unlink()
        else:
            shutil.rmtree(child)


def _link_or_copy(source: Path, dest: Path) -> None:
    try:
        os.link(source, dest)
    except OSError:
        shutil.copyfile(source, dest)
