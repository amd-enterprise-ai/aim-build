# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Golden test: every service profile under ``assets/`` renders the same command and env as the snapshot.

Each profile is rendered for its own engine through the real loader and
``CommandGenerator``, with the engine configuration of the image that serves it.
The snapshot shows that engine work leaves the command and env of each unchanged
profile as they are. It renders each profile directly, so it does not cover
profile selection or the entrypoint. Job AIMs are skipped: their containers run
their own entrypoint. A profile whose image configures no entry for its engine
records the error the runtime raises instead of a command.

An entry is keyed by the repository-relative path of its profile file and
records the file's SHA-256. When a profile is edited or added, its entry cannot
be compared: the test warns and names it instead of failing, so ordinary profile
changes do not need a snapshot refresh. It also names snapshot entries whose
profile is gone. With ``AIM_GOLDEN_STRICT=1`` both fail the test, which proves
that every entry is compared. Regenerate after an intended change:

    AIM_UPDATE_GOLDEN=1 .venv/bin/python -m pytest tests/aim_runtime/test_profile_command_golden.py
"""

from __future__ import annotations

import hashlib
import json
import os
import sys
import warnings
from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
from pydantic import ValidationError

from aim_common import Engine
from aim_runtime.command_generator import CommandGenerator
from aim_runtime.config import AIMConfig
from aim_runtime.engine_config import load_engine_config
from aim_runtime.engines import build_engine
from aim_runtime.profile_registry import ProfileRegistry
from aim_runtime.profile_validator import ProfileValidator
from aim_runtime.utils import read_yaml
from aim_utils.image_naming import LEGACY_VLLM_BASE_TARGET_ID
from aim_utils.specialized_utils import (
    DOCKERFILE_NAME,
    IMAGE_SUBDIR,
    base_target_id_for_model,
    is_job_aim,
    model_target_id,
    resolve_base_assets_dir,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
ASSETS = REPO_ROOT / "assets"
SNAPSHOT = Path(__file__).parent / "golden" / "profile_commands.json"
GENERAL_MODEL_ID = "golden-org/golden-model"


def _asset_dir(profile_path: Path) -> Path:
    """The asset leaf whose ``profiles/`` directory holds ``profile_path``."""
    parts = profile_path.relative_to(ASSETS).parts
    return ASSETS.joinpath(*parts[: parts.index("profiles")])


def _base_target_id(asset_dir: Path) -> str:
    """The base target the model in ``asset_dir`` runs on.

    A model that names an AIM base in its ``config.yaml`` runs on that base. A
    specialized model whose config names only its upstream image runs on the base
    CI builds from its ``image/`` directory.
    """
    base_target_id = base_target_id_for_model(asset_dir)
    if base_target_id == LEGACY_VLLM_BASE_TARGET_ID and (asset_dir / IMAGE_SUBDIR / DOCKERFILE_NAME).is_file():
        return model_target_id(asset_dir.parent.name, asset_dir.name)
    return base_target_id


def _engine_config_dir(profile_path: Path) -> Path:
    """The engine configuration directory the image that serves ``profile_path`` ships.

    A base target's general profiles run on that base. A model profile runs on the base
    its model builds on, which copies the directory ``resolve_base_assets_dir`` gives.
    """
    parts = profile_path.relative_to(ASSETS).parts
    asset_dir = _asset_dir(profile_path)
    if parts[1] == "base":
        return asset_dir / "config"
    return Path(resolve_base_assets_dir(parts[0], _base_target_id(asset_dir), str(ASSETS))) / "config"


def _profile_paths() -> list[Path]:
    """Every profile aim-runtime renders a command for.

    Job AIMs are left out: their containers run their own entrypoint.
    """
    paths = sorted(p for p in ASSETS.glob("**/profiles/**/*.yaml") if p.is_file())
    job_dirs = {asset_dir for asset_dir in {_asset_dir(p) for p in paths} if is_job_aim(asset_dir)}
    return [p for p in paths if _asset_dir(p) not in job_dirs]


def _lacks_engine(config_dir: Path, engine: Engine) -> bool:
    """Whether the image's ``engines.yaml`` reads but names no entry for ``engine``.

    Only that lookup error is pinned, as for the echo model, whose base serves vLLM
    only. A missing or malformed ``engines.yaml`` is a broken image config and fails.
    """
    try:
        engines = read_yaml(config_dir / "engines.yaml")
    except ValueError:
        return False
    return engine.value not in engines


def _render(profile_path: Path, tmp_path: Path, config_dir: Path | None = None) -> dict[str, Any]:
    profile = ProfileRegistry._load_and_validate_profile(str(profile_path), ProfileValidator(), priority=1)
    engine = profile.metadata.engine
    config = AIMConfig(
        aim_id=profile.aim_id or None,
        model_id=None if profile.aim_id else GENERAL_MODEL_ID,
        engine=engine,
        cache_path=str(tmp_path / "cache"),
        adapter_source=str(tmp_path / "adapters"),
    )
    config_dir = config_dir or _engine_config_dir(profile_path)
    try:
        engine_config = load_engine_config(engine, str(config_dir))
    except ValueError as error:
        if not _lacks_engine(config_dir, engine):
            raise
        return {"engine": engine.value, "error": str(error).replace(f"{REPO_ROOT}/", "")}
    generator = CommandGenerator(config, build_engine(config, engine_config))
    command, env_vars = generator.generate_execution_params(profile)
    if command and command[0] == "python3":
        command = ["python", *command[1:]]
    return {"engine": engine.value, "command": command, "env": dict(env_vars)}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _key(path: Path) -> str:
    return path.relative_to(REPO_ROOT).as_posix()


def _load_snapshot() -> dict[str, dict[str, Any]]:
    if not SNAPSHOT.exists():
        return {}
    return json.loads(SNAPSHOT.read_text(encoding="utf-8"))


def _write_snapshot(rendered: dict[str, dict[str, Any]]) -> None:
    """One line per profile, sorted, so a diff names exactly the profiles that changed."""
    lines = [
        f"{json.dumps(key)}: {json.dumps(rendered[key], sort_keys=True, separators=(',', ':'))}"
        for key in sorted(rendered)
    ]
    SNAPSHOT.parent.mkdir(parents=True, exist_ok=True)
    SNAPSHOT.write_text("{\n" + ",\n".join(lines) + "\n}\n", encoding="utf-8")


def _rendered_profiles(tmp_path: Path) -> dict[str, dict[str, Any]]:
    rendered: dict[str, dict[str, Any]] = {}
    # Profiles of one asset dir share an image, so resolve its engine config dir once.
    config_dirs: dict[Path, Path] = {}
    for path in _profile_paths():
        asset_dir = _asset_dir(path)
        if asset_dir not in config_dirs:
            config_dirs[asset_dir] = _engine_config_dir(path)
        rendered[_key(path)] = {"profile_sha256": _sha256(path), **_render(path, tmp_path, config_dirs[asset_dir])}
    return rendered


def _base_image(repository: str, namespace: str = "silogenai", tag: str = "2026.30.0") -> str:
    return (
        "base_image:\n  registry_host: docker.io\n"
        f'  base_registry_namespace: {namespace}\n  base_repository: {repository}\n  base_tag: "{tag}"\n'
    )


@pytest.fixture
def image_assets(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """An assets tree with one model per rule of the engine-config lookup."""
    assets = tmp_path / "assets"
    files = {
        "instinct/base/vllm-omni/config.yaml": _base_image("vllm-omni", namespace="vllm", tag="v0.28.0"),
        "instinct/base/vllm-audio/profiles/general/vllm-mi300x-fp16-tp1-latency.yaml": "",
        "instinct/Org/OmniModel/config.yaml": _base_image("aim-instinct-vllm-omni-base"),
        "instinct/Org/OmniModel/profiles/vllm_omni-mi300x-fp16-tp1-latency.yaml": "",
        "instinct/model/Org/GroupedModel/config.yaml": _base_image("aim-instinct-vllm-omni-base"),
        "instinct/model/Org/GroupedModel/profiles/vllm_omni-mi300x-fp16-tp1-latency.yaml": "",
        "instinct/Org/LlmModel/config.yaml": _base_image("aim-instinct-base"),
        "instinct/Org/LlmModel/profiles/vllm-mi300x-fp16-tp1-latency.yaml": "",
        "epyc/Org/NoConfigModel/profiles/vllm-epyc_9965-bf16-tp1-latency.yaml": "",
        "radeon/base/bentoml/config.yaml": _base_image("python", namespace="library", tag="3.12-slim"),
        "radeon/base/bentoml/config/engines.yaml": "bentoml:\n  launch: python -m bentoml serve\n",
        "radeon/Org/BentoModel/config.yaml": _base_image("python", namespace="library", tag="3.12-slim"),
        "radeon/Org/BentoModel/image/Dockerfile": "FROM scratch\n",
        "radeon/Org/BentoModel/profiles/bentoml-r9700-fp16-tp1-latency.yaml": "",
        "cpu/Org/BentoModel/config.yaml": _base_image("python", namespace="library", tag="3.12-slim"),
        "cpu/Org/BentoModel/image/Dockerfile": "FROM scratch\n",
        "cpu/Org/BentoModel/profiles/bentoml-cpu-fp32-tp1-latency.yaml": "",
    }
    for relative, content in files.items():
        path = assets / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content, encoding="utf-8")
    monkeypatch.setattr(sys.modules[__name__], "ASSETS", assets)
    return assets


@pytest.mark.parametrize(
    ("profile", "config_dir"),
    [
        ("instinct/base/vllm-audio/profiles/general/vllm-mi300x-fp16-tp1-latency.yaml", "instinct/base/vllm-audio"),
        ("instinct/Org/OmniModel/profiles/vllm_omni-mi300x-fp16-tp1-latency.yaml", "instinct/base/vllm-omni"),
        ("instinct/model/Org/GroupedModel/profiles/vllm_omni-mi300x-fp16-tp1-latency.yaml", "instinct/base/vllm-omni"),
        ("instinct/Org/LlmModel/profiles/vllm-mi300x-fp16-tp1-latency.yaml", "instinct/base"),
        ("epyc/Org/NoConfigModel/profiles/vllm-epyc_9965-bf16-tp1-latency.yaml", "epyc/base"),
        ("radeon/Org/BentoModel/profiles/bentoml-r9700-fp16-tp1-latency.yaml", "radeon/base/bentoml"),
        # No cpu base declares bentoml, so the specialized base falls back to cpu/base, as the build does.
        ("cpu/Org/BentoModel/profiles/bentoml-cpu-fp32-tp1-latency.yaml", "cpu/base"),
    ],
    ids=[
        "base-general",
        "named-base",
        "grouped-layout",
        "standard-base",
        "no-config",
        "specialized-on-engine-base",
        "specialized-without-engine-base",
    ],
)
def test_each_profile_takes_the_engine_config_of_its_own_image(
    image_assets: Path, profile: str, config_dir: str
) -> None:
    assert _engine_config_dir(image_assets / profile) == image_assets / config_dir / "config"


def test_a_profile_outside_the_assets_fails_instead_of_being_pinned(tmp_path: Path) -> None:
    """A lookup failure is a broken test input, not a launch command to pin."""
    profile = tmp_path / "vllm-mi300x-fp16-tp1-latency.yaml"
    profile.write_text(
        "aim_id: org/model\nmodel_id: org/model\n"
        "metadata:\n  accelerator_count: 1\n  accelerator_model: MI300X\n  accelerator_type: gpu\n"
        "  engine: vllm\n  metric: latency\n  precision: fp16\n  type: unoptimized\n"
        "engine_args: {}\nenv_vars: {}\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError, match="subpath"):
        _render(profile, tmp_path)


def _general_profile_with_engines_yaml(assets: Path, engines_yaml: str) -> Path:
    base = assets / "instinct" / "base" / "target"
    (base / "config").mkdir(parents=True)
    (base / "config" / "engines.yaml").write_text(engines_yaml, encoding="utf-8")
    profile = base / "profiles" / "general" / "vllm-mi300x-fp16-tp1-latency.yaml"
    profile.parent.mkdir(parents=True)
    profile.write_text(
        "metadata:\n  accelerator_count: 1\n  accelerator_model: MI300X\n  accelerator_type: gpu\n"
        "  engine: vllm\n  metric: latency\n  precision: fp16\n  type: general\n"
        "engine_args: {}\nenv_vars: {}\n",
        encoding="utf-8",
    )
    return profile


def test_an_engine_the_image_does_not_configure_is_pinned_as_an_error(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assets = tmp_path / "assets"
    monkeypatch.setattr(sys.modules[__name__], "ASSETS", assets)
    profile = _general_profile_with_engines_yaml(assets, "bentoml:\n  launch: python -m bentoml serve\n")

    rendered = _render(profile, tmp_path)

    assert rendered["engine"] == "vllm"
    assert rendered["error"].startswith("No configuration for engine 'vllm'")


def test_a_broken_engines_yaml_fails_instead_of_being_pinned(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    assets = tmp_path / "assets"
    monkeypatch.setattr(sys.modules[__name__], "ASSETS", assets)
    profile = _general_profile_with_engines_yaml(assets, "")

    with pytest.raises(ValueError, match="top-level mapping"):
        _render(profile, tmp_path)


def test_a_broken_entry_of_the_profiles_engine_fails_instead_of_being_pinned(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    assets = tmp_path / "assets"
    monkeypatch.setattr(sys.modules[__name__], "ASSETS", assets)
    profile = _general_profile_with_engines_yaml(assets, "vllm: {}\n")

    with pytest.raises(ValidationError):
        _render(profile, tmp_path)


@pytest.fixture(autouse=True)
def _sixteen_cpu_pod(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr("aim_runtime.engines.sglang.CpuDetector", lambda: Mock(available_cores=16))
    monkeypatch.delenv("MAX_JOBS", raising=False)
    monkeypatch.delenv("GPU_ARCHS", raising=False)


@pytest.mark.filterwarnings("default::UserWarning")
def test_profile_commands_match_golden_snapshot(tmp_path: Path) -> None:
    rendered = _rendered_profiles(tmp_path)

    if os.environ.get("AIM_UPDATE_GOLDEN") == "1":
        _write_snapshot(rendered)
        pytest.skip(f"Wrote {len(rendered)} entries to {SNAPSHOT.relative_to(REPO_ROOT)}")

    snapshot = _load_snapshot()
    assert snapshot, f"No golden snapshot at {SNAPSHOT}; generate it with AIM_UPDATE_GOLDEN=1"

    unverified = sorted(
        key
        for key, current in rendered.items()
        if snapshot.get(key, {}).get("profile_sha256") != current["profile_sha256"]
    )
    stale = sorted(set(snapshot) - set(rendered))
    mismatches = sorted(key for key, current in rendered.items() if key not in unverified and current != snapshot[key])

    assert not mismatches, (
        f"{len(mismatches)} profile(s) render a different command or env than the golden snapshot, "
        f"with the profile file unchanged: {mismatches[:20]}"
    )
    assert len(unverified) < len(rendered), "No snapshot entry matches its profile file; regenerate the snapshot"
    problems = []
    if unverified:
        problems.append(
            f"{len(unverified)} profile(s) are new or edited since the golden snapshot and were not compared: {unverified}"
        )
    if stale:
        problems.append(f"{len(stale)} snapshot entr{'y has' if len(stale) == 1 else 'ies have'} no profile: {stale}")
    if problems:
        message = "; ".join(problems) + "; regenerate with AIM_UPDATE_GOLDEN=1"
        if os.environ.get("AIM_GOLDEN_STRICT") == "1":
            pytest.fail(message)
        warnings.warn(message, stacklevel=1)
