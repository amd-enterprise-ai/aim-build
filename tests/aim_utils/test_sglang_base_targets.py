# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""SGLang base targets: one image per GPU architecture, in the family that names it."""

from pathlib import Path

import pytest
import yaml

from aim_runtime.benchmarking import IN_IMAGE_BENCH_CLIENT_COMMAND
from aim_runtime.engines.capabilities import image_tag_gfx_arch
from aim_runtime.gpu_detector import get_gfx_arch
from aim_utils.config_utils import resolve_ci_base_image_targets
from aim_utils.specialized_utils import resolve_base_assets_dir

REPO_ROOT = Path(__file__).resolve().parents[2]
_FAMILIES = ("instinct", "instinct-gfx942", "instinct-gfx950")

# (family, target) of every base whose engines.yaml declares sglang:
# assets/<family>/base/<target>/config/engines.yaml.
_SGLANG_TARGETS = sorted(
    (path.parents[3].name, path.parents[1].name)
    for family in _FAMILIES
    for path in (REPO_ROOT / "assets" / family / "base").glob("*/config/engines.yaml")
    if "sglang" in yaml.safe_load(path.read_text())
)


def _base_dir(family: str, target_id: str) -> Path:
    return REPO_ROOT / "assets" / family / "base" / target_id


def _upstream_image(family: str, target_id: str) -> dict:
    return yaml.safe_load((_base_dir(family, target_id) / "config.yaml").read_text())["base_image"]


@pytest.fixture
def targets(monkeypatch):
    monkeypatch.chdir(REPO_ROOT)
    return {
        (family, target.target_id): target for family in _FAMILIES for target in resolve_ci_base_image_targets(family)
    }


def test_every_sglang_base_is_found():
    assert {("instinct-gfx942", "sglang"), ("instinct-gfx950", "sglang")} <= set(_SGLANG_TARGETS)


@pytest.mark.parametrize(("family", "target_id"), _SGLANG_TARGETS)
def test_an_sglang_base_lives_in_the_family_of_its_architecture(family, target_id):
    assert family == f"instinct-{image_tag_gfx_arch(_upstream_image(family, target_id)['base_tag'])}"


@pytest.mark.parametrize(("family", "target_id"), _SGLANG_TARGETS)
def test_sglang_base_runs_the_smoke_test_on_its_own_gpu_without_vllm_extras(targets, family, target_id):
    image = _upstream_image(family, target_id)
    gfx_arch = image_tag_gfx_arch(image["base_tag"])
    target = targets[(family, target_id)]

    assert gfx_arch is not None
    assert target.upstream_image_ref == (
        f"{image['registry_host']}/{image['base_registry_namespace']}/{image['base_repository']}:{image['base_tag']}"
    )
    assert target.gfx_archs == [gfx_arch]
    assert target.model_service_validation_supported is True
    assert target.aiter_supported is False


def test_the_instinct_base_dockerfile_builds_no_lmcache_by_default():
    dockerfile = (REPO_ROOT / "docker" / "Dockerfile.aim-instinct-base").read_text()

    assert "ARG INSTALL_LMCACHE=false" in dockerfile


def test_the_legacy_vllm_base_keeps_its_vllm_extras(targets):
    legacy = targets[("instinct", "legacy_vllm")]

    assert legacy.aiter_supported is True
    assert legacy.gfx_archs == []
    assert legacy.install_benchmark_client is False


@pytest.mark.parametrize(("family", "target_id"), _SGLANG_TARGETS)
def test_sglang_base_ships_the_vllm_benchmark_client(targets, family, target_id):
    assert targets[(family, target_id)].install_benchmark_client is True


def test_the_benchmark_client_is_installed_where_the_runtime_looks():
    dockerfile = (REPO_ROOT / "docker" / "Dockerfile.aim-instinct-base").read_text()
    venv = Path(IN_IMAGE_BENCH_CLIENT_COMMAND).parent.parent

    assert "ARG INSTALL_BENCHMARK_CLIENT=false" in dockerfile
    assert f"python3 -m venv {venv}" in dockerfile
    assert f"{IN_IMAGE_BENCH_CLIENT_COMMAND} bench serve --help" in dockerfile


def test_the_benchmark_client_install_ignores_the_upstream_torch_pin():
    """The SGLang images pin ROCm torch through PIP_CONSTRAINT; the client's CPU torch cannot satisfy it."""
    dockerfile = (REPO_ROOT / "docker" / "Dockerfile.aim-instinct-base").read_text()
    pip = f"{Path(IN_IMAGE_BENCH_CLIENT_COMMAND).parent}/pip install"
    installs = [line for line in dockerfile.splitlines() if pip in line]

    assert installs
    assert all(f"env -u PIP_CONSTRAINT {pip}" in line for line in installs)


@pytest.mark.parametrize(("family", "target_id"), _SGLANG_TARGETS)
def test_sglang_base_ships_its_own_sglang_general_profiles_and_only_sglang(family, target_id):
    base = _base_dir(family, target_id)
    asset_dir = resolve_base_assets_dir(family, target_id, assets_root=str(REPO_ROOT / "assets"))
    engines = yaml.safe_load((base / "config" / "engines.yaml").read_text())

    assert f"{asset_dir}/profiles/general" == (base / "profiles" / "general").as_posix()
    assert list(engines) == ["sglang"]


@pytest.mark.parametrize(("family", "target_id"), _SGLANG_TARGETS)
def test_general_profiles_are_selectable_sglang_profiles_for_the_tag_gpu(family, target_id):
    gfx_arch = image_tag_gfx_arch(_upstream_image(family, target_id)["base_tag"])
    profiles = sorted((_base_dir(family, target_id) / "profiles" / "general").glob("*.yaml"))
    assert profiles
    for path in profiles:
        metadata = yaml.safe_load(path.read_text())["metadata"]
        assert metadata["engine"] == "sglang"
        assert metadata["type"] == "general"
        assert get_gfx_arch(metadata["accelerator_model"]) == gfx_arch
