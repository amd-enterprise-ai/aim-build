# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""
Engine configuration — YAML-driven engine definitions and validator registry.

Engine-specific details (launch command, model argument, validation) are defined
in config/engines.yaml rather than in code. Adding a new engine requires only a
YAML entry in engines.yaml.
"""

import logging
from pathlib import Path

import yaml
from pydantic import BaseModel, ConfigDict

from aim_common import Engine
from aim_runtime.utils import read_yaml

logger = logging.getLogger(__name__)


class EngineConfig(BaseModel):
    """Engine launch configuration, loaded from engines.yaml.

    Holds only the per-deployment launch data. Engine-arg validation and CLI
    serialization format are owned by the engine class (see
    ``aim_runtime.engines``), selected from ``engine`` via ``build_engine``.
    Unknown keys in engines.yaml (e.g. a legacy ``validator``) are ignored.
    """

    model_config = ConfigDict(frozen=True, extra="ignore")

    engine: Engine | None = None
    launch: str
    model_arg: str = ""


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------


def load_engine_config(engine: Engine, config_dir: str) -> EngineConfig:
    """Load engine configuration from engines.yaml.

    Args:
        engine: The engine to load config for.
        config_dir: Path to directory containing engines.yaml.

    Returns:
        EngineConfig for the requested engine.

    Raises:
        ValueError: If the engine is not defined in engines.yaml or engines.yaml does not exist.
    """
    engines_path = Path(config_dir) / "engines.yaml"
    engines = read_yaml(engines_path)

    if not isinstance(engines, dict):
        raise ValueError(f"Invalid or empty engines.yaml: {engines_path}")

    if engine.value not in engines:
        available = list(engines.keys())
        raise ValueError(
            f"No configuration for engine '{engine.value}' in {engines_path}. " f"Available engines: {available}"
        )

    raw = engines[engine.value]
    return EngineConfig(**raw, engine=engine)


class EngineSelectionError(ValueError):
    """The engine named by ``AIM_ENGINE``, ``--engine`` or the image's engines.yaml cannot be selected."""


def sole_engine(config_dir: str) -> Engine | None:
    """The engine an image serves: the one engine its engines.yaml defines.

    A base image ships the ``engines.yaml`` of its own target, so an image with
    one engine needs no ``AIM_ENGINE`` to start it. Returns None only when there
    is no engines.yaml, which is the case outside an AIM image.

    Raises:
        EngineSelectionError: If engines.yaml cannot be read, or does not define
            exactly one known engine. Such an image is ambiguous, and a default
            engine would run something other than what the image was built for.
    """
    engines_path = Path(config_dir) / "engines.yaml"
    if not engines_path.is_file():
        return None
    try:
        engines = read_yaml(engines_path)
    except (ValueError, yaml.YAMLError) as error:
        raise EngineSelectionError(f"{engines_path} cannot be read: {error}") from error
    if len(engines) != 1:
        raise EngineSelectionError(
            f"{engines_path} defines {len(engines)} engines ({', '.join(engines) or 'none'}); "
            "set AIM_ENGINE or --engine to choose one"
        )
    name = next(iter(engines))
    try:
        return Engine(name)
    except ValueError:
        raise EngineSelectionError(f"{engines_path} defines unknown engine '{name}'") from None
