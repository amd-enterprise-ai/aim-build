# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Engine and accelerator capability checks for profiles.

Some settings only work on some hardware, and some engines only ship images for
some GPU architectures. These checks read nothing but the profile and, inside an
image, the architecture of that image, so they run when a profile is loaded
(``ProfileValidator``) and in pre-commit (``aim_utils.profile_utils check-metadata``):
a profile that cannot run fails in milliseconds instead of after a pod starts.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Iterable, Mapping
from typing import Any

from aim_common import AcceleratorType, Engine, ProfileMetadata
from aim_runtime.gpu_detector import get_gfx_arch

#: GPU architectures each engine's images are built for. Engines not listed
#: run on every accelerator their profiles name.
ENGINE_GFX_ARCHS: dict[Engine, frozenset[str]] = {
    Engine.SGLANG: frozenset({"gfx942", "gfx950"}),
}

#: SGLang ROCm image tag segments and the one GPU architecture each is built for,
#: e.g. ``v0.5.22-rocm10-mi30x-20261028``.
SGLANG_IMAGE_TAG_GFX_ARCHS: dict[str, str] = {
    "mi30x": "gfx942",
    "mi35x": "gfx950",
}

#: Set in every AIM base image to the upstream image it is built on.
UPSTREAM_IMAGE_REF_ENV = "AIM_UPSTREAM_IMAGE_REF"

_DISABLED_VALUES = frozenset({"0", "false", "off", "no"})

#: "aiter" as a word of a setting value or variable name (``aiter``, ``ROCM_AITER_FA``, ``triton_aiter``),
#: not inside another word, so ``/models/waiter-tokenizer`` or ``WAITER_TIMEOUT`` does not count.
_AITER_WORD = re.compile(r"(?<![a-z0-9])aiter(?![a-z0-9])")


def image_tag_gfx_arch(tag: str) -> str | None:
    """The GPU architecture an SGLang ROCm image tag is built for, or None when the tag names none."""
    for segment in tag.split("-"):
        if segment in SGLANG_IMAGE_TAG_GFX_ARCHS:
            return SGLANG_IMAGE_TAG_GFX_ARCHS[segment]
    return None


def image_gfx_arch(image_ref: str | None = None) -> str | None:
    """The one GPU architecture an image is built for, from the tag of its upstream image.

    ``image_ref`` defaults to ``AIM_UPSTREAM_IMAGE_REF``. None outside an image and for
    images whose upstream tag names no architecture, such as the vLLM images.
    """
    ref = os.environ.get(UPSTREAM_IMAGE_REF_ENV, "") if image_ref is None else image_ref
    name = ref.split("@", 1)[0].rsplit("/", 1)[-1]
    return image_tag_gfx_arch(name.split(":", 1)[1]) if ":" in name else None


def image_tag_errors(tag: str, gfx_archs: Iterable[str]) -> list[str]:
    """Why an SGLang image ``tag`` cannot serve profiles for ``gfx_archs``, e.g. a ``-mi35x`` tag for gfx942."""
    built_for = image_tag_gfx_arch(tag)
    if built_for is None:
        return []
    wrong = sorted(arch for arch in set(gfx_archs) if arch != built_for)
    if not wrong:
        return []
    return [f"image tag {tag!r} is built for {built_for} only, but profiles target {', '.join(wrong)}"]


def _mentions_aiter(value: Any) -> bool:
    """Whether a setting value names an AITER kernel, looking inside mappings, lists and JSON strings."""
    if isinstance(value, Mapping):
        return any(_mentions_aiter(v) for v in value.values())
    if isinstance(value, (list, tuple)):
        return any(_mentions_aiter(v) for v in value)
    if isinstance(value, str):
        try:
            parsed = json.loads(value)
        except ValueError:
            return _AITER_WORD.search(value.lower()) is not None
        if isinstance(parsed, (dict, list)):
            return _mentions_aiter(parsed)
        return _AITER_WORD.search(value.lower()) is not None
    return False


def aiter_settings(engine_args: Mapping[str, Any], env_vars: Mapping[str, Any]) -> list[str]:
    """Settings that turn AITER on: a variable naming AITER not set to off, or an arg value naming an AITER kernel."""
    found = [
        name
        for name, value in env_vars.items()
        if _AITER_WORD.search(name.lower()) and str(value).strip().lower() not in _DISABLED_VALUES
    ]
    found += [f"--{name}" for name, value in engine_args.items() if _mentions_aiter(value)]
    return found


def capability_errors(
    metadata: ProfileMetadata,
    engine_args: Mapping[str, Any],
    env_vars: Mapping[str, Any],
    image_arch: str | None = None,
) -> list[str]:
    """Why the profile cannot run with its engine on the accelerator it names. Empty when it can.

    ``image_arch`` is the one GPU architecture the image serving the profile is built for
    (``image_gfx_arch()``); None when the image has no such limit.
    """
    engine = metadata.engine
    accelerator = metadata.accelerator_model
    arch = get_gfx_arch(accelerator.value) if metadata.accelerator_type == AcceleratorType.GPU else None
    errors: list[str] = []

    aiter = aiter_settings(engine_args, env_vars)
    if aiter and metadata.accelerator_type != AcceleratorType.GPU:
        errors.append(f"AITER runs on AMD GPUs only, but the profile targets {accelerator}: {', '.join(aiter)}")

    supported = ENGINE_GFX_ARCHS.get(engine)
    if supported is not None and arch not in supported:
        errors.append(
            f"{engine} images are built for {', '.join(sorted(supported))}, "
            f"not {accelerator} ({arch or metadata.accelerator_type})"
        )

    if image_arch is not None and arch != image_arch:
        errors.append(
            f"this image is built for {image_arch} only, not {accelerator} ({arch or metadata.accelerator_type})"
        )
    return errors
