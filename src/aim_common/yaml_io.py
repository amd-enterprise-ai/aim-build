# Copyright © Advanced Micro Devices, Inc., or its affiliates.
#
# SPDX-License-Identifier: MIT

"""Safe YAML load/dump that use the libyaml C bindings when PyYAML has them.

The C classes parse and emit the same documents as the pure-Python ones but are
several times faster, which matters for tooling that reads every asset YAML.
"""

from typing import Any, Iterator

import yaml

SafeLoader: type = getattr(yaml, "CSafeLoader", yaml.SafeLoader)
SafeDumper: type = getattr(yaml, "CSafeDumper", yaml.SafeDumper)


def safe_load(stream: Any) -> Any:
    """Drop-in replacement for ``yaml.safe_load``."""
    return yaml.load(stream, Loader=SafeLoader)


def safe_load_all(stream: Any) -> Iterator[Any]:
    """Drop-in replacement for ``yaml.safe_load_all``."""
    return yaml.load_all(stream, Loader=SafeLoader)


def safe_dump(data: Any, stream: Any = None, **kwargs: Any) -> Any:
    """Drop-in replacement for ``yaml.safe_dump``."""
    return yaml.dump(data, stream, Dumper=SafeDumper, **kwargs)


__all__ = ["SafeDumper", "SafeLoader", "safe_dump", "safe_load", "safe_load_all"]
