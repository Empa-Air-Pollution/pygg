"""Small YAML helpers used across pygg."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml


class PyggSafeLoader(yaml.SafeLoader):
    """Safe YAML loader extended with tiny custom tags."""


def _construct_join(loader: yaml.Loader, node: yaml.Node) -> str:
    """Build a string by concatenating sequence items."""
    items = loader.construct_sequence(node)
    return "".join(str(item) for item in items)


def _construct_joinpath(loader: yaml.Loader, node: yaml.Node) -> str:
    """Build a path-like string by joining sequence items."""
    items = loader.construct_sequence(node)
    if not items:
        return ""

    path = Path(str(items[0]))
    for part in items[1:]:
        path = path / str(part)
    return str(path)


PyggSafeLoader.add_constructor("!join", _construct_join)
PyggSafeLoader.add_constructor("!joinpath", _construct_joinpath)


def safe_load(stream: Any) -> Any:
    """Load YAML with pygg custom tags enabled."""
    return yaml.load(stream, Loader=PyggSafeLoader)
