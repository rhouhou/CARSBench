"""Shared nested mapping utilities."""

from __future__ import annotations

import copy
from typing import Any, Mapping


def merge_nested_dicts(
    base: Mapping[str, Any],
    updates: Mapping[str, Any],
) -> dict[str, Any]:
    """
    Recursively merge two nested dictionaries.
    """
    result = copy.deepcopy(dict(base))

    for key, value in updates.items():
        if (
            key in result
            and isinstance(result[key], Mapping)
            and isinstance(value, Mapping)
        ):
            result[key] = merge_nested_dicts(result[key], value)
        else:
            result[key] = copy.deepcopy(value)

    return result
