"""The resolved plan, and its fingerprint, that a confirmed mutation must match."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, overload

if TYPE_CHECKING:
    from _typeshed import DataclassInstance


def mutation_plan(
    operation: str,
    parameters: Mapping[str, object],
    *,
    confirmation_required: bool,
    config_revision: str | None,
) -> dict[str, object]:
    """Return the fields every resolved plan has, whatever the operation adds."""

    return {
        "schema_version": 1,
        "operation": operation,
        "confirmation_required": confirmation_required,
        "config_revision": config_revision,
        "parameters": {
            key: plain(value)
            for key, value in parameters.items()
            if key not in {"confirmed", "plan_fingerprint"}
        },
    }


def plan_fingerprint(plan: Mapping[str, object]) -> str:
    canonical = json.dumps(
        plain(plan), sort_keys=True, separators=(",", ":"), ensure_ascii=True
    ).encode("utf-8")
    return "sha256:" + hashlib.sha256(canonical).hexdigest()


@overload
def plain(value: DataclassInstance | Mapping[str, object]) -> dict[str, object]: ...


@overload
def plain(value: object) -> object: ...


def plain(value: object) -> object:
    if hasattr(value, "__dataclass_fields__"):
        return {
            name: plain(getattr(value, name)) for name in value.__dataclass_fields__
        }
    if isinstance(value, Mapping):
        return {str(key): plain(item) for key, item in value.items()}
    if isinstance(value, (tuple, list, frozenset, set)):
        return [plain(item) for item in value]
    if isinstance(value, Path):
        return str(value)
    return value
