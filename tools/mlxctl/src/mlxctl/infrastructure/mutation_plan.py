"""The resolved plan, and its fingerprint, that a confirmed mutation must match."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Mapping, Sequence
from enum import Enum
from pathlib import Path
from typing import TYPE_CHECKING, overload

from mlxctl.application.config_schema import MlxctlConfig

if TYPE_CHECKING:
    from _typeshed import DataclassInstance


def mutation_plan(
    operation: str,
    parameters: Mapping[str, object],
    *,
    confirmation_required: bool,
    config_revision: str | None,
    config: MlxctlConfig,
) -> dict[str, object]:
    """Return the plan that resolves from desired state alone.

    Operations on runtimes and models add what they resolve elsewhere.
    """

    plan: dict[str, object] = {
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
    if operation.startswith("service."):
        resource = str(parameters.get("resource", parameters.get("service", "")))
        if resource in config.services:
            plan["current"] = plain(config.services[resource])
    return plan


def trust_grant(
    model_installation: str,
    repository: str,
    revision: str,
    runtime_installation: str,
    accepted_risks: Sequence[str],
) -> dict[str, object]:
    """Return the record that trusts one Model Revision in one runtime."""

    return {
        "kind": "trust",
        "id": f"{model_installation}@{runtime_installation}",
        "version": revision,
        "model_installation": model_installation,
        "repository": repository,
        "revision": revision,
        "runtime_installation": runtime_installation,
        "accepted_risks": list(accepted_risks),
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
    if isinstance(value, Enum):
        return value.value
    if isinstance(value, Path):
        return str(value)
    return value
