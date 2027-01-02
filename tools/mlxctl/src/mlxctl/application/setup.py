"""Supported-v1 guided setup and product removal plans.

The planner is deliberately side-effect free.  Interfaces show and edit its
exact plan, while the Supervisor executes steps and persists the returned
evidence.  This keeps interactive and noninteractive setup on one resumable
contract.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from enum import StrEnum
from ipaddress import ip_address
from types import MappingProxyType
from typing import cast
from urllib.parse import urlsplit

from mlxctl.domain.resources import ActivationPolicy, ResourceName

# Bump whenever setup must recycle mlxd to load a changed control/schema contract.
SUPERVISOR_SETUP_PROTOCOL = 3

# What these steps establish can end at any time without a record of it, so every
# setup runs them. Starting a service that runs already changes nothing.
_ALWAYS_RUN = frozenset({"service.start", "verify.request"})

# The setup steps whose results each removal step undoes.
_UNDONE_BY = {
    "client.remove": ("client.configure",),
    "supervisor.unregister": ("supervisor.activate",),
    "launch_agent.remove": ("supervisor.activate",),
    "state.remove": (
        "gateway.configure",
        "supervisor.activate",
        "runtime.install",
        "model.install",
        "model.trust",
        "service.configure",
        "client.configure",
    ),
}


class StepState(StrEnum):
    READY = "ready"
    COMPLETE = "complete"
    BLOCKED = "blocked"


@dataclass(frozen=True, slots=True)
class SetupPreflight:
    platform: str
    machine: str
    memory_bytes: int
    disk_free_bytes: int
    online: bool


@dataclass(frozen=True, slots=True)
class CapacityProfile:
    """A coherent service context, concurrency, and prompt-cache budget."""

    name: str
    title: str
    context_window: int
    max_concurrent: int
    projected_kv_bytes: int
    prompt_cache_bytes: int
    description: str

    def __post_init__(self) -> None:
        for field_name in (
            "context_window",
            "max_concurrent",
            "projected_kv_bytes",
            "prompt_cache_bytes",
        ):
            if (
                type(getattr(self, field_name)) is not int
                or getattr(self, field_name) <= 0
            ):
                raise ValueError(f"capacity {field_name} must be a positive integer")
        if not self.name or not self.title or not self.description:
            raise ValueError(
                "capacity profile name, title, and description are required"
            )


@dataclass(frozen=True, slots=True)
class ExactSetupSelection:
    runtime_name: str
    runtime_version: str
    runtime_lock_digest: str
    model_repository: str
    model_revision: str
    trust_grants: tuple[str, ...] | None
    service_name: str
    gateway_endpoint: str
    model_alias: str | None = None
    service_route: str | None = None
    activation: str = "manual"
    pinned: bool = False
    service_options: Mapping[str, object] = field(default_factory=dict)
    clients: tuple[str, ...] = ()
    client_options: Mapping[str, Mapping[str, object]] = field(default_factory=dict)
    sampling_profiles: Mapping[str, Mapping[str, object]] = field(default_factory=dict)
    context_window: int | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "model_alias", self.model_alias or self.service_name)
        object.__setattr__(
            self, "service_route", self.service_route or self.service_name
        )
        object.__setattr__(self, "clients", tuple(self.clients))
        if self.trust_grants is not None:
            object.__setattr__(self, "trust_grants", tuple(self.trust_grants))
        # Normalize raw input keys while exposing canonical string-keyed state.
        object.__setattr__(
            self,
            "client_options",
            MappingProxyType(
                {
                    str(cast(object, name)): _freeze_json_mapping(
                        settings, f"client_options.{name}"
                    )
                    for name, settings in self.client_options.items()
                }
            ),
        )
        object.__setattr__(
            self,
            "sampling_profiles",
            MappingProxyType(
                {
                    str(cast(object, name)): MappingProxyType(dict(settings))
                    for name, settings in self.sampling_profiles.items()
                }
            ),
        )
        if not isinstance(self.service_options, Mapping):
            # Setup input failures use ValueError for invalid_setup translation.
            raise ValueError("service_options must be a JSON-like object")  # noqa: TRY004
        object.__setattr__(
            self,
            "service_options",
            _freeze_json_mapping(self.service_options, "service_options"),
        )

    def validate_exact(self) -> None:
        required = {
            "runtime_name": self.runtime_name,
            "runtime_version": self.runtime_version,
            "runtime_lock_digest": self.runtime_lock_digest,
            "model_repository": self.model_repository,
            "model_revision": self.model_revision,
            "service_name": self.service_name,
            "gateway_endpoint": self.gateway_endpoint,
        }
        missing = [name for name, value in required.items() if not value]
        if missing:
            raise ValueError(f"exact setup selection requires {', '.join(missing)}")
        if self.trust_grants is None:
            raise ValueError("exact setup selection requires explicit trust_grants")
        for name in (self.service_name, self.model_alias, self.service_route):
            ResourceName(name or "")
        try:
            ActivationPolicy(self.activation)
        except (TypeError, ValueError) as error:
            raise ValueError("activation must be manual or supervisor") from error
        if type(self.pinned) is not bool:
            raise ValueError("pinned must be boolean")
        unknown_clients = sorted(set(self.clients) - {"codex", "hindsight"})
        if unknown_clients:
            raise ValueError("unsupported setup clients: " + ", ".join(unknown_clients))
        unselected_options = sorted(set(self.client_options) - set(self.clients))
        if unselected_options:
            raise ValueError(
                "client_options require selected clients: "
                + ", ".join(unselected_options)
            )
        allowed_client_options = {
            "profile",
            "provider",
            "max_concurrent",
            "sampling_profiles",
            "context_window",
        }
        for client, options in self.client_options.items():
            unknown = sorted(set(options) - allowed_client_options)
            if unknown:
                raise ValueError(
                    f"client_options.{client} has unknown fields: " + ", ".join(unknown)
                )
        if "hindsight" in self.clients and not self.client_options.get(
            "hindsight", {}
        ).get("profile"):
            raise ValueError(
                "Hindsight setup requires client_options.hindsight.profile"
            )
        max_context = self.service_options.get("max_context")
        if max_context is not None and (
            type(max_context) is not int or max_context <= 0
        ):
            raise ValueError("service_options.max_context must be a positive integer")
        if (
            self.context_window is not None
            and max_context is not None
            and self.context_window > max_context
        ):
            raise ValueError("context_window cannot exceed service_options.max_context")
        if max_context is not None:
            for client, options in self.client_options.items():
                client_context = options.get("context_window")
                if client_context is not None and (
                    type(client_context) is not int or client_context <= 0
                ):
                    raise ValueError(
                        f"client_options.{client}.context_window must be a positive integer"
                    )
                if client_context is not None and client_context > max_context:
                    raise ValueError(
                        f"client_options.{client}.context_window cannot exceed service_options.max_context"
                    )
        lock_algorithm, separator, lock_value = self.runtime_lock_digest.partition(":")
        if (
            separator != ":"
            or lock_algorithm != "sha256"
            or len(lock_value) != 64
            or any(character not in "0123456789abcdef" for character in lock_value)
        ):
            raise ValueError("runtime_lock_digest must be an exact sha256 digest")
        if len(self.model_revision) not in {40, 64}:
            raise ValueError("model_revision must be an exact commit or content digest")
        if any(
            character not in "0123456789abcdef" for character in self.model_revision
        ):
            raise ValueError("model_revision must be lowercase hexadecimal")
        endpoint = urlsplit(self.gateway_endpoint)
        try:
            address = ip_address(endpoint.hostname or "")
            port = endpoint.port
        except ValueError as error:
            raise ValueError(
                "gateway_endpoint must be a literal HTTP loopback URL"
            ) from error
        if (
            endpoint.scheme != "http"
            or not address.is_loopback
            or port is None
            or endpoint.username is not None
            or endpoint.password is not None
            or endpoint.query
            or endpoint.fragment
        ):
            raise ValueError("gateway_endpoint must be a literal HTTP loopback URL")


@dataclass(frozen=True, slots=True)
class RecommendedProfile:
    name: str
    minimum_memory_bytes: int
    selection: ExactSetupSelection
    minimum_disk_bytes: int = 0


@dataclass(frozen=True, slots=True)
class InstalledArtifacts:
    """Which downloads of a selection desired state already registers."""

    runtime: bool = False
    model: bool = False


InstalledProvider = Callable[[ExactSetupSelection], InstalledArtifacts]


@dataclass(frozen=True, slots=True)
class DiskRequirement:
    """The free disk a selection needs; None when its model's need is unknown.

    The minimum is for the model, so an installed model ends it.
    """

    minimum_bytes: int | None
    installed: InstalledArtifacts = field(default_factory=InstalledArtifacts)

    @property
    def required_bytes(self) -> int | None:
        """Return what must be free now, or None when that is not checked."""

        if self.installed.model:
            return 0 if self.installed.runtime else None
        return self.minimum_bytes

    @property
    def description(self) -> str:
        if self.installed.model and self.installed.runtime:
            return "No more disk is needed: the runtime and model are installed."
        if self.installed.model:
            return (
                "Not checked: the model is installed, and mlxctl does not know how "
                "much disk the runtime needs."
            )
        if self.minimum_bytes is None:
            return "Not checked: mlxctl does not know how much disk this model needs."
        return f"At least {_gib(self.minimum_bytes)} of free disk is required."

    def satisfied_by(self, free_bytes: int) -> bool:
        return free_bytes >= (self.required_bytes or 0)


@dataclass(frozen=True, slots=True)
class SetupRequest:
    selection: ExactSetupSelection | None = None
    capacity_profile: str | None = None
    noninteractive: bool = False
    confirmed: bool = False


@dataclass(frozen=True, slots=True)
class PlanStep:
    id: str
    title: str
    inputs: Mapping[str, object]
    fingerprint: str
    state: StepState
    reason: str = ""
    network_required: bool = False

    def __post_init__(self) -> None:
        object.__setattr__(self, "inputs", MappingProxyType(dict(self.inputs)))


@dataclass(frozen=True, slots=True)
class SetupEvidence:
    step_id: str
    fingerprint: str
    state: StepState
    detail: str = ""

    @classmethod
    def complete(cls, step: PlanStep, detail: str = "") -> SetupEvidence:
        return cls(step.id, step.fingerprint, StepState.COMPLETE, detail)

    @classmethod
    def due(cls, step_id: str) -> SetupEvidence:
        """Record that whatever a step did before no longer counts."""

        return cls(step_id, "", StepState.READY)


def counted_evidence(
    evidence: Sequence[SetupEvidence], step_id: str, fingerprint: str
) -> SetupEvidence | None:
    """Return the saved evidence that completes a step, if there is any.

    This is the only rule for it. A step replaces what its own earlier runs did,
    so only its most recent record counts, and only if its inputs still match. An
    older match would describe something that a later run has since replaced. A run
    records that the step is due before it changes anything, so a run that fails
    partway ends the older match too, and so does removing what the step did.
    """

    if step_id in _ALWAYS_RUN:
        return None

    latest = next(
        (item for item in reversed(evidence) if item.step_id == step_id), None
    )
    if (
        latest is None
        or latest.state is not StepState.COMPLETE
        or latest.fingerprint != fingerprint
    ):
        return None
    return latest


@dataclass(frozen=True, slots=True)
class SetupPlan:
    profile_name: str
    selection: ExactSetupSelection
    preflight: SetupPreflight
    steps: tuple[PlanStep, ...]
    offline: bool
    editable: bool
    confirmation_required: bool
    disk: DiskRequirement = DiskRequirement(None)
    capacity_profile: CapacityProfile | None = None
    # What completed each step that the plan shows as complete, by step ID.
    evidence: Mapping[str, SetupEvidence] = field(default_factory=dict)


@dataclass(frozen=True, slots=True)
class SetupPreview:
    profile_name: str
    editable: bool
    runtime: str
    runtime_lock_digest: str
    model_repository: str
    model_revision: str
    trust_grants: tuple[str, ...]
    service_name: str
    model_alias: str
    service_route: str
    activation: str
    pinned: bool
    service_options: Mapping[str, object]
    gateway_endpoint: str
    clients: tuple[str, ...]
    client_options: Mapping[str, Mapping[str, object]]
    sampling_profiles: Mapping[str, Mapping[str, object]]
    context_window: int | None
    steps: tuple[PlanStep, ...]
    offline_note: str
    capacity_profile: str | None = None
    projected_kv_bytes: int | None = None
    capacity_description: str = ""


@dataclass(frozen=True, slots=True)
class PlanExecutionResult:
    evidence: tuple[SetupEvidence, ...]
    complete: bool


class PlanExecutionError(RuntimeError):
    def __init__(self, step_id: str, message: str) -> None:
        super().__init__(f"{step_id}: {message}")
        self.step_id = step_id


@dataclass(frozen=True, slots=True)
class KeptItem:
    """Something that product removal leaves, and what to do about it."""

    what: str
    path: str
    reason: str
    backup_path: str | None = None
    command: str | None = None


@dataclass(frozen=True, slots=True)
class OwnedPath:
    """One file, or one whole Runtime Installation, that product removal deletes."""

    path: str
    bytes: int


@dataclass(frozen=True, slots=True)
class RemovedFolder:
    """What product removal deletes in one folder, which goes only if then empty."""

    folder: str
    items: tuple[OwnedPath, ...]
    folder_deleted: str = "only if empty"


@dataclass(frozen=True, slots=True)
class StayingItems:
    """What product removal leaves in one folder for one reason."""

    folder: str
    count: int
    names: tuple[str, ...]  # the first few
    reason: str
    note: str | None = None


@dataclass(frozen=True, slots=True)
class RemovalInventory:
    """What is there to remove.

    `product_owned_paths` names what the user confirms. `removes` and `stays` also
    show what may still change before the deletion.
    """

    running_services: tuple[str, ...] = ()
    registered: bool = False
    launch_agent: str | None = None
    client_integrations: tuple[str, ...] = ()
    product_owned_paths: tuple[str, ...] = ()
    product_owned_bytes: int = 0
    shared_cache_paths: tuple[str, ...] = ()
    shared_cache_bytes: int = 0
    references: Mapping[str, tuple[str, ...]] = field(default_factory=dict)
    unrelated_settings: tuple[str, ...] = ()
    kept: tuple[KeptItem, ...] = ()
    removes: tuple[RemovedFolder, ...] = ()
    stays: tuple[StayingItems, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "running_services", tuple(self.running_services))
        object.__setattr__(self, "client_integrations", tuple(self.client_integrations))
        object.__setattr__(self, "product_owned_paths", tuple(self.product_owned_paths))
        object.__setattr__(self, "shared_cache_paths", tuple(self.shared_cache_paths))
        object.__setattr__(self, "unrelated_settings", tuple(self.unrelated_settings))
        # Preserve normalization of raw reference keys at the input boundary.
        object.__setattr__(
            self,
            "references",
            MappingProxyType(
                {
                    str(cast(object, key)): tuple(value)
                    for key, value in self.references.items()
                }
            ),
        )


@dataclass(frozen=True, slots=True)
class RemovalPlan:
    steps: tuple[PlanStep, ...]
    references: Mapping[str, tuple[str, ...]]
    freed_bytes_estimate: int
    retained_paths: tuple[str, ...]
    retained_bytes_estimate: int
    retained_settings: tuple[str, ...]
    kept: tuple[KeptItem, ...] = ()
    removes: tuple[RemovedFolder, ...] = ()
    stays: tuple[StayingItems, ...] = ()


StepExecutor = Callable[[PlanStep], SetupEvidence]
EvidenceRecorder = Callable[[SetupEvidence], object]


class SetupPlanner:
    """Create exact guided, unattended, resume, and removal plans."""

    def __init__(
        self,
        recommended_profiles: Sequence[RecommendedProfile],
        *,
        capacity_profiles: Sequence[CapacityProfile] = (),
        default_capacity_profile: str | None = None,
    ) -> None:
        profiles = tuple(
            sorted(recommended_profiles, key=lambda item: item.minimum_memory_bytes)
        )
        if not profiles:
            raise ValueError("at least one recommended profile is required")
        for profile in profiles:
            profile.selection.validate_exact()
        self._profiles = profiles
        self._capacity_profiles = {item.name: item for item in capacity_profiles}
        if len(self._capacity_profiles) != len(tuple(capacity_profiles)):
            raise ValueError("capacity profile names must be unique")
        if (
            default_capacity_profile is not None
            and default_capacity_profile not in self._capacity_profiles
        ):
            raise ValueError("default capacity profile must name a configured profile")
        self._default_capacity_profile = default_capacity_profile

    @property
    def capacity_profiles(self) -> tuple[CapacityProfile, ...]:
        return tuple(self._capacity_profiles.values())

    @property
    def expert_template(self) -> ExactSetupSelection:
        """Return an editable shape, never an implicit machine recommendation."""

        return self._profiles[0].selection

    def plan(
        self,
        preflight: SetupPreflight,
        request: SetupRequest | None = None,
        *,
        evidence: Sequence[SetupEvidence] = (),
        installed: InstalledProvider = lambda _selection: InstalledArtifacts(),
    ) -> SetupPlan:
        self._validate_machine(preflight)
        request = request or SetupRequest()
        if request.selection is None:
            profile = self._recommend(preflight, installed)
            selection = profile.selection
        else:
            profile = None
            selection = request.selection
        capacity_name = request.capacity_profile
        if capacity_name is None and request.selection is None:
            capacity_name = self._default_capacity_profile
        capacity = self._capacity(capacity_name)
        if capacity is not None:
            selection = self._apply_capacity(selection, capacity)
        selection.validate_exact()
        if request.noninteractive:
            if request.selection is None:
                raise ValueError(
                    "noninteractive setup requires an explicit exact selection"
                )
            if not request.confirmed:
                raise ValueError("noninteractive setup must be explicitly confirmed")

        artifacts = installed(selection)
        disk = self._disk_requirement(selection, artifacts)
        if not disk.satisfied_by(preflight.disk_free_bytes):
            raise ValueError(
                f"not enough free disk for this setup. {disk.description} "
                f"{_gib(preflight.disk_free_bytes)} is free"
            )

        counted: dict[str, SetupEvidence] = {}
        specifications = self._setup_specs(preflight, selection, disk, artifacts)
        steps: list[PlanStep] = []
        dependency_blocked = False
        for step_id, title, inputs, network_required in specifications:
            fingerprint = _fingerprint(step_id, inputs)
            prior = counted_evidence(evidence, step_id, fingerprint)
            if prior is not None:
                counted[step_id] = prior
                state = StepState.COMPLETE
                reason = "Matching completion evidence is present."
            elif dependency_blocked:
                state = StepState.BLOCKED
                reason = "A required earlier step is blocked."
            elif network_required and not preflight.online:
                state = StepState.BLOCKED
                reason = "The machine is offline and no matching completion evidence is present."
                dependency_blocked = True
            else:
                state = StepState.READY
                reason = ""
            steps.append(
                PlanStep(
                    step_id, title, inputs, fingerprint, state, reason, network_required
                )
            )

        return SetupPlan(
            profile_name=profile.name if profile is not None else "custom",
            selection=selection,
            preflight=preflight,
            steps=tuple(steps),
            offline=not preflight.online,
            editable=not request.noninteractive,
            confirmation_required=not request.confirmed,
            disk=disk,
            capacity_profile=capacity,
            evidence=counted,
        )

    def defaults(
        self, preflight: SetupPreflight, capacity_name: str | None
    ) -> tuple[ExactSetupSelection, str | None]:
        """Return the selection and capacity that a user's own choices start from.

        Those choices may name another model, so the disk that the recommendation
        needs cannot refuse them here; plan() checks the resulting selection.
        """

        self._validate_machine(preflight)
        selection = self._recommend(preflight, None).selection
        capacity = self._capacity(capacity_name or self._default_capacity_profile)
        if capacity is None:
            return selection, None
        return self._apply_capacity(selection, capacity), capacity.name

    def _capacity(self, name: str | None) -> CapacityProfile | None:
        if not name:
            return None
        if name not in self._capacity_profiles:
            accepted = ", ".join(self._capacity_profiles) or "none"
            raise ValueError(
                f"unknown capacity profile {name!r}; accepted values: {accepted}"
            )
        return self._capacity_profiles[name]

    def preview(self, plan: SetupPlan) -> SetupPreview:
        selection = plan.selection
        return SetupPreview(
            profile_name=plan.profile_name,
            editable=plan.editable,
            runtime=f"{selection.runtime_name}=={selection.runtime_version}",
            runtime_lock_digest=selection.runtime_lock_digest,
            model_repository=selection.model_repository,
            model_revision=selection.model_revision,
            trust_grants=selection.trust_grants or (),
            service_name=selection.service_name,
            model_alias=selection.model_alias or selection.service_name,
            service_route=selection.service_route or selection.service_name,
            activation=selection.activation,
            pinned=selection.pinned,
            service_options=selection.service_options,
            gateway_endpoint=selection.gateway_endpoint,
            clients=selection.clients,
            client_options=selection.client_options,
            sampling_profiles=selection.sampling_profiles,
            context_window=selection.context_window,
            steps=plan.steps,
            offline_note=(
                "No completed evidence can be assumed while offline; network artifacts without matching evidence are blocked."
                if plan.offline
                else "Online preflight succeeded."
            ),
            capacity_profile=(
                plan.capacity_profile.name
                if plan.capacity_profile is not None
                else None
            ),
            projected_kv_bytes=(
                plan.capacity_profile.projected_kv_bytes
                if plan.capacity_profile is not None
                else None
            ),
            capacity_description=(
                plan.capacity_profile.description
                if plan.capacity_profile is not None
                else ""
            ),
        )

    @staticmethod
    def _apply_capacity(
        selection: ExactSetupSelection, capacity: CapacityProfile
    ) -> ExactSetupSelection:
        options = dict(selection.service_options)
        options.update(
            {
                "max_context": capacity.context_window,
                "max_concurrent": capacity.max_concurrent,
                "prompt_cache_bytes": capacity.prompt_cache_bytes,
            }
        )
        client_options = {
            name: {**settings, "context_window": capacity.context_window}
            for name, settings in selection.client_options.items()
        }
        return replace(
            selection,
            service_options=options,
            client_options=client_options,
            context_window=capacity.context_window,
        )

    def apply(
        self,
        plan: SetupPlan,
        execute: StepExecutor,
        *,
        record: EvidenceRecorder | None = None,
    ) -> PlanExecutionResult:
        """Run every step that the plan does not show as complete, and no other."""

        completed = dict(plan.evidence)
        for step in plan.steps:
            if step.state is StepState.COMPLETE:
                continue
            if step.state is StepState.BLOCKED:
                raise PlanExecutionError(step.id, step.reason)
            recorded = None if step.id in _ALWAYS_RUN else record
            try:
                if recorded is not None:
                    recorded(SetupEvidence.due(step.id))
                result = execute(step)
            except Exception as error:
                raise PlanExecutionError(step.id, str(error)) from error
            if (
                result.step_id != step.id
                or result.fingerprint != step.fingerprint
                or result.state is not StepState.COMPLETE
            ):
                raise PlanExecutionError(
                    step.id, "executor returned invalid completion evidence"
                )
            completed[step.id] = result
            if recorded is not None:
                recorded(result)
        return PlanExecutionResult(
            tuple(completed[step.id] for step in plan.steps), complete=True
        )

    def plan_removal(self, inventory: RemovalInventory) -> RemovalPlan:
        """Plan the removal of what the inventory says is there now.

        What an earlier removal did says nothing about that: setup may have run
        again since. A finished step drops out because its target is gone.
        """

        specs: list[tuple[str, str, Mapping[str, object]]] = []
        if inventory.running_services:
            specs.extend(
                (
                    (
                        "service.drain",
                        "Drain running Inference Services",
                        {"services": inventory.running_services},
                    ),
                    (
                        "service.stop",
                        "Stop running Inference Services",
                        {"services": inventory.running_services},
                    ),
                )
            )
        if inventory.registered:
            specs.append(("supervisor.unregister", "Unregister the Supervisor", {}))
        if inventory.launch_agent is not None:
            specs.append(
                (
                    "launch_agent.remove",
                    "Delete the LaunchAgent file that mlxctl wrote",
                    {"path": inventory.launch_agent},
                )
            )
        if inventory.client_integrations:
            specs.append(
                (
                    "client.remove",
                    "Remove only mlxctl-owned client fields",
                    {"clients": inventory.client_integrations},
                )
            )
        if inventory.product_owned_paths:
            specs.append(
                (
                    "state.remove",
                    "Delete the files that mlxctl made",
                    {"paths": inventory.product_owned_paths},
                )
            )
        steps = tuple(
            PlanStep(
                step_id, title, inputs, _fingerprint(step_id, inputs), StepState.READY
            )
            for step_id, title, inputs in specs
        )
        return RemovalPlan(
            steps=steps,
            references=inventory.references,
            freed_bytes_estimate=inventory.product_owned_bytes,
            retained_paths=inventory.shared_cache_paths,
            retained_bytes_estimate=inventory.shared_cache_bytes,
            retained_settings=inventory.unrelated_settings,
            kept=inventory.kept,
            removes=inventory.removes,
            stays=inventory.stays,
        )

    def apply_removal(
        self,
        plan: RemovalPlan,
        execute: StepExecutor,
        *,
        record: EvidenceRecorder,
    ) -> PlanExecutionResult:
        """Run every removal step, and make the setup steps it undoes due again."""

        def undo(step: PlanStep) -> SetupEvidence:
            for undone in _UNDONE_BY.get(step.id, ()):
                record(SetupEvidence.due(undone))
            return execute(step)

        synthetic = SetupPlan(
            profile_name="removal",
            selection=self._profiles[0].selection,
            preflight=SetupPreflight("darwin", "arm64", 0, 0, True),
            steps=plan.steps,
            offline=False,
            editable=False,
            confirmation_required=True,
        )
        return self.apply(synthetic, undo)

    def _recommend(
        self, preflight: SetupPreflight, installed: InstalledProvider | None
    ) -> RecommendedProfile:
        """Choose the largest profile that fits; without `installed`, by memory."""

        eligible = [
            profile
            for profile in self._profiles
            if profile.minimum_memory_bytes <= preflight.memory_bytes
            and (
                installed is None
                or self._disk_requirement(
                    profile.selection, installed(profile.selection)
                ).satisfied_by(preflight.disk_free_bytes)
            )
        ]
        if not eligible:
            smallest = self._profiles[0]
            raise ValueError(
                "no recommended setup profile fits this Mac: "
                f"{smallest.name!r} requires at least "
                f"{smallest.minimum_memory_bytes} bytes of memory and "
                f"{smallest.minimum_disk_bytes} bytes of free disk; "
                "use expert setup to select a smaller exact model"
            )
        return eligible[-1]

    def _disk_requirement(
        self, selection: ExactSetupSelection, installed: InstalledArtifacts
    ) -> DiskRequirement:
        known = [
            profile.minimum_disk_bytes
            for profile in self._profiles
            if (profile.selection.model_repository, profile.selection.model_revision)
            == (selection.model_repository, selection.model_revision)
        ]
        return DiskRequirement(max(known, default=None), installed)

    @staticmethod
    def _validate_machine(preflight: SetupPreflight) -> None:
        if preflight.platform != "darwin" or preflight.machine != "arm64":
            raise ValueError("mlxctl setup requires an Apple-silicon Mac")
        if preflight.memory_bytes <= 0 or preflight.disk_free_bytes < 0:
            raise ValueError("preflight memory and disk facts must be nonnegative")

    @staticmethod
    def _setup_specs(
        preflight: SetupPreflight,
        selection: ExactSetupSelection,
        disk: DiskRequirement,
        installed: InstalledArtifacts,
    ) -> tuple[tuple[str, str, Mapping[str, object], bool], ...]:
        common = {
            "runtime": selection.runtime_name,
            "runtime_version": selection.runtime_version,
            "model_repository": selection.model_repository,
            "model_revision": selection.model_revision,
            "service": selection.service_name,
            "model_alias": selection.model_alias,
            "route": selection.service_route,
            "activation": selection.activation,
            "pinned": selection.pinned,
            "options": selection.service_options,
        }
        return (
            (
                "preflight",
                "Validate this Apple-silicon Mac",
                {
                    "platform": preflight.platform,
                    "machine": preflight.machine,
                    "memory_bytes": preflight.memory_bytes,
                    # Free disk changes from one moment to the next, so the plan
                    # names what setup needs, not what was free at review.
                    "minimum_disk_bytes": (
                        "not checked"
                        if disk.minimum_bytes is None
                        else disk.minimum_bytes
                    ),
                },
                False,
            ),
            (
                "gateway.configure",
                "Configure the stable Gateway route",
                {
                    "endpoint": selection.gateway_endpoint,
                    "service": selection.service_name,
                    "route": selection.service_route,
                },
                False,
            ),
            (
                "supervisor.activate",
                "Register and visibly activate the Supervisor",
                {
                    "reason": "install runtimes, models, and start the selected service",
                    "setup_protocol": SUPERVISOR_SETUP_PROTOCOL,
                    # The Gateway takes its endpoint when the Supervisor starts.
                    "endpoint": selection.gateway_endpoint,
                },
                False,
            ),
            (
                "runtime.install",
                "Install and probe the exact Runtime Installation",
                {
                    "name": selection.runtime_name,
                    "version": selection.runtime_version,
                    "lock_digest": selection.runtime_lock_digest,
                    # What earlier versions recorded does not show that the
                    # installation can start, so it is checked once more.
                    "setup_protocol": SUPERVISOR_SETUP_PROTOCOL,
                },
                not installed.runtime,
            ),
            (
                "model.install",
                "Install and verify the exact Model Revision",
                {
                    "repository": selection.model_repository,
                    "revision": selection.model_revision,
                    "alias": selection.model_alias,
                },
                not installed.model,
            ),
            *(
                (
                    (
                        "model.trust",
                        "Trust the Model Revision in this Runtime Installation",
                        {
                            "repository": selection.model_repository,
                            "revision": selection.model_revision,
                            "alias": selection.model_alias,
                            # Trust is for one exact runtime: a new one is a new
                            # step, which the user reviews again.
                            "runtime": selection.runtime_name,
                            "runtime_version": selection.runtime_version,
                            "lock_digest": selection.runtime_lock_digest,
                            "accepted_risks": selection.trust_grants,
                        },
                        False,
                    ),
                )
                if selection.trust_grants
                else ()
            ),
            ("service.configure", "Configure the Inference Service", common, False),
            (
                "client.configure",
                "Configure selected clients",
                {
                    "clients": selection.clients,
                    "client_options": selection.client_options,
                    "service": selection.service_name,
                    "route": selection.service_route,
                    "endpoint": selection.gateway_endpoint,
                    "sampling_profiles": selection.sampling_profiles,
                    "context_window": selection.context_window,
                },
                False,
            ),
            ("service.start", "Start the Inference Service", common, False),
            (
                "verify.request",
                "Send the first real inference request through the Gateway",
                {
                    "endpoint": selection.gateway_endpoint,
                    "model": selection.service_route,
                    "request": "Reply with a short greeting.",
                },
                False,
            ),
        )


def _gib(size: int) -> str:
    return f"{size / 1024**3:.1f} GiB"


def _fingerprint(step_id: str, inputs: Mapping[str, object]) -> str:
    payload = json.dumps(
        {"step": step_id, "inputs": inputs},
        default=_json_default,
        separators=(",", ":"),
        sort_keys=True,
    ).encode()
    return hashlib.sha256(payload).hexdigest()


def _json_default(value: object) -> object:
    if isinstance(value, Mapping):
        return dict(value)
    if isinstance(value, tuple):
        return list(value)
    raise TypeError(f"unsupported plan value: {type(value).__name__}")


def _freeze_json_mapping(
    value: Mapping[str, object], scope: str
) -> Mapping[str, object]:
    frozen: dict[str, object] = {}
    for key, item in value.items():
        if not isinstance(key, str):
            # JSON input validation uses ValueError, including invalid object keys.
            raise ValueError(f"{scope} keys must be strings")  # noqa: TRY004
        frozen[key] = _freeze_json_value(item, f"{scope}.{key}")
    return MappingProxyType(frozen)


def _freeze_json_value(value: object, scope: str) -> object:
    if value is None or type(value) in {str, bool, int}:
        return value
    if type(value) is float:
        if math.isfinite(value):
            return value
        raise ValueError(f"{scope} must be finite")
    if isinstance(value, Mapping):
        return _freeze_json_mapping(value, scope)
    if isinstance(value, (list, tuple)):
        return tuple(
            _freeze_json_value(item, f"{scope}[{index}]")
            for index, item in enumerate(value)
        )
    raise ValueError(f"{scope} contains a non-JSON value")
