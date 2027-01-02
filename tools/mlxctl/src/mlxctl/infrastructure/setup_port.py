"""Concrete supported-v1 setup and removal operation orchestration.

The port keeps planning side-effect free and crosses owner boundaries only
after the exact rendered plan has been confirmed.  Its collaborators are
operation ports so composition can bind real runtime, model, desired-state,
client, Supervisor, and Gateway implementations without hiding work here.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import asdict
from typing import Protocol, cast
from uuid import uuid4

from mlxctl.application.dispatch import ApplicationError
from mlxctl.application.setup import (
    ExactSetupSelection,
    InstalledArtifacts,
    KeptItem,
    PlanExecutionError,
    PlanStep,
    RemovalInventory,
    RemovalPlan,
    SetupEvidence,
    SetupPlan,
    SetupPlanner,
    SetupPreflight,
    SetupRequest,
    StayingItems,
    StepState,
)
from mlxctl.infrastructure.mutation_plan import plain as _plain
from mlxctl.infrastructure.setup_desired_state import (
    client_parameters,
    gateway_parameters,
    service_parameters,
)


class OperationOwner(Protocol):
    """One bounded owner of named product operations."""

    def execute(
        self, operation: str, parameters: Mapping[str, object]
    ) -> Mapping[str, object]: ...


class EvidenceStore(Protocol):
    """Durable, content-free completion evidence for resumable setup."""

    def load(self) -> Sequence[SetupEvidence]: ...

    def record(self, evidence: SetupEvidence) -> object: ...


class OperationalState(Protocol):
    """Subset of OperationalStateStore used by setup evidence."""

    def put_snapshot(self, snapshot: Mapping[str, object]) -> Mapping[str, object]: ...

    def snapshots(self, kind: str) -> Sequence[Mapping[str, object]]: ...


_EVIDENCE_KIND = "setup_evidence"


class OperationalSetupEvidenceStore:
    """Persist setup evidence as immutable operational-state snapshots."""

    def __init__(self, state: OperationalState) -> None:
        self._state = state

    def load(self) -> tuple[SetupEvidence, ...]:
        return tuple(
            SetupEvidence(
                step_id=str(item["id"]),
                # Older versions kept only one record for each fingerprint.
                fingerprint=str(item.get("fingerprint", item["version"])),
                state=StepState(str(item["state"])),
                detail=str(item.get("detail", "")),
            )
            for item in self._state.snapshots(_EVIDENCE_KIND)
        )

    def record(self, evidence: SetupEvidence) -> Mapping[str, object]:
        # Snapshots are immutable, and the order they were added in says which is
        # the latest, so a step that runs again needs a version of its own.
        return self._state.put_snapshot(
            {
                "kind": _EVIDENCE_KIND,
                "id": evidence.step_id,
                "version": f"{evidence.fingerprint}#{uuid4().hex}",
                "fingerprint": evidence.fingerprint,
                "state": evidence.state.value,
                "detail": evidence.detail,
            }
        )


class StateReview(Protocol):
    """The reviewed desired-state changes of one setup plan."""

    @property
    def accepted_risks(self) -> tuple[str, ...]: ...

    @property
    def identity(self) -> Mapping[str, object]: ...

    @property
    def changes(self) -> Sequence[object]: ...

    @property
    def runtime_id(self) -> str: ...

    def guard(self, *, finished: bool = False) -> None: ...

    def require_gateway(self) -> None: ...

    def confirm(
        self, operation: str, parameters: Mapping[str, object]
    ) -> Mapping[str, object]: ...

    def written(
        self, step_id: str, result: Mapping[str, object], client: str = ""
    ) -> None: ...


class DesiredState(Protocol):
    """What setup knows about desired state before it changes anything."""

    def installed(self, selection: ExactSetupSelection) -> InstalledArtifacts: ...

    def review(
        self, plan: SetupPlan, material: Mapping[str, object]
    ) -> StateReview: ...


# Longer than the Supervisor lets a run take to become ready.
_START_CHECKS = 120
_START_CHECK_SECONDS = 0.5

PreflightProvider = Callable[[bool], SetupPreflight]
RemovalInventoryProvider = Callable[[], RemovalInventory]
KeptProvider = Callable[[], Sequence[KeptItem]]


class SetupOperationPort:
    """Preview and apply one exact, resumable supported-v1 setup plan."""

    def __init__(
        self,
        planner: SetupPlanner,
        *,
        preflight: PreflightProvider,
        runtime: OperationOwner,
        model: OperationOwner,
        config: OperationOwner,
        clients: OperationOwner,
        supervisor: OperationOwner,
        verifier: OperationOwner,
        evidence: EvidenceStore,
        removal_inventory: RemovalInventoryProvider,
        kept_after_removal: KeptProvider,
        desired_state: DesiredState,
        sleep: Callable[[float], None] = time.sleep,
    ) -> None:
        self._planner = planner
        self._preflight = preflight
        self._runtime = runtime
        self._model = model
        self._config = config
        self._clients = clients
        self._supervisor = supervisor
        self._verifier = verifier
        self._evidence = evidence
        self._removal_inventory = removal_inventory
        self._kept_after_removal = kept_after_removal
        self._desired_state = desired_state
        self._sleep = sleep

    def preview(self, parameters: Mapping[str, object]) -> Mapping[str, object]:
        plan = self._setup_plan(parameters)
        material = _restore_material(plan.evidence.values())
        return self._setup_preview(plan, self._desired_state.review(plan, material))

    def execute(
        self, operation: str, parameters: Mapping[str, object]
    ) -> Mapping[str, object]:
        if operation != "setup":
            raise ApplicationError(
                "operation_unavailable", f"{operation} is not a setup operation"
            )
        plan = self._setup_plan(parameters)
        material = _restore_material(plan.evidence.values())
        review = self._desired_state.review(plan, material)
        preview = self._setup_preview(plan, review)
        if parameters.get("confirmed") is not True or not parameters.get(
            "plan_fingerprint"
        ):
            return preview
        self._assert_plan_identity(parameters, preview)
        blocked = next(
            (step for step in plan.steps if step.state is StepState.BLOCKED), None
        )
        if blocked is not None:
            code = "offline_blocked" if plan.offline else "setup_blocked"
            raise ApplicationError(
                code,
                f"setup is blocked at {blocked.id}: {blocked.reason}",
                next_actions=("connect this Mac and retry", "mlxctl setup --help"),
            )

        results: dict[str, object] = {}

        def execute_step(step: PlanStep) -> SetupEvidence:
            review.guard()
            if step.id == "client.configure":
                result = self._configure_clients(plan.selection, review)
            else:
                result = self._execute_setup_step(plan, step, material, review)
                review.written(step.id, result)
            results[step.id] = result
            material[step.id] = result
            return SetupEvidence.complete(
                step,
                _json({"result": result}),
            )

        try:
            execution = self._planner.apply(
                plan,
                execute_step,
                record=self._evidence.record,
            )
            review.guard(finished=True)
        except PlanExecutionError as error:
            raise _setup_failure(error, plan.selection, review.runtime_id) from error
        return {
            **preview,
            "state": "complete",
            "complete": execution.complete,
            "results": _plain(results),
            "evidence": [_plain(item) for item in execution.evidence],
        }

    def preview_removal(self) -> Mapping[str, object]:
        return self._removal_preview(
            self._planner.plan_removal(self._removal_inventory())
        )

    def remove(self, parameters: Mapping[str, object]) -> Mapping[str, object]:
        plan = self._planner.plan_removal(self._removal_inventory())
        preview = self._removal_preview(plan)
        if parameters.get("confirmed") is not True or not parameters.get(
            "plan_fingerprint"
        ):
            return preview
        self._assert_plan_identity(parameters, preview)
        results: dict[str, object] = {}
        kept: list[dict[str, object]] = []
        stays: list[object] = []

        def execute_step(step: PlanStep) -> SetupEvidence:
            if step.id == "state.remove":
                # Why something stays is known only from the state deleted here.
                kept.extend(without_empty(self._kept_after_removal()))
            result = dict(self._execute_removal_step(step))
            if step.id == "state.remove":
                stays.extend(cast(Iterable[object], result.pop("stays", ())))
            results[step.id] = result
            return SetupEvidence.complete(step, _json({"result": result}))

        try:
            execution = self._planner.apply_removal(
                plan, execute_step, record=self._evidence.record
            )
        except PlanExecutionError as error:
            raise ApplicationError(
                "removal_interrupted",
                str(error),
                next_actions=("mlxctl remove",),
            ) from error
        if "state.remove" not in results:
            kept.extend(without_empty(self._kept_after_removal()))
            stays.extend(without_empty(plan.stays))
        return {
            **preview,
            "state": "complete",
            "complete": execution.complete,
            "results": _plain(results),
            "evidence": [_plain(item) for item in execution.evidence],
            "kept": kept,
            "stays": stays,
        }

    def _setup_plan(self, parameters: Mapping[str, object]) -> SetupPlan:
        profile = str(parameters.get("profile", "recommended"))
        if profile not in {"recommended", "expert"}:
            raise ApplicationError(
                "invalid_parameter", "setup profile must be recommended or expert"
            )
        offline = bool(parameters.get("offline", False))
        try:
            facts = self._preflight(offline)
            prior = tuple(self._evidence.load())
            capacity = parameters.get("capacity")
            capacity_name = str(capacity) if capacity is not None else None
            if profile == "expert":
                missing = _missing_expert_selection(parameters)
                if missing:
                    raise ValueError(
                        "expert setup requires an exact selection: "
                        + ", ".join(missing)
                    )
                selection = _selection(parameters, self._planner.expert_template)
            elif _has_selection(parameters):
                defaults, capacity_name = self._planner.defaults(facts, capacity_name)
                selection = _selection(parameters, defaults)
            else:
                selection = None
            request = SetupRequest(
                selection=selection,
                capacity_profile=capacity_name,
                noninteractive=bool(parameters.get("noninteractive", False)),
                confirmed=parameters.get("confirmed") is True,
            )
            return self._planner.plan(
                facts, request, evidence=prior, installed=self._desired_state.installed
            )
        except ValueError as error:
            raise ApplicationError("invalid_setup", str(error)) from error

    def _setup_preview(
        self, plan: SetupPlan, review: StateReview
    ) -> Mapping[str, object]:
        preview = self._planner.preview(plan)
        identity = _plan_identity(
            plan.steps,
            {
                "profile": plan.profile_name,
                "selection": _selection_value(plan.selection),
                "offline": plan.offline,
                "desired_state": {**review.identity, "changes": review.changes},
            },
        )
        return {
            "state": "review_required",
            "profile": preview.profile_name,
            "capacity": (
                {
                    "profile": preview.capacity_profile,
                    "context_window": preview.context_window,
                    "max_concurrent": preview.service_options.get("max_concurrent"),
                    "projected_kv_bytes": preview.projected_kv_bytes,
                    "prompt_cache_bytes": preview.service_options.get(
                        "prompt_cache_bytes"
                    ),
                    "description": preview.capacity_description,
                    "note": "Concurrency is the maximum number of simultaneous inference requests; idle clients use no slot and excess requests queue. With OptiQ 0.3.3, 4-7 requests retain one simultaneous prefill; 8 permits two prefills and is riskier on 48 GiB Macs.",
                }
                if preview.capacity_profile is not None
                else None
            ),
            "editable": preview.editable,
            "confirmation_required": True,
            "plan_fingerprint": identity,
            "selection": {
                "runtime": preview.runtime,
                "runtime_lock_digest": preview.runtime_lock_digest,
                "model_repository": preview.model_repository,
                "model_revision": preview.model_revision,
                "trust_grants": list(preview.trust_grants),
                "service_name": preview.service_name,
                "model_alias": preview.model_alias,
                "service_route": preview.service_route,
                "activation": preview.activation,
                "pinned": preview.pinned,
                "service_options": _plain(preview.service_options),
                "gateway_endpoint": preview.gateway_endpoint,
                "clients": list(preview.clients),
                "client_options": _plain(preview.client_options),
                "sampling_profiles": _plain(preview.sampling_profiles),
                "context_window": preview.context_window,
            },
            "preflight": _plain(plan.preflight),
            "disk": {
                "required_bytes": plan.disk.required_bytes,
                "description": plan.disk.description,
            },
            "steps": [_plain(step) for step in preview.steps],
            "desired_state": {
                "config_revision": review.identity["config_revision"],
                "changes": _plain(review.changes),
            },
            "offline_note": preview.offline_note,
        }

    def _execute_setup_step(
        self,
        plan: SetupPlan,
        step: PlanStep,
        material: Mapping[str, object],
        review: StateReview,
    ) -> Mapping[str, object]:
        selection = plan.selection
        if step.id == "preflight":
            return {"validated": True, **_plain(plan.preflight)}
        if step.id == "supervisor.activate":
            return self._supervisor.execute("supervisor.start", {"confirmed": True})
        if step.id == "runtime.install":
            result = self._runtime.execute(
                "runtime.install",
                {
                    "runtime": selection.runtime_name,
                    "channel": "tested",
                    "expected_version": selection.runtime_version,
                    "expected_lock_digest": selection.runtime_lock_digest.removeprefix(
                        "sha256:"
                    ),
                    "accept_existing": True,
                    "confirmed": True,
                },
            )
            _validate_runtime_result(selection, result)
            return result
        if step.id == "model.install":
            result = self._model.execute(
                "model.install",
                {
                    "repository": selection.model_repository,
                    "revision": selection.model_revision,
                    "alias": selection.model_alias,
                    "offline": plan.offline,
                    "confirmed": True,
                },
            )
            _validate_model_result(selection, result)
            return result
        if step.id == "model.trust":
            model = _material_result(material, "model.install")
            runtime = _material_result(material, "runtime.install")
            return self._configure(
                review,
                "model.trust",
                {
                    "resource": str(model["installation_id"]),
                    "runtime": str(runtime["installation_id"]),
                    "revision": selection.model_revision,
                    "accepted_risks": review.accepted_risks,
                },
            )
        if step.id == "service.configure":
            runtime = _material_result(material, "runtime.install")
            _material_result(material, "model.install")
            return self._configure(
                review,
                "service.create",
                service_parameters(selection, str(runtime["installation_id"])),
            )
        if step.id == "gateway.configure":
            return self._configure(
                review, "gateway.configure", gateway_parameters(selection)
            )
        if step.id == "service.start":
            return self._start_service(selection.service_name)
        if step.id == "verify.request":
            review.require_gateway()
            result = self._verifier.execute("verify.request", step.inputs)
            if result.get("ok") is not True or not result.get("text_in"):
                raise RuntimeError(
                    "the first Gateway request returned no generated text"
                )
            return result
        raise RuntimeError(f"unsupported setup step: {step.id}")

    def _start_service(self, service: str) -> Mapping[str, object]:
        # The Supervisor itself replaces a run whose configuration changed, so this
        # can find the earlier run, or a replacement that is still starting. It
        # fails a replacement that takes too long.
        for _ in range(_START_CHECKS):
            result = self._supervisor.execute("service.start", {"resource": service})
            run = result.get("run")
            state = run.get("state") if isinstance(run, Mapping) else None
            matches = result.get("matches_configuration")
            problem = result.get("launch_problem")
            if isinstance(problem, Mapping):
                unusable = problem.get("unusable")
                raise ApplicationError(
                    f"{unusable}_unusable" if unusable else "launch_unavailable",
                    f"Inference Service {service!r} "
                    + (
                        "cannot be started"
                        if state == "rejected"
                        else "runs, but it could not be started again"
                    )
                    + f": {problem.get('reason')}",
                )
            if state == "ready" and matches is True:
                return result
            if state not in {"ready", "starting"} or matches is None:
                break
            self._sleep(_START_CHECK_SECONDS)
        if state == "ready":
            raise RuntimeError(
                f"Inference Service {service!r} still runs with an earlier "
                "configuration, which the Supervisor replaces only while it has no "
                "active requests"
                if matches is False
                else f"Inference Service {service!r} was already running when the "
                "Supervisor started, so which configuration it runs with is unknown; "
                f"run `mlxctl service restart {service}` first"
            )
        error = run.get("error") if isinstance(run, Mapping) else None
        raise RuntimeError(
            f"Inference Service {service!r} did not start; its run is "
            f"{state or 'unknown'}" + (f": {error}" if error else "")
        )

    def _configure_clients(
        self, selection: ExactSetupSelection, review: StateReview
    ) -> Mapping[str, object]:
        configured = {}
        for client in selection.clients:
            review.guard()
            result = self._clients.execute(
                "client.configure",
                {**client_parameters(selection, client), "confirmed": True},
            )
            review.written("client.configure", result, client)
            configured[client] = _client_result(result)
        return configured

    def _configure(
        self, review: StateReview, operation: str, parameters: Mapping[str, object]
    ) -> Mapping[str, object]:
        try:
            return self._config.execute(
                operation, review.confirm(operation, parameters)
            )
        except ApplicationError as error:
            if error.code == "stale_plan":
                review.guard()  # says what changed since the review
            raise

    def _removal_preview(self, plan: RemovalPlan) -> Mapping[str, object]:
        # Logs and the shared model cache can grow between the preview and the
        # confirmation, and files can appear that mlxctl leaves anyway. So sizes,
        # `removes`, and `stays` are shown but not identified. The paths that the
        # user confirms are an input of the last step.
        identity = _plan_identity(
            plan.steps,
            {
                "references": plan.references,
                "retained_paths": plan.retained_paths,
                "retained_settings": plan.retained_settings,
                "kept": without_empty(plan.kept),
            },
        )
        return {
            "state": "review_required",
            "confirmation_required": True,
            "plan_fingerprint": identity,
            "steps": [_plain(step) for step in plan.steps],
            "references": _plain(plan.references),
            "freed_bytes_estimate": plan.freed_bytes_estimate,
            "retained_paths": list(plan.retained_paths),
            "retained_bytes_estimate": plan.retained_bytes_estimate,
            "retained_settings": list(plan.retained_settings),
            "kept": without_empty(plan.kept),
            "removes": [_plain(folder) for folder in plan.removes],
            "stays": without_empty(plan.stays),
        }

    def _execute_removal_step(self, step: PlanStep) -> Mapping[str, object]:
        if step.id in {"service.drain", "service.stop"}:
            results = {}
            for service in _strings(step.inputs.get("services", ())):
                results[service] = self._supervisor.execute(
                    step.id, {"resource": service, "confirmed": True}
                )
            return results
        if step.id == "supervisor.unregister":
            return self._supervisor.execute(
                "supervisor.unregister", {"confirmed": True}
            )
        if step.id == "launch_agent.remove":
            return self._supervisor.execute("launch_agent.remove", {"confirmed": True})
        if step.id == "client.remove":
            results = {}
            for client in _strings(step.inputs.get("clients", ())):
                result = dict(
                    self._clients.execute(
                        "client.remove", {"resource": client, "confirmed": True}
                    )
                )
                # The next step deletes the desired state, also of this client.
                result.pop("desired_state_retained", None)
                results[client] = result
            return results
        if step.id == "state.remove":
            paths = tuple(_strings(step.inputs.get("paths", ())))
            return self._config.execute(
                "state.remove", {"paths": paths, "confirmed": True}
            )
        raise RuntimeError(f"unsupported removal step: {step.id}")

    @staticmethod
    def _assert_plan_identity(
        parameters: Mapping[str, object], preview: Mapping[str, object]
    ) -> None:
        if parameters.get("plan_fingerprint") != preview["plan_fingerprint"]:
            raise ApplicationError(
                "plan_changed",
                "the setup or removal plan changed after review",
                next_actions=("review the newly rendered exact plan",),
            )


def without_empty(
    items: Sequence[KeptItem | StayingItems],
) -> list[dict[str, object]]:
    """Return items as mappings, without the fields that say nothing."""

    return [
        {key: value for key, value in asdict(item).items() if value is not None}
        for item in items
    ]


def _selection(
    parameters: Mapping[str, object], baseline: ExactSetupSelection
) -> ExactSetupSelection:
    supplied = parameters.get("selection")
    if isinstance(supplied, ExactSetupSelection):
        return supplied
    overrides: dict[str, object] = {}
    if supplied is not None:
        if not isinstance(supplied, Mapping):
            raise ApplicationError(
                "invalid_parameter", "setup selection must be an object"
            )
        overrides.update(supplied)
    overrides.update(
        {
            key: value
            for key, value in parameters.items()
            if key
            in {
                "runtime_name",
                "runtime_version",
                "runtime_lock_digest",
                "model_repository",
                "model_revision",
                "trust_grants",
                "service_name",
                "model_alias",
                "service_route",
                "activation",
                "pinned",
                "service_options",
                "gateway_endpoint",
                "clients",
                "client_options",
                "sampling_profiles",
                "context_window",
            }
        }
    )
    runtime_keys = {
        "runtime_name",
        "runtime_version",
        "runtime_lock_digest",
    }
    if runtime_keys & set(overrides) and not runtime_keys <= set(overrides):
        raise ApplicationError(
            "invalid_setup",
            "changing the runtime requires its name, exact version, and lock digest",
        )
    model_keys = {"model_repository", "model_revision"}
    if model_keys & set(overrides) and "trust_grants" not in overrides:
        raise ApplicationError(
            "invalid_setup",
            "changing the model requires explicit revision-scoped trust_grants",
        )
    trust = (
        _strings(overrides["trust_grants"])
        if "trust_grants" in overrides
        else baseline.trust_grants
    )
    clients = (
        _strings(overrides["clients"]) if "clients" in overrides else baseline.clients
    )
    sampling = overrides.get("sampling_profiles", baseline.sampling_profiles)
    if not isinstance(sampling, Mapping):
        raise ApplicationError("invalid_setup", "sampling_profiles must be an object")
    client_options = overrides.get("client_options", baseline.client_options)
    if not isinstance(client_options, Mapping) or not all(
        isinstance(value, Mapping) for value in client_options.values()
    ):
        raise ApplicationError("invalid_setup", "client_options must be an object")
    service_options = overrides.get("service_options", baseline.service_options)
    if not isinstance(service_options, Mapping):
        raise ApplicationError("invalid_setup", "service_options must be an object")
    service_name = str(overrides.get("service_name", baseline.service_name))
    model_alias = overrides.get("model_alias", baseline.model_alias)
    service_route = overrides.get("service_route", baseline.service_route)
    if "service_name" in overrides:
        if (
            "model_alias" not in overrides
            and baseline.model_alias == baseline.service_name
        ):
            model_alias = service_name
        if (
            "service_route" not in overrides
            and baseline.service_route == baseline.service_name
        ):
            service_route = service_name
    return ExactSetupSelection(
        runtime_name=str(overrides.get("runtime_name", baseline.runtime_name)),
        runtime_version=str(overrides.get("runtime_version", baseline.runtime_version)),
        runtime_lock_digest=str(
            overrides.get("runtime_lock_digest", baseline.runtime_lock_digest)
        ),
        model_repository=str(
            overrides.get("model_repository", baseline.model_repository)
        ),
        model_revision=str(overrides.get("model_revision", baseline.model_revision)),
        trust_grants=trust,
        service_name=service_name,
        model_alias=str(model_alias) if model_alias is not None else None,
        service_route=str(service_route) if service_route is not None else None,
        activation=str(overrides.get("activation", baseline.activation)),
        pinned=cast(bool, overrides.get("pinned", baseline.pinned)),
        service_options=service_options,
        gateway_endpoint=str(
            overrides.get("gateway_endpoint", baseline.gateway_endpoint)
        ),
        clients=clients,
        client_options=client_options,
        sampling_profiles=sampling,
        context_window=_optional_int(
            overrides.get("context_window", baseline.context_window)
        ),
    )


def _has_selection(parameters: Mapping[str, object]) -> bool:
    return "selection" in parameters or any(
        key
        in {
            "runtime_name",
            "runtime_version",
            "runtime_lock_digest",
            "model_repository",
            "model_revision",
            "trust_grants",
            "service_name",
            "model_alias",
            "service_route",
            "activation",
            "pinned",
            "service_options",
            "gateway_endpoint",
            "clients",
            "client_options",
            "sampling_profiles",
            "context_window",
        }
        for key in parameters
    )


def _missing_expert_selection(parameters: Mapping[str, object]) -> tuple[str, ...]:
    supplied = parameters.get("selection")
    if isinstance(supplied, ExactSetupSelection):
        return ()
    values: dict[str, object] = dict(supplied) if isinstance(supplied, Mapping) else {}
    values.update(parameters)
    required = (
        "runtime_name",
        "runtime_version",
        "runtime_lock_digest",
        "model_repository",
        "model_revision",
        "trust_grants",
        "service_name",
        "gateway_endpoint",
    )
    return tuple(name for name in required if name not in values)


def _validate_runtime_result(
    selection: ExactSetupSelection, result: Mapping[str, object]
) -> None:
    expected_digest = selection.runtime_lock_digest.removeprefix("sha256:")
    required = {
        "runtime": selection.runtime_name,
        "version": selection.runtime_version,
        "provenance": "tested",
        "lock_sha256": expected_digest,
    }
    mismatched = [
        key for key, expected in required.items() if result.get(key) != expected
    ]
    if mismatched or not result.get("installation_id") or not result.get("bundle_id"):
        fields = ", ".join(mismatched) or "installation_id or bundle_id"
        raise RuntimeError(f"Runtime Installation evidence did not match: {fields}")


def _validate_model_result(
    selection: ExactSetupSelection, result: Mapping[str, object]
) -> None:
    if result.get("revision") != selection.model_revision or not result.get(
        "installation_id"
    ):
        raise RuntimeError("Model Installation did not match the exact Model Revision")


def _client_result(result: Mapping[str, object]) -> Mapping[str, object]:
    """Keep which settings changed, not what the client's own files contain."""

    applied = result.get("result")
    if not isinstance(applied, Mapping):
        return {}
    return {
        "changed": applied.get("changed"),
        "changes": [change["path"] for change in applied.get("changes", ())],
    }


def _setup_failure(
    error: PlanExecutionError, selection: ExactSetupSelection, runtime_id: str
) -> ApplicationError:
    cause = error.__cause__
    code = cause.code if isinstance(cause, ApplicationError) else ""
    if isinstance(cause, ApplicationError) and code in {
        "plan_changed",
        "gateway_differs",
    }:
        return cause
    if code == "runtime_unusable":
        version = selection.runtime_version
        custom = f"{selection.runtime_name}-{version}-custom"
        return ApplicationError(
            code,
            f"{cause}. Replace the Runtime Installation with the commands below, one "
            'at a time, and then run setup again. "An OptiQ service that cannot '
            'start" in the mlxctl README explains them.',
            next_actions=(
                "mlxctl supervisor stop",
                f"mlxctl runtime update {runtime_id} --channel custom --version {version}",
                f"mlxctl runtime remove {runtime_id}",
                f"mlxctl runtime update {custom}",
                f"mlxctl runtime remove {custom}",
                "mlxctl setup",
            ),
        )
    if code == "model_unusable":
        return ApplicationError(
            code,
            f"{cause}. Repair the Model Installation with the first command below, "
            "and then run the same setup command again.",
            next_actions=(
                f"mlxctl model repair {selection.model_alias}",
                "mlxctl setup",
            ),
        )
    if code == "gateway_unreachable":
        return ApplicationError(
            code,
            f"Setup stopped at {error}. The Supervisor may still run with another "
            "Gateway address. Stop it with `mlxctl supervisor stop`, and then run the "
            "same setup command again, which starts it.",
            next_actions=("mlxctl supervisor stop", "mlxctl setup"),
        )
    return ApplicationError(
        "setup_interrupted",
        f"Setup stopped at {error}. The steps that finished are kept. Run the same "
        "setup command again: its plan shows what is left.",
        next_actions=(
            "mlxctl setup",
            *(
                (f"mlxctl service logs {selection.service_name}",)
                if error.step_id == "service.start"
                else ()
            ),
            "mlxctl operation list",
        ),
    )


def _material_result(
    material: Mapping[str, object], step_id: str
) -> Mapping[str, object]:
    result = material.get(step_id)
    if not isinstance(result, Mapping):
        # Missing persisted resume evidence is an operational failure.
        raise RuntimeError(  # noqa: TRY004
            f"matching {step_id} evidence lacks resumable material; rerun that step"
        )
    return result


def _restore_material(evidence: Iterable[SetupEvidence]) -> dict[str, object]:
    restored: dict[str, object] = {}
    for item in evidence:
        if item.state is not StepState.COMPLETE or not item.detail:
            continue
        try:
            payload = json.loads(item.detail)
        except json.JSONDecodeError:
            continue
        if isinstance(payload, Mapping) and isinstance(payload.get("result"), Mapping):
            restored[item.step_id] = dict(payload["result"])
    return restored


def _plan_identity(steps: Sequence[PlanStep], extra: Mapping[str, object]) -> str:
    payload = {
        "steps": [
            {"id": step.id, "fingerprint": step.fingerprint, "state": step.state}
            for step in steps
        ],
        **dict(extra),
    }
    return hashlib.sha256(_json(payload).encode()).hexdigest()


def _selection_value(selection: ExactSetupSelection) -> Mapping[str, object]:
    return {
        "runtime_name": selection.runtime_name,
        "runtime_version": selection.runtime_version,
        "runtime_lock_digest": selection.runtime_lock_digest,
        "model_repository": selection.model_repository,
        "model_revision": selection.model_revision,
        "trust_grants": selection.trust_grants,
        "service_name": selection.service_name,
        "model_alias": selection.model_alias,
        "service_route": selection.service_route,
        "activation": selection.activation,
        "pinned": selection.pinned,
        "service_options": selection.service_options,
        "gateway_endpoint": selection.gateway_endpoint,
        "clients": selection.clients,
        "client_options": selection.client_options,
        "sampling_profiles": selection.sampling_profiles,
        "context_window": selection.context_window,
    }


def _strings(value: object) -> tuple[str, ...]:
    if isinstance(value, str):
        return tuple(item.strip() for item in value.split(",") if item.strip())
    if isinstance(value, Sequence) and not isinstance(value, (str, bytes)):
        if not all(isinstance(item, str) and item for item in value):
            raise ApplicationError("invalid_parameter", "expected nonempty strings")
        return tuple(value)
    raise ApplicationError("invalid_parameter", "expected strings")


def _optional_int(value: object) -> int | None:
    if value is None:
        return None
    if type(value) is not int or value <= 0:
        raise ApplicationError(
            "invalid_parameter", "context_window must be a positive integer"
        )
    return value


def _json(value: object) -> str:
    return json.dumps(_plain(value), separators=(",", ":"), sort_keys=True)
