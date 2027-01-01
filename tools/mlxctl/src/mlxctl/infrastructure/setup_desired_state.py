"""What guided setup reads from, and writes to, desired state.

Setup runs for a long time between the user's review and its last change. So the
review holds every change that the plan makes to desired state, and the run
compares each step with it. Anything else that changed stops setup.
"""

from __future__ import annotations

from collections.abc import Callable, Iterator, Mapping, Sequence
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol
from urllib.parse import urlsplit

from mlxctl.application.config_schema import MlxctlConfig, validate_config
from mlxctl.application.dispatch import ApplicationError
from mlxctl.application.setup import (
    ExactSetupSelection,
    InstalledArtifacts,
    SetupPlan,
    StepState,
)
from mlxctl.infrastructure.config_store import (
    ConfigRevision,
    ConfigStore,
    semantic_diff,
)
from mlxctl.infrastructure.mutation_plan import (
    mutation_plan,
    plain,
    plan_fingerprint,
    trust_grant,
)
from mlxctl.infrastructure.runtime_supply import RuntimeCatalogue, TestedRuntimeBundle

_PROBED = "<probed during installation>"

ClientTable = Callable[[MlxctlConfig, Mapping[str, object]], Mapping[str, object]]
Setting = tuple[str, ...]


class TrustState(Protocol):
    def snapshots(self, kind: str) -> Sequence[Mapping[str, object]]: ...


@dataclass(frozen=True, slots=True)
class PlannedChange:
    """One desired-state setting that a setup step writes."""

    step: str
    setting: str
    action: str
    before: object
    after: object


@dataclass(frozen=True, slots=True)
class _Observed:
    """Desired state and the trust grants at one moment."""

    revision: str | None
    document: dict[str, object]
    trust: tuple[Mapping[str, object], ...]


@dataclass(frozen=True, slots=True)
class _Targets:
    """The installations that a plan's later steps refer to."""

    runtime_id: str
    runtime_record: Mapping[str, object]
    model_id: str


def gateway_parameters(selection: ExactSetupSelection) -> dict[str, object]:
    endpoint = urlsplit(selection.gateway_endpoint)
    return {"host": str(endpoint.hostname), "port": endpoint.port or 0}


def service_parameters(
    selection: ExactSetupSelection, runtime_id: str
) -> dict[str, object]:
    return {
        "service": selection.service_name,
        "resource": selection.service_name,
        "model_alias": selection.model_alias,
        "runtime": runtime_id,
        "route": selection.service_route,
        "activation": selection.activation,
        "pinned": selection.pinned,
        "options": plain(selection.service_options),
    }


def client_parameters(selection: ExactSetupSelection, client: str) -> dict[str, object]:
    return {
        "client": client,
        # Desired state refers to the internal service identity; the client owner
        # resolves its public Gateway route.
        "service": selection.service_name,
        "endpoint": selection.gateway_endpoint,
        "sampling_profiles": selection.sampling_profiles,
        "context_window": selection.context_window,
        **plain(selection.client_options.get(client, {})),
    }


class SetupDesiredState:
    """Relate exact setup selections to the current desired state."""

    def __init__(
        self,
        config_store: ConfigStore[MlxctlConfig],
        trust_state: TrustState,
        runtime_catalogue: RuntimeCatalogue,
        runtime_root: Path,
        client_table: ClientTable,
    ) -> None:
        self._config_store = config_store
        self._trust_state = trust_state
        self._runtime_catalogue = runtime_catalogue
        self._runtime_root = runtime_root
        self._client_table = client_table

    def installed(self, selection: ExactSetupSelection) -> InstalledArtifacts:
        """Report which of the selection's downloads are already registered."""

        config = validate_config(_valid(self._observe().document))
        bundle = self._bundle(selection)
        runtime = config.runtimes.get(bundle.bundle_id) if bundle else None
        return InstalledArtifacts(
            runtime=runtime is not None and runtime.provenance == "tested",
            model=any(
                model.provenance == "cached"
                and model.revision.repository == selection.model_repository
                and model.revision.revision == selection.model_revision
                for model in config.models.values()
            ),
        )

    def review(
        self, plan: SetupPlan, material: Mapping[str, object]
    ) -> SetupStateReview:
        """Work out every change the plan makes, without making any."""

        observed = self._observe()
        try:
            return SetupStateReview(
                plan,
                self._targets(plan.selection, material, observed.document),
                observed,
                observe=self._observe,
                history=self._config_store.history,
                client_table=self._client_table,
            )
        except (KeyError, ValueError) as error:
            raise ApplicationError(
                "invalid_setup",
                f"this setup would not produce a valid configuration: {error}",
            ) from error

    def _observe(self) -> _Observed:
        revision, document = None, {}
        if self._config_store.exists:
            snapshot = self._config_store.load()
            revision, document = snapshot.revision, snapshot.document.unwrap()
        return _Observed(
            revision, document, tuple(self._trust_state.snapshots("trust"))
        )

    def _targets(
        self,
        selection: ExactSetupSelection,
        material: Mapping[str, object],
        document: Mapping[str, object],
    ) -> _Targets:
        runtime_id = _installation_id(material.get("runtime.install"))
        bundle = self._bundle(selection)
        if runtime_id is None:
            if bundle is None:
                raise ValueError(
                    "no tested runtime bundle matches "
                    f"{selection.runtime_name} {selection.runtime_version} with lock "
                    f"{selection.runtime_lock_digest}"
                )
            runtime_id = bundle.bundle_id
        registered = _table(document, "runtimes").get(runtime_id)
        if isinstance(registered, Mapping) and set(
            registered.get("capabilities", ())
        ) != set(self._runtime_catalogue.definition(selection.runtime_name).options):
            # Registered by an mlxctl version that knew other launch options, or
            # without some of them, so checking it can change what is recorded.
            registered = {**registered, "capabilities": [_PROBED]}
        root = self._runtime_root / runtime_id
        return _Targets(
            runtime_id=runtime_id,
            runtime_record=(
                registered
                if isinstance(registered, Mapping)
                else {
                    "definition": selection.runtime_name,
                    "version": selection.runtime_version,
                    "provenance": "tested",
                    "root": str(root),
                    "launcher": [str(root / _PROBED)],
                    "capabilities": [_PROBED],
                    "bundle_id": runtime_id,
                }
            ),
            model_id=_installation_id(material.get("model.install"))
            or f"{selection.model_alias}-{selection.model_revision[:12]}",
        )

    def _bundle(self, selection: ExactSetupSelection) -> TestedRuntimeBundle | None:
        return next(
            (
                bundle
                for bundle in self._runtime_catalogue.tested_bundles
                if bundle.runtime == selection.runtime_name
                and bundle.version == selection.runtime_version
                and f"sha256:{bundle.lock_sha256}" == selection.runtime_lock_digest
            ),
            None,
        )


class SetupStateReview:
    """The reviewed changes, and the state that the run has to find."""

    def __init__(
        self,
        plan: SetupPlan,
        targets: _Targets,
        observed: _Observed,
        *,
        observe: Callable[[], _Observed],
        history: Callable[[], tuple[ConfigRevision, ...]],
        client_table: ClientTable,
    ) -> None:
        self._selection = plan.selection
        self._targets = targets
        self._seen = observed
        self._observe = observe
        self._history = history
        self._client_table = client_table
        self._journal_length = 0
        self._stop: str | None = None
        self.accepted_risks = self._reviewed_risks()
        self.identity: Mapping[str, object] = {
            "config_revision": observed.revision,
            "trust": observed.trust,
        }
        self.changes = tuple(self._plan_changes(plan))

    @property
    def runtime_id(self) -> str:
        return self._targets.runtime_id

    def guard(self, *, finished: bool = False) -> None:
        """Stop setup unless everything is as the last step left it."""

        if self._stop is not None:
            raise _changed(self._stop, finished=finished)
        actual = self._read()
        if (actual.revision, actual.trust) != (self._seen.revision, self._seen.trust):
            raise _changed(_named(_differences(self._seen, actual)), finished=finished)
        self._journal_length = len(self._history())

    def confirm(
        self, operation: str, parameters: Mapping[str, object]
    ) -> dict[str, object]:
        """Confirm one mutation with the fingerprint of the state under review."""

        plan = mutation_plan(
            operation,
            parameters,
            confirmation_required=True,
            config_revision=self._seen.revision,
            config=validate_config(_valid(self._seen.document)),
        )
        return {
            **parameters,
            "confirmed": True,
            "plan_fingerprint": plan_fingerprint(plan),
        }

    def written(
        self, step_id: str, result: Mapping[str, object], client: str = ""
    ) -> None:
        """Compare what a step changed with what the review says it changes.

        A wrong value of the step's own fails the step. Any other change is
        somebody else's: the step is done, and the next guard stops setup.
        """

        values = self._values(step_id, client, self._seen.document, result)
        expected = _Observed(
            None,
            _with(self._seen.document, values) if values else self._seen.document,
            self._trust_after(step_id, self._seen.trust),
        )
        actual = self._read()
        differences = _differences(expected, actual)
        own = [path for path, _value in values]
        if step_id == "model.trust":
            own.append(("trust", str(self._grant()["id"])))
        if any(path[: len(unit)] == unit for path in differences for unit in own):
            raise _changed(_named(differences))
        if differences or not self._is_only_writer(expected.document, values, actual):
            self._stop = _named(differences)
        self._seen = actual

    def _read(self) -> _Observed:
        try:
            return self._observe()
        except ValueError as error:
            raise _changed(f"config.toml is no longer valid ({error})") from error

    def require_gateway(self) -> None:
        """Refuse to check a Gateway other than the one that is configured."""

        wanted = gateway_parameters(self._selection)
        gateway = validate_config(_valid(self._seen.document)).gateway
        if {"host": gateway.host, "port": gateway.port} == wanted:
            return
        host, port = wanted["host"], wanted["port"]
        raise ApplicationError(
            "gateway_differs",
            f"Setup did not finish: config.toml sets the Gateway to {gateway.host} "
            f"port {gateway.port}, but this setup uses {host} port {port}. Change it "
            "back with the commands below, one at a time, or run setup with the "
            "endpoint that you want.",
            next_actions=(
                "mlxctl supervisor stop",
                f"mlxctl gateway configure --host {host} --port {port}",
                "mlxctl setup",
            ),
        )

    def _is_only_writer(
        self,
        expected: Mapping[str, object],
        values: Sequence[tuple[Setting, object]],
        actual: _Observed,
    ) -> bool:
        """Find edits that leave no changed setting, such as a new comment."""

        writes = 1 if values else 0
        if values and values[0][0][0] == "runtimes" and expected == self._seen.document:
            writes = 0  # it was registered already and is accepted as it is
        if writes and self._seen.revision is None:
            writes += 1  # creating config.toml is a write of its own
        entries = self._history()[self._journal_length :]
        revision = self._seen.revision
        for entry in entries:
            if entry.action == "recovered" or entry.previous_revision != revision:
                return False
            revision = entry.revision
        return len(entries) == writes and revision == actual.revision

    def _plan_changes(self, plan: SetupPlan) -> Iterator[PlannedChange]:
        document = self._seen.document
        for step in plan.steps:
            if step.state is StepState.COMPLETE:
                continue
            if step.id == "model.trust":
                grant = self._grant()
                known = grant in self._seen.trust
                yield PlannedChange(
                    step.id,
                    f"trust.{grant['id']}",
                    "keep" if known else "add",
                    grant if known else None,
                    grant,
                )
                continue
            clients = (
                self._selection.clients if step.id == "client.configure" else ("",)
            )
            for client in clients:
                values = self._values(step.id, client, document, None)
                for path, value in values:
                    before = _lookup(document, path)
                    yield PlannedChange(
                        step.id,
                        ".".join(path),
                        "add"
                        if before is None
                        else "keep"
                        if before == value
                        else "replace",
                        before,
                        value,
                    )
                if values:
                    document = _with(document, values)
        validate_config(_valid(document))

    def _values(
        self,
        step_id: str,
        client: str,
        document: Mapping[str, object],
        result: Mapping[str, object] | None,
    ) -> list[tuple[Setting, object]]:
        """Return the settings a step writes; the result has what it probed."""

        selection = self._selection
        targets = self._targets
        if step_id == "gateway.configure":
            return [
                (("gateway", key), value)
                for key, value in gateway_parameters(selection).items()
            ]
        if step_id == "runtime.install":
            record = dict(targets.runtime_record)
            if result is not None:
                # Anything but what the plan shows as probed has to stay the same.
                for key in ("launcher", "capabilities"):
                    if _PROBED in str(record[key]):
                        record[key] = plain(result.get(key))
            return [(("runtimes", targets.runtime_id), record)]
        if step_id == "model.install":
            return [
                (
                    ("models", targets.model_id),
                    {
                        "repository": selection.model_repository,
                        "revision": selection.model_revision,
                    },
                ),
                (
                    ("aliases", str(selection.model_alias)),
                    {"installation": targets.model_id},
                ),
            ]
        if step_id == "service.configure":
            name = selection.service_name
            parameters = service_parameters(selection, targets.runtime_id)
            del parameters["service"], parameters["resource"]
            current = _table(document, "services").get(name)
            kept = current if isinstance(current, Mapping) else {}
            return [(("services", name), {**kept, **parameters})]
        if step_id == "client.configure":
            table = self._client_table(
                validate_config(_valid(document)), client_parameters(selection, client)
            )
            return [(("clients", client), dict(table))]
        return []

    def _grant(self) -> dict[str, object]:
        return trust_grant(
            self._targets.model_id,
            self._selection.model_repository,
            self._selection.model_revision,
            self._targets.runtime_id,
            self.accepted_risks,
        )

    def _trust_after(
        self, step_id: str, trust: tuple[Mapping[str, object], ...]
    ) -> tuple[Mapping[str, object], ...]:
        if step_id != "model.trust" or self._grant() in trust:
            return trust
        return (*trust, self._grant())

    def _reviewed_risks(self) -> tuple[str, ...]:
        """Return the risks to accept, as an existing grant words them."""

        wanted = self._selection.trust_grants or ()
        if not wanted:
            return ()
        self.accepted_risks = wanted
        grant = self._grant()
        for known in self._seen.trust:
            if (known["id"], known["version"]) != (grant["id"], grant["version"]):
                continue
            accepted = known["accepted_risks"]
            assert isinstance(accepted, Sequence)
            recorded = tuple(str(risk) for risk in accepted)
            if set(recorded) != set(wanted):
                raise ApplicationError(
                    "trust_conflict",
                    f"{grant['id']} already has a trust grant for "
                    f"{', '.join(recorded) or 'no risks'}, and a recorded grant "
                    f"cannot be changed to {', '.join(wanted)}.",
                    next_actions=("run setup with the trust grants already recorded",),
                )
            return recorded
        return wanted


def _named(differences: Sequence[Setting]) -> str:
    names = [
        f"the trust grant {path[1]}" if path[0] == "trust" else ".".join(path)
        for path in differences
    ]
    if len(names) > 5:
        names = [*names[:5], f"{len(names) - 5} more"]
    return (
        f"these settings changed: {', '.join(names)}"
        if names
        else "config.toml was edited without changing a setting"
    )


def _changed(what: str, *, finished: bool = False) -> ApplicationError:
    return ApplicationError(
        "plan_changed",
        (
            "Setup ran every step, but its last check may not hold for what is "
            "configured now"
            if finished
            else "Setup stopped because its plan no longer applies"
        )
        + f": {what}. Everything that is already installed is kept. Run setup again "
        "to review a new plan; it will not download that again.",
        next_actions=("mlxctl setup",),
    )


def _differences(expected: _Observed, actual: _Observed) -> list[Setting]:
    # A table that one side lacks counts as empty there, to name its settings.
    empty = {
        name: {} if isinstance(value, Mapping) else None
        for name, value in {**expected.document, **actual.document}.items()
    }
    settings = [
        tuple(str(part) for part in change.path)
        for change in semantic_diff(
            {**empty, **expected.document}, {**empty, **actual.document}
        )
    ]
    grants = [
        ("trust", str(grant["id"]))
        for left, right in ((expected, actual), (actual, expected))
        for grant in left.trust
        if grant not in right.trust
    ]
    return settings + list(dict.fromkeys(grants))


def _installation_id(result: object) -> str | None:
    return str(result["installation_id"]) if isinstance(result, Mapping) else None


def _table(document: Mapping[str, object], name: str) -> Mapping[str, object]:
    table = document.get(name)
    return table if isinstance(table, Mapping) else {}


def _valid(document: Mapping[str, object]) -> dict[str, object]:
    """Read a document as validation would once config.toml exists."""

    return {"schema_version": 1, **document}


def _lookup(document: Mapping[str, object], path: Setting) -> object:
    return _table(document, path[0]).get(path[1])


def _with(
    document: Mapping[str, object], values: Sequence[tuple[Setting, object]]
) -> dict[str, object]:
    changed = deepcopy(_valid(document))
    for (table, key), value in values:
        changed[table] = {**_table(changed, table), key: value}
    return changed
