"""Concrete host, client, setup, and filesystem adapters for production composition."""

from __future__ import annotations

import os
import platform
import plistlib
import shutil
import stat
import subprocess
import time
from collections.abc import Callable, Collection, Iterable, Mapping
from dataclasses import fields, is_dataclass
from pathlib import Path
from types import MappingProxyType
from typing import cast

import httpx
import psutil
import tomlkit

from mlxctl.application.config_schema import (
    ClientSamplingSettings,
    ClientSettings,
    MlxctlConfig,
    validate_config,
)
from mlxctl.application.dispatch import ApplicationError
from mlxctl.application.setup import KeptItem, RemovalInventory, SetupPreflight
from mlxctl.infrastructure.client_integrations import (
    ClientConfiguration,
    CodexModelMetadata,
    LocalClientIntegrationFactory,
    SamplingProfile,
    kept_client_settings,
    records_to_remove,
)
from mlxctl.infrastructure.config_store import ConfigStore
from mlxctl.infrastructure.gateway_credential import GatewayCredential
from mlxctl.infrastructure.launchd import LaunchdAdapter
from mlxctl.infrastructure.model_profiles import ModelProfileCatalogue
from mlxctl.infrastructure.model_supply import (
    CacheInventory,
    ModelInstallation,
    ModelProvenance,
    ModelRevision,
    ModelSupply,
    shared_cache_root,
)
from mlxctl.infrastructure.operation_ports import ClientOperationPort, client_settings
from mlxctl.infrastructure.owned_files import OwnedFiles, Protection, config_error
from mlxctl.infrastructure.paths_v1 import MlxctlPaths
from mlxctl.infrastructure.setup_port import without_empty
from mlxctl.infrastructure.state_store import OperationalStateStore


class AbsoluteUvRunner:
    """Run RuntimeManager's uv commands through one verified absolute executable."""

    def __init__(self, executable: Path) -> None:
        resolved = executable.expanduser().resolve(strict=True)
        metadata = resolved.stat()
        if not stat.S_ISREG(metadata.st_mode) or not os.access(resolved, os.X_OK):
            raise ValueError("uv executable must be an executable regular file")
        self._executable = resolved

    def run(self, argv: tuple[str, ...]) -> None:
        if not argv or argv[0] != "uv":
            raise ValueError("runtime installation runner accepts only uv commands")
        subprocess.run((str(self._executable), *argv[1:]), check=True, shell=False)


class ProductionLaunchdAdapter(LaunchdAdapter):
    """Add private Supervisor output to the safe inactive LaunchAgent."""

    def __init__(self, *, supervisor_log: Path, **kwargs) -> None:
        super().__init__(**kwargs)
        if not supervisor_log.is_absolute():
            raise ValueError("Supervisor log path must be absolute")
        self._supervisor_log = supervisor_log

    def preview(self) -> bytes:
        payload = plistlib.loads(super().preview())
        payload.update(
            {
                "StandardErrorPath": str(self._supervisor_log),
                "StandardOutPath": str(self._supervisor_log),
                "Umask": 0o077,
            }
        )
        return plistlib.dumps(payload, fmt=plistlib.FMT_XML, sort_keys=True)

    def install(self) -> Path:
        parent = self._supervisor_log.parent
        parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        metadata = parent.lstat()
        if (
            not stat.S_ISDIR(metadata.st_mode)
            or stat.S_ISLNK(metadata.st_mode)
            or metadata.st_uid != os.getuid()
            or stat.S_IMODE(metadata.st_mode) & 0o022
        ):
            raise RuntimeError(
                "Supervisor log directory must be private and user-owned"
            )
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | os.O_NONBLOCK
        if hasattr(os, "O_NOFOLLOW"):
            flags |= os.O_NOFOLLOW
        descriptor = os.open(self._supervisor_log, flags, 0o600)
        try:
            log_metadata = os.fstat(descriptor)
            if (
                not stat.S_ISREG(log_metadata.st_mode)
                or log_metadata.st_uid != os.getuid()
            ):
                raise RuntimeError("Supervisor log must be a user-owned regular file")
            os.fchmod(descriptor, 0o600)
        finally:
            os.close(descriptor)
        return super().install()


class LaunchAgentRecord:
    """Keep the digest of the LaunchAgent plist in operational state."""

    def __init__(
        self,
        state_store: OperationalStateStore,
        *,
        clock: Callable[[], int] = time.time_ns,
    ) -> None:
        self._state_store = state_store
        self._clock = clock

    def digest(self, path: Path) -> str | None:
        latest = None
        for snapshot in self._state_store.snapshots("launch_agent"):
            if snapshot["id"] == str(path):
                latest = snapshot.get("sha256")
        return latest if isinstance(latest, str) else None

    def record(self, path: Path, digest: str | None) -> None:
        self._state_store.put_snapshot(
            {
                "kind": "launch_agent",
                "id": str(path),
                "version": self._clock(),
                "sha256": digest,
            }
        )


class OwnedStateRemover:
    """Delete the files that mlxctl made, and only those that were reviewed."""

    def __init__(
        self,
        owned_files: Callable[[], OwnedFiles],
        *,
        confirm_stopped: Callable[[], None],
    ) -> None:
        self._owned_files = owned_files
        self._confirm_stopped = confirm_stopped

    def execute(
        self, operation: str, parameters: Mapping[str, object]
    ) -> Mapping[str, object]:
        if operation != "state.remove" or parameters.get("confirmed") is not True:
            raise ApplicationError(
                "confirmation_required", "product state removal requires confirmation"
            )
        reviewed = {
            str(item) for item in cast(Iterable[object], parameters.get("paths", ()))
        }
        # The records being deleted are the only way to find these processes.
        self._confirm_stopped()
        # What earlier steps changed, and what mlxd did until now, counts as well.
        files = self._owned_files()
        removed = [
            str(item.path)
            for item in files.listing().items
            if (item.lasting is None or str(item.lasting) in reviewed)
            and files.delete(item)
        ]
        failed = {}
        for folder in files.listing().folders:
            if (problem := files.delete_folder(folder)) is not None:
                failed[folder] = problem
            elif not folder.exists():
                removed.append(str(folder))
        return {
            "removed_paths": removed,
            "stays": without_empty(files.left(failed)),
        }


class SystemSetupPreflight:
    """Observe the current Mac without installing or starting anything."""

    def __init__(self, paths: MlxctlPaths, *, online_probe=None) -> None:
        self._paths = paths
        self._online_probe = online_probe or hub_online

    def __call__(self, offline: bool) -> SetupPreflight:
        memory = psutil.virtual_memory()
        return SetupPreflight(
            platform=platform.system().lower(),
            machine=platform.machine().lower(),
            memory_bytes=memory.total,
            disk_free_bytes=shutil.disk_usage(self._paths.data_dir).free,
            online=False if offline else self._online_probe(),
        )


class GatewayVerificationPort:
    """Send the setup gate through the public Gateway route."""

    def __init__(self, credential: GatewayCredential | None = None) -> None:
        self._credential = credential

    def execute(
        self, operation: str, parameters: Mapping[str, object]
    ) -> Mapping[str, object]:
        if operation != "verify.request":
            raise ApplicationError("operation_unavailable", operation)
        endpoint = str(parameters["endpoint"]).rstrip("/")
        try:
            response = httpx.post(
                endpoint + "/chat/completions",
                json={
                    "model": str(parameters["model"]),
                    "messages": [
                        {"role": "user", "content": str(parameters["request"])}
                    ],
                    "temperature": 0,
                    "max_tokens": 16,
                },
                headers=(
                    {"authorization": self._credential.authorization_header()}
                    if self._credential is not None
                    else None
                ),
                timeout=120.0,
                follow_redirects=False,
                trust_env=False,
            )
        except httpx.ConnectError as error:
            raise ApplicationError(
                "gateway_unreachable", f"nothing answers at {endpoint} ({error})"
            ) from error
        response.raise_for_status()
        return {"ok": response.is_success, "text_in": _field_with_text(response)}


def _field_with_text(response: httpx.Response) -> str:
    """Name the message field that holds the text a completion generated.

    A thinking model can spend the whole token limit on reasoning. mlx-lm then
    leaves out ``message.content`` and returns only ``message.reasoning``. The
    text itself stays out of setup results, which are displayed and stored.
    """

    invalid = "Gateway returned an invalid chat-completions response: "
    try:
        payload = response.json()
    except ValueError as error:
        raise RuntimeError(invalid + "it is not JSON") from error
    choices = payload.get("choices") if isinstance(payload, Mapping) else None
    if not isinstance(choices, list) or not choices:
        raise RuntimeError(invalid + "it has no choices")
    message = choices[0].get("message") if isinstance(choices[0], Mapping) else None
    if not isinstance(message, Mapping):
        # A malformed remote response is a Gateway failure, not a caller type error.
        raise RuntimeError(invalid + "its first choice has no message")  # noqa: TRY004
    for name in ("content", "reasoning"):
        text = message.get(name)
        if text is not None and not isinstance(text, str):
            raise RuntimeError(invalid + f"message.{name} is not text")
        if text and text.strip():
            return name
    raise RuntimeError(
        "the model generated no text: message.content and message.reasoning "
        "are both missing or empty in the Gateway's response"
    )


def client_configuration(
    config: MlxctlConfig,
    name: str,
    parameters: Mapping[str, object],
    stored: ClientSettings | None,
    credential_path: Path,
) -> ClientConfiguration:
    """Resolve what a Client Integration is configured with, without side effects."""

    service_key = str(parameters.get("service") or (stored.service if stored else ""))
    service = config.services.get(service_key)
    if service is None:
        service = next(
            (
                item
                for item in config.services.values()
                if str(item.route) == service_key
            ),
            None,
        )
    if service is None:
        raise ValueError(f"unknown Inference Service or Gateway route: {service_key!r}")
    endpoint = str(
        parameters.get("endpoint")
        or f"http://{config.gateway.host}:{config.gateway.port}/v1"
    )
    alias = config.aliases[str(service.model_alias)]
    model = config.models[alias.installation_name]
    repository = model.revision.repository
    revision = model.revision.revision
    raw_sampling = parameters.get("sampling_profiles")
    if not isinstance(raw_sampling, Mapping):
        raw_sampling = stored.sampling if stored is not None else {}
    if not raw_sampling:
        raw_sampling = default_sampling(repository, revision, name)
    sampling = {
        str(profile): sampling_profile(value) for profile, value in raw_sampling.items()
    }
    display_name = (
        "Qwen3.6 35B A3B OptiQ 4-bit"
        if repository == "mlx-community/Qwen3.6-35B-A3B-OptiQ-4bit"
        else repository.rsplit("/", 1)[-1]
    )
    context_window = coherent_client_context(
        service.options.get("max_context"),
        parameters.get("context_window", stored.context_window if stored else None),
    )
    stored_codex_provider = stored.provider if stored and name == "codex" else None
    if stored_codex_provider in {None, "mlxctl-local"}:
        stored_codex_provider = "mlx-local"
    return ClientConfiguration(
        gateway_endpoint=endpoint,
        service_name=str(service.route),
        context_window=context_window,
        sampling_profiles=sampling,
        codex_provider_id=str(
            parameters.get(
                "provider",
                stored_codex_provider,
            )
        ),
        hindsight_provider=str(
            parameters.get(
                "provider",
                stored.provider if stored and name == "hindsight" else "openai",
            )
        ),
        max_concurrent=int(
            cast(
                int | str,
                parameters.get(
                    "max_concurrent",
                    stored.max_concurrent if stored and stored.max_concurrent else 1,
                ),
            )
        ),
        credential_path=credential_path,
        service_identity=str(service.name),
        codex_model=(
            CodexModelMetadata(
                slug=str(service.route),
                display_name=display_name,
                description=f"Local mlxctl-managed route for {repository}.",
            )
            if name == "codex"
            else None
        ),
    )


def client_table(value: ClientSettings) -> dict[str, object]:
    """Return a Client Integration as its desired-state table."""

    table: dict[str, object] = {
        "kind": value.kind,
        "service": value.service,
        "profile": value.profile,
        "context_window": value.context_window,
        "provider": value.provider,
        "max_concurrent": value.max_concurrent,
    }
    table = {key: item for key, item in table.items() if item is not None}
    table["sampling"] = {
        profile: {
            field.name: getattr(settings, field.name)
            for field in fields(settings)
            if getattr(settings, field.name) is not None
        }
        for profile, settings in value.sampling.items()
    }
    return table


def planned_client_table(
    config: MlxctlConfig, parameters: Mapping[str, object], credential_path: Path
) -> dict[str, object]:
    """Return the table that `client.configure` would write for these parameters."""

    name = str(parameters["client"])
    stored = config.clients.get(name)
    configuration = client_configuration(
        config, name, parameters, stored, credential_path
    )
    return client_table(client_settings(name, parameters, configuration, stored))


def client_port(
    home: Path,
    paths: MlxctlPaths,
    config_store: ConfigStore[MlxctlConfig],
    *,
    credential: GatewayCredential | None = None,
) -> ClientOperationPort:
    gateway_credential = credential or GatewayCredential(paths.gateway_credential)
    factory = LocalClientIntegrationFactory(
        codex_config_path=home / ".codex/config.toml",
        hindsight_profiles_dir=home / ".hindsight/profiles",
        ownership_dir=paths.state_dir / "clients",
    )

    def settings(name: str) -> ClientSettings | None:
        if not config_store.exists:
            return None
        return config_store.load().value.clients.get(name)

    def configuration(
        name: str,
        parameters: Mapping[str, object],
        stored: ClientSettings | None,
    ) -> ClientConfiguration:
        config = (
            config_store.load().value
            if config_store.exists
            else validate_config({"schema_version": 1})
        )
        resolved = client_configuration(
            config, name, parameters, stored, paths.gateway_credential
        )
        gateway_credential.load_or_create()
        return resolved

    def record(name: str, value: ClientSettings | None) -> None:
        if not config_store.exists:
            config_store.import_text("schema_version = 1\n")

        def edit(document) -> None:
            clients = document.setdefault("clients", tomlkit.table())
            if value is None:
                clients.pop(name, None)
                return
            clients[name] = tomlkit.item(client_table(value))

        config_store.edit(edit)

    return ClientOperationPort(
        factory,
        configuration,
        request=lambda endpoint, route, payload: client_request(
            endpoint,
            route,
            payload,
            credential=gateway_credential,
        ),
        settings=settings,
        record=record,
    )


def coherent_client_context(
    service_context: object, requested_context: object
) -> int | None:
    service_value = optional_int(service_context)
    requested_value = optional_int(requested_context)
    if (
        requested_value is not None
        and service_value is not None
        and requested_value != service_value
    ):
        raise ValueError(
            "client context_window must match the selected service max_context"
        )
    return requested_value or service_value


def client_request(
    endpoint: str,
    route: str,
    payload: Mapping[str, object],
    *,
    credential: GatewayCredential | None = None,
) -> Mapping[str, object]:
    response = httpx.post(
        endpoint.rstrip("/") + "/chat/completions",
        json={
            **dict(payload),
            "model": route,
            "messages": [
                {
                    "role": "user",
                    "content": "Respond with exactly: mlxctl client ready",
                }
            ],
        },
        headers=(
            {"authorization": credential.authorization_header()}
            if credential is not None
            else None
        ),
        timeout=120.0,
        follow_redirects=False,
        trust_env=False,
    )
    response.raise_for_status()
    value = response.json()
    if not isinstance(value, Mapping):
        # A malformed remote response is a Gateway failure, not a caller type error.
        raise RuntimeError("Gateway returned a non-object response")  # noqa: TRY004
    return dict(value)


def kept_items(
    paths: MlxctlPaths, launchd: LaunchdAdapter, *, removing: Collection[str] = ()
) -> tuple[KeptItem, ...]:
    """List what removal leaves, apart from clients that are still to be removed."""

    plist = launchd.kept_plist()
    return (
        *((plist,) if plist is not None else ()),
        *kept_client_settings(paths.state_dir / "clients", removing=removing),
    )


def removal_inventory(
    paths: MlxctlPaths,
    launchd: LaunchdAdapter,
    config_store: ConfigStore[MlxctlConfig],
    supply: ModelSupply,
    home: Path,
    *,
    surviving: Collection[str] = (),
) -> RemovalInventory:
    """Find what removal has to stop, delete, or keep.

    `surviving` names services whose process still runs, also where mlxd recorded
    the run as stopped.
    """

    paths.require_removable()
    config = removable_config(paths, config_store)
    # Every state a run went through is kept, so only the latest one is current.
    run_states = {
        str(item["service"]): item.get("state")
        for item in OperationalStateStore(paths.state_db).snapshots("service_run")
        if item.get("service")
    }
    active = {
        service
        for service, state in run_states.items()
        if state in {"starting", "ready", "unhealthy", "stopping"}
    }
    running = tuple(sorted(active.union(surviving)))
    cache = supply.inventory()
    removing = records_to_remove(paths.state_dir / "clients", config.clients)
    kept = kept_items(paths, launchd, removing=removing)
    listing = _owned_files(
        paths, config, run_states, cache, home, kept, removing=removing
    ).listing()
    return RemovalInventory(
        running_services=running,
        registered=launchd.status().registered,
        launch_agent=str(plist) if (plist := launchd.owned_plist()) else None,
        client_integrations=tuple(sorted(config.clients)),
        product_owned_paths=listing.lasting(),
        product_owned_bytes=sum(tree_size(item.path) for item in listing.items),
        shared_cache_paths=tuple(str(item.snapshot_path) for item in cache.revisions),
        shared_cache_bytes=sum(item.size_on_disk for item in cache.revisions),
        unrelated_settings=(str(home / ".codex"), str(home / ".hindsight")),
        kept=kept,
        removes=listing.removes(tree_size),
        stays=listing.stays,
    )


def files_to_remove(
    paths: MlxctlPaths,
    launchd: LaunchdAdapter,
    config_store: ConfigStore[MlxctlConfig],
    supply: ModelSupply,
    home: Path,
) -> OwnedFiles:
    """Find mlxctl's files after every other removal step, with mlxd gone."""

    runs = OperationalStateStore(paths.state_db).snapshots("service_run")
    return _owned_files(
        paths,
        removable_config(paths, config_store),
        {str(item["service"]) for item in runs if item.get("service")},
        supply.inventory(),
        home,
        kept_items(paths, launchd),
        stopped=True,
    )


def removable_config(
    paths: MlxctlPaths, config_store: ConfigStore[MlxctlConfig]
) -> MlxctlConfig:
    """Load desired state, or refuse removal if the file is not mlxctl's."""

    if not config_store.exists:
        return validate_config({"schema_version": 1})
    # Reading it through the store would first record it in the store's history.
    if error := config_error(paths.config_file):
        setting = paths.variables[0]
        raise ApplicationError(
            "invalid_config",
            f"{paths.config_file} is not a valid mlxctl configuration ({error}), so "
            f"mlxctl deleted nothing. {setting} sets the folder that it is in. If the "
            f"file belongs to another program, set {setting} to the folder that mlxctl "
            "used before. If it is mlxctl's, correct it.",
            next_actions=("mlxctl remove",),
        )
    return config_store.load().value


def _refuse_adopted_overlap(paths: MlxctlPaths, config: MlxctlConfig) -> None:
    """Refuse removal while an adopted path is in or around mlxctl's folders.

    Only the configuration says that the path is adopted, and removal deletes that.
    """

    adopted = (
        *(
            ("model uninstall", name, item.path)
            for name, item in config.models.items()
            if item.provenance == "adopted"
        ),
        *(
            ("runtime remove", name, item.root)
            for name, item in config.runtimes.items()
            if item.provenance == "adopted"
        ),
    )
    for command, name, path in adopted:
        # Once the user has moved it away, there is nothing left to keep.
        if not path or not os.path.lexists(path):
            continue
        overlap = Protection((Path(path),))
        for folder in paths.owned_dirs:
            if overlap.match(folder) is None:
                continue
            unregister = f"mlxctl {command} {name}"
            raise ApplicationError(
                "adopted_path",
                f"{path} is adopted, and it is, is in, or holds mlxctl's folder "
                f"{folder}. mlxctl changed nothing. If it is in that folder and you "
                "want to keep it, move it out. Otherwise unregister it: for each "
                "service that uses it, run `mlxctl client remove` for the clients of "
                "that service and then `mlxctl service remove`. Then run "
                f"`{unregister}`. mlxctl may then delete it if it is in that folder. "
                "Then run `mlxctl remove` again.",
                next_actions=(unregister, "mlxctl remove"),
            )


def _owned_files(
    paths: MlxctlPaths,
    config: MlxctlConfig,
    recorded_services: Iterable[str],
    cache: CacheInventory,
    home: Path,
    kept: Iterable[KeptItem],
    *,
    removing: Collection[str] = (),
    stopped: bool = False,
) -> OwnedFiles:
    _refuse_adopted_overlap(paths, config)
    protected = {
        shared_cache_root(),
        home / ".codex",
        home / ".hindsight",
        # A snapshot is in `snapshots/` in the folder of its repository.
        *(item.snapshot_path.parent.parent for item in cache.revisions),
        *(
            Path(path)
            for item in kept
            for path in (item.path, item.backup_path)
            if path
        ),
    }
    return OwnedFiles(
        paths,
        services={*config.services, *recorded_services},
        protected=protected,
        removing=removing,
        stopped=stopped,
    )


def sampling_profile(value: object) -> SamplingProfile:
    if isinstance(value, ClientSamplingSettings):
        return SamplingProfile(
            temperature=value.temperature,
            top_p=value.top_p,
            top_k=value.top_k,
            min_p=value.min_p,
            presence_penalty=value.presence_penalty,
            repetition_penalty=value.repetition_penalty,
            max_tokens=value.max_tokens,
            enable_thinking=value.enable_thinking,
            preserve_thinking=value.preserve_thinking,
            upstream_profile=value.upstream_profile,
            source_url=value.source_url,
            source_revision=value.source_revision,
        )
    if not isinstance(value, Mapping):
        # Sampling input validation consistently reports invalid values.
        raise ValueError("sampling profile must be an object")  # noqa: TRY004
    return SamplingProfile(
        temperature=optional_float(value.get("temperature")),
        top_p=optional_float(value.get("top_p")),
        top_k=optional_int(value.get("top_k")),
        min_p=optional_float(value.get("min_p")),
        presence_penalty=optional_float(value.get("presence_penalty")),
        repetition_penalty=optional_float(value.get("repetition_penalty")),
        max_tokens=optional_int(value.get("max_tokens")),
        enable_thinking=optional_bool(value.get("enable_thinking")),
        preserve_thinking=optional_bool(value.get("preserve_thinking")),
        upstream_profile=optional_string(value.get("upstream_profile")),
        source_url=optional_string(value.get("source_url")),
        source_revision=optional_string(value.get("source_revision")),
    )


_CLIENT_PROFILE_BINDINGS = {
    "codex": {"coding": "precise-coding-thinking"},
    "hindsight": {
        "verification": "non-thinking",
        "retain": "non-thinking",
        "reflect": "general-thinking",
        "consolidation": "non-thinking",
    },
}


def default_sampling(
    repository: str, revision: str, name: str
) -> Mapping[str, ClientSamplingSettings]:
    bindings = _CLIENT_PROFILE_BINDINGS.get(name)
    if bindings is None:
        raise ValueError(f"unsupported Client Integration: {name}")
    catalogue = ModelProfileCatalogue.load_builtin()
    result = {}
    for workload, profile_name in bindings.items():
        try:
            profile = catalogue.profile(repository, revision, profile_name)
        except KeyError:
            return {}
        sampling = sampling_profile(profile.parameters)
        result[workload] = ClientSamplingSettings(
            temperature=sampling.temperature,
            top_p=sampling.top_p,
            top_k=sampling.top_k,
            min_p=sampling.min_p,
            presence_penalty=sampling.presence_penalty,
            repetition_penalty=sampling.repetition_penalty,
            max_tokens=sampling.max_tokens,
            enable_thinking=sampling.enable_thinking,
            preserve_thinking=sampling.preserve_thinking,
            upstream_profile=profile.name,
            source_url=profile.source_url,
            source_revision=profile.source_revision,
        )
    return MappingProxyType(result)


def configured_model_installations(
    config: MlxctlConfig, inventory
) -> Mapping[str, ModelInstallation]:
    cached_revisions = {
        (item.repo_id, item.commit_sha): item for item in inventory.revisions
    }
    result = {}
    for name, item in config.models.items():
        revision = ModelRevision(
            item.revision.repository,
            item.revision.revision,
            item.revision.revision,
            "desired-state",
        )
        if item.provenance == "adopted":
            assert item.path is not None
            result[name] = ModelInstallation(
                revision.revision_id,
                revision,
                revision.revision_id,
                Path(item.path),
                ModelProvenance(
                    item.revision.revision,
                    item.revision.revision,
                    "external-adopted",
                ),
            )
        else:
            cached = cached_revisions.get(
                (item.revision.repository, item.revision.revision)
            )
            if cached is None:
                continue
            result[name] = ModelInstallation(
                revision.revision_id,
                revision,
                cached.revision_id,
                cached.snapshot_path,
                ModelProvenance(
                    item.revision.revision,
                    item.revision.revision,
                    "desired-state",
                ),
            )
    return result


def hub_online() -> bool:
    try:
        response = httpx.head(
            "https://huggingface.co/",
            timeout=3.0,
            follow_redirects=False,
            trust_env=False,
        )
    except httpx.HTTPError:
        return False
    return response.status_code < 500


def resolve_uv(home: Path) -> Path:
    candidates = []
    configured = os.environ.get("MLXCTL_UV_EXECUTABLE")
    if configured:
        candidates.append(Path(configured))
    discovered = shutil.which("uv")
    if discovered:
        candidates.append(Path(discovered))
    candidates.extend(
        (
            home / ".local/bin/uv",
            Path("/opt/homebrew/bin/uv"),
            Path("/usr/local/bin/uv"),
        )
    )
    for candidate in candidates:
        try:
            resolved = candidate.expanduser().resolve(strict=True)
            metadata = resolved.stat()
        except OSError:
            continue
        if stat.S_ISREG(metadata.st_mode) and os.access(resolved, os.X_OK):
            return resolved
    raise FileNotFoundError(
        "uv is required for Runtime Installation; set MLXCTL_UV_EXECUTABLE "
        "to its absolute path"
    )


def optional_int(value: object) -> int | None:
    if value is None:
        return None
    if type(value) is not int:
        raise ValueError("value must be an integer")
    return value


def optional_float(value: object) -> float | None:
    if value is None:
        return None
    if not isinstance(value, int | float) or isinstance(value, bool):
        # JSON field validation reports invalid values, including wrong JSON kinds.
        raise ValueError("value must be numeric")  # noqa: TRY004
    return float(value)


def optional_bool(value: object) -> bool | None:
    if value is None:
        return None
    if type(value) is not bool:
        raise ValueError("value must be boolean")
    return value


def optional_string(value: object) -> str | None:
    if value is None:
        return None
    if not isinstance(value, str):
        # JSON field validation reports invalid values, including wrong JSON kinds.
        raise ValueError("value must be a string")  # noqa: TRY004
    return value


def tree_size(root: Path) -> int:
    """Add up the regular files under a path, skipping any that disappear."""

    if root.is_symlink():
        return 0
    if not root.is_dir():
        return _file_size(root)
    # Unlike Path.rglob on Python 3.11 and 3.12, os.walk skips a folder that
    # disappears before it is read.
    return sum(
        _file_size(Path(folder, name))
        for folder, _folders, names in os.walk(root)
        for name in names
    )


def _file_size(path: Path) -> int:
    try:
        status = path.lstat()
    except (FileNotFoundError, NotADirectoryError):
        return 0
    return status.st_size if stat.S_ISREG(status.st_mode) else 0


def plain(value: object) -> dict[str, object]:
    if is_dataclass(value) and not isinstance(value, type):
        return {field.name: getattr(value, field.name) for field in fields(value)}
    if isinstance(value, Mapping):
        return dict(value)
    return {"value": value}
