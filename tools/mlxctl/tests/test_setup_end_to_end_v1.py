"""Guided setup through the production composition of the CLI and mlxd.

Only these are replaced: what the Mac reports about itself, downloads (uv and the
Hub, whose cache folder is scanned for real), the probe of an installed runtime, launchctl, model processes, the Codex
executable, and the reply to the verification request. The control socket, the Gateway, desired state,
operational state, and client files are real, inside a temporary home.
"""

from __future__ import annotations

import asyncio
import contextlib
import hashlib
import json
import os
import shutil
import socket
import sqlite3
import sys
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import closing
from functools import partial
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import httpx
import psutil
import pytest
import tomlkit
from huggingface_hub import scan_cache_dir
from typer.testing import CliRunner

from mlxctl.application.catalogue import build_operation_catalogue
from mlxctl.application.dispatch import ApplicationError, OperationRequest
from mlxctl.application.setup import SetupPreflight
from mlxctl.infrastructure import (
    client_integrations,
    owned_files,
    production,
    production_host,
)
from mlxctl.infrastructure.client_integrations import record_name
from mlxctl.infrastructure.launchd import CommandResult
from mlxctl.infrastructure.local_backend import LocalOperationBackend
from mlxctl.infrastructure.model_intelligence import (
    EvidenceState,
    RepositoryFile,
    TrustSignal,
)
from mlxctl.infrastructure.model_supply import (
    CacheInventory,
    HuggingFaceHubClient,
    VerificationResult,
)
from mlxctl.infrastructure.operation_ports import ClientOperationPort
from mlxctl.infrastructure.owned_files import Area, OwnedFiles
from mlxctl.infrastructure.paths_v1 import MlxctlPaths, resolve_paths
from mlxctl.infrastructure.runtime_supply import (
    RuntimeProbeResult,
    RuntimeSupplyError,
    _locked_packages,
)
from mlxctl.infrastructure.setup_port import OperationalSetupEvidenceStore
from mlxctl.infrastructure.state_store import OperationalStateStore
from mlxctl.infrastructure.supervisor_v1 import PressureLevel, ProcessIdentity
from mlxctl.infrastructure.system_adapters import birth_token
from mlxctl.interfaces.cli import build_cli

GIB = 1024**3
BUNDLE = "optiq-0.3.3-py313-macos-arm64"
SERVICE = "qwen36-optiq"
STEPS = [
    "preflight",
    "gateway.configure",
    "supervisor.activate",
    "runtime.install",
    "model.install",
    "service.configure",
    "client.configure",
    "service.start",
    "verify.request",
]


class WrittenPaths:
    """Record the paths that Python code creates, also those that exist only briefly.

    Python reports a file opened relative to a folder by its name alone. It does not
    report the side files that SQLite creates.
    """

    def __init__(self) -> None:
        self.active: set[str] | None = None
        sys.addaudithook(self._record)  # for good: Python has no way to remove it

    def _record(self, event: str, arguments: tuple) -> None:
        if self.active is None:
            return
        created: object = None
        if event == "open":
            path, _mode, flags = arguments
            created = path if flags & os.O_CREAT else None
        elif event in {"os.mkdir", "tempfile.mkstemp", "sqlite3.connect"}:
            created = arguments[0]
        elif event in {"os.rename", "os.link", "socket.bind"}:
            created = arguments[1]
        if created != ":memory:" and isinstance(created, str | bytes | os.PathLike):
            self.active.add(os.fsdecode(created))


written = WrittenPaths()


def free_port() -> int:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        return int(listener.getsockname()[1])


class Mac:
    """A Mac with a user who runs mlxctl commands on it."""

    def __init__(self, root: Path) -> None:
        self.home = root
        self.users: set[Path] = set()  # files that a test puts in mlxctl's folders
        self.paths = MlxctlPaths(
            root / "config", root / "state", root / "data", root / "logs"
        )
        self.port = free_port()
        self.free_bytes = 200 * GIB
        self.online = True
        self.message: Mapping[str, object] = {"content": "Hello!"}
        self.pressure = "normal"
        self.fail: str | None = None
        self.during: dict[str, Callable[[], object]] = {}
        self.runtime_downloads = 0
        self.model_downloads = 0
        self.launches: list[tuple[str, ...]] = []
        self.surviving: dict[int, FakeProcess] = {}
        self.unstoppable = False
        self.load_seconds = 0.0
        self.requests = 0
        self.upstream_port: int | None = None
        self.launched_at = 0.0
        self.registered = False
        self._daemon: threading.Thread | None = None
        self._stop_daemon: Callable[[], None] = lambda: None

    def process(self, pid: int) -> psutil.Process:
        """What psutil finds when mlxctl looks for a process by itself."""

        process = self.surviving.get(pid)
        if process is None or process.poll() is not None:
            raise psutil.NoSuchProcess(pid)

        def end() -> None:
            if not self.unstoppable:
                process.terminate()

        def wait(timeout: float) -> None:
            if process.poll() is None:
                raise psutil.TimeoutExpired(timeout, pid)

        return cast(
            psutil.Process,
            SimpleNamespace(
                create_time=lambda: process.started,
                status=lambda: psutil.STATUS_RUNNING,
                uids=lambda: SimpleNamespace(real=os.getuid(), effective=os.getuid()),
                terminate=end,
                kill=end,
                wait=wait,
            ),
        )

    # The commands that the user runs

    def _dispatcher(self):
        return production.compose_local(
            paths=self.paths, home=self.home, executable=Path("/usr/bin/python3")
        ).application.dispatcher

    def preview(self, operation: str = "setup", **choices: object) -> dict:
        result = self._dispatcher().preview(
            OperationRequest(operation, self._request(operation, choices))
        )
        (plan,) = cast(Sequence[dict], result.value["plan"])
        return plan

    def confirm(self, preview: Mapping[str, object], **choices: object) -> dict:
        operation = str(preview["operation"])
        reviewed = {
            "confirmed": True,
            "plan_fingerprint": preview["plan_fingerprint"],
        }
        result = self._dispatcher().execute(
            OperationRequest(
                operation, {**self._request(operation, choices), **reviewed}
            )
        )
        return cast(dict, result.value["resource"])

    def type(self, *words: str) -> str:
        """Run a command in a terminal and return what it prints."""

        app = build_cli(
            self._dispatcher(), build_operation_catalogue(), tui_launcher=lambda: 0
        )
        result = CliRunner().invoke(app, list(words))
        assert result.exit_code == 0, result.output
        return result.output

    def setup(self, **choices: object) -> dict:
        return self.confirm(self.preview("setup", **choices), **choices)

    def _request(self, operation: str, choices: Mapping[str, object]) -> dict:
        if operation != "setup":
            return dict(choices)
        selection = cast(Mapping[str, object], choices.get("selection", {}))
        endpoint = f"http://127.0.0.1:{self.port}/v1"
        return {**choices, "selection": {"gateway_endpoint": endpoint, **selection}}

    # What the user can see and edit

    @property
    def config(self) -> dict:
        return tomlkit.parse(self.paths.config_file.read_text()).unwrap()

    def append_to_config(self, text: str) -> None:
        with self.paths.config_file.open("a") as stream:
            stream.write(text)

    @property
    def plist(self) -> Path:
        return self.home / "Library/LaunchAgents/io.nisavid.mlxd.plist"

    @property
    def trust(self) -> tuple[dict, ...]:
        return OperationalStateStore(self.paths.state_db).snapshots("trust")

    def check_written(self, created: set[str]) -> None:
        """Check that removal knows every name that mlxctl wrote in its folders."""

        clients = self.paths.state_dir / "clients"
        files = OwnedFiles(
            self.paths,
            services=[SERVICE],
            removing={record_name(path.name) for path in clients.glob("*")},
        )
        left = {
            Path(row.folder, name)
            for row in files.listing().stays
            for name in row.names
        }
        assert left - self.users == set()

        areas = {
            self.paths.config_dir: Area.CONFIG,
            self.paths.config_dir / ".config.toml.history": Area.HISTORY,
            self.paths.state_dir: Area.STATE,
            self.paths.state_dir / "clients": Area.CLIENTS,
            self.paths.data_dir: Area.DATA,
            self.paths.runtime_dir: Area.RUNTIMES,
            self.paths.log_dir: Area.LOG,
        }
        for text in created:
            path = Path(text)
            if text and "/" not in text:  # relative to a folder that is open
                assert any(files.writes(area, text) for area in Area), text
            elif path.parent in areas and path not in areas and path not in self.users:
                assert files.writes(areas[path.parent], path.name), path

    # What the tests replace

    def _hook(self, name: str) -> None:
        if name in self.during:
            self.during.pop(name)()
        if self.fail == name:
            raise RuntimeError(f"{name} was made to fail")

    def preflight(self, _offline: bool) -> SetupPreflight:
        self.free_bytes -= 4096  # something always writes to the disk
        return SetupPreflight("darwin", "arm64", 64 * GIB, self.free_bytes, self.online)

    def model_is_loaded(self) -> bool:
        return time.monotonic() - self.launched_at >= self.load_seconds

    def launchctl(self, argv: tuple[str, ...]) -> CommandResult:
        command = argv[1]
        running = self._daemon is not None and self._daemon.is_alive()
        if command == "print":
            if not self.registered:
                return CommandResult(113, "", "not found")
            return CommandResult(0, "state = running\npid = 1\n" if running else "", "")
        if self.fail == "supervisor.activate":
            return CommandResult(5, "", "launchctl was made to fail")
        if command == "bootstrap":
            self.registered = True
        elif command == "kickstart":
            self._start_daemon()
        elif command == "bootout":
            self.registered = False
            self.stop_daemon()
        return CommandResult(0, "", "")

    def _start_daemon(self) -> None:
        daemon = production.compose_daemon(paths=self.paths, home=self.home)
        make_router = daemon._router_factory

        def router(request_stop):
            self._stop_daemon = request_stop
            return make_router(request_stop)

        daemon._router_factory = router
        self._daemon = threading.Thread(
            target=lambda: asyncio.run(daemon.serve()), daemon=True
        )
        self._daemon.start()

    def stop_daemon(self) -> None:
        if self._daemon is not None:
            if self._daemon.is_alive():
                self._stop_daemon()
            self._daemon.join(30)
            assert not self._daemon.is_alive()
            self._daemon = None

    def post(self, url: str, **options: Any) -> httpx.Response:
        assert url == f"http://127.0.0.1:{self.port}/v1/chat/completions"
        self.requests += 1
        if "verify.request" in self.during:
            self.during.pop("verify.request")()
        if self.upstream_port is not None:
            with httpx.Client(trust_env=False) as client:
                return client.post(
                    url, json=options["json"], headers=options["headers"]
                )
        message = {} if self.fail == "verify.request" else self.message
        return httpx.Response(
            200,
            json={"choices": [{"message": message}]},
            request=httpx.Request("POST", url),
        )


class FakeUv:
    def __init__(self, mac: Mac) -> None:
        self._mac = mac

    def run(self, argv: tuple[str, ...]) -> None:
        if argv[1] == "venv":
            (Path(argv[-1]) / "bin").mkdir(parents=True)
            return
        self._mac._hook("runtime.install")
        self._mac.runtime_downloads += 1
        root = Path(argv[argv.index("--python") + 1]).parents[1]
        if argv[2] == "sync":
            shutil.copyfile(argv[-1], root / "installed.lock")
        launcher = root / "bin/optiq"
        launcher.write_text("runs")
        launcher.chmod(0o755)


class FakeRuntimeProbe:
    def probe(self, definition, root: Path) -> RuntimeProbeResult:
        if (root / "bin/optiq").read_text() != "runs":
            raise RuntimeSupplyError("runtime probe command failed: no interpreter")
        return RuntimeProbeResult(
            "0.3.3",
            ("bin/optiq", "serve"),
            frozenset(option.flag for option in definition.options.values())
            | {"--model", "--host", "--port"},
        )

    def packages(self, root: Path) -> Mapping[str, str]:
        return _locked_packages((root / "installed.lock").read_text())


class FakeHub:
    def __init__(self, mac: Mac) -> None:
        self._mac = mac
        self._cache = mac.home / "hub"

    def _snapshot(self, repo_id: str, revision: str) -> Path:
        name = "models--" + repo_id.replace("/", "--")
        return self._cache / name / "snapshots" / revision

    def resolve_revision(self, _repo_id, revision, *, local_files_only):
        return revision

    def snapshot_download(
        self, repo_id, revision, *, local_files_only, force_download
    ) -> Path:
        snapshot = self._snapshot(repo_id, revision)
        if not snapshot.exists():
            if local_files_only:
                raise FileNotFoundError(snapshot)
            self._mac._hook("model.install")
            self._mac.model_downloads += 1
            snapshot.mkdir(parents=True)
            (snapshot / "kv_config.json").write_text("[]")
        return snapshot

    def verify_revision(self, _repo_id, _revision, _snapshot) -> VerificationResult:
        return VerificationResult("complete", "cache-completeness", ())

    def cache_inventory(self) -> CacheInventory:
        return HuggingFaceHubClient().cache_inventory()


class FakeModelIntelligence:
    repository_files: tuple[RepositoryFile, ...] = ()

    def __init__(self, *_arguments: object) -> None:
        pass

    def inspect(self, repository: str, revision: str, **_options: object):
        return SimpleNamespace(
            identity=SimpleNamespace(repo_id=repository, commit_sha=revision),
            trust_signals=(
                TrustSignal(
                    "hub_security_scan", "info", EvidenceState.OBSERVED, "test", "clean"
                ),
            ),
            compatibility=(),
            repository_files=self.repository_files,
        )


class FakeProcess:
    def __init__(self, pid: int) -> None:
        self.pid = pid
        self.started = float(pid)
        self._exit: int | None = None

    def poll(self) -> int | None:
        return self._exit

    def terminate(self) -> None:
        self._exit = 0

    kill = terminate

    def wait(self, timeout: float) -> int:
        return 0


class FakeProcesses:
    def __init__(self, mac: Mac) -> None:
        self._mac = mac

    def allocate_loopback_port(self, _host: str) -> int:
        return self._mac.upstream_port or 9

    def launch(self, argv: Sequence[str], _environment) -> FakeProcess:
        self._mac._hook("service.start")
        self._mac.launches.append(tuple(argv))
        self._mac.launched_at = time.monotonic()
        return FakeProcess(1000 + len(self._mac.launches))

    def attach(self, pid: int) -> FakeProcess | None:
        return self._mac.surviving.get(pid)


@pytest.fixture
def mac(monkeypatch: pytest.MonkeyPatch) -> Iterator[Mac]:
    # A Unix socket path has to be short, which pytest's tmp_path is not.
    with tempfile.TemporaryDirectory(prefix="mlxctl-") as directory:
        mac = Mac(Path(directory).resolve())
        replaced = {
            "ProductionLaunchdAdapter": partial(
                production.ProductionLaunchdAdapter,
                runner=SimpleNamespace(run=lambda argv: mac.launchctl(argv)),
            ),
            "RecordedRuns": partial(
                production.RecordedRuns, process_factory=mac.process
            ),
            "SystemSetupPreflight": lambda _paths: mac.preflight,
            "HuggingFaceHubClient": lambda: FakeHub(mac),
            "ModelIntelligence": FakeModelIntelligence,
            "resolve_uv": lambda _home: Path("/unused/uv"),
            "AbsoluteUvRunner": lambda _path: FakeUv(mac),
            "SubprocessRuntimeProbe": FakeRuntimeProbe,
            "MacOSProcessLauncher": lambda **_options: FakeProcesses(mac),
            "MacOSProcessProbe": lambda: SimpleNamespace(
                identity=lambda process: ProcessIdentity(
                    process.pid, birth_token(process.started)
                ),
                identity_matches=lambda _identity: True,
                is_ready=lambda _endpoint, _timeout: mac.model_is_loaded(),
            ),
            "MacOSMemoryPressure": lambda: SimpleNamespace(
                current=lambda: PressureLevel(mac.pressure)
            ),
        }
        for name, replacement in replaced.items():
            monkeypatch.setattr(production, name, replacement)
        monkeypatch.setattr(production_host.httpx, "post", mac.post)
        monkeypatch.setattr(
            "huggingface_hub.scan_cache_dir",
            partial(scan_cache_dir, cache_dir=mac.home / "hub"),
        )

        monkeypatch.setattr(
            client_integrations,
            "_default_bundled_codex_catalog",
            lambda: {"models": [{"slug": "gpt", "base_instructions": "Be useful."}]},
        )
        monkeypatch.setattr(
            client_integrations, "_validate_codex_catalog", lambda _path: None
        )

        # These files go away with the test, so do not wait for the disk.
        monkeypatch.setattr(os, "fsync", lambda _descriptor: None)
        connect = OperationalStateStore._connect

        def connect_without_sync(store):
            connection = connect(store)
            connection.execute("PRAGMA synchronous = OFF")
            return connection

        monkeypatch.setattr(OperationalStateStore, "_connect", connect_without_sync)

        mutate = LocalOperationBackend._local_mutation

        def local_mutation(backend, request):
            mac._hook(request.name)
            return mutate(backend, request)

        monkeypatch.setattr(LocalOperationBackend, "_local_mutation", local_mutation)
        configure_client = ClientOperationPort.execute

        def client_execute(port, operation, parameters):
            mac._hook(operation)
            mac._hook(f"{operation}.{parameters.get('client')}")
            return configure_client(port, operation, parameters)

        monkeypatch.setattr(ClientOperationPort, "execute", client_execute)
        remove_state = production_host.OwnedStateRemover.execute

        def state_execute(remover, operation, parameters):
            mac._hook(operation)
            return remove_state(remover, operation, parameters)

        monkeypatch.setattr(production_host.OwnedStateRemover, "execute", state_execute)
        written.active = set()
        try:
            yield mac
            mac.fail = None
            mac.stop_daemon()
        finally:
            created, written.active = written.active, None
        mac.check_written(created)


def states(preview: Mapping[str, object]) -> dict[str, str]:
    steps = cast(Sequence[Mapping[str, str]], preview["steps"])
    return {step["id"]: step["state"] for step in steps}


def ready(preview: Mapping[str, object]) -> list[str]:
    return [step for step, state in states(preview).items() if state == "ready"]


def changes(preview: Mapping[str, object]) -> dict[str, dict]:
    desired = cast(Mapping[str, Sequence[dict]], preview["desired_state"])
    return {change["setting"]: change for change in desired["changes"]}


ALWAYS = ["service.start", "verify.request"]


def test_new_user_gets_a_working_service_and_a_rerun_changes_nothing(mac: Mac) -> None:
    preview = mac.preview()
    assert ready(preview) == STEPS
    assert not mac.paths.config_file.exists()

    result = mac.confirm(preview)

    json.dumps(result)
    assert result["state"] == "complete"
    assert list(result["results"]) == STEPS
    planned = changes(preview)
    assert mac.config["services"][SERVICE] == planned[f"services.{SERVICE}"]["after"]
    assert mac.config["clients"]["codex"] == planned["clients.codex"]["after"]
    assert mac.config["gateway"] == {"host": "127.0.0.1", "port": mac.port}
    assert (mac.runtime_downloads, mac.model_downloads, len(mac.launches)) == (1, 1, 1)

    before = mac.paths.config_file.read_bytes()
    rerun = mac.preview()
    assert ready(rerun) == ALWAYS
    assert changes(rerun) == {}
    assert mac.confirm(rerun)["state"] == "complete"
    assert mac.requests == 2
    assert mac.paths.config_file.read_bytes() == before
    assert (mac.runtime_downloads, mac.model_downloads, len(mac.launches)) == (1, 1, 1)


FAILURES = {
    "gateway.configure": "gateway.configure",
    "supervisor.activate": "supervisor.activate",
    "runtime.install": "runtime.install",
    "model.install": "model.install",
    "model.trust": "model.trust",
    "service.configure": "service.create",
    "client.configure": "client.configure",
    "service.start": "service.start",
    "verify.request": "verify.request",
}


@pytest.mark.parametrize("step", FAILURES)
def test_setup_that_fails_at_a_step_continues_there(mac: Mac, step: str) -> None:
    trusted = {"selection": {"trust_grants": ("remote_code",)}}
    steps = list(states(mac.preview(**trusted)))
    mac.fail = FAILURES[step]

    with pytest.raises(ApplicationError, match=step.replace(".", r"\.")) as raised:
        mac.setup(**trusted)
    assert raised.value.code == "setup_interrupted"
    assert "Run the same setup command again" in raised.value.message

    mac.fail = None
    rerun = mac.preview(**trusted)
    assert (
        ready(rerun)
        == steps[steps.index(min(step, "service.start", key=steps.index)) :]
    )
    assert mac.confirm(rerun, **trusted)["state"] == "complete"
    assert (mac.runtime_downloads, mac.model_downloads) == (1, 1)


def test_trust_is_granted_for_the_exact_runtime(mac: Mac) -> None:
    trusted = {"selection": {"trust_grants": ("remote_code",)}}
    preview = mac.preview(**trusted)
    identity = f"{SERVICE}-70a3aa32c7fe@{BUNDLE}"
    planned = changes(preview)[f"trust.{identity}"]
    assert (planned["action"], planned["before"]) == ("add", None)

    mac.confirm(preview, **trusted)

    assert [grant["id"] for grant in mac.trust] == [identity]
    assert mac.trust[0] == planned["after"]
    assert mac.trust[0]["runtime_installation"] == BUNDLE


def test_a_recorded_trust_grant_cannot_be_changed_silently(mac: Mac) -> None:
    mac.setup(selection={"trust_grants": ("remote_code",)})

    with pytest.raises(ApplicationError) as raised:
        mac.preview(selection={"trust_grants": ("remote_code", "pickle")})

    assert raised.value.code == "trust_conflict"


def grant_trust(mac: Mac) -> None:
    OperationalStateStore(mac.paths.state_db).put_snapshot(
        {
            "kind": "trust",
            "id": "other@runtime",
            "version": "1" * 40,
            "accepted_risks": ["remote_code"],
        }
    )


CHANGES_DURING_SETUP = {
    "trust grant": (grant_trust, "the trust grant other@runtime"),
    "new key": (
        lambda mac: mac.append_to_config("\n[models.mine]\n" + OTHER_MODEL),
        "models.mine",
    ),
    "changed key": (
        lambda mac: mac.paths.config_file.write_text(
            mac.paths.config_file.read_text().replace(f"port = {mac.port}", "port = 9")
        ),
        "gateway.port",
    ),
    "comment": (
        lambda mac: mac.append_to_config("\n# a note\n"),
        "config.toml was edited without changing a setting",
    ),
}
OTHER_MODEL = f'repository = "someone/else"\nrevision = "{"3" * 40}"\n'


@pytest.mark.parametrize("download", ["runtime.install", "model.install"])
@pytest.mark.parametrize("change", CHANGES_DURING_SETUP)
def test_a_change_during_a_download_stops_setup(
    mac: Mac, change: str, download: str
) -> None:
    edit, named = CHANGES_DURING_SETUP[change]
    mac.during[download] = partial(edit, mac)

    with pytest.raises(ApplicationError) as raised:
        mac.setup()

    assert raised.value.code == "plan_changed"
    assert named in raised.value.message
    assert "will not download that again" in raised.value.message
    assert mac.launches == []
    assert SERVICE not in mac.config.get("services", {})

    rerun = mac.preview()
    assert ready(rerun)[0] == STEPS[STEPS.index(download) + 1]
    if change != "changed key":  # that one moved the running Gateway's endpoint
        assert mac.confirm(rerun)["state"] == "complete"
    assert (mac.runtime_downloads, mac.model_downloads) == (1, 1) or (
        change == "changed key"
    )


@pytest.mark.parametrize("change", CHANGES_DURING_SETUP)
def test_a_change_during_the_last_step_is_not_reported_as_complete(
    mac: Mac, change: str
) -> None:
    edit, named = CHANGES_DURING_SETUP[change]
    mac.during["verify.request"] = partial(edit, mac)

    with pytest.raises(ApplicationError) as raised:
        mac.setup()

    assert raised.value.code == "plan_changed"
    assert raised.value.message.startswith("Setup ran every step, but")
    assert named in raised.value.message


def test_a_change_between_review_and_confirmation_is_refused(mac: Mac) -> None:
    mac.paths.prepare()
    mac.paths.config_file.write_text("schema_version = 1\n")
    preview = mac.preview()
    mac.append_to_config("# a note\n")

    with pytest.raises(ApplicationError) as raised:
        mac.confirm(preview)

    assert raised.value.code == "stale_plan"
    assert mac.runtime_downloads == 0


def test_an_invalid_edit_during_the_download_does_not_repeat_it(mac: Mac) -> None:
    mac.during["runtime.install"] = lambda: mac.append_to_config("\nnot toml\n")
    with pytest.raises(ApplicationError):
        mac.setup()

    text = mac.paths.config_file.read_text()
    mac.paths.config_file.write_text(text.replace("\nnot toml\n", ""))

    assert mac.setup()["state"] == "complete"
    assert mac.runtime_downloads == 1


def test_plan_shows_the_service_it_replaces(mac: Mac) -> None:
    mac.setup()
    before = mac.config["services"][SERVICE]

    preview = mac.preview(capacity="long-context")
    change = changes(preview)[f"services.{SERVICE}"]
    mac.confirm(preview, capacity="long-context")

    assert (change["action"], change["before"]) == ("replace", before)
    assert change["after"]["options"]["max_context"] == 196_608
    assert mac.config["services"][SERVICE] == change["after"]


def test_setup_waits_for_the_run_with_the_reviewed_configuration(mac: Mac) -> None:
    mac.setup()
    mac.load_seconds = 1.5

    assert mac.setup(capacity="long-context")["state"] == "complete"

    assert len(mac.launches) == 2
    assert "196608" in mac.launches[-1]


def test_setup_fails_when_only_the_earlier_configuration_runs(mac: Mac) -> None:
    mac.setup()
    mac.fail = "service.start"

    with pytest.raises(ApplicationError, match="did not start; its run is failed"):
        mac.setup(capacity="long-context")

    mac.fail = None
    preview = mac.preview()
    assert ready(preview)[-2:] == ALWAYS
    assert mac.confirm(preview)["state"] == "complete"
    assert "131072" in mac.launches[-1]
    assert mac.requests == 2


def run_repairs(mac: Mac, commands: Sequence[str]) -> None:
    for command in commands:
        _mlxctl, group, action, *words = command.split()
        parameters: dict[str, object] = {}
        if words and not words[0].startswith("--"):
            parameters["resource"] = words.pop(0)
        for name, value in zip(words[::2], words[1::2], strict=True):
            parameters[name.removeprefix("--")] = value
        mac.confirm(mac.preview(f"{group}.{action}", **parameters), **parameters)
        if (group, action) == ("supervisor", "stop"):
            mac.stop_daemon()  # waits for it to exit


MODEL_IS_MISSING = f"model installation '{SERVICE}-70a3aa32c7fe' is unavailable"


@pytest.mark.parametrize("stopped", [False, True], ids=["running", "stopped"])
@pytest.mark.parametrize(
    ("damage", "code", "reason"),
    [
        (
            lambda mac: [shutil.rmtree(path) for path in mac.home.glob("hub/*")],
            "model_unusable",
            MODEL_IS_MISSING,
        ),
        (
            lambda mac: shutil.rmtree(mac.home / "hub"),
            "model_unusable",
            MODEL_IS_MISSING,
        ),
        (
            lambda mac: (mac.paths.runtime_dir / BUNDLE / "bin/optiq").unlink(),
            "runtime_unusable",
            "runtime launcher is not inside the exact installation: ",
        ),
    ],
    ids=["model", "cache-folder", "runtime"],
)
def test_setup_says_why_a_service_cannot_be_started_now(
    mac: Mac, damage: Callable[[Mac], object], code: str, reason: str, stopped: bool
) -> None:
    mac.setup()
    if stopped:
        mac.confirm(mac.preview("service.stop", resource=SERVICE), resource=SERVICE)
    damage(mac)

    with pytest.raises(ApplicationError) as raised:
        mac.setup()

    assert raised.value.code == code
    assert reason in raised.value.message
    assert ("cannot be started:" in raised.value.message) is stopped
    assert ("runs, but it could not be" in raised.value.message) is not stopped
    assert mac.requests == 1

    *repairs, again = raised.value.next_actions
    assert again == "mlxctl setup"
    run_repairs(mac, repairs)
    assert mac.setup()["state"] == "complete"
    assert mac.requests == 2


def end_mlxd_alone(mac: Mac) -> FakeProcess:
    """End mlxd as if it had not stopped the model process."""

    store = OperationalStateStore(mac.paths.state_db)
    runs = store.snapshots("service_run")
    (live,) = (item for item in runs if item["state"] == "ready")
    mac.stop_daemon()
    pid = cast(int, live["pid"])
    process = mac.surviving[pid] = FakeProcess(pid)
    store.put_snapshot({**live, "version": "recovered"})
    return process


def test_recovered_run_stops_under_memory_pressure_without_the_model_cache(
    mac: Mac,
) -> None:
    mac.setup()
    process = end_mlxd_alone(mac)
    shutil.rmtree(mac.home / "hub")
    mac.confirm(mac.preview("supervisor.start"))
    assert process.poll() is None

    mac.pressure = "critical"

    deadline = time.monotonic() + 15
    while process.poll() is None and time.monotonic() < deadline:
        time.sleep(0.05)
    assert process.poll() is not None


def test_removal_works_without_the_model_cache(mac: Mac) -> None:
    mac.setup()
    shutil.rmtree(mac.home / "hub")

    removal = mac.preview("remove")

    assert ready(removal) == REMOVAL
    assert removal["retained_paths"] == []
    assert mac.confirm(removal)["state"] == "complete"


@pytest.mark.parametrize("field", ["content", "reasoning"])
def test_setup_neither_returns_nor_stores_the_generated_text(
    mac: Mac, field: str
) -> None:
    mac.message = {field: "Hi [/INST] there"}

    result = mac.setup()

    assert result["results"]["verify.request"] == {"ok": True, "text_in": field}
    assert "INST" not in json.dumps(result)
    # Stop the writer, so nothing moves between database files during the scan.
    mac.stop_daemon()
    stored = []
    for path in mac.paths.state_dir.rglob("*"):
        if path.is_file():  # Not the folders or the control socket.
            # SQLite may delete its side files at any moment.
            with contextlib.suppress(FileNotFoundError):
                stored.append(path.read_bytes())
    assert stored
    assert not any(b"INST" in content for content in stored)


def test_removal_goes_ahead_when_a_log_grew_after_the_preview(mac: Mac) -> None:
    mac.setup()
    log = mac.paths.log_dir / "supervisor.log"
    log.parent.mkdir(parents=True, exist_ok=True)
    log.write_text("started\n")
    removal = mac.preview("remove")

    with log.open("a") as stream:
        # Far more than the database files can shrink between two previews.
        stream.write("one more line\n" * 600_000)

    grown = mac.preview("remove")
    assert grown["freed_bytes_estimate"] > removal["freed_bytes_estimate"]
    assert mac.confirm(removal)["state"] == "complete"
    assert not log.exists()


def test_step_that_failed_partway_runs_again_for_the_first_choice(mac: Mac) -> None:
    mac.setup()
    codex = mac.home / ".codex/config.toml"
    first = codex.read_text()
    mac.fail = "client.configure.hindsight"
    with pytest.raises(ApplicationError, match=r"client\.configure"):
        mac.setup(capacity="long-context")
    assert codex.read_text() != first
    mac.fail = None

    preview = mac.preview()
    assert "client.configure" in ready(preview)
    assert mac.confirm(preview)["state"] == "complete"
    assert codex.read_text() == first


def test_setup_starts_a_service_that_was_stopped(mac: Mac) -> None:
    mac.setup()
    mac.confirm(mac.preview("service.stop", resource=SERVICE), resource=SERVICE)

    preview = mac.preview()
    assert ready(preview) == ALWAYS
    assert mac.confirm(preview)["state"] == "complete"
    assert (len(mac.launches), mac.requests) == (2, 2)


def test_setup_does_not_finish_with_another_gateway_configured(mac: Mac) -> None:
    mac.setup()
    text = mac.paths.config_file.read_text()
    mac.paths.config_file.write_text(text.replace(f"port = {mac.port}", "port = 9"))

    with pytest.raises(ApplicationError) as raised:
        mac.setup()

    assert raised.value.code == "gateway_differs"
    assert "127.0.0.1 port 9" in raised.value.message
    assert f"127.0.0.1 port {mac.port}" in raised.value.message
    assert mac.requests == 1
    assert raised.value.next_actions == (
        "mlxctl supervisor stop",
        f"mlxctl gateway configure --host 127.0.0.1 --port {mac.port}",
        "mlxctl setup",
    )
    mac.confirm(mac.preview("supervisor.stop"))
    mac.stop_daemon()  # waits for it to exit
    endpoint = {"host": "127.0.0.1", "port": mac.port}
    mac.confirm(mac.preview("gateway.configure", **endpoint), **endpoint)
    assert mac.setup()["state"] == "complete"


class Upstream(BaseHTTPRequestHandler):
    def do_POST(self) -> None:
        self.rfile.read(int(self.headers["content-length"]))
        reply = json.dumps({"choices": [{"message": {"reasoning": "The user wants"}}]})
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply.encode())

    def log_message(self, format: str, *args: object) -> None:
        pass


def test_changed_endpoint_answers_requests_when_setup_finishes(mac: Mac) -> None:
    """The verification request goes through the real Gateway here."""

    with ThreadingHTTPServer(("127.0.0.1", 0), Upstream) as upstream:
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        mac.upstream_port = upstream.server_port
        mac.setup()
        earlier, mac.port = mac.port, free_port()

        preview = mac.preview()
        assert ready(preview) == [
            "gateway.configure",
            "supervisor.activate",
            "client.configure",
            *ALWAYS,
        ]
        assert mac.confirm(preview)["state"] == "complete"
        upstream.shutdown()

    assert mac.requests == 2
    with pytest.raises(ConnectionRefusedError):
        socket.create_connection(("127.0.0.1", earlier), timeout=5)


def test_setup_recovers_when_the_gateway_still_uses_another_port(mac: Mac) -> None:
    with ThreadingHTTPServer(("127.0.0.1", 0), Upstream) as upstream:
        threading.Thread(target=upstream.serve_forever, daemon=True).start()
        mac.upstream_port = upstream.server_port
        mac.setup()
        text = mac.paths.config_file.read_text()
        edited = text.replace(f"port = {mac.port}", f"port = {free_port()}")
        mac.paths.config_file.write_text(edited)
        run_repairs(mac, ["mlxctl supervisor stop", "mlxctl supervisor start"])
        mac.paths.config_file.write_text(text)

        with pytest.raises(ApplicationError, match="Connection refused") as raised:
            mac.setup()

        assert "verify.request" in raised.value.message
        assert "`mlxctl supervisor stop`" in raised.value.message
        *repairs, again = raised.value.next_actions
        assert (repairs, again) == (["mlxctl supervisor stop"], "mlxctl setup")
        run_repairs(mac, repairs)
        assert mac.setup()["state"] == "complete"
        upstream.shutdown()


def test_returning_to_the_first_choice_runs_what_the_plan_shows(mac: Mac) -> None:
    mac.setup(capacity="balanced")
    balanced = mac.config
    mac.setup(capacity="long-context")
    assert mac.config != balanced

    preview = mac.preview(capacity="balanced")
    result = mac.confirm(preview, capacity="balanced")

    assert ready(preview) == ["service.configure", "client.configure", *ALWAYS]
    assert list(result["results"]) == ready(preview)
    assert mac.config == balanced


def test_low_disk_stops_a_new_user_but_not_a_rerun(mac: Mac) -> None:
    mac.free_bytes = 4 * GIB
    with pytest.raises(ApplicationError, match="free disk"):
        mac.preview()

    mac.free_bytes = 200 * GIB
    mac.fail = "service.start"
    with pytest.raises(ApplicationError):
        mac.setup()
    mac.fail = None
    mac.free_bytes = 4 * GIB

    assert mac.setup()["state"] == "complete"


def test_disk_for_the_model_is_not_needed_once_it_is_installed(mac: Mac) -> None:
    model = {
        "repository": "mlx-community/Qwen3.6-35B-A3B-OptiQ-4bit",
        "revision": "70a3aa32c7feef511182bf16aa332f37e8d82014",
        "alias": SERVICE,
    }
    mac.paths.prepare()
    mac.paths.config_file.write_text("schema_version = 1\n")
    mac.confirm(mac.preview("model.install", **model), **model)
    mac.free_bytes = 4 * GIB

    preview = mac.preview()

    assert "runtime.install" in ready(preview)
    assert preview["disk"]["required_bytes"] is None
    assert preview["disk"]["description"].startswith("Not checked: the model is")
    assert mac.confirm(preview)["state"] == "complete"


def test_expert_plan_says_that_an_unknown_models_disk_is_not_checked(mac: Mac) -> None:
    mac.free_bytes = 4 * GIB
    preview = mac.preview(
        selection={
            "model_repository": "someone/else",
            "model_revision": "3" * 40,
            "trust_grants": (),
            "clients": (),
            "client_options": {},
        }
    )

    assert preview["disk"]["required_bytes"] is None
    assert preview["disk"]["description"].startswith("Not checked")


class Crash(BaseException):
    """The process ends before it can save anything more."""


def crash_before_runtime_evidence(mac: Mac, monkeypatch: pytest.MonkeyPatch) -> None:
    record = OperationalSetupEvidenceStore.record

    def crash(store, evidence):
        if (evidence.step_id, evidence.state) == ("runtime.install", "complete"):
            raise Crash
        return record(store, evidence)

    with monkeypatch.context() as patch:
        patch.setattr(OperationalSetupEvidenceStore, "record", crash)
        with pytest.raises(Crash):
            mac.setup()


def test_crash_before_the_runtime_is_recorded_does_not_block_a_rerun(
    mac: Mac, monkeypatch: pytest.MonkeyPatch
) -> None:
    crash_before_runtime_evidence(mac, monkeypatch)

    rerun = mac.preview()

    assert ready(rerun)[0] == "runtime.install"
    assert changes(rerun)[f"runtimes.{BUNDLE}"]["action"] == "keep"
    assert mac.confirm(rerun)["state"] == "complete"
    assert mac.runtime_downloads == 1


def test_plan_shows_that_the_registered_capabilities_change(
    mac: Mac, monkeypatch: pytest.MonkeyPatch
) -> None:
    crash_before_runtime_evidence(mac, monkeypatch)
    probed = mac.config["runtimes"][BUNDLE]["capabilities"]
    text = mac.paths.config_file.read_text()
    assert text.count('"mtp", ') == 1
    mac.paths.config_file.write_text(text.replace('"mtp", ', ""))

    preview = mac.preview()
    change = changes(preview)[f"runtimes.{BUNDLE}"]
    assert change["action"] == "replace"
    assert "mtp" not in change["before"]["capabilities"]
    assert change["after"]["capabilities"] == ["<probed during installation>"]

    assert mac.confirm(preview)["state"] == "complete"
    assert mac.config["runtimes"][BUNDLE]["capabilities"] == probed


@pytest.mark.parametrize("damage", ["launcher", "packages"])
def test_registered_runtime_that_cannot_be_used_stops_with_repair_commands(
    mac: Mac, monkeypatch: pytest.MonkeyPatch, damage: str
) -> None:
    crash_before_runtime_evidence(mac, monkeypatch)
    root = mac.paths.runtime_dir / BUNDLE
    if damage == "launcher":
        (root / "bin/optiq").write_text("points at a deleted staging folder")
    else:
        (root / "installed.lock").write_text("mlx-optiq==0.3.3 \\\n")

    with pytest.raises(ApplicationError) as raised:
        mac.setup()

    assert raised.value.code == "runtime_unusable"
    assert mac.runtime_downloads == 1
    assert mac.model_downloads == 0

    *repairs, again = raised.value.next_actions
    assert (repairs[0], again) == ("mlxctl supervisor stop", "mlxctl setup")
    run_repairs(mac, repairs)
    assert mac.setup()["state"] == "complete"
    assert list(mac.config["runtimes"]) == [BUNDLE]


def test_rejected_service_start_fails_setup(mac: Mac) -> None:
    mac.pressure = "critical"

    with pytest.raises(ApplicationError, match="its run is rejected") as raised:
        mac.setup()

    assert raised.value.code == "setup_interrupted"
    mac.pressure = "normal"
    rerun = mac.preview()
    assert ready(rerun) == ["service.start", "verify.request"]
    assert mac.confirm(rerun)["state"] == "complete"


def test_setup_continues_from_the_config_that_the_first_failure_left(mac: Mac) -> None:
    mac.paths.prepare()
    mac.paths.config_file.write_text("schema_version = 1\n")

    assert mac.setup()["state"] == "complete"


def test_confirmed_operation_still_needs_its_own_reviewed_fingerprint(mac: Mac) -> None:
    for supplied in ({}, {"plan_fingerprint": "sha256:" + "0" * 64}):
        with pytest.raises(ApplicationError) as raised:
            mac._dispatcher().execute(
                OperationRequest(
                    "gateway.configure",
                    {"host": "127.0.0.1", "port": 9, "confirmed": True, **supplied},
                )
            )
        assert raised.value.code == "stale_plan"


REMOVAL = [
    "service.drain",
    "service.stop",
    "supervisor.unregister",
    "launch_agent.remove",
    "client.remove",
    "state.remove",
]


@pytest.mark.parametrize(
    ("step", "due"),
    [
        ("client.remove", ["supervisor.activate", "client.configure", *ALWAYS]),
        ("state.remove", STEPS[1:]),
    ],
)
def test_setup_restores_what_an_interrupted_removal_undid(
    mac: Mac, step: str, due: list[str]
) -> None:
    mac.setup()
    clients = mac.config["clients"]
    codex = mac.home / ".codex/config.toml"
    configured = codex.read_text()
    mac.fail = step
    with pytest.raises(ApplicationError, match=step.replace(".", r"\.")):
        mac.confirm(mac.preview("remove"))
    mac.fail = None
    assert not mac.registered

    preview = mac.preview()
    assert ready(preview) == due
    assert mac.confirm(preview)["state"] == "complete"

    assert mac.registered
    assert (len(mac.launches), mac.requests) == (2, 2)
    assert mac.config["clients"] == clients
    assert codex.read_text() == configured


@pytest.mark.parametrize("stop", ["installation", "database"])
def test_setup_restores_what_a_partial_deletion_removed(
    mac: Mac, monkeypatch: pytest.MonkeyPatch, stop: str
) -> None:
    mac.setup()
    configured = mac.config
    removal = mac.preview("remove")
    unlink = os.unlink

    failures = [OSError("the folder is in use")]

    def fail_halfway(_name: str, *, dir_fd: int) -> None:
        with contextlib.suppress(FileNotFoundError):
            unlink(".mlxctl-runtime-owner.json", dir_fd=dir_fd)
        raise OSError("the folder is in use")

    def fail_at_database(path: Any, **options: Any) -> None:
        if str(path).startswith(f".{mac.paths.state_db.name}.") and failures:
            raise failures.pop()
        unlink(path, **options)

    with monkeypatch.context() as patch:
        if stop == "installation":
            patch.setattr(owned_files.shutil, "rmtree", fail_halfway)
        else:
            patch.setattr(os, "unlink", fail_at_database)
        with pytest.raises(ApplicationError, match="the folder is in use"):
            mac.confirm(removal)
    assert not mac.paths.config_file.exists()
    assert mac.paths.state_db.exists()

    preview = mac.preview()
    assert ready(preview) == STEPS[1:]
    assert mac.confirm(preview)["state"] == "complete"

    assert mac.config == configured
    assert (mac.runtime_downloads, mac.model_downloads, mac.requests) == (2, 1, 2)
    assert mac.confirm(mac.preview("remove"))["stays"] == []
    assert not mac.paths.data_dir.exists()


@pytest.fixture
def interrupted_removal(mac: Mac) -> Mac:
    mac.setup()
    mac.fail = "client.remove"
    removal = mac.preview("remove")
    assert ready(removal) == REMOVAL
    with pytest.raises(ApplicationError, match=r"client\.remove"):
        mac.confirm(removal)
    mac.fail = None
    assert not mac.registered
    assert mac.paths.config_file.exists()
    return mac


def test_interrupted_removal_finishes(interrupted_removal: Mac) -> None:
    mac = interrupted_removal
    removal = mac.preview("remove")
    assert ready(removal) == ["client.remove", "state.remove"]

    assert mac.confirm(removal)["state"] == "complete"
    assert not mac.paths.config_file.exists()


def test_removal_after_an_interrupted_removal_and_a_new_setup(
    interrupted_removal: Mac,
) -> None:
    mac = interrupted_removal
    assert mac.setup(capacity="long-context")["state"] == "complete"
    assert mac.registered
    removal = mac.preview("remove")
    assert ready(removal) == REMOVAL

    assert mac.confirm(removal)["state"] == "complete"
    assert not mac.registered
    assert not mac.paths.config_file.exists()


NO_CLIENTS = {"selection": {"clients": (), "client_options": {}}}


def delete_service_from_config(mac: Mac) -> None:
    config = tomlkit.parse(mac.paths.config_file.read_text())
    cast(dict, config["services"]).pop(SERVICE)
    mac.paths.config_file.write_text(tomlkit.dumps(config))


def test_removal_stops_a_service_deleted_from_the_configuration(mac: Mac) -> None:
    mac.setup(**NO_CLIENTS)
    delete_service_from_config(mac)
    removal = mac.preview("remove")
    assert ready(removal)[:2] == ["service.drain", "service.stop"]

    result = mac.confirm(removal)

    assert result["state"] == "complete"
    stopped = result["results"]["service.stop"][SERVICE]
    assert stopped["run"]["state"] == "stopped"
    assert not mac.paths.state_dir.exists()


def test_removal_stops_a_deleted_service_that_mlxd_did_not_recover(mac: Mac) -> None:
    mac.setup(**NO_CLIENTS)
    process = end_mlxd_alone(mac)
    delete_service_from_config(mac)
    mac.confirm(mac.preview("supervisor.start"))

    result = mac.confirm(mac.preview("remove"))

    assert result["state"] == "complete"
    assert process.poll() is not None


def test_removal_stops_a_process_that_outlived_mlxd(mac: Mac) -> None:
    mac.setup()
    process = end_mlxd_alone(mac)
    removal = mac.preview("remove")
    assert ready(removal) == REMOVAL

    result = mac.confirm(removal)

    assert process.poll() is not None
    assert result["results"]["service.stop"][SERVICE]["already_stopped"] is False
    assert not mac.paths.state_dir.exists()


def test_removal_leaves_a_process_with_a_reused_id_alone(mac: Mac) -> None:
    mac.setup()
    process = end_mlxd_alone(mac)
    process.started += 60

    assert mac.confirm(mac.preview("remove"))["state"] == "complete"

    assert process.poll() is None


def test_removal_keeps_the_record_of_a_process_it_cannot_stop(mac: Mac) -> None:
    mac.setup()
    process = end_mlxd_alone(mac)
    mac.unstoppable = True

    with pytest.raises(ApplicationError, match=r"service\.stop") as raised:
        mac.confirm(mac.preview("remove"))

    assert raised.value.code == "removal_interrupted"
    assert f"{SERVICE!r} still runs as PID {process.pid}" in raised.value.message
    assert mac.paths.state_db.exists()
    assert mac.paths.config_file.exists()

    mac.unstoppable = False
    assert mac.confirm(mac.preview("remove"))["state"] == "complete"
    assert process.poll() is not None


def test_removal_looks_for_processes_again_before_it_deletes_records(mac: Mac) -> None:
    mac.setup()
    removal = mac.preview("remove")
    launchctl = mac.launchctl

    def find_process_after_bootout(argv: tuple[str, ...]) -> CommandResult:
        if argv[1] == "bootout":
            mac.surviving[1001] = FakeProcess(1001)
        return launchctl(argv)

    mac.launchctl = find_process_after_bootout

    with pytest.raises(ApplicationError, match=r"state\.remove") as raised:
        mac.confirm(removal)

    assert f"{SERVICE!r} still runs as PID 1001" in raised.value.message
    assert mac.paths.state_db.exists()

    # The run is recorded as stopped, but the process is known to run.
    removal = mac.preview("remove")
    assert ready(removal) == ["service.drain", "service.stop", "state.remove"]
    assert mac.confirm(removal)["state"] == "complete"
    assert mac.surviving[1001].poll() is not None


def test_removal_stops_a_process_that_mlxd_could_not_stop(mac: Mac) -> None:
    mac.setup()
    # mlxd records the run as stopped even if the process survives.
    mac.surviving[1001] = FakeProcess(1001)
    mac.unstoppable = True
    with pytest.raises(ApplicationError, match=r"service\.stop") as raised:
        mac.confirm(mac.preview("remove"))
    assert f"{SERVICE!r} still runs as PID 1001" in raised.value.message
    assert mac.registered

    mac.unstoppable = False
    removal = mac.preview("remove")
    assert ready(removal) == REMOVAL
    assert mac.confirm(removal)["state"] == "complete"

    assert mac.surviving[1001].poll() is not None


def test_supervisor_stop_stops_a_process_that_outlived_mlxd(mac: Mac) -> None:
    mac.setup()
    process = end_mlxd_alone(mac)
    mac.unstoppable = True
    with pytest.raises(ApplicationError, match=f"PID {process.pid}") as raised:
        mac.confirm(mac.preview("supervisor.stop"))
    assert raised.value.code == "service_still_running"

    mac.unstoppable = False
    result = mac.confirm(mac.preview("supervisor.stop"))

    assert (result["state"], result["already_stopped"]) == ("stopped", False)
    assert process.poll() is not None


@pytest.fixture
def edited_codex(mac: Mac) -> Path:
    """Codex settings that the user had before setup and edited after it."""

    codex = mac.home / ".codex/config.toml"
    codex.parent.mkdir()
    codex.write_text('model_provider = "original"\n')
    mac.setup()
    document = tomlkit.parse(codex.read_text())
    assert document["model_provider"] != "original"
    document["model_provider"] = "edited"
    codex.write_text(tomlkit.dumps(document))
    return codex


def test_removal_keeps_the_records_of_settings_it_skipped(
    mac: Mac, edited_codex: Path
) -> None:
    clients = mac.paths.state_dir / "clients"

    result = mac.confirm(mac.preview("remove"))

    assert result["state"] == "complete"
    backup = clients / "codex.config.backup"
    assert result["kept"] == [
        {
            "what": "Codex setting model_provider",
            "path": str(edited_codex),
            "reason": "mlxctl did not set it back: it changed after mlxctl set it, "
            "or its client is no longer configured.",
            "backup_path": str(backup),
        }
    ]
    assert "original" not in json.dumps(result["kept"])
    assert backup.read_text() == 'model_provider = "original"\n'
    assert tomlkit.parse(edited_codex.read_text()) == {"model_provider": "edited"}
    assert "desired_state_retained" not in json.dumps(result)
    assert list(mac.paths.state_dir.iterdir()) == [clients]
    assert not list(clients.glob("hindsight*"))
    assert not mac.paths.config_file.exists()

    again = mac.preview("remove")
    assert again["kept"] == result["kept"]
    assert mac.confirm(again)["kept"] == result["kept"]
    assert backup.exists()


def test_setup_after_removal_picks_kept_records_up(
    mac: Mac, edited_codex: Path
) -> None:
    mac.confirm(mac.preview("remove"))

    assert mac.setup()["state"] == "complete"
    assert mac.confirm(mac.preview("remove"))["kept"] == []

    assert tomlkit.parse(edited_codex.read_text()) == {"model_provider": "original"}
    assert not mac.paths.state_dir.exists()


def test_removal_keeps_a_model_catalog_that_was_edited(mac: Mac) -> None:
    mac.setup()
    catalog = mac.paths.state_dir / "clients/codex-model-catalog.json"
    catalog.write_text("{}")

    (kept,) = mac.confirm(mac.preview("remove"))["kept"]

    assert (kept["what"], kept["path"]) == ("Codex model catalog", str(catalog))
    assert catalog.read_text() == "{}"


def test_removal_names_a_model_catalog_it_cannot_read(
    mac: Mac, edited_codex: Path
) -> None:
    catalog = mac.paths.state_dir / "clients/codex-model-catalog.json"
    target = catalog.with_suffix(".target")
    catalog.rename(target)
    catalog.symlink_to(target)
    mac.users = {target, catalog, target.parent}
    config = tomlkit.parse(mac.paths.config_file.read_text())
    cast(dict, config["clients"]).pop("codex")
    mac.paths.config_file.write_text(tomlkit.dumps(config))

    kept = mac.confirm(mac.preview("remove"))["kept"]

    assert {item["path"] for item in kept[:-1]} == {str(edited_codex)}
    assert (kept[-1]["what"], kept[-1]["path"], kept[-1]["reason"]) == (
        "Codex model catalog",
        str(catalog),
        "mlxctl cannot read it.",
    )
    assert catalog.is_symlink()


@pytest.mark.parametrize(
    "content",
    [
        "damaged",
        '{"schema_version": 1, "integration": "codex", "fields": [{"path": ["a"]}]}',
        '{"schema_version": 1, "integration": "codex", "fields": [1]}',
        '{"schema_version": 1, "integration": "codex", "fields": [], "catalog": {}}',
    ],
    ids=["not JSON", "no config path", "no field", "no catalog path"],
)
def test_removal_names_an_ownership_record_it_cannot_read(
    mac: Mac, content: str
) -> None:
    clients = mac.paths.state_dir / "clients"
    clients.mkdir(parents=True, mode=0o700)
    record = clients / "codex.ownership.json"
    record.write_text(content)

    (kept,) = mac.confirm(mac.preview("remove"))["kept"]

    assert kept["path"] == str(record)
    assert record.exists()


@pytest.mark.usefixtures("edited_codex")
def test_removal_says_in_the_terminal_what_it_kept(mac: Mac) -> None:
    output = mac.type("remove", "--yes")

    summary = output[output.index("\nKept:\n") :]
    assert f"Codex setting model_provider: {mac.home}/.codex/config.toml" in summary
    assert "mlxctl did not set it back" in summary
    assert f"{mac.paths.state_dir}/clients/codex.config.backup" in summary
    assert "Kept:" not in mac.type("status")


def test_removal_deletes_the_launch_agent_file_that_mlxctl_wrote(mac: Mac) -> None:
    mac.setup()
    mac.setup(capacity="long-context")  # registers the Supervisor again
    assert mac.plist.exists()
    removal = mac.preview("remove")
    (step,) = (item for item in removal["steps"] if item["id"] == "launch_agent.remove")
    assert step["inputs"] == {"path": str(mac.plist)}

    result = mac.confirm(removal)

    assert not mac.plist.exists()
    assert result["kept"] == []


def test_removal_keeps_a_launch_agent_file_from_a_deployment_tool(mac: Mac) -> None:
    mac.setup()
    content = mac.plist.read_bytes()
    mac.confirm(mac.preview("remove"))
    mac.plist.write_bytes(content)
    mac.setup()

    removal = mac.preview("remove")
    assert "launch_agent.remove" not in states(removal)
    result = mac.confirm(removal)

    (kept,) = result["kept"]
    assert removal["kept"] == [kept]
    assert kept == {
        "what": "LaunchAgent file",
        "path": str(mac.plist),
        "reason": "mlxctl has no record that it wrote this file.",
        "command": f"rm {mac.plist}",
    }
    assert mac.plist.read_bytes() == content
    assert not mac.registered
    assert mac.preview("remove")["kept"] == [kept]


def test_removal_keeps_a_launch_agent_file_that_changes_meanwhile(mac: Mac) -> None:
    mac.setup()
    removal = mac.preview("remove")
    bootout = mac.launchctl

    def edit_after_bootout(argv: tuple[str, ...]) -> CommandResult:
        result = bootout(argv)
        if argv[1] == "bootout":
            mac.plist.write_text("edited")
        return result

    mac.launchctl = edit_after_bootout
    result = mac.confirm(removal)

    assert result["results"]["launch_agent.remove"] == {"deleted": False}
    assert [item["reason"] for item in result["kept"]] == [
        "It changed after mlxctl wrote it."
    ]
    assert mac.plist.read_text() == "edited"


def test_removal_says_in_the_terminal_how_to_delete_the_launch_agent_file(
    mac: Mac,
) -> None:
    mac.setup()
    mac.plist.write_text("edited")

    plan = CliRunner().invoke(
        build_cli(
            mac._dispatcher(), build_operation_catalogue(), tui_launcher=lambda: 0
        ),
        ["remove"],
        input="n\n",
    )
    assert f"To delete it, run: rm {mac.plist}" in plan.output
    assert mac.registered

    output = mac.type("remove", "--yes")

    summary = output[output.index("\nKept:\n") :]
    assert f"LaunchAgent file: {mac.plist}" in summary
    assert f"To delete it, run: rm {mac.plist}" in summary


@pytest.mark.parametrize("value", ["~/foo", "data", ""])
@pytest.mark.parametrize(
    "variable",
    ["MLXCTL_CONFIG_DIR", "MLXCTL_DATA_DIR", "XDG_CONFIG_HOME", "XDG_DATA_HOME"],
)
def test_removal_through_the_application_refuses_a_relative_folder(
    mac: Mac, monkeypatch: pytest.MonkeyPatch, variable: str, value: str
) -> None:
    # A relative state or log folder already stops the application from opening.
    mac.paths = resolve_paths(home=mac.home, environment={})
    mac.setup()
    reviewed = mac.preview("remove")
    installed = mac.paths
    work = mac.home / "work"
    own = [mac.home / "foo/mine", work / "data/mine", work / "mine"]
    for path in own:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("x")
    monkeypatch.setenv("HOME", str(mac.home))
    monkeypatch.chdir(work)
    codex = (mac.home / ".codex/config.toml").read_text()
    mac.paths = resolve_paths(home=mac.home, environment={variable: value})

    for remove in (lambda: mac.preview("remove"), lambda: mac.confirm(reviewed)):
        with pytest.raises(ApplicationError, match=variable) as raised:
            remove()
        assert raised.value.code == "relative_path"

    assert all(path.exists() for path in own)
    assert mac.registered
    assert mac.plist.exists()
    assert mac._daemon is not None
    assert mac._daemon.is_alive()
    assert (mac.home / ".codex/config.toml").read_text() == codex
    assert installed.config_file.exists()
    assert installed.runtime_dir.exists()
    mac.paths = installed
    written.active = set()  # also has the relative folders


def test_removal_deletes_folders_set_to_absolute_paths(mac: Mac) -> None:
    mac.paths = resolve_paths(
        home=mac.home,
        environment={
            "MLXCTL_CONFIG_DIR": str(mac.home / "c"),
            "XDG_STATE_HOME": str(mac.home / "s"),
            "MLXCTL_DATA_DIR": str(mac.home / "d"),
            "MLXCTL_LOG_DIR": str(mac.home / "l"),
        },
    )
    mac.setup()

    assert mac.confirm(mac.preview("remove"))["state"] == "complete"

    assert not any((mac.home / name).exists() for name in ("c", "s/mlxctl", "d", "l"))


def test_removal_leaves_what_others_keep_in_the_same_folders(mac: Mac) -> None:
    """Every folder is the home folder, or a folder that macOS programs share."""

    mac.paths = resolve_paths(
        home=mac.home,
        environment={
            "MLXCTL_CONFIG_DIR": str(mac.home / ".config"),
            "MLXCTL_STATE_DIR": str(mac.home),
            "MLXCTL_DATA_DIR": str(mac.home),
            "MLXCTL_LOG_DIR": str(mac.home / "Library/Logs"),
        },
    )
    mine = {
        mac.home / name: f"content of {name}"
        for name in (
            "notes.txt",
            ".config/git/config",
            "Library/Logs/other.log",
            "runtimes/python/bin/python",
            "runtimes/.DS_Store",
        )
    }
    for path, content in mine.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(content)
    mac.setup()
    mac.users = {*mac.home.iterdir(), *mine, mac.home / "runtimes/python"}
    mac.users |= {path for path in (mac.home / ".config").iterdir()}
    outside = (mac.home / "hub", mac.home / "Library/LaunchAgents")
    removal = mac.preview("remove")

    # A new file of someone else does not change what was confirmed.
    late = mac.home / "Library/Logs/late.log"
    late.write_text("x")
    mac.users.add(late)
    result = mac.confirm(removal)

    assert result["state"] == "complete"
    assert {path: path.read_text() for path in mine} == mine
    assert late.exists()
    assert all(path.is_dir() for path in outside)
    assert sorted(path.name for path in mac.home.iterdir()) == sorted(
        [".codex", ".config", ".hindsight", "Library", "hub", "notes.txt", "runtimes"]
    )
    assert sorted(path.name for path in (mac.home / "runtimes").iterdir()) == [
        ".DS_Store",
        "python",
    ]
    assert [path.name for path in (mac.home / ".config").iterdir()] == ["git"]
    rows = {(row["folder"], tuple(row["names"])) for row in result["stays"]}
    assert (str(mac.home / "Library/Logs"), ("late.log", "other.log")) in rows
    assert str(mac.home / "runtimes" / BUNDLE) not in json.dumps(result["stays"])


def test_removal_refuses_a_new_installation_after_the_preview(mac: Mac) -> None:
    mac.setup()
    removal = mac.preview("remove")
    stage = mac.paths.runtime_dir / f".{BUNDLE}.staging-{'0' * 32}"
    stage.mkdir()

    with pytest.raises(ApplicationError) as raised:
        mac.confirm(removal)
    assert raised.value.code == "stale_plan"

    removal = mac.preview("remove")
    assert str(stage) in json.dumps(removal["removes"])
    assert mac.confirm(removal)["state"] == "complete"
    assert not mac.paths.data_dir.exists()


def test_removal_refuses_a_configuration_of_another_program(mac: Mac) -> None:
    mac.setup()
    removal = mac.preview("remove")
    own = mac.paths.config_file.read_text()
    mac.paths.config_file.write_text('theme = "dark"\n')

    for remove in (lambda: mac.preview("remove"), lambda: mac.confirm(removal)):
        with pytest.raises(ApplicationError) as raised:
            remove()
        assert raised.value.code == "invalid_config"
        assert str(mac.paths.config_file) in raised.value.message
        assert "MLXCTL_CONFIG_DIR" in raised.value.message

    assert mac.registered
    assert (mac.home / ".codex/config.toml").exists()
    assert mac.paths.runtime_dir.exists()
    copies = [
        path
        for path in mac.paths.config_dir.rglob("*")
        if path.is_file() and "theme" in path.read_text()
    ]
    assert copies == [mac.paths.config_file]
    mac.paths.config_file.write_text(own)


def test_removal_lists_in_the_terminal_what_goes_and_what_stays(mac: Mac) -> None:
    mac.setup()
    mine = {
        mac.paths.log_dir / name for name in ("a.txt", "b\x1b[2J\n.txt", ".DS_Store")
    }
    for path in mine:
        path.write_text("mine")
    unmarked = mac.paths.runtime_dir / "optiq-old"
    unmarked.mkdir()
    mac.users = {*mine, unmarked, mac.paths.runtime_dir}

    plan = (
        CliRunner()
        .invoke(
            build_cli(
                mac._dispatcher(), build_operation_catalogue(), tui_launcher=lambda: 0
            ),
            ["remove"],
            input="n\n",
        )
        .output
    )

    deletes = plan[plan.index("\nDeletes:\n") : plan.index("\nStays:\n")]
    stays = plan[plan.index("\nStays:\n") :]
    assert f"  {mac.paths.config_dir} (only if empty)\n" in deletes
    assert "    config.toml (" in deletes
    assert f"    {BUNDLE} (" in deletes
    assert "a.txt" not in deletes
    assert f"  {mac.paths.log_dir}: 3 items\n" in stays
    assert r"    .DS_Store, a.txt, b\x1b[2J\n.txt" in stays
    assert "\x1b[2J" not in plan
    assert f"  {mac.paths.runtime_dir}: 1 item\n    optiq-old\n" in stays
    assert stays.count("mode 0700") == 3  # the logs, data, and runtimes folders

    result = mac.type("remove", "--yes")

    assert "\nDeletes:\n" not in result
    assert f"  {mac.paths.log_dir}: 3 items\n" in result[result.index("\nStays:\n") :]
    assert all(path.read_text() == "mine" for path in mine)
    assert "Stays:" not in mac.type("status")


def test_removal_refuses_a_database_of_another_program(mac: Mac) -> None:
    mac.setup()
    removal = mac.preview("remove")
    mac.stop_daemon()
    own = mac.paths.state_db.rename(mac.home / "own.sqlite3")
    with closing(sqlite3.connect(mac.paths.state_db)) as connection, connection:
        for name in ("operations", "events", "snapshots", "metrics"):
            connection.execute(f"CREATE TABLE {name} (mine)")
    before = mac.paths.state_db.read_bytes()

    for remove in (lambda: mac.preview("remove"), lambda: mac.confirm(removal)):
        with pytest.raises(ApplicationError) as raised:
            remove()
        assert raised.value.code == "foreign_database"

    assert mac.paths.state_db.read_bytes() == before
    assert mac.paths.config_file.exists()
    assert mac.paths.runtime_dir.exists()
    own.rename(mac.paths.state_db)


def adopt(mac: Mac, kind: str, path: Path) -> str:
    """Register an adopted path in config.toml, also one that mlxctl would refuse."""

    config = tomlkit.parse(mac.paths.config_file.read_text())
    table = cast(dict, config[f"{kind}s"])
    (name,) = table
    adopted = {**table[name].unwrap(), "provenance": "adopted"}
    adopted["root" if kind == "runtime" else "path"] = str(path)
    adopted.pop("bundle_id", None)
    table[f"my-{kind}"] = adopted
    mac.paths.config_file.write_text(tomlkit.dumps(config))
    return f"my-{kind}"


@pytest.mark.parametrize("kind", ["model", "runtime"])
@pytest.mark.parametrize("place", ["data/runtimes/mine", "logs", "."])
def test_removal_stops_first_if_an_adopted_path_overlaps_its_folders(
    mac: Mac, kind: str, place: str
) -> None:
    mac.setup()
    reviewed = mac.preview("remove")
    path = mac.home / place
    path.mkdir(exist_ok=True)
    mac.users = {path, mac.paths.runtime_dir}
    name = adopt(mac, kind, path)
    before = mac.paths.config_file.read_bytes()

    for remove in (lambda: mac.preview("remove"), lambda: mac.confirm(reviewed)):
        with pytest.raises(ApplicationError) as raised:
            remove()
        assert raised.value.code == "adopted_path"
        assert str(path) in raised.value.message

    assert mac.registered
    assert mac.config["clients"]
    assert mac.paths.config_file.read_bytes() == before
    assert (mac.paths.runtime_dir / BUNDLE).exists()

    command = ["model", "uninstall"] if kind == "model" else ["runtime", "remove"]
    assert f"`mlxctl {' '.join(command)} {name}`" in raised.value.message
    mac.type(*command, name, "--yes")
    mac.confirm(mac.preview("remove"))

    assert not mac.paths.config_file.exists()


@pytest.mark.parametrize("kind", ["model", "runtime"])
def test_a_used_adopted_folder_can_be_unregistered_for_removal(
    mac: Mac, kind: str
) -> None:
    mac.setup()
    path = mac.paths.data_dir / "mine"
    path.mkdir()
    mac.users = {path}
    name = adopt(mac, kind, path)
    config = tomlkit.parse(mac.paths.config_file.read_text())
    service = cast(dict, config["services"])[SERVICE]
    if kind == "runtime":
        service["runtime"] = name
    else:
        cast(dict, config["aliases"])[service["model_alias"]]["installation"] = name
    mac.paths.config_file.write_text(tomlkit.dumps(config))
    with pytest.raises(ApplicationError, match="mlxctl service remove"):
        mac.preview("remove")

    for client in mac.config["clients"]:
        mac.type("client", "remove", client, "--yes")
    mac.type("service", "remove", SERVICE, "--yes")
    command = ["model", "uninstall"] if kind == "model" else ["runtime", "remove"]
    mac.type(*command, name, "--yes")
    mac.confirm(mac.preview("remove"))

    assert not mac.paths.config_file.exists()
    assert [item.name for item in mac.paths.data_dir.iterdir()] == ["mine"]


@pytest.mark.parametrize("kind", ["model", "runtime"])
def test_an_adopted_folder_can_be_moved_out_for_removal(mac: Mac, kind: str) -> None:
    mac.setup()
    path = mac.paths.runtime_dir / "mine"
    path.mkdir()
    mac.users = {path, mac.paths.runtime_dir}
    (path / "weights").write_text("x")
    name = adopt(mac, kind, path)
    with pytest.raises(ApplicationError, match="first move it out"):
        mac.preview("remove")

    path.rename(mac.home / "mine")
    # It could also be on a volume that is not mounted now, so it still counts.
    with pytest.raises(ApplicationError, match="first move it out"):
        mac.preview("remove")
    command = ["model", "uninstall"] if kind == "model" else ["runtime", "remove"]
    mac.type(*command, name, "--yes")
    mac.confirm(mac.preview("remove"))

    assert not mac.paths.config_dir.exists()
    assert (mac.home / "mine/weights").read_text() == "x"


@pytest.mark.parametrize("kind", ["model", "runtime"])
@pytest.mark.parametrize("hidden", ["data folder away", "parent locked"])
def test_removal_stops_for_an_adopted_path_that_is_out_of_reach(
    mac: Mac, kind: str, hidden: str
) -> None:
    mac.setup()
    parent = mac.paths.runtime_dir / BUNDLE / "more"
    path = parent / "mine"
    path.mkdir(parents=True)
    (path / "weights").write_text("x")
    adopt(mac, kind, path)
    away = mac.home / "away"
    if hidden == "parent locked":
        parent.chmod(0)
    else:
        mac.stop_daemon()
        mac.paths.data_dir.rename(away)

    try:
        with pytest.raises(ApplicationError) as raised:
            mac.preview("remove")
    finally:
        if hidden == "parent locked":
            parent.chmod(0o700)
        else:
            shutil.rmtree(mac.paths.data_dir)
            away.rename(mac.paths.data_dir)

    assert raised.value.code == "adopted_path"
    assert mac.paths.config_file.exists()
    with pytest.raises(ApplicationError, match="is adopted"):
        mac.preview("remove")
    assert (path / "weights").read_text() == "x"


def test_setup_works_after_a_removal_with_adopted_paths(
    mac: Mac, monkeypatch: pytest.MonkeyPatch
) -> None:
    mac.setup()
    runtime = mac.home / "my-runtime"
    (runtime / "bin").mkdir(parents=True)
    (runtime / "bin/optiq").write_text("runs")
    (runtime / "bin/optiq").chmod(0o755)
    model = mac.home / "my-model"
    model.mkdir(mode=0o700)
    (model / "config.json").write_text("{}")
    blob = hashlib.sha1(b"blob 2\0{}", usedforsecurity=False).hexdigest()
    file = RepositoryFile(path="config.json", size=2, blob_id=blob)
    monkeypatch.setattr(FakeModelIntelligence, "repository_files", (file,))
    mac.type("runtime", "adopt", "optiq", "--path", str(runtime), "--yes")
    mac.type(
        *("model", "adopt", "me/mine", "--revision", "a" * 40),
        *("--path", str(model), "--yes"),
    )
    adopted = [
        item
        for table in ("models", "runtimes")
        for item in mac.config[table].values()
        if item.get("provenance") == "adopted"
    ]
    assert len(adopted) == 2
    before = {path: path.lstat() for path in (*runtime.rglob("*"), *model.rglob("*"))}

    assert mac.confirm(mac.preview("remove"))["stays"] == []

    assert not mac.paths.config_dir.exists()
    assert not mac.paths.data_dir.exists()
    after = {path: path.lstat() for path in (*runtime.rglob("*"), *model.rglob("*"))}
    assert after == before
    mac.setup()
    assert list(mac.config["runtimes"]) == [BUNDLE]
    assert mac.requests == 2  # each setup ends with a request that is answered


def fail_to_delete(*_arguments: object) -> None:
    raise OSError("interrupted here")


@pytest.mark.parametrize("change", ["another profile", "no record"])
def test_the_plan_says_which_client_records_removal_will_leave(
    mac: Mac, change: str
) -> None:
    mac.setup()
    clients = mac.paths.state_dir / "clients"
    if change == "another profile":
        config = tomlkit.parse(mac.paths.config_file.read_text())
        cast(dict, config["clients"])["hindsight"]["profile"] = "another"
        mac.paths.config_file.write_text(tomlkit.dumps(config))
    else:
        (clients / "codex.ownership.json").unlink()

    removal = mac.preview("remove")
    result = mac.confirm(removal)

    left = {path.name for path in clients.iterdir()}
    assert left
    (planned,) = [row for row in removal["stays"] if row["folder"] == str(clients)]
    assert set(planned["names"]) == left
    assert removal["kept"] == result["kept"]
    assert bool(result["kept"]) is (change == "another profile")
    assert removal["stays"] == result["stays"]
