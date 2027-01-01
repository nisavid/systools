"""Guided setup through the production composition of the CLI and mlxd.

Only these are replaced: what the Mac reports about itself, downloads (uv and the
Hub), the probe of an installed runtime, launchctl, model processes, the Codex
executable, and the reply to the verification request. The control socket, the Gateway, desired state,
operational state, and client files are real, inside a temporary home.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import socket
import tempfile
import threading
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from functools import partial
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import httpx
import pytest

from mlxctl.application.dispatch import ApplicationError, OperationRequest
from mlxctl.application.setup import SetupPreflight
from mlxctl.infrastructure import client_integrations, production, production_host
from mlxctl.infrastructure.launchd import CommandResult
from mlxctl.infrastructure.local_backend import LocalOperationBackend
from mlxctl.infrastructure.model_intelligence import EvidenceState, TrustSignal
from mlxctl.infrastructure.model_supply import (
    CachedRevision,
    CacheInventory,
    VerificationResult,
)
from mlxctl.infrastructure.operation_ports import ClientOperationPort
from mlxctl.infrastructure.paths_v1 import MlxctlPaths
from mlxctl.infrastructure.runtime_supply import (
    RuntimeProbeResult,
    RuntimeSupplyError,
    _locked_packages,
)
from mlxctl.infrastructure.setup_port import OperationalSetupEvidenceStore
from mlxctl.infrastructure.state_store import OperationalStateStore
from mlxctl.infrastructure.supervisor_v1 import PressureLevel, ProcessIdentity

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


class Mac:
    """A Mac with a user who runs mlxctl commands on it."""

    def __init__(self, root: Path) -> None:
        self.home = root
        self.paths = MlxctlPaths(
            root / "config", root / "state", root / "data", root / "logs"
        )
        with socket.socket() as listener:
            listener.bind(("127.0.0.1", 0))
            self.port = int(listener.getsockname()[1])
        self.free_bytes = 200 * GIB
        self.online = True
        self.reply = "mlxctl ready"
        self.pressure = "normal"
        self.fail: str | None = None
        self.during: dict[str, Callable[[], object]] = {}
        self.runtime_downloads = 0
        self.model_downloads = 0
        self.launches: list[tuple[str, ...]] = []
        self.load_seconds = 0.0
        self.launched_at = 0.0
        self.registered = False
        self._daemon: threading.Thread | None = None
        self._stop_daemon: Callable[[], None] = lambda: None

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
        import tomlkit

        return tomlkit.parse(self.paths.config_file.read_text()).unwrap()

    def append_to_config(self, text: str) -> None:
        with self.paths.config_file.open("a") as stream:
            stream.write(text)

    @property
    def trust(self) -> tuple[dict, ...]:
        return OperationalStateStore(self.paths.state_db).snapshots("trust")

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
            self._stop_daemon()
            self._daemon.join(30)
            assert not self._daemon.is_alive()
            self._daemon = None

    def post(self, url: str, **_kwargs: object) -> httpx.Response:
        assert url == f"http://127.0.0.1:{self.port}/v1/chat/completions"
        reply = "wrong" if self.fail == "verify.request" else self.reply
        return httpx.Response(
            200,
            json={"choices": [{"message": {"content": reply}}]},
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
        return CacheInventory(
            tuple(
                CachedRevision(
                    f"{repo}@{path.name}", repo, path.name, path, 1, "test", True
                )
                for path in self._cache.glob("*/snapshots/*")
                for repo in [
                    path.parents[1].name.removeprefix("models--").replace("--", "/")
                ]
            ),
            "test",
            (),
        )


class FakeModelIntelligence:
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
            repository_files=(),
        )


class FakeProcess:
    def __init__(self, pid: int) -> None:
        self.pid = pid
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
        return 9

    def launch(self, argv: Sequence[str], _environment) -> FakeProcess:
        self._mac._hook("service.start")
        self._mac.launches.append(tuple(argv))
        self._mac.launched_at = time.monotonic()
        return FakeProcess(1000 + len(self._mac.launches))

    def attach(self, _pid: int) -> None:
        return None


@pytest.fixture
def mac(monkeypatch: pytest.MonkeyPatch) -> Iterator[Mac]:
    # A Unix socket path has to be short, which pytest's tmp_path is not.
    with tempfile.TemporaryDirectory(prefix="mlxctl-") as directory:
        mac = Mac(Path(directory).resolve())
        replaced = {
            "ProductionLaunchdAdapter": partial(
                production.ProductionLaunchdAdapter,
                runner=SimpleNamespace(run=mac.launchctl),
            ),
            "SystemSetupPreflight": lambda _paths: mac.preflight,
            "HuggingFaceHubClient": lambda: FakeHub(mac),
            "ModelIntelligence": FakeModelIntelligence,
            "resolve_uv": lambda _home: Path("/unused/uv"),
            "AbsoluteUvRunner": lambda _path: FakeUv(mac),
            "SubprocessRuntimeProbe": FakeRuntimeProbe,
            "MacOSProcessLauncher": lambda **_options: FakeProcesses(mac),
            "MacOSProcessProbe": lambda: SimpleNamespace(
                identity=lambda process: ProcessIdentity(process.pid, "test"),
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
            return configure_client(port, operation, parameters)

        monkeypatch.setattr(ClientOperationPort, "execute", client_execute)
        yield mac
        mac.fail = None
        mac.stop_daemon()


def states(preview: Mapping[str, object]) -> dict[str, str]:
    steps = cast(Sequence[Mapping[str, str]], preview["steps"])
    return {step["id"]: step["state"] for step in steps}


def ready(preview: Mapping[str, object]) -> list[str]:
    return [step for step, state in states(preview).items() if state == "ready"]


def changes(preview: Mapping[str, object]) -> dict[str, dict]:
    desired = cast(Mapping[str, Sequence[dict]], preview["desired_state"])
    return {change["setting"]: change for change in desired["changes"]}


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
    assert ready(rerun) == []
    assert changes(rerun) == {}
    assert mac.confirm(rerun)["state"] == "complete"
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
    assert ready(rerun) == steps[steps.index(step) :]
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


def test_setup_waits_for_the_run_that_the_supervisor_replaces(mac: Mac) -> None:
    mac.setup()
    mac.load_seconds = 1.5

    def until_replaced() -> None:
        deadline = time.monotonic() + 30
        while len(mac.launches) < 2:
            assert time.monotonic() < deadline
            time.sleep(0.02)

    mac.during["client.configure"] = until_replaced

    assert mac.setup(capacity="long-context")["state"] == "complete"
    assert len(mac.launches) == 2


def test_returning_to_the_first_choice_runs_what_the_plan_shows(mac: Mac) -> None:
    mac.setup(capacity="balanced")
    balanced = mac.config
    mac.setup(capacity="long-context")
    assert mac.config != balanced

    preview = mac.preview(capacity="balanced")
    result = mac.confirm(preview, capacity="balanced")

    assert ready(preview) == ["service.configure", "client.configure", "service.start"]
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
        if evidence.step_id == "runtime.install":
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

    stop, *repairs, again = raised.value.next_actions
    assert (stop, again) == ("mlxctl supervisor stop", "mlxctl setup")
    mac.stop_daemon()
    for command in repairs:
        _mlxctl, group, action, runtime, *options = command.split()
        choices = dict(zip(options[::2], options[1::2], strict=True))
        parameters = {name.removeprefix("--"): value for name, value in choices.items()}
        parameters["resource"] = runtime
        mac.confirm(mac.preview(f"{group}.{action}", **parameters), **parameters)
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
    "client.remove",
    "state.remove",
]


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
