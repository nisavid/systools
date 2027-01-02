from __future__ import annotations

import os
import subprocess
import sys
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace
from typing import cast

import psutil
import pytest

from mlxctl.application.dispatch import ApplicationError
from mlxctl.infrastructure.recorded_runs import RecordedRuns, await_supervisor_exit
from mlxctl.infrastructure.state_store import OperationalStateStore
from mlxctl.infrastructure.system_adapters import birth_token

PID = 4242
STARTED = 1000.5


class ObservedProcess:
    """What psutil says about the process that now has the recorded ID."""

    def __init__(self, **facts: object) -> None:
        self.started = facts.get("started", STARTED)
        self.uid = facts.get("uid", os.getuid())
        self.status_now = facts.get("status", psutil.STATUS_RUNNING)
        self.survives = facts.get("survives", ())
        self.on_signal = cast(Callable[[], None], facts.get("on_signal", lambda: None))
        self.exists = True
        self.signals: list[str] = []

    def __call__(self, pid: int) -> psutil.Process:
        assert pid == PID
        if not self.exists:
            raise psutil.NoSuchProcess(pid)
        return cast(psutil.Process, self)

    def create_time(self) -> float:
        if isinstance(self.started, Exception):
            raise self.started
        return cast(float, self.started)

    def status(self) -> object:
        return self.status_now

    def uids(self) -> SimpleNamespace:
        return SimpleNamespace(real=self.uid, effective=self.uid, saved=self.uid)

    def _signal(self, name: str) -> None:
        self.signals.append(name)
        self.exists = name in cast(tuple[str, ...], self.survives)
        self.on_signal()

    def terminate(self) -> None:
        self._signal("terminate")

    def kill(self) -> None:
        self._signal("kill")

    def wait(self, timeout: float) -> None:
        if self.exists:
            raise psutil.TimeoutExpired(timeout, PID)


@pytest.fixture
def store(tmp_path: Path) -> OperationalStateStore:
    return OperationalStateStore(tmp_path / "state.db")


def record(
    store: OperationalStateStore, state: str = "ready", **process: object
) -> None:
    store.put_snapshot(
        {
            "kind": "service_run",
            "id": "coding/run-1",
            "version": len(store.snapshots()),
            "service": "coding",
            "run_id": "run-1",
            "state": state,
            **process,
        }
    )


def record_process(store: OperationalStateStore) -> None:
    record(store, pid=PID, process_identity=birth_token(STARTED))


def latest_state(store: OperationalStateStore) -> object:
    return store.snapshots("service_run")[-1]["state"]


def test_running_process_is_stopped_and_recorded(store) -> None:
    record_process(store)
    process = ObservedProcess()
    runs = RecordedRuns(store, process_factory=process)
    with pytest.raises(ApplicationError, match="'coding' still runs as PID 4242"):
        runs.require_gone()

    assert runs.stop("coding") == {"state": "stopped", "already_stopped": False}

    assert process.signals == ["terminate"]
    assert latest_state(store) == "stopped"
    runs.require_gone()


def test_process_that_ignores_termination_is_killed(store) -> None:
    record_process(store)
    process = ObservedProcess(survives=("terminate",))

    RecordedRuns(store, process_factory=process).stop("coding")

    assert process.signals == ["terminate", "kill"]


def test_process_that_survives_keeps_its_record(store) -> None:
    record_process(store)
    process = ObservedProcess(survives=("terminate", "kill"))

    with pytest.raises(
        ApplicationError, match="'coding' still runs as PID 4242"
    ) as raised:
        RecordedRuns(store, process_factory=process).stop()
    assert "another program" not in raised.value.message

    assert latest_state(store) == "ready"


@pytest.mark.parametrize(
    "facts",
    [{"started": STARTED + 60}, {"status": psutil.STATUS_ZOMBIE}],
    ids=["reused ID", "zombie"],
)
def test_another_or_ended_process_is_left_alone(store, facts) -> None:
    record_process(store)
    process = ObservedProcess(**facts)
    runs = RecordedRuns(store, process_factory=process)

    runs.require_gone()
    assert runs.stop("coding") == {"state": "stopped", "already_stopped": True}

    assert process.signals == []


def test_a_process_without_a_recorded_start_time_needs_a_free_process_id(
    store,
) -> None:
    store.put_snapshot(
        {
            "kind": "service_run",
            "id": "coding",
            "version": 1,
            "service": "coding",
            "run_id": "run",
            "state": "ready",
            "pid": PID,
        }
    )
    restarted = ObservedProcess(started=STARTED + 9999)
    runs = RecordedRuns(store, process_factory=restarted)

    with pytest.raises(ApplicationError, match="cannot tell") as raised:
        runs.require_gone()

    # Even a process that started after a restart cannot be told apart.
    assert "after that, mlxctl can" not in raised.value.message
    assert "did not record when" in raised.value.message
    assert "quit that program" in raised.value.message


@pytest.mark.parametrize(
    "facts",
    [{"started": psutil.AccessDenied(PID)}, {"uid": os.getuid() + 1}],
    ids=["access denied", "another owner"],
)
def test_process_that_cannot_be_verified_is_neither_signalled_nor_forgotten(
    store, facts
) -> None:
    record_process(store)
    process = ObservedProcess(**facts)
    runs = RecordedRuns(store, process_factory=process)

    for check in (runs.require_gone, runs.stop):
        with pytest.raises(
            ApplicationError, match="cannot tell whether PID 4242"
        ) as raised:
            check()
        # Without this, a process that is not the service has no way forward.
        assert "another program, restart the Mac" in raised.value.message

    assert process.signals == []
    assert latest_state(store) == "ready"


@pytest.mark.parametrize("change", [{"started": STARTED + 60}, {"uid": -1}])
def test_identity_is_checked_again_before_killing(store, change) -> None:
    record_process(store)
    process = ObservedProcess(survives=("terminate", "kill"))
    process.on_signal = lambda: process.__dict__.update(change)

    try:
        RecordedRuns(store, process_factory=process).stop("coding")
    except ApplicationError as error:
        assert "uid" in change
        assert "cannot tell" in error.message

    assert process.signals == ["terminate"]


CORRECTION = 2.0


def record_moved_start_time(store: OperationalStateStore) -> None:
    """Record what an earlier mlxd could after the system clock was corrected."""

    token = birth_token(STARTED + CORRECTION)
    record(store, pid=PID, process_identity=token)


def test_process_recorded_with_a_moved_start_time_is_not_called_gone(store) -> None:
    record_moved_start_time(store)
    process = ObservedProcess()
    runs = RecordedRuns(store, process_factory=process)

    for check in (runs.require_gone, runs.stop):
        with pytest.raises(ApplicationError, match="cannot tell whether PID 4242"):
            check()

    assert process.signals == []
    assert latest_state(store) == "ready"


def test_earlier_process_of_another_user_is_another_process(store) -> None:
    record_moved_start_time(store)
    process = ObservedProcess(uid=os.getuid() + 1)

    RecordedRuns(store, process_factory=process).require_gone()


def test_clock_correction_while_mlxctl_runs_does_not_hide_the_process(
    store, monkeypatch
) -> None:
    record_process(store)
    process = ObservedProcess()
    process.__dict__["_proc"] = SimpleNamespace(
        create_time=lambda *, monotonic: STARTED if monotonic else None
    )
    process.started = STARTED + CORRECTION  # what psutil's public API then says
    monkeypatch.setattr(sys, "platform", "darwin")

    RecordedRuns(store, process_factory=process).stop("coding")

    assert process.signals == ["terminate"]


def test_process_is_found_although_its_run_was_recorded_as_stopped(store) -> None:
    record_process(store)
    record(store, "stopped")

    runs = RecordedRuns(store, process_factory=ObservedProcess())

    assert runs.running_services() == {"coding"}
    with pytest.raises(ApplicationError, match="PID 4242"):
        runs.require_gone()
    runs.stop("coding")
    assert runs.running_services() == frozenset()


def test_other_services_are_left_alone(store) -> None:
    record_process(store)
    process = ObservedProcess()

    RecordedRuns(store, process_factory=process).stop("memory")

    assert process.signals == []
    assert latest_state(store) == "ready"


@pytest.fixture(params=[False, True], ids=["cooperative", "ignores SIGTERM"])
def child(request: pytest.FixtureRequest) -> Iterator[subprocess.Popen[bytes]]:
    code = "import signal, time\n"
    if request.param:
        code += "signal.signal(signal.SIGTERM, signal.SIG_IGN)\n"
    code += "print('up', flush=True)\ntime.sleep(60)"
    with subprocess.Popen(
        (sys.executable, "-c", code), stdout=subprocess.PIPE
    ) as process:
        assert process.stdout is not None
        process.stdout.readline()
        yield process
        process.kill()


def test_real_process_is_stopped(store, child) -> None:
    started = psutil.Process(child.pid).create_time()
    record(store, pid=child.pid, process_identity=birth_token(started - 1))
    RecordedRuns(store).stop("coding")
    assert child.poll() is None

    record(store, pid=child.pid, process_identity=birth_token(started))
    RecordedRuns(store, terminate_timeout=0.5).stop("coding")

    assert not psutil.pid_exists(child.pid)


def test_waiting_for_mlxd_ends_when_its_socket_is_quiet() -> None:
    answers = iter((True, True, False))
    await_supervisor_exit(
        Path("/unused"), socket_ready=lambda _path: next(answers), sleep=lambda _s: None
    )
    assert list(answers) == []


def test_waiting_for_mlxd_is_bounded() -> None:
    now = iter(range(100))
    with pytest.raises(ApplicationError, match="after 30 seconds") as raised:
        await_supervisor_exit(
            Path("/unused"),
            socket_ready=lambda _path: True,
            monotonic=lambda: float(next(now)),
            sleep=lambda _seconds: None,
        )
    assert raised.value.code == "supervisor_running"
    assert next(now) == 31
