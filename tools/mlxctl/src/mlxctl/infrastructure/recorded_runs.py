"""Check and stop the processes of recorded Service Runs while mlxd is down.

mlxd owns its Service Runs. When it is gone, or no longer knows a run, only the
recorded process ID and start time say which process that was. A process ID is
reused, so a process counts as the recorded one only if its start time matches,
and mlxctl signals it only if it also belongs to the current user. A process that
started later than the recorded one is another process.
"""

from __future__ import annotations

import os
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path

import psutil

from mlxctl.application.dispatch import ApplicationError
from mlxctl.infrastructure.host_integration import private_socket_ready
from mlxctl.infrastructure.state_store import OperationalStateStore
from mlxctl.infrastructure.system_adapters import recorded_start_time, start_time

_ACTIVE_STATES = frozenset({"starting", "ready", "unhealthy", "stopping"})


class ProcessState(StrEnum):
    GONE = "gone"
    RUNNING = "running"
    UNKNOWN = "unknown"


@dataclass(frozen=True, slots=True)
class RecordedRun:
    """One Service Run with the last process that was recorded for it."""

    id: str
    service: str
    run_id: str
    state: str
    pid: int | None = None
    birth_token: str | None = None


class RecordedRuns:
    """Answer whether recorded processes still run, and stop them if they do."""

    def __init__(
        self,
        state_store: OperationalStateStore,
        *,
        process_factory: Callable[[int], psutil.Process] = psutil.Process,
        uid: int | None = None,
        clock: Callable[[], int] = time.time_ns,
        terminate_timeout: float = 5.0,
        kill_timeout: float = 5.0,
    ) -> None:
        self._state_store = state_store
        self._process_factory = process_factory
        self._uid = os.getuid() if uid is None else uid
        self._clock = clock
        self._terminate_timeout = terminate_timeout
        self._kill_timeout = kill_timeout

    def running_services(self) -> frozenset[str]:
        """Name the services with a process that still runs, whatever their state."""

        return frozenset(
            run.service
            for run in self._runs(None)
            if run.service and self._observe(run)[0] is ProcessState.RUNNING
        )

    def require_gone(self) -> None:
        """Fail unless every process that was ever recorded is gone."""

        self._require_gone(
            tuple((run, self._observe(run)[0]) for run in self._runs(None))
        )

    def stop(self, service: str | None = None) -> Mapping[str, object]:
        """Stop the processes of one service, or of all, and record the result."""

        signalled = False
        outcomes = []
        for run in self._runs(service):
            state, sent = self._stop_process(run)
            signalled = signalled or sent
            outcomes.append((run, state))
            if state is ProcessState.GONE and run.state in _ACTIVE_STATES:
                self._state_store.put_snapshot(
                    {
                        "kind": "service_run",
                        "id": run.id,
                        "version": self._clock(),
                        "service": run.service,
                        "run_id": run.run_id,
                        "state": "stopped",
                    }
                )
        self._require_gone(outcomes)
        return {"state": "stopped", "already_stopped": not signalled}

    def _runs(self, service: str | None) -> tuple[RecordedRun, ...]:
        # A run's last snapshot says it stopped, without a process ID. Keep the
        # earlier ID, because mlxd records that even if the process survived.
        runs: dict[str, RecordedRun] = {}
        for snapshot in self._state_store.snapshots("service_run"):
            identifier = str(snapshot["id"])
            name = str(snapshot.get("service", ""))
            if service is not None and name != service:
                continue
            pid = snapshot.get("pid")
            token = snapshot.get("process_identity")
            earlier = runs.get(identifier)
            if type(pid) is not int or pid <= 0:
                pid = earlier.pid if earlier else None
                token = earlier.birth_token if earlier else None
            runs[identifier] = RecordedRun(
                identifier,
                name,
                str(snapshot.get("run_id", "unknown")),
                str(snapshot.get("state", "")),
                pid,
                token if isinstance(token, str) else None,
            )
        return tuple(runs.values())

    def _observe(self, run: RecordedRun) -> tuple[ProcessState, psutil.Process | None]:
        if run.pid is None:
            return ProcessState.GONE, None
        try:
            # A new handle each time: psutil caches the start time in the handle.
            process = self._process_factory(run.pid)
            started = start_time(process)
            recorded = recorded_start_time(run.birth_token) if run.birth_token else None
            if recorded is not None and started > recorded:
                return ProcessState.GONE, None
            if process.status() == psutil.STATUS_ZOMBIE:
                return ProcessState.GONE, None
            owner = process.uids()
        except psutil.NoSuchProcess:
            return ProcessState.GONE, None
        except (psutil.Error, OSError):
            return ProcessState.UNKNOWN, None
        own = {owner.real, owner.effective} == {self._uid}
        if recorded is not None and started < recorded:
            # Earlier mlxctl versions could record a time that psutil had moved
            # forward after a clock correction, so this can still be the process.
            return (ProcessState.UNKNOWN if own else ProcessState.GONE), None
        if recorded is None or not own:
            return ProcessState.UNKNOWN, None
        return ProcessState.RUNNING, process

    def _stop_process(self, run: RecordedRun) -> tuple[ProcessState, bool]:
        """Check process ID, start time, and owner again before each signal."""

        signalled = False
        for force in (False, True):
            state, process = self._observe(run)
            if process is None:
                return state, signalled
            try:
                if force:
                    process.kill()
                else:
                    process.terminate()
                signalled = True
                process.wait(self._kill_timeout if force else self._terminate_timeout)
            except psutil.Error:
                pass  # the next check says what became of the process
        return self._observe(run)[0], signalled

    @staticmethod
    def _require_gone(outcomes: Sequence[tuple[RecordedRun, ProcessState]]) -> None:
        problems = [
            f"Inference Service {run.service!r} still runs as PID {run.pid}"
            if state is ProcessState.RUNNING
            else f"mlxctl cannot tell whether PID {run.pid} is still the process "
            f"of Inference Service {run.service!r}"
            for run, state in outcomes
            if state is not ProcessState.GONE
        ]
        if problems:
            unknown = [run for run, state in outcomes if state is ProcessState.UNKNOWN]
            otherwise = ""
            if any(not _has_start_time(run) for run in unknown):
                # Whatever has the process ID looks the same, also after a restart.
                otherwise = (
                    " mlxctl did not record when the service started, so it cannot "
                    "tell while any program has that PID. If it is another program, "
                    "quit that program first, or restart the Mac."
                )
            elif unknown:
                # A process that started after the restart is later than the recorded
                # one, so it is known to be another process.
                otherwise = (
                    " If it is another program, restart the Mac first: after that, "
                    "mlxctl can tell by the start time."
                )
            raise ApplicationError(
                "service_still_running",
                "; ".join(problems)
                + ". mlxctl kept its records. Check each PID with `ps -p PID`, stop "
                "the process if it is the service, and run the command again."
                + otherwise,
            )


def _has_start_time(run: RecordedRun) -> bool:
    return bool(run.birth_token) and recorded_start_time(run.birth_token) is not None


def await_supervisor_exit(
    control_socket: Path,
    *,
    timeout: float = 30.0,
    poll_interval: float = 0.1,
    socket_ready: Callable[[Path], bool] = private_socket_ready,
    monotonic: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> None:
    """Wait until mlxd, which stops its runs first, closes its control socket."""

    deadline = monotonic() + timeout
    while socket_ready(control_socket):
        if monotonic() >= deadline:
            raise ApplicationError(
                "supervisor_running",
                f"mlxd still answers on its control socket after {timeout:g} seconds, "
                "so mlxctl kept its records. Stop it with `mlxctl supervisor stop`",
                next_actions=("mlxctl supervisor stop",),
            )
        sleep(poll_interval)
