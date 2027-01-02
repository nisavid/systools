import sqlite3
import stat
import tempfile
import threading
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from pathlib import Path

import pytest

from mlxctl.application.dispatch import ApplicationError
from mlxctl.infrastructure import state_store
from mlxctl.infrastructure.paths_v1 import MlxctlPaths
from mlxctl.infrastructure.production import compose_daemon, compose_local
from mlxctl.infrastructure.state_store import (
    OperationalStateStore,
    SensitiveContentError,
    owns_database,
)


class TestOperationalStateStore:
    def test_rejects_a_state_directory_not_owned_by_the_current_user(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        with (
            tempfile.TemporaryDirectory() as directory,
            monkeypatch.context() as patched,
        ):
            patched.setattr(
                "mlxctl.infrastructure.state_store.os.getuid",
                lambda: Path(directory).stat().st_uid + 1,
            )
            with pytest.raises(PermissionError):
                OperationalStateStore(Path(directory) / "state.sqlite3")

    def test_rejects_symlinked_or_non_regular_database_targets(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            outside = root / "outside"
            outside.write_text("preserve", encoding="utf-8")
            database = root / "state.sqlite3"
            database.symlink_to(outside)

            with pytest.raises(OSError):
                OperationalStateStore(database)

            assert outside.read_text(encoding="utf-8") == "preserve"

    def test_rejects_known_credential_fields_at_any_depth(
        self, subtests: pytest.Subtests
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = OperationalStateStore(Path(directory) / "state.sqlite3")

            for key in (
                "api_key",
                "api_token",
                "authorization",
                "password",
                "access_token",
            ):
                with (
                    subtests.test(key=key),
                    pytest.raises(
                        SensitiveContentError,
                        match="cannot persist credential material",
                    ),
                ):
                    store.put_operation({"id": f"op-{key}", "details": {key: "secret"}})

    def test_persists_operations_progress_events_snapshots_and_metrics(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "mlxctl" / "state.sqlite3"
            store = OperationalStateStore(path)
            store.put_operation(
                {"id": "op-1", "kind": "model.install", "status": "running"}
            )
            progress = store.append_progress(
                "op-1", {"completed": 2, "total": 10, "unit": "files"}
            )
            event = store.append_event(
                {"operation_id": "op-1", "kind": "checkpoint", "label": "weights"}
            )
            store.put_snapshot(
                {"kind": "service", "id": "code", "state": "ready", "version": 3}
            )
            metric = store.record_metric(
                {"kind": "request", "service": "code", "duration_ms": 125.0}
            )

            reopened = OperationalStateStore(path)

            assert reopened.operation("op-1") == {
                "id": "op-1",
                "kind": "model.install",
                "status": "running",
            }
            assert reopened.progress("op-1") == (progress,)
            assert reopened.events("op-1") == (progress, event)
            assert reopened.snapshot("service", "code") == {
                "id": "code",
                "kind": "service",
                "state": "ready",
                "version": 3,
            }
            assert reopened.metrics("request") == (metric,)
            assert tuple(metric) == ("duration_ms", "kind", "sequence", "service")
            assert reopened.metadata() == {"journal_mode": "wal", "schema_version": 1}
            assert stat.S_IMODE(path.stat().st_mode) == 0o600
            assert stat.S_IMODE(path.parent.stat().st_mode) == 0o700

    def test_concurrent_stores_initialize_and_write_without_losing_records(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "state.sqlite3"
            ready = threading.Barrier(8)

            def write(index: int) -> None:
                ready.wait()
                store = OperationalStateStore(path)
                store.put_operation(
                    {"id": f"op-{index:02}", "kind": "probe", "status": "done"}
                )

            with ThreadPoolExecutor(max_workers=8) as pool:
                tuple(pool.map(write, range(8)))

            assert tuple(
                operation["id"]
                for operation in OperationalStateStore(path).operations()
            ) == tuple(f"op-{index:02}" for index in range(8))

    def test_rejects_prompt_or_response_content_at_any_depth(self) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = OperationalStateStore(Path(directory) / "state.sqlite3")

            with pytest.raises(
                SensitiveContentError,
                match="cannot persist inference content at details.prompt",
            ):
                store.put_operation(
                    {"id": "op-secret", "details": {"prompt": "do not store me"}}
                )

            assert store.operation("op-secret") is None

    def test_preserves_versioned_snapshots_and_returns_the_latest_by_default(
        self,
    ) -> None:
        with tempfile.TemporaryDirectory() as directory:
            store = OperationalStateStore(Path(directory) / "state.sqlite3")
            first = store.put_snapshot(
                {"kind": "service", "id": "chat", "state": "starting", "version": 1}
            )
            second = store.put_snapshot(
                {"kind": "service", "id": "chat", "state": "ready", "version": 2}
            )

            assert store.snapshot("service", "chat") == second
            assert store.snapshot("service", "chat", version=1) == first
            assert store.snapshots("service") == (first, second)

            with pytest.raises(ValueError, match="version 1 is immutable"):
                store.put_snapshot(
                    {"kind": "service", "id": "chat", "state": "failed", "version": 1}
                )


FOREIGN = {
    "same names": ("operations", "events", "snapshots", "metrics"),
    "some of the names": ("events",),
    "other names": ("bookmarks",),
}


@pytest.mark.parametrize("version", [0, 1])
@pytest.mark.parametrize("names", FOREIGN.values(), ids=FOREIGN)
def test_a_database_of_another_program_is_refused_unchanged(
    tmp_path: Path, names: tuple[str, ...], version: int
) -> None:
    path = tmp_path / "state.sqlite3"
    with closing(sqlite3.connect(path)) as connection, connection:
        for name in names:
            connection.execute(f"CREATE TABLE {name} (id INTEGER PRIMARY KEY, x)")
        connection.execute(f"PRAGMA user_version = {version}")
    before = path.read_bytes()

    with pytest.raises(ApplicationError) as raised:
        OperationalStateStore(path)

    assert raised.value.code == "foreign_database"
    assert str(path) in raised.value.message
    assert "MLXCTL_STATE_DIR" in raised.value.message
    assert path.read_bytes() == before
    assert not owns_database(path)


def test_a_file_that_is_no_database_is_refused_unchanged(tmp_path: Path) -> None:
    path = tmp_path / "state.sqlite3"
    path.write_text("my notes, which are long enough to not be a header " * 20)
    before = path.read_bytes()

    with pytest.raises(ApplicationError, match="cannot read"):
        OperationalStateStore(path)

    assert path.read_bytes() == before


def test_a_database_with_an_added_table_works_but_is_not_only_ours(
    tmp_path: Path,
) -> None:
    path = tmp_path / "state.sqlite3"
    OperationalStateStore(path)
    assert owns_database(path)
    with closing(sqlite3.connect(path)) as connection, connection:
        connection.execute("CREATE TABLE mine (x)")

    OperationalStateStore(path).put_snapshot({"kind": "a", "id": "b", "version": 1})

    assert not owns_database(path)


@pytest.mark.parametrize("compose", [compose_local, compose_daemon, None])
def test_a_refused_database_keeps_its_mode_and_the_folders_theirs(
    tmp_path: Path, compose: Callable[..., object] | None
) -> None:
    paths = MlxctlPaths(
        tmp_path / "config", tmp_path / "state", tmp_path / "data", tmp_path / "logs"
    )
    paths.state_dir.mkdir()
    paths.config_dir.mkdir()
    with closing(sqlite3.connect(paths.state_db)) as connection, connection:
        connection.execute("CREATE TABLE bookmarks (x)")
    for path, mode in (
        (paths.state_db, 0o644),
        (paths.state_dir, 0o755),
        (paths.config_dir, 0o755),
    ):
        path.chmod(mode)

    def found() -> dict[str, int]:
        return {str(path): path.stat().st_mode for path in tmp_path.rglob("*")}

    before = found()

    with pytest.raises(ApplicationError) as raised:
        if compose is None:
            OperationalStateStore(paths.state_db)
        else:
            compose(paths=paths, home=tmp_path)

    assert raised.value.code == "foreign_database"
    assert found() == before


def test_a_locked_database_is_reported_as_in_use(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(state_store, "_BUSY_SECONDS", 0)
    path = tmp_path / "state.sqlite3"
    store = OperationalStateStore(path)
    with closing(sqlite3.connect(path, isolation_level=None)) as connection:
        connection.execute("BEGIN IMMEDIATE")
        with pytest.raises(ApplicationError, match="Try again") as written:
            store.put_snapshot({"kind": "a", "id": "b", "version": 1})
        connection.execute("ROLLBACK")

    with closing(sqlite3.connect(path, isolation_level=None)) as connection:
        connection.execute("PRAGMA journal_mode = DELETE")
        connection.execute("BEGIN EXCLUSIVE")
        for use in (OperationalStateStore, owns_database):
            with pytest.raises(ApplicationError, match="Try again") as opened:
                use(path)
            assert opened.value.code == "database_busy"
            assert str(path) in opened.value.message

    assert written.value.code == "database_busy"
    OperationalStateStore(path)


@pytest.mark.parametrize("closed", ["file", "unreadable file", "folder"])
def test_missing_permissions_are_not_reported_as_another_program(
    tmp_path: Path, closed: str
) -> None:
    path = tmp_path / "state" / "state.sqlite3"
    OperationalStateStore(path)
    target = path.parent if closed == "folder" else path
    mode = {"file": 0o400, "unreadable file": 0, "folder": 0o500}[closed]
    target.chmod(mode)
    try:
        with pytest.raises(ApplicationError) as raised:
            OperationalStateStore(path)
        assert stat.S_IMODE(target.stat().st_mode) == mode
    finally:
        target.chmod(0o700)

    assert raised.value.code == "database_permissions"
    assert str(path) in raised.value.message
