"""SQLite WAL storage for mlxctl operational state."""

from __future__ import annotations

import json
import math
import os
import sqlite3
import stat
import threading
from collections.abc import Generator, Mapping
from contextlib import closing, contextmanager
from functools import cache
from pathlib import Path

from mlxctl.application.dispatch import ApplicationError

_SCHEMA_LOCK = threading.Lock()
_SCHEMA_VERSION = 1
# How long to wait for another process that has locked the database.
_BUSY_SECONDS = 10
_SCHEMA = """
CREATE TABLE IF NOT EXISTS operations (
    operation_id TEXT PRIMARY KEY,
    dto_json TEXT NOT NULL
);
CREATE TABLE IF NOT EXISTS events (
    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
    operation_id TEXT NOT NULL REFERENCES operations(operation_id),
    kind TEXT NOT NULL,
    dto_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS events_by_operation
    ON events(operation_id, sequence);
CREATE TABLE IF NOT EXISTS snapshots (
    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    resource_id TEXT NOT NULL,
    version TEXT NOT NULL,
    dto_json TEXT NOT NULL,
    UNIQUE(kind, resource_id, version)
);
CREATE TABLE IF NOT EXISTS metrics (
    sequence INTEGER PRIMARY KEY AUTOINCREMENT,
    kind TEXT NOT NULL,
    dto_json TEXT NOT NULL
);
CREATE INDEX IF NOT EXISTS metrics_by_kind
    ON metrics(kind, sequence);
"""
_SENSITIVE_KEYS = frozenset(
    {
        "messages",
        "prompt",
        "prompt_text",
        "prompts",
        "request_body",
        "response",
        "response_body",
        "response_text",
        "responses",
    }
)
_CREDENTIAL_KEYS = frozenset(
    {
        "access_token",
        "api_key",
        "api_token",
        "authorization",
        "bearer_token",
        "client_secret",
        "cookie",
        "credentials",
        "password",
        "private_key",
        "refresh_token",
        "secret",
        "set-cookie",
        "x-api-key",
        "token",
    }
)


class SensitiveContentError(ValueError):
    """Operational state attempted to persist inference content."""


class OperationalStateStore:
    """Persist deterministic operational DTOs in a private SQLite database."""

    def __init__(self, path: str | Path) -> None:
        self._path = Path(path)
        check_existing_database(self._path)
        self._prepare_path()
        with _SCHEMA_LOCK, self._connection() as connection:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            if version not in (0, _SCHEMA_VERSION):
                raise RuntimeError(f"unsupported operational schema version {version}")
            if version == 0:
                connection.executescript(
                    f"BEGIN IMMEDIATE; {_SCHEMA} PRAGMA user_version = 1; COMMIT;"
                )
        self._secure_files()

    def metadata(self) -> dict[str, object]:
        """Return stable schema and journaling metadata."""
        with self._connection() as connection:
            version = connection.execute("PRAGMA user_version").fetchone()[0]
            mode = connection.execute("PRAGMA journal_mode").fetchone()[0]
        return {"journal_mode": str(mode).lower(), "schema_version": int(version)}

    def put_operation(self, operation: Mapping[str, object]) -> dict[str, object]:
        """Create or replace one durable operation DTO by identity."""
        dto = _record(operation)
        operation_id = _identity(dto, "id", "operation")
        with self._connection() as connection:
            connection.execute(
                """
                INSERT INTO operations(operation_id, dto_json) VALUES (?, ?)
                ON CONFLICT(operation_id) DO UPDATE SET dto_json = excluded.dto_json
                """,
                (operation_id, _encode(dto)),
            )
        return dto

    def operation(self, operation_id: str) -> dict[str, object] | None:
        """Return one operation DTO, or ``None`` when it is unknown."""
        with self._connection() as connection:
            row = connection.execute(
                "SELECT dto_json FROM operations WHERE operation_id = ?",
                (operation_id,),
            ).fetchone()
        return _decode(row[0]) if row else None

    def operations(self) -> tuple[dict[str, object], ...]:
        """Return operation DTOs ordered by identity."""
        with self._connection() as connection:
            rows = connection.execute(
                "SELECT dto_json FROM operations ORDER BY operation_id"
            ).fetchall()
        return tuple(_decode(row[0]) for row in rows)

    def append_progress(
        self, operation_id: str, progress: Mapping[str, object]
    ) -> dict[str, object]:
        """Append a durable progress event for an operation."""
        dto = _record(progress)
        reserved = {"kind", "operation_id", "sequence"} & set(dto)
        if reserved:
            raise ValueError(
                f"progress uses reserved keys: {', '.join(sorted(reserved))}"
            )
        return self.append_event(
            {"kind": "progress", "operation_id": operation_id, "progress": dto}
        )

    def append_event(self, event: Mapping[str, object]) -> dict[str, object]:
        """Append an immutable event and assign its database sequence."""
        dto = _record(event)
        if "sequence" in dto:
            raise ValueError("event sequence is assigned by the state store")
        operation_id = _identity(dto, "operation_id", "event")
        kind = _identity(dto, "kind", "event")
        with self._connection() as connection:
            cursor = connection.execute(
                "INSERT INTO events(operation_id, kind, dto_json) VALUES (?, ?, ?)",
                (operation_id, kind, _encode(dto)),
            )
            sequence = cursor.lastrowid
            assert sequence is not None
        return _record({**dto, "sequence": sequence})

    def events(self, operation_id: str | None = None) -> tuple[dict[str, object], ...]:
        """Return immutable events in sequence order."""
        if operation_id is None:
            sql = "SELECT sequence, dto_json FROM events ORDER BY sequence"
            parameters: tuple[object, ...] = ()
        else:
            sql = "SELECT sequence, dto_json FROM events WHERE operation_id = ? ORDER BY sequence"
            parameters = (operation_id,)
        with self._connection() as connection:
            rows = connection.execute(sql, parameters).fetchall()
        return tuple(_record({**_decode(row[1]), "sequence": row[0]}) for row in rows)

    def progress(self, operation_id: str) -> tuple[dict[str, object], ...]:
        """Return only progress events for an operation."""
        return tuple(
            event for event in self.events(operation_id) if event["kind"] == "progress"
        )

    def put_snapshot(self, snapshot: Mapping[str, object]) -> dict[str, object]:
        """Create or replace the latest versioned resource snapshot."""
        dto = _record(snapshot)
        kind = _identity(dto, "kind", "snapshot")
        resource_id = _identity(dto, "id", "snapshot")
        version = _snapshot_version(dto)
        encoded = _encode(dto)
        with self._connection() as connection:
            cursor = connection.execute(
                """
                INSERT INTO snapshots(kind, resource_id, version, dto_json)
                VALUES (?, ?, ?, ?)
                ON CONFLICT(kind, resource_id, version)
                DO NOTHING
                """,
                (kind, resource_id, version, encoded),
            )
            if cursor.rowcount == 0:
                stored = connection.execute(
                    """
                    SELECT dto_json FROM snapshots
                    WHERE kind = ? AND resource_id = ? AND version = ?
                    """,
                    (kind, resource_id, version),
                ).fetchone()[0]
                if stored != encoded:
                    raise ValueError(
                        f"snapshot {kind}/{resource_id} version {dto['version']!r} "
                        "is immutable"
                    )
        return dto

    def snapshot(
        self, kind: str, resource_id: str, *, version: str | int | None = None
    ) -> dict[str, object] | None:
        """Return the latest or one exact versioned resource snapshot."""
        with self._connection() as connection:
            if version is None:
                row = connection.execute(
                    """
                    SELECT dto_json FROM snapshots
                    WHERE kind = ? AND resource_id = ?
                    ORDER BY sequence DESC LIMIT 1
                    """,
                    (kind, resource_id),
                ).fetchone()
            else:
                row = connection.execute(
                    """
                    SELECT dto_json FROM snapshots
                    WHERE kind = ? AND resource_id = ? AND version = ?
                    """,
                    (kind, resource_id, _encode_version(version)),
                ).fetchone()
        return _decode(row[0]) if row else None

    def snapshots(self, kind: str | None = None) -> tuple[dict[str, object], ...]:
        """Return latest snapshots in deterministic resource order."""
        if kind is None:
            sql = "SELECT dto_json FROM snapshots ORDER BY sequence"
            parameters: tuple[object, ...] = ()
        else:
            sql = "SELECT dto_json FROM snapshots WHERE kind = ? ORDER BY sequence"
            parameters = (kind,)
        with self._connection() as connection:
            rows = connection.execute(sql, parameters).fetchall()
        return tuple(_decode(row[0]) for row in rows)

    def record_metric(self, metric: Mapping[str, object]) -> dict[str, object]:
        """Append one content-free metric DTO."""
        dto = _record(metric)
        if "sequence" in dto:
            raise ValueError("metric sequence is assigned by the state store")
        kind = _identity(dto, "kind", "metric")
        with self._connection() as connection:
            cursor = connection.execute(
                "INSERT INTO metrics(kind, dto_json) VALUES (?, ?)",
                (kind, _encode(dto)),
            )
            sequence = cursor.lastrowid
            assert sequence is not None
        return _record({**dto, "sequence": sequence})

    def metrics(self, kind: str | None = None) -> tuple[dict[str, object], ...]:
        """Return metrics in sequence order, optionally filtered by kind."""
        if kind is None:
            sql = "SELECT sequence, dto_json FROM metrics ORDER BY sequence"
            parameters: tuple[object, ...] = ()
        else:
            sql = "SELECT sequence, dto_json FROM metrics WHERE kind = ? ORDER BY sequence"
            parameters = (kind,)
        with self._connection() as connection:
            rows = connection.execute(sql, parameters).fetchall()
        return tuple(_record({**_decode(row[1]), "sequence": row[0]}) for row in rows)

    def _prepare_path(self) -> None:
        _prepare_private_directory(self._path.parent)
        descriptor = _open_private_file(self._path, os.O_RDWR | os.O_CREAT)
        os.close(descriptor)

    def _connect(self) -> sqlite3.Connection:
        self._validate_database_files()
        connection = sqlite3.connect(self._path, timeout=_BUSY_SECONDS)
        try:
            connection.execute(f"PRAGMA busy_timeout = {_BUSY_SECONDS * 1000}")
            connection.execute("PRAGMA foreign_keys = ON")
            connection.execute("PRAGMA journal_mode = WAL")
            return connection
        except Exception:
            connection.close()
            raise

    @contextmanager
    def _connection(self) -> Generator[sqlite3.Connection, None, None]:
        with _explaining_refusals(self._path):
            connection = self._connect()
            try:
                with connection:
                    yield connection
            finally:
                connection.close()
                self._secure_files()

    def _secure_files(self) -> None:
        self._validate_database_files(chmod=True)

    def _validate_database_files(self, *, chmod: bool = False) -> None:
        _validate_files(self._path, chmod=chmod)


def _validate_files(database: Path, *, chmod: bool = False) -> None:
    for path in (
        database,
        Path(f"{database}-wal"),
        Path(f"{database}-shm"),
        Path(f"{database}-journal"),
    ):
        try:
            descriptor = os.open(
                path,
                os.O_RDONLY
                | os.O_NONBLOCK  # a named pipe would wait for a writer
                | os.O_CLOEXEC
                | getattr(os, "O_NOFOLLOW", 0),
            )
        except FileNotFoundError:
            continue
        except PermissionError as error:
            raise _no_permission(path, error) from error
        try:
            metadata = os.fstat(descriptor)
            if not stat.S_ISREG(metadata.st_mode):
                raise OSError(f"operational state target is not a regular file: {path}")
            if metadata.st_uid != os.getuid():
                raise PermissionError(
                    f"operational state target is not user-owned: {path}"
                )
            if chmod:
                os.fchmod(descriptor, 0o600)
        finally:
            os.close(descriptor)


def check_existing_database(path: Path) -> None:
    """Refuse a database that mlxctl did not make.

    Call this before anything changes the file or the mode of its folder. A database
    that does not exist yet is fine.
    """

    _validate_files(path)
    if path.exists():
        _require_own_tables(path)


@contextmanager
def _explaining_refusals(path: Path) -> Generator[None, None, None]:
    """Tell a database that is in use, or closed to mlxctl, from a foreign one."""

    try:
        yield
    except sqlite3.OperationalError as error:
        # The low byte is the error, and the rest says more about it.
        code = getattr(error, "sqlite_errorcode", 0) & 0xFF
        if code in {sqlite3.SQLITE_BUSY, sqlite3.SQLITE_LOCKED}:
            raise ApplicationError(
                "database_busy",
                f"{path} is in use: another process has locked it. Try again in a "
                "moment.",
            ) from error
        if code in {
            sqlite3.SQLITE_PERM,
            sqlite3.SQLITE_READONLY,
            sqlite3.SQLITE_CANTOPEN,
        }:
            raise _no_permission(path, error) from error
        raise


def _no_permission(path: Path, error: Exception) -> ApplicationError:
    reason = getattr(error, "strerror", None) or error
    return ApplicationError(
        "database_permissions",
        f"mlxctl cannot open {path} for writing ({reason}). Check the permissions of "
        "the file and its folder: you must be able to read and write both. mlxctl "
        "uses mode 0600 for the file and 0700 for the folder.",
    )


def owns_database(path: Path) -> bool:
    """Say whether an existing database holds mlxctl's tables and nothing else."""

    found = _tables(path)
    return not found or found == _own_tables()


def _require_own_tables(path: Path) -> None:
    """Refuse a database without mlxctl's tables, before anything changes it.

    An empty one is new. Tables that were added to mlxctl's own do no harm.
    """

    try:
        found = _tables(path)
    except sqlite3.Error as error:
        problem = f"mlxctl cannot read {path} as its database ({error})"
    else:
        if not found or _own_tables().items() <= found.items():
            return
        problem = f"{path} is a database that mlxctl did not make"
    raise ApplicationError(
        "foreign_database",
        f"{problem}, so mlxctl left it as it is and did nothing else. "
        "MLXCTL_STATE_DIR, or XDG_STATE_HOME, sets the folder that it is in. If it "
        "belongs to another program, set MLXCTL_STATE_DIR to another folder.",
    )


@cache
def _own_tables() -> Mapping[str, object]:
    with closing(sqlite3.connect(":memory:")) as connection:
        connection.executescript(_SCHEMA)
        return _describe(connection)


def _tables(path: Path) -> Mapping[str, object]:
    uri = f"{path.absolute().as_uri()}?mode=rw"
    with (
        _explaining_refusals(path),
        closing(sqlite3.connect(uri, uri=True, timeout=_BUSY_SECONDS)) as connection,
    ):
        return _describe(connection)


def _describe(connection: sqlite3.Connection) -> Mapping[str, object]:
    """Map each table to its columns, and each view and trigger to its kind."""

    return {
        name: tuple(
            connection.execute(
                'SELECT name, upper(type), "notnull", pk FROM pragma_table_info(?)',
                (name,),
            )
        )
        if kind == "table"
        else kind
        for kind, name in connection.execute(
            "SELECT type, name FROM sqlite_master "
            "WHERE type IN ('table', 'view', 'trigger')"
        ).fetchall()
        if not name.startswith("sqlite_")
    }


def _identity(dto: Mapping[str, object], key: str, noun: str) -> str:
    value = dto.get(key)
    if not isinstance(value, str) or not value:
        raise ValueError(f"{noun} requires non-empty string '{key}'")
    return value


def _snapshot_version(dto: Mapping[str, object]) -> str:
    if "version" not in dto:
        raise ValueError("snapshot requires 'version'")
    return _encode_version(dto["version"])


def _encode_version(value: object) -> str:
    if not isinstance(value, str) and type(value) is not int:
        raise ValueError("snapshot version must be a string or integer")
    if value == "":
        raise ValueError("snapshot version must not be empty")
    return json.dumps(value, separators=(",", ":"))


def _record(value: Mapping[str, object]) -> dict[str, object]:
    normalized = _normalize(value, ())
    if not isinstance(normalized, dict):
        raise TypeError("operational DTO must be a mapping")
    return normalized


def _normalize(value: object, path: tuple[str, ...]) -> object:
    if isinstance(value, Mapping):
        result = {}
        for raw_key in sorted(value, key=str):
            if not isinstance(raw_key, str):
                raise TypeError("operational DTO keys must be strings")
            if raw_key.casefold() in _SENSITIVE_KEYS:
                location = ".".join((*path, raw_key))
                raise SensitiveContentError(
                    f"operational state cannot persist inference content at {location}"
                )
            normalized_key = raw_key.casefold()
            if normalized_key in _CREDENTIAL_KEYS or (
                normalized_key.endswith("_token") and normalized_key != "birth_token"
            ):
                location = ".".join((*path, raw_key))
                raise SensitiveContentError(
                    "operational state cannot persist credential material at "
                    f"{location}"
                )
            result[raw_key] = _normalize(value[raw_key], (*path, raw_key))
        return result
    if isinstance(value, (list, tuple)):
        return [_normalize(item, path) for item in value]
    if value is None or isinstance(value, (str, bool, int)):
        return value
    if isinstance(value, float) and math.isfinite(value):
        return value
    raise TypeError(f"operational DTO contains unsupported value {value!r}")


def _prepare_private_directory(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    metadata = path.lstat()
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
        raise RuntimeError(f"private state path is not a directory: {path}")
    if metadata.st_uid != os.getuid():
        raise PermissionError(f"private state path is not user-owned: {path}")
    os.chmod(path, 0o700, follow_symlinks=False)


def _open_private_file(path: Path, flags: int) -> int:
    try:
        descriptor = os.open(
            path,
            flags | os.O_CLOEXEC | getattr(os, "O_NOFOLLOW", 0),
            0o600,
        )
    except PermissionError as error:
        raise _no_permission(path, error) from error
    try:
        metadata = os.fstat(descriptor)
        if not stat.S_ISREG(metadata.st_mode):
            raise OSError(f"operational state target is not a regular file: {path}")
        if metadata.st_uid != os.getuid():
            raise PermissionError(f"operational state target is not user-owned: {path}")
        os.fchmod(descriptor, 0o600)
    except Exception:
        os.close(descriptor)
        raise
    return descriptor


def _encode(dto: Mapping[str, object]) -> str:
    return json.dumps(dto, allow_nan=False, separators=(",", ":"), sort_keys=True)


def _decode(payload: str) -> dict[str, object]:
    value = json.loads(payload)
    if not isinstance(value, dict):
        # Malformed persisted state is an operational failure.
        raise RuntimeError("stored operational DTO is not an object")  # noqa: TRY004
    return _record(value)
