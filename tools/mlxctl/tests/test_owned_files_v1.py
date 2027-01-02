"""What product removal deletes in mlxctl's folders, and what it leaves there."""

from __future__ import annotations

import contextlib
import json
import os
import shutil
import socket
import sqlite3
import tempfile
import threading
from collections.abc import Callable, Iterator, Sequence
from contextlib import closing
from dataclasses import replace
from pathlib import Path
from typing import Any

import pytest
from tomlkit.exceptions import KeyAlreadyPresent, TOMLKitError

from mlxctl.application.config_schema import validate_config
from mlxctl.application.dispatch import ApplicationError
from mlxctl.infrastructure import checked_deletion, owned_files, state_store
from mlxctl.infrastructure.config_store import ConfigStore
from mlxctl.infrastructure.gateway_credential import GatewayCredential
from mlxctl.infrastructure.owned_files import (
    MODE_NOTE,
    NO_MARKER,
    UNRECOGNIZED,
    OwnedFiles,
    OwnedItem,
    Protection,
    Step,
)
from mlxctl.infrastructure.paths_v1 import MlxctlPaths
from mlxctl.infrastructure.state_store import OperationalStateStore
from mlxctl.infrastructure.system_adapters import (
    RETAINED_LOG_FILES,
    _RotatingLogWriter,
)

TOKEN = "a1" * 16


@pytest.fixture
def home() -> Iterator[Path]:
    # A Unix socket path has to be short, which pytest's tmp_path is not.
    with tempfile.TemporaryDirectory(prefix="mlxctl-") as directory:
        yield Path(directory).resolve()


@pytest.fixture
def paths(home: Path) -> MlxctlPaths:
    return separate(home)


def separate(home: Path) -> MlxctlPaths:
    return MlxctlPaths(home / "config", home / "state", home / "data", home / "logs")


def install(paths: MlxctlPaths, name: str = "optiq-1") -> Path:
    root = paths.runtime_dir / name
    (root / "bin").mkdir(parents=True)
    (root / "bin/python").write_text("runs")
    (root / "bin/python3").symlink_to("python")
    (root / ".mlxctl-runtime-owner.json").write_text(
        json.dumps(
            {
                "installation_id": name,
                "owner": "mlxctl",
                "root": str(root.resolve()),
                "schema_version": 1,
            }
        )
    )
    return root


def unfinished(paths: MlxctlPaths, name: str = f".optiq-1.staging-{TOKEN}") -> Path:
    stage = paths.runtime_dir / name
    (stage / "bin").mkdir(parents=True)
    return stage


def fill(paths: MlxctlPaths) -> None:
    """Let mlxctl's own code write its files, as in normal use."""

    paths.prepare()
    config = ConfigStore(paths.config_file, validate_config)
    config.import_text("schema_version = 1\n")
    config.import_text("schema_version = 1\n\n[gateway]\nport = 9\n")
    OperationalStateStore(paths.state_db).put_snapshot(
        {"kind": "test", "id": "x", "version": 1}
    )
    GatewayCredential(paths.gateway_credential).load_or_create()
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(paths.control_socket))
    (paths.log_dir / "supervisor.log").write_text("started\n")
    writer = _RotatingLogWriter(
        paths.log_dir / "coding.log",
        max_bytes=4,
        retained_files=RETAINED_LOG_FILES,
        lock=threading.Lock(),
    )
    writer.write(b"x" * 30)
    install(paths)
    unfinished(paths)


def owned(paths: MlxctlPaths, **options: Any) -> OwnedFiles:
    return OwnedFiles(paths, services={"coding"}, **options)


def remove(files: OwnedFiles) -> None:
    for item in files.listing().items:
        files.delete(item)
    for folder in files.listing().folders:
        files.delete_folder(folder)


def stays(files: OwnedFiles) -> dict[str, tuple[str, tuple[str, ...]]]:
    return {row.folder: (row.reason, row.names) for row in files.listing().stays}


def names(files: OwnedFiles) -> set[str]:
    return {item.path.name for item in files.listing().items}


def test_everything_that_mlxctl_writes_goes(paths: MlxctlPaths, home: Path) -> None:
    fill(paths)
    files = owned(paths)
    assert files.listing().stays == ()
    assert {f"coding.log.{index}" for index in range(1, 4)} <= names(files)

    remove(files)

    assert list(home.iterdir()) == []


@pytest.mark.parametrize(
    "name",
    [
        "config/.config.toml.abcd_123.tmp",
        f"config/.config.toml.history/.{'a' * 64}.toml.abcd_123.tmp",
        "state/.gateway.token.0123456789abcdef.tmp",
        "state/clients/.codex.ownership.json.abcd_123.tmp",
        "state/clients/.hindsight-my.profile.config.backup.abcd_123.tmp",
    ],
)
def test_temporary_files_of_a_crash_go_without_being_reviewed(
    paths: MlxctlPaths, home: Path, name: str
) -> None:
    fill(paths)
    reviewed = owned(paths).listing().lasting()
    (home / name).parent.mkdir(exist_ok=True)
    (home / name).write_text("x")

    files = owned(paths)

    assert name.rsplit("/", 1)[-1] in names(files)
    assert set(files.listing().lasting()) - set(reviewed) <= {
        str(paths.state_dir / "clients")
    }
    remove(files)
    assert list(home.iterdir()) == []


NOT_OURS = [
    "config/.DS_Store",
    "config/config.toml~",
    "config/.config.toml.history/notes.toml",
    "state/state.sqlite3.bak",
    "state/clients/notes.txt",
    "data/models/weights.bin",
    "data/runtimes/notes.txt",
    "logs/other.log",
    "logs/coding.log.4",
    "logs/coding.log.old",
    "logs/supervisor.log.1",
]


@pytest.mark.parametrize("name", NOT_OURS)
def test_an_unlisted_entry_stays_and_keeps_its_folders(
    paths: MlxctlPaths, home: Path, name: str
) -> None:
    fill(paths)
    entry = home / name
    entry.parent.mkdir(exist_ok=True)
    entry.write_text("mine")
    files = owned(paths)
    top = entry if entry.parent.name != "models" else entry.parent
    assert stays(files)[str(top.parent)] == (UNRECOGNIZED, (top.name,))

    remove(files)

    assert entry.read_text() == "mine"
    left = {path for path in home.rglob("*")}
    assert left == {entry, *(p for p in entry.parents if home in p.parents)}


def test_staying_entries_are_counted_and_the_first_ones_named(
    paths: MlxctlPaths,
) -> None:
    fill(paths)
    for index in range(7):
        (paths.log_dir / f"mine-{index}").write_text("x")

    (row,) = owned(paths).listing().stays

    assert (row.count, row.names) == (7, tuple(f"mine-{i}" for i in range(5)))
    assert row.note == MODE_NOTE


@pytest.mark.parametrize(
    "name", ["config/config.toml.lock", "state/gateway.token", "logs/supervisor.log"]
)
@pytest.mark.parametrize("kind", ["link", "folder"])
def test_a_link_or_folder_with_a_listed_name_stays(
    paths: MlxctlPaths, home: Path, name: str, kind: str
) -> None:
    fill(paths)
    target = home / "target"
    target.write_text("mine")
    (home / name).unlink()
    if kind == "link":
        (home / name).symlink_to(target)
    else:
        (home / name).mkdir()

    remove(owned(paths))

    assert os.path.lexists(home / name)
    assert target.read_text() == "mine"


@pytest.mark.parametrize("name", ["data/runtimes", "state/clients"])
def test_an_inner_folder_that_is_a_link_is_not_entered(
    paths: MlxctlPaths, home: Path, name: str
) -> None:
    fill(paths)
    elsewhere = home / "elsewhere"
    if (home / name).exists():
        (home / name).rename(elsewhere)
    else:
        elsewhere.mkdir()
        (elsewhere / ".codex.config.backup.abcd1234.tmp").write_text("x")
    (home / name).symlink_to(elsewhere)
    before = sorted(elsewhere.rglob("*"))

    remove(owned(paths))

    assert (home / name).is_symlink()
    assert sorted(elsewhere.rglob("*")) == before


def test_a_database_with_other_tables_stays_with_its_side_files(
    paths: MlxctlPaths,
) -> None:
    fill(paths)
    connection = sqlite3.connect(paths.state_db)
    connection.execute("CREATE TABLE mine (x)")
    connection.commit()
    try:
        files = owned(paths)
        assert not {name for name in names(files) if "sqlite3" in name}
        (row,) = files.listing().stays
        assert "tables that mlxctl did not make" in row.reason
    finally:
        connection.close()
    remove(files)
    assert [path.name for path in paths.state_dir.iterdir()] == ["state.sqlite3"]


def test_a_database_with_the_same_table_names_stays(paths: MlxctlPaths) -> None:
    fill(paths)
    paths.state_db.unlink()
    with closing(sqlite3.connect(paths.state_db)) as connection, connection:
        for name in ("operations", "events", "snapshots", "metrics"):
            connection.execute(f"CREATE TABLE {name} (mine)")

    remove(files := owned(paths))

    assert "tables that mlxctl did not make" in stays(files)[str(paths.state_dir)][0]
    assert paths.state_db.exists()


def test_a_token_in_another_format_stays_and_is_not_shown(paths: MlxctlPaths) -> None:
    fill(paths)
    paths.gateway_credential.write_text("my own secret token, not from mlxctl\n")

    remove(files := owned(paths))

    assert paths.gateway_credential.exists()
    assert "secret" not in str(files.listing())


def test_a_configuration_of_another_program_stays(paths: MlxctlPaths) -> None:
    fill(paths)
    paths.config_file.write_text('theme = "dark"\n')

    remove(owned(paths))

    assert paths.config_file.read_text() == 'theme = "dark"\n'


def test_logs_of_unknown_services_stay(paths: MlxctlPaths) -> None:
    fill(paths)

    remove(OwnedFiles(paths))

    assert "coding.log" in {path.name for path in paths.log_dir.iterdir()}
    assert not (paths.log_dir / "supervisor.log").exists()


def test_a_log_that_rotates_does_not_change_what_was_reviewed(
    paths: MlxctlPaths,
) -> None:
    fill(paths)
    log = paths.log_dir / "coding.log"
    log.write_text("x")
    reviewed = owned(paths).listing().lasting()

    log.replace(log.with_name("coding.log.1"))

    assert owned(paths).listing().lasting() == reviewed


def test_a_socket_that_still_answers_stays(paths: MlxctlPaths) -> None:
    fill(paths)
    paths.control_socket.unlink()
    with socket.socket(socket.AF_UNIX) as listener:
        listener.bind(str(paths.control_socket))
        listener.listen()
        assert "mlxd.sock" in names(owned(paths))  # the plan stops mlxd first
        assert "mlxd.sock" not in names(owned(paths, stopped=True))


@pytest.mark.parametrize("damage", ["missing", "not JSON", "another path", "link"])
def test_an_installation_without_a_valid_marker_stays(
    paths: MlxctlPaths, damage: str
) -> None:
    fill(paths)
    root = install(paths, "mlx-lm-2")
    marker = root / ".mlxctl-runtime-owner.json"
    content = json.loads(marker.read_text())
    marker.unlink()
    if damage == "not JSON":
        marker.write_text("{")
    elif damage == "another path":
        marker.write_text(json.dumps({**content, "root": "/elsewhere/mlx-lm-2"}))
    elif damage == "link":
        (paths.data_dir / "marker").write_text(json.dumps(content))
        marker.symlink_to(paths.data_dir / "marker")
    files = owned(paths)
    assert stays(files)[str(paths.runtime_dir)] == (NO_MARKER, ("mlx-lm-2",))

    remove(files)

    assert (root / "bin/python").exists()
    assert [path.name for path in paths.runtime_dir.iterdir()] == ["mlx-lm-2"]


@pytest.mark.parametrize(
    "name",
    [
        ".optiq-1.staging-" + "a" * 31,
        ".optiq-1.staging-" + "a" * 33,
        ".optiq-1.staging-" + "A" * 32,
        ".optiq-1.staging-" + "g" * 32,
        "optiq-1.staging-" + "a" * 32,
        "..staging-" + "a" * 32,
        ".-optiq.staging-" + "a" * 32,
        ".my optiq.staging-" + "a" * 32,
        ".optiq-1.staging-" + "a" * 32 + "\n",
    ],
)
def test_a_folder_named_almost_like_an_unfinished_install_stays(
    paths: MlxctlPaths, name: str
) -> None:
    paths.prepare()
    stage = unfinished(paths, name)

    remove(owned(paths))

    assert (stage / "bin").is_dir()


def test_an_unfinished_install_is_part_of_the_review(paths: MlxctlPaths) -> None:
    paths.prepare()
    before = owned(paths).listing().lasting()
    stage = unfinished(paths)

    assert set(owned(paths).listing().lasting()) - set(before) == {str(stage)}


def test_an_unfinished_install_must_be_a_real_folder(
    paths: MlxctlPaths, home: Path
) -> None:
    paths.prepare()
    (home / "elsewhere").mkdir()
    (home / "elsewhere/mine").write_text("x")
    link = paths.runtime_dir / f".optiq-1.staging-{TOKEN}"
    link.symlink_to(home / "elsewhere")
    file = paths.runtime_dir / f".optiq-2.staging-{TOKEN}"
    file.write_text("x")

    remove(owned(paths))

    assert link.is_symlink()
    assert file.exists()
    assert (home / "elsewhere/mine").exists()


@pytest.mark.parametrize("inside", ["optiq-1", f".optiq-1.staging-{TOKEN}"])
def test_an_installation_that_holds_a_protected_path_stays_whole(
    paths: MlxctlPaths, inside: str
) -> None:
    fill(paths)
    cache = paths.runtime_dir / inside / "hub"
    cache.mkdir()
    before = sorted((paths.runtime_dir / inside).rglob("*"))
    files = owned(paths, protected=[cache / "models--not-there-yet", cache])
    assert str(cache) in stays(files)[str(paths.runtime_dir)][0]

    remove(files)

    assert sorted((paths.runtime_dir / inside).rglob("*")) == before


def test_an_installation_that_holds_another_mlxctl_folder_stays(home: Path) -> None:
    paths = MlxctlPaths(
        home / "config", home / "state", home / "data", home / "data/runtimes/a/logs"
    )
    paths.prepare()
    install(paths, "b")
    (paths.log_dir / "mine.txt").write_text("x")
    (paths.log_dir.parent / "mine.txt").write_text("x")

    remove(owned(paths))

    assert (paths.log_dir / "mine.txt").exists()
    assert (paths.log_dir.parent / "mine.txt").exists()
    assert not (paths.runtime_dir / "b").exists()


@pytest.mark.parametrize("linked", [False, True])
def test_files_inside_a_protected_folder_stay(home: Path, linked: bool) -> None:
    codex = home / ".codex"
    codex.mkdir()
    state = codex
    if linked:
        (home / "link").symlink_to(codex)
        state = home / "link/state"
    paths = MlxctlPaths(home / "config", state, home / "data", home / "logs")
    fill(paths)
    files = owned(paths, protected=[codex])
    assert f"It is in {codex}" in stays(files)[str(state)][0]

    remove(files)

    assert paths.state_db.exists()
    assert paths.gateway_credential.exists()
    assert not paths.config_dir.exists()


def test_deleting_refuses_a_wrong_plan(paths: MlxctlPaths, home: Path) -> None:
    fill(paths)
    cache = paths.runtime_dir / "optiq-1/hub"
    cache.mkdir()
    other = home / "other/supervisor.log"
    other.parent.mkdir()
    other.write_text("x")
    log = paths.log_dir / "supervisor.log"
    files = owned(paths, protected=[cache, log])

    for path, step in (
        (cache, Step.LOGS),
        (cache.parent, Step.RUNTIMES),
        (log, Step.LOGS),
        (other, Step.LOGS),
    ):
        with pytest.raises(ApplicationError) as raised:
            files.delete(OwnedItem(path, step, path))
        assert raised.value.code == "unsafe_path"
        assert path.exists()

    mine = paths.log_dir / "mine.txt"
    mine.write_text("x")
    assert files.delete(OwnedItem(mine, Step.LOGS, mine)) is False
    assert mine.exists()


def test_an_entry_replaced_after_the_listing_stays(
    paths: MlxctlPaths, home: Path
) -> None:
    fill(paths)
    files = owned(paths)
    listed = files.listing().items
    log = paths.log_dir / "supervisor.log"
    log.unlink()
    log.symlink_to(home / "elsewhere")
    marker = paths.runtime_dir / "optiq-1/.mlxctl-runtime-owner.json"
    marker.unlink()

    left = [item.path for item in listed if not files.delete(item)]

    assert left == [marker.parent, log]
    assert log.is_symlink()
    assert marker.parent.exists()


@pytest.mark.parametrize("record", [True, False])
def test_client_files_are_never_deleted_here(paths: MlxctlPaths, record: bool) -> None:
    fill(paths)
    clients = paths.state_dir / "clients"
    clients.mkdir()
    listed = [
        "codex.config.backup",
        "codex-model-catalog.json",
        "codex-model-catalog.backup",
        "hindsight-default.config.backup",
    ]
    if record:
        listed += ["codex.ownership.json", ".codex.config.backup.abcd1234.tmp"]
    for name in listed:
        (clients / name).write_text("original")
    files = owned(paths)
    ((reason, _names),) = [
        (row.reason, row.names)
        for row in files.listing().stays
        if row.folder == str(clients) and "codex.config.backup" in row.names
    ]
    assert reason == (
        "It belongs to client settings that stay."
        if record
        else "No record says what it is for. It can be the only copy of a "
        "client's original settings."
    )

    remove(files)

    assert sorted(path.name for path in clients.iterdir()) == sorted(listed)
    assert [path.name for path in paths.state_dir.iterdir()] == ["clients"]


def test_client_files_that_an_earlier_step_removes_are_not_called_staying(
    paths: MlxctlPaths,
) -> None:
    fill(paths)
    clients = paths.state_dir / "clients"
    clients.mkdir()
    for name in ("codex.ownership.json", "codex.config.backup"):
        (clients / name).write_text("x")

    assert owned(paths, removing=["codex"]).listing().stays == ()
    assert stays(owned(paths, removing=["hindsight-a"]))


LAYOUTS = {
    "separate": ("config", "state", "data", "logs"),
    "all the same": ("one", "one", "one", "one"),
    "inner first": ("one/a/b", "one/a", "one", "one/a/b/c"),
    "outer first": ("one", "one/a", "one/a/b", "one/a/b/c"),
    "in runtimes": ("one", "one/runtimes", "one", "one/runtimes"),
    "in clients": ("one", "one", "two", "one/clients/logs"),
    "not normalized": ("one", "two/../one", "link/one", "one/../one"),
    "the home folder": (".", ".", ".", "."),
}


@pytest.mark.parametrize("records", [False, True])
@pytest.mark.parametrize("layout", LAYOUTS)
def test_nothing_that_stays_is_deleted_in_any_layout(
    home: Path, layout: str, records: bool
) -> None:
    for name in (".codex", ".hindsight", "hub", "one", "two"):
        (home / name).mkdir()
    (home / "link").symlink_to(home)
    config, state, data, logs = (home / name for name in LAYOUTS[layout])
    paths = MlxctlPaths(config, state, data, logs)
    fill(paths)
    clients = paths.state_dir / "clients"
    clients.mkdir(exist_ok=True)
    if records:
        (clients / "codex.ownership.json").write_text("{}")
    marked = paths.runtime_dir / "optiq-1"
    trees = {path.resolve() for path in paths.runtime_dir.glob("*optiq-1*")}
    folders = [
        path
        for path in sorted(home.rglob("*"))
        if path.is_dir()
        and not path.is_symlink()
        and trees.isdisjoint((path, *path.parents))
    ]
    planted = []
    for folder in (home, *folders):
        planted.append(folder / "mine.txt")
        planted[-1].write_text(str(folder))
    protected = [home / name for name in (".codex", ".hindsight", "hub")]
    files = owned(paths, protected=protected)
    shown = files.listing()

    remove(files)

    for path in planted:
        assert path.read_text() == str(path.parent)
    for row in shown.stays:
        for name in row.names:
            assert os.path.lexists(Path(row.folder, name))
    assert (clients / "codex.ownership.json").exists() is records
    assert not marked.exists()
    assert not paths.config_file.exists()
    assert not paths.state_db.exists()
    assert (paths.log_dir / "supervisor.log").exists() is (
        records and layout == "in clients"
    )


@pytest.mark.parametrize("name", ["optiq-1", f".optiq-1.staging-{TOKEN}"])
def test_an_interrupted_deletion_can_be_finished(
    paths: MlxctlPaths, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    fill(paths)
    for folder in paths.runtime_dir.iterdir():
        if folder.name != name:
            shutil.rmtree(folder)
    (paths.runtime_dir / name / "marker").touch()

    def fail(_name: str, *, dir_fd: int) -> None:
        # The marker may already be gone: folders are listed in no fixed order.
        with contextlib.suppress(FileNotFoundError):
            os.unlink("marker", dir_fd=dir_fd)
        raise OSError(16, "Resource busy")

    with monkeypatch.context() as patch:
        patch.setattr(owned_files.shutil, "rmtree", fail)
        with pytest.raises(ApplicationError, match="Resource busy") as raised:
            remove(owned(paths))
    (left,) = paths.runtime_dir.iterdir()
    assert left.name != "optiq-1"  # so setup can install it again
    assert str(left) in str(raised.value)
    assert str(paths.runtime_dir / name) in str(raised.value)
    if name.startswith("."):
        assert left.name == name

    remove(owned(paths))

    assert not paths.data_dir.exists()


def test_an_empty_folder_that_cannot_be_deleted_is_explained(
    paths: MlxctlPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    paths.prepare()

    def busy(_path: str, **_options: object) -> None:
        raise OSError(16, "Resource busy")

    monkeypatch.setattr(os, "rmdir", busy)

    reason = owned(paths).delete_folder(paths.log_dir)

    assert reason == "mlxctl could not delete the empty folder: Resource busy."


@pytest.mark.parametrize("value", ["~/foo", "data", ""])
def test_a_folder_that_is_not_a_full_path_is_refused(home: Path, value: str) -> None:
    paths = MlxctlPaths(home / "config", home / "state", Path(value), home / "logs")

    with pytest.raises(ApplicationError) as raised:
        OwnedFiles(paths)

    assert raised.value.code == "relative_path"


def order(files: OwnedFiles) -> Sequence[str]:
    return [item.path.name for item in files.listing().items]


def test_configuration_goes_first_and_the_database_last(paths: MlxctlPaths) -> None:
    fill(paths)

    deleted = order(owned(paths))

    assert deleted[0] == "config.toml"
    assert deleted[-1] == "state.sqlite3"
    assert deleted.index("optiq-1") < deleted.index("supervisor.log")
    assert deleted.index("coding.log") < deleted.index("gateway.token")


def swap_after_judging(
    monkeypatch: pytest.MonkeyPatch, target: Path, swap: Callable[[], None]
) -> None:
    """Change the folders right after mlxctl decided to delete the target."""

    judge = OwnedFiles._judge

    def judge_then_swap(files: OwnedFiles, folder: Any, path: Path) -> object:
        found = judge(files, folder, path)
        if path == target:
            swap()
        return found

    monkeypatch.setattr(OwnedFiles, "_judge", judge_then_swap)


@pytest.mark.parametrize("name", ["logs/supervisor.log", "data/runtimes/optiq-1"])
def test_a_swapped_folder_does_not_lead_the_deletion_elsewhere(
    paths: MlxctlPaths, home: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    fill(paths)
    target = home / name
    files = owned(paths)
    (item,) = [item for item in files.listing().items if item.path == target]
    elsewhere = home / "elsewhere"
    mine = elsewhere / target.name
    if target.is_dir():
        mine.mkdir(parents=True)
        (mine / "mine.txt").write_text("mine")
    else:
        elsewhere.mkdir()
        mine.write_text("mine")

    def swap() -> None:
        target.parent.rename(home / "moved")
        target.parent.symlink_to(elsewhere)

    swap_after_judging(monkeypatch, target, swap)
    files.delete(item)

    assert mine.exists()
    assert not mine.is_dir() or (mine / "mine.txt").exists()


@pytest.mark.parametrize(
    "name",
    [
        "logs/supervisor.log",
        "data/runtimes/optiq-1",
        f"data/runtimes/.optiq-1.staging-{TOKEN}",
    ],
)
def test_an_entry_swapped_after_judging_stays(
    paths: MlxctlPaths, home: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    fill(paths)
    target = home / name
    files = owned(paths)
    (item,) = [item for item in files.listing().items if item.path == target]
    mine = home / "mine"
    if target.is_dir():
        mine.mkdir()
        (mine / "mine.txt").write_text("mine")
    else:
        mine.write_text("mine")

    def swap() -> None:
        target.rename(home / "moved")
        mine.rename(target)

    swap_after_judging(monkeypatch, target, swap)

    assert files.delete(item) is False
    assert target.exists()
    assert not target.is_dir() or (target / "mine.txt").exists()


def swap_before_renaming(
    monkeypatch: pytest.MonkeyPatch, target: Path, swap: Callable[[], None]
) -> None:
    """Change an entry after its last check under its own name."""

    rename = os.rename
    swapped = False

    def swap_then_rename(source: Any, goal: Any, **options: Any) -> None:
        nonlocal swapped
        if source == target.name and not swapped:
            swapped = True
            swap()
        rename(source, goal, **options)

    monkeypatch.setattr(os, "rename", swap_then_rename)


SWAPPED = [
    "config/config.toml",
    "state/state.sqlite3",
    "state/gateway.token",
    "data/runtimes/optiq-1",
]


def prepare_swap(home: Path, target: Path) -> Callable[[], None]:
    mine = home / "mine"
    if target.is_dir():
        mine.mkdir()
        (mine / "mine.txt").write_text("mine")
    else:
        mine.write_text("mine")

    def swap() -> None:
        target.rename(home / "moved")
        mine.rename(target)

    return swap


@pytest.mark.parametrize("name", SWAPPED)
def test_an_entry_swapped_after_the_last_check_is_put_back(
    paths: MlxctlPaths, home: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    fill(paths)
    target = home / name
    files = owned(paths)
    (item,) = [item for item in files.listing().items if item.path == target]
    before = set(os.listdir(target.parent))
    swap_before_renaming(monkeypatch, target, prepare_swap(home, target))

    assert files.delete(item) is False

    mine = target / "mine.txt" if target.is_dir() else target
    assert mine.read_text() == "mine"
    assert set(os.listdir(target.parent)) == before


@pytest.mark.parametrize("name", SWAPPED)
def test_an_entry_that_cannot_be_put_back_is_named_and_stays(
    paths: MlxctlPaths, home: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    fill(paths)
    target = home / name
    files = owned(paths)
    (item,) = [item for item in files.listing().items if item.path == target]
    before = set(os.listdir(target.parent))
    swap = prepare_swap(home, target)
    entry = checked_deletion.entry_identity

    def occupy(folder: int, entry_name: str) -> tuple[int, int] | None:
        if entry_name.endswith(target.name) or not entry_name.startswith("."):
            return entry(folder, entry_name)
        # A third program takes the name while mlxctl checks what it moved.
        if target.suffix:
            target.write_text("third")
        else:
            target.mkdir()
        return entry(folder, entry_name)

    with monkeypatch.context() as patch:
        swap_before_renaming(patch, target, swap)
        patch.setattr(checked_deletion, "entry_identity", occupy)
        with pytest.raises(ApplicationError) as raised:
            files.delete(item)

    (left,) = set(os.listdir(target.parent)) - before
    held = target.parent / left
    assert raised.value.code == "unsafe_path"
    assert str(held) in str(raised.value)
    assert str(target) in str(raised.value)
    assert target.is_dir() or target.read_text() == "third"

    remove(owned(paths))

    mine = held / "mine.txt" if held.is_dir() else held
    assert mine.read_text() == "mine"
    rows = [row for row in owned(paths).listing().stays if left in row.names]
    assert [target.name in row.reason for row in rows] == [True]


@pytest.mark.parametrize("name", [*SWAPPED, "logs/supervisor.log"])
def test_what_a_crash_left_under_a_temporary_name_stays_and_is_explained(
    paths: MlxctlPaths, home: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    fill(paths)
    target = home / name
    files = owned(paths)
    (item,) = [item for item in files.listing().items if item.path == target]
    before = set(os.listdir(target.parent))
    rename = os.rename

    def crash(*arguments: Any, **options: Any) -> None:
        rename(*arguments, **options)
        raise KeyboardInterrupt

    with monkeypatch.context() as patch:
        patch.setattr(os, "rename", crash)
        with pytest.raises(KeyboardInterrupt):
            files.delete(item)
    (left,) = set(os.listdir(target.parent)) - before

    remove(files := owned(paths))

    assert (target.parent / left).exists()
    reason, shown = stays(files)[str(target.parent)]
    assert shown == (left,)
    assert f"named {target.name} before" in reason


@pytest.mark.parametrize("name", [n for n in SWAPPED if "runtimes" not in n])
@pytest.mark.parametrize("restored", ["nothing", "mtime"])
def test_a_file_rewritten_in_place_after_the_check_stays(
    paths: MlxctlPaths,
    home: Path,
    monkeypatch: pytest.MonkeyPatch,
    name: str,
    restored: str,
) -> None:
    fill(paths)
    target = home / name
    files = owned(paths)
    (item,) = [item for item in files.listing().items if item.path == target]
    size = target.stat().st_size

    def rewrite() -> None:
        status = target.stat()
        with target.open("r+b") as stream:
            stream.write(b"#" * size)
        if restored == "mtime":
            os.utime(target, ns=(status.st_atime_ns, status.st_mtime_ns))

    if restored == "mtime":
        swap_after_judging(monkeypatch, target, rewrite)
    else:
        swap_before_renaming(monkeypatch, target, rewrite)

    assert files.delete(item) is False
    assert target.read_bytes() == b"#" * size


@pytest.mark.parametrize("name", [n for n in SWAPPED if "runtimes" not in n])
def test_a_file_is_not_put_back_without_hard_links(
    paths: MlxctlPaths, home: Path, monkeypatch: pytest.MonkeyPatch, name: str
) -> None:
    fill(paths)
    target = home / name
    files = owned(paths)
    (item,) = [item for item in files.listing().items if item.path == target]
    before = set(os.listdir(target.parent))

    def unsupported(*_arguments: Any, **_options: Any) -> None:
        raise OSError(95, "Operation not supported")

    monkeypatch.setattr(os, "link", unsupported)
    swap_before_renaming(monkeypatch, target, prepare_swap(home, target))

    with pytest.raises(ApplicationError) as raised:
        files.delete(item)

    (left,) = set(os.listdir(target.parent)) - before
    assert not target.exists()
    assert (target.parent / left).read_text() == "mine"
    assert raised.value.code == "unsafe_path"
    assert str(target) in raised.value.message
    assert str(target.parent / left) in raised.value.message


def test_a_file_that_cannot_be_deleted_keeps_its_name(
    paths: MlxctlPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    fill(paths)
    files = owned(paths)
    (item,) = [i for i in files.listing().items if i.path == paths.state_db]
    unlink = os.unlink
    failures = [OSError(16, "Resource busy")]

    def fail_once(name: Any, **options: Any) -> None:
        if failures:
            raise failures.pop()
        unlink(name, **options)

    before = set(os.listdir(paths.state_dir))
    monkeypatch.setattr(os, "unlink", fail_once)

    with pytest.raises(ApplicationError, match="Resource busy") as raised:
        files.delete(item)

    assert str(paths.state_db) in str(raised.value)
    assert set(os.listdir(paths.state_dir)) == before


def ignore_case(monkeypatch: pytest.MonkeyPatch) -> None:
    """Let the calls that look paths up ignore letter case, as macOS does."""

    listdir = os.listdir

    def find(path: Any) -> Any:
        if not isinstance(path, str | Path):
            return path
        found = "/"
        for part in Path(path).parts[1:]:
            try:
                entries = listdir(found)
            except OSError:
                entries = []
            same = [name for name in entries if name.casefold() == part.casefold()]
            found = os.path.join(found, part if part in same else (*same, part)[0])
        return found

    for name in ("stat", "lstat", "listdir", "open"):
        original = getattr(os, name)

        def call(path: Any, *arguments: Any, original=original, **options: Any) -> Any:
            return original(
                path if options.get("dir_fd") else find(path), *arguments, **options
            )

        monkeypatch.setattr(os, name, call)


@pytest.fixture
def no_case(home: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    (home / "probe").touch()
    if not (home / "PROBE").exists():
        ignore_case(monkeypatch)
        assert (home / "PROBE").exists()
    (home / "probe").unlink()


@pytest.mark.usefixtures("no_case")
def test_a_protected_path_in_other_letter_case_stays(
    paths: MlxctlPaths, home: Path
) -> None:
    fill(paths)
    cache = paths.runtime_dir / "optiq-1/hub"
    cache.mkdir()

    remove(owned(paths, protected=[home / "DATA/Runtimes/OPTIQ-1/Hub"]))

    assert cache.exists()


def test_a_protected_path_that_does_not_exist_yet_ignores_case(
    paths: MlxctlPaths,
) -> None:
    fill(paths)
    root = paths.runtime_dir / "optiq-1"
    protection = Protection([root / "Hub/Caf\N{LATIN SMALL LETTER E WITH ACUTE}"])

    assert protection.refusal(root) is not None
    assert protection.refusal(root / "hub") is not None
    assert protection.refusal(root / "hub/cafe\N{COMBINING ACUTE ACCENT}/x") is not None
    assert protection.refusal(root / "hub/other") is None


@pytest.mark.usefixtures("no_case")
def test_an_own_folder_in_other_letter_case_keeps_its_installation(home: Path) -> None:
    paths = MlxctlPaths(
        home / "config", home / "state", home / "data", home / "DATA/RUNTIMES/B/logs"
    )
    install(MlxctlPaths(home, home, home / "data", home), "b")
    (home / "data/runtimes/b/logs").mkdir()
    for folder in ("config", "state"):
        (home / folder).mkdir()
    mine = home / "data/runtimes/b/logs/mine.txt"
    mine.write_text("mine")

    remove(owned(paths))

    assert mine.exists()
    assert (home / "data/runtimes/b/bin/python").exists()


@pytest.mark.usefixtures("no_case")
def test_one_folder_in_two_letter_cases_is_listed_once(home: Path) -> None:
    (home / "one").mkdir()
    paths = MlxctlPaths(home / "one", home / "ONE", home / "One", home / "one")
    (home / "one/gateway.token").write_text("a" * 43 + "\n")
    (home / "one/gateway.token").chmod(0o600)
    (home / "one/supervisor.log").write_text("x")

    listing = owned(paths).listing()

    assert listing.stays == ()
    assert len(listing.folders) == 1
    assert len(listing.items) == 2


@pytest.mark.parametrize(
    "inside", ["optiq-1", "optiq-1/bin", f".optiq-1.staging-{TOKEN}/bin", "."]
)
def test_the_configuration_stays_while_it_protects_an_adopted_folder(
    paths: MlxctlPaths, inside: str
) -> None:
    fill(paths)
    adopted = paths.runtime_dir / inside
    before = sorted(adopted.rglob("*"))
    files = owned(paths, adopted=[adopted])
    (row,) = [
        row for row in files.listing().stays if row.folder == str(paths.config_dir)
    ]
    assert row.names == ("config.toml",)
    assert f"that {adopted} is adopted" in row.reason
    assert str(paths.config_file) not in files.listing().lasting()

    remove(files)
    remove(owned(paths, adopted=[adopted]))

    assert sorted(adopted.rglob("*")) == before
    assert [path.name for path in paths.config_dir.iterdir()] == ["config.toml"]


@pytest.mark.parametrize(
    "place", ["other", "data/models/mine", "earlier/runtimes/mine", "a", "absent/b"]
)
def test_any_adopted_folder_keeps_the_configuration(
    paths: MlxctlPaths, home: Path, place: str
) -> None:
    fill(paths)
    # Folders that mlxctl used with other settings, and may use again.
    others = [replace(paths, data_dir=home / name) for name in ("earlier", "a/b/c")]
    for other in others:
        install(other)
        unfinished(other)
        (other.runtime_dir / "mine").mkdir()
    adopted = home / place
    if not place.startswith("absent"):
        adopted.mkdir(parents=True, exist_ok=True)
    before = sorted(adopted.rglob("*"))

    remove(files := owned(paths, adopted=[adopted, home / "second"]))

    reason, shown = stays(files)[str(paths.config_dir)]
    assert shown == ("config.toml",)
    assert f"that {adopted} (and 1 more) is adopted" in reason
    commands = ("mlxctl service remove", "mlxctl model uninstall", "mlxctl remove")
    assert sorted(map(reason.index, commands)) == [*map(reason.index, commands)]
    assert "mlxctl runtime remove" in reason
    for other in others:
        remove(owned(other, adopted=[adopted]))
    assert sorted(adopted.rglob("*")) == before


@pytest.mark.parametrize(
    "content",
    ["a = 1\na = 2\n", "[a]\nb = 1\n[a.b]\nc = 1\n", "a = " + "[" * 9999, "\x00"],
    ids=["duplicate key", "key is a value", "deeply nested", "not TOML"],
)
def test_a_configuration_that_cannot_be_parsed_stays(
    paths: MlxctlPaths, content: str
) -> None:
    fill(paths)
    paths.config_file.write_text(content)

    remove(files := owned(paths))

    assert paths.config_file.read_text() == content
    assert len(stays(files)[str(paths.config_dir)][0].splitlines()) == 1


def test_any_error_of_the_toml_parser_keeps_the_configuration(
    paths: MlxctlPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    fill(paths)

    for error in (TOMLKitError("odd"), KeyAlreadyPresent("port"), RecursionError()):

        def fail(_text: str, error: Exception = error) -> None:
            raise error

        monkeypatch.setattr(owned_files.tomlkit, "parse", fail)
        assert "config.toml" not in names(owned(paths))


def test_a_lock_file_with_content_stays(paths: MlxctlPaths) -> None:
    fill(paths)
    lock = paths.config_dir / "config.toml.lock"
    assert lock.read_bytes() == b""
    lock.write_text("version = 1\n")

    remove(files := owned(paths))

    assert lock.read_text() == "version = 1\n"
    assert stays(files)[str(paths.config_dir)] == (
        "mlxctl's lock file is empty, and this one is not.",
        ("config.toml.lock",),
    )


def test_a_database_in_use_is_not_called_another_programs(
    paths: MlxctlPaths, monkeypatch: pytest.MonkeyPatch
) -> None:
    fill(paths)
    monkeypatch.setattr(state_store, "_BUSY_SECONDS", 0)
    with closing(sqlite3.connect(paths.state_db, isolation_level=None)) as connection:
        connection.execute("PRAGMA journal_mode = DELETE")
        connection.execute("BEGIN EXCLUSIVE")
        reason, shown = stays(owned(paths))[str(paths.state_dir)]

    assert shown == ("state.sqlite3",)
    assert "in use" in reason
    assert "state.sqlite3" in names(owned(paths))


def test_a_database_without_permission_is_not_called_another_programs(
    paths: MlxctlPaths,
) -> None:
    fill(paths)
    paths.state_db.chmod(0)

    reason, _shown = stays(owned(paths))[str(paths.state_dir)]

    assert "permissions" in reason


def test_an_archived_configuration_with_other_content_stays(
    paths: MlxctlPaths,
) -> None:
    fill(paths)
    history = paths.config_dir / ".config.toml.history"
    archived = sorted(history.iterdir())
    assert len(archived) == 2
    archived[0].write_text("mine")

    remove(files := owned(paths))

    assert [path.read_text() for path in history.iterdir()] == ["mine"]
    reason, shown = stays(files)[str(history)]
    assert shown == (archived[0].name,)
    assert "SHA-256" in reason


@pytest.mark.parametrize("mode", [0o644, 0o400, 0o700])
def test_a_token_with_another_mode_stays(paths: MlxctlPaths, mode: int) -> None:
    fill(paths)
    paths.gateway_credential.chmod(mode)

    remove(files := owned(paths))

    assert paths.gateway_credential.exists()
    assert "mode 0600" in stays(files)[str(paths.state_dir)][0]


@pytest.mark.parametrize("name", ["optiq-1", f".optiq-1.staging-{TOKEN}"])
@pytest.mark.parametrize("inside", ["", "bin", "bin/deep/volume", "file"])
def test_an_installation_with_a_mount_point_stays_whole(
    paths: MlxctlPaths, monkeypatch: pytest.MonkeyPatch, name: str, inside: str
) -> None:
    fill(paths)
    root = paths.runtime_dir / name
    mount = root / inside
    if inside == "file":
        mount.touch()
    else:
        mount.mkdir(parents=True, exist_ok=True)
    before = sorted(root.rglob("*"))
    device = owned_files._device
    monkeypatch.setattr(
        owned_files, "_device", lambda path: device(path) + (Path(path) == mount)
    )

    remove(files := owned(paths))

    assert sorted(root.rglob("*")) == before
    reason, shown = stays(files)[str(paths.runtime_dir)]
    assert shown == (name,)
    assert f"{mount} is on another volume" in reason


@pytest.mark.parametrize("name", ["optiq-1", f".optiq-1.staging-{TOKEN}"])
@pytest.mark.parametrize("mode", [0o400, 0])
def test_an_installation_with_an_unreadable_folder_stays_whole(
    paths: MlxctlPaths, name: str, mode: int
) -> None:
    fill(paths)
    root = paths.runtime_dir / name
    closed = root / "closed"
    closed.mkdir()
    (closed / "file").touch()
    before = sorted(root.rglob("*"))
    closed.chmod(mode)
    try:
        remove(files := owned(paths))
        reason, shown = stays(files)[str(paths.runtime_dir)]
    finally:
        closed.chmod(0o700)

    assert shown == (name,)
    assert str(closed) in reason
    assert sorted(root.rglob("*")) == before


@pytest.mark.parametrize("name", ["optiq-1", f".optiq-1.staging-{TOKEN}"])
@pytest.mark.parametrize("mounted", [False, True])
def test_a_file_that_vanishes_during_the_mount_check_changes_nothing_else(
    paths: MlxctlPaths, monkeypatch: pytest.MonkeyPatch, name: str, mounted: bool
) -> None:
    fill(paths)
    root = paths.runtime_dir / name
    (root / "a-file").touch()
    (root / "z-volume").mkdir()
    device = owned_files._device

    def vanish(path: str | Path) -> int:
        if Path(path).name == "a-file":
            Path(path).unlink(missing_ok=True)
        return device(path) + (mounted and Path(path).name == "z-volume")

    monkeypatch.setattr(owned_files, "_device", vanish)

    assert (name in names(owned(paths))) is not mounted
    assert (str(paths.runtime_dir) in stays(owned(paths))) is mounted
