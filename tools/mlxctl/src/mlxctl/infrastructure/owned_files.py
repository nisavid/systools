"""Tell what mlxctl made in its folders from everything else there.

Any of the four folders can be shared with other programs, be the same as another
one, or hold another one. So product removal deletes only names that mlxctl
writes, and only where the content does not say otherwise. Every other entry
stays, and a folder goes only once it is empty.
"""

from __future__ import annotations

import errno
import os
import re
import shutil
import stat
import unicodedata
from collections.abc import Callable, Collection, Generator, Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from uuid import uuid4

import tomlkit
from tomlkit.exceptions import TOMLKitError

from mlxctl.application.config_schema import validate_config
from mlxctl.application.dispatch import ApplicationError
from mlxctl.application.setup import OwnedPath, RemovedFolder, StayingItems
from mlxctl.infrastructure.client_integrations import (
    has_client_records,
    record_name,
)
from mlxctl.infrastructure.host_integration import private_socket_ready
from mlxctl.infrastructure.paths_v1 import MlxctlPaths
from mlxctl.infrastructure.runtime_supply import SAFE_COMPONENT
from mlxctl.infrastructure.state_store import owns_database
from mlxctl.infrastructure.supply_ports import validate_managed_installation
from mlxctl.infrastructure.system_adapters import RETAINED_LOG_FILES

UNRECOGNIZED = "mlxctl does not recognize it."
NO_MARKER = (
    "mlxctl cannot tell that it made this folder: its ownership marker is missing or "
    "does not match. An install that was cut off can leave one."
)
MODE_NOTE = (
    "mlxctl set this folder to mode 0700 (only you can open it). It did not record "
    "the earlier mode."
)
_LATE = (
    "It was not in the plan that you confirmed. Run `mlxctl remove` again to delete it."
)
_LATE_LOG = (
    "It was not in the plan that you confirmed, and a later removal may not recognize "
    "this log. Delete it yourself if you do not need it."
)
_SHOWN_NAMES = 5


class Area(StrEnum):
    """What mlxctl uses a folder for. One folder can serve several areas."""

    CONFIG = "config"
    HISTORY = "history"
    STATE = "state"
    CLIENTS = "clients"
    DATA = "data"
    RUNTIMES = "runtimes"
    LOG = "log"


class Step(StrEnum):
    """When an item goes. Members are in order.

    Configuration goes first, so that setup after an interruption does not find a
    registered runtime without files. The database goes last, because its Service
    Runs name the logs.
    """

    CONFIG = "config"
    CONFIG_RECORDS = "config records"
    RUNTIMES = "runtimes"
    LOGS = "logs"
    STATE = "state"
    DATABASE_SIDE_FILES = "database side files"
    DATABASE = "database"


_STEPS = tuple(Step)
Check = Callable[[Path], str | None]


@dataclass(frozen=True, slots=True)
class _Written:
    """When a file was last written, and its size."""

    size: int
    modified: int
    # Nobody can set this one back, but a rename changes it too.
    changed: int

    @classmethod
    def of(cls, status: os.stat_result) -> _Written:
        return cls(status.st_size, status.st_mtime_ns, status.st_ctime_ns)


@dataclass(frozen=True, slots=True)
class OwnedItem:
    """One entry that removal deletes, and the lasting item that the plan names.

    Files that come and go, such as SQLite's side files, have no lasting item, so
    they can change between the preview and the confirmation.
    """

    path: Path
    step: Step
    lasting: Path | None
    # The device and inode that were judged.
    identity: tuple[int, int] = field(default=(0, 0), compare=False)
    # Where the content was judged too: what shows that it was written since.
    written: _Written | None = field(default=None, compare=False)


@dataclass(frozen=True, slots=True)
class _Rule:
    """A name that mlxctl writes in one area, and what shows that an entry is not."""

    area: Area
    name: re.Pattern[str]
    step: Step
    lasting: bool = False
    kind: Callable[[int], bool] = stat.S_ISREG
    check: Check | None = None
    # The lasting item, where it has another name than the entry.
    stands_for: str | None = None


@dataclass(slots=True)
class _Folder:
    path: Path
    areas: set[Area] = field(default_factory=set)


@dataclass(frozen=True, slots=True)
class Listing:
    """What goes and what stays, as the folders are now."""

    items: tuple[OwnedItem, ...]
    folders: tuple[Path, ...]  # the innermost first
    stays: tuple[StayingItems, ...]

    def lasting(self) -> tuple[str, ...]:
        """Name what the user reviews: lasting items, then folders."""

        items = {str(item.lasting): None for item in self.items if item.lasting}
        return (*items, *(str(folder) for folder in self.folders))

    def removes(self, size: Callable[[Path], int]) -> tuple[RemovedFolder, ...]:
        return tuple(
            RemovedFolder(
                str(folder),
                tuple(
                    OwnedPath(str(item.path), size(item.path))
                    for item in self.items
                    if item.path.parent == folder
                ),
            )
            for folder in reversed(self.folders)
        )


def config_error(path: Path) -> str | None:
    """Say in one line what is wrong with a configuration, without changing it."""

    try:
        validate_config(tomlkit.parse(path.read_text(encoding="utf-8")))
    except RecursionError:
        return "it is nested too deeply"
    except (OSError, ValueError, TypeError, KeyError, TOMLKitError) as error:
        line = (str(error).splitlines() or [""])[0]
        shown = "".join(c if c.isprintable() else ascii(c)[1:-1] for c in line)
        return shown[:200] or type(error).__name__
    return None


def _config_problem(path: Path) -> str | None:
    if error := config_error(path):
        return f"It is not a valid mlxctl configuration: {error}"
    return None


def _lock_problem(path: Path) -> str | None:
    if path.lstat().st_size:
        return "mlxctl's lock file is empty, and this one is not."
    return None


def _database_problem(path: Path) -> str | None:
    try:
        if not stat.S_ISREG(path.lstat().st_mode):
            return "Its database is not a regular file."
        own = owns_database(path)
    except FileNotFoundError:
        return "Its database is missing."
    except ApplicationError as error:
        if error.code != "database_busy":
            return (
                "mlxctl cannot open the database for writing. Check the permissions of "
                "the database and its folder."
            )
        return (
            "mlxctl cannot check it while the database is in use. Run `mlxctl remove` "
            "again in a moment."
        )
    except Exception:  # noqa: BLE001 - whatever it is, it is not known to be ours
        return "mlxctl cannot read it as its database."
    return None if own else "The database has tables that mlxctl did not make."


def _token_problem(path: Path) -> str | None:
    try:
        descriptor = os.open(path, os.O_RDONLY | os.O_NOFOLLOW | os.O_NONBLOCK)
        with os.fdopen(descriptor, "rb") as stream:
            content = stream.read(64)
    except OSError:
        return "mlxctl cannot read it."
    if re.fullmatch(rb"[A-Za-z0-9_-]{43}\n", content) is None:
        return "It does not have the format of a token that mlxctl writes."
    return None


def _installation_problem(path: Path) -> str | None:
    try:
        validate_managed_installation(path.name, path, _actual(path.parent))
    except (OSError, ValueError):
        return NO_MARKER
    return None


_TEMPORARY = r"[a-z0-9_]{8}\.tmp"  # from tempfile.mkstemp
_CLIENT_FILE = (
    r"(?:codex\.(?:ownership\.json|config\.backup)"
    r"|codex-model-catalog\.(?:json|backup)"
    r"|hindsight-[A-Za-z0-9][A-Za-z0-9._-]{0,63}\.(?:ownership\.json|config\.backup))"
)
_INSTALLATION = SAFE_COMPONENT.pattern.removesuffix(r"\Z")
_UNFINISHED = re.compile(rf"\.{_INSTALLATION}\.staging-[0-9a-f]{{32}}")
_CLIENT_FILE_NAME = re.compile(_CLIENT_FILE)
# What removal calls an entry while it checks it. No rule may match this name, so
# that an entry that a crash leaves under it stays.
_HELD = re.compile(r"\.(.+)\.mlxctl-removing-[0-9a-f]{32}", re.DOTALL)


def _rule(area: Area, name: str, step: Step, **options) -> _Rule:
    return _Rule(area, re.compile(name), step, **options)


_RULES = (
    _rule(
        Area.CONFIG,
        r"config\.toml",
        Step.CONFIG,
        lasting=True,
        check=_config_problem,
    ),
    _rule(
        Area.CONFIG,
        r"config\.toml\.lock",
        Step.CONFIG_RECORDS,
        check=_lock_problem,
    ),
    _rule(
        Area.CONFIG,
        r"\.config\.toml\.journal\.jsonl",
        Step.CONFIG_RECORDS,
        lasting=True,
    ),
    _rule(Area.CONFIG, rf"\.config\.toml\.{_TEMPORARY}", Step.CONFIG_RECORDS),
    _rule(Area.HISTORY, r"[0-9a-f]{64}\.toml", Step.CONFIG_RECORDS),
    _rule(Area.HISTORY, rf"\.[0-9a-f]{{64}}\.toml\.{_TEMPORARY}", Step.CONFIG_RECORDS),
    _rule(
        Area.RUNTIMES,
        _INSTALLATION,
        Step.RUNTIMES,
        lasting=True,
        kind=stat.S_ISDIR,
        check=_installation_problem,
    ),
    _rule(
        Area.RUNTIMES,
        _UNFINISHED.pattern,
        Step.RUNTIMES,
        lasting=True,
        kind=stat.S_ISDIR,
    ),
    _rule(Area.LOG, r"supervisor\.log", Step.LOGS, lasting=True),
    _rule(Area.STATE, r"mlxd\.sock", Step.STATE, kind=stat.S_ISSOCK),
    _rule(
        Area.STATE, r"gateway\.token", Step.STATE, lasting=True, check=_token_problem
    ),
    _rule(Area.STATE, r"\.gateway\.token\.[0-9a-f]{16}\.tmp", Step.STATE),
    _rule(Area.CLIENTS, rf"\.{_CLIENT_FILE}\.{_TEMPORARY}", Step.STATE),
    _rule(
        Area.STATE,
        r"state\.sqlite3-(?:wal|shm|journal)",
        Step.DATABASE_SIDE_FILES,
        check=lambda path: _database_problem(path.with_name("state.sqlite3")),
    ),
    _rule(
        Area.STATE,
        r"state\.sqlite3",
        Step.DATABASE,
        lasting=True,
        check=_database_problem,
    ),
)

# The folders that mlxctl makes inside its four folders.
_INNER = (
    (Area.CONFIG, ".config.toml.history", Area.HISTORY),
    (Area.STATE, "clients", Area.CLIENTS),
    (Area.DATA, "runtimes", Area.RUNTIMES),
)


def _service_rules(service: str) -> Iterator[_Rule]:
    log = f"{service}.log"
    yield _rule(Area.LOG, re.escape(log), Step.LOGS, lasting=True)
    # A log can rotate between the preview and the confirmation, so a rotated file
    # stands for its service's log.
    yield _rule(
        Area.LOG,
        rf"{re.escape(log)}\.[1-{RETAINED_LOG_FILES}]",
        Step.LOGS,
        lasting=True,
        stands_for=log,
    )


def _actual(path: Path) -> Path:
    """Resolve links. Unlike `Path.resolve`, this never fails on a link loop."""

    return Path(os.path.realpath(path))


def _identity(path: Path) -> tuple[object, ...]:
    """Identify a path by the file itself, or else by where it would be.

    macOS usually ignores letter case, and the normalization of accents, so the text
    of two paths does not say whether they are the same.
    """

    missing: list[str] = []
    path = Path(os.path.abspath(path))
    while True:
        try:
            status = path.stat()
        except OSError:
            if path == path.parent:
                return tuple(missing)
            missing.append(unicodedata.normalize("NFD", path.name).casefold())
            path = path.parent
        else:
            return status.st_dev, status.st_ino, *reversed(missing)


def _holders(path: Path) -> Iterator[Path]:
    """Yield a path and every folder that it is in, as written and without links."""

    for end in (Path(os.path.abspath(path)), _actual(path)):
        yield end
        yield from end.parents


def _holds(target: Path, path: Path) -> bool:
    identity = _identity(target)
    return any(_identity(holder) == identity for holder in _holders(path))


class Protection:
    """Refuse to delete a protected path, anything in it, or anything around it."""

    def __init__(self, paths: Iterable[Path]) -> None:
        self._protected: dict[object, Path] = {}
        self._around: dict[object, Path] = {}
        for path in paths:
            for end in (path, _actual(path)):
                self._protected[_identity(end)] = path
            for holder in _holders(path):
                self._around[_identity(holder)] = path

    def refusal(self, target: Path) -> str | None:
        """Say why a path must stay, or nothing if it is not protected."""

        if path := self._holder(target):
            return f"It is in {path}, which mlxctl does not delete."
        if path := self._held(target):
            return f"It holds {path}, which mlxctl does not delete."
        return None

    def match(self, target: Path) -> Path | None:
        """Return a protected path that the target is in, or that it holds."""

        return self._holder(target) or self._held(target)

    def _holder(self, target: Path) -> Path | None:
        identities = (_identity(holder) for holder in _holders(target))
        return next(filter(None, map(self._protected.get, identities)), None)

    def _held(self, target: Path) -> Path | None:
        identities = (_identity(end) for end in (target, _actual(target)))
        return next(filter(None, map(self._around.get, identities)), None)


@contextmanager
def _opened(
    folder: Path, *, follow: bool = False, within: int | None = None
) -> Generator[int, None, None]:
    """Hold on to a folder, so that a path that changes cannot lead elsewhere."""

    flags = os.O_RDONLY | os.O_DIRECTORY | os.O_CLOEXEC
    descriptor = os.open(
        folder, flags if follow else flags | os.O_NOFOLLOW, dir_fd=within
    )
    try:
        yield descriptor
    finally:
        os.close(descriptor)


def _entry(folder: int, name: str) -> tuple[int, int] | None:
    """Identify an entry of an open folder, without following a link."""

    try:
        status = os.stat(name, dir_fd=folder, follow_symlinks=False)
    except FileNotFoundError:
        return None
    return status.st_dev, status.st_ino


def _written(folder: int, name: str) -> _Written | None:
    try:
        return _Written.of(os.stat(name, dir_fd=folder, follow_symlinks=False))
    except FileNotFoundError:
        return None


def _checked(
    rule: _Rule, path: Path, status: os.stat_result
) -> tuple[str | None, _Written | None]:
    """Check an entry, and say which state of its content the answer is about.

    Reading a database can make SQLite write to it, so a file that changed meanwhile
    is checked again.
    """

    assert rule.check is not None
    # Folders are not read as a whole, and SQLite's side files come and go.
    if rule.kind is not stat.S_ISREG or rule.step is Step.DATABASE_SIDE_FILES:
        return rule.check(path), None
    for _attempt in range(3):
        before = _Written.of(status)
        problem = rule.check(path)
        status = path.lstat()
        if problem is not None or _Written.of(status) == before:
            return problem, before
    return "It changed while mlxctl checked it. Run `mlxctl remove` again.", None


class OwnedFiles:
    """List and delete what mlxctl made in its four folders.

    `services` names the services whose logs mlxctl wrote. `protected` holds paths
    that stay even inside something that mlxctl made. So do the `adopted` paths,
    which only the configuration names. `removing` names client
    records that an earlier step still has to work through. `stopped` says that mlxd
    is known to be gone.
    """

    def __init__(
        self,
        paths: MlxctlPaths,
        *,
        services: Collection[str] = (),
        protected: Iterable[Path] = (),
        adopted: Collection[Path] = (),
        removing: Collection[str] = (),
        stopped: bool = False,
    ) -> None:
        paths.require_removable()
        self._paths = paths
        self._removing = removing
        self._stopped = stopped
        self._rules = (
            *_RULES,
            *(rule for name in sorted(services) for rule in _service_rules(name)),
        )
        clients = paths.state_dir / "clients"
        self._has_records = has_client_records(clients, removing=removing)
        self._protection = Protection(
            (*protected, *adopted, *((clients,) if self._has_records else ()))
        )
        self._adopted = tuple(adopted)

    def listing(self) -> Listing:
        folders = self._folders()
        stays: list[StayingItems] = []
        staying: set[object] = set()
        items: list[OwnedItem] = []
        innermost_first = sorted(
            folders.items(),
            key=lambda entry: len(_actual(entry[1].path).parts),
            reverse=True,
        )
        for identity, folder in innermost_first:
            reasons: dict[str, list[str]] = {}
            for name in sorted(os.listdir(folder.path)):
                path = folder.path / name
                found = self._judge(folder, path)
                if isinstance(found, OwnedItem):
                    items.append(found)
                    continue
                if not path.is_symlink() and (inner := _identity(path)) in folders:
                    if inner not in staying:
                        continue
                    found = "Something in it stays."
                if found is not None:
                    reasons.setdefault(found, []).append(name)
            if not reasons and (refusal := self._protection.refusal(folder.path)):
                reasons[refusal] = []
            if reasons:
                staying.add(identity)
                # mlxctl does not set the mode of `clients/` if it was there before.
                note = MODE_NOTE if folder.areas != {Area.CLIENTS} else None
                stays.extend(_rows(folder.path, reasons, note))
        return Listing(
            tuple(sorted(items, key=lambda item: _STEPS.index(item.step))),
            tuple(folder.path for _identity, folder in innermost_first),
            tuple(stays),
        )

    def writes(self, area: Area, name: str) -> bool:
        """Say whether mlxctl writes this name in a folder of this area."""

        return (
            _HELD.fullmatch(name) is not None
            or any(
                rule.area is area and rule.name.fullmatch(name) for rule in self._rules
            )
            or any(outer is area and name == inner for outer, inner, _area in _INNER)
            or (area is Area.CLIENTS and _CLIENT_FILE_NAME.fullmatch(name) is not None)
        )

    def delete(self, item: OwnedItem) -> bool:
        """Delete one item, or leave it if it is no longer what was listed."""

        if refusal := self._refusal(item.path):
            raise ApplicationError(
                "unsafe_path", f"refusing to delete {item.path}: {refusal}"
            )
        folder = self._folders().get(_identity(item.path.parent))
        if folder is None:
            raise ApplicationError(
                "unsafe_path",
                f"refusing to delete {item.path}: it is not in an mlxctl folder",
            )
        name = item.path.name
        with _opened(item.path.parent) as parent:
            found = self._judge(folder, item.path)
            if not isinstance(found, OwnedItem) or found != item:
                return False
            # The path can lead elsewhere by now. What was judged must be here.
            if _entry(parent, name) != found.identity:
                return False
            if found.written not in {None, _written(parent, name)}:
                return False
            if item.step is Step.RUNTIMES:
                return _delete_installation(parent, item.path, found.identity)
            return _delete_file(parent, item.path, found)

    def delete_folder(self, folder: Path) -> str | None:
        """Delete an empty folder, or say why it stays although it is empty."""

        if self._protection.refusal(folder):
            return None  # the listing says why
        try:
            status = folder.lstat()
            identity = status.st_dev, status.st_ino
            if identity not in self._folders():
                return None
            with _opened(folder.parent, follow=True) as parent:
                if _entry(parent, folder.name) == identity:
                    os.rmdir(folder.name, dir_fd=parent)
        except FileNotFoundError:
            return None
        except OSError as error:
            if error.errno in {errno.ENOTEMPTY, errno.EEXIST}:
                return None
            return f"mlxctl could not delete the empty folder: {error.strerror}."
        return None

    def left(self, failed: Mapping[Path, str]) -> tuple[StayingItems, ...]:
        """Say what stayed after the deletion.

        `failed` says why folders stay that were empty.
        """

        listing = self.listing()
        rows = list(listing.stays)
        for folder in reversed(listing.folders):
            reasons: dict[str, list[str]] = {}
            for item in listing.items:
                if item.path.parent == folder:
                    # Only the configuration and the database name the services.
                    reason = _LATE_LOG if item.step is Step.LOGS else _LATE
                    reasons.setdefault(reason, []).append(item.path.name)
            known = any(row.folder == str(folder) for row in rows)
            if not reasons and folder in failed and not known:
                reasons[failed[folder]] = []
            rows.extend(_rows(folder, reasons, None if known else MODE_NOTE))
        return tuple(rows)

    def _folders(self) -> dict[object, _Folder]:
        """Map the identity of each distinct folder to its path and areas."""

        paths = self._paths
        folders: dict[object, _Folder] = {}

        def add(path: Path, area: Area) -> None:
            try:
                status = path.lstat()
            except (FileNotFoundError, NotADirectoryError):
                return
            # A link, or another user's folder, is an entry that stays.
            if stat.S_ISDIR(status.st_mode) and status.st_uid == os.getuid():
                identity = status.st_dev, status.st_ino
                folders.setdefault(identity, _Folder(path)).areas.add(area)

        roots = (
            (Area.CONFIG, paths.config_dir),
            (Area.STATE, paths.state_dir),
            (Area.DATA, paths.data_dir),
            (Area.LOG, paths.log_dir),
        )
        for area, path in roots:
            add(path, area)
        for area, path in roots:
            for outer, name, inner in _INNER:
                if outer is area:
                    add(path / name, inner)
        return folders

    def _refusal(self, path: Path) -> str | None:
        if refusal := self._protection.refusal(path):
            return refusal
        # An installation goes as a whole, which must not take a folder along that
        # is emptied by name.
        if any(_holds(path, folder.path) for folder in self._folders().values()):
            return "One of mlxctl's own folders is in it."
        return None

    def _judge(self, folder: _Folder, path: Path) -> OwnedItem | str | None:
        """Return an item that goes, why an entry stays, or nothing if it is gone."""

        try:
            status = path.lstat()
        except FileNotFoundError:
            return None
        if held := _HELD.fullmatch(path.name):
            return (
                "A removal was cut off while it checked this, so mlxctl cannot tell "
                f"whose it is. It was named {held[1]} before. Rename it back if it is "
                "yours, or delete it."
            )
        if stat.S_ISLNK(status.st_mode):
            return "It is a link."
        if status.st_uid != os.getuid():
            return "Another user owns it."
        if Area.CLIENTS in folder.areas and _CLIENT_FILE_NAME.fullmatch(path.name):
            if record_name(path.name) in self._removing:
                return None
            if self._has_records:
                return "It belongs to client settings that stay."
            return (
                "No record says what it is for. It can be the only copy of a "
                "client's original settings."
            )
        if rule := self._rule(folder, path, status.st_mode):
            problem = self._refusal(path)
            written = None
            if problem is None and rule.check is not None:
                try:
                    problem, written = _checked(rule, path, status)
                except FileNotFoundError:
                    return None
            if problem is None and rule.step is Step.CONFIG:
                problem = self._config_use()
            if problem is not None:
                return problem
            if (
                rule.kind is stat.S_ISSOCK
                and self._stopped
                and private_socket_ready(path)
            ):
                return "mlxd still answers on it."
            return OwnedItem(
                path,
                rule.step,
                path.with_name(rule.stands_for or path.name) if rule.lasting else None,
                (status.st_dev, status.st_ino),
                written,
            )
        return UNRECOGNIZED

    def _rule(self, folder: _Folder, path: Path, mode: int) -> _Rule | None:
        for rule in self._rules:
            if (
                rule.area in folder.areas
                and rule.name.fullmatch(path.name)
                and rule.kind(mode)
            ):
                return rule
        return None

    def _config_use(self) -> str | None:
        """Say why the configuration must stay, if it names an adopted path.

        Without it, a later removal would not know that the path is adopted. That
        removal can have other folders than this one, so where the path lies now does
        not show that it is safe.
        """

        if not self._adopted:
            return None
        first, *others = self._adopted
        more = f" (and {len(others)} more)" if others else ""
        return (
            f"Only this file says that {first}{more} is adopted. Without it, a later "
            "removal could delete an adopted folder. To let this file go, first move "
            "the adopted folders that you want to keep out of mlxctl's folders. Then "
            "run `mlxctl model uninstall` or `mlxctl runtime remove` for what you "
            "adopted, and `mlxctl remove` again, or delete the file yourself."
        )


def _rows(
    folder: Path, reasons: Mapping[str, list[str]], note: str | None
) -> Iterator[StayingItems]:
    for reason, names in reasons.items():
        yield StayingItems(
            str(folder), len(names), tuple(names[:_SHOWN_NAMES]), reason, note
        )
        note = None


def _hold(
    parent: int,
    path: Path,
    identity: tuple[int, int],
    written: _Written | None = None,
) -> str | None:
    """Give an entry a name that nobody else knows, if it is what was judged.

    Another program can replace an entry between a check and the deletion. It cannot
    do that under the new name, so the check there is final. Anything else gets its
    own name back.
    """

    held = f".{path.name}.mlxctl-removing-{uuid4().hex}"
    try:
        os.rename(path.name, held, src_dir_fd=parent, dst_dir_fd=parent)
    except FileNotFoundError:
        return None
    if _entry(parent, held) == identity:
        now = _written(parent, held)
        if written is None or (
            now is not None
            and (now.size, now.modified) == (written.size, written.modified)
        ):
            return held
    _put_back(parent, path, held)
    return None


def _put_back(parent: int, path: Path, held: str) -> None:
    """Undo `_hold`, without replacing what has the name by now.

    A rename would replace a file. A link never does, so a file on a file system
    without links keeps the new name, and the error says so.
    """

    try:
        status = os.stat(held, dir_fd=parent, follow_symlinks=False)
        if not stat.S_ISDIR(status.st_mode):
            os.link(
                held,
                path.name,
                src_dir_fd=parent,
                dst_dir_fd=parent,
                follow_symlinks=False,
            )
            os.unlink(held, dir_fd=parent)
            return
        if _entry(parent, path.name) is not None:
            raise FileExistsError(errno.EEXIST, "something else has its name now")
        os.rename(held, path.name, src_dir_fd=parent, dst_dir_fd=parent)
    except (OSError, NotImplementedError) as error:
        reason = getattr(error, "strerror", None) or error
        raise ApplicationError(
            "unsafe_path",
            f"mlxctl renamed {path} to check it, did not delete it, and could not "
            f"rename it back: {reason}. It is now "
            f"{path.with_name(held)}. Rename it back if it is yours, or delete it.",
        ) from error


def _delete_file(parent: int, path: Path, judged: OwnedItem) -> bool:
    try:
        held = _hold(parent, path, judged.identity, judged.written)
        if held is None:
            return False
        try:
            os.unlink(held, dir_fd=parent)
        except OSError:
            _put_back(parent, path, held)
            raise
    except OSError as error:
        raise ApplicationError(
            "delete_failed",
            f"mlxctl could not delete {path}: {error.strerror or error}",
        ) from error
    return True


def _delete_installation(parent: int, path: Path, identity: tuple[int, int]) -> bool:
    """Delete a whole installation so that a later run can finish the job.

    It first gets the name of an unfinished install. A folder that lost its marker
    halfway would stay for good under its own name, and keep setup from installing
    the runtime again. An unfinished install keeps its name. Either way the contents
    go through the open folder, so they are those of the folder that was judged.
    """

    now = path
    try:
        if _UNFINISHED.fullmatch(path.name) is None:
            held = _hold(parent, path, identity)
            if held is None:
                return False
            now = path.with_name(f".{path.name}.staging-{uuid4().hex}")
            try:
                os.rename(held, now.name, src_dir_fd=parent, dst_dir_fd=parent)
            except OSError:
                now = path
                _put_back(parent, path, held)
                raise
        with _opened(Path(now.name), within=parent) as folder:
            status = os.fstat(folder)
            if (status.st_dev, status.st_ino) != identity:
                return False
            for name in os.listdir(folder):
                entry = os.stat(name, dir_fd=folder, follow_symlinks=False)
                if stat.S_ISDIR(entry.st_mode):
                    shutil.rmtree(name, dir_fd=folder)
                else:
                    os.unlink(name, dir_fd=folder)
        os.rmdir(now.name, dir_fd=parent)
    except OSError as error:
        detail = error.strerror or str(error)
        if error.filename is not None:
            detail = f"{detail} ({os.fsdecode(error.filename)})"
        rest = "" if now == path else f" The rest of it is now in {now}."
        raise ApplicationError(
            "delete_failed",
            f"mlxctl could not delete {path}: {detail}.{rest} Run `mlxctl remove` "
            "again to finish.",
        ) from error
    return True
