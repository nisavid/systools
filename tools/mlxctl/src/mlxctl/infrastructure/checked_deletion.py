"""Delete an entry only if it is still the one that was checked.

Another program can replace or rewrite a file at any time. So an entry first gets a
name that nobody else knows, and is compared there with what was checked.
"""

from __future__ import annotations

import errno
import os
import re
import stat
from collections.abc import Generator
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from uuid import uuid4

from mlxctl.application.dispatch import ApplicationError

# What removal calls an entry while it checks it. No rule for deleting anything may
# match this name, so that an entry that a crash leaves under it stays.
HELD = re.compile(r"\.(.+)\.mlxctl-removing-[0-9a-f]{32}", re.DOTALL)


@dataclass(frozen=True, slots=True)
class Written:
    """When a file was last written, and its size."""

    size: int
    modified: int
    # Nobody can set this one back, but a rename changes it too.
    changed: int

    @classmethod
    def of(cls, status: os.stat_result) -> Written:
        return cls(status.st_size, status.st_mtime_ns, status.st_ctime_ns)


@contextmanager
def opened(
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


def entry_identity(folder: int, name: str) -> tuple[int, int] | None:
    """Identify an entry of an open folder, without following a link."""

    try:
        status = os.stat(name, dir_fd=folder, follow_symlinks=False)
    except FileNotFoundError:
        return None
    return status.st_dev, status.st_ino


def written_state(folder: int, name: str) -> Written | None:
    """Say when an entry of an open folder was last written."""

    try:
        return Written.of(os.stat(name, dir_fd=folder, follow_symlinks=False))
    except FileNotFoundError:
        return None


def hold(
    parent: int,
    path: Path,
    identity: tuple[int, int],
    written: Written | None = None,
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
    if entry_identity(parent, held) == identity:
        now = written_state(parent, held)
        if written is None or (
            now is not None
            and (now.size, now.modified) == (written.size, written.modified)
        ):
            return held
    put_back(parent, path, held)
    return None


def put_back(parent: int, path: Path, held: str) -> None:
    """Undo `hold`, without replacing what has the name by now.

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
        if entry_identity(parent, path.name) is not None:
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


def delete_file(
    parent: int, path: Path, identity: tuple[int, int], written: Written | None
) -> bool:
    """Delete a file, or say that it is no longer what was checked."""

    try:
        held = hold(parent, path, identity, written)
        if held is None:
            return False
        try:
            os.unlink(held, dir_fd=parent)
        except OSError:
            put_back(parent, path, held)
            raise
    except OSError as error:
        raise ApplicationError(
            "delete_failed",
            f"mlxctl could not delete {path}: {error.strerror or error}",
        ) from error
    return True
