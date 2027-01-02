"""Supported-v1 per-user filesystem layout."""

from __future__ import annotations

import os
import stat
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

from mlxctl.application.dispatch import ApplicationError


@dataclass(frozen=True, slots=True)
class MlxctlPaths:
    config_dir: Path
    state_dir: Path
    data_dir: Path
    log_dir: Path
    # The environment variable that sets each folder above, in the same order.
    variables: tuple[str, str, str, str] = (
        "MLXCTL_CONFIG_DIR",
        "MLXCTL_STATE_DIR",
        "MLXCTL_DATA_DIR",
        "MLXCTL_LOG_DIR",
    )

    @property
    def config_file(self) -> Path:
        return self.config_dir / "config.toml"

    @property
    def state_db(self) -> Path:
        return self.state_dir / "state.sqlite3"

    @property
    def control_socket(self) -> Path:
        return self.state_dir / "mlxd.sock"

    @property
    def gateway_credential(self) -> Path:
        return self.state_dir / "gateway.token"

    @property
    def runtime_dir(self) -> Path:
        return self.data_dir / "runtimes"

    def prepare(self) -> None:
        for path in (
            self.config_dir,
            self.state_dir,
            self.data_dir,
            self.runtime_dir,
            self.log_dir,
        ):
            _prepare_private_directory(path)

    @property
    def owned_dirs(self) -> tuple[Path, Path, Path, Path]:
        """Return the folders that mlxctl writes to, and that removal empties."""

        return self.config_dir, self.state_dir, self.data_dir, self.log_dir

    def require_removable(self) -> None:
        """Refuse removal unless every folder is an absolute path as written.

        A relative path names another folder wherever mlxctl runs, and nothing
        expands a `~` that the shell left alone.
        """

        wrong = [
            variable
            for variable, folder in zip(self.variables, self.owned_dirs, strict=True)
            if not folder.is_absolute()
        ]
        if wrong:
            raise ApplicationError(
                "relative_path",
                f"mlxctl remove changed nothing, because {' and '.join(wrong)} "
                f"{'is' if len(wrong) == 1 else 'are'} not set to a full path. "
                "A full path starts with / and has no ~ in place of your home "
                "folder.",
                next_actions=(
                    f"set a full path in {' and '.join(wrong)}",
                    "mlxctl remove",
                ),
            )


def resolve_paths(
    *,
    home: Path | None = None,
    environment: Mapping[str, str] | None = None,
) -> MlxctlPaths:
    """Resolve paths without creating files or reading desired state."""
    env = os.environ if environment is None else environment
    user_home = Path.home() if home is None else home
    config_home = Path(env.get("XDG_CONFIG_HOME", user_home / ".config"))
    state_home = Path(env.get("XDG_STATE_HOME", user_home / ".local/state"))
    data_home = Path(env.get("XDG_DATA_HOME", user_home / ".local/share"))

    def variable(override: str, base: str) -> str:
        return base if override not in env and base in env else override

    return MlxctlPaths(
        config_dir=Path(env.get("MLXCTL_CONFIG_DIR", config_home / "mlxctl")),
        state_dir=Path(env.get("MLXCTL_STATE_DIR", state_home / "mlxctl")),
        data_dir=Path(env.get("MLXCTL_DATA_DIR", data_home / "mlxctl")),
        log_dir=Path(env.get("MLXCTL_LOG_DIR", user_home / "Library/Logs/mlxctl")),
        variables=(
            variable("MLXCTL_CONFIG_DIR", "XDG_CONFIG_HOME"),
            variable("MLXCTL_STATE_DIR", "XDG_STATE_HOME"),
            variable("MLXCTL_DATA_DIR", "XDG_DATA_HOME"),
            "MLXCTL_LOG_DIR",
        ),
    )


def _prepare_private_directory(path: Path) -> None:
    try:
        metadata = path.lstat()
    except FileNotFoundError:
        path.mkdir(parents=True, mode=0o700)
        metadata = path.lstat()
    if stat.S_ISLNK(metadata.st_mode) or not stat.S_ISDIR(metadata.st_mode):
        raise RuntimeError(f"private mlxctl path is not a directory: {path}")
    if metadata.st_uid != os.getuid():
        raise PermissionError(f"private mlxctl path is not user-owned: {path}")
    os.chmod(path, 0o700, follow_symlinks=False)
