import json
import shutil
import subprocess
from pathlib import Path

import pytest

from mlxctl import entrypoints
from mlxctl.application.dispatch import ApplicationError

FOLDER_VARIABLES = (
    "MLXCTL_CONFIG_DIR",
    "MLXCTL_STATE_DIR",
    "MLXCTL_DATA_DIR",
    "MLXCTL_LOG_DIR",
    "XDG_CONFIG_HOME",
    "XDG_STATE_HOME",
    "XDG_DATA_HOME",
)


class Composed(Exception):
    """The command got as far as opening mlxctl's folders."""


@pytest.fixture
def user(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A user whose own folders have the names that a wrong value can lead to."""

    for name in ("home/foo", "work/data", "work/~/foo"):
        (tmp_path / name).mkdir(parents=True)
        (tmp_path / name / "mine").write_text("x")
    (tmp_path / "work").chmod(0o755)
    monkeypatch.chdir(tmp_path / "work")
    monkeypatch.setenv("HOME", str(tmp_path / "home"))
    for variable in FOLDER_VARIABLES:
        monkeypatch.delenv(variable, raising=False)

    def compose_local():
        raise Composed

    monkeypatch.setattr(entrypoints, "compose_local", compose_local)
    return tmp_path


def tree(root: Path) -> dict[Path, int]:
    return {path: path.stat().st_mode for path in (root, *root.rglob("*"))}


@pytest.mark.parametrize("value", ["~/foo", "data", ""])
@pytest.mark.parametrize("variable", FOLDER_VARIABLES)
def test_remove_refuses_a_relative_folder_before_it_touches_anything(
    user: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    variable: str,
    value: str,
) -> None:
    monkeypatch.setenv(variable, value)
    before = tree(user)

    for arguments in (
        ["remove"],
        ["remove", "--yes"],
        ["remove", "--yes", "--json"],
        ["--", "remove"],
    ):
        monkeypatch.setattr("sys.argv", ["mlxctl", *arguments])
        with pytest.raises(SystemExit) as exited:
            entrypoints.cli_main()

        assert exited.value.code == 1
        output = capsys.readouterr()
        message = (
            json.loads(output.out)["error"]["message"]
            if "--json" in arguments
            else output.err
        )
        assert f"{variable} is not set to a full path" in message
        assert "changed nothing" in message
    assert tree(user) == before


def test_remove_goes_on_with_absolute_folders(
    user: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("sys.argv", ["mlxctl", "remove"])
    with pytest.raises(Composed):
        entrypoints.cli_main()

    for variable in FOLDER_VARIABLES:
        monkeypatch.setenv(variable, str(user / variable))
    with pytest.raises(Composed):
        entrypoints.cli_main()


@pytest.mark.usefixtures("user")
def test_other_commands_do_not_check_the_folders(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("MLXCTL_DATA_DIR", "data")
    monkeypatch.setattr("sys.argv", ["mlxctl", "client", "remove", "codex"])

    with pytest.raises(Composed):
        entrypoints.cli_main()


@pytest.mark.usefixtures("user")
@pytest.mark.parametrize("arguments", [["remove"], ["status"], []])
def test_a_refusal_to_open_the_folders_is_reported_without_a_traceback(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    arguments: list[str],
) -> None:
    def refuse():
        raise ApplicationError("foreign_database", "not mlxctl's database")

    monkeypatch.setattr(entrypoints, "compose_local", refuse)
    monkeypatch.setattr("sys.argv", ["mlxctl", *arguments])

    with pytest.raises(SystemExit) as exited:
        entrypoints.cli_main()

    assert exited.value.code == 1
    assert "not mlxctl's database" in capsys.readouterr().err


class TestEntrypoint:
    def test_installed_cli_script_has_help(self) -> None:
        executable = shutil.which("mlxctl")
        assert executable is not None
        result = subprocess.run(
            [executable, "--help"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )

        assert result.returncode == 0, result.stderr
        assert "usage: mlxctl" in result.stdout

    def test_installed_daemon_script_has_help(self) -> None:
        executable = shutil.which("mlxd")
        assert executable is not None
        result = subprocess.run(
            [executable, "--help"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )

        assert result.returncode == 0, result.stderr
        assert "usage: mlxd" in result.stdout

    def test_status_help_describes_the_status_surface_without_a_server_argument(
        self,
    ) -> None:
        executable = shutil.which("mlxctl")
        assert executable is not None
        result = subprocess.run(
            [executable, "status", "--help"],
            check=False,
            capture_output=True,
            text=True,
            timeout=5,
        )

        assert result.returncode == 0, result.stderr
        assert "Supervisor, Gateway, Inference Services" in result.stdout
        assert "SERVER" not in result.stdout
