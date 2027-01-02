from __future__ import annotations

import os
import plistlib
import stat
from collections.abc import Sequence
from contextlib import ExitStack
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypedDict

import pytest

from mlxctl.infrastructure.launchd import (
    CommandResult,
    CommandRunner,
    LaunchdAdapter,
    LaunchdConfigurationError,
)


class LaunchdArguments(TypedDict):
    label: str
    program_arguments: Sequence[str]
    plist_path: Path | str
    runner: CommandRunner
    uid: int


class LaunchdOverrides(TypedDict, total=False):
    label: str
    program_arguments: Sequence[str]
    plist_path: Path | str


class FakeRunner:
    def __init__(self) -> None:
        self.calls: list[tuple[str, ...]] = []
        self.results: list[CommandResult] = []

    def run(self, argv):
        self.calls.append(tuple(argv))
        if self.results:
            return self.results.pop(0)
        return CommandResult(0, "", "")


class FakeRecord:
    def __init__(self) -> None:
        self.digests: dict[Path, str | None] = {}

    def digest(self, path: Path) -> str | None:
        return self.digests.get(path)

    def record(self, path: Path, digest: str | None) -> None:
        self.digests[path] = digest


class TestInstalledPlist:
    """Who wrote the installed plist decides whether mlxctl may delete it."""

    @pytest.fixture(autouse=True)
    def _setup(self, tmp_path: Path) -> None:
        self.plist = tmp_path / "LaunchAgents/com.nisavid.mlxd.plist"
        self.plist.parent.mkdir(mode=0o700)
        self.record = FakeRecord()
        self.adapter = self.adapter_for("/usr/local/bin/mlxd")

    def adapter_for(self, executable: str) -> LaunchdAdapter:
        return LaunchdAdapter(
            label="com.nisavid.mlxd",
            program_arguments=(executable, "serve"),
            plist_path=self.plist,
            runner=FakeRunner(),
            installation_record=self.record,
        )

    def kept_reason(self, adapter: LaunchdAdapter | None = None) -> str:
        adapter = adapter or self.adapter
        assert adapter.owned_plist() is None
        assert adapter.delete_owned_plist() is False
        kept = adapter.kept_plist()
        assert kept is not None
        assert kept.path == str(self.plist)
        assert kept.command == f"rm {self.plist}"
        assert os.path.lexists(self.plist)
        return kept.reason

    def test_written_plist_is_deleted(self) -> None:
        self.adapter.install()

        assert self.adapter.owned_plist() == self.plist
        assert self.adapter.kept_plist() is None
        assert self.adapter.delete_owned_plist() is True
        assert not self.plist.exists()
        assert self.adapter.delete_owned_plist() is False
        assert self.adapter.kept_plist() is None

    @pytest.mark.parametrize("change", ["replace", "rewrite"])
    def test_plist_that_changes_right_before_the_deletion_is_put_back(
        self, monkeypatch: pytest.MonkeyPatch, change: str
    ) -> None:
        self.adapter.install()
        rename = os.rename

        def change_then_rename(source, goal, **options) -> None:
            if source == self.plist.name:
                if change == "replace":
                    self.plist.unlink()
                self.plist.write_text("mine")
            rename(source, goal, **options)

        monkeypatch.setattr(os, "rename", change_then_rename)

        assert self.adapter.delete_owned_plist() is False
        assert self.plist.read_text() == "mine"
        assert os.listdir(self.plist.parent) == [self.plist.name]

    def test_plist_left_under_a_temporary_name_is_reported(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        self.adapter.install()
        rename = os.rename

        def crash(*arguments, **options) -> None:
            rename(*arguments, **options)
            raise KeyboardInterrupt

        with monkeypatch.context() as patch:
            patch.setattr(os, "rename", crash)
            with pytest.raises(KeyboardInterrupt):
                self.adapter.delete_owned_plist()
        (left,) = self.plist.parent.iterdir()

        kept = self.adapter.kept_plist()

        assert kept is not None
        assert kept.path == str(left)
        assert self.plist.name in kept.reason
        assert not left.name.endswith(".plist")  # so launchd does not load it

    def test_plist_that_mlxctl_wrote_is_updated_and_deleted(self) -> None:
        self.adapter.install()
        newer = self.adapter_for("/opt/mlxctl/bin/mlxd")

        newer.install()

        assert self.plist.read_bytes() == newer.preview()
        assert newer.delete_owned_plist() is True

    def test_identical_plist_from_another_tool_is_left_alone(self) -> None:
        self.plist.write_bytes(self.adapter.preview())
        self.plist.chmod(0o644)
        before = self.plist.stat()

        self.adapter.install()

        after = self.plist.stat()
        assert (after.st_ino, after.st_mode) == (before.st_ino, before.st_mode)
        assert self.record.digests == {}
        assert "no record" in self.kept_reason()

    def test_identical_plist_from_another_tool_ends_an_older_record(self) -> None:
        self.adapter.install()
        written_first = self.plist.read_bytes()
        newer = self.adapter_for("/opt/mlxctl/bin/mlxd")
        self.plist.write_bytes(newer.preview())

        newer.install()

        assert "no record" in self.kept_reason(newer)
        self.plist.write_bytes(written_first)  # the tool goes back to the older one
        assert "no record" in self.kept_reason(newer)

    def test_different_plist_from_another_tool_is_replaced_but_kept(self) -> None:
        self.plist.write_text("another definition")

        self.adapter.install()

        assert self.plist.read_bytes() == self.adapter.preview()
        assert "no record" in self.kept_reason()

    def test_plist_that_replaced_an_edited_one_is_kept(self) -> None:
        """Even if its content equals what mlxctl recorded before the edit."""

        self.adapter.install()
        self.plist.write_text("another definition")

        self.adapter.install()

        assert self.plist.read_bytes() == self.adapter.preview()
        assert "no record" in self.kept_reason()

    def test_edited_plist_is_kept(self) -> None:
        self.adapter.install()
        self.plist.write_text("another definition")

        assert "changed after" in self.kept_reason()

    def test_link_to_an_identical_file_is_kept(self) -> None:
        self.adapter.install()
        target = self.plist.with_suffix(".source")
        self.plist.rename(target)
        self.plist.symlink_to(target)

        assert "link" in self.kept_reason()
        assert target.exists()

    def test_plist_without_a_record_is_kept(self) -> None:
        self.adapter.install()
        self.record.digests.clear()

        assert "no record" in self.kept_reason()

    def test_command_to_delete_the_plist_is_quoted(self, tmp_path: Path) -> None:
        self.plist = tmp_path / "Launch Agents/com.nisavid.mlxd.plist"
        self.plist.parent.mkdir()
        self.plist.touch()

        kept = self.adapter_for("/usr/local/bin/mlxd").kept_plist()

        assert kept is not None
        assert kept.command == f"rm '{self.plist}'"


class TestLaunchdAdapter:
    @pytest.fixture(autouse=True)
    def _setup(self, cleanup: ExitStack) -> None:
        self.root = Path(cleanup.enter_context(TemporaryDirectory()))
        self.plist = self.root / "Library" / "LaunchAgents" / "com.nisavid.mlxd.plist"
        self.runner = FakeRunner()
        self.adapter = LaunchdAdapter(
            label="com.nisavid.mlxd",
            program_arguments=("/Users/example/.local/bin/mlxd", "serve"),
            plist_path=self.plist,
            runner=self.runner,
            uid=os.getuid(),
        )

    def test_preview_is_an_inactive_per_user_launch_agent(self) -> None:
        preview = plistlib.loads(self.adapter.preview())

        assert preview["Label"] == "com.nisavid.mlxd"
        assert preview["ProgramArguments"] == [
            "/Users/example/.local/bin/mlxd",
            "serve",
        ]
        assert not preview["RunAtLoad"]
        assert not preview["KeepAlive"]
        assert preview["ProcessType"] == "Background"
        assert "Program" not in preview
        assert "ShellPath" not in preview

    def test_register_writes_private_owned_plist_and_does_not_start_service(self):
        status = self.adapter.register()

        assert status.registered
        assert not status.running
        assert self.runner.calls == [
            ("launchctl", "bootstrap", f"gui/{os.getuid()}", str(self.plist))
        ]
        assert stat.S_IMODE(self.plist.stat().st_mode) == 0o600
        assert self.plist.stat().st_uid == os.getuid()
        assert plistlib.loads(self.plist.read_bytes())["RunAtLoad"] == False

    def test_kickstart_bootout_and_status_use_exact_safe_targets(self) -> None:
        self.adapter.kickstart()
        self.adapter.bootout()
        self.runner.results.append(CommandResult(0, "state = running\npid = 123\n", ""))
        status = self.adapter.status()

        target = f"gui/{os.getuid()}/com.nisavid.mlxd"
        assert self.runner.calls == [
            ("launchctl", "kickstart", target),
            ("launchctl", "bootout", target),
            ("launchctl", "print", target),
        ]
        assert status.registered
        assert status.running
        assert status.pid == 123

    def test_unregistered_status_is_observed_without_mutation(self) -> None:
        self.runner.results.append(CommandResult(113, "", "Could not find service"))

        status = self.adapter.status()

        assert not status.registered
        assert not status.running
        assert len(self.runner.calls) == 1

    def test_rejects_unsafe_label_argv_and_plist_targets(
        self, subtests: pytest.Subtests
    ) -> None:
        cases: tuple[LaunchdOverrides, ...] = (
            {"label": "bad/label"},
            {"label": "mlxd"},
            {"program_arguments": ("mlxd",)},
            {"program_arguments": ("/bin/mlxd\x00oops",)},
            {"plist_path": self.root / "wrong-name.plist"},
            {"plist_path": Path("com.nisavid.mlxd.plist")},
        )
        defaults: LaunchdArguments = {
            "label": "com.nisavid.mlxd",
            "program_arguments": ("/usr/local/bin/mlxd",),
            "plist_path": self.plist,
            "runner": self.runner,
            "uid": os.getuid(),
        }
        for overrides in cases:
            with (
                subtests.test(overrides=overrides),
                pytest.raises(LaunchdConfigurationError),
            ):
                arguments: LaunchdArguments = {**defaults, **overrides}
                LaunchdAdapter(**arguments)

    def test_refuses_to_replace_a_symlink_or_foreign_owned_file(self) -> None:
        self.plist.parent.mkdir(parents=True)
        target = self.root / "elsewhere"
        target.write_text("do not replace", encoding="utf-8")
        self.plist.symlink_to(target)
        with pytest.raises(LaunchdConfigurationError, match="symbolic link"):
            self.adapter.install()
        assert target.read_text(encoding="utf-8") == "do not replace"

    def test_refuses_a_symlinked_launch_agents_directory(self) -> None:
        real_directory = self.root / "real-agents"
        real_directory.mkdir()
        self.plist.parent.parent.mkdir(parents=True)
        self.plist.parent.symlink_to(real_directory)

        with pytest.raises(LaunchdConfigurationError, match="symbolic link"):
            self.adapter.install()
