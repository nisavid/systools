"""Installed mlxctl and mlxd executable entrypoints."""

from __future__ import annotations

import asyncio
import sys
from pathlib import Path

from mlxctl.application.catalogue import build_operation_catalogue
from mlxctl.application.dispatch import ApplicationError
from mlxctl.infrastructure.paths_v1 import resolve_paths
from mlxctl.infrastructure.production import compose_daemon, compose_local
from mlxctl.interfaces.cli import build_cli
from mlxctl.interfaces.tui import MlxctlApp


def cli_main() -> None:
    """Run the catalogue-generated CLI; no arguments open the same TUI."""

    if {"-h", "--help"}.intersection(sys.argv[1:]):
        if len(sys.argv) == 2:
            print("usage: mlxctl [OPTIONS] COMMAND [ARGS]...")
        build_cli(
            _HelpDispatcher(),
            build_operation_catalogue(),
            tui_launcher=lambda: 0,
        )()
        return
    # Click skips one `--` before the command. The options that it takes there only
    # print help or set up shell completion, so no command follows them.
    command = sys.argv[2:3] if sys.argv[1:2] == ["--"] else sys.argv[1:2]
    if command == ["remove"]:
        # Composition creates these folders and sets their permissions, and rejects
        # some relative paths without naming the variable.
        try:
            resolve_paths(home=Path.home().resolve()).require_removable()
        except ApplicationError as error:
            _refuse(error)
            return
    try:
        production = compose_local()
    except ApplicationError as error:
        _refuse(error)
        return
    application = production.application

    def run_tui() -> int:
        MlxctlApp(
            application.dispatcher,
            application.catalogue,
            application.snapshots,
        ).run()
        return 0

    build_cli(
        application.dispatcher,
        application.catalogue,
        tui_launcher=run_tui,
    )()


def _refuse(error: ApplicationError) -> None:
    """Report an error from before any command could run, as the command would."""

    def refuse_tui() -> int:
        print(f"Error: {error.message}", file=sys.stderr)
        raise SystemExit(1)

    build_cli(
        _RefusingDispatcher(error),
        build_operation_catalogue(),
        tui_launcher=refuse_tui,
    )()


def daemon_main() -> None:
    """Run the foreground per-user Supervisor control process."""

    if {"-h", "--help"}.intersection(sys.argv[1:]):
        print("usage: mlxd [-h]")
        print("\nRun the foreground per-user mlxctl Supervisor.")
        return
    if sys.argv[1:]:
        print(f"mlxd: unexpected argument: {sys.argv[1]}", file=sys.stderr)
        raise SystemExit(2)
    asyncio.run(compose_daemon().serve())


def main() -> None:
    """Support the private ``python -m`` launchd target."""

    if sys.argv[1:2] == ["daemon"]:
        del sys.argv[1]
        daemon_main()
        return
    cli_main()


class _HelpDispatcher:
    """A non-executable dispatcher used only to render catalogue help."""

    @staticmethod
    def preview(request):
        raise ApplicationError("help_only", f"cannot preview {request.name} in help")

    @staticmethod
    def execute(request):
        raise ApplicationError("help_only", f"cannot execute {request.name} in help")


class _RefusingDispatcher:
    """Report one error for every operation, as the CLI reports any other."""

    def __init__(self, error: ApplicationError) -> None:
        self._error = error

    def preview(self, request):
        raise self._error

    def execute(self, request):
        raise self._error


if __name__ == "__main__":
    main()
