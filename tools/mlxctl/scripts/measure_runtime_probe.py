"""Time the commands that probe a fresh Runtime Installation, without mlxd.

It installs a tested runtime with mlxctl's own code, several times and in two
folders, both directly and from a launchd job with mlxd's process type. Each probe
command may take longer than mlxctl allows, so its real duration is recorded. Run it
on a spare Mac, with the Python that mlxctl is installed in:

    python scripts/measure_runtime_probe.py RUNTIME RESULTS_DIRECTORY
"""

from __future__ import annotations

import json
import os
import plistlib
import shutil
import subprocess
import sys
import time
from pathlib import Path

from mlxctl.infrastructure.production_host import AbsoluteUvRunner, resolve_uv
from mlxctl.infrastructure.runtime_supply import (
    RuntimeCatalogue,
    RuntimeManager,
    SubprocessRuntimeProbe,
)

LABEL = "io.nisavid.mlxctl-probe-test"
LONGEST = 180


def measure(runtime: str, root: Path, output: Path, kind: str) -> None:
    catalogue = RuntimeCatalogue.load_builtin()
    (bundle,) = [item for item in catalogue.tested_bundles if item.runtime == runtime]
    commands: list[dict[str, object]] = []
    allowed = []

    def run(argv: tuple[str, ...], **options):
        allowed.append(options.pop("timeout"))
        started = time.monotonic()
        row: dict[str, object] = {"command": " ".join(argv)[-60:]}
        try:
            result = subprocess.run(argv, timeout=LONGEST, **options)
            row["status"] = result.returncode
            return result
        except BaseException as error:
            row["error"] = repr(error)[:500]
            raise
        finally:
            row["seconds"] = round(time.monotonic() - started, 1)
            commands.append(row)

    manager = RuntimeManager(
        catalogue,
        runner=AbsoluteUvRunner(resolve_uv(Path.home())),
        probe=SubprocessRuntimeProbe(run=run),
    )
    started = time.monotonic()
    error = None
    try:
        manager.install_tested(bundle.bundle_id, root)
        # The same commands again, now that macOS and Python have seen the files.
        manager.verify_tested(bundle.bundle_id, root)
    except Exception as problem:  # noqa: BLE001
        error = repr(problem)
    shutil.rmtree(root / bundle.bundle_id, ignore_errors=True)
    line = {
        "process": kind,
        "folder": str(root),
        "allowed": sorted(set(allowed)),
        "total": round(time.monotonic() - started, 1),
        "error": error,
        "commands": commands,
    }
    with output.open("a") as stream:
        stream.write(json.dumps(line) + "\n")


def from_launchd(runtime: str, root: Path, output: Path) -> None:
    plist = output.parent / f"{LABEL}.plist"
    log = str(output.parent / "launchd-probe.log")
    script = str(Path(__file__).resolve())
    plist.write_bytes(
        plistlib.dumps(
            {
                "Label": LABEL,
                "ProcessType": "Background",
                "ProgramArguments": [
                    *(sys.executable, script, runtime, str(output.parent)),
                    *(str(root), "launchd"),
                ],
                "RunAtLoad": True,
                "StandardErrorPath": log,
                "StandardOutPath": log,
            }
        )
    )
    domain = f"gui/{os.getuid()}"
    lines = len(output.read_text().splitlines())
    subprocess.run(["launchctl", "bootstrap", domain, str(plist)], check=True)
    deadline = time.monotonic() + 3 * LONGEST
    while len(output.read_text().splitlines()) == lines:
        if time.monotonic() > deadline:
            print("the launchd job did not finish", flush=True)
            break
        time.sleep(1)
    subprocess.run(["launchctl", "bootout", f"{domain}/{LABEL}"], check=False)
    time.sleep(2)


def main() -> None:
    runtime, results = sys.argv[1], Path(sys.argv[2]).resolve()
    output = results / "probe-times.jsonl"
    if len(sys.argv) > 3:
        measure(runtime, Path(sys.argv[3]), output, sys.argv[4])
        return
    output.touch()
    folders = (
        Path.home() / ".local/share/mlxctl-probe/runtimes",
        Path.home() / "shared-probe/runtimes",
    )
    for _round in range(3):
        for folder in folders:
            measure(runtime, folder, output, "direct")
            from_launchd(runtime, folder, output)
    print(output.read_text())


if __name__ == "__main__":
    main()
