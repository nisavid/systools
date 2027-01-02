"""Start an mlx_lm service on a Mac as a user does, and record what happens.

With the installed `mlxctl`, it installs the mlx_lm runtime and a small model,
starts one service, asks the model a question without going through the Gateway,
and stops the service. It then makes `service start` fail in two ways, to check
its exit status. The exit status is 1 if any check failed or did not run.

It changes the current user's mlxctl installation, so run it on a spare Mac:

    python3 scripts/run_service_start.py RESULTS_DIRECTORY
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import re
import shutil
import signal
import socket
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path

RUNTIME = "mlx_lm"
# A small openly licensed model, pinned to one revision. mlxctl installs only
# models whose Hugging Face file scan has finished.
MODEL = "mlx-community/granite-4.0-350m-4bit"
REVISION = "f118e62936e8a845680a4c614997e14d7441f26e"
SERVICE = "small-model"
# The same model and runtime, with a launch option that the server refuses.
BAD_SERVICE = "bad-option"
BAD_OPTIONS = {"log_level": "NOT_A_LEVEL"}
# A Python that is not the base of the runtime's environment.
OTHER_PYTHON = Path("/usr/bin/python3")
HOST = "127.0.0.1"
QUESTION = "What is the capital of France? Answer in one word."
READY_SECONDS = 60
STOP_SECONDS = 15

INSTALLED = "Runtime install finishes"
LINKED = "The runtime's bin/python links outside its folder"
MODEL_INSTALLED = "Model install finishes"
CREATED = "Service create finishes"
STARTED = "Service start exits 0 with the service ready"
CHECKED = "Service check reports ready"
OWN_SERVER = "The runtime's own Python serves the port"
ANSWERED = "A request straight to the server gets an answer"
STOPPED = "Service stop finishes"
GONE = "The model server is gone after the stop"
REJECTED = "A refused start exits 1"
FAILED = "A start whose server exits early exits 1"
CHECKS = (
    INSTALLED,
    LINKED,
    MODEL_INSTALLED,
    CREATED,
    STARTED,
    CHECKED,
    OWN_SERVER,
    ANSWERED,
    STOPPED,
    GONE,
    REJECTED,
    FAILED,
)


@dataclass
class Command:
    status: int | None  # None when it ran out of time
    stdout: str
    stderr: str
    seconds: float

    @property
    def outcome(self) -> str:
        if self.status is None:
            return f"timed out after {self.seconds:.0f} s"
        return f"exit status {self.status} in {self.seconds:.0f} s"


@dataclass
class Report:
    """Keep the summary on disk up to date, in case the run is stopped."""

    results: Path
    checks: dict[str, tuple[bool, str]] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    reply: str = ""

    def check(self, name: str, passed: bool, detail: str) -> bool:
        self.checks[name] = (passed, detail)
        print(f"{'PASS' if passed else 'FAIL'} {name}: {detail}", flush=True)
        self.write()
        return passed

    def note(self, text: str) -> None:
        self.notes.append(text)
        print(f"note: {text}", flush=True)
        self.write()

    @property
    def passed(self) -> bool:
        return all(self.checks.get(name, (False, ""))[0] for name in CHECKS)

    def write(self) -> None:
        def cell(text: str) -> str:
            return re.sub(r"\s+", " ", text).replace("|", "\\|")[:600]

        lines = ["## Service start with mlx_lm", "", "| Check | Result | Observed |"]
        lines.append("| --- | --- | --- |")
        for name in CHECKS:
            passed, detail = self.checks.get(name, (False, "did not run"))
            result = "pass" if passed else "**fail**"
            lines.append(f"| {cell(name)} | {result} | {cell(detail)} |")
        lines += ["", *(f"- {cell(note)}" for note in self.notes), ""]
        if self.reply:
            # Each line is JSON, so no reply can end the block early.
            lines += ["The server's whole reply:", "", "~~~json", self.reply, "~~~", ""]
        (self.results / "summary.md").write_text("\n".join(lines))


def without_token(text: str) -> str:
    """Leave the Gateway token out of what this run keeps."""

    try:
        path = Path.home() / ".local/state/mlxctl/gateway.token"
        token = path.read_text().strip()
    except OSError:
        return text
    return text.replace(token, "[gateway token]") if token else text


def run(argv: list[str], *, timeout: float = 60) -> Command:
    started = time.monotonic()
    process = subprocess.Popen(
        argv,
        stdin=subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        env={**os.environ, "COLUMNS": "160"},
        start_new_session=True,
    )
    status: int | None
    try:
        stdout, stderr = process.communicate(timeout=timeout)
        status = process.returncode
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        stdout, stderr = process.communicate()
        status = None
    return Command(status, stdout, stderr, time.monotonic() - started)


def mlxctl(results: Path, *arguments: str, timeout: float = 60) -> Command:
    """Run one mlxctl command and keep everything it printed."""

    result = run(["mlxctl", *arguments], timeout=timeout)
    text = without_token(
        f"$ mlxctl {' '.join(arguments)}\n{result.stdout}\n"
        f"--- standard error ---\n{result.stderr}\n--- {result.outcome} ---\n\n"
    )
    with (results / "commands.log").open("a") as stream:
        stream.write(text)
    print(f"::group::mlxctl {' '.join(arguments[:2])} ({result.outcome})")
    print(text[-20000:])
    print("::endgroup::", flush=True)
    return result


def as_json(result: Command) -> dict:
    try:
        value = json.loads(result.stdout)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def part(value: dict, key: str) -> dict:
    inner = value.get(key)
    return inner if isinstance(inner, dict) else {}


def service_run(result: Command) -> dict:
    """Return the Service Run that `service start` or `service stop` printed."""

    return part(part(as_json(result), "resource"), "run")


def describe(result: Command) -> str:
    """Return how a command ended and what it said, in one line."""

    message = part(as_json(result), "error").get("message")
    service = service_run(result)
    said = [result.outcome]
    if service:
        said.append(f"service {service.get('state')}")
    if service.get("error"):
        said.append(str(service["error"]))
    if message or result.status != 0:
        said.append(str(message or result.stderr.strip()[-400:]))
    return without_token("; ".join(filter(None, said)))


def is_running(pid: object) -> bool:
    return isinstance(pid, int) and run(["ps", "-p", str(pid)]).status == 0


def is_listening(port: object) -> bool:
    if not isinstance(port, int):
        return False
    with socket.socket() as client:
        client.settimeout(2)
        return client.connect_ex((HOST, port)) == 0


def describe_mac(report: Report) -> None:
    facts = {
        "macOS": platform.mac_ver()[0],
        "machine": platform.machine(),
        "memory": run(["sysctl", "-n", "hw.memsize"]).stdout.strip() + " bytes",
        "free disk": f"{shutil.disk_usage(Path.home()).free / 1e9:.0f} GB",
        "uv": run(["uv", "--version"]).stdout.strip(),
        "commit": os.environ.get("GITHUB_SHA", "unknown"),
    }
    report.note(", ".join(f"{name}: {value}" for name, value in facts.items()))
    (report.results / "memory.txt").write_text(run(["vm_stat"]).stdout)


def install_runtime(report: Report) -> tuple[str, Path] | None:
    """Install the tested mlx_lm; return its installation ID and folder."""

    result = mlxctl(
        report.results, "runtime", "install", RUNTIME, "--yes", "--json", timeout=600
    )
    installation = part(as_json(result), "resource")
    name, folder = installation.get("installation_id"), installation.get("root")
    found = result.status == 0 and isinstance(name, str) and isinstance(folder, str)
    report.check(INSTALLED, found, f"{describe(result)}; {name}")
    if not found:
        return None
    # Without such a link, this run would not exercise the fix for issue #84.
    root = Path(folder).resolve()
    python = root / "bin/python"
    report.check(
        LINKED,
        python.is_symlink() and not python.resolve().is_relative_to(root),
        f"{python} leads to {python.resolve()}",
    )
    return name, root


def configure(report: Report, installation: str) -> bool:
    """Install the model, and create one good service and one bad one."""

    results = report.results
    result = mlxctl(
        results,
        *("model", "install", MODEL, "--revision", REVISION),
        *("--alias", SERVICE, "--yes", "--json"),
        timeout=600,
    )
    if not report.check(MODEL_INSTALLED, result.status == 0, describe(result)):
        return False
    create = ("--model-alias", SERVICE, "--runtime", installation, "--yes", "--json")
    # The help says that --route defaults to the service name, but leaving it out
    # is refused. --pinned keeps low memory from stopping the service mid-test.
    good = mlxctl(
        results,
        *("service", "create", SERVICE, "--route", SERVICE, "--pinned", *create),
    )
    bad = mlxctl(
        results,
        *("service", "create", BAD_SERVICE, "--route", BAD_SERVICE, *create),
        *("--options", json.dumps(BAD_OPTIONS)),
    )
    return report.check(
        CREATED,
        good.status == 0 and bad.status == 0,
        f"{SERVICE}: {describe(good)}; {BAD_SERVICE}: {describe(bad)}",
    )


def start(report: Report) -> dict | None:
    """Start the service and wait for it; return its run if it is ready."""

    results = report.results
    result = mlxctl(results, "service", "start", SERVICE, "--json", timeout=180)
    service = service_run(result)
    pid, port = service.get("pid"), service.get("upstream_port")
    ready = (
        result.status == 0
        and service.get("state") == "ready"
        and isinstance(pid, int)
        and isinstance(port, int)
    )
    report.check(STARTED, ready, f"{describe(result)}; pid {pid}, port {port}")
    if not ready:
        return None

    waiting = time.monotonic()
    while True:
        # It exits 1 unless the service is ready.
        check = mlxctl(results, "service", "check", SERVICE, "--json")
        waited = time.monotonic() - waiting
        if check.status == 0 or waited > READY_SECONDS:
            break
        time.sleep(2)
    state = as_json(check).get("state")
    report.check(
        CHECKED,
        check.status == 0 and state == "ready",
        f"{check.outcome}; {state} after {waited:.0f} s",
    )
    return service


def look_at_server(report: Report, service: dict, root: Path) -> None:
    """Check that the port belongs to the runtime's Python, not to the Gateway."""

    pid, port = service["pid"], service["upstream_port"]
    command = run(["ps", "-ww", "-p", str(pid), "-o", "command="]).stdout.strip()
    listeners = run(["lsof", "-nP", "-t", f"-iTCP:{port}", "-sTCP:LISTEN"]).stdout
    report.check(
        OWN_SERVER,
        command.startswith(f"{root / 'bin/python'} -m mlx_lm.server ")
        and listeners.split() == [str(pid)],
        f"port {port} is held by pid {', '.join(listeners.split()) or 'none'}; "
        f"pid {pid} runs {command or 'nothing'}",
    )


def ask(report: Report, port: int) -> None:
    """Send one chat request to the server itself, and keep all that comes back."""

    body = {
        "model": "default_model",  # mlx_lm's name for the model it was started with
        "messages": [{"role": "user", "content": QUESTION}],
        "temperature": 0,
        "max_tokens": 32,
    }
    url = f"http://{HOST}:{port}/v1/chat/completions"
    (report.results / "request.json").write_text(json.dumps(body, indent=2) + "\n")
    request = urllib.request.Request(
        url,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    status, headers, raw, problem = 0, "", b"", ""
    started = time.monotonic()
    try:
        try:
            response = opener.open(request, timeout=300)
        except urllib.error.HTTPError as error:
            response = error
        with response:
            status, headers = response.status, str(response.headers)
            raw = response.read()
    except OSError as error:
        problem = f"; {type(error).__name__}: {error}"
    seconds = time.monotonic() - started
    (report.results / "reply-body.txt").write_bytes(raw)
    (report.results / "reply-headers.txt").write_text(f"{status}\n{headers}")

    text = raw.decode(errors="replace")
    content = None
    try:
        payload = json.loads(text)
        report.reply = json.dumps(payload, indent=2)
        content = payload["choices"][0]["message"]["content"]
    except (ValueError, LookupError, TypeError) as error:
        report.reply = report.reply or json.dumps(text)
        problem = problem or f"; no message content ({type(error).__name__}: {error})"
    print(f"Reply, status {status}:\n{report.reply}", flush=True)
    words = re.findall(r"[a-z]+", content.lower()) if isinstance(content, str) else []
    report.check(
        ANSWERED,
        status == 200 and "paris" in words,
        f"POST {url}, {QUESTION!r}: status {status} in {seconds:.0f} s, "
        f"content {content!r}{problem}",
    )


def stop(report: Report, service: dict) -> None:
    result = mlxctl(report.results, "service", "stop", SERVICE, "--json")
    report.check(
        STOPPED,
        result.status == 0 and service_run(result).get("state") == "stopped",
        describe(result),
    )
    pid, port = service["pid"], service["upstream_port"]
    waiting = time.monotonic()
    while (is_running(pid) or is_listening(port)) and (
        time.monotonic() - waiting < STOP_SECONDS
    ):
        time.sleep(1)
    runs, listens = is_running(pid), is_listening(port)
    report.check(
        GONE,
        not runs and not listens,
        f"pid {pid}: {'running' if runs else 'not running'}; "
        f"port {port}: {'open' if listens else 'closed'}",
    )


@contextmanager
def relinked(python: Path, target: Path) -> Iterator[None]:
    """Point an environment's bin/python at another Python for a moment."""

    original = python.readlink()
    python.unlink()
    try:
        python.symlink_to(target)
        yield
    finally:
        python.unlink(missing_ok=True)
        python.symlink_to(original)


def bad_start(report: Report, name: str, service: str, state: str, error: str) -> None:
    """Start a service that cannot start, and check how the command says so."""

    result = mlxctl(report.results, "service", "start", service, "--json", timeout=180)
    seen = service_run(result)
    report.check(
        name,
        # The state and error show that it failed for the intended reason.
        result.status == 1
        and seen.get("state") == state
        and error in str(seen.get("error")),
        describe(result),
    )


def bad_starts(report: Report, root: Path) -> None:
    # Refused before launch: bin/python leads to a Python that is not its base.
    if OTHER_PYTHON.is_file():
        with relinked(root / "bin/python", OTHER_PYTHON):
            bad_start(
                report, REJECTED, SERVICE, "rejected", "other than its base Python"
            )
    else:
        report.check(REJECTED, False, f"did not run: {OTHER_PYTHON} is missing")
    # Launched, but the server exits at once because of the option.
    bad_start(report, FAILED, BAD_SERVICE, "failed", "runtime exited before readiness")


def exercise(report: Report) -> None:
    """Run the parts in order; a part that cannot run leaves its checks failed."""

    installed = install_runtime(report)
    if installed is None or not configure(report, installed[0]):
        return
    _, root = installed
    service = start(report)
    if service is not None:
        look_at_server(report, service, root)
        ask(report, service["upstream_port"])
        stop(report, service)
    bad_starts(report, root)


def finish(report: Report) -> None:
    """Keep what explains the result, then stop the Supervisor."""

    results = report.results
    for command in (
        ["status"],
        ["doctor"],
        ["runtime", "doctor"],
        ["operation", "list"],
        ["service", "logs", SERVICE],
        ["service", "logs", BAD_SERVICE],
    ):
        mlxctl(results, *command, "--plain")
    result = mlxctl(results, "supervisor", "stop", "--yes", "--json")
    report.note(f"Supervisor stop, for cleanup only: {describe(result)}")
    sources = sorted((Path.home() / "Library/Logs/mlxctl").glob("*.log*"))
    sources.append(Path.home() / ".config/mlxctl/config.toml")
    target = results / "mlxctl-files"
    target.mkdir(exist_ok=True)
    for source in sources:
        if source.is_file():
            text = source.read_text(errors="replace")
            (target / source.name).write_text(without_token(text))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=Path)
    results = parser.parse_args().results.resolve()
    results.mkdir(parents=True, exist_ok=True)
    report = Report(results)
    report.note(f"Model: {MODEL} at {REVISION}")
    completed = False
    try:
        describe_mac(report)
        exercise(report)
        completed = True
    except Exception as error:  # noqa: BLE001 - the summary must say what broke
        traceback.print_exc()
        report.note(f"The test script itself failed: {type(error).__name__}: {error}")
    finally:
        finish(report)
    return 0 if completed and report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
