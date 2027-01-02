"""Run guided setup on a Mac as a user does, and record what happens.

It sets up a small model with the installed `mlxctl`, sends one request through
the Gateway, runs setup again, and removes mlxctl's state. On a GitHub-hosted
runner it then sets up once more, kills the Supervisor, and removes everything
again, so that removal has to stop the model process itself. Last, it sets up with
a data folder that holds other files and an install that was cut off, and checks
that removal deletes the second and leaves the first as they were. Every part runs
even if an earlier one failed, and the exit status is 1 if any check failed.

It changes the current user's mlxctl installation, so run it on a spare Mac:

    python3 scripts/run_guided_setup.py RUNTIME RESULTS_DIRECTORY
"""

from __future__ import annotations

import argparse
import hashlib
import http.client
import json
import os
import platform
import re
import shutil
import signal
import socket
import stat
import subprocess
import sys
import tempfile
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path

BUNDLES = (
    Path(__file__).resolve().parents[1] / "src/mlxctl/runtime_definitions/bundles.json"
)

# Small openly licensed models, each pinned to one revision. Setup installs only
# models whose Hugging Face file scan has finished, which leaves out many of the
# small conversions.
MODELS = {
    "mlx_lm": (
        "mlx-community/granite-4.0-350m-4bit",
        "f118e62936e8a845680a4c614997e14d7441f26e",
    ),
    "optiq": (
        "mlx-community/Qwen3.5-0.8B-OptiQ-4bit",
        "3b1584b230cace57814b529694741fefbd82e530",
    ),
}

SERVICE = "small-model"
HOST, PORT = "127.0.0.1", 8766
ENDPOINT = f"http://{HOST}:{PORT}/v1"
LABEL = "io.nisavid.mlxd"
# The plan shows every other step as complete when setup has nothing left to do.
ALWAYS_RUN = ["service.start", "verify.request"]
SETUP_QUESTION = "Reply with a short greeting."
QUESTION = "What is the capital of France? Answer in one word."
STOP_SECONDS = 30
# How long to watch for a restart by launchd, or for the model process to follow
# the killed Supervisor.
SETTLE_SECONDS = 15
DAEMON_ARGUMENTS = "-m mlxctl.entrypoints daemon"
SEEN_TOKENS: set[str] = set()
# What setup fills for every program of this user. Removal leaves these alone.
SHARED_CACHES = (".cache/uv", ".local/share/uv", ".cache/huggingface")
# The runner's own folders, and a large one that nothing here writes to.
NOT_COMPARED = ("work", "actions-runner", "hostedtoolcache", "Library/Android")
# Folders of the system that mlxctl creates its own in, if they are missing.
COMMON_FOLDERS = {
    ".config",
    ".local/share",
    ".local/state",
    "Library/LaunchAgents",
    "Library/Logs",
}
# macOS writes to ~/Library and the temporary folder all the time, so there only
# names like these count.
SETUP_NAMES = re.compile(
    r"mlx|uv|optiq|python|hugging|hf[-_]|pip|nisavid", re.IGNORECASE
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
    title: str
    checks: list[tuple[str, bool, str]] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)
    # The files of this user before the first setup.
    before: set[str] = field(default_factory=set)

    def check(self, name: str, passed: bool, detail: str) -> bool:
        self.checks.append((name, passed, detail))
        print(f"{'PASS' if passed else 'FAIL'} {name}: {detail}", flush=True)
        self.write()
        return passed

    def note(self, text: str) -> None:
        self.notes.append(text)
        print(f"note: {text}", flush=True)
        self.write()

    def write(self) -> None:
        def cell(text: str) -> str:
            return re.sub(r"\s+", " ", text).replace("|", "\\|")[:600]

        lines = [f"## {self.title}", "", "| Check | Result | Observed |"]
        lines.append("| --- | --- | --- |")
        lines += [
            f"| {cell(name)} | {'pass' if passed else '**fail**'} | {cell(detail)} |"
            for name, passed, detail in self.checks
        ]
        lines += ["", *(f"- {cell(note)}" for note in self.notes), ""]
        (self.results / "summary.md").write_text("\n".join(lines))


def home() -> Path:
    return Path.home()


def token() -> str:
    """Return the Gateway token, or nothing when there is none yet."""

    try:
        value = (home() / ".local/state/mlxctl/gateway.token").read_text().strip()
    except OSError:
        return ""
    SEEN_TOKENS.add(value)
    return value


def without_token(text: str) -> str:
    """Leave the Gateway token out of what this run keeps, even once removed."""

    token()
    for value in filter(None, SEEN_TOKENS):
        text = text.replace(value, "[gateway token]")
    return text


def run(argv: list[str], *, answer: str | None = None, timeout: float = 60) -> Command:
    started = time.monotonic()
    process = subprocess.Popen(
        argv,
        stdin=subprocess.PIPE if answer is not None else subprocess.DEVNULL,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        env={**os.environ, "COLUMNS": "160"},
        start_new_session=True,
    )
    status: int | None
    try:
        stdout, stderr = process.communicate(answer, timeout=timeout)
        status = process.returncode
    except subprocess.TimeoutExpired:
        os.killpg(process.pid, signal.SIGKILL)
        stdout, stderr = process.communicate()
        status = None
    return Command(status, stdout, stderr, time.monotonic() - started)


def mlxctl(
    results: Path,
    log: str,
    *arguments: str,
    answer: str | None = None,
    timeout: float = 60,
) -> Command:
    """Run one mlxctl command and keep everything it printed."""

    result = run(["mlxctl", *arguments], answer=answer, timeout=timeout)
    text = without_token(
        f"$ mlxctl {' '.join(arguments)}\n{result.stdout}\n"
        f"--- standard error ---\n{result.stderr}\n--- {result.outcome} ---\n\n"
    )
    with (results / log).open("a") as stream:
        stream.write(text)
    print(f"::group::mlxctl {arguments[0]} ({result.outcome})")
    print(text[-20000:])
    print("::endgroup::", flush=True)
    return result


def as_json(result: Command) -> dict:
    try:
        value = json.loads(result.stdout)
    except ValueError:
        return {}
    return value if isinstance(value, dict) else {}


def failure(result: Command) -> str:
    """Return what a failed command said, in one line."""

    error = as_json(result).get("error")
    if isinstance(error, dict):
        said = str(error.get("message"))
    else:
        said = result.stderr.strip()[-500:]
    return without_token(f"{result.outcome}; {said}" if said else result.outcome)


def setup_arguments(runtime: str) -> list[str]:
    """Return the exact selection that `mlxctl setup --profile expert` needs."""

    bundles = json.loads(BUNDLES.read_text())["bundles"]
    (bundle,) = [item for item in bundles if item["runtime"] == runtime]
    repository, revision = MODELS[runtime]
    selection = {
        "--profile": "expert",
        "--runtime-name": runtime,
        "--runtime-version": bundle["version"],
        "--runtime-lock-digest": f"sha256:{bundle['lock_sha256']}",
        "--model-repository": repository,
        "--model-revision": revision,
        "--trust-grants": "[]",
        "--service-name": SERVICE,
        "--service-options": "{}",
        "--gateway-endpoint": ENDPOINT,
        # This Mac has neither Codex nor Hindsight to configure.
        "--clients": "[]",
        "--client-options": "{}",
    }
    return ["setup", *(part for option in selection.items() for part in option)]


def read_reply(body: bytes) -> tuple[str, str]:
    """Return the text a completion generated, and what to record about it.

    A thinking model can spend all its tokens on reasoning, and then the message
    has no content. Setup accepts the reasoning too, so this does the same.
    """

    try:
        choice = json.loads(body)["choices"][0]
        message = choice["message"]
        texts = [message.get(name) for name in ("content", "reasoning")]
    except (ValueError, LookupError, TypeError, AttributeError) as error:
        said = body.decode(errors="replace")[:500]
        return "", f"unreadable reply ({type(error).__name__}): {said!r}"
    content, reasoning = (
        text.strip() if isinstance(text, str) else "" for text in texts
    )
    if content:
        return content, f"reply {content!r}"
    return reasoning, (
        f"no content; finish_reason {choice.get('finish_reason')!r}, "
        f"message {json.dumps(message, ensure_ascii=False)}"
    )


def ask(question: str) -> tuple[int, str, str]:
    """Send one request through the Gateway.

    Return its status, the text it generated, and what to record about the reply.
    """

    body = {
        "model": SERVICE,
        "messages": [{"role": "user", "content": question}],
        "temperature": 0,
        "max_tokens": 32,
    }
    request = urllib.request.Request(
        f"{ENDPOINT}/chat/completions",
        data=json.dumps(body).encode(),
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {token()}",
        },
    )
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(request, timeout=120) as response:
            status = response.status
            text, record = read_reply(response.read())
    except urllib.error.HTTPError as error:
        status, text = error.code, ""
        record = f"reply {error.read().decode(errors='replace')[:500]!r}"
    except (OSError, http.client.HTTPException) as error:
        status, text, record = 0, "", f"{type(error).__name__}: {error}"
    return status, text, without_token(f"status {status}, {record}")


def service_run(results: Path, log: str) -> dict:
    """Return the current run of the service from `mlxctl status`."""

    services = as_json(mlxctl(results, log, "status", "--json")).get("services")
    for item in services or ():
        if item.get("name") == SERVICE:
            return item.get("run") or {}
    return {}


def digest(path: Path) -> str:
    try:
        return hashlib.sha256(path.read_bytes()).hexdigest()
    except OSError:
        return "missing"


def is_running(pid: object) -> bool:
    if not isinstance(pid, int):
        return False
    return run(["ps", "-p", str(pid), "-o", "pid="]).status == 0


def is_listening(port: object = PORT) -> bool:
    if not isinstance(port, int):
        return False
    with socket.socket() as client:
        client.settimeout(2)
        return client.connect_ex((HOST, port)) == 0


@dataclass(frozen=True)
class Process:
    """One process as `ps` shows it. The start time tells a reused ID apart."""

    pid: int
    uid: int
    parent: int
    started: str
    command: str


def find_process(pid: object) -> Process | None:
    if not isinstance(pid, int):
        return None
    columns = ("uid=", "ppid=", "lstart=", "command=")
    options = [part for column in columns for part in ("-o", column)]
    shown = run(["ps", "-ww", "-p", str(pid), *options])
    fields = shown.stdout.split(None, 7)
    if shown.status != 0 or len(fields) != 8:
        return None
    uid, parent, *started, command = fields
    return Process(pid, int(uid), int(parent), " ".join(started), command.strip())


def describe_process(process: Process | None) -> str:
    if process is None:
        return "no such process"
    return without_token(
        f"pid {process.pid}, parent {process.parent}, started {process.started}: "
        f"{process.command[:300]}"
    )


def launchd_job(results: Path, moment: str) -> tuple[int | None, str]:
    """Return the Supervisor's process ID in launchd, and how the job stands."""

    shown = run(["launchctl", "print", f"gui/{os.getuid()}/{LABEL}"])
    with (results / "launchctl.log").open("a") as stream:
        stream.write(without_token(f"--- {moment} ---\n{shown.stdout}{shown.stderr}\n"))
    if shown.status != 0:
        return None, f"not registered (exit status {shown.status})"
    facts = re.findall(
        r"^\t(state|pid|runs|last exit code|last terminating signal) = (.+?)\s*$",
        shown.stdout,
        re.MULTILINE,
    )
    pid = next((int(value) for key, value in facts if key == "pid"), None)
    return pid, ", ".join(f"{key} = {value}" for key, value in facts)


def describe_mac(report: Report) -> None:
    facts = {
        "macOS": platform.mac_ver()[0],
        "machine": platform.machine(),
        "memory": run(["sysctl", "-n", "hw.memsize"]).stdout.strip() + " bytes",
        "free disk": f"{shutil.disk_usage(home()).free / 1e9:.0f} GB",
        "uv": run(["uv", "--version"]).stdout.strip(),
        "commit": os.environ.get("GITHUB_SHA", "unknown"),
    }
    report.note(", ".join(f"{name}: {value}" for name, value in facts.items()))
    memory = run(["vm_stat"]).stdout
    (report.results / "memory.txt").write_text(memory)


def confirm_setup(
    report: Report, arguments: list[str], *, name: str = "First setup", log: str
) -> bool:
    """Review the plan at the prompt and confirm it, as a user does."""

    result = mlxctl(report.results, log, *arguments, answer="y\n", timeout=15 * 60)
    finished = result.status == 0
    report.check(
        f"{name} finishes",
        finished,
        result.outcome if finished else failure(result),
    )
    if not finished:
        # Setup does not say what the model replied, so ask it the same thing.
        _, _, record = ask(SETUP_QUESTION)
        report.note(f"Asked setup's own question: {record}")
        for command in (
            ["doctor"],
            ["operation", "list"],
            ["service", "logs", SERVICE],
        ):
            mlxctl(report.results, "diagnosis.log", *command, "--plain")
    return finished


def real_request(report: Report) -> None:
    status, text, record = ask(QUESTION)
    report.check(
        "A request through the Gateway gets an answer",
        status == 200 and bool(text),
        f"{QUESTION!r}: {record}",
    )


def second_setup(report: Report, arguments: list[str], finished: bool) -> dict:
    """Run setup again; after a finished one it should have nothing to change."""

    results = report.results
    config = home() / ".config/mlxctl/config.toml"
    before, config_before = service_run(results, "status.log"), digest(config)
    result = mlxctl(
        results, "setup-2.log", *arguments, "--yes", "--json", timeout=10 * 60
    )
    after = service_run(results, "status.log")
    passed = result.status == 0
    report.check(
        "Second setup finishes", passed, result.outcome if passed else failure(result)
    )
    if not finished:
        report.note("The first setup did not finish, so the second had work to do.")
        return after or before
    resource = as_json(result).get("resource")
    steps = resource.get("steps", []) if isinstance(resource, dict) else []
    left = [step["id"] for step in steps if step["state"] != "complete"]
    report.check(
        "Second setup plans only the start and the test request",
        bool(steps) and left == ALWAYS_RUN,
        f"{len(steps)} steps in the plan; still to run: {', '.join(left) or 'none'}",
    )
    report.check(
        "Second setup leaves the configuration alone",
        config_before == digest(config) != "missing",
        f"config.toml sha256 {config_before[:12]} before, {digest(config)[:12]} after",
    )
    same = all(before.get(key) == after.get(key) for key in ("run_id", "pid"))
    report.check(
        "Second setup keeps the running service",
        same and after.get("state") == "ready" and is_running(after.get("pid")),
        f"run {before.get('run_id')} (pid {before.get('pid')}) before, "
        f"{after.get('run_id')} (pid {after.get('pid')}, {after.get('state')}) after",
    )
    return after


def keep_product_files(results: Path, folder: str) -> None:
    """Copy mlxctl's logs and configuration, which removal deletes."""

    sources = sorted((home() / "Library/Logs/mlxctl").glob("*.log*"))
    sources.append(home() / ".config/mlxctl/config.toml")
    target = results / folder
    target.mkdir(exist_ok=True)
    for source in sources:
        if source.is_file():
            text = source.read_text(errors="replace")
            (target / source.name).write_text(without_token(text))


def kill_supervisor(report: Report, service: dict) -> bool:
    """Kill only mlxd. Return whether removal is left to stop the model itself."""

    results = report.results
    model = find_process(service.get("pid"))
    report.note(f"Model process before the kill: {describe_process(model)}")
    pid, job = launchd_job(results, "before the kill")
    supervisor = find_process(pid)
    verified = (
        supervisor is not None
        and supervisor.uid == os.getuid()
        and supervisor.command.endswith(DAEMON_ARGUMENTS)
    )
    if supervisor is None or not verified:
        report.check(
            "The Supervisor is killed",
            False,
            f"not sent: launchd says {job}; {describe_process(supervisor)}",
        )
        return False
    os.kill(supervisor.pid, signal.SIGKILL)
    report.note(f"Sent SIGKILL to the Supervisor: {describe_process(supervisor)}")

    # Watch the whole time, because launchd can delay a restart.
    time.sleep(SETTLE_SECONDS)
    now = find_process(supervisor.pid)
    killed = now is None or now.started != supervisor.started
    restarted, job = launchd_job(results, "after the kill")
    report.check(
        "The Supervisor is killed",
        killed,
        f"{SETTLE_SECONDS} s later, {describe_process(now)}; launchd says {job}",
    )
    if killed:
        report.note(
            f"launchd restarted the Supervisor as pid {restarted}, so it may stop "
            "the model during removal"
            if restarted is not None
            else "launchd did not restart the Supervisor"
        )
    left = find_process(service.get("pid"))
    survived = model is not None and left is not None and left.started == model.started
    report.check(
        "The model process outlives the killed Supervisor",
        survived,
        describe_process(left)
        + ("" if survived else "; removal has no surviving model process to stop"),
    )
    return killed and survived and restarted is None


def user_files() -> set[str]:
    """Return every file, link and empty folder in this user's home folder.

    Entries directly in the temporary folder are included with their full path.
    """

    top = home()
    found = {str(path) for path in Path(tempfile.gettempdir()).iterdir()}
    for folder, folders, files in os.walk(top):
        here = Path(folder).relative_to(top)
        links = [name for name in folders if (top / here / name).is_symlink()]
        if not folders and not files:
            found.add(str(here))
        found.update(str(here / name) for name in (*files, *links))
        folders[:] = [name for name in folders if str(here / name) not in NOT_COMPARED]
    return found


def check_leftovers(report: Report, suffix: str, *, apart_from: str = "") -> None:
    """Compare this user's files with those from before the first setup."""

    shared: dict[str, int] = {}
    left, unrelated = [], []
    for name in sorted(user_files() - report.before - COMMON_FOLDERS):
        cache = next(
            (item for item in SHARED_CACHES if f"{name}/".startswith(f"{item}/")), None
        )
        if cache is not None:
            shared[cache] = shared.get(cache, 0) + 1
        elif apart_from and f"{name}/".startswith(f"{apart_from}/"):
            continue
        elif name.startswith(("/", "Library/")) and not SETUP_NAMES.search(name):
            unrelated.append(name)
        else:
            left.append(name)
    report.check(
        f"Setup left nothing else behind{suffix}",
        not left,
        f"{len(left)} new: {', '.join(left[:10])}" if left else "no other new files",
    )
    caches = ", ".join(f"~/{name} ({count} files)" for name, count in shared.items())
    report.note(f"New in shared caches{suffix}: {caches or 'nothing'}")
    if unrelated:
        report.note(
            f"New files of macOS or other programs{suffix}, {len(unrelated)}: "
            f"{', '.join(unrelated[:10])}"
        )


def describe_tree(top: Path) -> dict[str, str]:
    """Describe every entry in a folder by its type, mode, time, and content."""

    tree = {}
    for path in sorted(top.rglob("*")):
        status = path.lstat()
        mode = f"{stat.filemode(status.st_mode)}"
        if path.is_symlink():
            entry = f"{mode} -> {path.readlink()}"
        elif path.is_dir():
            entry = mode
        else:
            entry = f"{mode} {status.st_mtime_ns} {digest(path)}"
        tree[str(path.relative_to(top))] = entry
    return tree


def remove(
    report: Report,
    service: dict,
    *,
    orphaned: bool = False,
    suffix: str = "",
    shared_data: Path | None = None,
) -> dict:
    """Remove mlxctl's state, and look at the Mac without running mlxctl again.

    `orphaned` says that no Supervisor is left to stop the model process.
    `shared_data` is a data folder that also holds other files. Return the result
    of the removal, if it was asked for as JSON.
    """

    plist = home() / f"Library/LaunchAgents/{LABEL}.plist"
    plist_before = digest(plist)
    pid, upstream = service.get("pid"), service.get("upstream_port")
    if suffix:
        # The plan was confirmed at the prompt the first time. Now keep the result.
        options, answer = ("--yes", "--json"), None
    else:
        options, answer = (), "y\n"
    result = mlxctl(
        report.results, "remove.log", "remove", *options, answer=answer, timeout=3 * 60
    )
    passed = result.status == 0
    report.check(
        f"Removal finishes{suffix}",
        passed,
        result.outcome if passed else failure(result),
    )
    resource = as_json(result).get("resource")
    resource = resource if isinstance(resource, dict) else {}
    if shared_data is None:
        if suffix:
            said = {key: resource.get(key) for key in ("stays", "kept")}
            nothing = said["stays"] == [] and not said["kept"]
        else:
            said = [
                line
                for line in result.stdout.splitlines()
                if line in {"Stays:", "Kept:"}
            ]
            nothing = not said
        report.check(
            f"Removal says that nothing stays{suffix}",
            passed and nothing,
            f"reported: {json.dumps(said)}",
        )
    if orphaned:
        stopped: object = as_json(result)
        for key in ("resource", "results", "service.stop", SERVICE):
            stopped = stopped.get(key) if isinstance(stopped, dict) else None
        report.check(
            "Removal itself stops the surviving model process",
            isinstance(stopped, dict) and stopped.get("already_stopped") is False,
            f"result of the service.stop step: {json.dumps(stopped)}",
        )

    # The processes may take a moment to exit after the command returns.
    waiting = time.monotonic()
    while (is_running(pid) or is_listening() or is_listening(upstream)) and (
        time.monotonic() - waiting < STOP_SECONDS
    ):
        time.sleep(1)
    waited = time.monotonic() - waiting
    supervisor = run(["launchctl", "print", f"gui/{os.getuid()}/{LABEL}"])
    report.check(
        f"Removal unregisters the Supervisor{suffix}",
        supervisor.status not in {0, None},
        f"launchctl print: exit status {supervisor.status}",
    )
    known = isinstance(pid, int) and isinstance(upstream, int)
    model_runs = is_running(pid)
    gateway_open, upstream_open = is_listening(), is_listening(upstream)
    detail = (
        f"{waited:.0f} s after removal, model process {pid}: "
        f"{'running' if model_runs else 'not running'}; "
        f"Gateway port {PORT}: {'open' if gateway_open else 'closed'}; "
        f"model port {upstream}: {'open' if upstream_open else 'closed'}"
    )
    if not known:
        detail += "; the model's process ID or port was not recorded before removal"
    if model_runs:
        detail += f"; {describe_process(find_process(pid))}"
    report.check(
        f"Removal stops the model and the Gateway{suffix}",
        known and not model_runs and not gateway_open and not upstream_open,
        detail,
    )
    owned = (".config", ".local/state", ".local/share", "Library/Logs")
    left = []
    for name in owned:
        folder = home() / name / "mlxctl"
        if os.path.lexists(folder):
            inside = [str(path.relative_to(folder)) for path in folder.rglob("*")]
            left.append(f"~/{name}/mlxctl with {inside[:5] or 'nothing in it'}")
    report.check(
        f"Removal deletes mlxctl's folders{suffix}",
        not left,
        ", ".join(left) or "none are left",
    )
    plist_left = os.path.lexists(plist)
    report.check(
        f"Removal deletes the LaunchAgent file{suffix}",
        plist_before != "missing" and not plist_left,
        f"sha256 {plist_before[:12]} before, "
        f"{digest(plist)[:12] if plist_left else 'absent'} after",
    )
    models = home() / ".cache/huggingface/hub"
    kept = [path.name for path in models.glob("models--*")]
    report.note(
        f"Models kept in the Hugging Face cache{suffix}: {', '.join(kept) or 'none'}"
    )
    shared = str(shared_data.relative_to(home())) if shared_data else ""
    check_leftovers(report, suffix, apart_from=shared)
    return resource


def remove_without_supervisor(report: Report, arguments: list[str]) -> None:
    """Set up once more, kill the Supervisor, and remove what is left."""

    if os.environ.get("RUNNER_ENVIRONMENT") != "github-hosted":
        report.note("Not on a GitHub-hosted runner, so the Supervisor is not killed.")
        return
    confirm_setup(report, arguments, name="Setup after removal", log="setup-3.log")
    service = service_run(report.results, "status.log")
    orphaned = kill_supervisor(report, service)
    keep_product_files(report.results, "mlxctl-files-killed")
    remove(
        report, service, orphaned=orphaned, suffix=" after the Supervisor was killed"
    )


def fill_shared_folder(shared: Path) -> dict[str, str]:
    """Put other files in a data folder, also where mlxctl keeps its runtimes."""

    files = {
        "notes.txt": b"Not mlxctl's.\n",
        ".settings": b"",
        "photos/2026/picture.raw": os.urandom(300_000),
        "runtimes/other-tool/bin/tool": b"#!/bin/sh\nexit 0\n",
        "runtimes/other-tool/pyvenv.cfg": b"home = /usr/bin\n",
        # Almost the name of an install that was cut off.
        "runtimes/.other-tool.staging-notes/plan.txt": b"Keep this.\n",
    }
    for name, content in files.items():
        path = shared / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(content)
    (shared / "runtimes/other-tool/bin/tool").chmod(0o755)
    (shared / "latest").symlink_to("photos/2026")
    return describe_tree(shared)


def remove_from_shared_folder(
    report: Report, runtime: str, arguments: list[str]
) -> None:
    """Set up in a folder with other files, and remove only what mlxctl made."""

    if os.environ.get("RUNNER_ENVIRONMENT") != "github-hosted":
        report.note("Not on a GitHub-hosted runner, so no shared folder is tried.")
        return
    suffix = " from a shared data folder"
    shared = home() / "shared-data"
    others = fill_shared_folder(shared)

    # Leave what an interrupted install leaves: the environment that mlxctl's own
    # uv command makes, whose Python is a link out of the folder.
    bundles = json.loads(BUNDLES.read_text())["bundles"]
    (bundle,) = [item for item in bundles if item["runtime"] == runtime]
    name = bundle["bundle_id"]
    unfinished = shared / "runtimes" / f".{name}.staging-{os.urandom(16).hex()}"
    made = run(
        ["uv", "venv", "--relocatable", "--python", bundle["python"], str(unfinished)],
        timeout=300,
    )
    base_python = (unfinished / "bin/python").resolve()
    python_before = digest(base_python)
    report.check(
        "An install that was cut off is in place",
        made.status == 0
        and not base_python.is_relative_to(shared)
        and python_before != "missing",
        f"{unfinished.name}, {made.outcome}; its Python is {base_python}",
    )

    # mlxd installs runtimes, and launchd starts it without this environment.
    variable = "MLXCTL_DATA_DIR"
    os.environ[variable] = str(shared)
    told = run(["launchctl", "setenv", variable, str(shared)])
    report.note(f"launchctl setenv {variable}: {told.outcome}")
    try:
        confirm_setup(
            report, arguments, name="Setup in a shared data folder", log="setup-4.log"
        )
        service = service_run(report.results, "status.log")
        installed = shared / "runtimes" / name
        report.check(
            "Setup installs the runtime in the shared folder, beside the unfinished one",
            installed.is_dir() and unfinished.is_dir(),
            f"in runtimes/: {', '.join(sorted(os.listdir(shared / 'runtimes')))}",
        )
        keep_product_files(report.results, "mlxctl-files-shared")
        resource = remove(report, service, suffix=suffix, shared_data=shared)
    finally:
        run(["launchctl", "unsetenv", variable])
        del os.environ[variable]

    report.check(
        "Removal deletes the install that was cut off, and not the Python it links to",
        not os.path.lexists(unfinished) and digest(base_python) == python_before,
        f"{unfinished.name}: {'left' if os.path.lexists(unfinished) else 'gone'}; "
        f"base Python sha256 {python_before[:12]} before, "
        f"{digest(base_python)[:12]} after",
    )
    after = describe_tree(shared)
    # mlxctl sets this folder to mode 0700, and its documentation says so.
    changed = sorted(
        path
        for path in others.keys() | after.keys()
        if path != "runtimes" and others.get(path) != after.get(path)
    )
    report.check(
        "Removal leaves every other file as it was",
        not changed and "runtimes" in after,
        f"{len(others)} entries before, {len(after)} after; "
        f"different: {', '.join(changed[:10]) or 'none'}",
    )
    said: dict[str, set[str]] = {}
    for row in resource.get("stays") or ():
        said.setdefault(row["folder"], set()).update(row["names"])
    expected = {
        str(folder): set(os.listdir(folder)) for folder in (shared, shared / "runtimes")
    }
    report.check(
        "Removal names what stays in the shared folder",
        said == expected,
        "; ".join(f"{key}: {', '.join(sorted(names))}" for key, names in said.items())
        or "nothing named",
    )


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", choices=sorted(MODELS))
    parser.add_argument("results", type=Path)
    chosen = parser.parse_args()
    results = chosen.results.resolve()
    results.mkdir(parents=True, exist_ok=True)
    repository, revision = MODELS[chosen.runtime]
    report = Report(results, f"Guided setup with {chosen.runtime}")
    report.note(f"Model: {repository} at {revision}")
    describe_mac(report)
    report.before = user_files()

    arguments = setup_arguments(chosen.runtime)
    finished = confirm_setup(report, arguments, log="setup-1.log")
    real_request(report)
    service = second_setup(report, arguments, finished)
    keep_product_files(results, "mlxctl-files")
    remove(report, service)
    remove_without_supervisor(report, arguments)
    remove_from_shared_folder(report, chosen.runtime, arguments)
    return 0 if all(passed for _, passed, _ in report.checks) else 1


if __name__ == "__main__":
    sys.exit(main())
