"""Install one tested runtime bundle and have a small model answer.

Runs on Apple silicon macOS. It installs, probes, and launches the runtime with
the same code that mlxctl uses, so a pass says the bundle's lock still works.

    uv run --locked python scripts/test_runtime_bundle.py RUNTIME WORK_DIRECTORY
"""

from __future__ import annotations

import argparse
import base64
import json
import re
import struct
import time
import urllib.error
import urllib.request
import zlib
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path

from huggingface_hub import snapshot_download

from mlxctl.infrastructure.runtime_supply import (
    RuntimeCatalogue,
    RuntimeLaunchBuilder,
    RuntimeManager,
    SubprocessCommandRunner,
    SubprocessRuntimeProbe,
)
from mlxctl.infrastructure.supervisor_v1 import ManagedProcess
from mlxctl.infrastructure.system_adapters import (
    MacOSProcessLauncher,
    MacOSProcessProbe,
)

HOST = "127.0.0.1"
START_TIMEOUT_SECONDS = 300
REQUEST_TIMEOUT_SECONDS = 300


@dataclass(frozen=True)
class Model:
    """An openly licensed model pinned to one revision."""

    repository: str
    revision: str
    reads_images: bool


MODELS = {
    "mlx_lm": Model(
        "mlx-community/SmolLM2-135M-Instruct",
        "422de227b90002f443a21a58b1087f6ee7632731",
        reads_images=False,
    ),
    # OptiQ accepts images only for a model that ships its vision sidecar.
    "optiq": Model(
        "mlx-community/Qwen3.5-0.8B-OptiQ-4bit",
        "3b1584b230cace57814b529694741fefbd82e530",
        reads_images=True,
    ),
}

# Locks that this test leaves out, which count as untested. The exemption holds
# for these exact bytes only, so a change to the lock fails the test.
# mlx_vlm: on the hosted runner its server crashes on the first image request and
# the request hangs. The update that fixes it puts mlx_vlm back here in MODELS
# and in the workflow matrix. https://github.com/nisavid/systools/issues/67
LEFT_OUT = {
    "mlx_vlm": "b8140beefd3cdf3094f657b5e6419fa6ff63ccfe04b643f14d833eaf5e0dc6c4",
}

# Two colors, so that a server which drops the image cannot pass by guessing.
COLORS = {"green": b"\x00\xc8\x00", "blue": b"\x00\x00\xe0"}


def solid_png(pixel: bytes, size: int = 224) -> bytes:
    """Encode a one-color square without an imaging dependency."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    rows = (b"\x00" + pixel * size) * size
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def request_body(model_path: str, content: object) -> dict[str, object]:
    return {
        "model": model_path,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 64,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def questions(model: Model) -> list[tuple[object, str, tuple[str, ...]]]:
    """Return each prompt, the word its reply needs, and the words it must not."""

    if not model.reads_images:
        return [("What is the capital of France? Answer in one word.", "paris", ())]
    asked: list[tuple[object, str, tuple[str, ...]]] = []
    for color, pixel in COLORS.items():
        image = base64.b64encode(solid_png(pixel)).decode()
        content = [
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{image}"},
            },
            {"type": "text", "text": "What color is this image? Answer in one word."},
        ]
        asked.append((content, color, tuple(c for c in COLORS if c != color)))
    return asked


def check_answer(response: dict, expected: str, rejected: tuple[str, ...]) -> str:
    """Return the reply, or fail when it does not show that the model worked."""

    message = response["choices"][0]["message"]
    reply = str(message.get("content") or "").strip()
    words = set(re.findall(r"[a-z]+", reply.lower()))
    if expected not in words or words & set(rejected):
        raise SystemExit(f"expected {expected!r}, got: {json.dumps(response)}")
    return reply


def wait_until_listening(server: ManagedProcess, port: int) -> None:
    probe = MacOSProcessProbe()
    deadline = time.monotonic() + START_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        status = server.poll()
        if status is not None:
            raise SystemExit(f"the server exited with status {status}")
        if probe.is_ready(f"http://{HOST}:{port}", 5):
            return
        time.sleep(2)
    raise SystemExit("the server did not start listening in time")


def answer(port: int, body: dict[str, object]) -> dict:
    request = urllib.request.Request(
        f"http://{HOST}:{port}/v1/chat/completions",
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    try:
        with urllib.request.urlopen(request, timeout=REQUEST_TIMEOUT_SECONDS) as reply:
            return json.load(reply)
    except urllib.error.HTTPError as error:
        detail = error.read().decode(errors="replace")[:2000]
        raise SystemExit(f"the request failed with {error.code}: {detail}") from error


def stop(server: ManagedProcess) -> None:
    if server.poll() is None:
        server.terminate()
    # Waiting also drains the log of a server that has already exited.
    try:
        server.wait(30)
    except TimeoutError:
        server.kill()
        server.wait(30)


def run(runtime: str, work: Path) -> None:
    model = MODELS[runtime]
    work = work.resolve()
    catalogue = RuntimeCatalogue.load_builtin()
    named = {b.runtime for b in catalogue.tested_bundles}
    if named != set(MODELS) | set(LEFT_OUT) or set(MODELS) & set(LEFT_OUT):
        raise SystemExit("bundles.json and this script name different runtimes")
    excused = [
        (b.runtime, sha256(Path(b.lock_path).read_bytes()).hexdigest())
        for b in catalogue.tested_bundles
        if b.runtime in LEFT_OUT
    ]
    if sorted(excused) != sorted(LEFT_OUT.items()):
        raise SystemExit("a left-out lock changed: put its runtime back into the test")
    # One bundle per runtime; a second one would otherwise go untested.
    (bundle,) = [b for b in catalogue.tested_bundles if b.runtime == runtime]
    manager = RuntimeManager(
        catalogue,
        runner=SubprocessCommandRunner(),
        probe=SubprocessRuntimeProbe(),
    )
    installation = manager.install_tested(bundle.bundle_id, work / "runtimes")
    print(f"installed and probed {bundle.bundle_id}", flush=True)

    hub_home = work / "huggingface"
    model_path = snapshot_download(
        model.repository,
        revision=model.revision,
        cache_dir=hub_home / "hub",
        token=False,
    )
    print(f"downloaded {model.repository}@{model.revision}", flush=True)

    launcher = MacOSProcessLauncher(log_dir=work / "logs")
    port = launcher.allocate_loopback_port(HOST)
    argv = RuntimeLaunchBuilder(catalogue).build(
        installation, model=model_path, host=HOST, port=port
    )
    server = launcher.launch(
        argv,
        {
            "HF_HOME": str(hub_home),
            "HF_HUB_OFFLINE": "1",
            "MLXCTL_SERVICE_NAME": runtime,
        },
    )
    replies = []
    try:
        wait_until_listening(server, port)
        for content, expected, rejected in questions(model):
            response = answer(port, request_body(model_path, content))
            replies.append(check_answer(response, expected, rejected))
    finally:
        try:
            stop(server)
        finally:
            log = work / "logs" / f"{runtime}.log"
            print(f"--- server log ---\n{log.read_text(errors='replace')[-20000:]}")
    print(f"PASS {bundle.bundle_id}: the model replied {replies!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", choices=sorted(MODELS))
    parser.add_argument("work_directory", type=Path)
    arguments = parser.parse_args()
    run(arguments.runtime, arguments.work_directory)


if __name__ == "__main__":
    main()
