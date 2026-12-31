"""Install one tested runtime bundle and have a small model answer one request.

Runs on Apple silicon macOS. It goes through the same install, probe, and
launch code that mlxctl uses, so a pass says the bundle's lock still works.

    uv run --locked python scripts/test_runtime_bundle.py RUNTIME WORK_DIRECTORY
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import signal
import socket
import struct
import subprocess
import time
import urllib.error
import urllib.request
import zlib
from dataclasses import dataclass
from pathlib import Path

from mlxctl.infrastructure.runtime_supply import (
    RuntimeCatalogue,
    RuntimeLaunchBuilder,
    RuntimeManager,
    SubprocessCommandRunner,
    SubprocessRuntimeProbe,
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
    "mlx_vlm": Model(
        "mlx-community/SmolVLM-256M-Instruct-4bit",
        "69cb5195f414ceb6398c5581254673d2c6c8d0d8",
        reads_images=True,
    ),
    # OptiQ accepts images only for a model that ships its vision sidecar.
    "optiq": Model(
        "mlx-community/Qwen3.5-0.8B-Base-OptiQ-4bit",
        "92beb6776fbc20bd48e92a9b12894b81ad18ebb6",
        reads_images=True,
    ),
}


def solid_green_png(size: int = 224) -> bytes:
    """Encode a solid green square without an imaging dependency."""

    def chunk(kind: bytes, data: bytes) -> bytes:
        body = kind + data
        return struct.pack(">I", len(data)) + body + struct.pack(">I", zlib.crc32(body))

    header = struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0)
    rows = (b"\x00" + b"\x00\xc8\x00" * size) * size
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", header)
        + chunk(b"IDAT", zlib.compress(rows))
        + chunk(b"IEND", b"")
    )


def request_body(model: Model, model_path: str) -> dict[str, object]:
    content: object = "Reply with a short greeting."
    if model.reads_images:
        image = base64.b64encode(solid_green_png()).decode()
        content = [
            {
                "type": "image_url",
                "image_url": {"url": f"data:image/png;base64,{image}"},
            },
            {"type": "text", "text": "What color is this image? Answer in one word."},
        ]
    return {
        "model": model_path,
        "messages": [{"role": "user", "content": content}],
        "max_tokens": 64,
        "temperature": 0,
        "chat_template_kwargs": {"enable_thinking": False},
    }


def check_answer(model: Model, response: dict) -> str:
    """Return the reply, or fail when it does not show that the model worked."""

    message = response["choices"][0]["message"]
    reply = str(message.get("content") or "").strip()
    if not reply:
        raise SystemExit(f"the model returned no reply: {json.dumps(response)}")
    # A server that silently drops the image cannot know the color.
    if model.reads_images and "green" not in reply.lower():
        raise SystemExit(f"the reply does not name the image's color: {reply!r}")
    return reply


def free_port() -> int:
    with socket.socket() as listener:
        listener.bind((HOST, 0))
        return listener.getsockname()[1]


def wait_until_listening(server: subprocess.Popen, port: int) -> None:
    deadline = time.monotonic() + START_TIMEOUT_SECONDS
    while time.monotonic() < deadline:
        if server.poll() is not None:
            raise SystemExit(f"the server exited with status {server.returncode}")
        try:
            with urllib.request.urlopen(f"http://{HOST}:{port}/v1/models", timeout=5):
                return
        except (urllib.error.URLError, OSError):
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


def stop(server: subprocess.Popen) -> None:
    if server.poll() is not None:
        return
    os.killpg(server.pid, signal.SIGTERM)
    try:
        server.wait(timeout=30)
    except subprocess.TimeoutExpired:
        os.killpg(server.pid, signal.SIGKILL)
        server.wait()


def run(runtime: str, work: Path) -> None:
    model = MODELS[runtime]
    work = work.resolve()
    catalogue = RuntimeCatalogue.load_builtin()
    bundle = next(b for b in catalogue.tested_bundles if b.runtime == runtime)
    manager = RuntimeManager(
        catalogue,
        runner=SubprocessCommandRunner(),
        probe=SubprocessRuntimeProbe(),
    )
    installation = manager.install_tested(bundle.bundle_id, work / "runtimes")
    print(f"installed and probed {bundle.bundle_id}", flush=True)

    environment = {**os.environ, "HF_HOME": str(work / "huggingface")}
    download = (
        "from huggingface_hub import snapshot_download; "
        f"print(snapshot_download({model.repository!r}, "
        f"revision={model.revision!r}, token=False))"
    )
    model_path = subprocess.run(
        (str(installation.root / "bin/python"), "-c", download),
        check=True,
        capture_output=True,
        text=True,
        env=environment,
    ).stdout.strip()
    print(f"downloaded {model.repository}@{model.revision}", flush=True)

    port = free_port()
    argv = RuntimeLaunchBuilder(catalogue).build(
        installation, model=model_path, host=HOST, port=port
    )
    log = work / f"{runtime}-server.log"
    with log.open("wb") as output:
        server = subprocess.Popen(
            argv,
            stdout=output,
            stderr=subprocess.STDOUT,
            env={**environment, "HF_HUB_OFFLINE": "1"},
            start_new_session=True,
        )
        try:
            wait_until_listening(server, port)
            response = answer(port, request_body(model, model_path))
            reply = check_answer(model, response)
        finally:
            stop(server)
            print(f"--- server log ---\n{log.read_text(errors='replace')[-20000:]}")
    print(f"PASS {bundle.bundle_id}: the model replied {reply!r}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runtime", choices=sorted(MODELS))
    parser.add_argument("work_directory", type=Path)
    arguments = parser.parse_args()
    run(arguments.runtime, arguments.work_directory)


if __name__ == "__main__":
    main()
