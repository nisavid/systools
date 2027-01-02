#!/usr/bin/env python3
"""Check whether `optiq serve` applies each request's own LoRA adapter.

The script makes two tiny models with random weights, a word-level tokenizer
and two LoRA adapters, then starts `optiq serve` with both adapters and runs
three cases:

  A  two requests at the same time, one with an adapter and one without
  B  requests one after the other that share the beginning of their prompt
     and choose different adapters
  C  expert streaming (`--stream-experts`) with adapters

The expected answer of every request is the answer to the same request when it
is the only one sent to a freshly started server. All requests use
temperature 0. Nothing is downloaded.

The results go to standard output, to <out>/summary.md and <out>/results.json,
and to $GITHUB_STEP_SUMMARY when it is set. The files are written again after
every case. Server logs are in <out>/logs.
The exit status is 0 whatever the cases show; it is not 0 only when the script
itself fails.
"""

from __future__ import annotations

import argparse
import http.client
import importlib.metadata
import json
import os
import platform
import re
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path

START_TIMEOUT = 180  # seconds for a server to start listening
REQUEST_TIMEOUT = 180  # seconds for one request, in total
STOP_TIMEOUT = 20  # seconds for a server to exit

FIELDS = ("adapters", "adapter")  # the request fields that select an adapter
LAYERS = 3
ADAPTERS = {"alpha": 11, "beta": 12}  # name: random seed

SHORT_PROMPT = "w5 w17 w99 w42 w7"
LONG_PROMPT = "w201 w202 w203"
WARM_UP_PROMPT = "w250"
SHORT_TOKENS = 12
LONG_TOKENS = 1500
# The second request of case A is sent once this many pieces of the first
# answer have arrived, so the two are sure to overlap.
PIECES_BEFORE_SECOND = 10

SHARED_BEGINNING = " ".join(f"w{n}" for n in range(20, 50))
TURNS = [  # case B: one request after the other on one server
    (f"{SHARED_BEGINNING} w101 w102", None),
    (f"{SHARED_BEGINNING} w103 w104", "alpha"),
    (f"{SHARED_BEGINNING} w105 w106", "beta"),
    (f"{SHARED_BEGINNING} w107 w108", None),
]

REPRODUCED = "reproduced"
NOT_REPRODUCED = "not reproduced"
INCONCLUSIVE = "inconclusive"


class ServerProblem(Exception):
    """The server did not start, or a request did not get an answer."""


def say(text: str) -> None:
    print(text, flush=True)


# ---------------------------------------------------------------------------
# Models, tokenizer and adapters
# ---------------------------------------------------------------------------


def make_models(out: Path) -> tuple[Path, Path, list[Path]]:
    """Write a dense model, a mixture-of-experts model and two adapters."""
    import mlx.core as mx
    import mlx.nn as nn
    from mlx.utils import tree_map
    from mlx_lm.models import llama, qwen3_moe
    from mlx_lm.utils import save_model
    from tokenizers import Tokenizer, models, pre_tokenizers
    from transformers import PreTrainedTokenizerFast

    common = {
        "hidden_size": 64,
        "num_hidden_layers": LAYERS,
        "intermediate_size": 128,
        "num_attention_heads": 4,
        "num_key_value_heads": 4,
        "head_dim": 16,
        "rms_norm_eps": 1e-5,
        "vocab_size": 256,
        "rope_theta": 10000.0,
        "max_position_embeddings": 65536,
        "tie_word_embeddings": True,
    }
    experts = {
        "num_experts": 8,
        "num_experts_per_tok": 2,
        "decoder_sparse_step": 1,
        "mlp_only_layers": [],
        "moe_intermediate_size": 128,
        "norm_topk_prob": True,
    }
    words = ["<eos>", "<unk>"] + [f"w{n}" for n in range(2, 256)]

    def write(name: str, module, config: dict, seed: int, quantize: bool) -> Path:
        folder = out / name
        folder.mkdir(parents=True)
        mx.random.seed(seed)
        model = module.Model(module.ModelArgs.from_dict(config))
        # Larger weights spread the scores of the tokens, which should make near
        # ties rare; the controls check that batching and a reused prompt do not
        # change the answers by themselves. A zero row for token 0 is there to
        # keep the model from ending early.
        model.update(tree_map(lambda w: w * 3 if w.ndim > 1 else w, model.parameters()))
        table = mx.array(model.model.embed_tokens.weight)
        table[0] = 0
        model.model.embed_tokens.weight = table
        if quantize:  # expert streaming needs quantized experts
            group_size, bits = 32, 4
            nn.quantize(
                model,
                group_size=group_size,
                bits=bits,
                class_predicate=lambda path, m: (
                    hasattr(m, "to_quantized") and "switch_mlp" in path
                ),
            )
            config["quantization"] = {"group_size": group_size, "bits": bits}
        mx.eval(model.parameters())
        save_model(folder, model)
        config["eos_token_id"] = 0
        (folder / "config.json").write_text(json.dumps(config, indent=2))

        tokenizer = Tokenizer(
            models.WordLevel({w: i for i, w in enumerate(words)}, unk_token="<unk>")
        )
        tokenizer.pre_tokenizer = pre_tokenizers.WhitespaceSplit()
        fast = PreTrainedTokenizerFast(
            tokenizer_object=tokenizer, eos_token="<eos>", unk_token="<unk>"
        )
        fast.chat_template = "{% for m in messages %}{{ m['content'] }} {% endfor %}"
        fast.save_pretrained(folder)
        return folder

    dense = write(
        "tiny-dense", llama, {"model_type": "llama", **common}, 1, quantize=False
    )
    moe = write(
        "tiny-moe",
        qwen3_moe,
        {"model_type": "qwen3_moe", **common, **experts},
        2,
        quantize=True,
    )

    rank, size = 4, common["hidden_size"]
    adapters = []
    for name, seed in ADAPTERS.items():
        folder = out / name
        folder.mkdir()
        mx.random.seed(seed)
        weights = {}
        for layer in range(LAYERS):
            for target in ("q_proj", "v_proj"):
                key = f"model.layers.{layer}.self_attn.{target}"
                weights[f"{key}.lora_a"] = mx.random.normal((size, rank)) / 8
                weights[f"{key}.lora_b"] = mx.random.normal((rank, size)) / 8
        mx.save_safetensors(str(folder / "adapters.safetensors"), weights)
        (folder / "adapter_config.json").write_text(
            json.dumps(
                {
                    "fine_tune_type": "lora",
                    "num_layers": LAYERS,
                    "lora_parameters": {"rank": rank, "scale": 8.0, "dropout": 0.0},
                },
                indent=2,
            )
        )
        adapters.append(folder)
    return dense, moe, adapters


# ---------------------------------------------------------------------------
# Server and requests
# ---------------------------------------------------------------------------


@dataclass
class Answer:
    tokens: list[str]
    sent: float
    first: float
    done: float
    cached_tokens: int | None


class Lab:
    """Starts servers and keeps the answers of single requests."""

    def __init__(self, out: Path, send_model: bool) -> None:
        self.out, self.send_model = out, send_model
        self.logs = out / "logs"
        self.logs.mkdir(parents=True)
        self.dense, self.moe, self.adapters = make_models(out / "models")
        self.count = 0
        self.alone_answers: dict[tuple, Answer] = {}
        # The option took no value before it became auto|on|off.
        shown = subprocess.run(
            [sys.executable, "-m", "optiq.cli", "serve", "--help"],
            env=self.environment(),
            capture_output=True,
            text=True,
            timeout=START_TIMEOUT,
            check=True,
        ).stdout
        if re.search(r"--stream-experts\s+\[", shown):
            self.stream_on = ["--stream-experts", "on"]
            self.stream_off = ["--stream-experts", "off"]
        else:
            self.stream_on = ["--stream-experts"]
            self.stream_off = ["--no-stream-experts"]

    def environment(self) -> dict[str, str]:
        """Keep the user's own settings and caches out of the servers."""
        env = dict(os.environ)
        for name in list(env):
            if name.startswith("OPTIQ_"):
                del env[name]
        env.update(
            OPTIQ_HOME=str(self.out / "optiq-home"),
            HF_HOME=str(self.out / "hf-home"),
            HF_HUB_OFFLINE="1",
            PYTHONUNBUFFERED="1",
            COLUMNS="200",
        )
        return env

    def server(self, label: str, model: Path | None = None, stream: bool = False):
        self.count += 1
        return Server(
            self,
            self.logs / f"{self.count:02d}-{label}.log",
            model or self.dense,
            self.stream_on if stream else self.stream_off,
        )

    def alone(self, prompt: str, tokens: int, choice: str | None, field_name: str):
        """The answer to this request as the only one on a fresh server."""
        key = (prompt, tokens, choice, field_name if choice else None)
        if key not in self.alone_answers:
            label = f"alone-{field_name}-{choice}" if choice else "alone-no-adapter"
            with self.server(label) as server:
                self.alone_answers[key] = server.ask(prompt, tokens, choice, field_name)
        return self.alone_answers[key]


class Server:
    def __init__(self, lab: Lab, log: Path, model: Path, stream: list[str]) -> None:
        self.lab, self.log, self.model = lab, log, model
        with socket.socket() as sock:
            sock.bind(("127.0.0.1", 0))
            self.port = sock.getsockname()[1]
        self.command = [
            sys.executable, "-m", "optiq.cli", "serve",
            "--model", str(model),
            "--host", "127.0.0.1",
            "--port", str(self.port),
            *stream,
        ]  # fmt: skip
        for folder in lab.adapters:
            self.command += ["--adapter", str(folder)]

    def __enter__(self) -> Server:
        say(f"  server: {self.log.name}")
        with self.log.open("w") as log:
            log.write("$ " + " ".join(self.command) + "\n")
            log.flush()
            self.process = subprocess.Popen(
                self.command,
                env=self.lab.environment(),
                stdin=subprocess.DEVNULL,
                stdout=log,
                stderr=subprocess.STDOUT,
                start_new_session=True,
            )
        try:
            deadline = time.monotonic() + START_TIMEOUT
            while True:
                if self.process.poll() is not None:
                    raise ServerProblem(
                        f"the server exited with status {self.process.returncode} "
                        f"while starting (see {self.log.name})"
                    )
                try:
                    if self.get("/health")[0] == 200:
                        return self
                except (OSError, http.client.HTTPException):
                    pass
                if time.monotonic() > deadline:
                    raise ServerProblem(
                        f"the server was not ready after {START_TIMEOUT} s "
                        f"(see {self.log.name})"
                    )
                time.sleep(0.2)
        except BaseException:
            self.stop()
            raise

    def __exit__(self, *_: object) -> None:
        self.stop()

    def stop(self) -> None:
        for sig in (signal.SIGTERM, signal.SIGKILL):
            if self.process.poll() is not None:
                return
            try:
                os.killpg(self.process.pid, sig)
            except (ProcessLookupError, PermissionError):
                # It has just exited. macOS reports a group that holds only an
                # exited process as PermissionError.
                pass
            try:
                self.process.wait(STOP_TIMEOUT)
                return
            except subprocess.TimeoutExpired:
                continue
        raise RuntimeError("a server could not be stopped")

    def get(self, path: str) -> tuple[int, bytes]:
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=5)
        try:
            connection.request("GET", path)
            response = connection.getresponse()
            return response.status, response.read()
        finally:
            connection.close()

    def mounted_layers(self) -> dict[str, int]:
        try:
            status, body = self.get("/v1/adapters")
            if status != 200:
                raise ServerProblem(f"GET /v1/adapters answered {status}")
            return {a["id"]: a["mounted_layers"] for a in json.loads(body)["data"]}
        except (OSError, http.client.HTTPException, ValueError, KeyError) as error:
            raise ServerProblem(f"GET /v1/adapters failed: {error!r}") from error

    def normal_loads(self) -> int:
        """How often the server loaded the model and mounted the adapters."""
        log = self.log.read_text(errors="replace")
        return log.count("[optiq.adapters] mounted 'alpha' on")

    def ask(
        self,
        prompt: str,
        tokens: int,
        choice: str | None,
        field_name: str,
        under_way: threading.Event | None = None,
    ) -> Answer:
        """Send one streamed chat request and return the whole answer."""
        body: dict = {
            "messages": [{"role": "user", "content": prompt}],
            "max_tokens": tokens,
            "temperature": 0,
            "stream": True,
            "stream_options": {"include_usage": True},
        }
        if self.lab.send_model:
            body["model"] = str(self.model)
        if choice:
            body[field_name] = choice
        sent = time.monotonic()
        first, text, pieces, cached, finished = None, "", 0, None, False
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=120)
        try:
            connection.request(
                "POST",
                "/v1/chat/completions",
                json.dumps(body),
                {"Content-Type": "application/json"},
            )
            response = connection.getresponse()
            if response.status != 200:
                raise ServerProblem(
                    f"a request was answered with HTTP {response.status}: "
                    f"{response.read(500).decode(errors='replace')}"
                )
            while line := response.readline():
                if time.monotonic() - sent > REQUEST_TIMEOUT:
                    raise ServerProblem(f"no whole answer after {REQUEST_TIMEOUT} s")
                if not line.startswith(b"data:"):
                    continue
                data = line[5:].strip()
                if data == b"[DONE]":
                    finished = True
                    break
                event = json.loads(data)
                if event.get("error"):
                    raise ServerProblem(f"the server sent an error: {event['error']}")
                details = (event.get("usage") or {}).get("prompt_tokens_details")
                if details:
                    cached = details.get("cached_tokens")
                for part in event.get("choices", []):
                    piece = (part.get("delta") or {}).get("content")
                    if piece:
                        first = first or time.monotonic()
                        text += piece
                        pieces += 1
                        if under_way and pieces >= PIECES_BEFORE_SECOND:
                            under_way.set()
        except (OSError, http.client.HTTPException, ValueError) as error:
            raise ServerProblem(
                f"a request failed: {error!r} (see {self.log.name})"
            ) from error
        finally:
            connection.close()
        if not finished or first is None:
            raise ServerProblem(f"an answer was cut off (see {self.log.name})")
        return Answer(text.split(), sent, first, time.monotonic(), cached)

    def ask_two(self, first_request: tuple, second_request: tuple):
        """Send the second request while the first is being answered."""
        under_way = threading.Event()
        answers: list = [None]

        def run() -> None:
            try:
                answers[0] = self.ask(*first_request, under_way=under_way)
            except Exception as error:  # noqa: BLE001 - raised again below
                answers[0] = error
            finally:
                under_way.set()

        thread = threading.Thread(target=run, daemon=True)
        thread.start()
        if not under_way.wait(REQUEST_TIMEOUT):
            raise ServerProblem("the first request did not get under way")
        second = self.ask(*second_request)
        thread.join(REQUEST_TIMEOUT)
        if thread.is_alive():
            raise ServerProblem("the first request did not finish")
        if isinstance(answers[0], Exception):
            raise answers[0]
        return answers[0], second


# ---------------------------------------------------------------------------
# Cases
# ---------------------------------------------------------------------------


@dataclass
class Row:
    request: str
    expected: list[str]
    observed: list[str]
    note: str = ""

    @property
    def same(self) -> bool:
        return self.expected == self.observed


@dataclass
class Result:
    case: str
    field: str
    verdict: str = INCONCLUSIVE
    reason: str = ""
    controls: list[tuple[str, bool]] = field(default_factory=list)
    rows: list[Row] = field(default_factory=list)
    facts: list[str] = field(default_factory=list)

    def control(self, text: str, passed: bool) -> None:
        self.controls.append((text, passed))

    def controls_passed(self) -> bool:
        failed = [text for text, passed in self.controls if not passed]
        if failed:
            self.verdict = INCONCLUSIVE
            self.reason = "control failed: " + "; ".join(failed)
        return not failed


def first_difference(one: list[str], other: list[str]) -> int:
    pairs = enumerate(zip(one, other))
    return next((i for i, (a, b) in pairs if a != b), min(len(one), len(other)))


def looks_like(
    answer: list[str], expected: list[str], known: dict[str, list[str]]
) -> str:
    for name, tokens in known.items():
        if answer == tokens:
            return f"same as {name}"
    return f"differs from token {first_difference(expected, answer) + 1} on"


def verdict_from_rows(result: Result) -> None:
    wrong = sum(not row.same for row in result.rows)
    result.verdict = REPRODUCED if wrong else NOT_REPRODUCED
    result.reason = f"{wrong} of {len(result.rows)} answers differ from expected"


def case_a(lab: Lab, name: str, result: Result) -> None:
    short, long = (SHORT_PROMPT, SHORT_TOKENS), (LONG_PROMPT, LONG_TOKENS)
    answers = {
        (size, choice): lab.alone(*request, choice, name).tokens
        for size, request in (("short", short), ("long", long))
        for choice in (None, "alpha")
    }
    result.control(
        "alone, adapter `alpha` changes the answer to both requests",
        all(answers[s, None] != answers[s, "alpha"] for s in ("short", "long")),
    )
    with lab.server(f"A-{name}-control-no-adapter") as server:
        server.ask(WARM_UP_PROMPT, 1, None, name)
        first, second = server.ask_two((*long, None, name), (*short, None, name))
    result.control(
        "two overlapping requests, neither with an adapter, both get the "
        "expected answers",
        first.tokens == answers["long", None]
        and second.tokens == answers["short", None],
    )
    result.control(
        "the server answered those two requests at the same time",
        second.done < first.done,
    )
    if not result.controls_passed():
        return

    for first_choice, second_choice in (("alpha", None), (None, "alpha")):
        order = "adapter-first" if first_choice else "adapter-second"
        with lab.server(f"A-{name}-{order}") as server:
            server.ask(WARM_UP_PROMPT, 1, None, name)
            first, second = server.ask_two(
                (*long, first_choice, name), (*short, second_choice, name)
            )
        for size, choice, answer in (
            ("long", first_choice, first),
            ("short", second_choice, second),
        ):
            known = {
                f"this request alone with `{c}`" if c else
                "this request alone without an adapter": answers[size, c]
                for c in (None, "alpha")
            }  # fmt: skip
            result.rows.append(
                Row(
                    f"{'first' if size == 'long' else 'second'} ({size}), "
                    f"{f'`{choice}`' if choice else 'no adapter'}",
                    answers[size, choice],
                    answer.tokens,
                    looks_like(answer.tokens, answers[size, choice], known),
                )
            )
        together = second.first < first.done
        result.facts.append(
            f"{'Adapter on the first' if first_choice else 'Adapter on the second'}"
            " request: the second request got its first token "
            f"{'while the first was still being answered' if together else 'only after the first was finished'}. "
            f"The server loaded the model {server.normal_loads()} time(s)."
        )
    verdict_from_rows(result)


def cached_after_first(answers: list[Answer]) -> str:
    counts = [a.cached_tokens for a in answers[1:]]
    return ", ".join("not reported" if c is None else str(c) for c in counts)


def case_b(lab: Lab, name: str, result: Result) -> None:
    def alone(prompt: str, choice: str | None) -> list[str]:
        return lab.alone(prompt, SHORT_TOKENS, choice, name).tokens

    result.control(
        "alone, the chosen adapter changes the answer",
        all(alone(p, c) != alone(p, None) for p, c in TURNS if c),
    )

    loads: list[int] = []

    def run(label: str, turns: list) -> list[Answer]:
        with lab.server(label) as server:
            got = [server.ask(p, SHORT_TOKENS, c, name) for p, c in turns]
            loads.append(server.normal_loads())
            return got

    same_choice = [(prompt, "alpha") for prompt, _ in TURNS]
    got = run(f"B-{name}-control-same-adapter", same_choice)
    result.control(
        "the same prompts one after the other, all with `alpha`, get the "
        "expected answers",
        all(a.tokens == alone(p, c) for a, (p, c) in zip(got, same_choice)),
    )
    result.control(
        "in that run, requests 2 to 4 each reused cached prompt tokens "
        f"({cached_after_first(got)})",
        all(a.cached_tokens for a in got[1:]),
    )
    if not result.controls_passed():
        return

    got = run(f"B-{name}-mixed", TURNS)
    result.facts.append(f"The server loaded the model {loads[-1]} time(s).")
    for number, (answer, (prompt, choice)) in enumerate(zip(got, TURNS), 1):
        cached = answer.cached_tokens
        result.rows.append(
            Row(
                f"{number}: {f'`{choice}`' if choice else 'no adapter'}",
                alone(prompt, choice),
                answer.tokens,
                "cached prompt tokens: "
                + ("not reported" if cached is None else str(cached)),
            )
        )
    verdict_from_rows(result)
    if not all(a.cached_tokens for a in got[1:]):
        result.verdict = INCONCLUSIVE
        result.reason += (
            ", but requests 2 to 4 did not all reuse cached prompt tokens "
            f"({cached_after_first(got)}), so this does not test the reuse of a "
            "prompt beginning between adapters"
        )


STREAMED = re.compile(r"\[moe_stream\] swapped (\d+) expert projections")
COMPLAINT = re.compile(r"warn|error|fail|skip|ignor|not support|unsupported", re.I)
STREAMING_NOTE = (
    "In mlx-optiq 0.9.6, the docstring of `install_streaming_experts` in "
    '`optiq/serve.py` says that streaming applies when "no adapter/draft model is '
    'requested, which streaming does not support". This case checks what the '
    "server does when it gets `--stream-experts` and `--adapter` together, and "
    "then a request that names an adapter."
)


def adapter_complaints(log: str) -> list[str]:
    """Log lines that could tell the user about a problem with adapters."""
    lines = (re.sub(r"\S*/\S*", "", line) for line in log.splitlines())
    return [x for x in lines if "adapter" in x.lower() and COMPLAINT.search(x)]


def case_c(lab: Lab, name: str, result: Result) -> None:
    answers: dict[tuple[bool, str | None], list[str]] = {}
    mounted: dict[bool, dict[str, int]] = {}
    swapped, loads = [], {}
    complaints: list[str] = []
    result.facts.append(STREAMING_NOTE)
    for stream in (False, True):
        for choice in (None, *ADAPTERS):
            mode = "streamed" if stream else "resident"
            with lab.server(
                f"C-{name}-{mode}-{choice or 'no-adapter'}", lab.moe, stream
            ) as server:
                answer = server.ask(SHORT_PROMPT, SHORT_TOKENS, choice, name)
                answers[stream, choice] = answer.tokens
                mounted[stream] = server.mounted_layers()
            if stream:
                log = server.log.read_text(errors="replace")
                complaints += adapter_complaints(log)
                found = STREAMED.search(log)
                swapped.append(int(found[1]) if found else 0)
                loads[choice] = server.normal_loads()

    result.control(
        "without streaming, `alpha` and `beta` each change the answer",
        len({tuple(answers[False, c]) for c in (None, *ADAPTERS)}) == 3,
    )
    result.control(
        "the log of every streaming server says that it started with streamed "
        f"experts (projections: {', '.join(map(str, swapped))})",
        all(swapped),
    )
    result.control(
        "without an adapter, streaming does not change the answer",
        answers[True, None] == answers[False, None],
    )
    for stream in (False, True):
        layers = ", ".join(f"`{k}` {v}" for k, v in mounted[stream].items())
        result.facts.append(
            f"`GET /v1/adapters` after the request with `beta`, "
            f"{'with' if stream else 'without'} streaming: "
            f"mounted layers {layers}."
        )
    if not result.controls_passed():
        return
    for choice in (None, *ADAPTERS):
        known = {
            f"`{c}` without streaming" if c else "no adapter": answers[False, c]
            for c in (None, *ADAPTERS)
        }
        result.rows.append(
            Row(
                f"streamed, {f'`{choice}`' if choice else 'no adapter'}",
                answers[False, choice],
                answers[True, choice],
                looks_like(answers[True, choice], answers[False, choice], known),
            )
        )
    verdict_from_rows(result)
    dropped = [c for c in ADAPTERS if answers[True, c] == answers[True, None]]
    if dropped:
        result.facts.append(
            "The server accepted both options and the request for "
            f"{' and '.join(f'`{c}`' for c in dropped)}, and answered with HTTP 200 "
            "and the answer of the model without an adapter. Its log "
            + (
                "has these lines about adapters: " + "; ".join(complaints)
                if complaints
                else "has no warning or error about adapters."
            )
        )
    if result.verdict == NOT_REPRODUCED and any(
        loads[c] > loads[None] for c in ADAPTERS
    ):
        result.verdict = INCONCLUSIVE
        result.reason = (
            "the answers are as expected, but each request with an adapter made "
            "the server load the model again without streaming, so they do not "
            "come from the streamed model"
        )


CASES = {
    "A": ("Two requests at the same time", case_a),
    "B": ("One after the other, same prompt beginning", case_b),
    "C": ("Expert streaming with adapters", case_c),
}


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------


def versions() -> dict[str, str]:
    found = {"python": platform.python_version(), "system": platform.platform()}
    for name in ("mlx-optiq", "mlx-lm", "mlx", "mlx-metal", "transformers"):
        try:
            found[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            found[name] = "not installed"
    return found


def excerpts(row: Row) -> tuple[str, str]:
    """Short answers whole; long ones from just before the first difference."""
    if max(len(row.expected), len(row.observed)) <= SHORT_TOKENS:
        return " ".join(row.expected), " ".join(row.observed)
    if row.same:
        text = " ".join(row.expected[:8]) + f" ... ({len(row.expected)} tokens)"
        return text, text
    start = max(first_difference(row.expected, row.observed) - 2, 0)
    return tuple(  # type: ignore[return-value]
        f"(from token {start + 1}) " + " ".join(tokens[start : start + 10])
        for tokens in (row.expected, row.observed)
    )


def report(
    found: dict[str, str],
    results: list[Result],
    send_model: bool,
    planned: int,
    failure: str | None,
) -> str:
    lines = [
        f"# LoRA adapters in `optiq serve` {found['mlx-optiq']}",
        "",
        "Expected is the answer to the same request when it is the only one sent "
        "to a freshly started server. All requests use temperature 0, and they "
        + (
            "have a `model` field with the path given to `--model`."
            if send_model
            else "have no `model` field."
        ),
        "",
        f"Finished: {len(results)} of {planned} runs (each case runs once for each "
        "request field)." + (f" **The script failed:** {failure}" if failure else ""),
        "",
        "| Case | Request field | Result | Detail |",
        "| --- | --- | --- | --- |",
    ]
    for r in results:
        detail = r.reason.replace("|", "\\|").replace("\n", " ")
        lines.append(
            f"| {r.case}. {CASES[r.case][0]} | `{r.field}` | **{r.verdict}** | {detail} |"
        )
    lines += ["", "| Package | Version |", "| --- | --- |"]
    lines += [f"| {name} | {version} |" for name, version in found.items()]
    for r in results:
        lines += ["", f"## {r.case}. {CASES[r.case][0]}, field `{r.field}`", ""]
        lines += [
            f"- Control {'passed' if ok else 'FAILED'}: {t}" for t, ok in r.controls
        ]
        lines += [f"- {text}" for text in r.facts]
        if r.rows:
            lines += [
                "",
                "| Request | Expected | Observed | Same | Note |",
                "| --- | --- | --- | --- | --- |",
            ]
        for row in r.rows:
            expected, observed = excerpts(row)
            lines.append(
                f"| {row.request} | {expected} | {observed} | "
                f"{'yes' if row.same else '**no**'} | {row.note} |"
            )
    return "\n".join(lines) + "\n"


def as_data(result: Result) -> dict:
    return {
        "case": result.case,
        "title": CASES[result.case][0],
        "field": result.field,
        "verdict": result.verdict,
        "reason": result.reason,
        "controls": [{"control": t, "passed": ok} for t, ok in result.controls],
        "facts": result.facts,
        "requests": [
            {
                "request": row.request,
                "expected": " ".join(row.expected),
                "observed": " ".join(row.observed),
                "same": row.same,
                "note": row.note,
            }
            for row in result.rows
        ],
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("optiq-adapter-results"),
        help="folder for models, logs and results; it must not exist yet "
        "(default: %(default)s)",
    )
    parser.add_argument(
        "--case",
        choices=CASES,
        action="append",
        help="run only this case (repeatable; default: all)",
    )
    parser.add_argument(
        "--send-model",
        action="store_true",
        help="send the path given to `optiq serve --model` as the `model` field "
        "of every request (default: leave the field out)",
    )
    args = parser.parse_args()
    out = args.out.resolve()
    if out.exists():
        parser.error(f"{args.out} exists already; remove it or choose another --out")
    out.mkdir(parents=True)

    # Stop the running server and keep the results when the job is cancelled.
    signal.signal(signal.SIGTERM, lambda *_: sys.exit("stopped by SIGTERM"))

    found = versions()
    for name, version in found.items():
        say(f"{name}: {version}")
    runs = [(case, name) for case in args.case or CASES for name in FIELDS]
    results: list[Result] = []
    step_summary = os.environ.get("GITHUB_STEP_SUMMARY")
    before = ""
    if step_summary and Path(step_summary).exists():
        before = Path(step_summary).read_text()

    def save(failure: str | None = None) -> str:
        """Write everything known so far; called again after every run."""
        text = report(found, results, args.send_model, len(runs), failure)
        (out / "summary.md").write_text(text)
        data = {
            "versions": found,
            "model_field_sent": args.send_model,
            "runs_planned": len(runs),
            "script_failure": failure,
            "results": [as_data(r) for r in results],
        }
        (out / "results.json").write_text(json.dumps(data, indent=2) + "\n")
        if step_summary:
            Path(step_summary).write_text(before + text)
        return text

    try:
        save()
        say("making the models and adapters")
        lab = Lab(out, args.send_model)
        for case, field_name in runs:
            say(f"case {case}, field {field_name!r}")
            result = Result(case, field_name)
            try:
                CASES[case][1](lab, field_name, result)
            except ServerProblem as problem:
                result.verdict, result.reason = INCONCLUSIVE, str(problem)
            say(f"  {result.verdict}: {result.reason}")
            results.append(result)
            text = save()
    except BaseException as error:
        save(f"{type(error).__name__}: {error}")
        raise
    say("")
    say(text)
    return 0


if __name__ == "__main__":
    sys.exit(main())
