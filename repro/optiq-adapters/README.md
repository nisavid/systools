# `optiq serve`: does each request get its own LoRA adapter?

`repro.py` checks whether `optiq serve` applies the LoRA adapter that each
request asks for, and no other: when requests overlap, when their prompts begin
the same way, and with expert streaming. It makes its own tiny models with
random weights, a tokenizer and two LoRA adapters, so it downloads no model and
needs little memory.

## Run it

You need a Mac with Apple silicon, macOS 15 or newer, and
[uv](https://docs.astral.sh/uv/). In this folder:

```sh
uv run --no-project --python 3.13 --with-requirements requirements.txt repro.py
```

Or without uv, with Python 3.13:

```sh
python3.13 -m venv .venv && .venv/bin/pip install -r requirements.txt
.venv/bin/python repro.py
```

The script starts about 40 servers, one after the other. Options:

- `--case A`, `--case B` or `--case C` runs one case only.
- `--send-model` sends the model's path as the `model` field of each request.
  Without it, requests have no `model` field.
- `--out` names the results folder, which must not exist yet.

`requirements.txt` pins `mlx-optiq` 0.9.6, `mlx-lm` 0.32.2 (the newest version
that `mlx-optiq` 0.9.6 accepts) and everything they need.

## What it checks

The server always has two adapters, `alpha` and `beta`, so a request that names
none should be answered by the model without an adapter. All requests use
temperature 0.

| Case | What is sent | What should happen |
| --- | --- | --- |
| A | A long request, and a short one while the first is being answered. Only one of them names an adapter; both orders are tried. | Each answer uses only the adapter its own request names. |
| B | Four requests, one after the other, whose prompts begin with the same 30 words: no adapter, `alpha`, `beta`, no adapter. | The same. |
| C | The same request with no adapter, `alpha` and `beta`, each to a server with `--stream-experts on` and a tiny mixture-of-experts model. | The same answers as without streaming. |

The expected answer is the answer to the same request when it is the only one
sent to a freshly started server. Each case runs twice, once with the request
field `adapters` and once with `adapter`, because the server reads both.

Each case first checks its controls: that the adapters really change the
answers, that overlapping requests or a reused prompt beginning do not change
the answers by themselves, and, for case C, that the server log says the experts
are streamed. If a control fails, the result is `inconclusive`. So is case C
when a request with an adapter makes the server load the model again without
streaming. For case B, one control is that the server reports reused prompt
tokens when all four requests name the same adapter.

### About case C

In `mlx-optiq` 0.9.6, the docstring of `install_streaming_experts` in
`optiq/serve.py` says that streaming applies when "no adapter/draft model is
requested, which streaming does not support". So the two are not meant to work
together. From reading the code, though, the server seems to accept
`--stream-experts on` and `--adapter` together, accept a request that names an
adapter, and answer it without the adapter and without an error. One form of
request seems to differ: when the adapter is named in `adapters` and `model` is
the path given to `--model` (`--send-model`), the server seems to load the model
again without streaming and to use the adapter. Case C checks what happens. A
clear error, at startup or for the request, would also solve it.

## Results

The script prints a table with `reproduced`, `not reproduced` or `inconclusive`
for each case and field, and the expected and observed answers side by side. It
also writes `summary.md`, `results.json` and the log of every server to
`optiq-adapter-results/`, and updates the first two after every case. The exit
status is 0 whatever the result is, and not 0 only if the script itself fails.
