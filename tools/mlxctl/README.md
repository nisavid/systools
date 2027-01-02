# mlxctl

`mlxctl` is a local inference manager for Apple-silicon Macs. It installs and
checks MLX runtimes, resolves exact model revisions, runs several named
Inference Services at once, and gives clients one stable OpenAI-compatible
Gateway at `http://127.0.0.1:8766/v1`.

Use `mlxctl` for day-to-day work. Its companion process, `mlxd`, owns the
Gateway and child runtime processes. You should not need to edit configuration
files or call `launchctl`, Hugging Face cache tools, or runtime binaries to
perform a supported operation.

First-party Runtime Definitions cover
[`mlx-lm`](https://github.com/ml-explore/mlx-lm), MLX-VLM, and
[OptiQ](https://github.com/ChenMnZ/OptiQ). Each Inference Service selects one
exact Runtime Installation, one stable Model Alias, its own private upstream
port, and a public Gateway route. Several services can therefore run at the
same time without competing for one hard-coded server port.

## Get a working service

This path installs mlxctl, creates the recommended service for a suitable Mac,
starts it, and sends a request through the Gateway.

### Requirements

- macOS on Apple silicon
- Python 3.11 or newer
- [`uv`](https://docs.astral.sh/uv/)
- enough free memory and disk for the model you select

Clone the repository and install the tool:

```sh
git clone https://github.com/nisavid/systools.git
cd systools
uv tool install ./tools/mlxctl
```

Confirm that the complete interface is available:

```sh
mlxctl --help
mlxctl runtime available
```

Run guided setup:

```sh
mlxctl setup
```

On the 48 GiB target, guided setup offers three coherent capacity profiles:

| Profile | Context per request | Simultaneous requests | Use when |
| --- | ---: | ---: | --- |
| `balanced` | 128K | 6 | Several coding and memory clients may be active; this is the default. |
| `long-context` | 192K | 4 | Individual tasks need more source or retrieval context. |
| `native-context` | 256K | 3 | A request needs the model's full native context. |

Choose one directly with `mlxctl setup --capacity long-context`. Profile
concurrency configures the runtime launch settings. The Gateway separately
admits at most four in-flight requests per Inference Service and returns a
retryable `429 service_busy` response when admission is unavailable. Idle
agents consume no slot. All three profiles keep the same projected
persistent KV budget and a 2 GiB prompt-prefix cache; they trade
context per request for concurrency without silently giving clients a larger
window than the service accepts. The complete resolved values remain visible
and editable in the CLI and TUI review plan.

mlxctl checks the Mac, renders an editable plan, and asks before changing
anything. The plan shows each setting that setup adds or replaces, with its
value before and after. If your configuration or trust grants change while setup
runs, setup stops, says what changed, and keeps what it has installed.

The built-in recommendation currently targets Macs with at least
48 GiB of unified memory, and 24 GiB of free disk until its model is installed.
After that, and for a model without a known minimum, setup does not check free
disk, and the plan says so. Setup installs the tested OptiQ runtime, pins
`mlx-community/Qwen3.6-35B-A3B-OptiQ-4bit` to an exact revision, uses the
model's `kv_config.json`, enables MTP, creates the `qwen36-optiq` service and
route, starts it, and verifies a request.

If no recommendation fits, setup stops without choosing an unsafe model. Use
the model workflow below to inspect a smaller candidate, then run
`mlxctl setup --profile expert --help` to supply an exact editable selection.

Check the resulting system:

```sh
mlxctl status
mlxctl service inspect qwen36-optiq
mlxctl gateway routes
```

Send an OpenAI-compatible request:

```sh
MLXCTL_TOKEN="$(<"${XDG_STATE_HOME:-$HOME/.local/state}/mlxctl/gateway.token")"
curl http://127.0.0.1:8766/v1/chat/completions \
  -H 'Content-Type: application/json' \
  -H "Authorization: Bearer $MLXCTL_TOKEN" \
  -d '{
    "model": "qwen36-optiq",
    "messages": [{"role": "user", "content": "Write a tiny Swift hello world."}],
    "temperature": 0
  }'
```

The Gateway is private to the current user through an owner-only bearer
credential. `mlxctl gateway inspect` shows its location and client setup
instructions without revealing its value. `mlxctl client configure` wires the
credential into supported clients automatically; do not copy it into mlxctl
configuration, logs, or command arguments.

Stop only that model process while leaving the Gateway available:

```sh
mlxctl service stop qwen36-optiq
```

Stop every Service Run, the Gateway, and `mlxd` itself:

```sh
mlxctl supervisor stop
```

The next mutation that needs `mlxd` can activate it again. Read-only commands,
including `status`, `check`, `doctor`, lists, and inspections, never start it.

## Use the operations console

Run `mlxctl` with no arguments, or run `mlxctl tui`, to open the terminal UI.
It provides the same operations as the CLI from one shared catalogue.

- Use the left navigation for live resources, topology, diagnostics, and the
  complete command catalogue.
- Use the guided setup, model search, runtime install, and service builder
  actions for common workflows.
- Press `Ctrl+P` and type a command or intent to open any operation.
- Review the complete resolved plan before confirming a mutation.
- Press `?` for help and `q` to quit.

State is expressed with words and symbols as well as color. Narrow terminals
collapse secondary panes without removing operations.

## Find and manage models

Model discovery, fit analysis, installation, aliases, and cached bytes are
separate surfaces:

```sh
# Curated mlx-community candidates
mlxctl model search qwen --source curated

# Broader Hugging Face search
mlxctl model search qwen --source broad --limit 20

# Models already present in the local Hugging Face cache
mlxctl model search --source local

# Identity, declared capabilities, trust signals, and estimated Mac fit
mlxctl model inspect mlx-community/Qwen3.6-35B-A3B-OptiQ-4bit \
  --revision 70a3aa32c7feef511182bf16aa332f37e8d82014 \
  --context-tokens 32768 \
  --concurrency 1

# Exact configured installations and aliases
mlxctl model list

# Physical cached revisions and disk usage
mlxctl model cache list
```

Install a chosen revision under a stable alias:

```sh
mlxctl model install OWNER/REPOSITORY \
  --revision EXACT_COMMIT_SHA \
  --alias my-model
```

If another tool already downloaded an exact Hugging Face snapshot into its own
directory, register it without copying the bytes:

```sh
mlxctl model adopt OWNER/REPOSITORY \
  --revision EXACT_40_CHARACTER_COMMIT_SHA \
  --path "$(pwd)/models/exact-snapshot" \
  --alias my-model
```

The preview fingerprints the existing directory. Confirmation then checks that
the directory did not change, assesses that exact repository revision, and
verifies its files against the Hub manifest before registration. Adopted
snapshots must be regular, non-symlink files owned by the current user. They
must also live outside mlxctl-owned directories and the managed Hugging Face
cache; use `model install` for a revision already in that cache, or move an
externally owned snapshot before adopting it.

`model verify`, `repair`, `update`, `rollback`, and `uninstall` manage the
logical installation. `model cache inspect`, `evict`, and `prune`
manage physical shared cache bytes. Cache deletion remains reference-aware.
Adopted bytes remain externally owned: `uninstall` only unregisters them,
`repair` directs you back to their owner, and cache eviction or pruning never
claims or deletes them.

Models that require remote code are refused by default. A trust grant names
the exact Model Revision, exact Runtime Installation, and accepted risk:

```sh
mlxctl model trust my-model \
  --runtime EXACT_RUNTIME_INSTALLATION \
  --accepted-risks '["remote_code"]'
```

Changing the revision or runtime invalidates that grant. Known security
findings and integrity mismatches cannot be overridden.

## Build and run several services

Inspect the available runtime families and installed instances:

```sh
mlxctl runtime available
mlxctl runtime list
mlxctl runtime doctor
```

Install the tested channel, then create a service from an installed runtime
and Model Alias:

```sh
mlxctl runtime install optiq

mlxctl service create assistant \
  --model-alias my-model \
  --runtime EXACT_RUNTIME_INSTALLATION \
  --route assistant \
  --options '{"max_context":32768,"kv_config":"kv_config.json","mtp":true}'
```

Run several services by giving each a different service name and route. Their
runtime processes receive private dynamic upstream ports; clients continue to
use the one Gateway port and select a route through the request's `model`
field. Responses name the service in `model` too.

A request through the Gateway never changes what a server has loaded. The
Gateway does not forward a request's query string, and it answers a request
that sets `adapters`, `adapter`, `adapter_path`, or `draft_model` with a 400
error. Set a draft model in the service's launch options instead. Adapters depend
on the runtime:

- **mlx-lm 0.31.3** does not apply an adapter set in the launch options.
- **mlx-vlm 0.6.4** applies an adapter set in the launch options.
- **OptiQ** applies an adapter set in the launch options when there is exactly
  one. With two or more, a request through the Gateway cannot pick one.

To use several adapters with OptiQ, set up one service for each. Send chat
requests to such a service, not Responses requests, which do not get the
adapter applied for them. OptiQ also does not apply adapters when it streams
experts, so set `stream_experts` to `false` for a service with an adapter;
the model then has to fit in memory.

```sh
mlxctl service start assistant
mlxctl service list
mlxctl gateway routes
mlxctl service stop assistant
```

`activation=manual` starts only when requested. `activation=supervisor` starts
with the Supervisor. Pinned services are protected from automatic pressure
eviction; critical memory pressure rejects new work but does not kill a busy or
pinned service.

## Configure Codex or Hindsight

Client integrations are owned and reversible. They write only the settings
needed for the selected Gateway route and retain ownership evidence for safe
removal. For the guided Qwen3.6 OptiQ setup, mlxctl loads the model developer's
profiles at the pinned model revision and applies them through client-specific
Gateway endpoints. The Gateway injects them automatically; selecting a Codex
profile or editing Hindsight configuration out of band is not required.

| Client workload | Upstream profile | Effective parameters |
| --- | --- | --- |
| Codex coding and tool use | precise coding, thinking | `temperature=0.6`, `top_p=0.95`, `top_k=20`, `min_p=0`, `presence_penalty=0`, `repetition_penalty=1` |
| Hindsight verification, retain, consolidation | non-thinking | `temperature=0.7`, `top_p=0.8`, `top_k=20`, `min_p=0`, `presence_penalty=1.5`, `repetition_penalty=1` |
| Hindsight reflect | general thinking | `temperature=1.0`, `top_p=0.95`, `top_k=20`, `min_p=0`, `presence_penalty=1.5`, `repetition_penalty=1` |

The Gateway also sets Qwen's `enable_thinking` template control for each
workload and supports the nested `preserve_thinking` control. The guided
profiles leave preservation unset today: Qwen already retains tool-loop
thinking after the latest user message, while OptiQ 0.3.3 and Hindsight 0.8.4
discard the older reasoning that preservation would need to replay. Codex's
Responses transport carries the three active coding sampler
values; the other coding values are neutral and remain recorded as upstream
provenance. Hindsight's Chat Completions transport carries the complete
operation profile.

This proves the request projection, not OptiQ's internal MTP sampling path.
OptiQ 0.3.3 can bypass MTP on its batch path, while its patched single-request
path can discard compiled sampler settings. Target-machine acceptance must
confirm both effective sampling and MTP activity; see the
[OptiQ compatibility note](docs/research/optiq-0.3.3-sampling-compatibility.md).

For Codex, mlxctl also creates a custom model catalog from the installed
Codex version's bundled catalog, preserves its bundled coding instructions,
and declares only capabilities verified for the local route. This prevents
Codex from guessing fallback metadata for `qwen36-optiq`. `client inspect`
reports a missing, malformed, incompatible, or externally changed catalog and
gives the repair command; re-running `client configure codex` repairs it.

mlxctl also selects its provider as Codex's `oss_provider`. Launching
`codex --oss` therefore keeps the managed model and provider while enabling
Codex's raw-reasoning display for an open-weight model. In Codex 0.144.1 the
flag does not change request shape or disable namespace tools, so it does not
replace a compatibility proxy when the serving stack cannot accept Codex's
namespace-tool representation.

```sh
mlxctl client configure codex \
  --service assistant \
  --context-window 131072 \
  --sampling-profiles '{"coding":{"temperature":0.6,"top_p":0.95,"top_k":20,"min_p":0,"presence_penalty":0,"repetition_penalty":1,"enable_thinking":true}}'

codex --oss

mlxctl client configure hindsight \
  --service assistant \
  --profile default \
  --context-window 131072 \
  --max-concurrent 1 \
  --sampling-profiles '{
    "verification":{"temperature":0.7,"top_p":0.8,"top_k":20,"min_p":0,"presence_penalty":1.5,"repetition_penalty":1,"enable_thinking":false},
    "retain":{"temperature":0.7,"top_p":0.8,"top_k":20,"min_p":0,"presence_penalty":1.5,"repetition_penalty":1,"enable_thinking":false},
    "reflect":{"temperature":1.0,"top_p":0.95,"top_k":20,"min_p":0,"presence_penalty":1.5,"repetition_penalty":1,"enable_thinking":true},
    "consolidation":{"temperature":0.7,"top_p":0.8,"top_k":20,"min_p":0,"presence_penalty":1.5,"repetition_penalty":1,"enable_thinking":false}
  }'
```

Those explicit forms are useful when configuring an equivalent service by
hand. `mlxctl setup` supplies them automatically for its pinned Qwen3.6 model.

Verify and remove an integration through mlxctl:

```sh
mlxctl client test codex
mlxctl client inspect codex
mlxctl client remove codex
```

## Diagnose and recover

Start with the narrowest surface that answers the question:

```sh
mlxctl status                 # whole-system overview
mlxctl check                  # concise component checks
mlxctl doctor                 # diagnosed issues and next actions
mlxctl service check NAME     # one service and route
mlxctl runtime doctor         # runtime roots and launchers
mlxctl logs NAME              # bounded product-owned logs
mlxctl operation list        # physical install/update operation history
```

Every command supports `--json`, `--json-lines`, and `--plain`. Mutations can
use `--yes` only after mlxctl has resolved an exact plan. Run any command with
`--help` for accepted values and discovery commands.

### Guided setup that stopped

Run the same `mlxctl setup` command again. Its plan shows the steps that are
left, and it does not repeat a finished download. Every run starts the service
if it is not running and sends a request through the Gateway before it reports
that setup is complete.

Earlier versions of mlxctl could not finish guided setup for a new user. They
stopped with `The mutation plan changed or was not reviewed`, and every rerun
stopped there too. If that happened to you, update mlxctl from your `systools`
checkout and run setup again:

```sh
git pull
uv tool install --reinstall ./tools/mlxctl
mlxctl setup
```

Keep your configuration and state files: setup continues from them, and it
restarts the Supervisor if it is running. Review the new plan before you confirm
it. If you used options such as `--capacity` the first time, use them again.

If setup stops and lists commands, run them in order, one at a time. For example,
it lists `mlxctl model repair` when model files are missing, and
`mlxctl supervisor stop` when nothing answers at the Gateway address. If it says
that a Runtime Installation cannot be used, the next section explains the commands.

### An OptiQ service that cannot start

mlxctl versions before this fix installed OptiQ with a launcher that points at a
folder that no longer exists, so reinstall any OptiQ runtime they installed.
Adopted environments, `mlx_lm`, and `mlx_vlm` do not have this problem; for those
two runtimes, see the next section. The steps below keep your services, their settings, and your client configuration.

First stop the Supervisor and update mlxctl from an updated checkout. A running
Supervisor keeps using the old code, and `supervisor restart` does not replace it.
`supervisor stop`, `runtime update`, and `runtime remove` ask you to confirm, so
run the commands one at a time.

```sh
mlxctl supervisor stop
git pull
uv tool install --reinstall ./tools/mlxctl
mlxctl runtime list
```

`runtime list` shows which OptiQ installations you have. `runtime update`
installs the replacement if needed and moves every service to it.

For the tested installation:

```sh
mlxctl runtime update optiq-0.3.3-py313-macos-arm64 --channel custom --version 0.3.3
mlxctl runtime remove optiq-0.3.3-py313-macos-arm64
mlxctl runtime update optiq-0.3.3-custom
mlxctl runtime remove optiq-0.3.3-custom
```

For a custom installation, replace `VERSION` with its version:

```sh
mlxctl runtime update optiq-VERSION-custom
mlxctl runtime remove optiq-VERSION-custom
mlxctl runtime update optiq-0.3.3-py313-macos-arm64 --channel custom --version VERSION
mlxctl runtime remove optiq-0.3.3-py313-macos-arm64
```

If you have both, note which services use the custom one, then run only the
first two custom steps, followed by all four tested steps. Every service ends on
the tested runtime; move any that should use the custom one with `mlxctl runtime install optiq --version VERSION` and
`mlxctl service edit NAME --runtime optiq-VERSION-custom`.

Then run `mlxctl service start NAME`. If guided setup sent you here, run
`mlxctl setup` again instead, with the options you used before.

### An mlx_lm or mlx_vlm service that cannot start

Earlier mlxctl versions refused to start these services with `runtime launcher is
not inside the exact installation`. You do not need to reinstall the runtime. Stop
the Supervisor, update mlxctl from an updated checkout, and start the service. Run
the commands one at a time, because `supervisor stop` asks you to confirm:

```sh
mlxctl supervisor stop
uv tool install --reinstall ./tools/mlxctl
mlxctl service start NAME
```

### Requests that fail while the service is ready

mlxctl versions before this fix sent the service's name to the runtime server as
the model. `mlx_lm` and `mlx_vlm` services then answer requests with an error,
and so do OptiQ services that set `allow_model_switch` or `models_dir`.

Stop the running Supervisor and update mlxctl from an updated checkout. A running
Supervisor keeps using the old code, and `supervisor restart` does not replace it.
`supervisor stop` asks you to confirm, so run the commands one at a time.

```sh
mlxctl supervisor stop
uv tool install --reinstall ./tools/mlxctl
mlxctl service start NAME
```

Start each service you use. Your services, their settings, and your client
configuration stay as they are.

If a request reports `launched_model_unknown`, its Service Run was started by an
older mlxctl. Run `mlxctl service stop NAME`, then `mlxctl service start NAME`.

## Remove mlxctl

`mlxctl remove` shows its plan, asks you to confirm it, then stops every service,
unregisters the Supervisor, deletes the LaunchAgent file that mlxctl wrote, takes
its settings out of your clients, and deletes mlxctl's configuration, state,
Runtime Installations, and logs. Downloaded models stay in the shared Hugging
Face cache.

```sh
mlxctl remove
```

mlxctl deletes only files that it recognizes as its own, and a folder only if
that leaves it empty. The plan lists them under `Deletes`. What mlxctl leaves in
its folders is under `Stays`, with the reason:

- A file that mlxctl does not recognize keeps its folder. Often that is only a
  `.DS_Store` from Finder. It does no harm, and you can delete the folder
  yourself.
- An install that was cut off leaves a folder such as
  `runtimes/.optiq-0.3.3.staging-` with 32 more characters. mlxctl deletes it. If
  the install was cut off at the very end, the folder already has its final name
  but no ownership marker yet. It stays, as does any other folder in `runtimes/`
  without a valid marker, because mlxctl cannot tell that it made it.
- If a separate volume is mounted in an installation, the installation stays whole.
  Unmount the volume and run `mlxctl remove` again. mlxctl does not notice a bind
  mount of a folder on the same file system, so unmount that before you remove
  mlxctl. An installation with a folder that mlxctl cannot read stays whole too.
- An archived configuration whose content does not match its name stays, as does a
  `gateway.token` whose mode is not `0600`.
- If you adopted a model or runtime, `config.toml` stays, because only that file
  says that you adopted it. Without it, a later removal could delete an adopted
  folder as mlxctl's own. To let the file go, first move the adopted folders that
  you want to keep out of mlxctl's folders. Then run `mlxctl service remove` for
  each service that uses what you adopted, `mlxctl model uninstall` or `mlxctl
  runtime remove` for what you adopted, and `mlxctl remove` again. Or delete the
  file yourself.
- Before mlxctl deletes a file or a finished installation, it renames it to check
  it once more. An install that was cut off is not renamed. If removal is cut off
  at that moment, or cannot give a file its name back, a name such as
  `.config.toml.mlxctl-removing-` with 32 more characters is left. mlxctl never
  deletes that. The plan says what it was named before, so you can rename it back or
  delete it.
- mlxctl set its folders to mode `0700`, so only you can open them, and did not
  record the earlier mode. If a folder that stays should be open to others, change
  its mode with `chmod`.

If `config.toml` is not a valid mlxctl configuration, for example because
`MLXCTL_CONFIG_DIR` names another program's folder, removal stops and deletes
nothing. The message names the file, what is wrong with it, and the setting that
points there. mlxctl also refuses to open a `state.sqlite3` that it did not make. If
another process has locked the database, mlxctl says that it is in use. Try again
in a moment. If you may not write to the database or its folder, the message says
so.

mlxctl deletes its state only when the process of every recorded Service Run is
gone. If a process outlived the Supervisor, or the Supervisor could not stop it,
mlxctl stops it, provided that the process ID, start time, and owner all match
the record. If it does not stop, or mlxctl cannot tell whether it is still the
service, removal stops, names the service and process ID, and keeps mlxctl's
state. Check the process with `ps -p PID`, stop it if it is the service, and run
`mlxctl remove` again. If mlxctl cannot tell and the process is another program,
restart the Mac before you run it again: a process that started after the restart
cannot be the recorded one. If mlxctl has no start time for the service, the
message says so. Then mlxctl can only tell once no program has that process ID, so
quit the other program, or restart the Mac. Each run looks for these processes
again.

A Supervisor that you have not restarted since an older mlxctl version keeps
using the old code. It cannot stop a running service that you deleted from
`config.toml`, so `mlxctl remove` and `mlxctl supervisor stop` both fail. Put the
service back in `config.toml` and run `mlxctl remove` again.

Removal ends with a `Kept` list when something stays. A client setting that no
longer has the value mlxctl set is yours now, so mlxctl leaves it. The list
names the setting, its file, and the backup of the file from before mlxctl
changed it. mlxctl keeps the backup and its ownership records in
`~/.local/state/mlxctl/clients/`. If you run `mlxctl setup` again, it picks them
up. Otherwise delete that folder when you no longer need the backup.

mlxctl deletes its LaunchAgent file,
`~/Library/LaunchAgents/io.nisavid.mlxd.plist`, only if it has a record of
writing it and the file has not changed since. Otherwise the file stays, and the
`Kept` list gives the `rm` command. That includes every file that an mlxctl
version without these records installed. If a tool such as chezmoi manages the
file, remove it there. The Supervisor stays unregistered for now, but macOS may
register a file that stays again at your next login, without starting `mlxd`.

Then uninstall the command with `uv tool uninstall mlxctl`.

## Understand the resource model

- A **Runtime Definition** describes how mlx-lm, MLX-VLM, or OptiQ is installed,
  probed, and launched. A **Runtime Installation** is one exact local instance.
- A **Model Revision** is immutable Hugging Face content. A **Model
  Installation** records that revision, and a **Model Alias** gives services a
  stable name.
- An **Inference Service** combines one Model Alias, Runtime Installation,
  launch options, activation policy, and Gateway route. A **Service Run** is
  its current process.
- The **Gateway** owns the stable loopback client endpoint and routes by the
  OpenAI `model` field. It never starts a stopped service because a request
  arrived.
- The **Supervisor** owns the Gateway, Service Runs, pressure admission, and
  lifecycle evidence. It is explicit and per-user.

Desired state is strict TOML. Operational state is content-free SQLite in WAL
mode. Inference prompts and responses are never stored there.

## Files and deployment

| Purpose | Default path | Override |
| --- | --- | --- |
| Desired state | `~/.config/mlxctl/config.toml` | `MLXCTL_CONFIG_DIR` |
| Operations and socket | `~/.local/state/mlxctl/` | `MLXCTL_STATE_DIR` |
| Runtime Installations | `~/.local/share/mlxctl/runtimes/` | `MLXCTL_DATA_DIR` |
| Private logs | `~/Library/Logs/mlxctl/` | `MLXCTL_LOG_DIR` |

If you set one of these variables, or an `XDG_*_HOME` variable, use a full path
that starts with `/`, because `mlxctl remove` refuses an empty value, a relative
path, and a `~` that your shell did not expand.

Give mlxctl folders of its own. It sets each of them to mode `0700`, also one that
existed before. A shared log folder is a poor idea: mlxctl writes to
`supervisor.log` and to a log named after each Inference Service, such as
`coding.log`, and `mlxctl remove` deletes the files with those names, whoever made
them.

Runtime and model content, state, logs, and client ownership evidence do not
belong in Git.

For launchd and deployment-tool integration, see
[`docs/deployment-contract.md`](docs/deployment-contract.md). For the resource
and process design, see [`docs/architecture.md`](docs/architecture.md).

## Develop mlxctl

Install uv 0.13.0, then run checks from `tools/mlxctl/`:

```sh
sh scripts/check.sh
sh scripts/check-wheel.sh
```

The package uses a `src/` layout. `.python-version` selects Python 3.15.0
for development; `pyproject.toml` requires uv 0.13.0 and declares the exact
development tools locked in `uv.lock`: pyrefly 1.3.2, Ruff 0.17.0, pytest
9.1.1, pytest-asyncio 1.4.0, and Hatchling 1.32.4. These were the stable
releases observed on October 10, 2026. uv creates the environment and
downloads the selected Python when needed. Global lint, type, and test
tools are not used.

`scripts/check.sh` checks types against the Python 3.11 minimum, lints,
checks formatting, runs native pytest tests, builds the package with the
locked build tools, and checks whitespace. `scripts/check-wheel.sh`
installs that wheel and its locked application dependencies in a temporary
environment and exercises both installed entry points with `--help`.
GitHub Actions runs these same scripts on Linux and macOS with Python
3.11 through 3.15. To check another supported interpreter locally, set
`UV_PYTHON` before running the scripts.

The tests use function-scoped fixtures and event loops. Native pytest
subtests retain grouped behavioral cases and continue through failures;
asynchronous cleanup runs before each test's loop closes. Changes should
test the public behavior they claim.

The controller supports Python 3.11 or newer. Its development interpreter
does not change the independently locked inference Runtime Installations.
Source tests and entry-point smoke checks do not qualify Apple-silicon
installation or live inference; deployment changes still need the scoped
checks in [`docs/deployment-contract.md`](docs/deployment-contract.md).

## License

mlxctl is available under the [MIT License](LICENSE).
