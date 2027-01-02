# mlxctl deployment contract v1

This reference defines the supported boundary between mlxctl and a deployment
owner such as chezmoi. The deployment owner installs the package and may apply
the inactive LaunchAgent. mlxctl owns desired state, Runtime Installations,
models, services, client configuration, operational state, and lifecycle.

## Installed entry points

| Entry point | Contract |
| --- | --- |
| `mlxctl` | Human and machine CLI. No arguments open the TUI. |
| `mlxd` | Foreground per-user Supervisor used by launchd. |
| `python -m mlxctl.entrypoints daemon` | Private stable target used by mlxctl's generated LaunchAgent. |

Install from `tools/mlxctl/` with `uv tool install`. Do not install separate
MLX runtimes globally for mlxctl: `mlxctl runtime install` owns isolated exact
Runtime Installations.

## LaunchAgent

- Label: `io.nisavid.mlxd`
- Path: `~/Library/LaunchAgents/io.nisavid.mlxd.plist`
- `RunAtLoad`: `false`
- `KeepAlive`: `false`
- `Umask`: `0077`
- stdout and stderr: `~/Library/Logs/mlxctl/supervisor.log`

mlxctl generates a literal executable path and the private module target in
`ProgramArguments`. The LaunchAgent is registered but inactive. A mutation
that needs the Supervisor registers or kickstarts it and waits for the private
control socket. Read-only operations never activate it.

When mlxctl registers the LaunchAgent, what it does with the file depends on what
it finds. It keeps the path and SHA-256 digest of a file it wrote in operational
state.

| File found | mlxctl |
| --- | --- |
| None | Writes the file and records it. |
| Matches the record | Updates the file and records it. |
| No matching record, same content | Leaves the file, and does not record it. |
| No matching record, other content | Replaces the file so that `mlxd` can start, and does not record it. |

If a deployment owner adopts a file that mlxctl wrote without changing it, the
record still matches, and product removal deletes the file. Applying the
deployment again restores it.

`mlxctl supervisor stop` drains all Service Runs, stops the Gateway, replies to
the caller, closes the control service, and lets `mlxd` exit. `launchd` does not
restart it.

When `mlxd` is not running, `mlxctl supervisor stop` checks the process of every
recorded Service Run and stops the ones that still run. It fails, and keeps the
run's record, if one does not stop or cannot be identified.

## Product removal

`mlxctl remove` drains and stops the services, unregisters the LaunchAgent,
deletes its file if mlxctl wrote it, removes its client settings, and deletes its
own files in the folders below. A rerun plans from what is left.

- `mlxd` stops its own Service Runs. If `mlxd` is down, or restarted after a
  running service was deleted from `config.toml`, mlxctl stops the recorded
  process itself. It does the same when a process is still there after `mlxd`
  recorded its run as stopped, also when removal is run again. Before each signal it checks the process ID, the start time,
  and that the current user owns the process.
- Before it deletes state, mlxctl waits up to 30 seconds for `mlxd` to close its
  control socket, then checks the process of every recorded Service Run again.
- If `mlxd` still answers, or a recorded process still runs or cannot be
  identified, removal fails with `removal_interrupted` and keeps desired and
  operational state. The message names each such service and process ID.
- A client setting or Codex model catalog that no longer has the value mlxctl
  wrote stays, as do the settings of a client that was deleted from
  `config.toml` without `mlxctl client remove`. mlxctl then keeps `clients/` in its state directory, with the
  ownership records and backups, and deletes the rest. A later setup uses those
  records, so a removal after it can still restore the original values.
- The LaunchAgent file is deleted only if it is a regular file, not a link, and
  still matches the record. It is renamed and checked once more first, like the
  files below. Otherwise it stays, also when an mlxctl version
  without these records installed it. The job is unregistered either way, but
  macOS may register a file that stays again at the next login, inactive.

What removal deletes in the folders:

- It recognizes each file by the name that mlxctl gives it, and the configuration,
  database, and token also by their content. Everything else stays, as does a
  link. A `config.toml.lock` stays if it is not empty, an archived configuration if
  its SHA-256 is not its name, and a token if its mode is not `0600`. A folder is
  deleted only if it is empty.
- A Runtime Installation is deleted whole if its ownership marker is valid. So is
  an unfinished one: a folder that the current user owns, not a link, directly in
  `runtimes/`, named `.<installation ID>.staging-<32 hexadecimal digits>`.
  Any other folder there stays. So does either kind if any part of it is on
  another device than `runtimes/`, as a separate volume mounted there is, or cannot
  be read. A bind mount of the same file system has the same device and is not
  detected.
- Just before it deletes a file or a finished installation, removal renames it to
  `.<name>.mlxctl-removing-<32 hexadecimal digits>` and checks that it is still the
  one that was checked. The configuration and its archive, database, token, and lock file must also
  have the same size and modification time. If not, the entry gets its name back.
  Where that is not possible, for example for a file on a file system without hard
  links, removal fails, and the message has both paths. An entry with such a name
  always stays, and `stays` gives its earlier name. An unfinished installation is
  not renamed.
- If an item cannot be deleted, removal fails. The message has the full path of the
  item, and of what is left of an installation. A rerun finishes the job.
- Logs are deleted by name: `supervisor.log`, `<service>.log` for each service that
  is configured or has a recorded run, and their rotated files. In a shared log
  folder, that includes a file of the same name from another program.
- The Hugging Face cache, `~/.codex`, `~/.hindsight`, adopted models and runtimes,
  and everything in the `kept` list stay, even inside one of the folders. If
  `config.toml` has an adopted model or runtime, wherever it is, the file stays
  too, because only it says that the path is adopted. It goes once nothing in it is
  adopted. `runtime adopt` and `model adopt` refuse a path that is in one of the
  folders, or that holds one of them.
- If `config.toml` is not a valid mlxctl configuration, removal fails with
  `invalid_config` and deletes nothing. The message names the file, the problem,
  and the environment variable that sets its folder.
- Every command refuses a `state.sqlite3` whose tables do not have the columns of
  mlxctl's own, with `foreign_database`. It checks this before it makes a folder or
  sets a mode. If tables were added to mlxctl's own, mlxctl works, but removal
  leaves the database.
- If another process has locked the database, a command fails with `database_busy`,
  at once or after up to about 10 seconds. If mlxctl may not read or write the
  database or its folder, the code is `database_permissions`. Neither says whose
  database it is.

The plan's `removes` list has an entry for each folder, with the path and size of
each item. Its `stays` list has an entry for each folder and reason, with `count`,
up to five `names`, and a `note` on the folder's mode. The result repeats `stays`
with what is left. The confirmation covers the folders, the configuration and its
journal, the database, the token, Runtime Installations, and logs: if one appears
or goes, the plan has changed and needs a new confirmation. It does not cover
sizes, files that come and go such as locks, or what stays.

Removal that leaves something is still complete and exits with status 0. The
result has a `kept` list, which is empty if nothing stays. Each entry has `what`,
`path`, and `reason`, with `backup_path` where there is a backup and `command`
where a command deletes the item. It never holds the value of a setting.
Human-readable output ends with the same list. The plan has a `kept` list too,
with what is already known to stay. It cannot say yet which settings of the clients
that it removes have changed, so the result can list more.

## Owned paths

| Purpose | Default | Environment override |
| --- | --- | --- |
| Desired state | `~/.config/mlxctl/config.toml` | `MLXCTL_CONFIG_DIR` |
| SQLite state and socket | `~/.local/state/mlxctl/` | `MLXCTL_STATE_DIR` |
| Codex model catalog and ownership | `~/.local/state/mlxctl/clients/` | `MLXCTL_STATE_DIR` |
| Runtime Installations | `~/.local/share/mlxctl/runtimes/` | `MLXCTL_DATA_DIR` |
| Logs | `~/Library/Logs/mlxctl/` | `MLXCTL_LOG_DIR` |
| `uv` executable | Discovered from known absolute paths | `MLXCTL_UV_EXECUTABLE` |

Directories are user-owned, non-symlink directories with mode `0700`.
Supervisor and service logs are user-owned regular files with mode `0600`.

The Hugging Face cache remains shared and is not product-owned. mlxctl manages
its bytes through model-cache operations and reference checks.

## Ownership boundary

The deployment owner may:

- install or update the mlxctl package from an immutable systools revision;
- render and register the inactive LaunchAgent generated by the supported
  production composition;
- invoke `mlxctl setup` or other public CLI operations after installation;
- verify package entry points and inactive launchd registration.

The deployment owner must not author or mutate:

- `config.toml` service, model, runtime, Gateway, or client tables;
- isolated Runtime Installation directories;
- model cache contents;
- Codex provider or model-catalog settings and Hindsight settings that mlxctl owns;
- SQLite operational state or the control socket;
- live Service Runs or Gateway state outside the mlxctl interface.

This keeps `chezmoi apply` idempotent and prevents two systems from competing
over the same desired state.

## Control protocol

`mlxctl` and `mlxd` use a private, versioned, length-prefixed JSON protocol on
`~/.local/state/mlxctl/mlxd.sock`. Each connection negotiates v1, carries one
correlated operation, streams bounded progress frames, and returns one result
or stable error. Frames are size-bounded. The socket is loopback-equivalent
local IPC and is never exposed on a network interface.

Physical runtime and model operations receive durable operation identities.
Public v1 supports listing and inspecting those operations. It does not claim
resume or cancellation semantics that an owner cannot guarantee.

## Gateway and runtime processes

The Gateway binds to a literal loopback address, defaulting to
`127.0.0.1:8766`, and exposes OpenAI-compatible routes below `/v1`. Each
Inference Service process binds to a private dynamic loopback port. The public
request `model` field selects the stable service route. The Gateway sends the
runtime the model it was launched with and names the service in responses.

Several services may run concurrently. The Gateway does not start a stopped
service in response to traffic. Runtime processes are launched from exact
owned installations with validated argv, capabilities, cached model identity,
and revision/runtime-scoped trust grants.

## Deployment validation

A deployment change is complete only after these checks pass on a target Mac:

```sh
mlxctl --help
mlxd --help
mlxctl status
mlxctl runtime available
mlxctl setup --help
mlxctl supervisor start
mlxctl supervisor status
mlxctl supervisor stop
```

After configuring Codex, `mlxctl client inspect codex` must report a healthy
owned catalog, and `codex debug models` must list the selected route with the
same context cap without a fallback-metadata warning.

On the target Mac with the service running, send one bounded Codex request and
confirm its output or logs contain no fallback-metadata warning. If the
installed Codex exposes custom catalogs through app-server `model/list`, verify
the same route and context there as well; versions that return only the bundled
catalog use `codex debug models` as the custom-catalog acceptance surface.

When a model service is part of the deployment, also verify its exact Runtime
Installation, Model Revision, launch argv, Gateway route, `/v1/models`, one
bounded completion request, logs, metrics, and clean service stop. A status
read after stop must not reactivate `mlxd`.
