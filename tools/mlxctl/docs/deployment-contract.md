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

### Order and processes

`mlxctl remove` shows its plan and asks you to confirm it. Then it drains and
stops every service, unregisters the Supervisor LaunchAgent, and deletes the
LaunchAgent file if mlxctl wrote it. Next, it removes its settings from clients
and deletes its own files in mlxctl's four folders (configuration, state, data,
and logs). A rerun plans from what is left. After removal, uninstall the
command with `uv tool uninstall mlxctl`.

- `mlxd` stops its own Service Runs.
- mlxctl stops a recorded service process itself if `mlxd` is down, if the
  process outlived the Supervisor, or if the Supervisor could not stop it. It
  also does this if `mlxd` restarted after a running service was deleted from
  `config.toml`, or if a process is still there after `mlxd` recorded its run
  as stopped. Each rerun looks for these processes again.
- Before each signal, mlxctl checks that the process ID, the start time, and
  the owner (the current user) all match the record.
- Before it deletes state, mlxctl waits up to 30 seconds for `mlxd` to close
  its control socket. It then checks the process of every recorded Service Run
  again, and deletes state only when every such process is gone.

### What removal deletes

- mlxctl deletes only files that it recognizes as its own, and deletes a folder
  only if that leaves it empty. It recognizes each file by the name mlxctl
  gives it, and checks the configuration (`config.toml`), database
  (`state.sqlite3`), and token (`gateway.token`) by content as well.
- `config.toml` is deleted like mlxctl's other files, also if a model or
  runtime was adopted.
- mlxctl deletes its LaunchAgent file,
  `~/Library/LaunchAgents/io.nisavid.mlxd.plist`, only if it is a regular file
  and not a link. mlxctl must also have a record of writing it, and the file
  must still match that record, with no changes since.
- A finished Runtime Installation is deleted whole if its ownership marker is
  valid. An unfinished one, left by an install that was cut off, is also
  deleted whole if it is a folder directly in `runtimes/`, is not a link, is
  owned by the current user, and is named
  `.<installation ID>.staging-<32 hexadecimal digits>` (for example,
  `runtimes/.optiq-0.3.3.staging-` with 32 more characters).
- Logs are deleted by name: `supervisor.log`, `<service>.log` for each service
  that is configured or has a recorded run, and their rotated files. In a
  shared log folder, this includes a file of the same name from another
  program.
- Just before mlxctl deletes a file (including the LaunchAgent file) or a
  finished installation, it renames it to
  `.<name>.mlxctl-removing-<32 hexadecimal digits>` (for example,
  `.config.toml.mlxctl-removing-` with 32 more characters). It then checks that
  the entry is still the one it checked before. The configuration, its archive,
  the database, the token, and the lock file must also have the same size and
  modification time. If not, mlxctl gives the entry its name back. An
  unfinished installation is not renamed.

### What stays

- Any file that mlxctl does not recognize stays, as does any link. An
  unrecognized file keeps its folder. Often that is only a `.DS_Store` from
  Finder. It does no harm, and you can delete the folder yourself.
- `config.toml.lock` stays if it is not empty. An archived configuration stays
  if the SHA-256 of its content does not match its name. `gateway.token` stays
  if its mode is not `0600`. If tables were added to mlxctl's own tables in
  `state.sqlite3`, mlxctl works, but removal leaves the database.
- A renamed `.mlxctl-removing-` entry that is left behind always stays, for
  example if removal was cut off after the rename or could not give the entry
  its name back. `stays` gives its earlier name, so you can rename it back or
  delete it.
- Any folder in `runtimes/` that is not a valid finished installation or a
  matching staging folder stays, because mlxctl cannot tell that it made it.
  That includes an install cut off at the very end, when the folder already has
  its final name but no ownership marker yet.
- A finished or unfinished installation stays whole if any part of it is on
  another device than `runtimes/` (such as a separate volume mounted inside it)
  or cannot be read (such as an unreadable folder). If a separate volume is
  mounted in an installation, unmount it and run `mlxctl remove` again. A bind
  mount of a folder on the same file system has the same device and is not
  detected, so unmount it before you remove mlxctl.
- Downloaded models stay in the shared Hugging Face cache. That cache,
  `~/.codex`, `~/.hindsight`, and everything in the `kept` list stay, even
  inside one of mlxctl's folders.
- Adopted models and runtimes outside mlxctl's four folders are never touched.
  After a later `mlxctl setup`, adopt them again if you still want to use them.
- A client setting or Codex model catalog that no longer has the value mlxctl
  wrote is yours now and stays. Settings of a client that was deleted from
  `config.toml` without `mlxctl client remove` also stay. mlxctl then keeps
  `clients/` in its state directory (`~/.local/state/mlxctl/clients/`), with
  the ownership records and backups of the files from before mlxctl changed
  them, and deletes the rest. A later `mlxctl setup` picks up those records,
  so a removal after it can still restore the original values. Otherwise,
  delete that folder when you no longer need the backups.
- The LaunchAgent file stays if any of the deletion checks above do not hold,
  including every file installed by an mlxctl version without those records.
  The `Kept` list gives the `rm` command. If a tool such as chezmoi manages
  the file, remove it there. The Supervisor job is unregistered either way, but
  macOS may register a file that stays again at the next login, inactive
  (without starting `mlxd`).
- mlxctl sets its folders to mode `0700`, so only you can open them, and does
  not record the earlier mode. If a folder that stays should be open to others,
  change its mode with `chmod`.

### When removal stops or fails

- If the path of an adopted model or runtime is one of mlxctl's four folders,
  is in one, or holds one, removal stops with `adopted_path` before it changes
  anything. This is also so if the path does not exist now, because it may only
  be out of reach, for example on a volume that is not mounted. The message
  names the path and the folder. `runtime adopt` and `model adopt` refuse a
  path that is in one of the folders or that holds one. So this overlap comes
  from a changed folder setting, an edited `config.toml`, or a runtime that was
  adopted with an older mlxctl version.

  If the adopted folder is in one of mlxctl's folders and you want to keep it,
  first move it out. Then, in every case, unregister it: for each service that
  uses it, run `mlxctl client remove` for the clients of that service and then
  `mlxctl service remove`. Next, run `mlxctl model uninstall NAME` or
  `mlxctl runtime remove NAME`. Then run `mlxctl remove` again. It may delete
  what is still in that folder.
- If `config.toml` is not a valid mlxctl configuration, for example because
  `MLXCTL_CONFIG_DIR` names another program's folder, removal fails with
  `invalid_config` and deletes nothing. The message names the file, the
  problem, and the environment variable that sets its folder.
- Every command refuses to open a `state.sqlite3` whose tables do not have the
  columns of mlxctl's own, with `foreign_database`. It checks this before it
  makes a folder or sets a mode.
- If another process has locked the database, a command fails with
  `database_busy`, at once or after up to about 10 seconds, and says that the
  database is in use. Try again in a moment. If mlxctl may not read or write
  the database or its folder, it fails with `database_permissions`, and the
  message says so. Neither error says whose database it is.
- A Supervisor that you have not restarted since an older mlxctl version keeps
  using the old code. It cannot stop a running service that you deleted from
  `config.toml`, so `mlxctl remove` and `mlxctl supervisor stop` both fail. Put
  the service back in `config.toml` and run `mlxctl remove` again.
- If `mlxd` still answers, or if a recorded process still runs or cannot be
  identified, removal fails with `removal_interrupted` and keeps desired and
  operational state. The message names each such service and process ID.

  Check the process with `ps -p PID`, stop it if it is the service, and run
  `mlxctl remove` again. If mlxctl cannot tell whether it is still the service
  and the process is another program, restart the Mac before you run
  `mlxctl remove` again. A process that starts after the restart cannot be the
  recorded one. If mlxctl has no start time for the service, the message says
  so. Then mlxctl can only tell once no program has that process ID, so quit
  the other program or restart the Mac.
- If mlxctl cannot give a renamed entry its name back, for example for a file
  on a file system without hard links, removal fails, and the message has both
  paths.
- If an item cannot be deleted, removal fails. The message has the full path of
  the item, and of what is left of an installation. A rerun finishes the job.

### Plan and result

The plan's `removes` list has an entry for each folder, with the path and size
of each item. Human-readable output lists them under `Deletes`. The plan's
`stays` list has an entry for each folder and reason, with `count`, up to five
`names`, and a `note` on the folder's mode. Human-readable output lists them
under `Stays`, with the reason. The plan has a `kept` list too, with what is
already known to stay. It cannot say yet which settings of the clients that it
removes have changed, so the result can list more.

The confirmation covers the folders, the configuration and its journal, the
database, the token, Runtime Installations, and logs. If one appears or goes,
the plan has changed and needs a new confirmation. It does not cover sizes,
files that come and go such as locks, or what stays.

Removal that leaves something is still complete and exits with status 0. The
result repeats `stays` with what is left. It also has a `kept` list, which is
empty if nothing stays. Each `kept` entry has `what`, `path`, and `reason`,
with `backup_path` where there is a backup and `command` where a command
deletes the item. For a client setting, the entry names the setting, its file,
and the backup. It never holds the value of a setting. Human-readable output
ends with the same list under `Kept` when something stays.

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
