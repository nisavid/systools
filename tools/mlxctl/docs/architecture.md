# mlxctl architecture

mlxctl is a per-user local inference manager for Apple silicon. It manages
runtimes, exact model revisions, named inference services, one stable loopback
Gateway, and the Supervisor that owns durable work and live processes.

## Dependency direction

Dependencies point inward:

```text
interfaces -> application -> domain
infrastructure ----^          ^
```

- `domain` defines immutable resource identities, desired and observed states,
  evidence, validation, and domain errors. It imports no adapters.
- `application` defines typed commands, queries, outcomes, progress events,
  policies, and one operation and capability catalogue. It depends only on
  domain types and declared ports.
- `infrastructure` implements application ports for TOML configuration, SQLite
  state, Hugging Face Hub access, uv runtime environments, process and launchd
  control, probes, logs, and the Gateway.
- `interfaces` adapts the application operations to the Typer CLI, Textual TUI,
  Unix-socket control protocol, and JSON or NDJSON output. Interfaces contain
  no product behavior.

The CLI and TUI derive help, availability, confirmation, progress,
remediation, and contextual actions from the same operation catalogue. Parity
is a tested application contract, not duplicated UI work.

## Process boundaries

`mlxctl` performs local read-only queries and configuration edits without
starting any process. It can inspect config, persisted observations, launchd,
the control socket, and process identity while the Supervisor is stopped.

`mlxd` owns:

- the Supervisor and durable operation runner;
- the Gateway and its routes;
- Service Runs and private upstream ports;
- model and runtime installation, update, verification, repair, move, and
  pruning jobs;
- live observations, logs, metrics, and operation progress.

An explicit mutating command may start `mlxd` when required and reports that
action. Read-only commands never start it. The Supervisor remains running until
the user explicitly stops it. Stopping it drains the Gateway and Service Runs,
persists terminal state, and ends bounded operations safely.

Long physical operations have durable identities and journals. The invoking CLI
or TUI waits while the operation runs; `operation list` and `operation inspect`
show the recorded result. Public v1 does not claim detach, resume, or
cancellation semantics that an operation owner cannot guarantee.

## Persistence boundaries

- Strict round-trip TOML stores desired per-user, per-machine configuration.
  Semantic edits are locked, fully validated, backed up, and atomically
  replaced.
- SQLite in WAL mode stores operation journals, observed resource and run
  state, versioned snapshots, and metrics.
- Runtime logs are private, size-bounded, rotated, and correlated to Service Run
  IDs.
- Runtime Installations are immutable side-by-side environments under the
  per-user data directory.
- Model bytes stay in official Hugging Face or declared local caches. mlxctl
  records Model Installations, aliases, provenance, and references without
  claiming ownership of shared blobs.

## Control protocol

The local control protocol uses a mode-0600 Unix socket and verifies the peer's
user identity. Framed JSON messages carry a protocol version, request and
operation IDs, typed parameters, progress events, results, stable error codes,
and terminal results.

Protocol data-transfer objects are separate from domain types. Version
negotiation fails clearly before an incompatible command runs. Human prose and
terminal layout are not protocol contracts.

## Runtime management

Runtime Definitions and mlxctl-tested lock assets ship as package data for
`mlx_lm`, `mlx_vlm`, and `optiq`. A default Runtime Installation uses an exact
tested lock for its platform and Python line. A user may request another
upstream version as a probed `custom` installation.

Each Runtime Installation is staged in a new uv virtual environment, populated
with `uv pip sync`, probed for executable identity and semantic capabilities,
and atomically registered. Updates install side by side and switch only after
referenced Inference Services validate. Rollback keeps the previous
installation until it is safely pruned.

Each launch checks that the launcher's own path is inside the Runtime
Installation, then starts that path rather than the file it links to, because
Python finds an environment's packages from the path it was started as. A
launcher that is a link may leave the installation only if it is `bin/python`,
and only for the base Python that the environment's `pyvenv.cfg` names. The same
check runs before an `mlx_lm` or `mlx_vlm` environment is probed for installation
or adoption. It catches a launcher and a `pyvenv.cfg` that disagree. It does not
detect an environment where both were changed, and it does not vouch for the base
Python. Only the launcher is checked: not the installed packages, nor the Python
that OptiQ's console script runs with.

Launch options are negotiated against the exact installation before process
creation. An option is never emitted merely because its Runtime Definition
recognizes the name. OptiQ and the `mlx_lm` installation it delegates to are
recorded and probed as one compatibility bundle.

Probes are infrastructure observations of a component's liveness, readiness,
capabilities, or model information. They supply evidence about managed
resources rather than defining another managed resource.

## Model management

Model Revision identity is a repository ID and immutable commit SHA. An adopted
local Model Installation retains that identity and records its absolute path
and provenance separately; a local path or provenance manifest does not replace
the revision. Adoption verifies the external snapshot against the exact
revision's repository security evidence before persisting the installation.

Catalog and model operations use `huggingface_hub` APIs for search,
exact-revision snapshots, offline lookup, cache inventory, and safe deletion.
Installations are resumable, verify complete snapshot provenance, and become
ready atomically.

Model Alias removal, Model Installation uninstall, and Cached Revision
eviction are separate operations. Shared bytes are removed only through the
official cache API after reference and ownership checks.

Compatibility Assessments bind an exact Model Revision, Runtime Installation,
launch-option set, and machine. Evidence remains reported, declared, derived,
validated, conflicting, or unknown. Trust grants bind the exact revision,
accepted risk set, and runtime installation and never override known security
findings or integrity failures.

## Gateway

The Gateway is a Starlette ASGI application served inside `mlxd`. A
lifespan-managed HTTPX client forwards streamed responses event by event, without
buffering the whole reply. The Gateway binds only to configured loopback addresses and
routes the OpenAI-compatible `model` field by Inference Service name.

The Gateway sends each request with the model its Service Run was launched with,
and puts the service's name back in the `model` field of JSON responses and
streamed events, including `response.model`. Where an upstream error contains
the launched model, the Gateway replaces it with the service's name and leaves
the rest of the error text as it was. The Supervisor records the launched model
with the Service Run, so a recovered run receives the same model. A run recorded
without one gets no requests until it is restarted.

A request never changes what a server has loaded. The Gateway refuses a request
that sets `adapters`, `adapter`, `adapter_path`, or `draft_model`, removes those
fields when they are null, and always sends a body it has serialized itself.

Each Service Run receives a private dynamic Upstream Endpoint. The Gateway
stays healthy when an upstream fails, reports per-service readiness through
`/v1/models`, and returns stable actionable errors for stopped or unavailable
services. Requests never start services implicitly.

Managed clients use workload-profiled Gateway base URLs under
`/clients/<client>/profiles/<profile>/v1`. The profile resolves from mlxctl's
validated desired state and must target the request's service route. Before
forwarding, the Gateway replaces the supported generation and chat-template
fields with that profile's values. This makes the complete request policy
explicit even when a client cannot express the model profile natively. Runtime
acceptance still has to prove that the selected inference-engine path honors
those values. The ordinary
`/v1` endpoints apply no profile and leave generation fields as the client sent
them.

Request telemetry records admission, completion, active-request counts, and
service correlation. Lifecycle and pressure telemetry record state transitions.
Prompt and response content, authorization headers, and token payloads are not
recorded.

## Resource admission and pressure

Model inspection and guided setup combine exact model-weight evidence,
architecture-aware KV and runtime-state projections, requested context and
concurrency, current machine memory, and a system reserve. The resulting fit is
likely, borderline, no-fit, or unknown and includes its assumptions. The setup
plan blocks a known no-fit selection and makes uncertain evidence visible before
confirmation.

The setup plan also holds every desired-state setting and trust grant that its
due steps write, before and after. It shows none for finished steps. Setup runs
its configuration steps through the same operations as the CLI, each confirmed
with the fingerprint of the state under review. Before each step it compares
desired state and trust grants with what the last step left, and it stops on
any other change. It compares them once more before it reports that setup is
complete.

A step counts as finished only if its latest run finished with the inputs in the
plan. Each run marks its step as due before it changes anything, and product
removal does the same for the steps it undoes. Starting the service and sending
the verification request never count as finished, so every setup does both. The
request passes when the model generates any text, as an answer or as reasoning,
because a thinking model can reach the token limit before it answers. Setup
accepts only a run that has the service's current configuration. The Supervisor
reports that, or why it cannot tell, when it is asked to start a service that
already runs. Product removal itself plans from what is registered, running, and
configured, and from the files that it recognizes in mlxctl's folders. The plan,
the deletion, and the tests use one table of those files,
`src/mlxctl/infrastructure/owned_files.py`, so a new file that mlxctl writes needs
a rule there.

Draining and stopping a service, and stopping the Supervisor, use the service
stored with its live Service Run once `config.toml` no longer defines it. So a
service deleted from the file while it runs can still be stopped and removed.

Per-service admission is bounded and returns a stable retryable
response at the concurrency limit.

Critical memory pressure immediately blocks new starts and sheds new Gateway
work while bounded in-flight requests finish. The Supervisor may then stop the
least-recently-used idle Service Runs until pressure recovers, but never stops a
Pinned Inference Service automatically. If only pinned or busy services remain,
it keeps shedding work and presents an exact operator stop plan. Every pressure
decision and lifecycle action is journaled and visible in CLI and TUI.

## User interfaces

The CLI uses Typer and Rich for nested resource commands, shell completion,
contextual help, TTY-aware human output, and deterministic versioned JSON or
NDJSON.

The TUI uses Textual screens, a command palette, reactive snapshots, background
workers, contextual actions, confirmation, working-state feedback, and
notifications. It calls the same application operations as the CLI.

Observation commands exit zero when the observation itself succeeds, even when
the reported resource is stopped or degraded. `mlxctl check` and
`mlxctl service check` additionally exit nonzero when their health policy
fails. `mlxctl service start` and `mlxctl service restart` exit nonzero when the
new Service Run is rejected or fails to start. Invalid invocation and failed
observation also exit nonzero.

## Verification seams

Tests exercise externally meaningful boundaries:

1. installed CLI subprocess stdout, stderr, and exit status;
2. the versioned Unix-socket protocol;
3. public TOML load and save behavior;
4. exact runtime argv against fake executables;
5. loopback Gateway HTTP and streaming behavior;
6. PTY-driven TUI flows and the pure screen-state model.

Unit tests may support these seams, but private helper structure is not a
compatibility contract.
