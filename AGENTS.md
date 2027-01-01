# Repository instructions

## Route work by context

Read `GLOSSARY-MAP.md` before planning or editing. For every changed
`tools/<tool>/` path, read that tool's `GLOSSARY.md`. Root-wide work has no
product glossary unless the map assigns one. Use the selected context's
vocabulary in code, tests, documentation, issues, and commits.

Treat each `tools/<tool>/` directory as an independent product boundary. Keep
tool-specific source, tests, package metadata, locks, documentation, and
licenses inside that directory. Keep the repository root limited to shared
navigation, policy, and tooling. A new ordinary tool belongs at
`tools/<tool>/`; a nested Git repository or submodule is a separate project.

When a change crosses tool boundaries, name each affected context and validate
each one independently. Coordinate changes to external deployment contracts
with the repository that owns the deployment before publication.

## Preserve the documentation contracts

- `README.md` files are human-facing entrypoints. Route readers by goal and
  keep commands and behavioral claims verified against the current product.
- `GLOSSARY.md` files define agent-facing domain language. Update them only when
  the domain model changes.
- `AGENTS.md` contains executable agent instructions. Keep each rule
  repository-specific, checkable, and in one authoritative location.
- Put detailed contracts, research, and long-form guidance under the owning
  tool's `docs/` directory.

Update the root tool index when a tool becomes usable. Use repository-relative
paths and public URLs in committed prose.

## Validate the owning subproject

Use the declared uv version and run the locked checks for `tools/mlxctl/`
from that directory:

```sh
sh scripts/check.sh
sh scripts/check-wheel.sh
```

Read the development section in `tools/mlxctl/README.md` for toolchain
selection, supported interpreters, and what these checks establish. Keep
local and hosted validation on these same scripts.

mlxctl presents every bundle in `bundles.json` as tested. Do not merge a change
to a bundle or its lock until that runtime's `runtime-bundles` job has passed on
the exact lock being merged. GitHub does not enforce this, because the job is not
a required check. If models cannot run on the hosted runner, treat no bundle as
tested and ask the maintainer about a real Mac.

The job leaves out `mlx_vlm`, whose locked server crashes on the first image
request on the hosted runner (https://github.com/nisavid/systools/issues/67).
Treat that bundle as untested. Do not merge a change to it or its lock unless the
same change puts `mlx_vlm` back into the job and that job passes. A green run
without it says nothing about `mlx_vlm`.

Changes to the deployment contract also require validation in the dotfiles
repository and a scoped installation check.

Every change requires `git diff --check`. Commit messages follow the
Conventional Commit policy enforced by `cog.toml` and the repository hooks.

## Agent skills

### Issue tracker

Track repository work in `nisavid/systools` GitHub Issues. Read
`docs/agents/issue-tracker.md` before ticket operations.

### Triage labels

Use the five canonical triage labels in `docs/agents/triage-labels.md`.

### Domain docs

This repo has one context per tool. Read `docs/agents/domain.md` for the
existing context map, glossary locations, and ADR consumer rules.
