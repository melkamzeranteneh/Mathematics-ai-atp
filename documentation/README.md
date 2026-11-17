# Mathematics-ai-atp Documentation (branch: `study`)

This `documentation/` folder was created on the **`study`** branch to explain the repository as it exists in this workspace, summarize work happening across branches, and report code issues/bugs found during review.

## Contents

- [`project-overview.md`](project-overview.md) — High-level architecture, runtime flow, and how the pieces fit together.
- [`branches.md`](branches.md) — Summary of local/remote branches and notable work/deltas relative to `origin/main`.
- [`codebase-map.md`](codebase-map.md) — File-by-file/module-by-module explanation of the repository's own source code.
- [`bugs-and-issues.md`](bugs-and-issues.md) — Bugs, risks, inconsistencies, and maintenance issues observed in the current codebase.

## Scope notes

- The repository contains vendored third-party code under `lean_project/.lake/packages/` (Mathlib, Batteries, Aesop, etc.). These are external dependencies managed by Lean/Lake; this documentation focuses on **project-owned code** (`maths_ai/`, `scripts/`, `docker/`, `.github/`, root config files, `tests/`, and `experiments/` authored in-repo) rather than documenting every vendored upstream file.
- The current checked-out branch is **`study`** (created from `docker-configuration` at commit `9c4b027` / tip context `199dcd7` on `origin/docker-configuration` during analysis).

## Quick start (from existing repo docs)

- Install deps: `uv sync` then `source .venv/bin/activate` and `uv pip install -e .`
- Run CLI prover: `./scripts/run_proover.sh --goal_statement "..."` (requires Lean/Pantograph assets/models)
- Run API: `uv run python -m maths_ai.api` (default port from config/env)
- Docker API: `docker compose up` then query `/health`, `/prove`, etc.

See [`project-overview.md`](project-overview.md) and [`codebase-map.md`](codebase-map.md) for details and caveats.
