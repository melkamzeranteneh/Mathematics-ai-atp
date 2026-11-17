# Codebase Map (project-owned code, branch: `study`)

This document explains the repository's own source/config files by area. It is intended as a practical map for maintainers and new contributors.

## 1. Root-level files

### `README.md`
- Project introduction, goals, and quickstart instructions.
- Documents package layout, core components (hybrid reasoner/GNN/PLN), dependency setup via `uv`, CLI prover usage, API endpoints, persistent formal-search endpoints, and Docker usage.
- **Note:** references `./scripts/run_prover.sh` but the actual script is `scripts/run_proover.sh` (typo).

### `main.py`
- Minimal placeholder entrypoint: prints `Hello world`.
- Not used by the main proving/API workflows.

### `pyproject.toml`
- Project metadata (`mathematics-ai-atp`, Python >= 3.11).
- Declares core dependencies (torch, torch-geometric, faiss-cpu, pantograph git source, fastapi/uvicorn, pydantic, huggingface-hub, etc.).
- Defines optional extras `cpu` and `gpu` with uv conflict/index configuration to control PyTorch source selection.
- `setuptools.packages.find` includes `maths_ai*` and excludes `data`, `experiments`, `tests`.
- Adds dev dependency group with pytest.

### `uv.lock`
- Resolved dependency lockfile for reproducible installs (large file; includes multiple platform/index resolutions).

### `requirements.txt`
- Small dependency subset (not comprehensive vs `pyproject.toml`).
- Useful as a lightweight reference but not sufficient for full project runtime.

### `docker-compose.yml`
- Orchestrates services: `asset-fetch`, `api`, `core` (batch profile), `experimental` (profile), `training` (profile).
- Mounts shared volumes for models/corpus and formal state; wires env vars for model/corpus/config/Lean/PeTTa paths.
- Exposes API on host port `${MATHS_AI_API_HOST_PORT:-8000}`.

### `.gitignore`
- Ignores common Python/build artifacts and project-specific generated/state dirs (e.g. `.venv`, caches, outputs, formal run dirs, etc.).

### `.dockerignore`
- Limits Docker build context by excluding unnecessary files/artifacts.

### `.python-version`
- Pins Python version hint for tooling (3.11 ecosystem).

### `LICENSE`
- Repository license text.

## 2. CI and automation

### `.github/workflows/ci.yml`
- GitHub Actions workflow triggered on pull requests to `main`.
- Sets up Python 3.11, uv, Lean (elan/lake), installs dependencies with `uv sync --no-dev --extra cpu`, installs project editable without deps, and runs `uv run --no-sync pytest maths_ai -v --tb=short`.

## 3. Scripts (`scripts/`)

### `scripts/fetch_assets.py`
- Asset bootstrap utility for HuggingFace-hosted model/corpus snapshots.
- Reads YAML configs from `MATHS_AI_MODEL_CONFIG` and `MATHS_AI_CORPUS_CONFIG` (defaults under `maths_ai/config/...`).
- Downloads via `huggingface_hub.snapshot_download` into `MATHS_AI_DATA_ROOT` and writes `.snapshot_revision` markers for idempotent reuse.
- Supports optional `HF_TOKEN`; exits with clear errors on missing config/failed resolution/download.

### `scripts/run_proover.sh`
- Bash wrapper intended to run `maths_ai.hybrid_reasoner.joint_inference` using `.venv/bin/python`.
- Sets `PYTHONPATH` to current directory and sources elan env if present.
- **Issues:** filename/README mismatch (`proover` vs `prover`), relies on current working directory layout.

## 4. Docker (`docker/`)

### `docker/Dockerfile`
- Multi-stage build (`base`, `core`, `experimental`, `training`) based on `swipl:stable`.
- `base` installs system deps, elan/Lean toolchain, uv, builds Lean project in `/opt/lean_project`, syncs Python env (CPU torch extra), builds/pins Pantograph backend, installs PeTTa and vendored PeTTaChainer, prepares runtime user/dirs.
- `core` copies app/scripts/docker helpers and defaults to API server command.
- `experimental` additionally copies `experiments/`.
- `training` re-syncs torch for GPU-capable environment.

### `docker/entrypoint.sh`
- Container entrypoint: detects preloaded assets in `/data`, runs `scripts/fetch_assets.py` if needed (unless `skip-fetch`), then execs provided command.
- Defaults are command-driven (API in core image CMD, batch/other commands via compose overrides).

### `docker/commands/*.sh`
- Helper command wrappers for common container workflows:
  - `build-corpus.sh`, `build-index.sh`, `prepare-dataset.sh`, `train.sh`, `evaluate.sh`, `infer.sh`, `prove.sh`
- (Thin wrappers around package modules/scripts; intended for operational convenience inside images.)

### `docker/DOCKER.md`
- Documentation for Docker build/run architecture and usage patterns.

### `docker/pantograph-repl`
- Wrapper/support binary/script asset used by Docker build to integrate Pantograph executable.

## 5. Core Python package (`maths_ai/`)

### `maths_ai/__init__.py`
- Package marker (empty).

### `maths_ai/healthcheck.py`
- Docker/runtime health probe script.
- Checks `DATA_ROOT` and `LEAN_PROJECT_PATH` existence, queries local `/health` endpoint, and exits 0 only when API reports ready.

## 5.1 Core config and shared models

### `maths_ai/core/__init__.py`
- Re-exports core config symbols (`settings`, `Settings`, path constants).

### `maths_ai/core/config.py`
- Central configuration: root/data/Lean/model paths, API settings, DTS/formal-runs paths, proof depth defaults.
- Most paths/settings are env-overridable (e.g. `MATHS_AI_DATA_ROOT`, `MATHS_AI_LEAN_PROJECT`, `MATHS_AI_GNN_*`, `MATHS_AI_API_*`, `MATHS_AI_*DTS*`, `MATHS_AI_FORMAL_RUNS_DIR`).

### `maths_ai/data_models/__init__.py`
- Exposes proof component datatypes.

### `maths_ai/data_models/proof_components.py`
- Shared schema/types for proof search:
  - `Goal` (expression + hypotheses)
  - `GoalState` (goal, depth, tactic path)
  - `STV` (strength/confidence with `score = strength*confidence`)
  - `TacticCandidate`
  - `RankedSubgoal` (goal, STV, GNN probability, combined rank)

## 5.2 Data/util placeholders and helpers

### `maths_ai/data/__init__.py`
- Empty package marker.

### `maths_ai/data/preprocessing.py`
- Placeholder preprocessing/builders (`Preprocessor`, `AstBuilder`, `GraphExpressionBuilder`, `AbstractionLayerBuilder`) with minimal/no-op logic.

### `maths_ai/data/data_repr.py`
- Graph expression and conversion utilities (`GraphExpr`, NetworkX/PyG graph builders, JSON loader helpers) for Lean expression representations.

### `maths_ai/utils/__init__.py`
- Empty package marker.

### `maths_ai/utils/repr_builder.py`
- Placeholder builder classes for atomspace/DAG/hypergraph representations.

## 5.3 GNN inference subsystem

### `maths_ai/gnn_inference/__init__.py`, `__main__` (if present under package paths), scripts/tests packages
- GNN inference package and entry/support modules.

### `maths_ai/gnn_inference/inference_engine.py`
- `GNNModelEngine` high-level wrapper:
  - loads from bundle (`from_bundle`) or separate tactic/argument checkpoints + config/metadata,
  - loads lemma index/corpus (or empty fallback index),
  - constructs `GNNPredictor` pipeline and exposes `inference(goal_expression, top_k)` returning `TacticCandidate` list.

### `maths_ai/gnn_inference/model.py`
- `GNNPredictor` adapter around `atp_lean_gnn.inference.InferencePipeline`.
- Provides `predict_tactics_with_arguments(...)` delegation.

### `maths_ai/gnn_inference/ACCURACY_ANALYSIS.md`
- Notes on previously fixed critical bugs, remaining architectural limitations, and recommended next steps for retraining/improvements.

### `maths_ai/gnn_inference/atp_lean_gnn/*`
- Core GNN implementation (large): parsing/preparation/training/inference, argument selection, premise scoring/pooling, lemma corpus/index, bundle/config handling, logging/analysis/reporting, CLI/utilities.
- This is the main ML/data engineering subsystem backing tactic prediction and argument retrieval.

### `maths_ai/gnn_inference/scripts/*`
- Operational/research scripts for dataset prep, training, evaluation, lemma corpus/index building/extraction, inference runs, audits/analysis.

### `maths_ai/gnn_inference/tests/*`
- Unit/integration-style tests covering parser/audit, dataset prep, graph pipeline, training/premise scoring/pool/index/corpus/inference/logger/run analysis, etc.

### `maths_ai/gnn_inference/runs/*`, `models/*` (if present locally)
- Expected artifact locations (checkpoints, indexes, corpora, bundles) referenced by config/scripts; may be downloaded/mounted rather than committed.

### `maths_ai/config/models/*.yaml`, `maths_ai/config/corpus/*.yaml`
- YAML configs consumed by asset fetcher and runtime/config selection (model/corpus source metadata and local subdirs).

## 5.4 PLN inference subsystem

### `maths_ai/pln_inference/__init__.py`
- Exposes `PLNInference`, `PLNResult`.

### `maths_ai/pln_inference/model.py`
- `PLNInference` single-query symbolic evaluator:
  - prepares PeTTaChainer workspace/import layout,
  - probes availability/initialization with a known-fact query,
  - renders MeTTa source (imports, axioms, hypotheses, query),
  - executes `petta` subprocess with timeout,
  - extracts STVs from post-query output only,
  - classifies statuses (`ok`, `no_stv_found`, `log_error_no_stv`, `timeout`, `petta_unavailable`, `render_error`) and returns deterministic fallback by default (optional exploratory fallback).

### `maths_ai/pln_inference/metta/translator/*`
- Translator/parser/renderer/runner modules and CLI/tools for converting Lean-like expressions/problems to MeTTa/PLN query forms and extracting/ranking STV results (used by `PLNInference` and tests).

### `maths_ai/pln_inference/metta/axioms/*`
- Axiom/import MeTTa assets (including PeTTaChainer import header and Metamath axioms).

### `maths_ai/pln_inference/metta/scripts/*`, `tests/*`
- Helper scripts and tests for translator/PLN behavior (including Thompson sampler-related tests under metta tests).

### `maths_ai/pln_inference/tests/*`
- PLN model/integration tests for query rendering, output parsing, fallback/status behavior, and runtime integration assumptions.

## 5.5 Hybrid reasoner

### `maths_ai/hybrid_reasoner/__init__.py`
- Exports `HybridReasoner`, hypergraph classes/protocols/executors.

### `maths_ai/hybrid_reasoner/hypergraph.py`
- AND-OR proof hypergraph implementation:
  - node/edge/status models, state fingerprinting for cycle detection,
  - edge creation and propagation (status + combined rank),
  - frontier selection, proof trace reconstruction, graph summaries.
- Includes `TacticOutcome`, `TacticExecutor` protocol, and `NullTacticExecutor`.

### `maths_ai/hybrid_reasoner/joint_inference.py`
- Main hybrid search implementation and CLI:
  - `PantographExecutor` applies tactics to Lean states via Pantograph server.
  - `HybridReasoner` orchestrates GNN prediction, tactic execution, PLN ranking, DTS-based fallback handling/observation, and best-first expansion loop.
  - `_start_state` reconstructs goal states (including hypotheses/intros) and sanitizes inaccessible Lean names.
  - `prove`/`_expand` implement bounded search with max depth/node safeguards.
  - `main` CLI parses args, creates Pantograph server, restores/persists DTS state, runs search, prints/plots results.

### `maths_ai/hybrid_reasoner/live_state.py`, `pantograph_adapter.py`, `tests/*` (if present in some branches/files)
- Live-state adaptation and Pantograph integration helpers/tests exist in parts of the codebase history/branches; on this branch the core runtime path is centered in `joint_inference.py` and `hypergraph.py` plus package modules present locally.

## 5.6 API service

### `maths_ai/api/__init__.py`
- API package marker.

### `maths_ai/api/__main__.py`
- CLI entrypoint to run the FastAPI app with uvicorn (`python -m maths_ai.api`), honoring configured/default host/port and CLI overrides.

### `maths_ai/api/schemas.py`
- Pydantic request/response models for:
  - proof requests/responses and termination reasons,
  - tactic prediction and PLN evaluation,
  - health response,
  - persistent formal-search/replay envelopes and typed submodels.
- Includes validation helpers (non-empty stripping) and conversion from proof graph to API response.

### `maths_ai/api/app.py`
- FastAPI application factory and route handlers.
- Wires lifespan startup/shutdown for default or injected service factory and formal-search manager.
- Maps domain/input failures to HTTP errors (`400/404/409/422/503/500`) and exposes health/prove/GNN/PLN/formal-search/formal-replay endpoints.

### `maths_ai/api/service.py`
- Service/runtime orchestration layer:
  - `InferenceService` wraps `HybridReasoner` with proof/GNN/PLN/DTS locks and replay/verification support.
  - Proof replay executes trace steps in Pantograph and performs a Lean declaration compile with `warningAsError` for stronger verification.
  - `FormalSearchManager` persists async formal-search runs, recovers interrupted runs, supports start/get/retry/cancel/verify/replay-validation.
  - `build_default_service` constructs the real components (Pantograph server, HybridReasoner, DTS restore, PeTTa initialization).

### `maths_ai/api/tests/*`
- API tests (including fallback/hybrid behavior tests) validating endpoint contracts and service behavior.

## 6. Tests and experiments

### `tests/` (root)
- Top-level tests present in this workspace snapshot (small set compared to package-local tests in `maths_ai/*/tests`).

### `experiments/`
- Research/prototype subprojects and documentation:
  - `experiments/atp-lean-gnn/` — standalone/experimental GNN pipeline package, docs, scripts, tests, and analysis utilities (overlaps conceptually with in-package `maths_ai.gnn_inference/atp_lean_gnn`).
  - `experiments/Math-Classifier/` — Laya/math-classifier experiment code and README.
  - Experiment docs (`project_alignment.md`, architecture/roadmaps/issues in subdirs) capture exploratory design and evaluation work.

## 7. `lean_project/`
- Lean project workspace used for Pantograph/Lean execution and proving environment.
- Contains project configuration and a large `.lake/packages/` vendored dependency tree (Mathlib, Batteries, Aesop, etc.) in this snapshot. These are upstream dependencies, not primary project-authored source files.
