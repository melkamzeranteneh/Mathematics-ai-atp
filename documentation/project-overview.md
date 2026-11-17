# Project Overview (branch: `study`)

## What this repository is

`Mathematics-ai-atp` is a research/prototype codebase for **hybrid automated theorem proving** in Lean. It combines:

1. **GNN-based tactic/argument prediction** (`maths_ai.gnn_inference`) — predicts tactic families and premise/argument selections for a goal.
2. **PLN/MeTTa symbolic scoring** (`maths_ai.pln_inference`) — evaluates/ranks subgoals using PeTTa + PeTTaChainer when available, with fallback behavior.
3. **AND-OR proof search / hypergraph reasoning** (`maths_ai.hybrid_reasoner`) — explores tactic applications, tracks subgoal dependencies, propagates statuses/ranks, and reconstructs proof traces.
4. **Lean/Pantograph execution** — applies tactics to real Lean goal states via Pantograph server APIs.
5. **HTTP API service** (`maths_ai.api`) — exposes proving and component inference endpoints, including a persistent formal-search flow.

## High-level architecture

```text
Client / CLI / API request
        │
        ▼
HybridReasoner.prove(goal)
        │
        ├─ GNN engine predicts top-k tactics (+ args/probabilities)
        ├─ Pantograph executor applies each tactic to Lean state
        │    ├─ success + no subgoals => branch closed (QED)
        │    └─ success + subgoals    => new obligations
        ├─ PLN ranks/evaluates subgoals (STV score = strength * confidence)
        │    └─ fallback/DTS sampling may influence exploration in some paths
        └─ ProofHypergraph stores AND-OR structure, propagates status/rank
                │
                ▼
        solved proof trace / exhausted / budget-limited summary
```

## Core runtime components

- **`maths_ai.core.config`**: central paths/settings, env-var overrides for data/model/Lean/API/DTS locations.
- **`maths_ai.data_models.proof_components`**: shared typed contracts (`Goal`, `GoalState`, `STV`, `TacticCandidate`, `RankedSubgoal`).
- **`maths_ai.gnn_inference`**:
  - `inference_engine.py` wraps model loading and exposes `inference(goal_expression, top_k)`.
  - `model.py` adapts `atp_lean_gnn` inference pipeline.
  - `atp_lean_gnn/` contains the actual GNN training/inference/data/lemma-index implementation (large subsystem).
- **`maths_ai.pln_inference.model`**: `PLNInference` renders MeTTa queries, runs `petta`, extracts STVs, handles fallback/status classification, and probes initialization.
- **`maths_ai.hybrid_reasoner.hypergraph`**: graph data structures, AND/OR semantics, propagation, frontier ranking, proof trace extraction.
- **`maths_ai.hybrid_reasoner.joint_inference`**: search loop, tactic application orchestration, PLN ranking integration, DTS fallback handling, CLI entrypoint.
- **`maths_ai.api`**: FastAPI app, schemas, service wrapper with locks, replay/verification support, and persistent formal-search manager.

## Data/model assets and external dependencies

The system depends on external/runtime assets that are often **not present in the repo checkout**:

- **Lean project/toolchain** (expected at `lean_project/` or configured path) and Lake-built artifacts.
- **Pantograph** server/executable integration for real tactic execution.
- **GNN checkpoints/config/bundle, lemma corpus/index** (paths configured in `config` and/or env vars; often downloaded via `scripts/fetch_assets.py`).
- **PeTTa + PeTTaChainer** for real PLN scoring; without them PLN falls back (degraded behavior).

This means many end-to-end flows require environment setup beyond `pip/uv install`.

## API surface (current branch)

Defined in `maths_ai.api.app`:

- `GET /health` — readiness/liveness + PeTTa availability info.
- `POST /prove` — synchronous search request (with optional per-request bounds/timeout).
- `POST /gnn/predict_tactic` — standalone GNN tactic prediction.
- `POST /pln/evaluate` — standalone PLN scoring.
- `POST /formal-search/start` — start persistent async search run.
- `POST /formal-search/{run_id}/retry` — retry interrupted/failed/cancelled run.
- `GET /formal-search/{run_id}` — fetch run state/result snapshot.
- `POST /formal-search/{run_id}/cancel` — cancel active run.
- `POST /formal-replay` — replay/verify proof trace (optionally bound to stored run).

## Repository organization (project-owned areas)

- `maths_ai/` — main Python package (core logic and API).
- `docker/` — Dockerfile, compose support docs, entrypoint, command scripts.
- `scripts/` — helper scripts (asset fetch, prover wrapper).
- `tests/` — top-level tests (small set on this branch).
- `experiments/` — research experiments and prototypes (e.g. `atp-lean-gnn`, `Math-Classifier`).
- `.github/workflows/ci.yml` — CI workflow for PRs to `main`.
- Root files: `pyproject.toml`, `uv.lock`, `requirements.txt`, `docker-compose.yml`, `README.md`, etc.

## Notable implementation characteristics

- **Best-first AND-OR search** with bottom-up propagation of node/edge status and rank in `ProofHypergraph`.
- **Cycle handling** by concrete state fingerprint to prevent re-exploring identical ancestor states.
- **Serialization in API service**: proof searches are guarded by locks because Pantograph server/DTS state are not safely interleavable.
- **Lean replay verification** in service: replays tactic trace via Pantograph and also compiles a declaration with `set_option warningAsError true` to reject `sorry`/unsafe acceptance paths.
- **Dockerized deployment** includes Lean/Pantograph/PeTTa/PeTTaChainer setup and asset-fetch flow.

## Current branch context

- Checked-out branch: **`study`** (created from `docker-configuration`).
- Compared to `origin/main`, this branch includes substantial API/docker/PLN/hybrid-reasoner and GNN-related changes (see `branches.md` and `bugs-and-issues.md`).
