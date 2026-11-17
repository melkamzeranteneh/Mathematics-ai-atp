# `maths_ai.api` (branch: `study`)

HTTP service layer exposing GNN, PLN, and hybrid proof search functionality via FastAPI.

## `maths_ai/api/__init__.py`
- Empty package marker for the API subpackage.

## `maths_ai/api/__main__.py`
- CLI entrypoint for running the API server (`python -m maths_ai.api`).
- Parses `--host`/`--port` overrides (defaults from `maths_ai.core.config.settings`).
- Builds the app via `create_app()` and starts uvicorn.

## `maths_ai/api/schemas.py`
Defines request/response contracts and validation:

- **Helpers/validators:** `_strip_or_raise(...)` enforces non-empty trimmed strings.
- **Proof search models:**
  - `ProofTerminationReason` enum: `solved`, `exhausted`, `budget_exhausted`, `depth_exhausted`, `timeout`, `open`.
  - `ProveRequest`: `goal`, optional `hypotheses`, optional `max_depth`, `max_nodes`, `timeout`.
  - `ProofTraceNode`: recursive proof trace node (`goal`, `tactic`, `arguments`, `subgoals`) matching `ProofHypergraph.proof_trace()`.
  - `ProveResponse`: `solved`, `exhausted`, `termination_reason`, optional `proof_trace`, and raw `summary`; `from_graph(...)` derives fields from a proof hypergraph.
- **GNN endpoint models:** `PredictTacticRequest` (`goal`, `top_k`) and `PredictTacticResponse` (`goal`, `candidates: List[TacticCandidate]`).
- **PLN endpoint models:** `EvaluateRequest` (`expression`, `hypotheses`) and `EvaluateResponse` (`expression`, `stv`, `score`, `status`, `is_fallback`).
- **Health:** `HealthResponse` (`status`, `ready`, optional `error`, `petta_available`).
- **Persistent formal-search/replay models:** `FormalEnvironment`, `FormalBudget`, `FormalProblem`, `FormalSearchRequest`, `FormalReplayRequest`.

Design note: reuses domain models like `TacticCandidate` and `STV` to keep API shapes aligned with internal pipeline types.

## `maths_ai/api/app.py`
Creates and configures the FastAPI application.

- **`_get_service(request)`**: returns initialized service from `app.state.service` or raises `503` with startup error.
- **`create_app(service_factory=None, formal_runs_dir=None)`**:
  - Lifespan startup initializes service (default `build_default_service`) and `FormalSearchManager`; stores init errors without crashing the app.
  - Lifespan shutdown calls `service.shutdown()` if available.
  - Registers `ValueError -> 400` exception handler for invalid client inputs surfaced by inference layers.
- **Endpoints:**
  - `GET /health`: reports ready/degraded based on service and PeTTa availability; includes initialization/Petta error info when present.
  - `POST /prove`: runs proof search with optional timeout override; returns `200` with timeout termination reason on `asyncio.TimeoutError`, maps `ValueError` to `400`, unexpected errors to `500`.
  - `POST /gnn/predict_tactic`: predicts tactics for a goal via service (`400` on invalid syntax, `500` on failures).
  - `POST /pln/evaluate`: evaluates expression/hypotheses; returns `400` when PLN reports `render_error`.
  - `POST /formal-search/start` (`202`): starts async persistent search run.
  - `POST /formal-search/{run_id}/retry` (`202`): retries eligible runs.
  - `GET /formal-search/{run_id}`: fetches run snapshot or `404`.
  - `POST /formal-search/{run_id}/cancel`: cancels/marks run cancelling/cancelled.
  - `POST /formal-replay`: replays a proof trace against Lean; if bound to `run_id`, validates against stored run and can mark it verified.

Concurrency/error model: malformed bodies -> pydantic 422; service not ready -> 503; domain parse issues -> 400; conflicts/not-found in formal flows -> 404/409.

## `maths_ai/api/service.py`
Stateful service and persistence/orchestration logic behind the API.

### `InferenceService`
- Wraps a `HybridReasoner` instance and manages locks/paths:
  - `proof_lock`: serializes full proof searches (Pantograph/DTS are stateful).
  - `gnn_lock`, `pln_lock`: component-level locks for standalone calls.
  - `dts_lock`: guards DTS state persistence.
- **Key methods:**
  - `prove(...)`: applies temporary per-request depth/node overrides, optionally enforces timeout with `asyncio.wait_for`, restores settings in `finally`, persists DTS after search.
  - `predict_tactics(...)`: thread-offloads GNN inference under `gnn_lock`.
  - `evaluate(...)`: thread-offloads PLN evaluation under `pln_lock`.
  - `replay(...)`: validates and replays a proof trace through Pantograph; then compiles a Lean declaration (`set_option warningAsError true`) to reject proofs relying on `sorry`/unsafe behavior.
  - `persist_dts_state()` / `_save_dts_sync()` / `shutdown()`: best-effort DTS flush and Pantograph server close.

### `FormalSearchManager`
- Manages durable asynchronous formal-search runs stored as JSON under `settings.formal_runs_dir` (or injected path).
- Validates run IDs, hashes IDs to filesystem-safe filenames, supports legacy filename compatibility for older safe IDs.
- Recovers interrupted in-flight runs on startup (`queued/running/cancelling -> interrupted`).
- **Operations:** `start`, `get`, `retry` (for interrupted/failed/cancelled runs), `cancel`, `mark_verified`, `validate_replay`.
- `_execute(...)` runs the search in a background task, converts graph to `ProveResponse`, and records terminal status (`found`, `exhausted`, `unsolved`, `failed`, `cancelled`).

### `build_default_service(...)`
- Async factory for production/default runtime:
  - creates a Pantograph server for the configured Lean project,
  - restores DTS sampler state if present,
  - constructs `HybridReasoner` with configured paths/models/executor/budgets,
  - initializes `PLNInference` probe (`petta_chainer.initialize()`), closing server on failure,
  - returns `InferenceService` bound to reasoner and DTS state path.

## `maths_ai/api/tests/*` (package-local tests)
- `test_api.py`: API-level behavior/contracts (endpoints, request/response handling, service integration assumptions).
- `test_hybrid_fallback.py`: fallback behavior scenarios involving hybrid/PLN/GNN interactions.
- These tests support regression coverage for HTTP behavior and degraded-mode logic.
