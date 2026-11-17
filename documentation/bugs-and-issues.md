# Bugs and Issues Report (branch: `study`)

This report lists bugs, inconsistencies, and risks found by static inspection of the current workspace code (branch **`study`**, based on `docker-configuration`). Items are prioritized by likely impact.

## High / correctness-impacting issues

### 1. `scripts/run_proover.sh` is likely broken by filename typo and assumes repo-root cwd
- **File:** `scripts/run_proover.sh`
- **Observed:** script runs `maths_ai/hybrid_reasoner/joint_inference.py` via `.venv/bin/python`, but:
  - it does not `cd` to repo root (uses relative `.venv` and relative script path),
  - comment/help text says "run_proover.sh" usage but filename is actually `run_proover.sh` (typo: `proover`),
  - `README.md` instructs `./scripts/run_prover.sh ...` (different name) which does not exist.
- **Impact:** documented command fails; manual script invocation is fragile outside repo root.
- **Evidence:** `README.md` Getting started step 3; script contents.

### 2. CLI `--hypotheses` parsing in `joint_inference.py` can inject empty hypothesis
- **File:** `maths_ai/hybrid_reasoner/joint_inference.py` (`__main__`)
- **Observed:** `hypotheses=args.hypotheses.split(",") if args.hypotheses else None`
- **Impact:** inputs like `--hypotheses "h1, h2,"` or accidental trailing commas produce empty-string entries (or whitespace-only entries) that are passed downstream; `_start_state` and Pantograph/Lean parsing may fail in non-obvious ways.
- **Suggested fix:** split, strip, and filter empties: `[h.strip() for h in args.hypotheses.split(",") if h.strip()]` or `None` if empty.

### 3. `docker-compose.yml` core/batch command likely fails without required `--goal_statement`
- **File:** `docker-compose.yml`, service `core`
- **Observed:** command is `["python", "-m", "maths_ai.hybrid_reasoner.joint_inference"]` with no args; module CLI defaults `--goal_statement` to a demo goal, but also requires access to Lean/Pantograph/model assets and may behave unexpectedly in batch profile usage. More concretely, README/comment says `docker compose --profile batch run --rm core --goal_statement '...'` which relies on compose arg passthrough semantics but base command already set; behavior can be confusing.
- **Impact:** batch usage ergonomics/documentation mismatch; users may get surprising runs or argument handling issues.

### 4. `InferenceService._save_dts_sync` assumes sampler has `save_to` and path is valid, but errors are only logged
- **File:** `maths_ai/api/service.py`
- **Observed:** persistence failures are swallowed after logging.
- **Impact:** DTS learning/state continuity can silently degrade across requests/restarts; hard to detect in production without monitoring logs.
- **Note:** acceptable for best-effort persistence, but worth surfacing/metrics in operational contexts.

### 5. `FormalSearchManager._execute` builds `ProveResponse` but `FormalSearchManager`/status contract depends on fields not fully shown in isolation; replay/proof verification lifecycle can be confusing
- **Files:** `maths_ai/api/service.py`, `maths_ai/api/app.py`
- **Observed issues from static review:**
  - Formal search stores a `found` status when solved with trace, but independent replay verification (`/formal-replay`) is a separate step that marks run `verified` only when called with matching `run_id` and exact stored trace/problem.
  - A client that only polls `/formal-search/{id}` may treat `found` as fully verified depending on interpretation, despite README stating "A search result is reported as `found` until..." which is good but easy to miss.
- **Impact:** API contract is subtle; consumers may incorrectly trust unverified proofs if they ignore status semantics.

## Medium issues / robustness and maintainability

### 6. Heavy debug `print(...)` calls in runtime/search paths
- **Files:** `maths_ai/gnn_inference/inference_engine.py`, `maths_ai/hybrid_reasoner/joint_inference.py`, others in subsystem
- **Observed:** e.g. `print(*predictions, "\n")`, many `[GNN Input]`, `[Tactic APPLIED]`, `[PLN ...]` prints in search loop.
- **Impact:** noisy stdout/logs in API/server contexts, harder structured logging/monitoring, potential performance impact on large searches.

### 7. `GNNModelEngine._load_lemma_index` fallback builds empty FAISS index without validating dimension/source compatibility semantics beyond dim arg
- **File:** `maths_ai/gnn_inference/inference_engine.py`
- **Observed:** when index path missing, it returns `faiss.IndexFlatL2(hidden_dim)` with empty arrays.
- **Impact:** system may start but produce meaningless retrieval/argument behavior; failure mode is silent/degraded rather than explicit (depending on caller expectations).

### 8. `Preprocessor`, `AstBuilder`, `GraphExpressionBuilder`, `AbstractionLayerBuilder`, and repr builders are stubs
- **Files:** `maths_ai/data/preprocessing.py`, `maths_ai/utils/repr_builder.py`
- **Observed:** methods/classes contain placeholders or `pass` implementations.
- **Impact:** dead/incomplete API surface can mislead contributors; importing/using them gives no useful behavior.

### 9. `main.py` at repo root is a placeholder
- **File:** `main.py`
- **Observed:** contains only `print("Hello world")`.
- **Impact:** confusing entrypoint for a repo that otherwise has real CLI/API modules; not harmful but indicates incomplete top-level UX.

### 10. Potential API/CLI behavior mismatch for DTS defaults in `HybridReasoner`
- **Files:** `maths_ai/hybrid_reasoner/joint_inference.py`, `maths_ai/core/config.py`
- **Observed:** `HybridReasoner.__init__` takes `dts_c: float = None` (type hint suggests float) and `dts_random_seed: Optional[int] = None`, but may receive `None` and then load from settings; similar patterns elsewhere. Runtime behavior is fine in Python, but annotations/signatures are inconsistent.
- **Impact:** type-checker confusion and reduced clarity for maintainers.

### 11. `ProofHypergraph` frontier recomputation is O(n log n) per pop and proof search prints/loops can be expensive
- **Files:** `maths_ai/hybrid_reasoner/hypergraph.py`, `maths_ai/hybrid_reasoner/joint_inference.py`
- **Observed:** frontier is rebuilt and sorted on demand (intentional per docstring) and search emits verbose prints.
- **Impact:** scalability limits under larger node budgets; not a correctness bug but a performance risk.

### 12. `docker/Dockerfile` installs `pantograph-repl` wrapper and replaces bundled binary, but build depends on external git refs/network during image build
- **File:** `docker/Dockerfile`
- **Observed:** clones/checks out specific refs for Lean project deps, Pantograph, PeTTa, PeTTaChainer at build time.
- **Impact:** reproducibility/build fragility if upstream refs disappear or network fails; partially mitigated by pinning refs but still operationally sensitive.

## Low / documentation and consistency issues

### 13. README command/path inconsistencies
- **File:** `README.md`, `scripts/run_proover.sh`
- **Observed:** README refers to `./scripts/run_prover.sh` but actual script name is `run_proover.sh`.
- **Impact:** onboarding friction and failed quickstart.

### 14. `requirements.txt` is minimal compared to `pyproject.toml`
- **Files:** `requirements.txt`, `pyproject.toml`
- **Observed:** `requirements.txt` only lists a subset (e.g. fastapi, graphviz, pydantic, pytest, regex, uvicorn) while project uses torch, torch-geometric, faiss-cpu, pantograph, huggingface-hub, httpx, pyyaml, safetensors, etc.
- **Impact:** users installing via `requirements.txt` may get incomplete environments.

### 15. `docker-compose.yml` header comment references profiles/usages that partially differ from actual service commands
- **File:** `docker-compose.yml`
- **Observed:** comments mention `--profile batch run --rm core --goal_statement '...'` but service has fixed `command`; this can work in some compose invocation forms but is easy to misuse.
- **Impact:** operator confusion.

### 16. Vendored dependency files in `lean_project/.lake/packages/...` are included in repo state
- **Path:** `lean_project/.lake/packages/...`
- **Observed:** large vendored trees present in workspace and appear in branch diff stats on some branches.
- **Impact:** repository size/noise, slower tooling, and risk of accidental edits to third-party code. (May be intentional for reproducibility in this project snapshot.)

## Suggested validation/follow-up checks (not executed end-to-end here)

- Run unit tests available on this branch in a properly provisioned environment (Lean, Pantograph, model assets, PeTTa/PeTTaChainer where required).
- Validate README quickstart commands against actual script names and required assets.
- Exercise `/prove`, `/formal-search/*`, and `/formal-replay` with and without PeTTa availability to confirm degraded-mode behavior and status semantics.
- Add linting/static checks for print/debug statements in library/runtime code and for CLI arg normalization.
