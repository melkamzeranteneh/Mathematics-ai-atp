# `maths_ai.hybrid_reasoner` (branch: `study`)

Implements the hybrid proof-search orchestration and AND-OR proof hypergraph.

## `maths_ai/hybrid_reasoner/__init__.py`
- Re-exports primary interfaces/classes:
  - `HybridReasoner`
  - `ProofHypergraph`, `ProofNode`, `TacticCandidate`, `TacticOutcome`, `TacticExecutor`, `NullTacticExecutor`

## `maths_ai/hybrid_reasoner/hypergraph.py`
Defines the search graph data structures and propagation logic.

### Status/constants and helpers
- `NodeStatus`: `open`, `expanded`, `solved`, `dead`.
- `EdgeStatus`: `pending`, `solved`, `dead`.
- `_state_key(goal)`: concrete fingerprint (`expression + sorted hypotheses`) for cycle detection (non-normalized, exact state identity).

### Core dataclasses/protocols
- **`ProofNode`**: goal node with depth, GNN prior, optional STV, status, edge links, rank, exhaustion flag, and note; computes local/combined scores.
- **`ProofHyperedge`**: tactic application from a source node to zero-or-more child nodes.
- **`TacticOutcome`**: executor result (`success`, `subgoals`, `error`); empty subgoals on success means goal discharged.
- **`TacticExecutor` (Protocol)**: async `apply(server, state, tactic) -> TacticOutcome`.
- **`NullTacticExecutor`**: always fails with explicit "no backend configured" error (prevents fabricated proofs).

### `ProofHypergraph`
- Rooted AND-OR hypergraph with bottom-up propagation.
- **Construction:** `add_edge(...)` creates child nodes, detects ancestor cycles (marks cyclic children dead), derives edge status, and propagates updates upward.
- **Mutation/query APIs:** `mark_edge_dead`, `mark_node_exhausted`, `frontier()` (sorted open nodes by `combined_rank` desc), `tactic_path`, `proof_trace`, `summary`, `is_solved`, `is_exhausted`.
- **Propagation semantics:**
  - Node solved if any outgoing edge solved (OR).
  - Edge solved if all children solved / no children; dead if any child dead.
  - Node dead when exhausted and all outgoing edges dead (or no viable expansions remain).
  - `combined_rank` blends local score with best viable edge value (`tactic.probability * min(child.combined_rank)`), and changes propagate to ancestors.

## `maths_ai/hybrid_reasoner/joint_inference.py`
Hybrid GNN+PLN proof search loop and CLI entrypoint.

### Utilities and executor
- `_sanitize_inaccessible_names(goal)`: rewrites Lean inaccessible binder tokens (e.g. `p✝`) to parseable fresh names consistently across expression/hypotheses.
- `plot_hypergraph(graph)`: optional Graphviz debug visualization (`proof_hypergraph.png`) if `graphviz` installed.
- `PantographExecutor(TacticExecutor)`: applies predicted tactics to real Lean goal states via `server.goal_tactic_async`, converts resulting Pantograph goals to internal `Goal` objects.

### `HybridReasoner`
Coordinates components and search policy.

- **Initialization:**
  - Loads GNN engine from bundle if available, else from config/checkpoints + optional lemma index/corpus.
  - Creates `PLNInference` (PeTTaChainer-backed evaluator).
  - Configures Thompson-sampling fallback (`pln_fallback_strategy="thompson"`), DTS sampler/state loading/parameters, and search bounds (`top_k_tactics`, `top_k_subgoals`, `max_depth`, `max_nodes`).
  - Stores Pantograph executor/server reference.

- **GNN step:** `predict_next_tactic(sub_goal)` delegates to GNN engine inference.
- **PLN ranking:** `rank_subgoals(goal, sub_goals, tactic, gnn_probability=1.0)`
  - evaluates each subgoal with `PLNInference.evaluate(...)` using parent goal and subgoal hypotheses as context,
  - uses DTS sampling/observation hooks for fallback or observed scoring depending on strategy/result,
  - returns `RankedSubgoal`s sorted by `combined_rank` (desc).

- **Search loop:** `prove(goal, hypotheses=None)`
  - builds root `ProofHypergraph`,
  - repeatedly expands highest-ranked frontier node until solved, exhausted, frontier empty, or node budget reached.

- **Expansion:** `_expand(graph, node)`
  - enforces depth limit,
  - sanitizes/predicts candidate tactics,
  - reconstructs Lean state with `_start_state` (quantify + intro hypotheses to preserve local context),
  - applies each tactic via executor:
    - failed apply -> continue (after logging),
    - success with no subgoals -> add solved edge,
    - success with subgoals -> rank with PLN, keep top-k, add edge.
  - if no tactic applied, performs PLN fallback evaluation on the node goal; can mark solved via special fallback edge on very high score, else exhausts node.

- **State reconstruction:** `_start_state(goal)` sanitizes names, wraps goal under universal quantifiers for hypotheses, starts Lean goal, and intros hypotheses to recover context.

### CLI `main(...)` and `__main__`
- Creates Pantograph server for configured Lean project.
- Loads/saves DTS state (auto paths from settings unless overridden).
- Instantiates `HybridReasoner` and runs `prove(...)`.
- Prints summaries/traces and optionally renders hypergraph on failure.
- Persists DTS state and closes server in `finally`.
- CLI args include goal/hypotheses, DTS I/O/seed/C, and top-k tactic/subgoal controls.

### Notable behavior/observations
- Rich console logging/printing is embedded in the search path (useful for debugging, noisy for services).
- Search correctness relies on Pantograph availability and quality of GNN/PLN components/assets.
- Hypergraph propagation and cycle handling are central correctness mechanisms for AND-OR search.
