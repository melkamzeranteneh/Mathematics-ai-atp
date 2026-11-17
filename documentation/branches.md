# Branch Summary (workspace analyzed on `study`)

This document summarizes the branches visible in this clone and the main work inferred from recent commits and diffs/stat comparisons against `origin/main`.

> Notes
> - `origin/HEAD -> origin/main`.
> - The working branch created for this task is **`study`** (from `docker-configuration`).
> - For some branches, `git diff --stat origin/main...<branch>` showed no diff in this snapshot; summaries for those rely on commit messages/tips.

## `study` (current local branch)

- **Base/context:** created from `docker-configuration` during this analysis.
- **Purpose in this session:** study/documentation/bug-report branch requested by the user.
- **Added in this branch (task work):** `documentation/` folder and markdown reports explaining the codebase, branches, and findings.

## `main` / `origin/main`

- **Tip:** `cf97980 Merge pull request #82 from zufanfekadie/fix/issue-79-budget-exhausted`
- Recent merged work includes API-related fixes/features (e.g. PR #77 `Feature/API`) and budget-exhausted reporting fix (#79).

## `origin/dev`

- **Tip:** `0e854e1 Merge pull request #19 from zufanfekadie/feat/benchmark-minif2f`
- **Notable work (commit messages/stat vs main):**
  - PeTTa/Metamath axioms expansion and parser updates.
  - Pelletier/propositional benchmark tests and MiniF2F benchmark scripting.
  - Files touched include `maths_ai/pln_inference/metta/axioms/metamath_axioms.metta`, translator/parser/tests, and `scripts/benchmark_minif2f.py`.

## `origin/experiment`

- **Tip:** `57f53e2 feat: add CPU-specific installation instructions and requirements file for Laya`
- **Notable work:** large experimentation branch with GNN/Lean extraction/training tests, notebook/proof artifacts, Lean mathlib setup files, and hybrid reasoner changes.
- **Diff vs main:** very large (~27k insertions across many files), including `new_idea.ipynb`, `tests/test_sexp_parser.py`, `tests/test_gatv2_model.py`, `maths_ai/lean_mathlib/*`, and many `maths_ai/gnn_inference/tests/*`.

## `origin/premise-gnn`

- **Tip:** `4e2e5a8 test: added caching logic tests`
- **Notable work:** premise-GNN model/training/inference refactors, caching fixes, lemma index/corpus handling updates, new/expanded tests and configs.
- **Diff vs main:** concentrated in `maths_ai/gnn_inference/` (argument selection/inference/premise scoring/training, scripts, tests) plus dependency updates.

## `origin/gnn-issue-fixes`

- **Tip:** `4c5f1c3 feat(gnn): add retrieval and unified reranking`
- **Notable work:** retrieval and reranking features, encoder/index binding and manifest correctness fixes, broad GNN pipeline/test additions and related Lean/hybrid changes.
- **Diff vs main:** large changes similar in scope to experiment work but focused on GNN fixes/retrieval/reranking and supporting tests/scripts.

## `origin/MCTS-AC-branch`

- **Tip:** `84ef4f6 plan to fix the RL search issues`
- **Notable work:** planning/docs around RL search issues and PLN kill-switch behavior in MCTS/AC contexts; also includes significant repo-wide diffs in this snapshot (many files) and RL-related additions according to stat summary.
- **Diff vs main:** broad, includes tests and proof assets; commit messages indicate design/planning emphasis.

## `origin/AC-branch`

- **Tip:** `dba4f05 Fix declaration inventory export for full Mathlib environments`
- **Notable work:** AC/RL/reasoner evolution and integration fixes, test updates, and large dependency/artifact changes (including large tracked artifacts in diff stat such as `migrated.pt`).
- **Diff vs main:** very large and wide-ranging (hundreds of files), suggesting a long-lived integration/research branch.

## `origin/feature/initial-integration`

- **Tip:** `fb1a901 fix: fixed an import error with proper relative imports`
- **Notable work:** early integration fixes (imports, index loading, inference/training behavior) based on commit messages.
- **Diff vs main:** no stat diff shown in this snapshot (may be merged or equivalent at compared points).

## `origin/feature/inference-integration`

- **Tip:** `7dfc536 chore: simple script to test the hybrid reasoner`
- **Notable work:** initial GNN/PLN/hybrid integration, proof hypergraph tracing concepts, hybrid reasoner test scripting.
- **Diff vs main:** no stat diff shown in this snapshot.

## `origin/Feature/integrate-model`

- **Tip:** `6a719f3 fix(gnn): match published Mathlib-Sexpr-GNN v2 forward computation and live-state contract`
- **Notable work:** model integration/parity with published v2 behavior, Pantograph/live-state adapters, joint bundle/loading/decoding/rendering work, and significant hybrid reasoner updates.
- **Diff vs main:** substantial (`~4.4k` insertions), spanning `maths_ai/gnn_inference`, `maths_ai/hybrid_reasoner`, scripts, and deps.

## `origin/Feature/API`

- **Tip:** `c33b870 fix(gnn): preserve bare intro predictions`
- **Notable work:** API/GNN prediction cleanup (tactic/argument filtering, unresolved lemma placeholder filtering, artifact validation).
- **Diff vs main:** no stat diff shown in this snapshot (changes likely merged into `main`).

## `origin/docker-configuration`

- **Tip:** `199dcd7 fix(docker): fetch pinned PeTTaChainer commit directly`
- **Recent commits:** PeTTa/PLN integration hardening, Docker/CI fixes (CPU torch index handling), health checks, formula-specific STV extraction, and fallback/proof-fabrication prevention.
- **Diff vs main:** moderate-large (`~1.3k` insertions, ~180 deletions), touching Docker files, API/service, hybrid reasoner, PLN model/tests, CI, and dependency manifests.

## Overall branch landscape (interpretation)

- **`main`** is the integration baseline; **`dev`** appears to carry PLN/benchmark and axiom-related work.
- **GNN/model-focused branches** (`premise-gnn`, `gnn-issue-fixes`, `Feature/integrate-model`, experiment) iterate heavily on inference/training/data pipelines and tests.
- **Hybrid/search-focused branches** (`AC-branch`, `MCTS-AC-branch`, inference-integration/initial-integration history) explore search strategies and integration architecture.
- **Deployment/API hardening** is prominent on `docker-configuration` (and partially merged via API-related branches), adding HTTP service, containerization, and PLN runtime integration concerns.
