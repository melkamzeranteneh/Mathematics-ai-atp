# `maths_ai` GNN, PLN, Core, Data, and Utility Modules (branch: `study`)

This document explains the main non-API, non-hybrid-reasoner package modules and supporting subsystems present in this repository snapshot.

## Core/config/data-models

### `maths_ai/core/config.py`
- Centralizes filesystem paths and runtime settings with environment-variable overrides.
- Defines `ROOT_DIR`, data/model/Lean paths (`DATA_ROOT`, `LEAN_PROJECT_PATH`, `GNN_*`, lemma/index/corpus paths), DTS paths/defaults, and formal-runs directory.
- Provides `Settings` dataclass (`settings` singleton) for app/service consumption (proof depth, API host/port/timeouts, etc.).

### `maths_ai/core/__init__.py`
- Re-exports config symbols for convenient imports.

### `maths_ai/data_models/proof_components.py`
- Shared typed contracts used across reasoner/GNN/PLN/API:
  - `Goal`, `GoalState`, `STV` (`score = strength*confidence`), `TacticCandidate`, `RankedSubgoal`.

### `maths_ai/data_models/__init__.py`
- Package marker/export surface for data models.

### `maths_ai/healthcheck.py`
- Standalone healthcheck script: validates data/Lean paths exist and queries local `/health` endpoint expecting `ready=true`.

## Data and representation helpers

### `maths_ai/data/preprocessing.py`
- Placeholder preprocessing/representation builder classes (`Preprocessor`, `AstBuilder`, `GraphExpressionBuilder`, `AbstractionLayerBuilder`) with minimal or no-op behavior.

### `maths_ai/data/data_repr.py`
- Utilities for converting Lean expression JSON-like structures into internal graph forms:
  - `GraphExpr` dataclass and parser (`from_dict`) for tagged expression nodes.
  - Conversion/build helpers for NetworkX and PyTorch Geometric representations.
  - JSON loading/helper routines for graph datasets.

### `maths_ai/data/__init__.py`, `maths_ai/utils/__init__.py`
- Empty package markers.

### `maths_ai/utils/repr_builder.py`
- Placeholder representation builders (`AtomspaceBuilder`, `DagBuilder`, `HypergraphBuilder`) with unimplemented methods.

## GNN inference (top-level wrappers)

### `maths_ai/gnn_inference/inference_engine.py`
- `GNNModelEngine` is the main integration wrapper used by the hybrid reasoner/API.
- Supports:
  - `from_bundle(...)` loading of a pointer bundle (model/scorer/vocabs metadata) plus optional lemma index/corpus.
  - constructor-based loading from config/checkpoints for tactic and argument models.
- Loads/creates lemma index and corpus; instantiates `GNNPredictor`.
- `inference(goal_expression, top_k)` returns ranked `TacticCandidate` objects (`tactic_name`, `arguments`, `probability`).

### `maths_ai/gnn_inference/model.py`
- `GNNPredictor` thin adapter over `atp_lean_gnn.inference.InferencePipeline`.
- `predict_tactics_with_arguments(...)` delegates to pipeline and returns structured predictions.

### `maths_ai/gnn_inference/ACCURACY_ANALYSIS.md`
- Engineering notes documenting fixed P0 bugs (edge direction in inference, premise mask override, score index mismatch), open architectural limitations (P1/P2), and retraining/fix priorities.

### `maths_ai/gnn_inference/__init__.py`
- Package marker (top-level GNN package exports minimal state).

### `maths_ai/gnn_inference/atp_lean_gnn/` (subsystem)
Large implementation package containing the actual ML pipeline. Key modules include (non-exhaustive but representative):
- **Parsing/prep/data:** `parser.py`, `state.py`, `graph.py`, `preprocess.py`, `preparation.py`, `dataset.py`, `pyg.py`, `cache.py`.
- **Models/training:** `model.py`, `argument_selector.py`, `argument_training.py`, `premise_scoring.py`, `premise_pool.py`, `premise_training.py`, `training.py`, `labels.py`.
- **Inference/retrieval/assets:** `inference.py`, `lemma_corpus.py`, `lemma_index.py`, `bundle.py`, `cli.py`, `__main__.py`.
- **Analysis/tooling:** `analysis.py`, `audit.py`, `logger.py`, `reporting.py`, `visualize.py`.

This subsystem handles conversion from Lean/goal representations to graph tensors, training/evaluation, premise retrieval/scoring, argument decoding, and packaged inference artifacts.

### `maths_ai/gnn_inference/scripts/`
Operational scripts for the GNN pipeline, e.g.:
- dataset preparation and audits (`prepare_dataset.py`, `audit_parser.py`),
- training/evaluation (`train_baseline.py`, `run_training.py`, `train_scorer.py`, `evaluate_baseline.py`),
- lemma corpus/index build/extraction (`build_lemma_corpus.py`, `build_lemma_index.py`, `extract_lemma_corpus_from_hf.py`),
- inference and analysis utilities (`run_inference.py`, `analyze_run.py`, `compare_runs.py`).

### `maths_ai/gnn_inference/tests/`
Extensive tests covering dataset preparation, parser/audit correctness, graph pipeline, training/inference, lemma index/corpus, premise pool/scoring, argument selector, logging, and run analysis.

### `maths_ai/config/models/*.yaml`, `maths_ai/config/corpus/*.yaml`
- YAML descriptors used by `scripts/fetch_assets.py` and runtime configuration to locate/download model and corpus artifacts (repo IDs, revisions, local subdirs, etc.).

## PLN inference (symbolic scoring)

### `maths_ai/pln_inference/model.py`
- `PLNInference` and `PLNResult` implement single-query symbolic evaluation over PeTTa/PeTTaChainer.
- Responsibilities:
  - prepare workspace symlinks/copies for PeTTaChainer module imports,
  - probe readiness via a known-fact query (`P` given `P`),
  - render MeTTa query source from expression/hypotheses + axioms/import header,
  - run `petta` with timeout and classify process/output outcomes,
  - extract query-result STVs only from post-query output,
  - return deterministic fallback (`STV 0,0`) by default when no real proof/STV is available (configurable exploratory fallback).

### `maths_ai/pln_inference/__init__.py`
- Re-exports `PLNInference` and `PLNResult`.

### `maths_ai/pln_inference/metta/translator/`
Translator package and modules for Lean-like formula parsing/normalization/rendering and MeTTa query/result handling:
- `translator.py`, `test_imports.py`, package `translator_modules/` (`parser`, `renderer`, `runner`, `normalizer`, `extractor`, `cli`, `constants`, etc.).
- Provides utilities used by PLN model and batch translation workflows (STV extraction/scoring, fallback sampling helpers, Thompson sampler-related utilities in runner module ecosystem).

### `maths_ai/pln_inference/metta/axioms/` and `metta/scripts/`, `metta/tests/`
- Axiom/import MeTTa files (e.g. Metamath axioms, PeTTaChainer import shim) and supporting scripts/tests for translator and runtime behavior.

### `maths_ai/pln_inference/tests/`
- Tests for PLN model behavior and integration (query parsing/rendering, status classification, fallback semantics, runtime assumptions).

## Top-level package markers

### `maths_ai/__init__.py`
- Empty root package marker for `maths_ai`.
