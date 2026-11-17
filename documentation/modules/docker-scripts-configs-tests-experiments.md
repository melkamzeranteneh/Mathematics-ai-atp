# Docker, Scripts, Configs, Tests, and Experiments (branch: `study`)

This document covers supporting infrastructure and non-core-package project files.

## Docker and deployment

### `docker-compose.yml`
- Defines multi-service local/container workflow:
  - **`asset-fetch`**: one-shot init container downloading model/corpus assets into shared volume.
  - **`api`**: FastAPI/uvicorn HTTP API server (depends on asset fetch), mounts read-only assets and writable formal state, exposes port 8000.
  - **`core`** (`batch` profile): batch prover container running `maths_ai.hybrid_reasoner.joint_inference`.
  - **`experimental`** (`experimental` profile): sandbox image including `experiments/`.
  - **`training`** (`training` profile): training-oriented container with GPU reservation and output volume.
- Declares shared volumes (`models-corpus-cache`, `training-output`, `formal-state`) and bridge network.

### `docker/Dockerfile`
- Multi-stage build for reproducible runtime environments with Lean/Pantograph/PeTTa stack.
- **`base`**: installs OS deps, Lean via elan, uv, builds Lean project, syncs Python env (CPU torch extra), installs project package, builds Pantograph executable from pinned ref, installs PeTTa and PeTTaChainer.
- **`core`**: API/batch runtime image.
- **`experimental`**: core + `experiments/` content.
- **`training`**: re-syncs torch for GPU usage from same lock setup.

### `docker/entrypoint.sh`
- Ensures model/corpus assets exist in `/data` (or fetches them), supports `skip-fetch`, then execs container command.
- Fails fast if no command is provided.

### `docker/commands/*.sh`
- Convenience wrappers for dataset/corpus/index/build/train/eval/infer/prove operations inside containers (e.g. `prepare-dataset.sh`, `build-corpus.sh`, `build-index.sh`, `train.sh`, `evaluate.sh`, `infer.sh`, `prove.sh`).

### `docker/DOCKER.md`
- Human-readable documentation for Docker architecture, image targets, and usage.

### `docker/pantograph-repl`
- Pantograph runtime wrapper/binary asset used during Docker image build/runtime integration.

## Scripts

### `scripts/fetch_assets.py`
- Downloads model and corpus assets from HuggingFace Hub based on YAML configs.
- Validates config fields, performs idempotent downloads using `.snapshot_revision` markers, supports optional token, and exits non-zero on failures.

### `scripts/run_proover.sh`
- Local shell wrapper for running the hybrid reasoner CLI with `.venv/bin/python` and `PYTHONPATH` set to cwd.
- Sources elan env if available.
- **Naming/usage caveat:** filename contains typo (`proover`) and differs from README's referenced `run_prover.sh`.

## Configuration files (project-owned)

### `maths_ai/config/models/*.yaml`
- Model asset descriptors (name, source repo info, revision, local subdir, optional subfolder, etc.) for asset fetching/runtime selection.
- Examples on this branch include premise/pointer GNN config YAMLs.

### `maths_ai/config/corpus/*.yaml`
- Corpus/lemma asset descriptors used by the asset fetch pipeline.

### `lean_project/lakefile.toml` (project-owned config)
- Lean project configuration for the local Lean workspace used by Pantograph/proving.

> Note: `lean_project/.lake/packages/**` also contains many config/docs/scripts from vendored dependencies; these are not project-authored source.

## CI

### `.github/workflows/ci.yml`
- PR-to-main CI pipeline: checkout, Python 3.11, uv, Lean install, dependency sync (CPU torch extra), editable install, and pytest run for `maths_ai`.

## Tests (project-owned test code)

### Root `tests/`
- Small top-level test set present in workspace snapshot.

### `maths_ai/api/tests/`
- API endpoint/contract tests and fallback behavior tests.

### `maths_ai/gnn_inference/tests/`
- Broad GNN subsystem tests (dataset prep, parser/audit, graph pipeline, training/inference, lemma corpus/index, premise scoring/pool, argument selection, logger, analysis).

### `maths_ai/pln_inference/tests/` and `maths_ai/pln_inference/metta/tests/`
- PLN model/integration and translator/MeTTa behavior tests, including Thompson sampler-related coverage.

### `experiments/atp-lean-gnn/tests/`
- Experimental pipeline tests for the separate experiment package.

## Experiments and research docs

### `experiments/atp-lean-gnn/`
- Self-contained experiment package mirroring/iterating on GNN pipeline ideas:
  - `atp_lean_gnn/` modules for parsing, data prep, training/inference, analysis, reporting.
  - `scripts/` for dataset prep, training/eval, audits, comparisons.
  - `tests/` for pipeline validation.
  - `docs/` (architecture, roadmap, issue backlog/specs, open questions) and `README.md`.

### `experiments/Math-Classifier/`
- Laya/math-classifier experiment area:
  - `laya_experiment/` modules for config, adapter, evaluation, retraining, tactic selection.
  - documentation/analysis files (e.g. `README.md`, experiment notes).

### Other experiment artifacts/docs
- `experiments/atp-lean-gnn/project_alignment.md` and related markdown files capture research context, alignment, and planning separate from production package code.

## Miscellaneous project files

### `maths_ai/dts_state/thompson_sampler_state.json` (if present)
- Persisted DTS sampler state used by hybrid reasoner/service when enabled/configured.

### `mathematics_ai_atp.egg-info/` (generated metadata in workspace)
- Local package metadata artifacts from editable/build installs; generated, not source-of-truth authored logic.

### `.vscode/`, `.pytest_cache/`, `__pycache__/`
- Local tooling/cache artifacts present in workspace snapshot; not part of source implementation.
