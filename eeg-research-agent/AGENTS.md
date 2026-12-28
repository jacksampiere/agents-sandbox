# EEG research agent · project conventions

Read the parent [conventions](../CLAUDE.md), then follow [README.md](README.md) and the per-phase reports under `docs/` (`01-phase1.md` through `05-heldout-evaluation.md` and `appendix-geometry.md`). These are the current research record. The coding assistant works on the repository; experimental research agents must never receive these notes or their conclusions.

## Repository map

- `src/leadshift/`: Core library (data/split guards, spectral & encoder extraction, contrasts, evaluation, sandbox/replay, sparse schedules).
- `experiments/`: CLI runners for feature building, Phase 1 geometry/prediction, discovery export, agent batches, duration study, and held-out evaluation.
- `sandbox/`: Docker image definition and Linux `seccomp`-restricted fold/replay workers.
- `results/`: Committed, byte-preserved public archives (`prediction/`, `geometry/`, `observation-duration/`, `investigation-01/`, `investigation-02/`, `heldout/`, `provenance.json`).
- `runs/`, `features/`, `splits/`: Gitignored local run history, feature store, and frozen subject split.

## Verification and environments

- Offline test suite and lint (run from `eeg-research-agent/` before handing off):
  - `.venv/bin/python -m pytest -q` (offline unit tests; Docker/held-out tests auto-skip)
  - `.venv/bin/ruff check . && .venv/bin/ruff format --check .`
- Opt-in integration tests require Docker and local data: `PILOT_DOCKER=1` (sandbox/replay) and `HELDOUT_SMOKE=1` (discovery-only held-out smoke checks).
- Extraction commands (`build_features.py`, `export_discovery.py`, `heldout.py`) currently use the sibling environment (`../eeg-embedding-explorer/.venv/bin/python`) with `PYTHONPATH=src:../eeg-embedding-explorer/src`. Keep sibling code, data, and weights read-only.

## Working agreements

- **Frozen study state & provenance:** All experimental phases (including the one-time held-out evaluation) are complete. Preserve committed files under `results/` byte for byte (`results/investigation-*/**/submission.py` is excluded from Ruff to preserve archived hashes). Note that `src/leadshift/*`, `sandbox/*`, `experiments/{batch,investigate}.py`, and `uv.lock` are hash-recorded in `results/investigation-02/config.json`, and `results/heldout/protocol.json` pins submission and input hashes.
- **Data & isolation boundaries:** Preserve the frozen split (`splits/telemetry.json`, digest prefix `9fddb911`). Use `data.discovery_pairs` for analysis. Never inspect reserved outcomes in `runs/heldout/`, tune on reserved subjects, re-run `experiments/heldout.py`, or launch paid API calls (`experiments/batch.py`) without explicit user approval. Keep recordings, private mappings, credentials, model weights, and `runs/` out of Git.
- **Methodology & reporting:** Fit on training subjects only, keep all views together in resampling, and block affected analyses on failed checks. Discuss changes to scientific questions, evaluation populations, endpoints, held-out policy, or success criteria with the user before proceeding. Use "subjects" for the study cohort. Keep methodology, aggregate evidence, uncertainty, and reproduction steps in `README.md` and `docs/`, and history in Git.
- **Communication:** Keep responses concise. Lead with the most important results, blockers, and next steps. Prioritize details that affect a decision or verification.
