# CLAUDE.md — EEG Embedding Explorer

Streamlit + Plotly dashboard for qualitatively exploring pretrained EEG foundation-model embeddings (CBraMod, LaBraM, BENDR) on Sleep-EDF, colored by labels at epoch/record/subject granularity. Usage and design rationale in `README.md`; encoder facts in `src/eeg_explorer/registry.py`.

## Invariants (do not violate)

- **Separation is not signal.** The tool never asserts a discovery; it shows where to look. Never phrase UI or output as if a cluster means something is proven.
- **Epochs are normalized to a 30s unit** across all encoders (tile the native window + pool). This is the comparable base unit.
- **Projections are refit per (encoder, granularity).** Never reuse a projection across encoders or grains.
- **Z-score per dimension before any PCA.**
- **Always render PCA alongside UMAP/t-SNE** and surface projection params. It is the honesty guardrail.
- **No network for weights, no dependency upgrades, no fabricated data.** If blocked, stop and report.
- **Extraction correctness is checked against the original model code**, not assumed. When an encoder fact is uncertain, mark it UNVERIFIED in code and docs rather than guessing silently.

## Structure

- `src/eeg_explorer/adapters/` — adapter contract + dummy (`__init__.py`), one module per real encoder (`cbramod.py`, `labram.py`, `bendr.py`) plus vendored/ported architectures (`*_arch.py`)
- `src/eeg_explorer/sleep_edf.py` — Sleep-EDF loader (epochs + long-format labels)
- `src/eeg_explorer/precompute.py` — builds caches; config constants at the top
- `src/eeg_explorer/{registry,cache,labels,pooling,projections,synthetic}.py` — pipeline pieces
- `src/app.py` — dashboard (presentation only)
- `tests/` — pytest; the test-gate Stop hook runs it before any stop
- `weights/`, `data/` (downloaded by hand), `cache/` + `labels.parquet` (generated) — all git-ignored

## Commands

- Sync env: `uv sync`
- Tests: `uv run pytest -q`
- Precompute: `PYTHONPATH=src uv run python -m eeg_explorer.precompute`
- Dashboard: `uv run streamlit run src/app.py`
- Lint/format: `uv run ruff check . && uv run ruff format .`

## Cache schema (keys)

`cache/<encoder>/<granularity>/[<pooling>/]embeddings.npy` + `index.parquet`, plus `cache/<encoder>/manifest.json`. Epoch grain has no pooling subdir (intra-epoch pooling is an adapter detail). Pooling is part of the cache key at record/subject grain. Treat the per-encoder key as a generic embedding-space id. `labels.parquet` is long-format `(id, granularity, attribute_name, value)`.
