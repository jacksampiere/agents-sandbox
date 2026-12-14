# EEG Embedding Explorer

A Streamlit + Plotly dashboard for qualitatively exploring embeddings from pretrained EEG
foundation models (CBraMod, LaBraM, BENDR) on overnight sleep recordings (Sleep-EDF). Points are
colored by labels at three granularities — 30s **epoch**, **record** (one night), **subject** —
with selectable pooling and projection (PCA always shown alongside UMAP).

It is a hypothesis-generation tool: it shows *where* representations separate by some label. It
never claims a separation means anything — UMAP in particular can manufacture or hide structure,
which is why the linear PCA view is always on screen.

## Setup

```bash
uv sync    # Python 3.12; installs the pinned dependencies
```

### 1. Model weights (place exactly at these paths)

| Encoder | File(s) | Source | Version tested | Pretraining objective |
|---|---|---|---|---|
| CBraMod | `weights/cbramod/pretrained_weights.pth` | Hugging Face `weighting666/CBraMod` | commit `500543c7e30bda1b22bfd51a49301b238dee21fd` | masked patch reconstruction |
| LaBraM | `weights/labram/braindecode_labram_base.pt` | Hugging Face `braindecode/Labram-Braindecode` | commit `1f261c98703d4c6a67a0c9e5cdac1661736eee37` | masked VQ-token prediction |
| BENDR | `weights/bendr/encoder.pt`, `weights/bendr/contextualizer.pt` | GitHub `SPOClab-ca/BENDR` | release `v0.1-alpha` (commit `5a6f49365a729852a5666aa744938aa4238f7ecd`) | contrastive (wav2vec 2.0-style) |

Embedding dimension, sampling rate, pretraining datasets, and weight paths per encoder are in
[src/eeg_explorer/registry.py](src/eeg_explorer/registry.py). Precompute records each file's SHA-256
in `cache/<encoder>/manifest.json`.

### 2. Sleep-EDF data (~1.3 GB, open access, PhysioNet)

From this directory (needs `wget`; `brew install wget`):

```bash
BASE=https://physionet.org/files/sleep-edfx/1.0.0
mkdir -p data/sleep-edfx && cd data/sleep-edfx
wget -nc "$BASE/SC-subjects.xls" "$BASE/ST-subjects.xls" "$BASE/SHA256SUMS.txt"
wget -r -np -nH --cut-dirs=3 -nc -A 'SC40[0-9]*.edf' "$BASE/sleep-cassette/"   # 10 subjects x 2 nights
wget -r -np -nH --cut-dirs=3 -nc -A 'ST70[1-9]*.edf' "$BASE/sleep-telemetry/"  # 8 subjects x 2 nights
# The checksum file uses one space; macOS shasum wants two
grep -E 'SC40[0-9]|ST70[1-9]' SHA256SUMS.txt | sed 's/ /  /' | shasum -a 256 -c --quiet && echo "checksums OK"
cd ../..
```

This gives 36 recordings: the **cassette** study (healthy subjects, age study) and the
**telemetry** study (each subject has one placebo night and one temazepam night). Sleep-EDF is
licensed ODC-By (attribution); cite Kemp et al. (2000) and Goldberger et al. (2000) if you publish
anything derived from it.

## Run

```bash
# Build caches: every encoder over every record (config at the top of src/eeg_explorer/precompute.py)
PYTHONPATH=src uv run python -m eeg_explorer.precompute

uv run streamlit run src/app.py    # http://localhost:8501
```

`PYTHONPATH=src` is needed because the package is not installed (`[tool.uv] package = false`).

Precompute settings (edit the constants in `precompute.py`):
- `ENCODERS` — defaults to all three; drop `"bendr"` to save most of the runtime.
- `RECORD_LIMIT` — e.g. `2` for a quick end-to-end check (~15 s).
- `DATASET = "synthetic"` — builds structured synthetic embeddings instead (no data or weights
  needed), handy for trying the dashboard.

Rough CPU cost on the full ~35k epochs: about 30 min for all three (CBraMod ~12, BENDR ~12,
LaBraM ~4). A build
replaces whatever was previously in `cache/` and `labels.parquet`.

### Labels

| Granularity | Labels |
|---|---|
| epoch | `sleep_stage` (W, N1, N2, N3, REM; R&K stages 3+4 merged into N3) |
| record | `night` (1st night / 2nd night), `condition` (placebo / temazepam / none (cassette)), `total_sleep_h`, `n3_pct`, `rem_pct` |
| subject | `age`, `sex`, `study` |

Labels can color their own granularity or any finer one (each epoch inherits its subject's age).
All are read from or computed from the dataset; none are synthesized.

## How it works

- **Two phases.** The forward pass is the only expensive, model-dependent step, so precompute runs
  it once and caches embeddings; projections are cheap and run live in the dashboard. CPU only.
- **30s epochs are the shared unit.** Every adapter emits one vector per 30s epoch, tiling the
  model's native window and mean-pooling when the model can't take 30s in one pass (LaBraM).
- **Granularity changes the point set, not just the colors.** Record and subject points are pooled
  epoch embeddings (mean or max; the pooling is part of the cache key). A label can color its own
  granularity or any finer one by broadcasting down, never a coarser one. The point count is shown.
- **Projections are refit per (encoder, granularity)**, with per-dimension z-scoring before PCA so a
  few high-variance dimensions don't dominate. UMAP is pre-reduced to `min(50, D)` PCs and seeded.
- **Honesty guardrails.** PCA is always shown next to UMAP (UMAP distances and cluster sizes are not
  meaningful); UMAP parameters are displayed; per-label point counts expose imbalance; each encoder
  is flagged if its pretraining data overlaps the dataset shown.
- **Encoders are not compared directly.** Their embedding spaces differ in dimension, scale, and
  basis, so plots are side by side, never co-plotted. A real comparison would need representational
  similarity (CKA/RSA) or alignment (CCA/Procrustes).
- **Generic storage.** `labels.parquet` is long-format `(id, granularity, attribute_name, value)` and
  each `cache/<name>/` is a generic embedding space, so new outcomes or spaces need no schema change.

Encoder facts live in `registry.py`; the adapters in `src/eeg_explorer/adapters/` document how each model's input and
embedding extraction match its original code.

## Tests

```bash
uv run pytest -q
```

The adapter and Sleep-EDF tests need the weights and data at the paths above. The test suite also
runs as a Stop hook for Claude Code sessions in this directory (`.claude/hooks/test-gate.sh`).

## Caveats

- **BENDR sees only Pz-Oz.** Its checkpoint takes 19 10-20 channels + a scale channel (dn3's
  `To1020`). FPZ is not one of them, so Fpz-Cz only affects the normalization — exactly as in BENDR's
  own Sleep-EDF evaluation. Input preparation reproduces dn3's transforms (checked against the dn3
  source), including its nearest-neighbour upsampling.
- **LaBraM runs on 6s windows.** The available checkpoint has only 9 trained time slots, so each 30s
  epoch is embedded as five 6s windows that are then averaged.
- **Upsampled, bipolar input.** Sleep-EDF is 100 Hz bipolar EEG; models expecting 200/256 Hz
  referential EEG get an upsampled approximation.
- **No pretraining overlap.** None of the three encoders was pretrained on Sleep-EDF; the dashboard
  shows this per encoder.
