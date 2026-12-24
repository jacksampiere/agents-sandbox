# Reproducing Phase 1

Run from `eeg-research-agent/`. The sibling project supplies the Sleep-EDF loader and encoder adapters. Its existing caches pool both leads, so we rebuild from the recordings.

## 1. Prerequisites

- Python 3.12 via [uv](https://docs.astral.sh/uv/)
- `wget` for the PhysioNet download (`brew install wget` on macOS)
- The sibling project present at `../eeg-embedding-explorer`, with `uv sync` run there. It supplies
  the EDF loader and encoder adapters, and it pins torch, mne and braindecode.

## 2. Environments

Only extraction needs the sibling’s torch environment.

```bash
uv sync                                  # this project: numpy, pandas, pyarrow, scipy, matplotlib
(cd ../eeg-embedding-explorer && uv sync)  # extraction environment: adds torch, mne, braindecode
```

## 3. Model weights

Only the two encoders in scope are needed. Place them at these paths **inside the sibling project**,
which is where the registry resolves them from:

| Encoder | File | Source | Size |
|---|---|---|---|
| LaBraM | `../eeg-embedding-explorer/weights/labram/braindecode_labram_base.pt` | Hugging Face `braindecode/Labram-Braindecode` | 22 MB |
| CBraMod | `../eeg-embedding-explorer/weights/cbramod/pretrained_weights.pth` | Hugging Face `weighting666/CBraMod` | 19 MB |

See the [sibling README](../../eeg-embedding-explorer/README.md) for checkpoint pins. The build records weight hashes.

## 4. Data

The telemetry cohort is ~1.1 GB of open-access EDF (ODC-By). Prepare the sibling data directory from the project root.

```bash
mkdir -p ../eeg-embedding-explorer/data/sleep-edfx
cd ../eeg-embedding-explorer/data/sleep-edfx
BASE=https://physionet.org/files/sleep-edfx/1.0.0
wget -nc "$BASE/SC-subjects.xls" "$BASE/ST-subjects.xls" "$BASE/SHA256SUMS.txt"
wget -r -np -nH --cut-dirs=3 -nc -A 'ST7*.edf' "$BASE/sleep-telemetry/"

# Verify. The checksum file uses one space; macOS shasum wants two.
grep -E 'sleep-telemetry|S[CT]-subjects.xls' SHA256SUMS.txt | sed 's/ /  /' | shasum -a 256 -c --quiet \
  && echo "checksums OK"
cd -
```

Expect 44 PSG recordings and 44 hypnograms for 22 subjects. The loader reads both subject spreadsheets. No cassette recordings are needed.

To keep the recordings elsewhere, point `EEG_DATA_ROOT` at that directory. With a relocated sibling, set `EEG_EXPLORER_ROOT` and adjust the paths in the commands. Neither needs setting for the default layout.

## 5. Build and analyze

From `eeg-research-agent/`, run the following in order. The first command uses the sibling’s Python environment and both source trees. The build previously took about 4½ minutes locally.

```bash
PYTHONPATH=src:../eeg-embedding-explorer/src \
  uv run --project ../eeg-embedding-explorer python experiments/build_features.py
uv run python experiments/geometry.py
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
```

Tests use synthetic signals and adapters. One label check runs only with a local key. A synthetic cohort with known treatment and lead shifts checks the arithmetic, including a noisy zero-effect case across 100 seeds. These tests replace the historical 1B report.

## 6. Check the outputs

Each command that generates results prints its own `results/<run-id>/` directory. Its manifest records the Git state, environment, inputs and settings. Keep these generated files local. See [Findings](FINDINGS.md) for the aggregate reference values.

| Output | What to check |
|---|---|
| `splits/telemetry.json` | Frozen before extraction. Reused on reruns. Digest starts with `9fddb911`. |
| Build · `conditions.parquet`, `coverage.parquet`, `isolation.parquet` | 44 labeled nights, 38,268 pooled epochs and nine passing isolation checks. |
| `features/<build-id>/<representation>/<lead>.parquet` | Six files with 44 vectors each. Keep the corresponding build directory under `results/` for its condition key. |
| Geometry · `geometry.parquet`, `geometry_folds.parquet` | Three summary rows and 48 fold rows for 16 discovery subjects. No classification scores. |

A successful build updates `features/current` to select its feature store and condition key together. Until the first versioned build, existing installations use `features/telemetry/` and `splits/telemetry_conditions.parquet`. To repeat only the statistical analysis on the active features, run `uv run python experiments/geometry.py`.
