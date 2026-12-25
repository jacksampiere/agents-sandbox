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

From `eeg-research-agent/`, run the following in order. The first command uses the sibling’s Python environment and both source trees. The build previously took about 4.5 minutes locally.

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

Each command that generates results prints its own `runs/<run-id>/` directory. Its manifest records the Git state, environment, inputs and settings. Keep these generated files local. See [Findings](FINDINGS.md) for the aggregate reference values.

| Output | What to check |
|---|---|
| `splits/telemetry.json` | Frozen before extraction. Reused on reruns. Digest starts with `9fddb911`. |
| Build · `conditions.parquet`, `coverage.parquet`, `isolation.parquet` | 44 labeled nights, 38,268 pooled epochs and nine passing isolation checks. |
| `features/<build-id>/<representation>/<lead>.parquet` | Six files with 44 vectors each. Keep the corresponding build directory under `runs/` for its condition key. |
| Geometry · `geometry.parquet`, `geometry_folds.parquet` | Three summary rows and 48 fold rows for 16 discovery subjects. No classification scores. |

A successful build updates `features/current` to select its feature store and condition key together. Until the first versioned build, existing installations use `features/telemetry/` and `splits/telemetry_conditions.parquet`. To repeat only the statistical analysis on the active features, run `uv run python experiments/geometry.py`.

## 7. Run discovery prediction and generate figures

From `eeg-research-agent/` with the active feature store, run `uv run python experiments/predict.py`. The command prints the path to a new `runs/<run-id>-predict/` directory.

- `accuracy.png` compares matched and switched accuracy and separates the two switch assignments. `subjects.png` pairs raw and corrected scores by subject.
- `subjects.csv` gives credit on each comparison. FP means placebo on F and medication on P, regardless of presentation order. `switch_counts.csv` groups subjects by the number of correct switch assignments, counting anyone with a tie separately.
- `summary.csv` reports means, bootstrap percentiles and the range after omitting one subject’s fixed scores at a time. The gap is matched minus switched. Gain is corrected minus raw switched accuracy. The encoder comparison subtracts spectral switched accuracy under the same rule.
- `views.parquet` records each prediction. The scorer stores first minus second in `signed`, the opposite sign to B minus A in the study. The evaluator orients `margin` so positive favors medication. Both use the same tie tolerance.
- `manifest.json` records the split digest, inputs, settings and seeds.

## 8. Publish reviewed results

Normal runs leave the [published evidence](../results/) unchanged. After reviewing the latest completed geometry and prediction runs, run `uv run python experiments/publish.py`. It prints both selections, checks that they use the same inputs and frozen split, and refreshes the aggregate tables, figures and provenance. The subject plot uses row numbers. Review the changes alongside [Findings](FINDINGS.md) and commit them together.

Keep the full `runs/` archive local. If upgrading an older checkout with timestamped folders in `results/`, move those folders intact into `runs/` before using the existing feature store. Historical manifests retain their original paths.

## 9. Discovery development pilot

From the project directory, start Docker and verify that `docker version` reports a local server.
The build reads only the Dockerfile. The exporter reads the existing frozen store and sibling
recordings. It never publishes a build. Allow roughly 1 GB per discovery export.

```bash
uv sync --group pilot
docker build -t eeg-pilot - < sandbox/Dockerfile
PYTHONPATH=src .venv/bin/python experiments/replay_submission.py
PYTHONPATH=src:../eeg-embedding-explorer/src \
  ../eeg-embedding-explorer/.venv/bin/python experiments/export_discovery.py
PILOT_DOCKER=1 .venv/bin/pytest -q
PYTHONPATH=src .venv/bin/python experiments/investigate.py
```

The reference checks 64 raw spectral predictions against the Phase 1 archive. The exporter
checks 192 discovery vectors (rtol 1e-5, atol 1e-6). The final command runs a scripted B pilot
with no API calls. It uses the latest completed discovery export unless `EXPORT` selects a run.
A gets conventional arrays, B adds two embedding sets and C adds workbench-only geometry.
Keep the same export and presentation seed across arms.

For one paid development investigation, set `ANTHROPIC_API_KEY` in the host environment and review
the model, rates, budget and arm in `experiments/investigate.py`. Only run the live command after
the isolation checks and scripted investigation pass. The host sends prompts and bounded tool
results to Anthropic. Output limits do not guarantee removal of individual data.

```bash
PYTHONPATH=src .venv/bin/python -c 'from experiments.investigate import run; run(live=True)'
```

Keep the printed run directory private. Inspect its manifest, trace, submission, report and
per-comparison JSONL. Repeat a completed submission without inference using the same image,
runner and export. Replace RUN_ID with its directory name.

```bash
PYTHONPATH=src .venv/bin/python -c 'from experiments.replay_submission import replay_saved; replay_saved("RUN_ID")'
```

Each comparison refits in a fresh container. Failures leave partial runs without a complete
score. Discovery validation can reflect selection on all 16 subjects. Keep development runs
out of formal comparisons and the six reserved subjects sealed.

## 10. Phase 3 exploratory batch

Start Docker, use the pilot image and set `ANTHROPIC_API_KEY` on the host. From
`eeg-research-agent/`, launch or resume the paid batch with

```bash
uv run --group pilot python experiments/batch.py
```

[Batch settings](../experiments/batch.py) select the existing discovery export, Sonnet 4.6,
three investigations per arm and a randomized sequential order. Each investigation has a fresh
context and workspace, up to 16 turns and two validations. Early submission is allowed.
If the agent has yet to validate, turn 15 requests validation. Turn 16 requests submission.
Presentation seed 739102 is shared across arms. The host checks estimated charges before
each call using the configured rates and a conservative token allowance. The $1.50 limit per
slot includes retries ($13.50 total). This is a client-side estimate.

The first launch freezes `runs/phase3/01-sonnet46-16t/config.json`. A changed configuration
requires restoring the original inputs or choosing a new batch name. The six reserved subjects
remain sealed. Development pilots do not enter the batch.

- `A/01/` through `C/03/` contain manifests, tool traces, validation records and, on submission,
  the source, report and per-comparison `predictions.jsonl`. Use the relative run ID
  `phase3/01-sonnet46-16t/A/01` with `replay_saved` to check a completed method.
- Agent failures count toward nine. Infrastructure failures or interruptions pause the batch.
  Fix the cause and rerun the command. The runner archives the failed attempt under
  `infrastructure/<arm>/<replicate>/attempt-NN/` and restarts that slot from a fresh context.
  Requests missing a response reserve their estimated maximum cost. A slot with insufficient
  remaining retry budget ends as `infrastructure_budget_limit`.
- `investigations.csv` tracks every slot and totals usage across attempts. `summary.csv`
  reports per-arm counts, accuracy means, sample standard deviations, perfect switched
  frequency among completed investigations and resource totals. Failures have no score.
  Compare costs and tool counts with the retry counts in view.

Rebuild both CSVs offline after stopping the batch with

```bash
.venv/bin/python -c 'from experiments.batch import aggregate, runio, NAME; aggregate(runio.RUNS_ROOT / "phase3" / NAME)'
```

Keep full runs local. Review and sanitize summaries, submissions and reports before publishing
selected copies under `results/phase3/`. Use the traces for later qualitative review.
