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

## 8. Check the tracked results

Geometry writes [its summary](../results/geometry/summary.csv) directly. Prediction refreshes
[the aggregate tables and figures](../results/prediction/) with row numbers in the subject plot.
Both check the frozen split, input hashes and settings against [the original reference runs](../results/provenance.json)
before replacing tracked files. A mismatch leaves the new analysis in `runs/` for inspection.
Check `git diff -- results/` after a rerun. Review any changes alongside [Findings](FINDINGS.md).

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

## 10. Investigation 01

**Investigation 01** is the first batch of nine agent runs. Its original name, `01-sonnet46-16t`, remains in the frozen configuration and private run IDs. The [batch runner](../experiments/batch.py) maps the public name to that archive. No files need to be moved by hand.

The directory structure is the same in both locations. For example, [A/01/trace.jsonl](../results/investigation-01/A/01/trace.jsonl) is a byte-for-byte copy of `runs/phase3/01-sonnet46-16t/A/01/trace.jsonl`. The [reading guide](../results/investigation-01/README.md) links specific claims to the original trace lines.

### Copy the evidence offline

From `eeg-research-agent/`, copy the nine reviewed runs and three batch files directly from the original archive. This preserves all 57 files byte for byte, skips the local lock file and leaves the evidence README untouched.

```bash
rsync -rc runs/phase3/01-sonnet46-16t/{A,B,C,config.json,investigations.csv,summary.csv} results/investigation-01/
```

The validation and prediction files retain the public dataset IDs of the 16 discovery subjects. The evaluator added those IDs when recording scores. The agent saw only local row numbers. Keep the private mapping, reserved data, credentials and recordings out of Git. Review the contents of any new batch before copying it, including the agent's tool output.

```bash
git add -- docs/FINDINGS.md results/investigation-01/
git diff --cached --stat
git commit -m "Document Investigation 01 with original agent traces and scored submissions"
```

To replay an original submission locally with Docker, use the [saved-method command](#9-discovery-development-pilot) with an original run ID such as `phase3/01-sonnet46-16t/A/01`.

## 11. Full-night batches

The default `NAME` in [batch.py](../experiments/batch.py) identifies the completed Investigation 01. It exits without launching any agents. For the sparse protocol use [Investigation 02](#13-investigation-02). For another full-night batch, choose an unused name other than `investigation-02`, review the settings and start Docker. Set `ANTHROPIC_API_KEY` on the host and run

```bash
uv run --group pilot python experiments/batch.py
```

New batches write directly to `runs/<NAME>/`. Rerunning the command resumes that batch with its frozen settings. After reviewing the completed batch, adapt the copy command above to copy from `runs/<NAME>/` to `results/<NAME>/` and add a reading guide.

[Batch settings](../experiments/batch.py) select the existing discovery export, Sonnet 4.6,
three investigations per arm and a randomized sequential order. Each investigation has a fresh
context and workspace, up to 16 turns and two validations. Early submission is allowed.
If the agent has yet to validate, turn 15 requests validation. Turn 16 requests submission.
Presentation seed 739102 is shared across arms. The host checks estimated charges before
each call using the configured rates and a conservative token allowance. The $1.50 limit per
slot includes retries ($13.50 total). This is a client-side estimate.

The first launch freezes `runs/<NAME>/config.json`. A changed configuration
requires restoring the original inputs or choosing a new batch name. The six reserved subjects
remain sealed. Development pilots do not enter the batch.

- `A/01/` through `C/03/` contain manifests, tool traces, validation records and, on submission,
  the source, report and per-comparison `predictions.jsonl`.
- Agent failures count toward nine. Infrastructure failures or interruptions pause the batch.
  Fix the cause and rerun the command. The runner archives the failed attempt under
  `infrastructure/<arm>/<replicate>/attempt-NN/` and restarts that slot from a fresh context.
  Requests missing a response reserve their estimated maximum cost. A slot with insufficient
  remaining retry budget ends as `infrastructure_budget_limit`.
- `investigations.csv` tracks every slot and totals usage across attempts. `summary.csv`
  reports per-arm counts, accuracy means, sample standard deviations, perfect switched
  frequency among completed investigations and resource totals. Failures have no score.
  Compare costs and tool counts with the retry counts in view.

## 12. Observation duration

Run [the fixed methods](../experiments/observation_duration.py) from the project directory with the existing local discovery archive. This uses the project environment, stored epoch features and discovery rows from the active Phase 1 store. No Docker, model inference or new export is needed.

```bash
PYTHONPATH=src .venv/bin/python experiments/observation_duration.py
```

The script checks the original export against Investigation 01's frozen configuration, saves the window schedule and checks full-night vectors and predictions before scoring shorter windows. It requires the original discovery export (`20261225T172051432949Z-discovery`), Phase 1 prediction archive (`20261224T233706975557Z-predict`) and tracked C/01 predictions. Each run prints a fresh private directory.

To copy the five reviewed files from the original run into [the report](FINDINGS.md#how-much-eeg-does-the-simple-rule-need), run

```bash
mkdir -p results/observation-duration
rsync -rc runs/20261226T174114773342Z-duration/{accuracy.png,leads.png,differences.png,summary.csv,diagnostics.csv} results/observation-duration/
```

Keep the manifest, schedule, window details, subject scores and predictions in `runs/`. Compare a rerun's aggregate CSVs with the archived copies before updating the report.

- In `summary.csv`, switched loss from full night equals matched loss (`matched_loss`) plus the change in the matched-minus-switched gap (`extra_gap`). A positive `vs_sigma` favors the method over uncalibrated sigma minus theta. Values are proportions. Intervals and omission ranges use fixed subject scores.
- In `diagnostics.csv`, early, middle and late divide the eligible center range into thirds. Stage imbalance is half the sum of absolute differences in stage proportions between nights, grouped into thirds of the 0–1 scale. Empty pairs have no stage comparison. Each bin weights contributing subjects equally.

## 13. Investigation 02

Use the original discovery export, active Phase 1 store, local `eeg-pilot` image and pilot environment from section 9. From the project directory these checks run offline. The benchmark executes archived source only in Docker. It measures the same C/01 rule with conventional and embedding inputs on a separate timing schedule, then compares all nine original submissions with the 576 archived full-night predictions.

```bash
PILOT_DOCKER=1 .venv/bin/python -m pytest -q tests/test_replay.py tests/test_sparse.py
PYTHONPATH=src .venv/bin/python -m experiments.benchmark_sparse
```

Review the [research brief](FINDINGS.md#investigation-02) and [batch settings](../experiments/batch.py). The following command **starts or resumes paid inference** with the host's `ANTHROPIC_API_KEY`. The default full-night entry point remains archived.

```bash
PYTHONPATH=src .venv/bin/python -c 'from experiments.batch import main; main("investigation-02")'
```

The first launch freezes the settings, prompts, seeds, image and source hashes in `runs/investigation-02/config.json`. Five runs per arm execute in shuffled order. Each has up to 32 turns, two validations and a client-side estimated $4 cap including retries ($40 total). Early submission is allowed. Turn 31 requests validation if none has occurred. Turn 32 requests submission. Section 11 describes failures and resuming. The model receives the prompt and bounded tool results, never the repository or evaluator files.

Validation uses 20 draws per subject. Submission uses 100 separately sampled draws per subject. Both arms use the same windows and presentation order. For each completed run, `predictions.jsonl` pairs the submitted margin and credit with the baseline on the same observations. The private evaluator records include draw indices, window starts and empty pairs. In `investigations.csv`, `baseline_switched` is the baseline on the submission schedule and `gain` is submitted minus baseline switched accuracy. Arm summaries describe completed runs and report failures separately. Use the section 9 saved-method command with a run ID such as `investigation-02/A/01` for offline replay.

Fold workers seed Python’s `random` and NumPy’s global generator with 123 before loading submission code. Independently created generators still need explicit seeds. The supervisor accepts one finite number after a successful worker exit. If a fold fails, check the timestamped `runs/worker-*.log` for the arm and up to 4 KiB of stderr. These private files may contain submitted output. Exclude them from published results. A trusted worker setup failure pauses the batch. Invalid submissions receive no automatic retry.

## 14. Final held-out evaluation

Use the original private Investigation 02 runs, discovery export, active Phase 1 store and local Docker image. The sibling environment supplies the Sleep-EDF loader, recordings and frozen encoder adapters. No API key is needed. To check the pipeline on discovery data alone, run from the project directory:

```bash
HELDOUT_SMOKE=1 PYTHONPATH=src:../eeg-embedding-explorer/src ../eeg-embedding-explorer/.venv/bin/python -B -m pytest -q tests/test_heldout.py
```

The following command **opens the six reserved subjects** for the [final evaluation](02_RESEARCH_ENVIRONMENT.md#final-held-out-evaluation). Run once with Docker running.

```bash
PYTHONPATH=src:../eeg-embedding-explorer/src ../eeg-embedding-explorer/.venv/bin/python -B -m experiments.heldout
```

The evaluator freezes the protocol in private `runs/heldout/` before loading the reserved nights. It checks the regenerated features against all 72 stored night vectors. Only discovery files are mounted in Docker. The presentation generator uses seeds [739102, 20263]. If interrupted, rerun with unchanged inputs and code. A completed manifest blocks another run.

Keep the directory private. Verify completion in `manifest.json` before interpreting `summary.csv` (proportions), `subjects.csv` and `paired.csv` (switched differences and omission ranges). In `views.parquet`, FP means placebo on F and intervention on P. PF reverses those assignments. Empty comparisons and ties receive half credit.

### Archive the aggregate results

The final evaluation is complete. To reproduce the [public archive](../results/heldout/README.md) from the private run without scoring again, run this from the project directory. The reviewed protocol contains relative paths and hashes, with no subject IDs or condition assignments.

```bash
.venv/bin/python - <<'PY'
import csv
import hashlib
import json
import shutil
from pathlib import Path

src = Path("runs/heldout")
dst = Path("results/heldout")
manifest = json.loads((src / "manifest.json").read_text())
for name in ("summary.csv", "protocol.json", "paired.csv"):
    digest = hashlib.sha256((src / name).read_bytes()).hexdigest()
    if digest != manifest["artifacts"][name]:
        raise ValueError(name)

dst.mkdir(parents=True, exist_ok=True)
for name in ("summary.csv", "protocol.json"):
    shutil.copyfile(src / name, dst / name)
with (src / "paired.csv").open() as source, (dst / "paired.csv").open("w", newline="") as out:
    writer = csv.writer(out, lineterminator="\n")
    writer.writerow(["comparison", "mean", "omit_min", "omit_max"])
    for row in csv.DictReader(source):
        writer.writerow([row[""], row["mean"], row["omit_min"], row["omit_max"]])
PY
```

Keep the original paired table, subject scores, individual predictions and manifest in the private run directory.
