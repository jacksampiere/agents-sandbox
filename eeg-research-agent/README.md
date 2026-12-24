# EEG research agent

A retrospective computational study of whether a medication-associated EEG difference remains
recoverable when the available electrode derivation changes between recordings, and whether a
research agent can devise a reproducible analysis that beats fixed baselines under the same
information constraints.

All analyses are observational and run on previously collected, publicly available sleep EEG
([Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/1.0.0/), ODC-By).

## The question

Sleep-EDF's telemetry cohort gives 22 subjects, each with one placebo and one temazepam night. Every
night records Fpz-Cz (F) and Pz-Oz (P) **simultaneously**, so one derivation can be masked and the
inference checked against a real recording of the other. For an unseen subject, given one derivation
per night and the derivation names, can a method developed on other subjects pick the temazepam
night — and how much does it cost when the derivation switches between the two nights?

The primary score is mean subject-level cross-lead accuracy (ties half, chance 0.5). The
same-minus-switched gap measures sensitivity to the lead change.

## Design documents

| Document | Contents |
|---|---|
| [docs/00_RESEARCH_PLAN.md](docs/00_RESEARCH_PLAN.md) | The question, what counts as evidence, how the agent will work, phase path |
| [docs/01_DATA_AND_FEASIBILITY.md](docs/01_DATA_AND_FEASIBILITY.md) | Phase 01: data audit, numerical controls, geometry gate, baselines, decision memo |
| [docs/FINDINGS.md](docs/FINDINGS.md) | What has been learned so far, in plain terms, one section per decision point |
| [docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md) | One entry per run or decision, including failures |
| [CLAUDE.md](CLAUDE.md) | Coding-assistant instructions and experimental-integrity rules |

These are living specifications, revised in place as understanding changes. Git history holds their
evolution; `RESEARCH_LOG.md` holds findings and the reasoning behind consequential changes.

## Status

Phase 01 sections 1A and 1B are complete and the geometry gate has run: cohort downloaded and
checksum-verified, subject split frozen, per-lead features built for all 44 nights, lead isolation
verified, all 35 synthetic numerical controls passing, and the lead-versus-treatment geometry
measured on the 16 discovery subjects. **1C awaits a build/no-build decision**; no accuracy has been
computed. [docs/FINDINGS.md](docs/FINDINGS.md) gives the results in plain terms;
[docs/RESEARCH_LOG.md](docs/RESEARCH_LOG.md) has the numbers, methods and caveats behind them.

## Setup

Everything below assumes this subdirectory as the working directory, and a sibling checkout of
`eeg-embedding-explorer` beside it (see *Relationship to the sibling projects*).

### 1. Prerequisites

- Python 3.12 via [uv](https://docs.astral.sh/uv/)
- `wget` for the PhysioNet download (`brew install wget` on macOS)
- The sibling project present at `../eeg-embedding-explorer`, with `uv sync` run there. It supplies
  the EDF loader and encoder adapters, and it pins torch, mne and braindecode.

### 2. Environments

Two, on purpose. Feature extraction needs torch; nothing else does.

```bash
uv sync                                  # this project: numpy, pandas, pyarrow, scipy, matplotlib
(cd ../eeg-embedding-explorer && uv sync)  # extraction environment: adds torch, mne, braindecode
```

### 3. Model weights

Only the two encoders in scope are needed. Place them at these paths **inside the sibling project**,
which is where the registry resolves them from:

| Encoder | File | Source | Size |
|---|---|---|---|
| LaBraM | `../eeg-embedding-explorer/weights/labram/braindecode_labram_base.pt` | Hugging Face `braindecode/Labram-Braindecode` | 22 MB |
| CBraMod | `../eeg-embedding-explorer/weights/cbramod/pretrained_weights.pth` | Hugging Face `weighting666/CBraMod` | 19 MB |

BENDR's weights (599 MB) are **not** required — it cannot embed Fpz-Cz and is excluded. Exact commit
pins for each checkpoint are in the sibling's README; the SHA-256 of whatever is loaded is recorded
in every run manifest.

### 4. Data

The telemetry cohort is ~1.1 GB of open-access EDF (ODC-By). From the sibling's data directory:

```bash
cd ../eeg-embedding-explorer/data/sleep-edfx
BASE=https://physionet.org/files/sleep-edfx/1.0.0
wget -nc "$BASE/ST-subjects.xls" "$BASE/SHA256SUMS.txt"
wget -r -np -nH --cut-dirs=3 -nc -A 'ST7*.edf' "$BASE/sleep-telemetry/"

# Verify. The checksum file uses one space; macOS shasum wants two.
grep 'sleep-telemetry' SHA256SUMS.txt | sed 's/ /  /' | shasum -a 256 -c --quiet \
  && echo "checksums OK"
cd -
```

That yields 88 files: 44 PSG recordings and 44 hypnograms, covering all 22 subjects. The cassette
cohort is only needed if the fallback in 1D is approved, and is not downloaded here.

To keep the recordings elsewhere, point `EEG_DATA_ROOT` at that directory; `EEG_EXPLORER_ROOT`
likewise relocates the sibling checkout. Neither needs setting for the default layout.

### 5. Tests

```bash
uv run pytest -q                       # 120 tests, no data or weights required
uv run ruff check . && uv run ruff format --check .
```

The suite is self-contained — it uses synthetic signals and fake adapters, so it runs before any
download and is the fastest way to confirm the environment is sound.

### 6. Run 1A

```bash
PYTHONPATH=src:../eeg-embedding-explorer/src \
  uv --project ../eeg-embedding-explorer run python experiments/run_1a_audit.py
```

`PYTHONPATH` carries both source trees because neither project is installed as a package
(`[tool.uv] package = false`); `--project` selects the sibling's environment for its torch pins.

Takes about 4.5 minutes for 44 nights × 2 leads × 3 representations. It freezes the split on first
run and reuses it afterwards, writes the feature store under `features/`, and exits non-zero if any
lead-isolation check fails.

For a quick end-to-end check first, set `RECORD_LIMIT = 2` at the top of the script. A limited run
is labelled `1a-smoke`, writes its stores to `features/telemetry-smoke/` and its condition key into
the run directory, so it cannot overwrite the artifacts a later analysis reads.

### What 1A produces

| Path | Contents |
|---|---|
| `features/telemetry/<representation>/<lead>.parquet` | The deliverable: one pooled vector per night, per lead. Everything downstream reads only these. |
| `splits/telemetry.json` | The frozen split, with a digest that refuses a tampered file |
| `splits/telemetry_conditions.parquet` | The condition key, held apart from the features |
| `results/<run-id>/coverage.parquet` | Per night: epoch counts by stage, exclusions, timings |
| `results/<run-id>/isolation.parquet` | Pass/fail per representation and lead |
| `results/<run-id>/manifest.json` | Commit and dirty state, environment, weight hashes, split digest, seeds, band settings |

All four output directories are gitignored: they contain derived data and the subject-condition
mapping, neither of which belongs in version control.

### 7. Run 1B

```bash
uv run python experiments/run_1b_controls.py
```

Synthetic only, about a second. It opens no recording and reads no feature store, so it cannot see
an outcome: it checks that the contrast arithmetic recovers planted quantities, reports undefined
ones as missing, refuses broken pairing, and scores a zero-effect null near chance. It exits
non-zero if any deterministic identity fails.

### What 1B produces

| Path | Contents |
|---|---|
| `results/<run-id>/controls.parquet` | One row per control: expected, observed, tolerance, pass/fail |
| `results/<run-id>/null_seeds.parquet` | Per-seed accuracies for the zero-treatment null |
| `results/<run-id>/manifest.json` | Generator settings, seeds, tolerances, timing, control results |

## Relationship to the sibling projects

`eeg-embedding-explorer` supplies the verified pieces this project imports rather than copies: the
Sleep-EDF loader, the encoder registry, and the encoder adapters whose input preparation and
embedding extraction were checked against each model's original code. Its `data/` and `weights/`
trees are treated as read-only; its `cache/` is **not** reused, because those embeddings are
joint-lead (both derivations in one forward pass, pooled over the channel axis) and cannot support a
per-lead comparison.

Because that project sets `[tool.uv] package = false` and is not installable, the two environments
stay separate: per-lead feature extraction runs in the sibling's environment, which already pins
torch, mne and braindecode, and every analysis step runs in this project's own lighter environment
over the resulting feature store. Nothing in the sibling is modified.

`simple-tool-use` is the reference for the direct Anthropic tool-use loop that phase 03 will build
on. It is not used in phase 01.

## Encoders

| Encoder | Single lead | Lead identity | Status |
|---|---|---|---|
| LaBraM | yes | trained position embeddings for FPZ and PZ | in scope |
| CBraMod | yes | none — channel positions learned convolutionally | in scope |
| BENDR | **no** | — | excluded |

BENDR is excluded on evidence: FPZ is not among the 19 channels its checkpoint accepts, so Fpz-Cz
alone raises, and supplying both leads leaves its output unchanged from Pz-Oz alone.

Neither encoder in scope was pretrained on Sleep-EDF.

## Layout

```
docs/            design documents and research log
src/leadshift/   reusable modules (roster/split, features, contrasts, evaluator, run I/O)
experiments/     one script per sub-phase; config constants at the top, no CLI arguments
results/<run-id>/  machine-readable results, figures and a manifest; reruns get fresh IDs
tests/           pytest
```

Recordings, caches, feature stores, subject maps and results stay out of Git.

## Reproducibility

Each experiment is runnable from the project root with a command recorded in the log. Every run
writes a manifest under `results/<run-id>/` capturing commit and dirty state, environment, input
hashes, encoder and preprocessing versions, split ID, seeds, exclusions, timing and test results.
Negative runs are retained.

## Citation

Cite Kemp et al. (2000) and Goldberger et al. (2000) for Sleep-EDF, and each encoder's original
publication where its representations are used.
