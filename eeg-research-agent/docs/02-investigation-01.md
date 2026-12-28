# Investigation 01: Autonomous Agents on Full Nights

Investigation 01 tested whether autonomous research agents, given full-night discovery recordings and a Python sandbox, could independently separate the pharmacological effect from the lead switch and whether access to pretrained EEG encoder representations or geometric helpers changed their methods or accuracy.

## Research environment and protocol

### Discovery export and blinding

Only the 16 discovery subjects were exported into a standalone, allowlisted data bundle; the 6 reserved subjects were never exported. Each subject received a random study-local identifier, and all filenames, dates, and night chronology were removed. Condition labels were masked as `control` and `intervention`—and dataset, medication, and encoder names were stripped—so agents had to infer the signal from the recordings rather than relying on pretrained knowledge of benzodiazepine EEG effects.

Each recording dictionary exposed aligned retained sleep epochs (`n` epochs per night):

| Array | Shape | Description |
|---|---|---|
| `eeg` | `(n, 3000)` | 30-second epochs at 100 Hz ($\mu\text{V}$, 0.3 Hz high-pass filtered) |
| `stage` | `(n,)` | Sleep stage (`N1`, `N2`, `N3`, `REM`) |
| `epoch` | `(n,)` | 30-second epoch indices relative to first retained epoch (preserving gaps) |
| `hz`, `psd` | `(201,)`, `(n, 201)` | Welch power spectral density ($\mu\text{V}^2/\text{Hz}$, 4 s Hann, 50% overlap) |
| `bands` | `(n, 5)` | Natural-log Welch band powers (0.5–4, 4–8, 8–12, 12–16, 16–25 Hz) |
| `z1`, `z2` (Arms B, C) | `(n, 200)` each | Frozen single-lead encoder embeddings: **`z1` = LaBraM**, **`z2` = CBraMod** |

The encoder order is fixed by [extract.py](../src/leadshift/extract.py) (`ENCODERS = ("labram", "cbramod")`) and [export_discovery.py](../experiments/export_discovery.py). Agents were told only that `z1` and `z2` were 200-dimensional frozen pretrained EEG embeddings computed separately per lead, with no disclosure of encoder identities or pretraining objectives.

### Experimental arms

Nine runs (3 arms × 3 replicates) executed sequentially in randomized order (order seed `3101`) using Claude Sonnet 4.6 (`claude-sonnet-4-6`), fresh workspaces, 16 turns per run, up to 2 validations, and a \$1.50 client-side budget cap per slot:

| Arm | Inputs and tools |
|---|---|
| **A · Conventional** | Persistent Python (`numpy`, `scipy`, `pandas`), `eeg`, `stage`, `epoch`, `hz`, `psd`, `bands` |
| **B · Embeddings** | Arm A plus `z1` (LaBraM) and `z2` (CBraMod) |
| **C · Geometry helpers** | Arm B plus workbench-only `geometry` module (`paired_mean_difference`, `cosine`, `decompose`) |

Agents interacted through three tools: `execute_python` (persistent session, output capped at 4,000 characters), `validate` (exploratory leave-one-subject-out check), and `submit` (final standalone Python file ≤32 KB plus scientific report). If an agent had not validated by turn 15, turn 15 requested validation and turn 16 requested submission.

### Sandboxed execution and evaluation

Both interactive exploration (`execute_python`) and submission evaluation (`validate` and `submit`) ran inside restricted Docker containers (non-root, no network, read-only root and allowlisted data, dropped capabilities, bounded CPU/memory/wall time) with no repository or Phase 1 access. Submitted code defined `fit(training_subjects)` (receiving 15 labeled discovery subjects) and `predict(state, a, b)` (receiving two unlabeled single-lead recordings in randomized order, presentation seed `739102`; positive favors `a` as intervention, negative favors `b`).

<details>
<summary>Investigation 01 research prompt</summary>

> You have paired overnight EEG recordings from two experimental conditions. Each subject contributed one control night and one intervention night. Both leads were measured simultaneously on each night. Develop a reproducible method for identifying the intervention night in an unseen subject when only one lead per night is available and the leads differ. Investigate how measurement configuration affects your method. Test competing explanations, report evidence that challenges your preferred approach, and state what the observations cannot establish.

The full arm-specific instructions and frozen hashes are recorded in [results/investigation-01/config.json](../results/investigation-01/config.json).

</details>

## Results

### Arm summary

All nine runs completed on the first attempt with zero infrastructure failures, using all 16 turns (14 `execute_python`, 1 `validate`, 1 `submit`) and \$5.00 in total estimated API cost across the batch.

| Arm | Mean switched accuracy | Perfect runs (32/32) | Mean matched accuracy | Total est. cost (USD) |
|---|---:|---:|---:|---:|
| A · Conventional | 97.9% | 2/3 | 99.0% | \$1.84 |
| B · Embeddings | 100.0% | 3/3 | 100.0% | \$1.71 |
| C · Geometry helpers | 66.7% | 2/3 | 66.7% | \$1.45 |

Seven of nine runs scored **32/32** on switched-lead comparisons, exceeding the best Phase 1 fixed classifier (lead-corrected CBraMod, 28/32). The entire drop in Arm C came from a single reversed decision rule in C/02 (0/32). With three runs per arm and ceiling performance on full nights, arm averages do not separate the configurations.

### Convergence on sigma minus theta

All nine submissions used spectral features only. Six converged on variants of **sigma minus theta**—mean natural-log power in 12–16 Hz minus 4–8 Hz—with or without sleep-stage filtering and lead correction:

| Run | Submitted method | Switched | Matched | Evidence |
|---|---|---:|---:|---|
| A/01 | Sigma − theta, lead-standardized | 32/32 | 32/32 | [Trace](../results/investigation-01/A/01/trace.jsonl) · [Code](../results/investigation-01/A/01/submission.py) · [Report](../results/investigation-01/A/01/report.md) · [Scores](../results/investigation-01/A/01/predictions.jsonl) |
| A/02 | N2 sigma − delta − theta, lead-standardized | 32/32 | 32/32 | [Trace](../results/investigation-01/A/02/trace.jsonl) · [Code](../results/investigation-01/A/02/submission.py) · [Report](../results/investigation-01/A/02/report.md) · [Scores](../results/investigation-01/A/02/predictions.jsonl) |
| A/03 | N2 and N3 sigma − delta, lead-standardized | 30/32 | 31/32 | [Trace](../results/investigation-01/A/03/trace.jsonl) · [Code](../results/investigation-01/A/03/submission.py) · [Report](../results/investigation-01/A/03/report.md) · [Scores](../results/investigation-01/A/03/predictions.jsonl) |
| B/01 | Sigma − theta, lead-standardized | 32/32 | 32/32 | [Trace](../results/investigation-01/B/01/trace.jsonl) · [Code](../results/investigation-01/B/01/submission.py) · [Report](../results/investigation-01/B/01/report.md) · [Scores](../results/investigation-01/B/01/predictions.jsonl) |
| B/02 | N2 sigma − theta, lead-standardized | 32/32 | 32/32 | [Trace](../results/investigation-01/B/02/trace.jsonl) · [Code](../results/investigation-01/B/02/submission.py) · [Report](../results/investigation-01/B/02/report.md) · [Scores](../results/investigation-01/B/02/predictions.jsonl) |
| B/03 | Sigma − theta, control-standardized by lead | 32/32 | 32/32 | [Trace](../results/investigation-01/B/03/trace.jsonl) · [Code](../results/investigation-01/B/03/submission.py) · [Report](../results/investigation-01/B/03/report.md) · [Scores](../results/investigation-01/B/03/predictions.jsonl) |
| C/01 | Sigma − theta, no lead correction | 32/32 | 32/32 | [Trace](../results/investigation-01/C/01/trace.jsonl) · [Code](../results/investigation-01/C/01/submission.py) · [Report](../results/investigation-01/C/01/report.md) · [Scores](../results/investigation-01/C/01/predictions.jsonl) |
| C/02 | Five spectral contrasts, reversed sign | 0/32 | 0/32 | [Trace](../results/investigation-01/C/02/trace.jsonl) · [Code](../results/investigation-01/C/02/submission.py) · [Report](../results/investigation-01/C/02/report.md) · [Scores](../results/investigation-01/C/02/predictions.jsonl) |
| C/03 | N2 sigma − theta, learned lead offset | 32/32 | 32/32 | [Trace](../results/investigation-01/C/03/trace.jsonl) · [Code](../results/investigation-01/C/03/submission.py) · [Report](../results/investigation-01/C/03/report.md) · [Scores](../results/investigation-01/C/03/predictions.jsonl) |

Band names follow the five fixed frequency intervals—delta (0.5–4 Hz), theta (4–8 Hz), alpha (8–12 Hz), sigma (12–16 Hz), and beta (16–25 Hz)—even where agent prose used different labels (B/01 and C/02 referred to 12–16 Hz as beta).

Because temazepam elevates 12–16 Hz sigma power and reduces 4–8 Hz theta power, taking their log-power difference cancels any multiplicative lead scaling shared across both bands while amplifying the pharmacological contrast. Notably, C/01 reached 32/32 on turn 5 (30 seconds elapsed) with no fitted parameters or lead correction at all. Every run achieved at least 90% exploratory switched accuracy by turn 11.

### Use of embeddings and geometry helpers

- **Embeddings**: Five of the six agents in Arms B and C inspected `z1` and `z2`, though four of those five had already found a high-scoring spectral rule first. None incorporated embeddings into a submitted predictor. C/01 ran the most direct comparison—fitting leave-one-subject-out mean-difference directions for each encoder—and obtained **16/32** on `z1` (LaBraM) and **20/32** on `z2` (CBraMod) ([C/01 trace](../results/investigation-01/C/01/trace.jsonl#L35-L36)), matching Phase 1's encoder ordering and giving concrete evidence to retain its simpler spectral rule. By contrast, B/03 checked only linear correlations between averaged embeddings and sigma power ([B/03 trace](../results/investigation-01/B/03/trace.jsonl#L39-L40)), which does not rule out complementary information.
- **Geometry helpers**: None of the three Arm C agents imported the supplied `geometry` module; C/03 computed cosine similarity directly with NumPy.

### Error handling and inaccurate reporting

Inspecting traces against evaluator records exposed sharp differences in verification behavior:

- **Self-correction (B/01)**: When an exploratory script printed 16/32 overall despite 16/16 in each switch direction, B/01 inspected its counting logic, cast boolean outcomes to integers before summing, and confirmed 32/32 ([B/01 trace](../results/investigation-01/B/01/trace.jsonl#L31-L40)).
- **Unresolved sign inversion and inaccurate report (C/02)**: All nine agents waited until turn 15, when the harness forced `validate`, leaving no Python debugging turns before turn 16's forced `submit`. After finding a 32/32 rule during exploration ([trace](../results/investigation-01/C/02/trace.jsonl#L39-L40)), C/02 submitted a five-contrast classifier to validation on turn 15 that returned `switched: 0.03125` (1/32) and `matched: 0.0` ([trace](../results/investigation-01/C/02/trace.jsonl#L60)). On turn 16, C/02 adjusted its weighting slightly but still missed its double-negative bug (projecting a negative intervention shift onto a negative direction yields a positive score, not negative), retained `score_b - score_a` ([submission.py](../results/investigation-01/C/02/submission.py#L62-L72)), and scored **0/32** ([trace](../results/investigation-01/C/02/trace.jsonl#L64)). Despite having just observed 1/32 from validation, its [report](../results/investigation-01/C/02/report.md#L8) still claimed near-perfect LOO classification accuracy. Agent reports cannot be trusted without independent evaluator records.

Evidence files: [arm summary](../results/investigation-01/summary.csv) · [run table](../results/investigation-01/investigations.csv) · [frozen config](../results/investigation-01/config.json) · [reading guide](../results/investigation-01/README.md).

## Takeaway

Full-night recordings proved too easy to differentiate arms by accuracy: sigma minus theta without lead correction already reached 32/32 on the 16 discovery subjects, leaving no headroom for pretrained representations to demonstrate added value. Furthermore, all method selection occurred with the same 16 discovery subjects in view. Before running a second agent experiment, an [observation duration study](03-observation-duration.md) measured how rapidly sigma minus theta and the Phase 1 classifiers degrade when restricted to short windows of sleep.

## Reproduction

*Provenance note:* These commands record the original local pipeline and enforce strict hash checks against the original Phase 1 build path, local `runs/` archive, and Docker image digest; they are not intended to run unmodified from a fresh clone. All 57 reviewed outputs are committed directly under [results/investigation-01/](../results/investigation-01/).

Run all commands from `eeg-research-agent/` with Docker running and the Phase 1 feature store built.

### Build the sandbox, export discovery data, and run offline checks

```bash
uv sync --group pilot
docker build -t eeg-pilot - < sandbox/Dockerfile
PYTHONPATH=src .venv/bin/python experiments/replay_submission.py
PYTHONPATH=src:../eeg-embedding-explorer/src \
  ../eeg-embedding-explorer/.venv/bin/python experiments/export_discovery.py
PILOT_DOCKER=1 .venv/bin/pytest -q
PYTHONPATH=src .venv/bin/python experiments/investigate.py
```

These commands verify 64 raw spectral predictions against the Phase 1 archive, export the 16-subject discovery bundle (~1 GB, checked against 192 Phase 1 night vectors within `rtol=1e-5, atol=1e-6`), run Docker isolation tests, and execute a zero-cost scripted mock investigation.

### Replay an archived submission offline

To replay any completed submission without API calls using the local Docker image and discovery export, pass its run ID under `runs/` (for Investigation 01, the batch runner's original archive path is `phase3/01-sonnet46-16t`, e.g., `phase3/01-sonnet46-16t/A/01`):

```bash
PYTHONPATH=src .venv/bin/python -c 'from experiments.replay_submission import replay_saved; replay_saved("phase3/01-sonnet46-16t/A/01")'
```

### Archive provenance and launching a new full-night batch

The 57 files in [results/investigation-01/](../results/investigation-01/) are byte-for-byte copies of the gitignored run directory produced by the batch runner (archived from `runs/` after review):

```bash
rsync -rc runs/phase3/01-sonnet46-16t/{A,B,C,config.json,investigations.csv,summary.csv} results/investigation-01/
```

The default `NAME` in [experiments/batch.py](../experiments/batch.py) points to the completed Investigation 01 and exits without launching agents. To run a fresh paid full-night batch, set an unused `NAME`, export `ANTHROPIC_API_KEY`, and run `uv run --group pilot python experiments/batch.py`.
