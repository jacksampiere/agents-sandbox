# Phase 1: Fixed Classifiers and Lead-Shift Feasibility

Phase 1 tested whether temazepam produces a measurable signal in full-night EEG representations, how strongly switching leads disrupts linear classification, and how much of that disruption a population-average lead correction removes. No research agents were run in Phase 1; the results established fixed baselines and confirmed that the task posed a tractable, non-trivial problem.

## Study design and data

### Cohort and split

The study uses the 22 subjects in the [Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/1.0.0/) Sleep Telemetry subset. Each subject completed one placebo night and one temazepam night (temazepam occurred first for 10 of 22 subjects). Condition labels come from `ST-subjects.xls`, keyed by subject and night; night order is never used as a feature.

Before feature extraction, subject IDs were ordered by the SHA-256 digest of `EEG-v1|telemetry|<subject>` (split digest prefix `9fddb911`). The first 6 subjects were sealed as a reserved evaluation cohort and excluded from all fitting, diagnostics, and model selection. The remaining 16 subjects form the discovery cohort.

### Two-by-two pairing and view codes

Two EEG leads—Fpz-Cz (**F**) and Pz-Oz (**P**)—were recorded simultaneously on every night. Each subject therefore yields four cells:

| | F (Fpz-Cz) | P (Pz-Oz) |
|---|---|---|
| **Placebo night** | Placebo F | Placebo P |
| **Temazepam night** | Temazepam F | Temazepam P |

Pairing one lead from each night produces four comparisons per subject, labeled with the placebo lead first and the temazepam lead second:

- **FF** / **PP** (matched leads): both nights recorded from F, or both from P.
- **FP** / **PF** (switched leads): placebo on F and temazepam on P, or placebo on P and temazepam on F.

Because the two switched comparisons share the same underlying nights, per-subject accuracy is averaged across FP and PF before averaging across subjects.

### Preprocessing and representations

Recordings (100 Hz) were segmented into aligned 30-second epochs after the sibling loader's 0.3 Hz high-pass filter. Scored sleep epochs (N1, N2, N3, REM) were retained; any epoch producing a nonfinite value in any lead or representation was excluded across all leads and representations simultaneously. Across all 44 nights, 38,268 sleep epochs were pooled (489–1,020 per night, with zero nonfinite drops), yielding 264 night-level vectors (44 nights × 2 leads × 3 representations).

| Representation | Dimensions | Description |
|---|---:|---|
| Spectral | 5 | Natural-log Welch power in 0.5–4, 4–8, 8–12, 12–16, and 16–25 Hz |
| LaBraM | 200 | Frozen pretrained encoder with explicit electrode position input |
| CBraMod | 200 | Frozen pretrained encoder without explicit electrode name input |

- **Spectral features**: Welch PSD with 4-second Hann windows, 50% overlap, and constant detrending; trapezoid integration over half-open bands `[low, high)`, floored at $10^{-12}\ \mu\text{V}^2$, natural-log transformed, then averaged across retained epochs.
- **Pretrained encoders**: Each encoder processed one lead at a time with weights frozen. Because LaBraM and CBraMod differ in architecture and pretraining as well as channel metadata, comparing them does not isolate the effect of electrode-name inputs.
- **Shared annotations**: Sleep-stage annotations draw on both EEG leads and auxiliary signals. Feature inputs are masked to a single lead, but epoch selection relies on shared stage labels.

## Classification protocol

Each representation was evaluated by leave-one-subject-out cross-validation across the 16 discovery subjects. In each fold, the 15 training subjects were used to:

1. Standardize each coordinate (zero mean, unit variance; zero coordinates dropped in practice).
2. Estimate the mean temazepam shift $M$ (average across subjects of each subject's lead-averaged temazepam-minus-placebo difference).
3. Estimate the mean lead shift $D$ (average across subjects of each subject's night-averaged P-minus-F difference).

No regression or iterative optimization was performed; the classifier weights are the entries of $M$. Formal definitions of $D$, $M$, and residual lead interference are given in the [geometry appendix](appendix-geometry.md).

For each test pair, the two nights were presented in randomized order (seed 41, identical across representations) as nights $A$ and $B$, with only the standardized feature vector and lead label supplied. With $\Delta = x_B - x_A$:

- **Raw rule**: $\text{score} = \Delta \cdot M$.
- **Lead-corrected rule**: $\text{score} = (\Delta - \ell D) \cdot M$, where $\ell = +1$ for F → P, $\ell = -1$ for P → F, and $\ell = 0$ for matched leads.

Projecting the observed difference onto $M$ tests directional alignment: if $B$ minus $A$ resembles the average temazepam shift, $\Delta \cdot M$ is positive and favors $B$; if it points opposite, $\Delta \cdot M$ is negative and favors $A$. Uncertainty was quantified via 2,000 paired subject-level bootstrap resamples (seed 41, reporting 2.5th–97.5th percentiles) and leave-one-subject-out omission ranges on the fixed out-of-fold scores.

## Results

### Matched-lead and switched-lead accuracy

| Representation | Rule | FF | PP | Matched | FP | PF | Switched (95% CI) | Matched − Switched |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Spectral | Raw | 16/16 | 16/16 | 100.0% | 16/16 | 2/16 | 56.3% (50.0–65.6%) | 43.8 pp |
| Spectral | Lead-corrected | 16/16 | 16/16 | 100.0% | 14/16 | 13/16 | 84.4% (71.9–96.9%) | 15.6 pp |
| CBraMod | Raw | 16/16 | 15/16 | 96.9% | 16/16 | 9/16 | 78.1% (65.6–90.6%) | 18.8 pp |
| CBraMod | Lead-corrected | 16/16 | 15/16 | 96.9% | 15/16 | 13/16 | 87.5% (78.1–96.9%) | 9.4 pp |
| LaBraM | Raw | 16/16 | 9/16 | 78.1% | 5/16 | 14/16 | 59.4% (50.0–68.8%) | 18.8 pp |
| LaBraM | Lead-corrected | 16/16 | 9/16 | 78.1% | 12/16 | 8/16 | 62.5% (53.1–75.0%) | 15.6 pp |

Key observations:

- **Matched leads**: All three representations reached 16/16 on F. On P, spectral reached 16/16 and CBraMod 15/16, whereas LaBraM dropped to 9/16 despite no lead switch; the cause of LaBraM's weaker performance on P is unknown.
- **Raw switched leads**: Switching leads reduced spectral accuracy from 100.0% to 56.3% (16/16 on FP, 2/16 on PF); for 14 of 16 subjects, the raw spectral rule selected whichever night used P. Raw CBraMod also favored P (16/16 FP vs. 9/16 PF), while raw LaBraM favored F (5/16 FP vs. 14/16 PF).
- **Lead correction**: Subtracting the training-fold mean lead shift $D$ raised spectral switched accuracy by **+28.1 pp** (95% CI: +15.6 to +40.6 pp) to 84.4%, removing most of the directional bias (14/16 FP, 13/16 PF). CBraMod gained **+9.4 pp** (95% CI: −3.1 to +21.9 pp) to 87.5%, and LaBraM gained **+3.1 pp** (95% CI: −12.5 to +18.8 pp) to 62.5%.
- **Remaining gap**: Because $D$ is a cohort average, subject-specific deviations from $D$ along $M$ still perturb individual comparisons—helping one switch direction and hurting the other. Under every method and rule, every subject had at least one of the two switched comparisons correct.

![Matched and switched accuracy before and after lead correction.](../results/prediction/accuracy.png)

### Paired comparisons and error complementarity

Paired within-subject differences in switched accuracy (percentage points, with 95% bootstrap intervals):

| Representation | Lead-corrected − Raw | Raw − Raw spectral | Lead-corrected − Lead-corrected spectral |
|---|---:|---:|---:|
| Spectral | +28.1 (+15.6 to +40.6) | — | — |
| CBraMod | +9.4 (−3.1 to +21.9) | +21.9 (+6.3 to +34.4) | +3.1 (−12.5 to +18.8) |
| LaBraM | +3.1 (−12.5 to +18.8) | +3.1 (−9.4 to +18.8) | −21.9 (−37.5 to −3.1) |

After lead correction, CBraMod led five-band spectra by 3.1 pp (one comparison out of 32), with a 95% interval spanning −12.5 to +18.8 pp and a leave-one-subject-out range of 0.0 to +6.7 pp—dropping a single subject eliminates the lead.

Despite similar overall accuracy after correction, spectral features (5 errors: 2 FP, 3 PF) and CBraMod (4 errors: 1 FP, 3 PF) shared only **one** individual error (a PF comparison). At the subject level (both switches correct):

| Outcome (lead-corrected) | Subjects |
|---|---:|
| Both CBraMod and spectral correct on both switches | 8 |
| Only CBraMod correct on both switches | 4 |
| Only spectral correct on both switches | 3 |
| Neither correct on both switches | 1 |

![Per-subject raw and lead-corrected switched accuracy across all three representations.](../results/prediction/subjects.png)

Evidence files: [prediction summary](../results/prediction/summary.csv) · [switch counts](../results/prediction/switch_counts.csv) · [geometry summary](../results/geometry/summary.csv) · [provenance](../results/provenance.json).

## Takeaway

Phase 1 showed that a five-band spectral baseline and a frozen pretrained encoder (CBraMod) reached nearly identical switched-lead accuracy (84.4% vs. 87.5%) after a simple mean lead correction, while making largely non-overlapping errors. Neither the spectral representation nor the encoders were optimized beyond a single unweighted mean-difference direction. Investigation 01 tests whether autonomous research agents—given full discovery recordings, a Python sandbox, and optional access to the same two encoders—can diagnose the lead shift independently and develop a stronger procedure.

## Reproduction

Run all commands from `eeg-research-agent/`.

### Prerequisites and environments

- Python 3.12 via [uv](https://docs.astral.sh/uv/)
- `wget` for downloading Sleep-EDF (`brew install wget` on macOS)
- Sibling repository at `../eeg-embedding-explorer` (provides the EDF loader and encoder adapters with pinned `torch`, `mne`, and `braindecode`)

```bash
uv sync
(cd ../eeg-embedding-explorer && uv sync)
```

### Model weights and data

Place the two encoder checkpoints inside `../eeg-embedding-explorer`:

| Encoder | Path | Source | Size |
|---|---|---|---|
| LaBraM | `../eeg-embedding-explorer/weights/labram/braindecode_labram_base.pt` | Hugging Face `braindecode/Labram-Braindecode` | 22 MB |
| CBraMod | `../eeg-embedding-explorer/weights/cbramod/pretrained_weights.pth` | Hugging Face `weighting666/CBraMod` | 19 MB |

Download and verify the Sleep Telemetry EDF recordings (~1.1 GB, ODC-By):

```bash
mkdir -p ../eeg-embedding-explorer/data/sleep-edfx
cd ../eeg-embedding-explorer/data/sleep-edfx
BASE=https://physionet.org/files/sleep-edfx/1.0.0
wget -nc "$BASE/SC-subjects.xls" "$BASE/ST-subjects.xls" "$BASE/SHA256SUMS.txt"
wget -r -np -nH --cut-dirs=3 -nc -A 'ST7*.edf' "$BASE/sleep-telemetry/"
grep -E 'sleep-telemetry|S[CT]-subjects.xls' SHA256SUMS.txt | sed 's/ /  /' | shasum -a 256 -c --quiet \
  && echo "checksums OK"
cd -
```

Set `EEG_DATA_ROOT` or `EEG_EXPLORER_ROOT` if the data or sibling repo live elsewhere (encoder weights are resolved under `<sibling>/weights/`).

### Build, analyze, and verify

```bash
PYTHONPATH=src:../eeg-embedding-explorer/src \
  uv run --project ../eeg-embedding-explorer python experiments/build_features.py
uv run python experiments/geometry.py
uv run python experiments/predict.py
uv run pytest -q
uv run ruff check .
uv run ruff format --check .
```

Expected checks:

- `splits/telemetry.json` digest begins with `9fddb911`.
- Build output (`runs/<run-id>-build/`): 44 labeled nights, 38,268 pooled epochs, 9/9 passing isolation checks; updates `features/current` to point to the six parquet files (44 vectors each).
- `geometry.py` and `predict.py` verify the frozen split, input hashes, and settings against [results/provenance.json](../results/provenance.json) before refreshing [results/geometry/](../results/geometry/) and [results/prediction/](../results/prediction/). Full per-run artifacts stay local in `runs/`. (Exact SHA-256 verification assumes the same hardware/software stack; minor floating-point drift across platforms will trip strict hash checks even when numerical results match.)
