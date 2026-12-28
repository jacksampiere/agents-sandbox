# Observation Duration: Short-Window Degradation

Full-night recordings left no headroom to distinguish agent arms in Investigation 01 because sigma minus theta without lead correction already reached 32/32 on the 16 discovery subjects. This observation duration study measured how rapidly sigma minus theta and the three Phase 1 fixed classifiers degrade when prediction is restricted to 5-, 15-, 30-, or 60-minute windows of sleep, and diagnosed whether errors stemmed from lead switching or from within-night variability.

## Protocol

For each of the 16 discovery subjects, full nights from the other 15 subjects were used to fit coordinate standardization, mean temazepam shifts $M$, and mean lead shifts $D$, exactly as in [Phase 1](01-phase1.md). Those full-night estimates were then applied unchanged to shortened windows from the excluded subject.

Window sampling followed a fixed nested schedule:

- **Nested centers**: 100 window pairs per subject were drawn across the eligible span where a full 60-minute window fit (a 30-minute margin at each end of the retained sleep span). Corresponding relative positions were paired across the placebo and temazepam nights, with 5-, 15-, 30-, and 60-minute windows nested around the same center.
- **Aligned epochs and missingness**: Every method and both leads saw the exact same epochs. Elapsed time was measured between the first and last retained sleep epochs; gaps reduced the number of EEG epochs inside a window. Pairs in which either window contained no retained sleep received 0.5 credit (3.8% of 5-minute pairs, 1.8% of 15-minute pairs, 1.1% of 30-minute pairs, and 0.5% of 60-minute pairs).
- **Uncertainty**: Both switch directions and all 100 draws were averaged within each subject before averaging across the 16 subjects. Paired subject-level bootstraps (2,000 draws, seed 41) and leave-one-subject-out omission ranges quantified variability across the 16 subjects.

## Results

### Switched-lead accuracy across durations

For the three Phase 1 methods, lead correction subtracted the training-fold mean lead shift $D$ on switched comparisons. Applying a learned lead correction to sigma minus theta changed switched accuracy by less than 1 percentage point at every duration (−0.2 pp at 5 min, +0.6 pp at 15 min, −0.1 pp at 30 min, −0.1 pp at 60 min; full lead-corrected values are in [summary.csv](../results/observation-duration/summary.csv)); the rule without lead correction is reported below.

| Method | 5 min | 15 min | 30 min | 60 min | Full night |
|---|---:|---:|---:|---:|---:|
| **Sigma − theta (no lead correction)** | **73.8%** | **75.2%** | **78.6%** | **85.0%** | **100.0%** |
| Five-band spectral, lead-corrected | 69.1% | 70.3% | 71.8% | 75.2% | 84.4% |
| CBraMod, lead-corrected | 67.8% | 68.6% | 71.2% | 75.8% | 87.5% |
| LaBraM, lead-corrected | 58.3% | 60.1% | 61.0% | 61.2% | 62.5% |

- **Sigma minus theta led at every duration**, retaining 73.8% switched accuracy with 5 minutes per night and 75.2% at 15 minutes.
- **Comparison with CBraMod**: Lead-corrected CBraMod narrowed its deficit relative to sigma minus theta from 12.5 pp on full nights to 6.1 pp at 5 minutes (95% CI for the narrowing: −2.1 to +15.6 pp), but sigma minus theta remained ahead at 5 minutes (95% CI: +1.6 to +10.8 pp; leave-one-subject-out range +4.7 to +7.1 pp).

![Switched accuracy with and without lead correction across observation durations.](../results/observation-duration/accuracy.png)

![Paired differences in switched accuracy relative to sigma minus theta without lead correction.](../results/observation-duration/differences.png)

### Matched-lead versus switched-lead degradation

Most of the accuracy loss on short windows occurred even when both nights used the same lead. For sigma minus theta without lead correction, shortening from full nights to 5 minutes reduced switched accuracy by **26.2 pp**, of which **24.6 pp** was already lost with matched leads and only **1.6 pp** was attributable to switching leads:

| Duration | Matched leads | Switched leads | Switching gap |
|---|---:|---:|---:|
| 5 min | 75.4% | 73.8% | 1.6 pp |
| 15 min | 77.8% | 75.2% | 2.7 pp |
| 30 min | 80.8% | 78.6% | 2.3 pp |
| 60 min | 88.4% | 85.0% | 3.4 pp |
| Full night | 100.0% | 100.0% | 0.0 pp |

The three lead-corrected Phase 1 methods likewise showed smaller switching gaps at 5 minutes than on full nights. Because accuracy compresses toward chance as both matched and switched comparisons become noisy, a smaller switching gap does not by itself imply smaller underlying lead differences.

![Matched and switched accuracy across observation durations for all four methods.](../results/observation-duration/leads.png)

### Time-of-night and sleep-stage diagnostics

To examine where short-window errors concentrated, windows were binned by relative position in the night (early, middle, and late thirds of the eligible center range) and by sleep-stage imbalance between nights (half the $L_1$ distance between the two windows' stage-proportion vectors, grouped into thirds of $[0, 1]$, excluding empty pairs).

For sigma minus theta without lead correction (switched accuracy, weighting contributing subjects equally):

| Diagnostic bin | 5 min | 15 min |
|---|---:|---:|
| Time of night: early / middle / late | 80.4% / 76.8% / 64.3% | 82.5% / 76.2% / 66.8% |
| Stage imbalance: low / medium / high | 85.3% / 76.4% / 66.3% | 86.3% / 76.4% / 67.0% |

Accuracy was highest early in the night and when both windows shared similar sleep-stage composition, and lowest late in the night or when stage composition diverged sharply. Because time of night, stage composition, and empty windows covary, these diagnostics do not isolate their separate causal contributions.

Evidence files: [summary estimates and intervals](../results/observation-duration/summary.csv) · [time and stage diagnostics](../results/observation-duration/diagnostics.csv).

## Takeaway

[Investigation 02](04-investigation-02.md) required a prediction task that was nontrivial yet rich enough for methods to exploit within-window structure. Fifteen-minute windows met both criteria: sigma minus theta fell from 100% to 75.2% switched accuracy while still providing up to 30 sleep epochs per night for stage weighting or epoch-level modeling (versus at most 10 epochs at 5 minutes and 85.0% accuracy at 60 minutes). Since LaBraM and CBraMod were tested here only with a single fixed mean-difference rule, Investigation 02 tested whether autonomous agents—training on full nights with the ~75% sigma-minus-theta baseline disclosed—could improve 15-minute switched-lead accuracy with or without pretrained embeddings.

## Reproduction

*Provenance note:* `observation_duration.py` verifies exact hashes against the original local discovery export and `runs/` archive and will not run unmodified from a fresh clone. The five reviewed aggregate figures and CSVs are committed under [results/observation-duration/](../results/observation-duration/).

Run from `eeg-research-agent/` using the project environment (no Docker, API calls, or new export required). Requires a completed Phase 1 feature store, a local discovery export, and the archived C/01 predictions.

```bash
PYTHONPATH=src .venv/bin/python experiments/observation_duration.py
```

The script verifies the discovery export against Investigation 01's frozen configuration, checks full-night vectors and predictions before scoring shortened windows, and prints a new `runs/<run-id>-duration/` directory. The five reviewed files in [results/observation-duration/](../results/observation-duration/) are byte-for-byte copies of the aggregate figures and CSVs from that run:

```bash
mkdir -p results/observation-duration
rsync -rc runs/<run-id>-duration/{accuracy.png,leads.png,differences.png,summary.csv,diagnostics.csv} results/observation-duration/
```
