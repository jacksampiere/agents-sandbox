# Final Held-Out Evaluation

The final evaluation opened the 6 reserved subjects once, under a frozen protocol, to test whether the gains observed on the 16 discovery subjects transferred to unseen subjects and whether Arm B's access to pretrained representations conferred any generalization advantage over Arm A.

## Protocol

Before loading any reserved recordings, all 10 Investigation 02 submissions (five independent replicates per arm, labeled `A/01`–`A/05` and `B/01`–`B/05`, with **A/04** and **B/04** pre-specified as the discovery leaders) and four fixed baselines (sigma minus theta without lead correction and the three lead-corrected Phase 1 classifiers) were frozen in [results/heldout/protocol.json](../results/heldout/protocol.json):

- **Training**: Each submitted procedure and Phase 1 baseline was fit once on all 16 discovery subjects' full nights inside the restricted Docker sandbox (only discovery files mounted). Sigma minus theta without lead correction required no fit.
- **Test schedule**: Each of the 6 reserved subjects was scored on 100 stratified 15-minute window pairs (window seed `20263`, presentation seed `739102`, 30-minute end margins), with all four lead views (FF, PP, FP, PF) per draw (1,200 switched comparisons total). All 600 window pairs contained retained sleep in both windows (zero empty pairs).
- **Endpoints**: The primary endpoint was mean switched accuracy (averaged across draws and switch directions within each subject, then equally across the 6 subjects) for **Arm B minus Arm A** (averaging the five submissions per arm). Leave-one-subject-out omission ranges (`omit_min`, `omit_max`) quantified sensitivity to individual subjects; with $N = 6$, these are sensitivity checks rather than confidence intervals.

## Results

### Primary comparison and baselines

| Method | Temazepam on F (PF) | Temazepam on P (FP) | Matched | Switched | Gain vs. sigma − theta | Omit-1 gain range |
|---|---:|---:|---:|---:|---:|---:|
| Sigma − theta (no lead correction) | 83.67% | 67.83% | 78.58% | 75.75% | — | — |
| **Arm A · Conventional (mean of 5)** | 82.00% | 72.57% | 79.78% | **77.28%** | +1.53 pp | +1.06 to +1.96 pp |
| **Arm B · A + embeddings (mean of 5)** | 82.43% | 71.37% | 79.12% | **76.90%** | +1.15 pp | +0.40 to +1.66 pp |
| A/04 (pre-specified leader) | 87.67% | 69.33% | 79.75% | 78.50% | +2.75 pp | +1.00 to +5.20 pp |
| B/04 (pre-specified leader) | 87.00% | 69.67% | 79.83% | 78.33% | +2.58 pp | +0.80 to +5.10 pp |
| Phase 1 · Five-band spectral, lead-corrected | 71.67% | 68.50% | 72.75% | 70.08% | −5.67 pp | −7.20 to −4.50 pp |
| Phase 1 · CBraMod, lead-corrected | 63.33% | 76.50% | 72.50% | 69.92% | −5.83 pp | −9.60 to −3.10 pp |
| Phase 1 · LaBraM, lead-corrected | 43.00% | 71.00% | 55.00% | 57.00% | −18.75 pp | −21.90 to −15.00 pp |

Key findings:

- **No advantage from embedding access**: On the primary endpoint, **Arm B finished 0.38 pp behind Arm A** (76.90% vs. 77.28%; omit-1 range −0.66 to −0.16 pp). Across the 6 subjects, B minus A was −0.4, +0.3, −0.8, −1.5, +1.0, and −0.9 pp. The negligible +0.11 pp discovery difference reversed sign on unseen subjects, and all 10 submissions used spectral rules only.
- **Discovery leaders generalized with smaller gains**: Both A/04 (+2.75 pp, 78.50%) and B/04 (+2.58 pp, 78.33%) outperformed sigma minus theta without lead correction (75.75%), though their gains attenuated from +4.6–4.8 pp in discovery to +2.6–2.8 pp on unseen subjects. Leaving out any one subject kept the mean gain positive for both. The two leaders disagreed on only 20 of 1,200 switched comparisons, improving on the same 4 subjects and regressing by 8.5–10 pp on the other 2.
- **Phase 1 baselines trailed substantially**: Lead-corrected five-band spectral (70.08%) and lead-corrected CBraMod (69.92%) performed almost identically (−0.17 pp difference, omit-1 range −5.10 to +2.70 pp) and trailed sigma minus theta by ~5.7–5.8 pp. Lead-corrected LaBraM scored 57.00%.
- **Directional asymmetry persisted across leads**: On discovery, A/04 and B/04 gained almost entirely on FP (temazepam on P). On the 6 reserved subjects, both gained more on PF (temazepam on F: 83.67% → 87.67% / 87.00%) than on FP (67.83% → 69.33% / 69.67%). Although average switching gaps narrowed from 2.83 pp (sigma minus theta) to 1.25 pp (A/04) and 1.50 pp (B/04), both methods still scored ~18 pp higher on PF than on FP—showing that a small average switching penalty can mask large lead-direction asymmetry.

### All ten submissions on the reserved cohort

| Run | Switched | Gain vs. sigma − theta | Omit-1 gain range | Matched |
|---|---:|---:|---:|---:|
| A/01 | **78.83%** | +3.08 pp | +2.20 to +4.30 pp | 83.00% |
| A/04 *(leader)* | 78.50% | +2.75 pp | +1.00 to +5.20 pp | 79.75% |
| B/04 *(leader)* | 78.33% | +2.58 pp | +0.80 to +5.10 pp | 79.83% |
| B/05 | 77.83% | +2.08 pp | +1.50 to +2.60 pp | 78.75% |
| B/01 | 77.25% | +1.50 pp | +1.00 to +2.10 pp | 79.42% |
| A/05 | 76.75% | +1.00 pp | +0.60 to +1.70 pp | 78.58% |
| A/02 | 76.67% | +0.92 pp | +0.50 to +1.60 pp | 78.58% |
| B/02 | 76.58% | +0.83 pp | 0.00 to +1.60 pp | 79.42% |
| A/03 | 75.67% | −0.08 pp | −1.10 to +0.60 pp | 79.00% |
| B/03 | 74.50% | −1.25 pp | −1.60 to −0.80 pp | 78.17% |

Eight of ten submissions outperformed sigma minus theta on the reserved cohort; only the two variants without lead correction (A/03 and B/03) did not. Notably, **A/01** (N2-preferred sigma minus theta—scoring N2 sleep epochs when present and falling back to all sleep otherwise—with separate N2 and all-sleep lead centering) achieved the highest held-out accuracy overall (78.83%, +3.08 pp; matched 83.00%), slightly ahead of the pre-specified five-band leaders A/04 and B/04—consistent with its stronger sleep-stage sensitivity and smaller discovery overfitting.

Evidence files: [aggregate scores](../results/heldout/summary.csv) · [paired differences](../results/heldout/paired.csv) · [frozen protocol](../results/heldout/protocol.json) · [archive guide](../results/heldout/README.md).

## Takeaway

The final evaluation confirmed two central conclusions: (1) autonomous research agents refined an already-strong spectral rule into procedures whose average gains generalized to unseen subjects (+1.15 to +1.53 pp across arms; +2.58 to +3.08 pp for the strongest methods), and (2) giving agents access to frozen LaBraM and CBraMod embeddings produced no predictive benefit on either discovery (+0.11 pp) or held-out subjects (−0.38 pp). With only 6 reserved subjects and 5 runs per arm, precision remains limited. These conclusions are bounded by the study's scope: two frozen encoders, a baseline-disclosed prompt design, and a benzodiazepine whose primary EEG signature is strongly spectral.

## Reproduction

*Provenance note:* `experiments/heldout.py` is recorded as an audit log of the one-time evaluation; it is provenance-locked to the original local `runs/investigation-02/` batch, export/image digests, and completion manifest (`runs/heldout/manifest.json`), and is not runnable unmodified from a fresh clone.

Run from `eeg-research-agent/` with Docker running, the local `eeg-pilot` image, the Phase 1 feature store, and the sibling extraction environment (no API key needed).

### Discovery-only smoke test

```bash
HELDOUT_SMOKE=1 PYTHONPATH=src:../eeg-embedding-explorer/src \
  ../eeg-embedding-explorer/.venv/bin/python -B -m pytest -q tests/test_heldout.py
```

### Run the held-out evaluation (one-time)

```bash
PYTHONPATH=src:../eeg-embedding-explorer/src \
  ../eeg-embedding-explorer/.venv/bin/python -B -m experiments.heldout
```

The evaluator freezes `protocol.json` before loading the reserved nights, verifies regenerated features against all 72 stored night vectors, and blocks re-execution once `manifest.json` records completion. The aggregate tables and protocol in [results/heldout/](../results/heldout/) are verified against the completed run manifest; subject-level scores and per-window predictions remain private in `runs/heldout/`.
