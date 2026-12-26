
## Scientific Report

### Method

The prediction rule scores each 15-minute recording by computing the mean log-power difference between the sleep-spindle band (12–16 Hz) and the theta band (4–8 Hz): **score = mean(bands[:,3] − bands[:,1])**, restricted to N2 sleep epochs. When fewer than 3 N2 epochs are present the score is blended toward the all-stage average with weight proportional to N2 count. This signal was chosen because the sigma-band (bands[:,3]) showed a consistent, large positive shift in the intervention night (mean +0.22 nats, 100% sign consistency across both leads and all 16 subjects on full nights).

**Lead calibration.** Because Fpz-Cz (F) and Pz-Oz (P) recordings have systematically different sigma-theta baseline values (F mean ≈ −0.56, P mean ≈ −0.81 in training data), raw scores cannot be compared across lead types without bias. During `fit`, the per-lead mean N2 sigma-theta score is computed over all training subjects and conditions. During `predict`, each recording's score is adjusted by subtracting its lead's training mean before comparison. This correction is essential for the switched-lead scenario: without it, subject 15 (lead offset +0.41 > intervention effect +0.20) is systematically misclassified on full nights.

### Evidence

Offline simulations with 15-minute random windows confirmed:

| Method | Switched accuracy (simulated) |
|---|---|
| Prior rule (all stages, no calibration) | ≈ 0.74 |
| N2-only, no calibration | ≈ 0.75 |
| N2-only + lead calibration (all subjects) | ≈ 0.76 |

Formal validation on 20 draws × 16 held-out subjects:

- **Switched accuracy: 0.783** (baseline prior: 0.753, gain: +0.030)
- Matched-lead accuracy: 0.797

### Comparison with previous method

The submitted method retains the core sigma-theta feature but adds (1) N2-epoch filtering and (2) lead-specific mean subtraction. The gain on the switched-lead evaluation metric is approximately +3 percentage points. The improvement is modest but theoretically motivated: lead calibration directly addresses the root cause of one systematic failure mode (large lead offsets exceeding the intervention effect in a minority of subjects).

### Strongest limitation / counterevidence

The lead-calibration means are estimated from only ~15 training subjects, so they carry meaningful estimation error (SD of per-subject means ≈ 0.17 nats). In leave-one-out cross-validation, removing one subject shifts the calibration modestly but does not reverse it. More fundamentally, the N2 filter reduces the available sample within each 15-minute window (≈22% of random windows contain zero N2 epochs), and the soft fallback reintroduces stage-pooled noise in those cases. A subject-adaptive approach (using within-window lead normalization) could not be validated with only one lead per night at prediction time, leaving the population-level calibration as an approximation.
