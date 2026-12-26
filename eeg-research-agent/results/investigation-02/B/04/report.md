
## Scientific Report

### Background
The prior method computed mean natural-log power in 12–16 Hz (sigma band, sleep spindles) minus 4–8 Hz (theta band) across a 15-minute window, then labelled the higher-scoring night as intervention. This achieved 100% accuracy on full nights and ~75% on 15-minute windows including switched-lead trials.

### Findings from investigation

**Band-level intervention effects (full-night means across 16 subjects):**
- Sigma (12–16 Hz): +0.22 log-µV²/Hz in intervention (lead F), reflecting sleep spindle enhancement
- Theta (4–8 Hz): –0.30 log-µV²/Hz (reduced slow oscillation / theta power)
- Alpha (8–12 Hz): –0.10 to –0.20 log-µV²/Hz (also reduced)
- Delta (0.5–4 Hz): –0.22 log-µV²/Hz (slightly reduced slow-wave power)

**Inter-lead calibration:** Lead Fpz-Cz (F) and Pz-Oz (P) have systematic mean offsets (F > P by ~0.12 for sigma-theta; F < P by ~0.44 for sigma-theta-alpha). Without correction, switching leads in a 15-minute comparison introduces a ~0.12–0.44 unit bias. Fitting a lead-specific centering constant from training subjects eliminates this bias.

**Feature selection:** Testing showed:
- Uncalibrated sigma-theta: 75.9% switched accuracy
- Calibrated sigma-theta: 77.2%
- Uncalibrated sigma-theta-alpha: 75.0% (worse due to large inter-lead bias)
- Calibrated sigma-theta-alpha: 80.7%
- Calibrated sigma-theta-alpha + 0.25·delta + 0.25·beta: 81.9% (validation: 80.2%)

The alpha subtraction increases effect size because alpha decreases substantially with intervention and is correlated with sigma in lead F. Despite introducing a larger raw inter-lead bias, the fitted offset corrects it.

Stage-selective weighting (e.g., upweighting N2 for spindle content) reduced accuracy by decreasing effective epoch counts in 15-minute windows. Uniform averaging over all retained epochs is preferable given limited data.

### Method
**fit():** For each lead (F, P), compute the population-mean score `σ – θ – α + 0.25·δ + 0.25·β` over all training subjects and conditions pooled. Store as `lead_offsets[lead]`.

**predict():** Compute window-mean band score for each recording using the same 5-band linear combination. Subtract the fitted lead-specific offset. Return `cal_a – cal_b` (positive = a is intervention).

### Validation result
Switching accuracy on 20 draws × 16 discovery subjects: **80.2%** (baseline: 75.3%, gain: +4.8 pp).

### Limitations
- **Remaining switched-lead error (~20%):** Primarily from windows with unusual stage composition (e.g., mostly REM, which shows weaker spindle enhancement). The 15-minute window may systematically sample different stage mixes across nights.
- **Small training set (15 subjects):** The fitted offsets use only 15 LOO training subjects, introducing some variance. With highly variable subjects the offset may drift.
- **Lead F beta bias:** Beta (16–25 Hz) effect differs by lead (F: +0.062, P: –0.014), so the small +0.25·beta weight is not fully lead-invariant and relies on calibration. If a novel subject's lead characteristics differ substantially from training, accuracy may degrade.
- **No temporal structure used:** We discard epoch ordering within the 15-minute window, which could contain useful information (e.g., spindle run dynamics).
