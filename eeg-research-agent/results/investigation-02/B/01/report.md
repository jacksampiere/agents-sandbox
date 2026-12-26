
## Scientific Report

### Method

The prediction rule scores each 15-minute observation by computing the natural-log sigma-theta power difference (12–16 Hz band minus 4–8 Hz band) restricted to N2-staged epochs, with a fitted lead-specific calibration offset applied before comparison.

**Scoring function** for a single recording `w`:
1. If `w` was recorded on the Fpz-Cz lead (F), subtract the fitted per-band lead offset vector from the mean band powers. This offset is estimated from training subjects as the mean difference between F and P lead band powers, pooled across both conditions.
2. Compute sigma-theta score = (mean calibrated band[3]) − (mean calibrated band[1]) using N2 epochs only. If no N2 epochs are present in the window, fall back to all epochs.

The final prediction returns `score(a) − score(b)`; positive favours `a` as the intervention night.

**Fit parameters** (15 training subjects, leave-one-out validated):
- 5 band offsets (F−P mean per band): δ ≈ +1.05, θ ≈ +0.66, α ≈ +0.63, σ ≈ +0.80, β ≈ +0.82 (all in ln µV²/Hz units). F lead shows systematically higher power across all bands.
- N2 weight = 1.0 (use N2-only score when available).

### Evidence and Comparison

**Full-night accuracy** (same lead): all methods achieve 100% (32/32) — the sigma-theta contrast is robust over full nights.

**Simulated 15-minute windows** (LOO, ~200 draws × 16 subjects × 4 switch directions, switched-lead only):

| Method | Switched accuracy |
|---|---|
| Baseline (no calibration, all epochs) | 0.757 |
| Calibration only (all epochs) | 0.766 |
| N2-only, no calibration | 0.775 |
| **N2-only + calibration (submitted)** | **0.785** |

**Formal validation** (20 draws, discovery fold): switched = **0.788**, gain = +0.034 over baseline (0.753). Matched-lead accuracy = 0.797.

### Rationale

Two improvements over the baseline:

1. **N2 restriction**: Sleep spindles (12–16 Hz) occur predominantly during N2 sleep. Restricting the sigma-theta score to N2 epochs reduces noise from REM and N3 stages where spindle activity is minimal, sharpening the contrast.

2. **Lead calibration**: The Fpz-Cz lead produces systematically higher log-power than Pz-Oz across all bands (≈ 0.65–1.05 ln units), because the frontal midline placement captures different brain regions. Without correction, cross-lead comparisons are biased — a subject on the F lead appears to have higher sigma-theta regardless of condition. The per-band F−P offset, estimated from training data, removes this bias.

### Limitations

- **Small N2 samples**: ~25% of 15-minute windows contain no N2 epochs, forcing fallback to all-epoch scoring. The N2 fraction itself varies by time of night and subject, introducing noise.
- **Variable spindle frequency**: Sleep spindle frequency varies across subjects (12–15 Hz). The fixed 12–16 Hz band may not optimally capture all subjects' spindles; a subject-adaptive band could help but requires within-subject calibration unavailable at prediction time.
- **Strongest counterevidence**: For some subjects with small sigma-theta differences across nights (S13: P-F cross-lead diff = 0.011 on full nights; S15: 0.035), even the calibrated method has near-chance performance on 15-minute windows. These subjects appear to have minimal intervention-related spindle enhancement, and no refinement of the frequency scoring substantially helps them.
- **Lead calibration is global**: The fitted offset averages over all subjects and conditions. Subject-specific lead offsets would be more accurate but require paired observations during prediction.
