
## Scientific Report

### Background
The prior method averaged natural-log power in the sigma band (12–16 Hz), subtracted the theta band (4–8 Hz), and labelled the higher-scoring 15-minute window as the intervention night. It achieved 100 % accuracy on full nights and ~75 % on 15-minute windows (both matched and switched leads).

### Investigation

**Lead bias.** The Fpz-Cz (F) lead produces a systematically higher sigma-theta score than Pz-Oz (P) by approximately 0.14 nepers (grand-mean: F = −1.00, P = −1.14). The intervention effect is ~0.52 nepers. This creates an asymmetry in the switched-lead scenario: when the intervention recording happens to come from lead F and the control from lead P, the lead bias and the intervention effect add (easy case, ~80 % correct); when they oppose (intervention on P, control on F), accuracy drops to ~69 %.

**Frequency optimisation.** Per-frequency t-statistics identified the theta range (6–8 Hz) as the most discriminative in raw terms (IV strongly decreases theta) and the 12–14 Hz peak within sigma as the dominant increase. Narrowing the sigma band to 12–14 Hz gave slightly higher matched accuracy but negligible improvement on switched accuracy.

**Stage weighting.** N3 sleep showed the highest effect size (Cohen d ≈ 1.4) and N2 showed d ≈ 1.0, versus REM/N1 d ≈ 0.6–0.7. Stage-proportional weighting was tested but produced no measurable gain over uniform averaging across a 15-minute window, possibly because all stages are present in most windows.

**Lead calibration.** Z-scoring each recording's raw score using lead-specific training moments (mean and SD pooled across both conditions) placed both leads on the same scale. In simulation, this reduced the asymmetry between the two switched directions (from 80 %/69 % to 75 %/74 %) while leaving the overall mean almost unchanged. On the validation folds the calibrated method achieved 76.1 % switched accuracy versus 75.3 % baseline, a gain of 0.78 percentage points.

### Final Method
`fit()` computes, per lead, the grand mean and SD of the sigma-theta score from training subjects across both conditions. `predict()` computes the sigma-theta score for each unlabeled recording, z-scores it using the matching lead's training moments, and returns the difference. The sign indicates which recording is the intervention night.

### Limitations
The gain over the prior method is small (~1 pp). The fundamental bottleneck is window-sampling variance: a 15-minute window contains ~30 epochs, and the epoch-level effect size is only ~0.63, giving a window-level SNR of ~0.63/√30 ≈ 0.12 effect sizes per window. Lead calibration is estimated from only 15 training subjects per fold, introducing shrinkage uncertainty. The calibration also assumes the lead-bias is stable across subjects, which may not hold in a new cohort.
