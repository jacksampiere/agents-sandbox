## Scientific Report

### Method Summary

The submitted method extends the previous sigma-theta rule with two modifications: (1) **N2-stage filtering** — the sigma-theta score is computed only over NREM stage 2 (N2) epochs within the 15-minute window, with a fallback to all epochs when no N2 epochs are present; and (2) **lead-specific calibration** — the score for each recording is centered by subtracting the grand mean sigma-theta score for that lead (F or P), estimated from the 15 training subjects across both conditions.

**Scoring function:** For each recording `r` with lead `l`:
```
score(r) = mean_{N2 epochs}[ln P(12–16 Hz) − ln P(4–8 Hz)] − mean_l
```
where `mean_l` is the training-data grand mean for lead `l` restricted to N2 epochs. When no N2 epochs are present, all-epoch scores and their corresponding lead means are used. The prediction returns `score(a) − score(b)`; positive favors `a` as the intervention night.

### Evidence for the Method

**N2 filtering:** Exploration of the discovery data showed that the sigma (12–16 Hz) effect of the intervention is concentrated in NREM sleep — the sigma increase was +0.22 nats in N2 versus a weaker effect in REM. Restricting to N2 epochs markedly reduced within-condition variance. In 500-draw simulations per subject, N2-filtered scoring improved switched accuracy from ~0.740 to ~0.774 (mean over both switch directions), and from ~0.753 (baseline on the same windows) to ~0.786 on the validation fold.

**Lead calibration:** The F lead (Fpz-Cz) has a systematically higher sigma-theta score than the P lead (Pz-Oz) by approximately 0.14 nats (all epochs) or 0.26 nats (N2 epochs). Without calibration, the two switch directions are asymmetric: accuracy ~0.815 when intervention=F and ~0.666 when intervention=P. Lead calibration corrects this asymmetry and raises the lower-performing direction, equalizing the two directions (~0.77 each) and improving the overall average.

**Comparison with previous method:** The previous rule (all-epoch sigma-theta, no lead calibration) achieved a baseline_switched of 0.753 on the validation fold. The submitted method achieved switched accuracy of 0.786, a gain of +0.033 percentage points.

### Limitations and Counterevidence

**Key limitation:** Approximately 18–28% of 15-minute windows sampled from the mid-sleep region contain no N2 epochs, triggering the all-epoch fallback which is less discriminating. The N2 calibration mean is estimated from full-night training recordings and may not perfectly match the distribution of short, possibly non-N2-rich windows in the fallback case.

**Counterevidence:** The N2 lead offset (0.26 nats) is estimated from full nights and may be subject-specific. Applying a single global offset adds some noise for subjects whose lead differences deviate from the grand mean. Additionally, the improvement on the validation fold (+0.033) is modest and within the range expected from finite-sample fluctuation across the 20-draw schedule, so the true population gain may be smaller.
