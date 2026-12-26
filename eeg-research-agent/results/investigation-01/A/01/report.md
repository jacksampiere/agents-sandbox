
## Scientific Report

### Method
Each overnight EEG recording is summarised by a single scalar: the difference between mean log-band-power in the sigma band (12–16 Hz) and the theta band (4–8 Hz), averaged across all retained epochs. During `fit`, the per-lead (F = Fpz-Cz, P = Pz-Oz) mean and standard deviation of this contrast are estimated from the 15 labelled training recordings in both conditions and both leads. During `predict`, the contrast is computed for each unlabeled recording, z-scored against the training distribution for its own lead, and the difference (z_a − z_b) is returned as the signed decision value.

### Key Findings
**Effect size**: Across all 16 subjects, the intervention night showed consistently higher sigma-band and lower theta-band log-power than the control night. Cohen's d estimates were d = +2.49 for sigma (Fpz-Cz) and d = −2.22 for theta (Fpz-Cz); somewhat smaller but still large for Pz-Oz (d = +0.38 and −1.25). The sigma-theta contrast alone achieved 16/16 within-lead correct classifications for both leads.

**Cross-lead robustness**: Because the intervention effect is so large, the raw sigma-theta score of an intervention recording (regardless of lead) consistently exceeded that of a control recording (regardless of lead) in all 96 tested cross-lead comparisons (96/96, minimum margin = 0.011 log-units). Z-scoring per lead further increases the margin.

**Stage specificity**: The sigma elevation and theta/delta suppression were present in every sleep stage (N1, N2, N3, REM), ruling out the explanation that the effect is merely a stage-proportion artifact (stage proportion differences were small: N2 +3%, N1 −2%, others < 1%).

**Measurement configuration**: The Fpz-Cz lead showed larger effect sizes (d ≈ 2–2.5 vs. 0.4–1.3 for Pz-Oz), consistent with the frontal dominance of sleep spindles. Z-scoring per lead corrects for the absolute power difference between leads, making the score properly comparable in cross-lead comparisons. Validation confirmed 100% accuracy on all subsets and lead configurations.

### Competing Explanations Tested
- **Stage-proportion confound**: Ruled out; band differences persist within every individual stage.
- **Lead-specific artifact**: Ruled out; the sigma-theta elevation is present in both leads, though stronger frontally.
- **Delta-only criterion**: Insufficient; delta alone classifies only 15/16 (F) and 13/16 (P) subjects.
- **Sigma alone (no theta subtraction)**: Fails in cross-lead comparisons for subjects 13 and 15 (F-lead sigma exceeds P-lead intervention sigma due to lead baseline differences).

### Evidence Challenging the Preferred Approach
- S13 and S15 have cross-lead sigma-theta margins of only 0.011 and 0.035 log-units, suggesting the method could fail in subjects with weaker or absent sigma effects.
- The sigma-theta contrast is dimensionally a log-power unit difference; its absolute value depends on epoch count and spectral estimation parameters, neither of which are controlled across unseen datasets.
- Z-scoring relies on the training distribution adequately representing the test subject's lead-specific baseline; if the test subject is an outlier, calibration may degrade.

### What the Observations Cannot Establish
- The identity of the intervention (the pattern is consistent with any agent that increases sleep spindles and suppresses slow-wave/theta activity, e.g., non-benzodiazepine hypnotics, benzodiazepines, or certain neuromodulators).
- Causal direction: the EEG differences could reflect pre-existing trait differences that are correlated with the assignment, rather than a treatment effect, if randomisation was imperfect.
- Generalisability beyond the 16 subjects studied; in particular, the minimum margin of 0.011 suggests zero classification error may not hold for all possible subjects.
- Whether the sigma elevation reflects genuine spindle-band activity or wideband amplitude differences that happen to include the 12–16 Hz range.
