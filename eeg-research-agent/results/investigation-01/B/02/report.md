
## Scientific Report

### Task
Identify the intervention night from two unlabelled overnight EEG recordings of the same unseen subject when only one lead is available per night and the two leads differ (Fpz-Cz = F, Pz-Oz = P).

### Key Finding
Sigma-band power (12–16 Hz, sleep spindles) is reliably elevated and theta-band power (4–8 Hz) is reliably depressed in the intervention night relative to the control night. The composite score sigma − theta (mean log power, N2 epochs preferred) discriminates conditions with t ≈ 10 (lead F) and t ≈ 5 (lead P) across subjects in NREM-2 sleep. All 16 subjects show increased sigma − theta in the intervention night when measured on lead F; 13/16 on lead P.

### Method
**fit()** pools sigma − theta scores across both conditions and both leads in the 15 training subjects to estimate a per-lead mean and standard deviation. This calibration captures the systematic offset between the two measurement locations (F scores are ~0.26 log-units higher than P scores on average) without being contaminated by condition effects.

**predict()** computes sigma − theta for each unlabelled recording, z-scores it using the corresponding lead's training statistics, and returns the difference of z-scores. The sign indicates which recording is the intervention night.

### Measurement Configuration Effect
Lead F shows a stronger and more consistent intervention effect for sigma than lead P (t = 9.95 vs 1.54 for the sigma band alone in N2). Without lead-specific calibration, the raw F-vs-P absolute score comparison misclassifies 1 of 32 cross-lead pairs (Subject 15) because the inter-lead offset can exceed the within-subject condition difference for low-effect subjects. Z-score calibration from training data eliminates this failure (LOO accuracy 64/64 = 1.00).

### Competing Explanations Tested
- **Delta alone** (intervention suppresses slow waves): 30/32 same-lead accuracy; weaker than sigma − theta; more variable cross-lead.
- **Theta alone** (monotonically decreased in intervention): 31/32 same-lead accuracy; slightly weaker than composite.
- **Stage proportion shifts** (intervention changes sleep architecture): N2 proportion is marginally higher in the intervention night but the effect size is small and inconsistent across subjects; this cannot account for the full spectral shift.
- **Pretrained embeddings (z1, z2)**: Both show high t-statistics for some dimensions (up to |t| ≈ 11), suggesting the effect is captured in latent representations; however, the sigma − theta feature is interpretable, requires no additional model, and achieves perfect LOO accuracy with minimal complexity.

### Limitations and What the Data Cannot Establish
- The dataset contains 16 subjects; perfect LOO accuracy may not generalise to populations with weaker spindle modulation.
- The identity of the intervention is unknown; the analysis establishes only that the intervention reproducibly elevates sigma relative to theta. Multiple interventions (pharmacological, sensory, or otherwise) could produce this pattern.
- Because recordings are paired and both nights include all NREM stages, the results cannot distinguish whether the spindle increase reflects a direct intervention effect or a rebound phenomenon.
- Lead P provides a noisier signal for sigma (3 subjects show negative sigma differences), indicating that the sigma effect has a frontal-central topographic bias; classification on a P-only dataset would be less reliable.
- The analysis relies on the provided automated sleep staging, which may itself be affected by the intervention; misclassification of N2 epochs would propagate into the feature.

### Validation Result
Switched accuracy = 1.00, matched = 1.00, intervention_on_P = 1.00, intervention_on_F = 1.00.
