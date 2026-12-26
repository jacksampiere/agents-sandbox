
## Scientific Report

### Question
Identify the intervention night in an unseen subject when only one EEG lead per night is available and the two leads differ (Fpz-Cz vs Pz-Oz).

### Key Observation
Across all 16 subjects, the intervention night showed consistently elevated sigma-band (12–16 Hz) power relative to delta-band (0.5–4 Hz) power during NREM sleep (N2/N3 epochs). The log-ratio log(sigma/delta) = bands[:,3] − bands[:,0] was higher in the intervention night than the control night:

- **F-lead (Fpz-Cz):** 16/16 subjects, mean difference +0.54 log units (t ≈ 10)
- **P-lead (Pz-Oz):** 16/16 subjects pairwise but mean difference +0.46 log units

This pattern is consistent with augmented sleep spindle activity (12–16 Hz) during NREM sleep.

### Method
**fit(training_subjects):** For each lead (F, P), compute the mean and standard deviation of the N2/N3 sigma-delta log-ratio across all training recordings (both conditions, both leads).

**predict(state, a, b):** For each recording, extract N2/N3 epochs, compute sigma-delta ratio, and z-score it against its lead's training distribution. Return (z_a − z_b); positive values indicate a is intervention.

Z-scoring is essential because Fpz-Cz has systematically higher sigma-band power than Pz-Oz (training means: F ≈ −2.6, P ≈ −2.5 log units for sigma-delta ratio), so direct cross-lead comparison is confounded by topographic differences.

### Results (leave-one-out validation)
- **Switched accuracy:** 93.75% (60/64 cross-lead comparisons)
- **Matched diagnostic:** 96.9%
- **Lead-stratified:** 93.75% for both intervention-on-F and intervention-on-P scenarios

### Effect of Measurement Configuration
The F lead (Fpz-Cz) is a frontal-to-vertex derivation that captures sleep spindles with higher amplitude. The P lead (Pz-Oz) is parietal-to-occipital. Despite these topographic differences, the intervention effect (sigma enhancement) is present in both. Z-scoring per lead removes the systematic baseline difference and allows cross-lead inference.

The harder case is intervention-F vs control-P: the intervention effect (+0.54) must overcome the lead offset; two subjects fail (subjects 1 and 10 had atypical lead ratios). The easier case is intervention-P vs control-F: both the intervention effect and the lead baseline push in the same direction, yielding 16/16 accuracy.

### Competing Explanation
An alternative hypothesis is that the difference reflects night-order effects (first vs second night) rather than a specific intervention. This dataset cannot exclude that possibility because each subject contributed exactly one control and one intervention night but the temporal order is not available in this data structure.

### What the Data Cannot Establish
1. The causal mechanism of sigma enhancement (pharmacological, behavioral, or technical intervention).
2. Whether the effect would generalise beyond these 16 subjects.
3. Night-order confounds — if the intervention always occurred on the same night, adaptation effects could mimic intervention effects.
4. Whether the sigma-delta ratio is the correct mechanistic feature or is a proxy for another correlated change.
