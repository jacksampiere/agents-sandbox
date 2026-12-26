
## Scientific Report

### Task
Identify the intervention night from paired overnight EEG recordings when only one lead (Fpz-Cz [F] or Pz-Oz [P]) is available per night and the two leads presented in a comparison always differ.

### Method
**Feature:** The beta-theta contrast — the difference in mean log-transformed integrated power between the beta band (12–16 Hz, bands index 3) and the theta band (4–8 Hz, bands index 1) across all epochs in a recording. A higher score indicates more beta-relative-to-theta power.

**Normalisation:** Training recordings from both conditions and all available leads are pooled per lead to estimate a lead-specific mean and standard deviation for the beta-theta score. Each test recording's score is z-scored by its own lead's statistics, then scores are compared: a positive difference (score_a − score_b) indicates a as the intervention night.

**Fit/Predict interface:** `fit` computes lead statistics from 15 training subjects; `predict` applies the z-scored contrast to two held-out recordings and returns the signed difference.

### How Measurement Configuration Affects the Method
F lead (Fpz-Cz) records consistently higher absolute power across all five bands than P lead (Pz-Oz) by approximately 0.6–1.1 ln µV²/Hz, reflecting the different neuroanatomical generators sampled by the two derivations. Because this additive lead bias affects both beta and theta nearly equally (F–P bias: theta ≈ 0.66, beta ≈ 0.80 ln units), the within-recording beta-minus-theta difference largely cancels the cross-lead confound. The intervention effect on the beta-theta contrast (≈+0.52 F, ≈+0.48 P) exceeds the residual lead asymmetry (beta-theta lead bias ≈ −0.12 F relative to P), so raw cross-lead comparisons also succeed. z-scoring by training lead statistics removes the residual bias analytically.

Single-band features fail cross-lead because the per-band lead bias (0.6–1.1 ln units) exceeds the per-band intervention effect (0.09–0.30 ln units), making F-control indistinguishable from P-intervention on any single band. Sleep-stage proportions show minimal intervention effects (≤0.03 fractional change) and are unsuitable as a primary discriminant.

### Evidence Challenging the Preferred Approach
- Subject 13 showed a cross-lead margin of only 0.011 ln units (P-intervention vs F-control, raw beta-theta), indicating the method can approach chance for individual subjects with high baseline similarity.
- The beta-theta contrast of beta-theta score is not purely lead-invariant: a residual lead asymmetry of ~0.12 ln units exists (F scores −1.26 vs P scores −1.38 in control; F scores −0.74 vs P scores −0.90 in intervention). Lead-normalisation corrects this but depends on the representativeness of training subjects.
- Embedding features (z1, z2, 200-dimensional pretrained vectors) showed near-zero group separation in PCA, suggesting they do not add diagnostic value here.
- Stage proportion differences are consistent in direction (intervention: more N2, less N1) but very small in magnitude and unlikely to generalise.

### What the Observations Cannot Establish
- **Mechanism:** The beta-theta shift (higher beta, lower theta on intervention nights) is consistent with arousal-promoting interventions (e.g., stimulants, light, noise) or sleep-disrupting manipulations, but the data alone cannot determine the nature or direction of the intervention.
- **Generalisability:** With 16 subjects and no independent held-out cohort, the apparent perfect LOO accuracy may reflect idiosyncratic properties of this cohort (e.g., unusually large and consistent intervention effects).
- **Causal direction:** The design is paired but we cannot rule out order effects (first night / second night) rather than a true intervention effect as the source of the beta-theta difference.
- **Lead independence:** Although the method was designed to be lead-agnostic, it is validated only on cross-lead comparisons between these two specific derivations (F and P). Performance with other lead pairs is unknown.
- **Clinical significance:** The magnitude of the band-power shift and its relationship to physiologically meaningful sleep changes cannot be inferred from classification accuracy alone.

### Validation Result
Switched accuracy: 1.00 | Matched: 1.00 | Intervention on F: 1.00 | Intervention on P: 1.00
