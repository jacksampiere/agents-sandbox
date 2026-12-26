
## Scientific Report

### Method
The classifier uses the N2-epoch spindle-to-slow-wave index: the mean log-power in the sigma band (12–16 Hz) minus mean log-power in delta (0.5–4 Hz) minus theta (4–8 Hz), averaged across all N2-staged 30-second epochs within each recording. This scalar (hereafter σ–δ–θ) is computed from the pre-integrated log-band-power array (`bands`, indices 3, 0, 1 respectively). To classify two recordings from different electrode derivations, each score is z-standardised using the lead-specific mean and standard deviation estimated from all training recordings (both conditions, both nights). The recording with the higher z-score is returned as the intervention night.

### Key Findings
Across all 16 subjects the intervention night showed higher σ–δ–θ than the control night for both Fpz-Cz (F) and Pz-Oz (P) leads (16/16 within-lead, all 16 LOO folds). The group mean difference was +0.22 (F) and +0.13 (P) in log-power units for N2 sigma, with concurrent reductions in delta (−0.32 F, −0.33 P) and theta (−0.35 F, −0.37 P).

### Lead Effects
Absolute scores differ systematically by lead: F-lead mean σ–δ–θ ≈ −6.81, P-lead mean ≈ −6.01. Without z-normalisation, cross-lead comparisons failed in 16/64 LOO trials (cases where F-intervention and P-control scores overlapped). After lead-specific z-normalisation all 64 cross-lead and 32 same-lead LOO comparisons were correct (validation: switched=1.0, matched=1.0, both lead configurations=1.0).

### Competing Explanations
Alternative spectral features were considered: (1) delta power alone discriminated in 15/16 subjects (failed for S07 who had very few N3 epochs); (2) the composite σ–δ–θ index using both N2 and N3 epochs failed in 2/64 LOO cross-lead trials (S07); (3) N2-only scoring resolved the S07 edge case, apparently because S07's sparse N3 (10 epochs ctrl, 26 intv) introduced sampling variance. Stage-proportion differences (N1 proportion decreased, N2 increased) were consistent but weaker than spectral features and were not used.

### Evidence Challenging the Preferred Approach
Subject S08 (P lead) showed an anomalous sigma increase in N2 (−1.318 log-power units different from other subjects), suggesting possible electrode artefact or lead-specific noise. The sigma-only feature on the P lead for S08 was an extreme outlier; the composite σ–δ–θ index absorbed this by simultaneously reflecting the delta reduction. Subject S07's nearly identical cross-lead scores (Fc=−5.453 vs Pi=−4.522 raw, nearly overlapping after z-scoring depending on training fold) indicate the method's margin can be very small.

### What the Data Cannot Establish
1. **Intervention identity**: the data confirm a consistent spectral fingerprint but cannot reveal the nature of the intervention (pharmacological, neurostimulation, behavioural, etc.).
2. **Causality**: the σ–δ–θ shift may be an epiphenomenon correlated with the intervention rather than caused by it.
3. **Generalisation beyond this sample**: with 16 subjects the LOO accuracy estimate has wide confidence intervals; the method's robustness to population heterogeneity, different recording systems, or different staging algorithms is unknown.
4. **Stage-label independence**: sleep staging used both leads simultaneously, so apparent spectral differences between conditions could partly reflect staging differences rather than pure power changes within a fixed physiological state.
5. **Within-subject order effects**: without knowing which condition came first, first-night effects or carry-over cannot be separated from the intervention effect.
