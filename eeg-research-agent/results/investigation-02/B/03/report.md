## Scientific Report

### Method

The prediction rule scores each 15-minute recording by computing the mean log-power difference between the sleep spindle band (12–16 Hz, σ) and the theta band (4–8 Hz, θ) using the pre-computed band features. To reduce within-window variance, only epochs whose per-window sigma power is at or above the within-window median are retained ("spindle-rich" selection); if fewer than 3 such epochs remain, all epochs are used. The recording with the higher score is predicted as the intervention night.

Formally, let **B** = bands array (n_epochs × 5); define the score as  
`score = mean(B[top_mask, 3]) − mean(B[top_mask, 1])`  
where `top_mask = sigma ≥ median(sigma)` over the window. The returned decision value is `score(a) − score(b)`.

No subject-specific or lead-specific calibration is applied in the final rule. The `fit()` function computes the mean lead offset (F − P ≈ 0.14 units) from training subjects for reference, but it is not used in prediction because cross-validation showed it did not reliably improve switched-lead accuracy.

### Evidence and Comparison

**Full-night evaluation (all 16 subjects, both leads):** The sigma−theta score separates intervention from control at 100% accuracy, confirming a large and consistent intervention effect (mean Δ ≈ 0.50 sigma-theta units, vs. a lead F−P offset of ≈ 0.14).

**15-minute window simulations (N = 5 000 draws, switched leads):**

| Method | Switched accuracy |
|---|---|
| Baseline (mean sigma−theta, all epochs) | 0.739 |
| N2+N3 stage filter with fallback | 0.740 |
| NREM-weighted aggregation | 0.743 |
| Spindle-rich (top 50% sigma per window) | 0.751 |

**Validation on discovery folds:** switched = 0.775, matched = 0.791, gain over baseline_switched = +0.022.

The spindle-rich filter outperforms the unfiltered baseline in both simulation and fold-level validation. The gain is modest (+2 pp) but consistent.

### Mechanism

Focusing on the top-sigma epochs within each window amplifies the spindle signal: in intervention nights, more epochs are spindle-rich and those epochs have substantially elevated sigma relative to theta (e.g., σ−θ ≈ +0.63 vs. −0.34 for subject 0). Restricting to these epochs reduces contamination from low-spindle sleep stages (REM, N1) where the sigma band carries less intervention-specific signal.

### Strongest Limitation / Counter-Evidence

The main limitation is irreducible noise: a 15-minute window contains only ~25–28 retained epochs, and within-window sigma variance (~0.65–0.77 log units) is comparable to the intervention effect (~0.50). This limits single-window accuracy to roughly 75–78% regardless of the aggregation strategy. No approach tested (stage filtering, lead calibration, embedding-based classifiers) substantially exceeded the spindle-rich filter. The switched-lead scenario is slightly harder than same-lead (0.775 vs. 0.791 on validation), because the persistent F-lead advantage (~0.14 units) adds noise when leads differ between nights—though this is small relative to the intervention effect. Embedding-based classifiers (LOSO cross-validation) achieved only 57.8% accuracy on switched windows, far below the band-score baseline, suggesting the pretrained embeddings do not capture the intervention-relevant signal better than the sigma−theta ratio.
