## Scientific Report

### Method

The prediction rule scores each 15-minute observation by computing a stage-weighted sigma–theta contrast (log-power difference between the 12–16 Hz and 4–8 Hz bands), then subtracting a fitted lead-specific mean, and returning the difference in corrected scores as the prediction.

**Core score per epoch:** `bands[3] – bands[1]` (natural-log sigma minus natural-log theta).

**Stage weighting:** Epochs in N2 or N3 receive weight 8.0; N1 and REM receive weight 1.0 (normalized to sum to 1). This emphasises sleep spindle-rich NREM epochs, where the sigma-band effect is largest (effect sizes: N2≈0.54, N3≈0.57 vs N1≈0.29, REM≈0.38 across leads).

**Lead correction:** From training subjects, the mean full-night sigma–theta score is computed separately for the Fpz-Cz (F) and Pz-Oz (P) leads. F scores average ~0.141 higher than P scores due to topographic differences in spindle amplitude. Each window score has its lead-specific mean subtracted before comparison. This matters in the switched-lead condition, where one night is measured on F and the other on P.

**Prediction:** `sign(score_a_corrected – score_b_corrected)`.

### Evidence

**Full-night baseline (sigma-theta, all subjects):** 100% accuracy on both leads — the sigma-theta contrast robustly identifies the intervention night across all 16 subjects.

**15-minute simulations (300 draws per subject):**
- Baseline sigma-theta, unweighted, no lead correction: switched accuracy ≈ 0.739
- Lead mean correction only: ≈ 0.747 (+0.008)
- N2/N3 weighting (weight=8) only: ≈ 0.751 (+0.012)
- Both combined: ≈ 0.751 (+0.012)

**Validation (20 draws/subject, LOO cross-validation):**
- Switched accuracy: **0.780** vs baseline_switched 0.753 → gain +0.027
- Matched accuracy: 0.800

Alternatives explored and rejected:
- Fitted band weights (LOO): 0.659 — overfits on 15 subjects, hurts cross-lead generalization
- Embedding-based (z2 top dims, LOO): 0.377 — embeddings are lead-specific, fail in switched condition
- Median vs mean aggregation: negligible difference
- Beta, alpha, or other single-band features: all weaker than sigma-theta

### Strongest Limitation

The 13% rate of windows with zero N2+N3 epochs degrades the stage-weighting benefit; in those cases the method falls back to uniformly weighted scoring across N1 and REM epochs where the effect is weaker. The lead correction relies on the training distribution being representative of the test subject's lead offset, which may not hold for outlier subjects or unusual recording setups.
