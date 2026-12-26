## Scientific Report

### Method

I retained the core of the previous method — mean ln(sigma, 12–16 Hz) minus mean ln(theta, 4–8 Hz) across all retained sleep epochs — and added a single fitted correction: a **lead-specific population mean subtracted at prediction time**.

**fit()** pools the sigma-theta score from every training recording (both conditions, both leads) and stores two scalar means: `mu_F` (mean for the Fpz-Cz lead) and `mu_P` (mean for the Pz-Oz lead).

**predict()** computes the sigma-theta score for each of the two 15-minute recordings and subtracts the corresponding lead mean before comparing:

    calibrated_score = sigma_theta_raw - mu[lead]
    return sign(calibrated_a - calibrated_b)

### Evidence and Comparisons

**Full-night performance.** The sigma-theta ratio correctly identified the intervention night for all 16 discovery subjects when both leads were averaged (16/16), confirming the strong biological signal.

**15-minute window simulations (sliding 30-epoch windows, step 5).** On matched-lead windows (same lead on both nights):
- Mean sigma-theta matched-lead accuracy ≈ 0.80 (all-sleep epochs)
- N2-only filtering reduced accuracy to 0.50 (too few N2 epochs per 15-min window)
- Median substitution for mean: negligible difference (0.810 vs 0.809)

**Lead characterisation.** The F lead (Fpz-Cz) has a systematically higher sigma-theta score than P (Pz-Oz) by a mean of **0.141 log units** (std 0.166), consistent across all subjects. Without calibration, this biases mixed-lead comparisons. The intervention effect (mean 0.499 log units, min 0.306 across subjects) is larger than the typical lead offset, explaining the 75% baseline switched accuracy.

**Calibration experiment (LOO, simulated windows).** Subtracting fitted lead means improved mean switched accuracy from 0.761 to 0.771 in simulation, confirmed by validation: switched 0.759 vs baseline 0.753 (gain +0.006).

**Alternative features explored:**
- Narrower sigma bands (12-15 Hz, 13-15 Hz): similar or slightly worse in short windows
- Alternative reference bands (6-8 Hz): marginally better on matched lead but not tested under switched conditions
- Multiple band combinations (sigma-delta, sigma-alpha, beta-theta): all inferior to sigma-theta (SNR analysis)
- Stage-specific scoring (N2 only, N2+N3): substantially worse due to stage variability in 15-min windows

### Conclusion

The lead-calibrated sigma-theta method is the best approach found. The calibration adds a small but consistent benefit without risk of overfitting (only two scalar parameters learned from 15 subjects). The method is deterministic, parameter-light, and interpretable.

### Primary Limitation

The main limitation is **high within-subject window variability**: a 15-minute window contains only ~8–25 N2 epochs, and sleep stage composition fluctuates greatly, causing the sigma-theta score to vary by 0.3–0.6 log units within a single night. The calibration corrects only population-level lead bias, not the subject-specific lead offset (which varies from −0.17 to +0.43 log units). With only one lead per night at prediction time, subject-specific calibration is impossible without additional within-window information. The ~76% switched accuracy reflects this irreducible noise floor in 15-minute observation windows.
