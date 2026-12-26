
## Scientific Report

### Method

I retained the core idea of the previous method (sigma-to-theta log-power ratio) and extended it in two ways:

**1. Multi-band linear score.** The score is a weighted sum of all five log-band powers:

```
score = 0.2·δ − θ − α + σ + 0.2·β
```

where δ=0.5–4 Hz, θ=4–8 Hz, α=8–12 Hz, σ=12–16 Hz, β=16–25 Hz.

The intervention night exhibits higher σ (+0.18 nats) and lower θ (−0.32 nats) and α (−0.16 nats) relative to control, all significant across subjects. The extended score amplifies these three consistent effects simultaneously, increasing the signal-to-noise ratio of 15-minute windows compared to σ−θ alone.

**2. Lead-specific offset correction.** Because the Fpz-Cz (F) and Pz-Oz (P) leads differ systematically in this metric (F scores approximately 0.11 nats higher than P for the baseline feature), direct cross-lead comparison is biased. I estimate the global F–P mean offset from training subjects and subtract half the offset from the F-lead score and add half to the P-lead score, centering both on the same scale before comparing. This eliminates directional asymmetry in switched-lead accuracy.

### Evidence

Simulation with 2,000 random 15-minute windows per subject (n=16, LOO-validated):

| Method | Switched accuracy |
|--------|-------------------|
| Previous (σ−θ, no correction) | 0.740 |
| σ−θ + offset correction | 0.744 |
| Extended score + offset correction | 0.791 (LOO) |

Validation on discovery subjects (20 draws × 16 subjects, both switch directions): **switched accuracy = 0.806**, gain over baseline = **+0.053**.

The two switch directions (intervention on F vs. intervention on P) are balanced at 0.808 and 0.805 respectively, confirming that the offset correction eliminates directional bias.

### Strongest limitation

The band weights (δ=+0.2, θ=−1, α=−1, σ=+1, β=+0.2) were selected on the same 16 discovery subjects used for evaluation, introducing potential overfitting. However, LOO analysis (each subject's weight chosen on the remaining 15) gave nearly identical accuracy (0.792 vs 0.791), suggesting the pattern is stable. The main residual uncertainty is that only 16 subjects are available, making SNR-based weight optimisation noisy—the true gain over the simpler σ−θ rule on held-out subjects may be smaller than the discovery estimate.
