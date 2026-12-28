# Appendix: Representation Geometry and Uncertainty

This appendix formalizes the Phase 1 shift decomposition, explains why switching leads disrupts linear classification differently across representations, and documents the sensitivity and uncertainty checks behind [Phase 1](01-phase1.md). All estimates below use only the 16 discovery subjects; the 6 reserved subjects are excluded.

## Shift vectors and standardization

For each discovery subject $i \in \lbrace 1, \dots, 16 \rbrace$, each night-by-lead recording yields a feature vector in standardized coordinates (zero mean, unit variance across the fitting subjects; zero coordinates were dropped for any representation). Two within-subject contrasts are defined:

- **Lead shift** $d_i$: the night-averaged difference between Pz-Oz and Fpz-Cz,
  $$d_i = \tfrac{1}{2}\bigl[(x_{i,\text{placebo},P} - x_{i,\text{placebo},F}) + (x_{i,\text{temazepam},P} - x_{i,\text{temazepam},F})\bigr].$$
- **Temazepam shift** $m_i$: the lead-averaged difference between temazepam and placebo,
  $$m_i = \tfrac{1}{2}\bigl[(x_{i,\text{temazepam},F} - x_{i,\text{placebo},F}) + (x_{i,\text{temazepam},P} - x_{i,\text{placebo},P})\bigr].$$

The cohort means across the 16 discovery subjects are $D = \frac{1}{16}\sum_i d_i$ and $M = \frac{1}{16}\sum_i m_i$. With one night per condition, $m_i$ includes ordinary night-to-night variation alongside the pharmacological effect.

Descriptive geometry fits standardization, $D$, and $M$ on all 16 discovery subjects. Held-out directional alignment and Phase 1 prediction refit standardization, $D$, and $M$ on the other 15 subjects for each omitted subject $i$.

## Signal magnitude and directional consistency

- **Permutation test on $\lVert M\rVert$**: Randomly reversing the sign of each subject's temazepam contrast independently (2,000 draws, seed 41) produced a mean vector at least as large as the observed $\lVert M\rVert$ in 0/2,000 draws for spectral and CBraMod, and 2/2,000 draws ($p = 0.001$) for LaBraM. The analogous test on $\lVert D\rVert$ yielded 0/2,000 for all three representations. All three representations therefore detect statistically reliable cohort-mean temazepam and lead shifts above the high-dimensional noise floor.
- **Out-of-fold directional alignment**: For each subject $i$, the cosine similarity between $m_i$ and the mean shift $M_{-i}$ estimated from the other 15 subjects (in that fold's standardized coordinates) measures directional consistency across subjects:

| Representation | Mean $\cos(m_i, M_{-i})$ | Mean $\cos(d_i, D_{-i})$ |
|---|---:|---:|
| Spectral | 0.81 | 0.93 |
| CBraMod | 0.63 | 0.85 |
| LaBraM | 0.52 | 0.98 |

All three representations showed high consistency in the lead-shift direction (0.85–0.98). Spectral features showed the strongest cross-subject agreement in the temazepam direction (0.81), followed by CBraMod (0.63) and LaBraM (0.52).

## Lead-shift projection and raw classification bias

Under the raw linear rule ($\text{score} = \Delta \cdot M$), an average temazepam difference contributes $M \cdot M = \lVert M\rVert^2$, whereas an average F → P lead switch contributes $D \cdot M$. Their ratio decomposes into relative shift magnitude and directional overlap:

$$\frac{D \cdot M}{M \cdot M} = \frac{\lVert D\rVert}{\lVert M\rVert}\cos(D, M).$$

| Quantity | Expression | LaBraM | CBraMod | Spectral |
|---|---|---:|---:|---:|
| Relative shift size | $\lVert D\rVert / \lVert M\rVert$ | 16.09× | 4.12× | 3.65× |
| Directional overlap | $\cos(D, M)$ | −0.076 | +0.072 | +0.507 |
| **Relative lead contribution (F → P)** | $(D \cdot M) / (M \cdot M)$ | **−1.23×** | **+0.30×** | **+1.85×** |

This decomposition explains the directional biases observed in raw Phase 1 classification:

- **Spectral**: The smallest relative lead shift ($3.65\times$), but strong alignment with the temazepam direction ($\cos = +0.507$), producing a $+1.85\times$ F → P contribution that overwhelms the signal on PF comparisons (2/16 correct raw).
- **LaBraM**: Small directional overlap ($\cos = -0.076$), but a $16.09\times$ larger lead shift produces a $-1.23\times$ F → P contribution pointing opposite to temazepam, causing errors primarily on FP comparisons (5/16 correct raw).
- **CBraMod**: Moderate relative shift ($4.12\times$) and small overlap ($\cos = +0.072$) yield a $+0.30\times$ contribution, explaining its higher raw switched accuracy (78.1%).

Reversing the switch direction (P → F) negates the lead contribution.

## Residual lead interference after correction

Subtracting the cohort mean lead shift $D$ removes the population bias, leaving each subject's deviation $d_i - D$. Projecting onto $M$ separates each subject's score into two explanatory components:

$$s_i = m_i \cdot M \quad (\text{temazepam signal}), \qquad r_i = (d_i - D) \cdot M \quad (\text{residual lead interference}).$$

Oriented as temazepam minus placebo, the two lead-corrected switched scores are $s_i + r_i$ (FP) and $s_i - r_i$ (PF). Whenever $|r_i| > |s_i|$, the residual flips the sign of one switched comparison while reinforcing the other, yielding 50% switched accuracy for that subject.

| Quantity | Expression | LaBraM | CBraMod | Spectral |
|---|---|---:|---:|---:|
| **Relative residual interference** | $\mathrm{mean}_i \lvert r_i\rvert / \mathrm{mean}_i \lvert s_i\rvert$ | **1.52×** | **0.51×** | **0.71×** |
| Subjects with $\lvert r_i\rvert > \lvert s_i\rvert$ (in-sample) | $\lvert\lbrace i : \lvert r_i\rvert > \lvert s_i\rvert\rbrace\rvert$ | 12/16 | 2/16 | 4/16 |

Two caveats apply when comparing this table to out-of-fold accuracy:

1. The relative lead contribution $(D \cdot M)/(M \cdot M)$ is a signed cohort average, whereas relative residual interference averages absolute values across subjects; the two ratios are not directly subtractable.
2. In-sample estimates of $D$ and $M$ on all 16 subjects understate out-of-fold interference: for CBraMod, 2/16 subjects had $|r_i| > |s_i|$ in-sample, whereas 4/16 missed a switched comparison under leave-one-subject-out evaluation.

## Sensitivity and between-night variation

To test whether the geometric ranking depended on standardization or individual subjects, the shifts were recomputed leaving each subject out in turn and without coordinate standardization. The table also reports the average residual lead-shift length relative to the temazepam shift, $\mathrm{mean}_i \lVert d_i - D\rVert / \lVert M\rVert$, and compares the across-subject spread of the between-night change in lead difference $h_i$ to that of $d_i$, where $\mathrm{spread}(v) = \sqrt{\sum_k \mathrm{Var}_i(v_{i,k})}$.

| Diagnostic | LaBraM | CBraMod | Spectral |
|---|---:|---:|---:|
| $\lVert D\rVert / \lVert M\rVert$, leave-one-subject-out range | 14.82–18.66 | 3.91–4.32 | 3.45–4.21 |
| $\cos(D, M)$, leave-one-subject-out range | −0.097 to −0.062 | −0.007 to +0.111 | +0.381 to +0.561 |
| $\lVert D\rVert / \lVert M\rVert$, unstandardized | 33.61 | 6.28 | 3.90 |
| $\cos(D, M)$, unstandardized | −0.30 | +0.26 | +0.47 |
| Mean residual norm, $\mathrm{mean}_i \lVert d_i - D\rVert / \lVert M\rVert$ | 3.06 | 2.24 | 1.35 |
| Spread ratio, $\mathrm{spread}(h) / \mathrm{spread}(d)$ | 0.53 | 0.94 | 0.90 |

The ordering by shift-size ratio persisted across all omissions and under both scalings. For CBraMod (0.94) and spectral features (0.90), the lead difference varied nearly as much between nights as across subjects; with one night per condition, a temazepam-by-lead interaction cannot be separated from night-to-night noise.

## Uncertainty and statistical limits

All bootstrap intervals in this study resample the 16 discovery subjects with replacement (2,000 draws, seed 41), keeping all views, durations, or agent scores for a subject together, and report the 2.5th and 97.5th percentiles. Leave-one-subject-out omission ranges drop one subject's fixed scores at a time.

These intervals characterize sampling variability of fixed out-of-fold predictions on the 16 discovery subjects. They do not capture refitting variance on new cohorts, overlapping training folds across leave-one-subject-out splits, or selection optimism from inspecting the discovery cohort during method development.

Evidence file: [results/geometry/summary.csv](../results/geometry/summary.csv).
