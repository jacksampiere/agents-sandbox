[Start](../README.md) → [00 Research plan](00_RESEARCH_PLAN.md) → [01 Feasibility](01_FEASIBILITY.md) → **Findings**

# What have we learned?

**The average lead shift was larger than the average medication shift in all three representations.** How much it could distort a prediction depends on how far it points along the medication direction.

We measured these shifts using known labels. The prediction rules below explain why the measurements matter. We have yet to test how often either rule identifies the medication night for a new subject.

## Can we make a fair comparison?

Yes, with one qualification. We verified all 44 recordings and their 44 hypnograms, then extracted each lead separately. All nine checks on a discovery recording passed. Changing the other lead left the features unchanged, and the two leads produced distinct vectors.

All 22 subjects had both nights. We pooled 38,268 sleep epochs, with 489–1,020 per night and no further losses to nonfinite values. This gave 264 vectors across two leads and three representations. All methods used the same windows, selected with shared sleep annotations. The comparison therefore assumes those annotations are available.

## What are $D$ and $M$?

Each subject has two nights (placebo and temazepam) and two EEG leads recorded each night (Fpz-Cz, or F, and Pz-Oz, or P). We measure two kinds of change in the standardized feature space of each representation.

| Vector | How we calculate it |
|---|---|
| $d_i$ · subject $i$’s lead shift | Subtract F from P on each night, then average over the two nights. |
| $m_i$ · subject $i$’s medication shift | Subtract placebo from treatment on each lead, then average over the two leads. |
| $D$ · average lead shift | Average the $d_i$ vectors across the 16 discovery subjects. |
| $M$ · average medication shift | Average the $m_i$ vectors across the same 16 subjects. |

The six reserved subjects play no role in these estimates. With one night per condition, $m_i$ includes ordinary night-to-night variation.

## Is there a consistent medication difference?

**Size.** We randomly swapped treatment and placebo labels within subjects 2,000 times. The resulting average shift was at least as long as the observed $\lVert M\rVert$ in 2 draws for LaBraM and none for CBraMod or spectra.

**Direction.** For each subject, we estimated the average medication shift $M_{-i}$ from the other 15 subjects. We then measured how closely the omitted subject’s shift pointed in that direction, using the same scaling learned from those 15.

$$
\text{Mean alignment} = \operatorname{mean}_i \cos(m_i, M_{-i})
$$

Spectral features showed the strongest agreement (**0.81**), followed by CBraMod (0.63) and LaBraM (0.52). These values describe agreement in direction. Accuracy is a separate question.

## How much could a lead switch affect the raw prediction?

Suppose we see one lead from night A and one from night B. Let $\Delta = x_B - x_A$ be the observed change. The **raw rule** asks how far that change points along $M$.

$$
\text{Raw score} = \Delta \cdot M
$$

The dot denotes a dot product. A positive score favors B as the medication night, a negative score favors A and zero is a tie.

An average medication change contributes $M \cdot M$ to this score. An average F → P switch contributes $D \cdot M$. To compare the two, multiply the relative size of the lead shift by its directional overlap with the medication shift.

$$
\frac{D \cdot M}{M \cdot M}
= \frac{\lVert D\rVert}{\lVert M\rVert}\cos(D,M)
$$

| Measurement | Expression | LaBraM | CBraMod | Spectral |
|---|---|---:|---:|---:|
| Relative shift size | $\lVert D\rVert / \lVert M\rVert$ | 16.09× | 4.12× | 3.65× |
| Directional overlap | $\cos(D,M)$ | −0.076 | +0.072 | +0.507 |
| **Relative lead contribution (F → P)** | $\frac{D \cdot M}{M \cdot M}$ | **−1.23×** | **+0.30×** | **+1.85×** |

**LaBraM illustrates why both terms matter.** Only about 7.6% of its lead shift projects onto the medication direction, pointing backwards. But the shift is so large that this contribution could outweigh the average medication signal. CBraMod has similar overlap in magnitude and a much smaller lead shift. Spectra have the smallest relative shift but the greatest overlap.

Switching from P → F reverses the sign of the lead contribution. A switch that helps identify the treatment night in one assignment can hurt in the other.

## How much interference remains after correction?

The **corrected rule** subtracts the expected lead change before scoring. Set $l$ to +1 for F → P, −1 for P → F and 0 for matching leads.

$$
\text{Corrected score} = (\Delta - lD)\cdot M
$$

The correction removes the average shift $D$. Subject $i$ still has a mismatch of $d_i-D$. Only the part along $M$ affects the score.

$$
\underbrace{s_i = m_i \cdot M}_{\text{medication signal}}
\qquad
\underbrace{r_i = (d_i-D)\cdot M}_{\text{residual lead interference}}
$$

Using the known labels to put treatment minus placebo in the same order, the two switched comparisons give $s_i+r_i$ and $s_i-r_i$. If the residual is larger in magnitude than the signal, one comparison favors the treatment night and the other favors placebo.

| Measurement | Expression | LaBraM | CBraMod | Spectral |
|---|---|---:|---:|---:|
| **Relative residual interference** | $\frac{\operatorname{mean}_i \lvert r_i\rvert}{\operatorname{mean}_i \lvert s_i\rvert}$ | **1.52×** | **0.51×** | **0.71×** |
| Subjects with larger interference than signal | $\#\{i : \lvert r_i\rvert > \lvert s_i\rvert\}$ | 12/16 | 2/16 | 4/16 |

For CBraMod, the average residual magnitude was about half the average signal magnitude. For LaBraM it was about one and a half times as large.

**Did correction help?** We can’t tell by subtracting the two tables’ ratios. The first uses a signed cohort average, so opposite contributions can cancel. The second takes absolute values for each subject before averaging. Both tables use the same 16 subjects to estimate and describe the shifts. [Phase 1C](01_FEASIBILITY.md#planned-prediction-experiment-1c) will compare the two rules on subjects excluded from fitting.

<details>
<summary>How sensitive were the measurements?</summary>

| Diagnostic | LaBraM | CBraMod | Spectral |
|---|---:|---:|---:|
| Lead/treatment size ratio, leaving one subject out | 14.82–18.66 | 3.91–4.32 | 3.45–4.21 |
| Alignment of shifts, leaving one subject out | −0.097 to −0.062 | −0.007 to 0.111 | 0.382 to 0.561 |
| Size ratio without standardization | 33.61 | 6.28 | 3.90 |
| Alignment without standardization | −0.30 | 0.26 | 0.47 |
| Mean residual length relative to treatment shift | 3.06 | 2.24 | 1.35 |
| Spread of between-night change in lead difference relative to spread of lead shifts | 0.53 | 0.94 | 0.90 |

The ranking by size persisted under both scalings. The ranges describe sensitivity to individual omissions, not confidence intervals. They do not measure out-of-fold interference. The lead difference also varied between nights, particularly for CBraMod and spectra relative to their between-subject variation. With one night per condition we cannot separate a treatment interaction from ordinary night variation.

</details>

## What should we test next?

These are exploratory predictions informed by the same discovery subjects we’ll use in Phase 1C.

- **Matching leads.** We expect all three representations to perform well above chance. The correction cancels because both nights use the same lead.
- **Switched leads, raw rule.** We expect CBraMod to be less sensitive to which night uses P than LaBraM or spectra, given its smaller relative lead contribution.
- **Switched leads, corrected rule.** We expect LaBraM near chance and CBraMod and spectra above chance. The paired change in accuracy will tell us how much correction helps each representation.

The encoders differ in many ways. These observations cannot isolate the effect of explicit electrode information.

**Implication for the agent study.** If conventional features transfer best, can an agent recognize that from evidence and justify when to stop using learned features? If different representations fail on different subjects, can it identify complementary information? The baseline evaluation will help us choose which question is worth pursuing before we design any tools.

[Reproduce these measurements](REPRODUCIBILITY.md) · [Return to the research plan](00_RESEARCH_PLAN.md)
