[Start](../README.md) → [00 Research plan](00_RESEARCH_PLAN.md) → [01 Feasibility](01_FEASIBILITY.md) → **Findings**

# What have we learned?

**The lead change was larger than the medication difference in every representation. For the proposed classifier, only the part pointing along the treatment direction would affect the score.**

This is the first part of the feasibility study. We have measured differences between recordings. We have yet to test how often the method identifies the correct night.

## Can we make a fair comparison?

Yes, with one qualification. We verified all 44 recordings and their 44 hypnograms, then extracted each lead separately. All nine checks on a discovery recording passed. Changing the other lead left the features unchanged, and the two leads produced distinct vectors.

All 22 subjects had both nights. We pooled 38,268 sleep epochs, with 489–1,020 per night and no further losses to nonfinite values. This gave 264 vectors across two leads and three representations. All methods used the same windows, selected with shared sleep annotations. The comparison therefore assumes those annotations are available.

## Is there a consistent medication difference?

Across the **16 discovery subjects**, all three representations showed a larger average treatment shift than we usually saw when randomly swapping treatment and placebo labels within subjects. The observed shift was matched or exceeded in 2 of 2,000 random label assignments for LaBraM and none for the other two.

Spectral features showed the strongest agreement in direction. For each subject we compared their treatment shift with the average learned from the other 15. The mean cosine was **0.81 for spectra**, 0.63 for CBraMod and 0.52 for LaBraM. These are alignments, not percentages of correct predictions.

## Does the lead change overwhelm that difference?

A method that subtracts the average lead difference still faces an individual mismatch. We measured the part of that mismatch along the treatment direction, where it could change the method’s answer.

| Discovery measurement | LaBraM | CBraMod | Spectral |
|---|---:|---:|---:|
| Size of lead shift relative to treatment shift | 16.09× | 4.12× | 3.65× |
| Alignment of average shifts (cosine) | −0.08 | 0.07 | 0.51 |
| Residual interference relative to treatment signal | **1.52×** | **0.51×** | **0.71×** |
| Subjects with interference larger than signal | 12/16 | 2/16 | 4/16 |

**CBraMod illustrates why size alone can mislead.** Its average lead shift was four times the treatment shift. Yet after subtracting the average lead difference, the interference along the treatment direction was about half the signal. For LaBraM it was about one and a half times the signal.

This gives us a reason to expect differences in prediction across representations. We estimated the directions and measured the ratios on the same 16 subjects. A ratio above one can result from a few large mismatches. A ratio below one can conceal treatment shifts in the wrong direction. [The two switched comparisons](01_FEASIBILITY.md#how-the-two-switched-comparisons-work) explain why neither value decides accuracy.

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

Our discovery-informed prediction for Phase 1C is that all three methods will perform well above chance with matching leads. After the fixed correction, we expect switched accuracy near chance for LaBraM and above chance for CBraMod and spectra. We will compare raw and corrected performance to find out how much the correction itself helps.

The same discovery subjects informed this expectation. The comparison is exploratory. We have no evidence yet that explicit electrode information explains the model differences, or that representation choice matters more than correction.

**Implication for the agent study.** If conventional features transfer best, can an agent recognize that from evidence and justify when to stop using learned features? If different representations fail on different subjects, can it identify complementary information? The baseline evaluation will help us choose which question is worth pursuing before we design any tools.

[Reproduce these measurements](REPRODUCIBILITY.md) · [Return to the research plan](00_RESEARCH_PLAN.md)
