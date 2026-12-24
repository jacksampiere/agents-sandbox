[Start](../README.md) → [00 Research plan](00_RESEARCH_PLAN.md) → **01 Feasibility** → [Findings](FINDINGS.md)

# What happens when the EEG lead changes?

Phase 1 asks whether the agent will have a tractable problem with meaningful choices left to make. We used known labels to measure how the recordings change. In **Phase 1C**, we plan to hide the labels and test whether a simple classifier can identify the treatment night. The research agent comes later.

## Follow one subject

Each of the 22 Sleep Telemetry subjects has two nights of data. Each night contains two simultaneously recorded leads. A lead here means the voltage difference between a pair of electrodes.

| | F · Fpz-Cz | P · Pz-Oz |
|---|---|---|
| Placebo night | Placebo F | Placebo P |
| Temazepam night | Treatment F | Treatment P |

Moving **across a row** changes the lead while holding the night fixed. Moving **down a column** changes the night and treatment while holding the lead fixed. Comparing **diagonal cells** changes both. The diagonals are the prediction problem.

One subject therefore gives us **four ways to compare the same two nights**. We can keep F both nights, keep P both nights, or switch leads in either direction. These comparisons share recordings, so we count the subject once when summarizing performance.

## What goes into each cell?

Each recording becomes a vector of numbers. We repeat the same study with three ways of producing that vector.

| Representation | Dimensions | What the method sees |
|---|---:|---|
| Spectral | 5 | Log power in five fixed frequency bands |
| LaBraM | 200 | Frozen encoder features with an explicit electrode position input |
| CBraMod | 200 | Frozen encoder features without an explicit electrode name |

The two models differ in many ways. Comparing them cannot isolate the effect of electrode names, and either can learn signal patterns associated with a lead. BENDR was excluded because its checkpoint cannot process Fpz-Cz alone.

We process the 100 Hz recordings in aligned 30-second epochs using the sibling loader’s 0.3 Hz high-pass filter. We keep scored sleep (N1, N2, N3 and REM), drop nonfinite epochs across all leads and representations together, and average each feature over the same retained windows. Each encoder processes one lead at a time. We check that corrupting the other lead leaves the output unchanged and that the two leads give distinct vectors.

The conventional comparator uses Welch power with four-second Hann windows, 50% overlap and constant detrending. We integrate bins within each band (lower edge included, upper excluded) by the trapezoid rule, floor at 10⁻¹² µV² and take natural logs before averaging. The fixed bands are 0.5–4, 4–8, 8–12, 12–16 and 16–25 Hz.

**Shared information matters.** Stage annotations draw on both leads and other signals. The experiment masks feature inputs while retaining shared scoring annotations. Sleep composition may itself vary with treatment. Restricting analysis to N2 would answer a different question and is deferred.

## Who contributes to the analysis?

Treatment labels come from the ST spreadsheet, keyed by subject and night. Temazepam occurred first for 10 of 22 subjects. We never infer the label from night order.

Before extracting features we ordered subject IDs by SHA-256 of the UTF-8 string `EEG-v1|telemetry|<subject>`. The first six are reserved for a descriptive final pilot. The other 16 form the discovery cohort. Keep this assignment fixed after any exclusion. The split digest begins `9fddb911`.

The build checks structural coverage across all 44 nights. Discovery analyses select only the 16 subjects before fitting. The sibling dashboard (`eeg-embedding-explorer`) had previously been used with eight cohort members, so the reservation applies to this project’s analyses. Six subjects provide limited precision for eventual evaluation.

## Measuring the two changes

For each subject, average the two horizontal differences (P minus F) to get their **lead shift** $d_i$. Average the two vertical differences (treatment minus placebo) to get their **treatment shift** $m_i$. The averages across subjects are $D$ and $M$.

We standardize each coordinate using the relevant fitting subjects and drop constant coordinates. For descriptive geometry we use all 16. For held-out diagnostics and prediction we fit everything on the other 15. We summarize scalar measurements across folds, since each fold has its own coordinate system.

- **Size.** Compare the lengths of $D$ and $M$. To see how large a mean treatment shift could arise under label exchange, randomly reverse each subject’s treatment contrast independently, 2,000 times with seed 41.
- **Direction.** Cosine measures alignment. A value near 1 means similar directions, 0 means perpendicular and −1 means opposite. A zero-length vector has no direction. We compared $D$ with $M$. We also asked whether each subject’s treatment shift pointed the same way as the average for the other 15 discovery subjects. For example, we set aside subject A, estimated the scaling and $M$ from the other 15, then measured the cosine between A’s shift and that $M$. We repeated this for all 16. The six reserved subjects never enter these folds.
- **Variation.** The lead difference may change between nights. Call the treatment-night lead difference minus the placebo-night lead difference $h_i$. Compare its spread across subjects with that of $d_i$, using the square root of summed coordinate variances. This combines any interaction with night-to-night noise.

## Planned prediction experiment (1C)

**Can we use the average treatment shift to pick the treatment night for a new subject?** We have implemented the scoring rules and tested them on synthetic data. We have yet to score real night pairs.

### What gets fitted?

For each representation, set aside one discovery subject and use the other 15 subjects’ labeled recordings to estimate the coordinate means and scales, the average treatment shift $M$ and the average lead shift $D$. That is the entire fit. The encoders stay frozen.

This gives us a simple linear classifier. Its weights are the entries of $M$, calculated directly by averaging differences. There is no separate regression or agent training step.

### How does the classifier choose?

Suppose the classifier receives a standardized vector $x$ for each night, together with its lead name. It scores each night and picks the higher score. We plan to compare two versions.

| Rule | Score for an F recording | Score for a P recording |
|---|---|---|
| Raw | $M \cdot x$ | $M \cdot x$ |
| Corrected | $M \cdot x$ | $M \cdot (x-D)$ |

The dot means **dot product**. Multiply corresponding coordinates and sum them to get one number. A higher score means the recording lies farther along the average treatment direction.

The correction subtracts the typical P-minus-F difference from P recordings to put them on approximately the same footing as F. If P usually adds 3 score units, the correction subtracts 3 from a P score. When both nights use P, both scores fall by 3 and the choice stays the same. When only one night uses P, the choice can change.

### How the two switched comparisons work

The correction uses an average. An individual subject’s lead difference might be larger or smaller. That leftover difference helps one switched comparison and hurts the other.

For example, suppose the treatment night scores 2 units higher on average across leads. Suppose P still adds 3 units for this subject after correction. If the treatment night uses P, it wins by 5. If the placebo night uses P, the treatment night loses by 1. The classifier gets one of the two comparisons right.

<details>
<summary>How this connects to the geometry we already measured</summary>

Using both leads and known labels, we can break the score difference into two numbers.

- $s_i = M \cdot m_i$ measures the subject’s treatment-minus-placebo score difference averaged over leads. A positive value favors the treatment night. A negative value favors placebo.
- $r_i = M \cdot (d_i-D)$ measures how much of the subject’s P-minus-F score difference remains after subtracting the average lead shift.

The treatment-minus-placebo score difference is $s_i+r_i$ when treatment uses P and $s_i-r_i$ when treatment uses F. These are explanatory quantities. The classifier itself only receives one lead per night.

For the descriptive geometry in [Findings](FINDINGS.md), we estimated $M$ and $D$ on all 16 discovery subjects. We divided the mean absolute value of $r_i$ by the mean absolute value of $s_i$. This interference ratio discards signs and individual variation, so it cannot tell us how many predictions will be correct. Phase 1C estimates the directions separately for each training fold.

</details>

### How we will evaluate predictions

Repeat for all 16 discovery subjects. Present each pair separately in independently shuffled order using recorded seeds. Keep labels, chronology, filenames and other views outside the scorer. Use the same pairs for both rules. Award half credit for a tie within 10⁻¹² or an absent treatment direction.

**Primary score** is mean switched-lead accuracy, averaging the two diagonals within subject first. Chance is 0.5. Report both switch directions, matched-lead accuracy, the matched-minus-switched gap and corrected-minus-raw switched gain. Compare the same subjects across methods and report exclusions.

Show subject scores and paired plots. Resample whole subjects with all their scores together (2,000 draws, seed 41). Report the 2.5th and 97.5th percentiles and check sensitivity to dropping each subject’s score. These describe variability of fixed out-of-fold scores. Training sets overlap and the discovery results informed our expectations.

Stop after interpreting the fixed baselines. If spectra win, ask what evidence would justify adding representations. If every method struggles, investigate whether the target is measurable before expanding the toolkit. A repeat-night reconstruction task on the separate Sleep Cassette cohort remains a possible fallback requiring a new decision.

**Next** · [What the recordings showed](FINDINGS.md)
