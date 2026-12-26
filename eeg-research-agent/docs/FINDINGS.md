[Start](../README.md) → [00 Research plan](00_RESEARCH_PLAN.md) → [01 Feasibility](01_FEASIBILITY.md) → **Findings**

# What have we learned?

**In Phase 1, five simple measurements of EEG power identified the medication night every time when both nights used the same lead.** When we switched leads, accuracy fell from 100% to 56%. A simple correction brought it back to 84%, just one correct prediction behind CBraMod, the best-performing pretrained EEG encoder in this study.

[Skip to Investigation 01 and the nine agent runs](#investigation-01)

## What do FF, PP, FP and PF mean?

Each subject spent one night on placebo and one on temazepam. Two EEG leads recorded both nights at the same time. **F** represents the Fpz-Cz channel, and **P** represents Pz-Oz.

We can show the classifier one lead from each night and ask which night involved medication. That gives us four ways to ask the same question about the same two nights.

| Code | Placebo night | Medication night | What changes? |
|---|---|---|---|
| FF | F | F | Both nights use F |
| PP | P | P | Both nights use P |
| FP | F | P | Only the medication night uses P |
| PF | P | F | Only the medication night uses F |

The first letter means placebo, and the second means medication. We use these codes to report results. The classifier sees each pair in random order, without the code or the answer.

## How often did the rules identify the medication night?

For each of 16 subjects, we used the other 15 to learn how recordings typically differed between placebo and medication. We then asked whether the observed difference between the two nights pointed in that learned direction. We repeated this using power in five frequency bands (spectral features) and features from two pretrained EEG encoders, CBraMod and LaBraM.

### Constant leads

| Features | Both nights on F (FF) | Both nights on P (PP) | Overall accuracy |
|---|---:|---:|---:|
| Spectral | 16/16 | 16/16 | 100% |
| CBraMod | 16/16 | 15/16 | 96.9% |
| LaBraM | 16/16 | 9/16 | 78.1% |

- All three methods got every comparison right on F.
- Spectral features also got every comparison right on P. CBraMod missed one.
- **LaBraM missed seven on P**, even though the lead stayed the same. The cause is unknown.

### Switched leads, no correction

| Features | Medication on P (FP) | Medication on F (PF) | Overall accuracy |
|---|---:|---:|---:|
| Spectral | 16/16 | 2/16 | 56.3% |
| CBraMod | 16/16 | 9/16 | 78.1% |
| LaBraM | 5/16 | 14/16 | 59.4% |

**How can spectra get 16 right one way and only 2 the other?** For 14 of the 16 subjects, the classifier picked whichever night used P, meaning the channel signature outweighed any medication-induced differences.

**CBraMod** also favored P, though less strongly. All seven errors came when the medication night used F. **LaBraM** favored F. Its errors mostly went the other way.

## Can a simple correction help?

We estimated how much switching from F to P typically changed the features for the other 15 subjects. We subtracted the expected lead change from the observed difference between nights, then made the prediction again.

| Features | Before correction | After correction | Gain in percentage points |
|---|---:|---:|---:|
| Spectral | 18/32 (56.3%) | 27/32 (84.4%) | +28.1 |
| CBraMod | 25/32 (78.1%) | 28/32 (87.5%) | +9.4 |
| LaBraM | 19/32 (59.4%) | 20/32 (62.5%) | +3.1 |

Each subject contributed two switched comparisons. The correction made no difference when both nights used the same lead.

- **Spectral features benefited most.** With medication on F, correct classifications jumped from 2 to 13. With medication on P, they fell from 16 to 14. The strong preference for P largely disappeared.
- **CBraMod improved for four subjects and got worse for one.** Its lead over spectra shrank from seven correct answers to one.
- **LaBraM improved for four subjects and got worse for three.** Correction reversed which lead it favored, with little change in overall accuracy.

![Accuracy before and after correction. The last two panels separate switches by which lead recorded the medication night.](../results/prediction/accuracy.png)

### Why doesn’t the correction work for everyone?

Suppose switching to P typically adds five points to the score that favors medication. We subtract five. If the switch actually added eight for one subject, three points remain. If it added only two for someone else, we took away three too many.

Those three points can still change the answer when the difference between nights is small. Our earlier measurements suggested that LaBraM would have the most trouble here. After correction, it got both switches right for just 4 of 16 subjects.

<details>
<summary>What we expected and how the predictions compared</summary>

We expected all three methods to do well with matching leads. LaBraM’s difficulty on P was a surprise. As expected, raw CBraMod was the least sensitive to which night used P, though the difference was still 7 correct answers out of 16.

We expected corrected spectra and CBraMod to beat chance, and LaBraM to stay near 50%. LaBraM reached 62.5%. For every method, everyone got at least one switch right. There were no ties or exclusions.

The gap is matched accuracy minus switched accuracy in percentage points.

| Representation | Rule | FF | PP | FP | PF | Matched | Switched (95% interval) | Gap |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| Spectral | Raw | 16 | 16 | 16 | 2 | 100% | 56.3% (50.0–65.6) | 43.8 |
| Spectral | Corrected | 16 | 16 | 14 | 13 | 100% | 84.4% (71.9–96.9) | 15.6 |
| LaBraM | Raw | 16 | 9 | 5 | 14 | 78.1% | 59.4% (50.0–68.8) | 18.8 |
| LaBraM | Corrected | 16 | 9 | 12 | 8 | 78.1% | 62.5% (53.1–75.0) | 15.6 |
| CBraMod | Raw | 16 | 15 | 16 | 9 | 96.9% | 78.1% (65.6–90.6) | 18.8 |
| CBraMod | Corrected | 16 | 15 | 15 | 13 | 96.9% | 87.5% (78.1–96.9) | 9.4 |

</details>

## Did CBraMod and spectra make the same mistakes?

**Only one mistake was shared.** After correction, spectral features missed five comparisons and CBraMod missed four. Here’s how often each method got both switches right for the same subject.

| Who got both switches right? | Subjects |
|---|---:|
| Both methods | 8 |
| Only CBraMod | 4 |
| Only spectral features | 3 |
| Neither method | 1 |

In the figure, follow one row across all three methods. **100%** means both switches were correct. **50%** means the classifier picked the same lead twice and got one right.

![Raw and corrected accuracy for each of the 16 subjects, with each row tracking one subject across all three methods.](../results/prediction/subjects.png)

Different mistakes could mean the methods pick up different clues. They could also reflect small, noisy differences that tip a close decision. We don’t yet know whether we could tell which method to trust before seeing the answer.

## How confident are we?

We have **16 subjects**, each shown twice with switched leads. To see how much the results depend on who was in the study, we repeatedly sampled subjects with replacement, keeping each subject's predictions together.

| Features | Corrected accuracy | 95% bootstrap interval |
|---|---:|---:|
| Spectral | 84.4% | 71.9–96.9% |
| CBraMod | 87.5% | 78.1–96.9% |
| LaBraM | 62.5% | 53.1–75.0% |

CBraMod finished 3.1 percentage points ahead of spectra after correction. The interval for that difference runs from **12.5 points behind to 18.8 points ahead**. Leaving out one subject's scores could erase the lead.

These results give us little reason to expect a reliable winner after correction. We used the same discovery group to develop our expectations and test them. The six reserved subjects remain sealed.

<details>
<summary>Paired differences, uncertainty and sensitivity to individual subjects</summary>

All differences below are paired within subject and measured in percentage points of switched accuracy. Parentheses give 95% bootstrap intervals.

| Representation | Corrected minus raw | Raw minus raw spectra | Corrected minus corrected spectra |
|---|---:|---:|---:|
| Spectral | +28.1 (+15.6 to +40.6) | — | — |
| LaBraM | +3.1 (−12.5 to +18.8) | +3.1 (−9.4 to +18.8) | −21.9 (−37.5 to −3.1) |
| CBraMod | +9.4 (−3.1 to +21.9) | +21.9 (+6.3 to +34.4) | +3.1 (−12.5 to +18.8) |

Dropping one subject’s scores at a time left CBraMod’s raw advantage over spectra between 20.0 and 26.7 points. After correction the range was 0 to 6.7 points. A single omitted subject could erase the corrected lead.

We resampled the 16 subjects together with all their scores 2,000 times. The intervals describe variation in these fixed predictions. They omit uncertainty from refitting on new cohorts. Training sets overlap, and the same discovery subjects informed our expectations. Even 16/16 offers limited evidence about future subjects. Shared sleep annotations and one night per condition also limit what we can infer about the source of the medication-associated difference.

</details>

## Investigation 01

### What did autonomous research agents discover?

**Seven of nine agent runs got all 32 switched comparisons right.** The best fixed Phase 1 rule got 28. The agents found a better way to use measurements we already had.

Investigation 01 comprised three independent agent runs in each of three settings. Every agent started with a fresh workspace, the same 16 discovery subjects and up to 16 turns with Claude Sonnet 4.6. Agents knew which discovery nights were control or intervention. We withheld the intervention, dataset and encoder names, the original identifiers and our earlier findings.

Each agent submitted a Python method. The evaluator fit it on 15 subjects and presented the remaining subject’s nights in random order, one lead per night. We repeated this for all 16 subjects. Each subject contributed two switched comparisons.

| Arm | What the agent could use | Mean switched accuracy | Perfect runs |
|---|---|---:|---:|
| A | EEG, sleep stages and spectra | 97.9% | 2/3 |
| B | A plus two pretrained representations | 100% | 3/3 |
| C | B plus geometric Python helpers | 66.7% | 2/3 |

One reversed decision rule accounts for the entire drop in C. With three runs per arm, these averages give us little reason to rank the configurations.

[Arm summary](../results/investigation-01/summary.csv) · [Individual scores and costs](../results/investigation-01/investigations.csv) · [Prompts and settings](../results/investigation-01/config.json)

### What did the fixed classifier miss?

The agents noticed that power around 12–16 Hz (sigma) tended to rise relative to power around 4–8 Hz (theta) on the intervention night. Six submissions used the same simple contrast. For each recording, subtract the average log power in theta from the average log power in sigma. Favor the night with the higher score, sometimes after adjusting for the lead.

Why might subtraction help? If changing leads multiplies both bands’ power by the same factor, it adds the same amount to both log powers. The difference cancels that shared change. Real leads can affect the bands differently, so the agents still had to check both switch directions.

| Run | Submitted method | Switched correct | Evidence |
|---|---|---:|---|
| A/01 | Sigma − theta, standardized by lead | 32/32 | [Trace](../results/investigation-01/A/01/trace.jsonl) · [Code](../results/investigation-01/A/01/submission.py) · [Report](../results/investigation-01/A/01/report.md) · [Scores](../results/investigation-01/A/01/predictions.jsonl) |
| A/02 | N2 sigma − delta − theta, standardized by lead | 32/32 | [Trace](../results/investigation-01/A/02/trace.jsonl) · [Code](../results/investigation-01/A/02/submission.py) · [Report](../results/investigation-01/A/02/report.md) · [Scores](../results/investigation-01/A/02/predictions.jsonl) |
| A/03 | N2 and N3 sigma − delta, standardized by lead | 30/32 | [Trace](../results/investigation-01/A/03/trace.jsonl) · [Code](../results/investigation-01/A/03/submission.py) · [Report](../results/investigation-01/A/03/report.md) · [Scores](../results/investigation-01/A/03/predictions.jsonl) |
| B/01 | Sigma − theta, standardized by lead | 32/32 | [Trace](../results/investigation-01/B/01/trace.jsonl) · [Code](../results/investigation-01/B/01/submission.py) · [Report](../results/investigation-01/B/01/report.md) · [Scores](../results/investigation-01/B/01/predictions.jsonl) |
| B/02 | N2 sigma − theta, standardized by lead | 32/32 | [Trace](../results/investigation-01/B/02/trace.jsonl) · [Code](../results/investigation-01/B/02/submission.py) · [Report](../results/investigation-01/B/02/report.md) · [Scores](../results/investigation-01/B/02/predictions.jsonl) |
| B/03 | Sigma − theta, standardized using control nights | 32/32 | [Trace](../results/investigation-01/B/03/trace.jsonl) · [Code](../results/investigation-01/B/03/submission.py) · [Report](../results/investigation-01/B/03/report.md) · [Scores](../results/investigation-01/B/03/predictions.jsonl) |
| C/01 | Sigma − theta, no calibration | 32/32 | [Trace](../results/investigation-01/C/01/trace.jsonl) · [Code](../results/investigation-01/C/01/submission.py) · [Report](../results/investigation-01/C/01/report.md) · [Scores](../results/investigation-01/C/01/predictions.jsonl) |
| C/02 | Five spectral contrasts, reversed decision | 0/32 | [Trace](../results/investigation-01/C/02/trace.jsonl) · [Code](../results/investigation-01/C/02/submission.py) · [Report](../results/investigation-01/C/02/report.md) · [Scores](../results/investigation-01/C/02/predictions.jsonl) |
| C/03 | N2 sigma − theta, adjusted for a learned lead offset | 32/32 | [Trace](../results/investigation-01/C/03/trace.jsonl) · [Code](../results/investigation-01/C/03/submission.py) · [Report](../results/investigation-01/C/03/report.md) · [Scores](../results/investigation-01/C/03/predictions.jsonl) |

We named the bands by the frequencies the code used. B/01 and C/02 called the 12–16 Hz band beta. The scores come from the evaluator.

**C/01 [reached 32/32 on turn five](../results/investigation-01/C/01/trace.jsonl#L19-L20), about 30 seconds in.** Its final prediction used neither the fitted statistics nor the lead name. A/02 took a different path. After inspecting a missed comparison, it [tried weighting sleep stages differently](../results/investigation-01/A/02/trace.jsonl#L43-L52). Restricting its score to N2 sleep and adjusting for the lead resolved the error. These choices were made with the discovery results in view.

### Did the learned features help?

Five of the six agents with embeddings went beyond checking the data structure. Four of those five had already found a strong spectral approach before analyzing the embeddings. None used them in the submitted prediction.

C/01 made the clearest direct comparison. After finding the spectral rule, it learned a direction for each encoder from the other 15 subjects. Those rules [got 16 and 20 of 32 switched comparisons right](../results/investigation-01/C/01/trace.jsonl#L35-L36). That gave the agent evidence for keeping its simpler method. By contrast, B/03 [found weak correlations](../results/investigation-01/B/03/trace.jsonl#L39-L40) between averaged embedding values and sigma power. A weak correlation still leaves room for complementary information.

None of the C agents used the supplied Python helpers. C/03 computed a cosine directly with NumPy. We have yet to test whether offering geometry operations as separate tools changes the investigation.

[See what each agent did with the embeddings](../results/investigation-01/README.md#what-did-agents-do-with-the-embeddings)

### What happened when the evidence contradicted the code?

B/01 saw 16/32 overall even though each switch direction showed 16/16. It [checked the counting code](../results/investigation-01/B/01/trace.jsonl#L31-L40), converted each true or false result to an integer before adding, and recovered 32/32.

C/02 also found a spectral rule that [scored 32/32 during exploration](../results/investigation-01/C/02/trace.jsonl#L39-L40). Its later classifier learned a direction pointing toward intervention, then favored the recording with the **lower** projection. [Validation gave 1/32](../results/investigation-01/C/02/trace.jsonl#L60). The final submission [kept the reversed subtraction](../results/investigation-01/C/02/submission.py#L62-L72) and [got 0/32](../results/investigation-01/C/02/trace.jsonl#L64). Its [report](../results/investigation-01/C/02/report.md#L8) still described near-perfect classification.

[Follow the decision from exploration through submission](../results/investigation-01/README.md#follow-a-claim-back-to-the-experiment)

### Is the task challenging enough?

All nine agents used all 16 turns. By turn 11, each had [reported an exploratory score of at least 90%](../results/investigation-01/README.md#when-did-promising-results-appear) across the two switch directions. Full nights left little room to distinguish the arms by final accuracy. Checking how agents tested alternatives and handled errors revealed differences that the scores alone missed.

The same 16 subjects informed method selection and evaluation. Refitting on 15 subjects cannot undo that selection. The six reserved subjects remain sealed.

A useful next question is **how much EEG does the simple rule need?** Comparing fixed spectral and embedding methods on progressively shorter excerpts would tell us whether a harder version of this task is worth giving to agents.

## Supporting measurements

<details>
<summary>Recording checks and shared sleep annotations</summary>

We verified all 44 recordings and their 44 hypnograms, then extracted each lead separately. All nine checks on a discovery recording passed. Changing the other lead left the features unchanged, and the two leads produced distinct vectors.

All 22 subjects had both nights. We pooled 38,268 sleep epochs, with 489–1,020 per night and no further losses to nonfinite values. This gave 264 vectors across two leads and three representations. All methods used the same windows, selected with shared sleep annotations. The comparison therefore assumes those annotations are available.

</details>

<details>
<summary>How consistent was the medication difference across subjects?</summary>

Each subject has two nights (placebo and temazepam) and two EEG leads recorded each night (Fpz-Cz, or F, and Pz-Oz, or P). We measure two kinds of change in the standardized feature space of each representation.

| Vector | How we calculate it |
|---|---|
| $d_i$ · subject $i$’s lead shift | Subtract F from P on each night, then average over the two nights. |
| $m_i$ · subject $i$’s medication shift | Subtract placebo from treatment on each lead, then average over the two leads. |
| $D$ · average lead shift | Average the $d_i$ vectors across the 16 discovery subjects. |
| $M$ · average medication shift | Average the $m_i$ vectors across the same 16 subjects. |

The six reserved subjects play no role in these estimates. With one night per condition, $m_i$ includes ordinary night-to-night variation.

**Size.** We randomly swapped treatment and placebo labels within subjects 2,000 times. The resulting average shift was at least as long as the observed $\lVert M\rVert$ in 2 draws for LaBraM and none for CBraMod or spectra.

**Direction.** For each subject, we estimated the average medication shift $M_{-i}$ from the other 15 subjects. We then measured how closely the omitted subject’s shift pointed in that direction, using the same scaling learned from those 15.

$$
\text{Mean alignment} = \operatorname{mean}_i \cos(m_i, M_{-i})
$$

Spectral features showed the strongest agreement (**0.81**), followed by CBraMod (0.63) and LaBraM (0.52). These values describe agreement in direction. Accuracy is a separate question.

</details>

<details>
<summary>Why switching leads can change a prediction</summary>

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

</details>

<details>
<summary>How much of the lead change remained after correction?</summary>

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

**Did correction help?** We can’t tell by subtracting the two tables’ ratios. The first uses a signed cohort average, so opposite contributions can cancel. The second takes absolute values for each subject before averaging. Both tables use the same 16 subjects to estimate and describe the shifts. [Phase 1C](01_FEASIBILITY.md#prediction-experiment-1c) compared the two rules on subjects excluded from fitting.

For CBraMod, interference exceeded the medication signal for two subjects when we used all 16 to estimate the shifts. Four subjects missed a switch when we estimated the shifts from the other 15. The descriptive calculation can understate the difficulty of predicting for someone new.

</details>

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

[Geometry summary](../results/geometry/summary.csv) · [Prediction estimates and intervals](../results/prediction/summary.csv) · [Switch counts](../results/prediction/switch_counts.csv)

[Reproduce these measurements](REPRODUCIBILITY.md) · [Return to the research plan](00_RESEARCH_PLAN.md)
