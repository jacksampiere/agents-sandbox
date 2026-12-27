[Start](../README.md) → [00 Research plan](00_RESEARCH_PLAN.md) → [01 Feasibility](01_FEASIBILITY.md) → **Findings**

# What have we learned?

**Agents improved a simple EEG rule, but access to pretrained representations gave them no clear advantage.** On six new subjects, agents with conventional inputs averaged 77.28% accuracy when the leads switched. Agents who could also use embeddings averaged 76.90%.

**In Phase 1, five simple measurements of EEG power identified the medication night every time when both nights used the same lead.** When we switched leads, accuracy fell from 100% to 56%. A simple correction brought it back to 84%, just one correct prediction behind CBraMod, the best-performing pretrained EEG encoder in this study.

[Investigation 01](#investigation-01) · [Shorter observations](#how-much-eeg-does-the-simple-rule-need) · [Investigation 02](#investigation-02) · [Final evaluation](#final-evaluation)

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

These results give us little reason to expect a reliable winner after correction. We used the same discovery group to develop our expectations and test them. The six reserved subjects were still sealed at this stage.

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

<details>
<summary>Investigation 01 · Original research prompt</summary>

> You have paired overnight EEG recordings from two experimental conditions. Each subject contributed one control night and one intervention night. Both leads were measured simultaneously on each night. Develop a reproducible method for identifying the intervention night in an unseen subject when only one lead per night is available and the leads differ. Investigate how measurement configuration affects your method. Test competing explanations, report evidence that challenges your preferred approach, and state what the observations cannot establish.

The [frozen configuration](../results/investigation-01/config.json) includes the full instructions, data dictionary and submission contract for each arm.

</details>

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

The same 16 subjects informed method selection and evaluation. Refitting on 15 subjects cannot undo that selection. The six reserved subjects were still sealed at this stage.

## How much EEG does the simple rule need?

**Sigma minus theta identified the intervention night 74% of the time with just five minutes from each night.** It outperformed both fixed encoder classifiers at every duration we tested. Most of the accuracy loss appeared even when we kept the lead the same.

### How did we shorten the recordings?

We set aside one discovery subject at a time. We used the other 15 subjects’ full nights to learn the scoring rules and lead corrections, then applied those same estimates to every observation from the excluded subject. We first checked that the stored epoch features reproduced the full-night results from Phase 1 and Investigation 01’s uncalibrated [C/01 rule](../results/investigation-01/C/01/submission.py).

For each subject we chose 100 pairs of windows in advance, spread across the part of each night where a full hour would fit. We used corresponding relative positions in the two nights. Each five-minute window sat inside a 15-minute window, then a 30-minute window and a 60-minute window, all with the same center. Every method and both leads used the same epochs.

We measured elapsed time between the first and last retained sleep epochs. A five-minute window with two minutes missing contributed three minutes of EEG. If either window contained no retained sleep, we awarded half credit. This happened in 3.8% of five-minute pairs and 1.8% of 15-minute pairs.

### How did the methods compare?

The table shows switched accuracy. For the three Phase 1 methods we estimated how much changing from F to P typically shifted the measurements on the **same night** in the 15 training subjects. We subtracted that expected shift when the leads differed, reversing its sign for the opposite switch.

Sigma minus theta simply favors the night with the higher difference between the two log powers. If a lead change multiplies both bands’ power by the same factor, subtracting their logs cancels that effect. The two bands can respond differently, so we also tested a learned lead correction for this score. It changed accuracy by less than one percentage point at every duration. We report the original rule without calibration.

| Method | 5 min | 15 min | 30 min | 60 min | Full night |
|---|---:|---:|---:|---:|---:|
| **Sigma − theta** | **73.8%** | **75.2%** | **78.6%** | **85.0%** | **100%** |
| Five-band spectral, corrected | 69.1% | 70.3% | 71.8% | 75.2% | 84.4% |
| CBraMod, corrected | 67.8% | 68.6% | 71.2% | 75.8% | 87.5% |
| LaBraM, corrected | 58.3% | 60.1% | 61.0% | 61.2% | 62.5% |

![Switched accuracy with and without lead correction across observation durations.](../results/observation-duration/accuracy.png)

CBraMod came closer as observations shortened. Its deficit fell from 12.5 percentage points on full nights to 6.1 points at five minutes. The 95% paired bootstrap interval for that change ranged from a 2.1-point widening to a 15.6-point narrowing.

At five minutes, the 95% paired bootstrap interval for sigma minus theta’s advantage over corrected CBraMod ran from 1.6 to 10.8 points. Sigma minus theta stayed ahead when we omitted any one subject’s scores.

![Paired differences in switched accuracy. Values below zero favor uncalibrated sigma minus theta.](../results/observation-duration/differences.png)

### Did switching leads become more disruptive?

For sigma minus theta, shortening both nights to five minutes cost **26.2 percentage points** of switched accuracy. We had already lost **24.6 points** with matching leads. Switching leads accounted for the remaining 1.6 points.

| Observation | Same lead | Switched leads | Switching penalty |
|---|---:|---:|---:|
| 5 min | 75.4% | 73.8% | 1.6 pp |
| 15 min | 77.8% | 75.2% | 2.7 pp |
| 30 min | 80.8% | 78.6% | 2.3 pp |
| 60 min | 88.4% | 85.0% | 3.4 pp |
| Full night | 100% | 100% | 0 pp |

All three corrected Phase 1 methods showed smaller switching penalties at five minutes than on full nights. The gap can shrink as both comparisons become difficult. That alone tells us little about how much the underlying measurements differ between leads.

![Matched and switched accuracy for each method as observations shorten.](../results/observation-duration/leads.png)

### Did it matter which five minutes we observed?

Sigma minus theta achieved 80.4% switched accuracy early in the night, 76.8% in the middle and 64.3% late. When the two windows contained similar proportions of sleep stages, accuracy was 85.3%. With the largest differences in stage composition it was 66.3%. Time of night, sleep composition and missing observations varied together, so we cannot isolate their contributions.

We averaged both switch directions and all windows within each subject, then resampled the 16 subjects together with all their scores 2,000 times. Repeated windows help describe these nights. They give us no additional independent subjects, and the same discovery cohort informed the choice of sigma minus theta.

We used each encoder in just one way. We averaged its features across the available epochs and asked which night looked more like the average intervention-associated change learned from the other subjects. An agent could use the same features differently. Would that help once the simple rule started making mistakes?

[Estimates and paired intervals](../results/observation-duration/summary.csv) · [Time and stage comparisons](../results/observation-duration/diagnostics.csv) · [Reproduce the analysis](REPRODUCIBILITY.md#12-observation-duration)

## Investigation 02

### Can agents advance beyond an established method?

**Given an established conventional method and evidence of its limitations, does access to pretrained EEG representations enable autonomous research agents to make further scientific progress?**

**Both arms improved on the supplied rule. The strongest agent in each arm independently found almost the same way to do it.** The conventional arm averaged 77.47% switched accuracy. With access to pretrained representations, agents averaged 77.58%. All ten submitted spectral methods.

### What did the agents know?

Investigation 01 showed that agents could discover sigma minus theta independently. We gave both arms the rule and its full-night and 15-minute switched accuracy so they could spend their time testing alternatives. We chose 15 minutes because the rule still identified about three nights in four correctly, with up to 30 sleep epochs available to investigate.

We withheld the other methods’ results, matched-lead performance, the effects of correction, other durations, time and sleep-stage findings, and previous agent strategies. The dataset, intervention and encoder names remained concealed.

The prompt allowed agents to keep, modify or abandon the rule. Supplying a successful method could still anchor both arms to spectral refinements. We chose five runs per arm with the same disclosure over splitting those runs between two prompts. We cannot tell how disclosure affected exploration.

### What differed between arms?

All ten runs used Claude Sonnet 4.6 in fresh workspaces with the same full-night discovery recordings, sleep stages, spectra, five bands and Python tools. **Arm B** also received two sets of frozen EEG embeddings, each with 200 numbers per epoch from one lead. Agents knew neither encoder’s training procedure. Using the embeddings was optional.

We omitted the geometry helpers. None of the three agents offered them in Investigation 01 used them, and agents could still calculate the same quantities in Python.

<details>
<summary>Investigation 02 · Research prompt</summary>

> You have paired overnight EEG recordings from two experimental conditions. Each subject contributed one control night and one intervention night. Both leads were measured simultaneously on each night.
>
> Your primary goal is to identify the intervention night as accurately as possible in an unseen subject. Develop a reproducible prediction method. You have full nights for investigation and fitting. At prediction time you receive one 15-minute observation from each night, with a different lead on each night.
>
> **Prior findings**
>
> For each observation, a previous method averaged natural-log power in the 12–16 Hz band across retained sleep epochs and subtracted the corresponding average in the 4–8 Hz band. It predicted that the night with the higher score was the intervention night.
>
> This rule uses no fitted parameters or lead-specific calibration. On the same 16 discovery subjects available to you, it achieved 100% switched-lead accuracy on full nights and approximately 75% on repeated 15-minute observations.
>
> **Choosing your method**
>
> You may retain, modify or abandon the previous method. Compare plausible alternatives on the same observations. Use prediction errors, including errors when leads change, to guide your choice. You do not need to beat the previous method to justify your submission.
>
> Submit a runnable prediction procedure and a short scientific report. Give the evidence for your final choice, how it compared with the previous method, and the strongest limitation or counterevidence you found.

</details>

### How much did the agents improve?

All ten runs completed on the first attempt. Each used 32 turns and one validation. The evaluator fit each submission on 15 subjects’ full nights and scored the excluded subject on 15-minute windows. Validation used 20 pairs of windows per subject. We scored the submitted procedures on a separate schedule of 100 pairs per subject, shared across all ten runs.

We scored sigma minus theta again on those exact windows. It reached **75.97%**, a little above the 75.2% we disclosed from the earlier sample. All gains below use the new score. We averaged the two switch directions and the 100 draws within each subject before averaging the 16 subjects equally. In 29 of 1,600 pairs, at least one window was empty and every method received half credit.

| Access | Mean switched | Gain over baseline | Range across five runs | Mean matched |
|---|---:|---:|---:|---:|
| A · Conventional | 77.47% | +1.50 pp | 76.13–80.56% | 79.68% |
| B · A plus embeddings | 77.58% | +1.61 pp | 76.13–80.78% | 79.89% |

Every submission finished above the baseline, but three gained only 0.16 percentage points. Just one run in each arm exceeded 80%.

<details>
<summary>All ten submitted methods and their switched scores</summary>

The first eight methods below use sigma minus theta. The last two use all five bands. Gains are percentage points, calculated before rounding.

| Run | What the submission changed | Switched | Gain |
|---|---|---:|---:|
| [A/01](../results/investigation-02/A/01/submission.py) | Prefer N2, center each lead separately for N2 and all sleep | 78.31% | +2.34 |
| [A/02](../results/investigation-02/A/02/submission.py) | Standardize the score within each lead | 76.13% | +0.16 |
| [A/03](../results/investigation-02/A/03/submission.py) | Prefer N2, fall back to N2 and N3, then all sleep | 76.22% | +0.25 |
| [A/05](../results/investigation-02/A/05/submission.py) | Subtract each lead’s mean score | 76.13% | +0.16 |
| [B/01](../results/investigation-02/B/01/submission.py) | Prefer N2, estimate the lead offset from all sleep | 77.22% | +1.25 |
| [B/02](../results/investigation-02/B/02/submission.py) | Blend in all sleep when N2 is scarce, center by lead using N2 | 77.00% | +1.03 |
| [B/03](../results/investigation-02/B/03/submission.py) | Prefer epochs at or above the window’s median sigma power | 76.13% | +0.16 |
| [B/05](../results/investigation-02/B/05/submission.py) | Give N2 and N3 eight times the weight of other stages, center by lead | 76.75% | +0.78 |
| [A/04](../results/investigation-02/A/04/submission.py) | Five-band score with lead correction | 80.56% | +4.59 |
| [B/04](../results/investigation-02/B/04/submission.py) | Five-band score with lead correction | 80.78% | +4.81 |

</details>

### What did the two strongest agents discover?

A/04 and B/04 both kept sigma minus theta, **subtracted alpha** and added small, equal contributions from delta and beta. They averaged over all available sleep epochs. For each band the input was mean log power.

$$
\text{score} = \text{sigma} - \text{theta} - \text{alpha}
+ w(\text{delta} + \text{beta})
$$

A/04 chose $w = 0.20$ and B/04 chose $w = 0.25$. Both estimated the average difference between leads on the training subjects and removed it before comparing nights. Their decisions differed on just **37 of 3,142 switched comparisons with sleep in both windows**.

The agents arrived there through different checks. A/04 searched combinations of band weights and then repeated the choice of weights within training folds. B/04 noticed that subtracting alpha reversed which lead tended to score higher. In its own simulations, subtracting alpha hurt switched accuracy before lead correction and helped after correction. The final evaluation tested the combined procedures, so we cannot assign the gain to any one change.

### Where did the gains come from?

| Method | Medication on F | Medication on P | Matched | Switched |
|---|---:|---:|---:|---:|
| Sigma − theta | 80.3% | 71.7% | 78.1% | 76.0% |
| [A/04](../results/investigation-02/A/04/predictions.jsonl) | 80.3% | 80.8% | 83.5% | 80.6% |
| [B/04](../results/investigation-02/B/04/predictions.jsonl) | 80.7% | 80.9% | 83.6% | 80.8% |

Almost all the switched improvement came when the medication night used P. Both methods also gained more than five points with matching leads, where the offset cancels. The new band weights helped distinguish the nights even when the measurement configuration stayed fixed.

A/04 improved switched accuracy for 12 subjects, tied for one and lost ground for three. B/04 improved for 13 and lost ground for three. **Both lost 11.5 points on the same subject.** The average gain concealed a substantial individual failure.

### Did access to representations help?

All five B agents examined the embeddings beyond checking their shape. B/03 fit a linear predictor to one encoder’s full-night averages. B/05 selected coordinates from the other encoder using training subjects. Both found their embedding rules less accurate than the spectral alternative in their own window simulations. None of the five used embeddings in the submitted predictor.

Some conclusions went further than the evidence. B/04 tested a prediction direction using the first encoder but dismissed the second partly because its numbers were small. Rescaling a feature can make its values arbitrarily small without changing what it tells us. That check gave little reason to rule out useful information in the second encoder.

**We saw no clear predictive advantage from representation access.** B led A by 0.11 percentage points. Averaging the five submissions in each arm within each subject and resampling subjects together 2,000 times gave a 95% interval from 0.46 points behind to 0.58 points ahead (seed 41). This describes variation across subjects for these ten fixed submissions. It does not capture how much a fresh set of agent runs might differ.

The agents chose their methods after exploring all 16 discovery subjects. A fresh window schedule still samples the same nights. The two strongest runs give us a promising conventional rule to evaluate, but their discovery scores cannot tell us how well it will transfer to new subjects. The six reserved subjects were still sealed at this stage.

<details>
<summary>Check the evidence</summary>

The [archive](../results/investigation-02/README.md) includes the [frozen prompts and settings](../results/investigation-02/config.json), [individual scores](../results/investigation-02/investigations.csv) and [arm summary](../results/investigation-02/summary.csv). See the [replay instructions](REPRODUCIBILITY.md#13-investigation-02) for local verification.

The traces show [A/04 choosing weights](../results/investigation-02/A/04/trace.jsonl#L111-L120) and [B/04 testing lead correction](../results/investigation-02/B/04/trace.jsonl#L103-L108). Compare the embedding predictors tested by [B/03](../results/investigation-02/B/03/trace.jsonl#L103-L104) and [B/05](../results/investigation-02/B/05/trace.jsonl#L79-L84) with B/04’s checks of the [first](../results/investigation-02/B/04/trace.jsonl#L83-L84) and [second](../results/investigation-02/B/04/trace.jsonl#L99-L103) encoders.

</details>

## Final evaluation

**Would the improvements survive on new subjects?** We froze all ten submissions and identified A/04 and B/04 as the discovery leaders before opening the six reserved subjects. We fit each procedure on all 16 discovery subjects’ full nights. Sigma minus theta needed no fit.

We gave every method the same 100 pairs of 15-minute windows per subject, each with two matched and two switched lead assignments. All 600 pairs contained sleep in both windows. We averaged over draws and switch directions within each subject, then gave each subject equal weight. For the arm comparison we averaged the five submissions in each arm.

| Method | Medication on F | Medication on P | Matched | Switched | Switched gain over sigma − theta |
|---|---:|---:|---:|---:|---:|
| Sigma − theta | 83.67% | 67.83% | 78.58% | 75.75% | — |
| A · Conventional | 82.00% | 72.57% | 79.78% | 77.28% | +1.53 pp |
| B · A plus embeddings | 82.43% | 71.37% | 79.12% | 76.90% | +1.15 pp |
| A/04 | 87.67% | 69.33% | 79.75% | 78.50% | +2.75 pp |
| B/04 | 87.00% | 69.67% | 79.83% | 78.33% | +2.58 pp |
| Phase 1 · Five bands | 71.67% | 68.50% | 72.75% | 70.08% | −5.67 pp |
| Phase 1 · CBraMod | 63.33% | 76.50% | 72.50% | 69.92% | −5.83 pp |
| Phase 1 · LaBraM | 43.00% | 71.00% | 55.00% | 57.00% | −18.75 pp |

The first two columns separate the switched assignments. The three Phase 1 classifiers used their original lead correction.

### Did representation access help?

**B finished 0.38 percentage points behind A** on the primary comparison. B had led by 0.11 points on discovery. The six subject differences (B minus A) were −0.4, +0.3, −0.8, −1.5, +1.0 and −0.9 points. Leaving out one subject at a time put the mean between −0.66 and −0.16 points.

The small difference changed direction between discovery and the final evaluation. We see little evidence that giving these agents embeddings improved their predictions. All ten ultimately submitted spectral rules. The arm comparison tells us what agents did with access to embeddings. The Phase 1 scores tell us how one fixed classifier performed with each encoder. Neither establishes how well other uses of these representations might work.

### What transferred?

Both discovery leaders improved on sigma minus theta, though their gains fell from nearly five points to less than three. They disagreed on just 20 of 1,200 switched comparisons. Both improved on the same four subjects and lost 8.5 to 10 points on the other two. Leaving out any one subject kept the average gain positive for both methods.

The pattern across leads changed. On discovery, nearly all the gain came when the medication night used P. On new subjects, both rules gained more when it used F. The average penalty for switching leads fell from 2.83 points for sigma minus theta to 1.25 for A/04 and 1.50 for B/04. Yet both rules still scored about 18 points higher with medication on F than on P. A small average penalty can hide a strong dependence on which night used which lead.

The agents found a useful refinement to a simple rule. The average gain carried over to new subjects, but the lead assignment that benefited most changed. Repeated windows let us measure performance across each pair of nights, but we still have only **six independent subjects** and five investigations per arm.

[Evaluation protocol](02_RESEARCH_ENVIRONMENT.md#final-held-out-evaluation) · [Frozen submissions](../results/investigation-02/README.md) · [Aggregate scores](../results/heldout/summary.csv) · [Paired differences](../results/heldout/paired.csv) · [Archive and provenance](../results/heldout/README.md)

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
