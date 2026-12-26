
## Method

**Feature**: Sigma–theta score = mean(ln σ-band power, 12–16 Hz) − mean(ln θ-band power, 4–8 Hz), averaged over all epochs in a recording.

**Prediction rule**: Given two recordings *a* and *b* from the same subject on different leads, return score(*a*) − score(*b*). A positive value identifies *a* as the intervention night.

**Fit step**: Lead-specific score statistics are computed from training subjects (mean, SD, within-condition means) for diagnostics, but are not required by the decision rule, which is purely ordinal within subject.

## Key findings

The sigma–theta score separated control from intervention nights with 100% accuracy across all 16 subjects, both leads (Fpz-Cz and Pz-Oz), and all cross-lead comparison configurations. The intervention night showed consistently lower theta power (Δ ≈ −0.32 ln μV²/Hz) and higher sigma power (Δ ≈ +0.18 ln μV²/Hz) than the control night. The effect was strongest and most consistent in N2 sleep (sigma: +0.176, theta: −0.363), consistent with enhanced sleep spindle activity.

## Measurement configuration effects

Both leads produced the same qualitative effect. The Fpz-Cz lead showed a marginally larger mean sigma–theta difference (0.52 vs 0.48 for Pz-Oz) and lower variability across subjects. Lead offsets (F − P) had mean 0.14 ± 0.18, small relative to the within-subject intervention effect (minimum separation 0.011). Within-subject comparison makes lead-to-lead absolute offsets irrelevant to classification.

## Competing explanations tested

**Embedding-based classification** (z1/z2 pretrained EEG features): leave-one-out projection onto the mean-difference direction gave 50–62.5% accuracy, far below band features. Embeddings may capture individual or recording-configuration variance that dilutes the condition signal.

**Stage-restricted scoring**: N2-only sigma–theta scored 97% and all-stage pooling 100%. Restricting to N1 or REM degraded accuracy substantially (75%), suggesting the effect spans multiple stages.

## Challenges to the preferred approach

- The minimum within-subject cross-lead separation was only 0.011 ln units, leaving limited margin. A subject with a very weak intervention response could fail.
- The data contain only 16 subjects; perfect within-sample accuracy may reflect a consistent and large intervention effect rather than a generally robust method.
- Stage labels were used (available because both leads are recorded simultaneously), but classification succeeded on pooled epochs regardless of stage.

## What the observations cannot establish

- **Causal mechanism**: The sigma increase and theta decrease are consistent with acoustic or electrical sleep spindle enhancement, sedative pharmacology, or other manipulations; the data do not identify the intervention type.
- **Generalisability**: With N = 16 and a large effect size, the sample cannot establish the method's accuracy at smaller effect sizes or in populations with different spindle morphology.
- **Lead independence vs. lead indifference**: The method works across leads, but we cannot determine whether this reflects a truly lead-invariant physiological signal or simply a very large effect that overcomes any lead-specific variation.
- **Training necessity**: The fit step adds no information to the decision rule here; it is impossible to determine from these data whether training-derived calibration would be helpful in a weaker-effect scenario.
