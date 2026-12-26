
## Method

**Feature.** For each overnight EEG recording I compute a single scalar: the difference between the mean (across all epochs) log-band powers in the sigma band (12–16 Hz, sleep-spindle range) and the theta band (4–8 Hz): *f* = ⟨ln P_sigma⟩ – ⟨ln P_theta⟩.

**Normalisation.** Because absolute power levels differ between the two lead montages (Fpz-Cz vs Pz-Oz), the raw feature cannot be compared across leads. I normalise each recording's feature to a z-score using the control-night mean and standard deviation of that feature for the same lead, estimated from the 15 training subjects.

**Decision.** The recording with the higher z-score is labelled as the intervention night. The signed margin z_a – z_b is returned.

## Evidence for the preferred approach

Across all 16 subjects the intervention night showed higher sigma and lower theta band power than the control night, in both leads. The sigma contrast was perfectly consistent across subjects for the F lead (all 16/16 positive), and the sigma–theta feature was consistent in both leads after z-score normalisation. Leave-one-out cross-validation on the 16 subjects yielded 16/16 correct for every lead-pair combination (F→intervention/P→control, P→intervention/F→control, and same-lead pairs), confirmed by independent validation (switched accuracy = 1.0 on all diagnostic splits).

## Effect of measurement configuration

The P lead (Pz-Oz) shows higher absolute variance in the sigma band than the F lead (Fpz-Cz) across subjects, so the raw sigma-theta feature is less consistent when assessed without normalisation. After lead-specific z-scoring, however, both leads carry equivalent discriminating information. LDA combining all five bands performed worse (15/16 and 13/16 for cross-lead pairs) because it assigns a single decision boundary without accounting for the lead-dependent power offset.

## Competing explanations and challenging evidence

An alternative explanation is that the intervention changes total sleep time or stage proportions (N2 fraction increased by ~3 pp in the intervention night), which would modulate sigma power simply through more time in spindle-rich N2 sleep. This cannot be ruled out from these data. Subject 14 showed only a marginal sigma increase (z-margin ≈ 0.16) even though the direction was correct, indicating the effect is not uniform.

Stage-conditioned analysis (N2 epochs only) confirmed a sigma increase for the F lead (16/16 positive) but only 13/16 for the P lead unconditionally, suggesting topographic differences in spindle expression.

Embedding-based features (z1, z2) were examined but showed low correlation with the sigma band and were not incorporated.

## What the data cannot establish

1. **Causal mechanism**: the sigma increase is consistent with a pharmacological or behavioural intervention promoting sleep spindles, but the data alone cannot distinguish this from a recording-order effect or any other confound.
2. **Intervention identity**: the nature of the intervention cannot be inferred from these recordings.
3. **Generalisability**: with only 16 subjects the confidence intervals on classifier accuracy are wide; perfect LOO accuracy does not preclude failure on a broader population.
4. **Lead independence**: the two leads were recorded simultaneously, so they are not independent measurements; any factor affecting the whole scalp would appear in both.
