
## Scientific Report: Identifying Intervention Night from Cross-Lead EEG

### Method
Spectral band-power log-ratios between slow (delta 0.5–4 Hz, theta 4–8 Hz, alpha 8–12 Hz) and fast (beta 12–16 Hz, gamma 16–25 Hz) frequency bands were used as recording features. Five ratios were computed: theta/beta, delta/beta, theta/gamma, alpha/beta, and theta/alpha (all as differences of log-integrated power). For each lead (F=Fpz-Cz, P=Pz-Oz), lead-specific population means and standard deviations were estimated from training subjects, and the mean intervention–control difference vector was computed. At test time, each recording's ratios were z-scored relative to its lead-specific baseline and projected onto the lead-specific intervention direction; the recording with the more negative projection was labelled intervention.

### Core Finding
The intervention night shows systematically lower slow/fast power ratios relative to the control night, most strongly for theta/beta (mean difference −0.52±0.13 for F-lead, −0.48±0.16 for P-lead; 100% sign consistency across all 16 subjects for both leads). Delta/beta and alpha/beta are also fully consistent on the F-lead (100%) and near-fully on P (100% and 100% respectively). This spectral fingerprint drove near-perfect LOO classification accuracy.

### Lead-Configuration Effects
Absolute band powers differ substantially between leads (F-lead exceeds P-lead by 0.6–1.1 log units per band), so raw power cannot be compared cross-lead. Band ratios cancel much of this offset, but residual lead-specific baselines remain (theta/beta: F-control 1.26 vs P-control 1.38), requiring lead-specific normalisation. The F-lead showed stronger intervention effects than P (beta increase: t=9.95 vs t=1.54), suggesting frontal slow-wave/spindle changes dominate the spectral signature.

### Competing Explanations Tested
Stage-distribution differences (more N2, less N1 in intervention) could in principle explain the spectral shift. However, the magnitude and consistency of within-stage spectral change would need to be verified independently. The observed ratio decreases are consistent with either reduced slow-wave activity per se or altered microstructure within stages; the present analysis cannot distinguish these.

### Evidence Challenging the Preferred Approach
P-lead beta changes were not statistically reliable (t=1.54), making beta-ratio features less trustworthy for P-only predictions. The gamma band showed no consistent intervention effect on P (t=−0.15). LOO validation confirms near-zero switch rate, but all 16 subjects may share the same intervention type, so generalisation to different interventions is unestablished.

### What the Data Cannot Establish
The recordings cannot identify what the intervention was, whether it acts centrally or peripherally, whether the spectral changes are specific to any intervention class, or whether the method generalises beyond this dataset. The observations are correlational; the direction of causation between intervention and spectral change is assumed, not demonstrated. Cross-lead comparisons are possible only because lead identity is known at test time; if lead identity were unknown, the method would fail.
