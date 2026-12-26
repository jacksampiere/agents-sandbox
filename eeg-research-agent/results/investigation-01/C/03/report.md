
## Scientific Report

### Approach
The prediction method is based on the **sigma-to-theta band ratio in N2 sleep**, defined as the difference in log-integrated power between the sigma band (12–16 Hz) and the theta band (4–8 Hz), computed from N2-staged epochs. Sleep spindles (12–15 Hz) are the dominant signal in this frequency range during NREM sleep.

### Key Observations
- **Sigma-theta in N2 is universally elevated on the intervention night**: across all 16 subjects and both leads (F=Fpz-Cz, P=Pz-Oz), the sigma-theta index was higher on the intervention night than on the control night (16/16 for each lead). The mean effect was approximately +0.57 log-units for F and +0.50 for P.
- **Lead comparability**: The sigma-theta index is substantially more comparable across leads than absolute sigma power. The F–P offset (~0.26 log-units) is smaller than the intervention effect (~0.5 log-units), making cross-lead comparison feasible once the trained offset is applied.
- **Absolute sigma power fails cross-lead**: The Fpz-Cz lead produces uniformly higher absolute sigma power than Pz-Oz, so direct cross-lead comparison of sigma alone systematically misclassifies when the control recording is on the F lead.

### Measurement Configuration
The sigma-theta index performs equally well regardless of whether both recordings use the same lead or different leads (FF, PP, FP, PF scenarios all yielded 16/16 in internal evaluation). The trained lead offset corrects for the systematic F > P difference in sigma-theta.

### Competing Explanations and Challenges
- **Alternative feature**: Raw sigma power (N2) alone achieved 29/32 within-lead cases but fails cross-lead comparisons when the control is on the F lead. The sigma-theta ratio accounts for this by normalising against within-epoch slow-band power.
- **Stage confound**: N2 proportion differed between nights. Using N2-restricted epochs standardises sleep depth. If fewer than 5 N2 epochs are available, the method falls back to all stages (graceful degradation).
- **Theta decrease**: The intervention also decreased theta power, so sigma-theta captures both sides of this effect.

### What Cannot Be Established
- **Causal mechanism**: Whether elevated sigma reflects increased spindle density, duration, amplitude, or a pharmacological effect cannot be determined from power spectra alone.
- **Intervention identity**: The nature of the intervention is unknown; any intervention that increases sleep spindles (e.g., certain sedatives, acoustic stimulation, or other manipulations) would produce this signature.
- **Generalisation**: All 16 subjects showed the effect; whether it generalises to populations with disrupted spindle generation (e.g., certain psychiatric conditions) is unknown.
- **Epoch alignment**: The method does not use temporal structure (e.g., progression across the night), which may contain additional information.
