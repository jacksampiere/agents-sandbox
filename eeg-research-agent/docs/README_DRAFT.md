<!-- Temporary staging file for approved README.md sections; deleted at final cutover. -->

## Background and motivating questions

When two EEG recordings from the same subject differ, the change may reflect a biological or pharmacological effect, a change in how the signal was measured, or ordinary night-to-night variation. Distinguishing a physiological signal from a measurement shift is a recurring problem in clinical and experimental EEG, where electrode placement, referencing, and recording hardware often vary across sessions or sites.

This study evaluates autonomous LLM-based research agents on that problem using paired overnight recordings from [Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/1.0.0/) (Sleep Telemetry subset). Each of 22 subjects contributed one placebo night and one temazepam night, with two EEG derivations recorded simultaneously on both nights: Fpz-Cz (**F**) and Pz-Oz (**P**). Because both leads capture the same night simultaneously, presenting a classifier with one lead per night and switching leads between nights isolates the effect of a known measurement change without altering the underlying physiology or time window.

Two questions organize the project:

1. **Can an autonomous research agent separate a pharmacological effect from a measurement shift?** Given labeled discovery recordings, a Python sandbox, and blinded evaluation, an agent must formulate hypotheses, test competing explanations, diagnose failure modes, and submit a reproducible procedure that identifies the temazepam night in unseen subjects when leads differ between nights.
2. **Does access to pretrained EEG encoder representations improve the scientific outcome?** Conventional EEG analysis summarizes recordings with hand-engineered spectral features, whereas pretrained EEG encoders ("foundation models") map each epoch to a vector of learned features. Comparing agents with and without access to frozen encoder embeddings—under identical models, budgets, and conventional inputs—tests whether learned representations yield stronger predictors or more informative investigations than spectral analysis alone.

A useful investigation need not favor pretrained representations; a well-supported conclusion that a simple spectral rule outperforms learned features is itself a valid scientific result. The central requirement is that the agent's final method and claims are backed by evidence from discriminating tests rather than unverified assumptions.

---

<!-- Running notes for final README sections (delete at cutover):
- Limitations / future work reminders:
  - Only two pretrained encoders were tested (LaBraM, CBraMod), and both are relatively early EEG foundation models.
  - Only a single intervention (temazepam) was evaluated; benzodiazepines have a strong, well-known spectral signature (notably increased sigma/spindle activity), creating a setting that naturally favors simple spectral features.
  - Precomputed Welch PSD and five standard log band powers (`psd`, `bands`) were provided directly alongside raw EEG and unnamed 200-d embeddings, giving conventional spectral analysis a low-friction ergonomic advantage in addition to its domain fit.
  - Future work: providing agents with background on how each encoder was pretrained (e.g., masked reconstruction vs. contrastive augmentations) could help them interpret representation geometry and failure modes.
- Citations to include in README.md: Sleep-EDF Expanded, LaBraM, CBraMod, and BENDR (if mentioned).
-->
