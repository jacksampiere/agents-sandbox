# EEG research agent

Can an autonomous research agent tell when a change in a brain recording reflects medication and when it reflects a change in how the signal was measured? We want to find out whether giving the agent access to EEG foundation model representations helps it do better science.

In [Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/1.0.0/), each subject spent one night on placebo and one on temazepam. Two EEG leads recorded each night simultaneously. We can show a method one lead per night, switch leads between nights, and ask which night involved medication. We can then repeat the comparison with the lead held fixed.

**Phase 1 discovery is complete.** With a lead switch, CBraMod outperformed five-band spectra before correction. After correction they differed by one correct comparison across 16 subjects. The six reserved subjects remain sealed. See the [paired results and open questions](docs/FINDINGS.md#how-often-did-the-rules-identify-the-medication-night).

## Start here

Read these in order. No local data or code setup is needed.

1. [The research plan](docs/00_RESEARCH_PLAN.md) explains what we hope to learn and why this dataset is a good fit.
2. [The feasibility study](docs/01_FEASIBILITY.md) follows one subject through the experiment and explains the measurements.
3. [Findings](docs/FINDINGS.md) shows what we observed, what remains uncertain and which question comes next.

## Working with the project

- [Reviewed results](results/) include aggregate tables and figures. Full experiment runs stay local in `runs/`.
- [Reproduce the analyses](docs/REPRODUCIBILITY.md) for setup, commands and local outputs.
- [Build features](experiments/build_features.py), [measure geometry](experiments/geometry.py) and [predict the medication night](experiments/predict.py) are the Phase 1 data and analysis scripts. Reusable operations live in [src/leadshift](src/leadshift/) and synthetic checks in [tests](tests/).

This is a retrospective methods study on public recordings. Cite the [dataset and its associated publications](https://physionet.org/content/sleep-edfx/1.0.0/) and the original encoder papers when using these results.
