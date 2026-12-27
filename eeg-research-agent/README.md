# EEG research agent

Can an autonomous research agent tell when a change in a brain recording reflects medication and when it reflects a change in how the signal was measured? We want to find out whether giving the agent access to EEG foundation model representations helps it do better science.

In [Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/1.0.0/), each subject spent one night on placebo and one on temazepam. Two EEG leads recorded each night simultaneously. We can show a method one lead per night, switch leads between nights, and ask which night involved medication. We can then repeat the comparison with the lead held fixed.

**[Investigation 01](docs/FINDINGS.md#investigation-01)** tested nine agent runs. Seven got every switched comparison right on the same 16 discovery subjects. All nine submitted spectral methods.

[Investigation 02](docs/FINDINGS.md#investigation-02) shortened each observation to 15 minutes. In the [final evaluation](docs/FINDINGS.md#final-evaluation) on six new subjects, conventional agents averaged 77.28% switched accuracy and agents with access to pretrained representations averaged 76.90%. Both groups improved on the supplied rule (75.75%).

## Start here

Read these in order. No local data or code setup is needed.

1. [The research plan](docs/00_RESEARCH_PLAN.md) explains what we hope to learn and why this dataset is a good fit.
2. [The feasibility study](docs/01_FEASIBILITY.md) follows one subject through the experiment and explains the measurements.
3. [Findings](docs/FINDINGS.md) shows what we observed, what transferred to new subjects and what remains uncertain.

## Working with the project

- `runs/` holds private execution records, including traces, subject scores and unsuccessful attempts. It stays out of Git.
- [Results](results/) holds reviewed evidence. Phase 1 analyses refresh [geometry](results/geometry/) and [prediction](results/prediction/) directly. The [Investigation 01 archive](results/investigation-01/) mirrors the original traces, code and reports. A [single copy command](docs/REPRODUCIBILITY.md#10-investigation-01) preserves all 57 evidence files byte for byte.
- [Reproduce the analyses](docs/REPRODUCIBILITY.md) for setup, commands and local outputs.
- [Build features](experiments/build_features.py), [measure geometry](experiments/geometry.py) and [predict the medication night](experiments/predict.py) are the Phase 1 data and analysis scripts. Reusable operations live in [src/leadshift](src/leadshift/) and synthetic checks in [tests](tests/).

This is a retrospective methods study on public recordings. Cite the [dataset and its associated publications](https://physionet.org/content/sleep-edfx/1.0.0/) and the original encoder papers when using these results.
