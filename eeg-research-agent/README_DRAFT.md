# Can autonomous research agents discover robust EEG signatures?

Pretrained biomedical foundation models encode physiological information in learned representations that can support a wide range of prediction tasks. A less explored question is how autonomous research agents might use these representations to formulate hypotheses, investigate biological variation and develop new analytical methods. As increasingly powerful models become available to scientific investigators, understanding how to equip agents with the capabilities to interrogate them becomes an important research problem in its own right.

This project investigates that question through a controlled research environment built around longitudinal physiological recordings. Agents based on large language models (LLMs) receive labeled experimental data, a sandboxed Python execution environment and a scientific objective. They independently determine which hypotheses to investigate, conduct computational experiments, interpret their findings and submit reproducible prediction procedures for evaluation on unseen subjects.

The experimental problem reflects a recurring challenge in biomedical research. When two physiological recordings from the same individual differ, how much of that difference reflects a change in the underlying biological state, and how much reflects a change in how that state was measured?

Electroencephalography (EEG), which measures electrical activity in the brain using electrodes placed on the scalp, provides a useful setting for investigating this question. The recorded signal depends on both the underlying neural activity and the locations of the electrodes used to measure it. Changes in electrode configuration between recordings can therefore obscure physiological changes of interest.

Using paired overnight EEG recordings from [Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/1.0.0/), this study evaluates whether autonomous agents can identify a physiological signature associated with the administration of temazepam, a sleep medication, when electrode configurations differ between observations. Because multiple electrode configurations recorded each night simultaneously, the influence of measurement changes can be investigated while holding the observed physiological episode fixed.

Three questions organize the study.
1. **Scientific discovery.** Can autonomous research agents develop interpretable, generalizable methods for identifying intervention-associated physiological changes under varying measurement conditions?
2. **Representation utility.** Does providing agents with access to pretrained EEG representations improve the quality of their scientific investigations or the predictive performance of the methods they develop?
3. **Scientific reliability.** How consistently do agents reconcile experimental evidence, executable implementations and reported conclusions? What does their behavior reveal about the design of environments for autonomous scientific investigation?

## Executive summary

Across two investigations comprising 19 autonomous research runs, agents developed and refined methods for identifying medication-associated changes in EEG under varying measurement conditions. The medication's identity was withheld throughout. All agents had access to conventional signal-processing measurements, with a subset additionally receiving learned representations from two pretrained EEG foundation models, LaBraM and CBraMod.

- **Agents independently discovered an interpretable physiological signature.** Six of nine agents in the first investigation converged on variants of a method comparing the relative strength of two frequency ranges of brain activity, known as sigma and theta. Seven achieved perfect full-night classification on the discovery cohort, motivating a more challenging investigation under limited physiological observations.
- **Subsequent refinements generalized to unseen subjects.** Restricting observations to 15 minutes per night reduced the original method's accuracy from 100% to approximately 75%. Given this prior finding, two agents followed different experimental paths toward nearly identical mathematical solutions incorporating three additional frequency bands. Both improved accuracy by 2.6–2.8 percentage points over the original method on six previously unseen subjects.
- **Access to pretrained representations conferred no measurable predictive advantage.** All 19 submitted methods ultimately relied on conventional spectral features. Held-out accuracy averaged 76.90% for methods developed with representation access and 77.28% for those developed without. Investigation trajectories revealed considerable variation in how thoroughly agents explored learned representations, raising questions about how their presentation and interpretability influence their utilization.
- **Successful exploration did not guarantee reliable scientific reporting.** Agents demonstrated varying abilities to reconcile contradictory experimental evidence. In one instance, an agent reported near-perfect classification despite observing near-complete validation failure caused by a reversed decision rule, underscoring the importance of independently evaluating agent-generated methods and scientific claims.

[Feasibility & baselines](docs/01-phase1.md) · [Full-night investigation](docs/02-investigation-01.md) · [Duration study](docs/03-observation-duration.md) · [15-minute investigation](docs/04-investigation-02.md) · [Held-out evaluation](docs/05-heldout-evaluation.md)

## Experimental design

### Isolating measurement shift from biological state

Each of the 22 subjects in the Sleep-EDF Expanded Sleep Telemetry cohort contributed two overnight recordings: one on placebo and one on oral temazepam (20 mg). Two scalp electrode configurations ("leads")—Fpz-Cz (**F**) and Pz-Oz (**P**)—recorded simultaneously throughout every night.

| Electrode configuration | Placebo night | Temazepam night |
|---|---|---|
| Fpz-Cz (**F**) | Placebo F | Temazepam F |
| Pz-Oz (**P**) | Placebo P | Temazepam P |

Comparing across a row holds the lead fixed (**matched leads**). Comparing along a diagonal changes the lead between nights (**switched leads**) while keeping the subject, nights, and time windows identical. Showing a method only one lead per night and evaluating both switched diagonals—`(Placebo F, Temazepam P)` and `(Placebo P, Temazepam F)`—exposes rules that exploit systematic differences between electrodes rather than the effect of temazepam.

The task is pairwise classification: given two unlabeled recordings from the same subject, identify which came from the temazepam night. The primary metric is **switched accuracy** across both diagonals, with recording order randomized, comparisons averaged within each subject, and subjects weighted equally (chance = 50%). Because each subject has one night per condition, ordinary night-to-night variation remains part of the observed difference between nights. Signal preprocessing details (sampling rate, filtering, 30-second epoching, and wake-margin trimming) are documented in [Phase 1](docs/01-phase1.md).

### Experimental arms and information masking

Sixteen subjects formed the **discovery cohort**; the remaining **six subjects** stayed outside the research environment until the final held-out evaluation. Each autonomous run started a fresh Claude Sonnet 4.6 session with access to the 16 discovery subjects and a fixed turn budget.

To prevent agents from relying on prior pharmacological knowledge (such as known benzodiazepine effects on sleep EEG), the dataset, medication, and encoder names, original subject identifiers, and night order were withheld. Discovery labels were masked as `control` and `intervention`. Electrode names, sampling details, and sleep-stage annotations remained visible.

| Arm | Available data and tools |
|---|---|
| **A · Conventional** | Raw 30-second EEG epochs, sleep stages, epoch timing, Welch power spectra, five standard log band powers (delta, theta, alpha, sigma, beta), and Python |
| **B · Embeddings** | Arm A plus two frozen 200-dimensional embeddings per 30-second epoch from [LaBraM](https://arxiv.org/abs/2405.18765) (`z1`) and [CBraMod](https://arxiv.org/abs/2412.07236) (`z2`), extracted independently per lead and provided without encoder names or pretraining descriptions |
| **C · Geometry helpers** | Arm B plus importable Python helpers for paired contrasts, cosine similarity, and vector decomposition during exploration ([Investigation 01](docs/02-investigation-01.md) only) |

Arms differed only in what evidence was available; agents were free to use or ignore any feature in their submitted methods.

### Separating exploration from evaluation

The agent harness exposed three actions: `execute_python` in a persistent workspace, `validate` to score a candidate method using leave-one-subject-out cross-validation on the 16 discovery subjects, and `submit` to freeze a standalone `fit` / `predict` implementation alongside a written report. Because agents could inspect all 16 discovery subjects during exploration, discovery cross-validation measured performance after adaptive method selection rather than true out-of-sample generalization; the six reserved subjects provided the independent test.

All agent code ran inside restricted Docker containers with no network or repository access. During evaluation, each submitted method was fit strictly on training subjects and scored one blinded recording pair at a time in an isolated process so that no state could leak across test pairs. Full sandbox and fold-isolation specifications are documented in [Investigation 01](docs/02-investigation-01.md), [Investigation 02](docs/04-investigation-02.md), and the [held-out evaluation](docs/05-heldout-evaluation.md).

```mermaid
flowchart TD
    D["16 labeled discovery subjects"] --> W["Restricted Python workspace"]
    A["Research agent"] <-->|execute_python| W
    A -->|validate| V["Discovery leave-one-subject-out evaluator"]
    D --> V
    V -->|Scores| A
    A -->|submit| S["Standalone fit/predict method + report"]
    S --> F["Freeze submitted methods"]
    D --> T["Fit on all 16 discovery subjects"]
    F --> T
    T --> P["Isolated worker per blinded pair"]
    H["6 reserved subjects"] -->|One pair at a time| P
    P --> E["Independent scoring"]
```

*Agent exploration and evaluation workflow. Top: during discovery, each agent iterated in a restricted workspace with access to 16 labeled subjects before submitting a standalone `fit` / `predict` implementation. Bottom: for final evaluation, submitted methods were frozen, fit on the full discovery cohort, and scored one blinded pair at a time on the six reserved subjects in isolated processes.*

## Progression of experiments

### 1. Fixed baselines and full-night discovery

**Question:** How severely do electrode switches degrade fixed classifiers, and can autonomous research agents discover more robust full-night rules on their own?

**Result:** Switching leads broke naive spectral classification and only partially yielded to a fixed linear lead correction, whereas autonomous agents independently discovered a parameter-free spectral rule (`sigma minus theta`) that achieved perfect full-night accuracy without using pretrained embeddings.

Before running agents, a simple linear baseline established how strongly electrode switches affect standard spectral features and frozen encoder representations on the 16 discovery subjects, and how much accuracy a learned population-level lead correction recovers:

| Fixed baseline (full nights) | Matched | Switched (raw) | Switched (lead-corrected) |
|---|---:|---:|---:|
| Five-band spectral | 100.0% | 56.3% | 84.4% |
| CBraMod (`z2`) | 96.9% | 78.1% | 87.5% |
| LaBraM (`z1`) | 78.1% | 59.4% | 62.5% |

Full baseline methodology, uncertainty estimates, and a geometric analysis showing why lead-shift magnitude alone does not predict classifier vulnerability are detailed in [Phase 1](docs/01-phase1.md) and the [geometry appendix](docs/appendix-geometry.md).

In [Investigation 01](docs/02-investigation-01.md), nine autonomous agent investigations (three runs per arm across Arms A, B, and C, each given 16 turns) explored the discovery cohort to develop their own full-night classification procedures:

- **Near-ceiling accuracy:** Seven of nine agent runs achieved 32/32 on switched discovery comparisons (one scored 30/32; one scored 0/32 due to a reversed decision rule discussed below).
- **Independent convergence on `sigma minus theta`:** Six of nine runs converged on variants of subtracting mean log power at 4–8 Hz (theta) from 12–16 Hz (sigma) and choosing the night with the higher value.
- **No reliance on embeddings or geometry helpers:** Every submitted method used conventional spectral features only; no Arm B or Arm C run included `z1`, `z2`, or the geometry helpers in its final procedure.

Subtracting two log band powers cancels any multiplicative gain shift shared across frequencies between leads, allowing `sigma minus theta` to achieve 32/32 without fitted parameters or lead labels. Because full-night recordings hit a ceiling where simple spectral rules already achieved perfect accuracy, they could no longer distinguish competing methods or test whether pretrained representations help on harder signals—motivating a test under shorter observation windows.

### 2. Performance under shorter observations

**Question:** How much recording time does `sigma minus theta` need, and does restricting test observations create a harder regime where pretrained representations or richer methods can improve on it?

**Result:** Shortening test recordings from full nights to 5–15 minutes dropped `sigma minus theta` from 100% to roughly 74–75% accuracy—driven mainly by finite-sample noise in short sleep segments rather than lead mismatch—creating a nontrivial 15-minute benchmark for the next agent investigation.

Full-night performance left little room to distinguish competing investigative approaches. The [duration study](docs/03-observation-duration.md) therefore examined whether the relative strengths of `sigma minus theta` and the fixed baselines changed as physiological observations became increasingly sparse. Each method retained access to full-night training recordings, but predictions were made from nested windows of 60, 30, 15, and 5 minutes per night, sampled at corresponding relative times across each subject's two nights (100 draws per subject).

![Discovery accuracy as test observations shorten from full nights to five-minute windows](results/observation-duration/accuracy.png)

- **Sharp accuracy drop under short windows:** Switched accuracy for `sigma minus theta` fell from 100.0% on full nights to 85.0% at 60 minutes, 78.6% at 30 minutes, 75.2% at 15 minutes, and 73.8% at 5 minutes.
- **Sampling noise dominated lead shift:** At 5 minutes, `sigma minus theta` scored 75.4% even with matched leads (vs. 73.8% switched), and adding a learned lead correction changed its switched accuracy by less than 1 percentage point at every duration.
- **Fixed baselines stayed behind:** `sigma minus theta` outperformed all three lead-corrected Phase 1 classifiers (five-band spectral, CBraMod, and LaBraM) at every window duration.

Full duration tables and paired uncertainty intervals are in [docs/03-observation-duration.md](docs/03-observation-duration.md). Because each fixed encoder was tested here only through a single unweighted linear classifier, the degradation left open whether autonomous agents could extract stronger short-window signals from the full spectral or embedding spaces. Fifteen-minute windows (~75% switched accuracy) were chosen for Investigation 02: hard enough to give agents clear headroom for improvement while retaining enough sleep epochs per window for reliable spectral and embedding estimates.

### 2. Performance under shorter observations

**Question:** How much recording time does `sigma minus theta` need, and does restricting test observations create a harder regime where pretrained representations or richer methods can improve on it?
**Takeaway:** Shortening test recordings from full nights to 5–15 minutes dropped `sigma minus theta` from 100% to roughly 74–75% accuracy—driven mainly by finite-sample noise in short sleep segments rather than lead mismatch—creating a nontrivial 15-minute benchmark for the next agent investigation.

To find a harder regime where competing agent-developed methods could be meaningfully separated, the next experiment tested how much recording time `sigma minus theta` and the fixed baselines actually need. The [duration study](docs/03-observation-duration.md) kept training nights intact and restricted only test-time observations to nested windows of 60, 30, 15, and 5 minutes per night, sampled at corresponding relative times across each subject's two nights (100 draws per subject).

![Discovery accuracy as test observations shorten from full nights to five-minute windows](results/observation-duration/accuracy.png)

- **Sharp accuracy drop under short windows:** Switched accuracy for `sigma minus theta` fell from 100.0% on full nights to 85.0% at 60 minutes, 78.6% at 30 minutes, 75.2% at 15 minutes, and 73.8% at 5 minutes.
- **Sampling noise dominated lead shift:** At 5 minutes, `sigma minus theta` scored 75.4% even with matched leads (vs. 73.8% switched), and adding a learned lead correction changed its switched accuracy by less than 1 percentage point at every duration.
- **Fixed baselines stayed behind:** `sigma minus theta` outperformed all three lead-corrected Phase 1 classifiers (five-band spectral, CBraMod, and LaBraM) at every window duration.

Full duration tables and paired uncertainty intervals are in [docs/03-observation-duration.md](docs/03-observation-duration.md). Because each fixed encoder was tested here only through a single unweighted linear classifier, the degradation left open whether autonomous agents could extract stronger short-window signals from the full spectral or embedding spaces. Fifteen-minute windows (~75% switched accuracy) were chosen for Investigation 02: hard enough to give agents clear headroom for improvement while retaining enough sleep epochs per window for reliable spectral and embedding estimates.

---

<!-- Running notes for final README sections (delete at cutover):
- Limitations / future work reminders:
  - Only two pretrained encoders were tested (LaBraM, CBraMod), and both are relatively early EEG foundation models.
  - Only a single intervention (temazepam) was evaluated; benzodiazepines have a strong, well-known spectral signature (notably increased sigma/spindle activity), creating a setting that naturally favors simple spectral features.
  - Precomputed Welch PSD and five standard log band powers (`psd`, `bands`) were provided directly alongside raw EEG and unnamed 200-d embeddings, giving conventional spectral analysis a low-friction ergonomic advantage in addition to its domain fit.
  - Future work: providing agents with background on how each encoder was pretrained (e.g., masked reconstruction vs. contrastive augmentations) could help them interpret representation geometry and failure modes.
- Citations to include in README.md: Sleep-EDF Expanded, LaBraM, CBraMod, and BENDR (if mentioned).
-->
