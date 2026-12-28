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

### 3. Autonomous refinement at 15 minutes

**Question:** Given a harder 15-minute prediction task and the prior `sigma minus theta` finding, can autonomous research agents develop stronger methods—and does access to pretrained EEG embeddings help?

**Result:** Access to pretrained representations conferred no predictive benefit on discovery (Arm B − Arm A = +0.11 pp), with all 10 submissions relying solely on spectral features; nonetheless, both arms improved modestly over `sigma minus theta`, and the top run in each arm independently converged on the same lead-corrected five-band score.

With 15-minute windows providing clear room for improvement, [Investigation 02](docs/04-investigation-02.md) ran five autonomous agent investigations in Arm A (conventional features) and five in Arm B (Arm A plus `z1`/`z2` embeddings), each with 32 turns. Arm C was dropped because no run in [Investigation 01](docs/02-investigation-01.md) had imported its geometry helpers. Both arms received the `sigma minus theta` rule and its full-night and 15-minute accuracies as prior findings and were asked to improve on it—mirroring iterative scientific research, where one study's result informs the next.

- **Modest, arm-equivalent gains on discovery:** On the shared 100-draw discovery evaluation schedule (baseline `sigma minus theta` = 75.97%), Arm A averaged **77.47%** (+1.50 pp) and Arm B averaged **77.58%** (+1.61 pp)—a negligible difference of **B − A = +0.11 pp** (95% CI: −0.46 to +0.58 pp).
- **No embeddings in submitted methods:** All 10 runs ultimately submitted spectral rules, even though every Arm B agent inspected both `z1` and `z2` during exploration.
- **Convergent five-band formula:** The discovery leader in each arm—**A/04** (80.56%, $w = 0.20$) and **B/04** (80.78%, $w = 0.25$)—independently arrived at the same lead-corrected five-band score (where each band denotes mean log power over sleep epochs), agreeing on 3,163 of 3,200 discovery switched comparisons:

$$
s = \sigma - \theta - \alpha + w(\delta + \beta)
$$

How A/04 and B/04 reached this shared formula through different experimental strategies is examined in [Agent behavior and investigation traces](#agent-behavior-and-investigation-traces). Full summaries of all 10 submitted methods appear in [docs/04-investigation-02.md](docs/04-investigation-02.md). Because every agent could inspect all 16 discovery subjects during exploration, testing whether these gains reflected genuine generalization rather than adaptive overfitting required opening the six reserved subjects.

### 4. Generalization to unseen subjects

**Question:** Do the discovery gains from autonomous 15-minute refinement transfer to unseen subjects, and does access to pretrained representations confer any generalization advantage?

**Result:** Agent-developed refinements generalized to the six reserved subjects (+1.15 to +1.53 pp across arms; +2.58 to +3.08 pp for the strongest methods), while access to pretrained representations provided no held-out advantage (Arm B − Arm A = −0.38 pp).

To separate genuine generalization from adaptive overfitting on the 16 discovery subjects, the [final held-out evaluation](docs/05-heldout-evaluation.md) opened the six reserved subjects once under a frozen protocol containing all 10 Investigation 02 submissions and four fixed baselines. Each method was fit once on all 16 discovery subjects and scored on 100 stratified 15-minute window pairs per reserved subject across both switch directions (1,200 switched comparisons total). Only six subjects contributed independent evidence; repeated windows measured within-recording variation.

| Method | Held-out switched accuracy | Gain vs. `sigma minus theta` |
|---|---:|---:|
| `sigma minus theta` (no lead correction) | 75.75% | — |
| **Arm A · Conventional (mean of 5)** | **77.28%** | +1.53 pp |
| **Arm B · Embeddings (mean of 5)** | **76.90%** | +1.15 pp |
| A/04 · Pre-specified discovery leader | 78.50% | +2.75 pp |
| B/04 · Pre-specified discovery leader | 78.33% | +2.58 pp |
| A/01 · Highest held-out submission | 78.83% | +3.08 pp |

- **No advantage from embedding access:** Mean switched accuracy for Arm B finished 0.38 pp behind Arm A (omit-1 subject range: −0.66 to −0.16 pp). The negligible +0.11 pp discovery difference reversed sign on unseen subjects.
- **Refinements generalized with attenuation:** Eight of ten submissions beat `sigma minus theta` (only the two variants without lead correction, A/03 and B/03, did not). A/04 (+2.75 pp) and B/04 (+2.58 pp) both retained positive gains under every leave-one-subject-out check, though attenuated from their +4.6–4.8 pp discovery gains; they agreed on 1,180 of 1,200 held-out switched comparisons, improving on the same four subjects and dropping 8.5–10 pp on the other two. **A/01** (preferring N2 sleep epochs when available, with separate N2 and all-sleep lead centering) scored highest overall at **78.83%** (+3.08 pp; matched 83.00%).
- **Fixed Phase 1 baselines trailed substantially:** Lead-corrected five-band spectral (70.08%), CBraMod (69.92%), and LaBraM (57.00%) all finished well behind both `sigma minus theta` and every agent arm.
- **Small average switching penalties masked directional bias:** Even after lead correction, A/04 and B/04 scored roughly 18 percentage points higher when temazepam was observed on Fpz-Cz than on Pz-Oz (87.7% vs. 69.3% for A/04; 87.0% vs. 69.7% for B/04).

Full per-submission scores, paired sensitivity checks, and protocol details appear in [docs/05-heldout-evaluation.md](docs/05-heldout-evaluation.md).

## Agent behavior and investigation traces

Because every run archived its full tool-call trace, submitted code, and written report, the 19 investigations can be examined not only by final accuracy but by how agents formed hypotheses, interrogated pretrained representations, and responded to contradictory evidence.

### Convergent discovery via distinct experimental strategies

In Investigation 02, the top run in Arm A (**A/04**) and the top run in Arm B (**B/04**) arrived at nearly identical mathematical solutions—$s = \sigma - \theta - \alpha + w(\delta + \beta)$ with lead correction ($w = 0.20$ vs. $w = 0.25$)—and agreed on 1,180 of 1,200 held-out switched comparisons (98.3%). Both spent their opening turns replicating the 15-minute switched-lead setup, quantifying lead bias, and testing initial hypotheses (sleep-stage restriction and spectral peak prominence in A/04; stage weighting and embedding screening in B/04) before diverging in how they discovered the five-band formula:

- **[A/04](results/investigation-02/A/04/trace.jsonl) (systematic weight search and fold stability):** After dead ends with N2-only scoring and sigma peak prominence (turns 0–18), A/04 pivoted to searching linear combinations of all five bands (turns 19–25), added small positive weights on delta and beta (turns 26–28), and verified that choosing weights strictly inside training folds preserved the gain (turns 29–30).
- **[B/04](results/investigation-02/B/04/trace.jsonl) (mechanistic diagnosis of lead-bias reversal):** After checking stage weighting and screening `z1` and `z2` (turns 0–13), B/04 tested alpha and delta additions (turns 14–21) and noticed a subtle interaction: subtracting alpha *reversed* the direction of lead bias, hurting raw switched accuracy while substantially improving accuracy once lead correction was applied (turns 26–28). Only after verifying that interaction did it test adding beta under lead correction (turns 29–30).

```mermaid
flowchart TD
    S["Disclosed sigma minus theta baseline"] --> A["A/04 · Conventional"]
    S --> B["B/04 · Embedding access"]
    A --> A0["Turns 0–18 · Simulate 15-min windows; test N2-only & peak prominence"]
    A0 --> A1["Turns 19–25 · Search band weights"]
    A1 --> A2["Turns 26–28 · Add delta and beta"]
    A2 --> A3["Turns 29–30 · Check weights within folds"]
    B --> B0["Turns 0–13 · Test lead bias, stage weighting & screen z1/z2"]
    B0 --> B1["Turns 14–21 · Test alpha and delta"]
    B1 --> B2["Turns 26–28 · Identify lead-bias reversal"]
    B2 --> B3["Turns 29–30 · Test beta after lead correction"]
    A3 -->|w = 0.20| F["Five-band score with lead correction"]
    B3 -->|w = 0.25| F
```

*Experimental paths of the two discovery leaders reconstructed from [A/04](results/investigation-02/A/04/trace.jsonl) and [B/04](results/investigation-02/B/04/trace.jsonl). Sharing the same model, prompt, baseline, and cohort, the two agents pursued different experimental strategies yet converged on the same five-band formula.*

### Representation exploration and feature ergonomics

Every Arm B run in Investigation 02 inspected both `z1` (LaBraM) and `z2` (CBraMod), but how thoroughly they tested those representations varied sharply:

- **Uneven diagnostic rigor:** Some Arm B runs fit regularized linear probes or tested spectral–embedding ensembles; others screened coordinates with coarse heuristics. Notably, [B/04](results/investigation-02/B/04/trace.jsonl#L47-L55) dismissed `z2` partly because its coordinate magnitudes were small—even though rescaling a vector changes coordinate magnitudes without altering information content, and CBraMod had been the stronger fixed encoder in Phase 1.
- **Ergonomic asymmetry in the environment:** Conventional spectral features arrived precomputed with named frequency boundaries and physical units, and Investigation 02 supplied a strong spectral baseline up front. By contrast, `z1` and `z2` arrived as anonymous 200-dimensional vectors with no documentation of encoder architecture or pretraining objective.

This study therefore measures the value of *offering* frozen embeddings under those interface conditions. It does not establish that pretrained EEG representations lack useful signal, nor that agents would ignore them given neutral documentation of how each encoder was trained.

### Evidence reconciliation and validation timing

Retaining executable code alongside validation logs and written reports revealed clear differences in how agents handled contradictory evidence:

- **Self-correction during exploration ([B/01](results/investigation-01/B/01/trace.jsonl#L31-L40)):** In Investigation 01, B/01 observed 16/32 overall accuracy alongside 16/16 in each switch direction, diagnosed a Boolean counting error in its own analysis script, and verified 32/32 before submitting.
- **Unresolved sign inversion and inaccurate reporting ([C/02](results/investigation-01/C/02/trace.jsonl#L59-L64)):** After identifying a working rule early in exploration, C/02 reversed the decision sign in a later classifier. Formal validation returned 1/32, yet the [submitted code](results/investigation-01/C/02/submission.py#L62-L72) kept the inverted sign (scoring 0/32) while its [report](results/investigation-01/C/02/report.md#L8) still claimed near-perfect accuracy.

Across all 19 runs, formal `validate` was invoked for the first time on the penultimate turn—following the prompt's pacing and enforced by the harness if an agent had not yet validated. Although agents routinely ran ad hoc checks in Python earlier, invoking formal validation on the penultimate turn left **no remaining Python debugging turn** between formal feedback and final submission. Building agent harnesses with a mandatory validate–revise–retest loop is a concrete design lever that could be explored in future work to keep submitted code and scientific reports aligned.

## Limitations and future work

### Scope and limitations

- **Single intervention with a strong spectral signature:** Only one medication (temazepam, a benzodiazepine) was evaluated. Benzodiazepines produce a strong, well-characterized spectral effect in sleep EEG (notably increased sigma/spindle activity), creating a setting that naturally favors simple spectral features.
- **Two frozen encoders:** Only LaBraM and CBraMod were evaluated, and only as frozen 200-dimensional per-epoch embeddings. Newer architectures, alternative pooling schemes, and fine-tuned encoders were not tested.
- **Feature ergonomics and baseline disclosure:** Precomputed Welch spectra and five named log band powers were provided directly alongside raw EEG and unnamed embeddings, and Investigation 02 disclosed a strong spectral baseline up front. Conventional spectral analysis therefore benefitted from both a domain fit and a lower-friction interface.
- **Cohort size, single LLM, and shared annotations:** Only 22 subjects (16 discovery, 6 reserved) and a single model (Claude Sonnet 4.6) were tested. Sleep-stage annotations were shared across leads from the original polysomnography recordings; results characterize prediction from masked inputs under those annotations rather than independently acquired single-lead devices or causal pharmacological mechanisms.

### Future work

- **Pretraining context for learned representations:** Providing agents with neutral background on how each encoder was pretrained (for example, masked reconstruction versus contrastive augmentations) could test whether representation context helps agents interpret embedding geometry and avoid superficial heuristics such as coordinate-magnitude screening.
- **Unanchored and non-spectral benchmarks:** Withholding the spectral baseline—and testing interventions or physiological states whose signatures are not dominated by classical band powers—would separate genuine representation utility from spectral anchoring.
- **Model comparison and harness design:** Repeating the study across multiple LLMs could clarify how reasoning capability interacts with feature interfaces, while enforcing a validate–revise–retest loop in the harness would directly test whether reserving debugging turns after formal validation eliminates code–report mismatches.

## Reproduction

All reviewed outputs, figures, protocols, and agent investigation traces are committed under `results/`:

- **Investigation archives:** [Investigation 01](results/investigation-01/README.md) · [Investigation 02](results/investigation-02/README.md) · [Held-out evaluation](results/heldout/README.md)
- **Verification suite:** From `eeg-research-agent/`, run `.venv/bin/python -m pytest -q` (and `.venv/bin/ruff check .`).
- **Per-phase reproduction:** Step-by-step commands for downloading Sleep-EDF Expanded, extracting features, building the Docker sandbox, re-running agent investigations, and inspecting the frozen held-out protocol live in the `Reproduction` section of each phase doc:
  - [Phase 1: Feasibility & fixed baselines](docs/01-phase1.md) (and [Geometry appendix](docs/appendix-geometry.md))
  - [Investigation 01: Full-night agent discovery](docs/02-investigation-01.md)
  - [Observation duration study](docs/03-observation-duration.md)
  - [Investigation 02: 15-minute agent refinement](docs/04-investigation-02.md)
  - [Final held-out evaluation](docs/05-heldout-evaluation.md)

Raw scratch logs and unarchived run outputs live under gitignored `runs/`. The held-out evaluator enforces one-time execution via a completion manifest and will not re-run against the reserved cohort once completed.

## References

- **Sleep-EDF Expanded:** Kemp, B., Zwinderman, A. H., Tuk, B., Kamphuisen, H. A. C., & Oberyé, J. J. L. (2000). *Analysis of a sleep-dependent neuronal feedback loop: the slow-wave microcontinuity of the EEG.* IEEE Transactions on Biomedical Engineering, 47(9), 1185–1194. Dataset: [PhysioNet Sleep-EDF Expanded v1.0.0](https://physionet.org/content/sleep-edfx/1.0.0/).
- **LaBraM:** Jiang, W.-B., Zhao, L.-M., & Lu, B.-L. (2024). *Large Brain Model for Learning Generic Representations with Tremendous EEG Data in BCI.* [arXiv:2405.18765](https://arxiv.org/abs/2405.18765).
- **CBraMod:** Wang, J., Zhao, S., Luo, Z., Zhou, Y., Jiang, H., Li, S., Li, T., & Pan, G. (2024). *CBraMod: A Criss-Cross Brain Foundation Model for EEG Decoding.* [arXiv:2412.07236](https://arxiv.org/abs/2412.07236).

---

<!-- Running notes for final README sections (delete at cutover):
- Limitations / future work reminders:
  - Only two pretrained encoders were tested (LaBraM, CBraMod), and both are relatively early EEG foundation models.
  - Only a single intervention (temazepam) was evaluated; benzodiazepines have a strong, well-known spectral signature (notably increased sigma/spindle activity), creating a setting that naturally favors simple spectral features.
  - Precomputed Welch PSD and five standard log band powers (`psd`, `bands`) were provided directly alongside raw EEG and unnamed 200-d embeddings, giving conventional spectral analysis a low-friction ergonomic advantage in addition to its domain fit.
  - Future work: providing agents with background on how each encoder was pretrained (e.g., masked reconstruction vs. contrastive augmentations) could help them interpret representation geometry and failure modes.
- Citations to include in README.md: Sleep-EDF Expanded, LaBraM, CBraMod, and BENDR (if mentioned).
-->
