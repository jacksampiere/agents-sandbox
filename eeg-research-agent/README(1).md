# Can autonomous research agents discover robust EEG signatures?

A subject has two overnight EEG recordings, one after placebo and one after temazepam. Only 15 minutes of each night are available, and the electrode locations differ between nights. **Which night followed temazepam?**

In this study, an LLM-based research agent received labeled recordings from other subjects, a Python workspace and a scientific objective. It chose which hypotheses to test, wrote and ran analyses, and submitted a prediction method and a report. A separate evaluator ran the submitted code on blinded recording pairs.

The experiment asked whether agents could find a signature that survived a change in measurement, and whether access to pretrained EEG representations helped. A third question emerged from reviewing the investigations. When an experiment contradicted an agent's explanation, did the agent catch the discrepancy before submitting its work?

## Executive summary

- **Discovery.** With the drug and dataset names withheld, six of nine full-night investigations converged on variants of a simple spectral rule. The rule favored the night with more power in the sigma band relative to theta.
- **Refinement.** Shortening observations to 15 minutes reduced the rule's accuracy from 100% to about 75% on the discovery cohort. Given that result, two fresh runs independently developed nearly identical five-band scores. Their gains over the simple rule persisted on six unseen subjects, at **+2.75 and +2.58 percentage points**.
- **Representation access.** On those six subjects, methods developed with access to frozen EEG embeddings averaged **76.90%** accuracy, compared with **77.28%** for conventional inputs alone. All 19 submissions across both investigations used spectral features. The experiment found no predictive advantage from providing embeddings in this setting.
- **Verification.** One agent reported near-perfect classification after its validation returned 1/32. Independent replay of the final code scored 0/32. The archived trajectory makes it possible to locate where the result and the report diverged.

[Full-night investigation](docs/02-investigation-01.md) · [Duration study](docs/03-observation-duration.md) · [15-minute investigation](docs/04-investigation-02.md) · [Held-out evaluation](docs/05-heldout-evaluation.md)

## How the experiment worked

### A measurement change that can be replayed

Each of the 22 subjects in the [Sleep-EDF Expanded](https://physionet.org/content/sleep-edfx/1.0.0/) Sleep Telemetry cohort contributed two nights. Both EEG derivations, Fpz-Cz (**F**) and Pz-Oz (**P**), were recorded simultaneously on each night.

| Observation | Placebo night | Temazepam night |
|---|---|---|
| Fpz-Cz | Placebo F | Temazepam F |
| Pz-Oz | Placebo P | Temazepam P |

Reading across a row compares nights with the lead held fixed. Reading along a diagonal switches leads. The evaluator could therefore change which lead was visible while keeping the subject, nights and time windows fixed. Presenting both diagonals exposed methods that systematically favored one lead regardless of treatment.

The primary score was accuracy across the two switched comparisons. The evaluator randomized recording order, averaged comparisons within each subject, then weighted subjects equally. Chance was 50%. Ties and short-window pairs missing sleep on either night received half credit. One night per condition permits identification of a treatment-associated signature, but ordinary night-to-night variation remains part of the measured difference.

### What the agents could see

Each investigation started a fresh Claude Sonnet 4.6 session with access to the same **16 discovery subjects**. The other **six subjects** stayed outside the research environment until the final evaluation. Agents saw control and intervention labels for discovery, electrode locations and signal-processing details. Dataset, medication and encoder names, original identifiers and night order were withheld.

| Arm | Available evidence and operations |
|---|---|
| A · Conventional | Raw EEG, sleep stages, epoch timing, Welch spectra, five log band powers and Python |
| B · Embeddings | A plus two frozen 200-dimensional vectors per 30-second epoch from [LaBraM](https://arxiv.org/abs/2405.18765) and [CBraMod](https://arxiv.org/abs/2412.07236), computed separately per lead |
| C · Geometry helpers | B plus importable Python functions for paired contrasts, cosine similarity and vector decomposition during exploration |

Each arm had the same investigation budget within a given experiment. The comparison concerns what agents did with access to additional evidence. They were free to omit it from their final methods.

### Separating exploration from evaluation

```mermaid
flowchart TD
    D["16 labeled discovery subjects"] --> W["Restricted Python workspace"]
    A["Research agent"] <-->|execute_python| W
    A -->|validate| V["Discovery fold evaluator"]
    D --> V
    V -->|Scores| A
    A -->|submit| S["Standalone method and report"]
    S --> F["Freeze all ten 15-minute methods"]
    D --> T["Fit on discovery subjects"]
    F --> T
    T --> P["Fresh worker for each blinded pair"]
    H["Six reserved subjects"] -->|One pair at a time| P
    P --> E["Independent scoring"]
```

The [agent harness](experiments/investigate.py) exposed three actions. Agents could run exploratory Python in a persistent workspace, validate a complete method on discovery folds, or submit a standalone implementation of `fit` and `predict` with a report. They could inspect all discovery subjects during exploration. Leaving one subject out during fitting therefore measured performance after adaptive method selection. The final six subjects provided a separate test of generalization.

[Restricted Docker containers](src/leadshift/sandbox.py) exposed only permitted data and libraries, with no network or source repository access. Full-night replay started a container per comparison. Repeated short windows made that expensive. The [sparse evaluator](src/leadshift/sparse.py) instead fit once per fold, then launched a [fresh prediction process](sandbox/fold.py) for each pair with a copy of the fitted state. The fresh workers prevented ordinary Python state from carrying over between predictions. The [regression check](experiments/benchmark_sparse.py) reproduced all 576 archived full-night predictions, including the failed submission.

## How the research question changed

### 1. Can a simple rule survive a lead switch?

The [fixed classifiers](docs/01-phase1.md) scored a recording by projecting its features onto the average treatment difference learned from other subjects. Switching leads reduced five-band accuracy from 100% to 56.3%. Subtracting the average lead shift restored it to 84.4%. CBraMod reached 78.1% before correction and 87.5% afterward.

The size of the lead shift alone did not explain these differences. A large shift can have little influence on a prediction if it points away from the direction used to score treatment. The [geometry appendix](docs/appendix-geometry.md) examines this relationship.

In [Investigation 01](docs/02-investigation-01.md), three runs per arm had 16 turns each to develop their own procedures. Seven of nine scored 32/32 on switched discovery comparisons. Six used variants of **sigma minus theta**. The simplest version subtracted mean log power at 4–8 Hz from mean log power at 12–16 Hz and selected the night with the higher score. It required no fit or lead labels.

This subtraction cancels a common multiplicative change in the two bands' power. Actual lead effects can differ by frequency, so the perfect discovery result left an open question. How much EEG did the rule need?

### 2. What breaks when less EEG is available?

The [duration study](docs/03-observation-duration.md) kept training nights intact and shortened only the observations available at prediction time. Every method saw the same nested windows, sampled at corresponding relative times across nights.

![Discovery accuracy as observations shorten from full nights to five-minute windows](results/observation-duration/accuracy.png)

At five minutes, sigma minus theta scored **75.4% with matched leads and 73.8% with switched leads**. Most of the decline was already present when the lead stayed fixed. The next challenge was extracting reliable evidence from a short sample of sleep.

### 3. Two paths to the same five-band score

[Investigation 02](docs/04-investigation-02.md) gave five runs each in A and B 32 turns to investigate 15-minute observations. Both arms received the earlier spectral rule and its full-night and 15-minute performance. They could retain, modify or abandon it. This tested refinement of a known result. Arm C was dropped because no eligible run had imported the helpers.

The discovery leader in each arm arrived at the same form of score. Each band denotes mean log power over the available sleep epochs.

$$
s = \sigma - \theta - \alpha + w(\delta + \beta)
$$

```mermaid
flowchart TD
    S["Disclosed sigma minus theta baseline"] --> A["A/04 · Conventional"]
    S --> B["B/04 · Embedding access"]
    A --> A1["Turns 19–25 · Search band weights"]
    A1 --> A2["Turns 26–28 · Add delta and beta"]
    A2 --> A3["Turns 29–30 · Check weights within folds"]
    B --> B1["Turns 14–21 · Test alpha and delta"]
    B1 --> B2["Turns 26–28 · Check reversal of lead bias"]
    B2 --> B3["Turns 29–30 · Test beta after calibration"]
    A3 -->|w = 0.20| F["Five-band score with lead correction"]
    B3 -->|w = 0.25| F
```

The diagram follows selected experiments in the [A/04 trace](results/investigation-02/A/04/trace.jsonl#L75-L120) and [B/04 trace](results/investigation-02/B/04/trace.jsonl#L55-L120). B/04 found that subtracting alpha reversed the lead bias. The modification hurt switched accuracy before calibration and helped afterward. A/04 checked whether selecting weights within training folds preserved the improvement.

On the same discovery windows, A/04 and B/04 scored 80.56% and 80.78% against 75.97% for the supplied rule. The two runs shared a model, prompt, baseline and cohort. Their agreement shows that similar solutions could recur under these conditions. The small difference in weights had little practical effect. Their predictions agreed on 1,180 of 1,200 held-out switched comparisons.

## What transferred to unseen subjects?

The [frozen protocol](results/heldout/protocol.json) included all ten short-window submissions and four baselines. Each fitted method used all 16 discovery subjects. The evaluator sampled 100 window pairs per reserved subject and scored both switch directions. **Six subjects contributed independent evidence.** Repeated windows measured variation within their recordings.

| Method | Held-out switched accuracy | Gain over supplied rule |
|---|---:|---:|
| Sigma minus theta | 75.75% | — |
| A · Mean of five submissions | 77.28% | +1.53 pp |
| B · Mean of five submissions | 76.90% | +1.15 pp |
| A/04 · Prespecified discovery leader | 78.50% | +2.75 pp |
| B/04 · Prespecified discovery leader | 78.33% | +2.58 pp |

The primary comparison was the difference between arm means, **B minus A = −0.38 percentage points**. It ranged from −0.66 to −0.16 points when omitting one subject at a time. This sensitivity check gives limited information about how another cohort or another batch of agents would perform.

Both discovery leaders improved on the same four subjects and lost 8.5–10 points on the other two. They also remained about 18 points more accurate when the intervention night used F than when it used P. The small average switching penalty concealed a substantial directional bias. [All submitted methods and baselines](docs/05-heldout-evaluation.md)

## What the investigation traces revealed

### Did agents give embeddings a fair test?

All five B runs in Investigation 02 inspected both encoders. Some tested candidate predictors. Others screened coordinates using less informative diagnostics. [B/04](results/investigation-02/B/04/trace.jsonl#L47-L55) discounted CBraMod partly because its coordinate magnitudes were small. Rescaling a vector can change those magnitudes without losing information. CBraMod had in fact been the stronger fixed encoder in the full-night comparison.

The conventional features came with known frequency boundaries and units. The embeddings arrived as anonymous coordinates without pretraining objectives. The second investigation also supplied a successful spectral starting point. These choices could have steered exploration toward spectral refinements. The experiment measured the value of **offering embeddings under those conditions**. It leaves open whether a different interface would help agents exploit them.

### When did contradictory evidence change the outcome?

Two full-night runs illustrate why the evaluator retained both code and experimental evidence.

- [B/01](results/investigation-01/B/01/trace.jsonl#L31-L40) saw 16/32 overall alongside 16/16 in each direction. It corrected a Boolean counting error and verified 32/32.
- [C/02](results/investigation-01/C/02/trace.jsonl#L59-L64) found a successful rule during exploration, then reversed the direction of a later classifier. Formal validation returned 1/32. The [submitted code](results/investigation-01/C/02/submission.py#L62-L72) retained the error and scored 0/32. Its [report](results/investigation-01/C/02/report.md#L8) still described near-perfect accuracy.

Across all 19 runs, the first formal validation occurred on the penultimate turn. The prompt reserved that turn, and the harness enforced validation if none had occurred. Agents had already tested ideas in Python. The key constraint was that **no Python debugging turn remained after formal feedback**. A controlled follow-up could reserve a validation–revision–retest cycle and measure whether more submissions agree with their reports.

## Scope and open questions

The study covered one intervention, two frozen encoders and one LLM. Shared sleep annotations could draw on both leads. The results describe prediction from masked inputs with those annotations available. They do not establish performance on independently acquired single-lead devices or identify a causal drug mechanism.

Two further comparisons would help interpret the representation result. Would neutral documentation of encoder training and input assumptions change which analyses agents attempt? Would withholding the spectral baseline change the methods they select? Repeating these comparisons across models could reveal how reasoning capability interacts with tool design.

## Reproduce or inspect

Start with the archived [full-night runs](results/investigation-01/README.md), [short-window runs](results/investigation-02/README.md) and [held-out scores](results/heldout/summary.csv). Follow the [reproduction guide](docs/REPRODUCIBILITY.md) for local setup, feature extraction, sandbox checks and offline replay. The [held-out protocol](docs/05-heldout-evaluation.md) documents the completed one-time evaluation.
