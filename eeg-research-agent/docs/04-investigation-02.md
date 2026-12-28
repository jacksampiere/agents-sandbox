# Investigation 02: Autonomous Agents on 15-Minute Windows

The [observation duration study](03-observation-duration.md) showed that restricting prediction to 15-minute windows reduced sigma minus theta without lead correction to ~75% switched accuracy, removing the full-night ceiling. Investigation 02 tested whether pretrained EEG encoder representations helped autonomous agents improve on that baseline.

## Protocol

### Arms, budget, and disclosure

Ten runs (Arms **A** and **B** × 5 independent replicates, labeled `A/01`–`A/05` and `B/01`–`B/05`) executed in randomized order (order seed `3101`) using Claude Sonnet 4.6 (`claude-sonnet-4-6`), fresh workspaces, 32 turns per run, up to 2 validations, and a \$4.00 client-side budget cap per slot:

- **Arm A (Conventional)**: Full-night discovery recordings (`eeg`, `stage`, `epoch`, `hz`, `psd`, `bands`) and persistent Python (`numpy`, `scipy`, `pandas`).
- **Arm B (Conventional + embeddings)**: Arm A plus frozen single-lead embeddings **`z1` (LaBraM)** and **`z2` (CBraMod)**, `(n, 200)` per night and lead.

Arm C (geometry helpers) was omitted because none of the three Arm C agents in Investigation 01 imported the helpers.

Both arms received the same prior finding: the exact formula for sigma minus theta without lead correction (mean natural-log power in 12–16 Hz minus 4–8 Hz) and its discovery switched-lead accuracy (100% on full nights, ~75% on repeated 15-minute windows). Agents were explicitly permitted to retain, modify, or abandon the rule, and did not need to beat it to justify a submission. All other Phase 1 and duration-study results—as well as dataset, medication, and encoder identities and pretraining objectives—remained withheld. Disclosing this baseline risks anchoring exploration toward spectral refinements, but was chosen to reflect iterative scientific research, where prior results inform the next experiment; these runs therefore test representation value under baseline disclosure rather than blind discovery.

<details>
<summary>Investigation 02 research prompt</summary>

> You have paired overnight EEG recordings from two experimental conditions. Each subject contributed one control night and one intervention night. Both leads were measured simultaneously on each night.
>
> Your primary goal is to identify the intervention night as accurately as possible in an unseen subject. Develop a reproducible prediction method. You have full nights for investigation and fitting. At prediction time you receive one 15-minute observation from each night, with a different lead on each night.
>
> **Prior findings**
>
> For each observation, a previous method averaged natural-log power in the 12–16 Hz band across retained sleep epochs and subtracted the corresponding average in the 4–8 Hz band. It predicted that the night with the higher score was the intervention night.
>
> This rule uses no fitted parameters or lead-specific calibration. On the same 16 discovery subjects available to you, it achieved 100% switched-lead accuracy on full nights and approximately 75% on repeated 15-minute observations.
>
> **Choosing your method**
>
> You may retain, modify or abandon the previous method. Compare plausible alternatives on the same observations. Use prediction errors, including errors when leads change, to guide your choice. You do not need to beat the previous method to justify your submission.
>
> Submit a runnable prediction procedure and a short scientific report. Give the evidence for your final choice, how it compared with the previous method, and the strongest limitation or counterevidence you found.

Full arm-specific contracts and frozen hashes are in [results/investigation-02/config.json](../results/investigation-02/config.json).

</details>

### Sparse evaluation and fold isolation

Agents investigated and fit on full nights from 15 training subjects, while predictions were scored one 15-minute pair at a time on the excluded subject:

- **Validation schedule**: 20 stratified 15-minute window pairs ("draws") per subject (seed `20261`), shared across Arms A and B and reused if an agent invoked `validate` up to its two-call limit. Each draw was scored on all four lead views (FF, PP, FP, PF).
- **Submission schedule**: A separate schedule of 100 stratified 15-minute window pairs per subject (seed `20262`), shared across all 10 runs (3,200 switched comparisons total). Pairs with an empty window on either night received 0.5 credit without calling `predict` (29 of 1,600 pairs).
- **Fold isolation**: [sandbox/fold.py](../sandbox/fold.py) ran one restricted Docker container per excluded subject, mounting only the 15 training subjects. A fit worker returned serialized state (built-in containers, scalars, and NumPy arrays, ≤128 MiB) as opaque bytes to the supervisor; each prediction ran in a fresh worker process under Linux syscall filters blocking writable opens, process creation, and networking.

## Results

### Arm summary

All 10 runs completed on the first attempt with zero infrastructure failures, each using all 32 turns (30 `execute_python`, 1 `validate`, 1 `submit`) and \$20.31 in total estimated API cost (\$10.23 in A, \$10.07 in B). On the shared 100-draw submission schedule, sigma minus theta without lead correction scored **75.97%** switched accuracy (slightly above the 75.2% from the earlier duration sample); all gains below are measured against 75.97% on identical windows.

| Arm | Mean switched | Gain over baseline | Range across 5 runs | Mean matched | Total est. cost (USD) |
|---|---:|---:|---:|---:|---:|
| A · Conventional | 77.47% | +1.50 pp | 76.13–80.56% | 79.68% | \$10.23 |
| B · A + embeddings | 77.58% | +1.61 pp | 76.13–80.78% | 79.89% | \$10.07 |

- Every submission exceeded the 75.97% baseline, though three runs gained only +0.16 pp.
- There was no meaningful difference between arms: Arm B differed from Arm A by +0.11 pp (95% paired subject-level bootstrap CI: −0.46 to +0.58 pp, 2,000 draws, seed 41). This interval captures subject-level variability for these 10 fixed submissions, not run-to-run variance across fresh agent batches.

### Submitted methods

All 10 submissions used spectral features only. Eight retained variants of sigma minus theta (gaining +0.16 to +2.34 pp; "N2-preferred" methods score only N2 sleep epochs when present in a window and fall back to all retained sleep otherwise), while one run in each arm (**A/04** and **B/04**) exceeded 80% by expanding to all five frequency bands with lead correction:

| Run | Submitted method | Switched | Gain | Matched | Evidence |
|---|---|---:|---:|---:|---|
| A/04 | Five-band score ($\sigma - \theta - \alpha + 0.20(\delta + \beta)$), lead-corrected | **80.56%** | +4.59 pp | 83.47% | [Trace](../results/investigation-02/A/04/trace.jsonl) · [Code](../results/investigation-02/A/04/submission.py) · [Report](../results/investigation-02/A/04/report.md) |
| B/04 | Five-band score ($\sigma - \theta - \alpha + 0.25(\delta + \beta)$), lead-corrected | **80.78%** | +4.81 pp | 83.63% | [Trace](../results/investigation-02/B/04/trace.jsonl) · [Code](../results/investigation-02/B/04/submission.py) · [Report](../results/investigation-02/B/04/report.md) |
| A/01 | Sigma − theta, N2-preferred with separate N2/all-sleep lead centering | 78.31% | +2.34 pp | 80.19% | [Trace](../results/investigation-02/A/01/trace.jsonl) · [Code](../results/investigation-02/A/01/submission.py) · [Report](../results/investigation-02/A/01/report.md) |
| B/01 | Sigma − theta, N2-preferred with all-sleep lead centering | 77.22% | +1.25 pp | 79.28% | [Trace](../results/investigation-02/B/01/trace.jsonl) · [Code](../results/investigation-02/B/01/submission.py) · [Report](../results/investigation-02/B/01/report.md) |
| B/02 | Sigma − theta, N2/all-sleep blend with N2 lead centering | 77.00% | +1.03 pp | 79.06% | [Trace](../results/investigation-02/B/02/trace.jsonl) · [Code](../results/investigation-02/B/02/submission.py) · [Report](../results/investigation-02/B/02/report.md) |
| B/05 | Sigma − theta, N2/N3 weighted 8× with lead centering | 76.75% | +0.78 pp | 78.97% | [Trace](../results/investigation-02/B/05/trace.jsonl) · [Code](../results/investigation-02/B/05/submission.py) · [Report](../results/investigation-02/B/05/report.md) |
| A/03 | Sigma − theta, N2-preferred (fallback N2+N3, then all sleep), no lead correction | 76.22% | +0.25 pp | 78.59% | [Trace](../results/investigation-02/A/03/trace.jsonl) · [Code](../results/investigation-02/A/03/submission.py) · [Report](../results/investigation-02/A/03/report.md) |
| A/02 | Sigma − theta, z-scored within each lead | 76.13% | +0.16 pp | 78.06% | [Trace](../results/investigation-02/A/02/trace.jsonl) · [Code](../results/investigation-02/A/02/submission.py) · [Report](../results/investigation-02/A/02/report.md) |
| A/05 | Sigma − theta, lead-mean centered | 76.13% | +0.16 pp | 78.06% | [Trace](../results/investigation-02/A/05/trace.jsonl) · [Code](../results/investigation-02/A/05/submission.py) · [Report](../results/investigation-02/A/05/report.md) |
| B/03 | Sigma − theta, epochs $\ge$ window median sigma, no lead correction | 76.13% | +0.16 pp | 78.53% | [Trace](../results/investigation-02/B/03/trace.jsonl) · [Code](../results/investigation-02/B/03/submission.py) · [Report](../results/investigation-02/B/03/report.md) |

### Independent convergence of A/04 and B/04

The top run in each arm independently converged on the same five-band linear rule over all retained sleep epochs, subtracting alpha (8–12 Hz) alongside theta and adding small equal weights on delta (0.5–4 Hz) and beta (16–25 Hz):

$$\text{score} = \text{sigma} - \text{theta} - \text{alpha} + w(\text{delta} + \text{beta})$$

with $w = 0.20$ in A/04 and $w = 0.25$ in B/04, followed by subtracting the training-fold mean lead difference before comparing nights. Their decisions agreed on **3,163 of 3,200** switched comparisons, differing on only 37.

The two runs reached the rule through different paths: A/04 searched weight combinations and checked weight selection inside training folds ([A/04 trace](../results/investigation-02/A/04/trace.jsonl#L111-L120)), whereas B/04 observed that subtracting alpha reversed the inter-lead bias—hurting switched accuracy before lead correction and improving it after ([B/04 trace](../results/investigation-02/B/04/trace.jsonl#L103-L108)).

| Method | Temazepam on F (PF) | Temazepam on P (FP) | Matched | Switched |
|---|---:|---:|---:|---:|
| Sigma − theta (baseline) | 80.3% | 71.7% | 78.1% | 76.0% |
| A/04 | 80.3% | 80.8% | 83.5% | 80.6% |
| B/04 | 80.7% | 80.9% | 83.6% | 80.8% |

- Nearly all switched-lead gain occurred on **FP** (temazepam on P: 71.7% → 80.8–80.9%), removing the baseline's directional asymmetry.
- Both methods also gained more than **5 percentage points** on matched leads (78.1% → 83.5–83.6%), where lead offsets cancel—showing that the additional band weights improved discrimination independent of lead correction.
- Gains were not uniform across subjects: A/04 improved 12 subjects, tied 1, and regressed on 3; B/04 improved 13 and regressed on 3. Both dropped **−11.50 pp** on the same subject (`ST-18`).

### Use of pretrained representations

All five Arm B agents inspected `z1` (LaBraM) and `z2` (CBraMod), yet none included embeddings in a final submission:

- B/03 fit a linear predictor to full-night averages of `z1` (LaBraM) ([B/03 trace](../results/investigation-02/B/03/trace.jsonl#L103-L104)), and B/05 selected top coordinates from `z2` (CBraMod) ([B/05 trace](../results/investigation-02/B/05/trace.jsonl#L79-L84)); both underperformed spectral rules in the agents' own window simulations.
- B/04 tested a linear direction on `z1` (LaBraM) ([B/04 trace](../results/investigation-02/B/04/trace.jsonl#L83-L84)) but dismissed `z2` (CBraMod) partly because its coordinate magnitudes were small ([L48–L51](../results/investigation-02/B/04/trace.jsonl#L48-L51), [L99–L103](../results/investigation-02/B/04/trace.jsonl#L99-L103)). Feature magnitude is scale-dependent and does not indicate low information content; in Phase 1, `z2` (CBraMod) was the stronger encoder.

Evidence files: [arm summary](../results/investigation-02/summary.csv) · [run table](../results/investigation-02/investigations.csv) · [frozen config](../results/investigation-02/config.json) · [reading guide](../results/investigation-02/README.md).

## Takeaway

Under 15-minute sparse prediction, autonomous agents in both arms discovered a lead-corrected five-band spectral rule that improved discovery switched accuracy by nearly 5 percentage points over sigma minus theta (76.0% → 80.6–80.8%). Access to pretrained embeddings produced no measurable advantage (+0.11 pp, 95% CI −0.46 to +0.58 pp). Because all exploration and selection occurred on the same 16 discovery subjects, testing generalization required freezing the candidate methods and evaluating them once on the 6 reserved subjects in the [held-out evaluation](05-heldout-evaluation.md).

## Reproduction

*Provenance note:* These commands are provenance-locked to the original local discovery export (`data_sha256`), Docker image ID, and gitignored `runs/investigation-02/` directory rather than a fresh clone. All 63 reviewed outputs are committed under [results/investigation-02/](../results/investigation-02/).

Run from `eeg-research-agent/` with Docker running, the `eeg-pilot` image built, and a local discovery export present.

### Offline verification and sparse benchmark

```bash
PILOT_DOCKER=1 .venv/bin/python -m pytest -q tests/test_replay.py tests/test_sparse.py
PYTHONPATH=src .venv/bin/python -m experiments.benchmark_sparse
```

### Launching or replaying a batch

To start or resume a paid sparse batch (requires `ANTHROPIC_API_KEY` on the host; the first launch freezes `runs/investigation-02/config.json`):

```bash
PYTHONPATH=src .venv/bin/python -c 'from experiments.batch import main; main("investigation-02")'
```

To replay any completed submission offline (e.g., `investigation-02/A/04`):

```bash
PYTHONPATH=src .venv/bin/python -c 'from experiments.replay_submission import replay_saved; replay_saved("investigation-02/A/04")'
```

The 63 files in [results/investigation-02/](../results/investigation-02/) are byte-for-byte copies of the gitignored batch output under `runs/`:

```bash
rsync -rc runs/investigation-02/{A,B,config.json,investigations.csv,summary.csv} results/investigation-02/
```
