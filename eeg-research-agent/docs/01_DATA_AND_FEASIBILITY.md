# 01 | Data and feasibility

Run the essential path first. If a compute job would consume the budget, time a small discovery sample and continue with spectra. This phase produces a decision memo and working numerical checks. It does not require a research agent.

## Kickoff

> Read eeg-research-agent/CLAUDE.md and the documents under its docs directory. Conduct a high-level, read-only exploration of the existing repository, particularly eeg-embedding-explorer and simple-tool-use.

Propose an implementation strategy for Phase 1, identifying:

- Existing infrastructure we can reuse and any gaps.
- Assumptions in the research plan that warrant verification.
- Opportunities to simplify or improve the proposed methodology.
- An appropriate balance between reusable modules, reproducible
  experiment scripts, and lightweight exploratory analysis.
- Meaningful tradeoffs and decisions that warrant my input.

Once we agree on an approach, we will revise the relevant design documents in place before proceeding. This includes the candidate kickoff instructions for each section below.

Do not modify any files or begin implementation yet.

## 1A | Can we construct the comparison?

### Kickoff

> Implement 1A only. Before writing any code, summarize the relevant data sources and provide any additional background information to proved the user context that is relevant to the overarching research question. Verify the input contract, lock subject splits before exploratory work, test pairing and report usable discovery coverage. Record exact commands and blockers in the log. Stop before 1B.

1. Check the [source documentation](https://physionet.org/content/sleep-edfx/1.0.0/), ST and SC spreadsheets, checksums, EDF metadata, annotations and cache manifests. Expect 44 telemetry nights and 153 cassette nights before exclusions. Read treatment from the documented mapping. Never assume night 1 is placebo. Verify any ambiguous spreadsheet codes before pairing.
2. Using roster IDs alone, create a deterministic split separately per cohort. Default to sorting by SHA-256 of the UTF-8 string EEG-v1|cohort|subject with canonical roster identifiers. Reserve the first six of 22 ST subjects and first 20 of 78 SC subjects for a descriptive final pilot. Use the remainder for discovery. If roster totals differ, resolve the discrepancy before freezing. Store the private assignment and manifest digest locally. Never reshuffle after exclusions. Report prior human exposure and possible encoder pretraining overlap. Do not claim a pristine holdout if subjects shaped earlier choices.
3. A data-preparation process may check structural completeness across the roster. Return only counts for reserved data. Keep their values, labels, IDs and outcome-linked quality summaries inaccessible during discovery. Build a discovery-only view with opaque IDs. Test disjointness across people, nights, derivations and windows. Check for duplicate files and joins that multiply rows.
4. Inspect loader, pooling, normalization and cache creation. Verify an index of cohort, person, night, lead, start time, stage, feature version and pointer. Keep the condition key separate. Confirm both leads refer to the same physical windows and that each embedding uses only its specified input. Separate output tokens from a joint encoder may still mix leads. Check one discovery recording by varying the other lead or inspecting the single-input computation path. Reject mixed or unverifiable caches for the lead comparison.
5. Choose one compatible frozen encoder by cache coverage and runtime before comparing effects. Prefer BENDR if equally convenient; note that some enocders may struggle with only a single lead. Check sampling, units, reference, filters, scaling, window length, model version and stage alignment. If needed, re-embed a small discovery sample independently per lead into a new cache. Estimate full cost before scaling.
6. Use the same valid 30-second scored sleep epochs for both leads within each night. Exclude wake, movement, unknown, missing and nonfinite windows. Map deep sleep stages 3 and 4 together if used. For longer model contexts, document alignment and avoid double counting. Default minimum 30 valid shared epochs per night. Log exclusions before analysis. Use scoring annotations as an explicit shared input for this pilot. They may depend on both leads, so this is a masked-feature experiment.

**Deliver** a coverage table, split digest, cache compatibility report, sample timing, tests and a data-flow sketch. Block treatment analyses on ambiguous labels or overlap. If independent embeddings are unavailable, proceed with the spectral path and record the limitation.

## 1B | Do the computations behave?

### Kickoff

> Implement the minimal numerical functions needed for 1B and 1C. Run deterministic synthetic checks, including nulls and a deliberate failure case. Save expected versus observed values and tests. Stop before empirical analysis.

For subject i, condition t in {0,1} and lead l in {0,1}, generate vectors

    x(i,t,l) = b_i + t a u + l c v + n_it + e_itl

Use 64 simulated people, 16 dimensions, seed 41, independent standard Gaussian subject offsets b, shared night noise n and lead-specific noise e. Start noise-free with a=1, c=2. Choose unit u and v with specified cosine using orthogonal basis vectors. The generator knows the truth. Estimation functions receive ordinary observations only.

| Check | Expected result |
|---|---|
| Orthogonal effects | Paired contrasts recover a u and c v. Subtracting the signed lead shift restores the treatment contrast. |
| Cosine 0.8 | Projection orthogonal to v retains 0.6 of the treatment vector norm. Subtracting a known signed offset preserves the full effect. |
| Parallel effects | Projection erases the effect. This is a useful failure case. |
| Zero treatment, no noise | Corrected identical pairs tie. Undefined cosine returns missing with a reason. |
| Zero treatment, noisy nights | Across 100 seeds with noise SD 0.5 per coordinate, inspect the mean blinded score near 0.5. Check for order leakage if systematically elevated. |
| Broken pairing | Duplicate keys, a missing lead or a held-out ID in a fit call must trigger explicit rejection or a logged exclusion. |

Use float64 and absolute tolerance 1e-6 for deterministic identities. Test that swapping input order reverses the signed score and that changing held-out values cannot affect fitted parameters. Save a compact control table and test report. Stop on a failed deterministic identity. Synthetic success validates arithmetic only.

## 1C | Where does the signal break down? (about two hours)

### Kickoff

> Run 1C on discovery subjects only. Evaluate the fixed spectral and available embedding baselines with subject-level cross-validation. Produce the paired figures, uncertainty summaries and failure examples. Keep all final subjects sealed. Stop after logging findings.

### Representations

For each night and lead, average eligible epoch features with equal weights. Use the same mask for both representations. Start with raw encoder vectors under the encoder's prescribed preprocessing. For the spectral comparator, integrate Welch power per epoch in 0.5–4, 4–8, 8–12, 12–16 and 16–25 Hz bands. Use four-second Hann windows, 50% overlap, constant detrending, calibrated units and a documented positive floor before logging. Verify Nyquist and preprocessing bandwidth. Treat these bands as fixed engineering choices. Save shapes, units and valid counts. Do not tune bands on labels.

### Contrasts and geometry

Write x(i,t,l) for a night vector, t=0 placebo, t=1 treatment, l=0 F, l=1 P. For each representation use leave-one-person-out folds on discovery only. Center and scale each coordinate using training observations only, dropping zero-variance coordinates. Apply the same transform to the excluded person.

    d_i = mean over t of [x(i,t,1) - x(i,t,0)]
    m_i = mean over l of [x(i,1,l) - x(i,0,l)]
    h_i = [x(i,1,1) - x(i,1,0)] - [x(i,0,1) - x(i,0,0)]
    D, M = training-subject means of d_i, m_i

Measure transferable direction with cos(d_i,D) and cos(m_i,M) on excluded people. Report cos(D,M), shift norms and the size of the interaction h_i relative to d_i. A large interaction questions a constant correction. Missing directions require a flag. Never average vectors from different fold-specific coordinate systems. Use excluded-person labels only for scoring and post-prediction diagnostics.

### Blinded paired task

For each excluded person construct FF, PP, FP and PF views, where letters index placebo and treatment leads **inside the evaluator only**. Shuffle presentation independently using recorded random seeds. Strip condition, chronology, original filenames and assignment names. Give a scorer only the two feature vectors and their lead IDs. Score each view independently.

- Raw rule selects the night with larger dot product with M.
- Corrected rule first subtracts l D from each night vector and applies the same score. For equal leads the subtraction must cancel.
- When M is zero or scores tie within numerical tolerance, award half credit. Report missing data separately. Do not infer treatment from the lead or position.

Average FF and PP correctness within person for same-lead accuracy. Average FP and PF for switched accuracy. Report the same-minus-switched gap and corrected-minus-raw switched gain. Compare like-for-like subjects across representations. Show both assignment directions separately to catch shortcuts.

**Deliver** one row per discovery person per method, a paired accuracy plot, a geometry plot of individual alignment values and a compact table of gap and gain. Show denominators and missingness. Resample whole people with all their views together for 2,000 paired bootstrap draws, seed 41. Report 2.5th and 97.5th percentiles as descriptive variability of fixed out-of-fold scores. Overlapping training sets and selection uncertainty limit inference. Include a sensitivity check dropping each person's score in turn. Avoid significance claims.

**Optional only if time permits.** Repeat within N2 on subjects meeting the same minimum there. Compare retained subjects under both masks. Flag changes as exploratory. Stage composition can itself reflect treatment. Do not fit an elaborate correction or sweep encoders.

## 1D | Decide what 02 should contain

### Kickoff

> Read the 1A–1C artifacts. Write a one-page decision memo with actual denominators, estimates, uncertainty, a counterexample and the simplest plausible explanation. Recommend one target, a minimal tool list and a fixed baseline. Identify what evidence might reverse the recommendation. Update the log and wait for me. Do not draft 02 or open the final set.

| Discovery pattern | Recommendation for 02 |
|---|---|
| Same-lead performance looks promising, switching hurts, correction helps across people | Keep medication task. Provide paired cohort selection, contrast estimation, vector arithmetic and subject resampling. Compare with the fixed offset rule. |
| Offset fails and shift varies by stage or condition | Investigate a specific interaction with enough paired support. Add stratification only if the data support it. |
| Spectra transfer better than embeddings | Keep spectra as a serious comparator. Ask whether representations add any incremental evidence. |
| Little switch penalty or a trivial rule solves the task | Report the simple result. Require an unresolved failure before adding agent complexity. |
| Both representations are inconclusive even with matching leads | Check labels, pairing and controls. Recommend the SC fallback if there is no practical treatment evaluation. A weak pilot cannot prove no drug effect. |
| Conclusions hinge on one person or controls fail | Mark unresolved. Fix the smallest identified issue before expanding scope. |

Do not select a route from a single accuracy threshold. Use direction, consistency, uncertainty and cost. State which operations let the agent test competing hypotheses and which would simply give it the answer.

### Fallback contract if approved

Use SC discovery pairs only. Observe F on night one and P on night two. Predict the F-to-F change with F on night two hidden. Compare the raw P2 minus F1 with P2 minus D minus F1, where D is the average P-minus-F offset estimated on other people. Include a zero-change baseline. The evaluator computes RMSE per feature against F2 minus F1 in training-standardized coordinates, then averages across people. Reverse leads as a sensitivity check, changing the offset sign. Check if a stable average lead difference already solves the reconstruction. The target includes measurement error and says nothing about medication.

### Optional independent review prompt

> In a fresh context, review the discovery code, split checks and memo read-only. Trace one pair through fitting and scoring. Look for hidden lead mixing, label shortcuts, dependence between views, circular evaluation and simpler alternatives. Rank issues by their impact on the decision for 02. Do not inspect final participants.
