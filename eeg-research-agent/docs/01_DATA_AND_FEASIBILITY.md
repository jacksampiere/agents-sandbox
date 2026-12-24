# 01 | Data and feasibility

Run the essential path first. This phase produces a decision memo and working numerical checks. It does not require a research agent.

Compute is not a constraint here. Measured: the full 1A build — 44 telemetry nights, both leads, both encoders and the spectral comparator — takes **4.4 minutes** in one pass (261 s, of which ~256 s is the forward passes). There is no reason to subsample or to fall back to spectra on cost grounds.

## Decisions frozen for this phase

| Decision | Value |
|---|---|
| Cohort | Sleep Telemetry, all 22 subjects / 44 nights, downloaded and checksum-verified |
| Split | 6 subjects reserved for a descriptive final pilot, 16 discovery |
| Encoders | LaBraM and CBraMod, frozen; BENDR excluded (cannot embed Fpz-Cz) |
| Comparator | Fixed Welch band powers |
| Environment | Per-lead extraction runs in the sibling's environment; analysis runs in this project's own |

## Scope

1A builds and audits the inputs. 1B proves the arithmetic on synthetic data. **The geometry gate** then measures the lead shift against the treatment shift and decides whether the blinded evaluation in 1C is worth building. 1D writes the memo.

## 1A | Can we construct the comparison?

### Kickoff

> Implement 1A only. Download the missing telemetry nights and verify checksums. Lock the subject split before any exploratory work. Build per-lead features for both encoders and the spectral comparator, and prove lead isolation with the perturbation test. Report usable discovery coverage. Record exact commands and blockers in the log. Stop before 1B.

1. **Complete the download.** The sibling holds only 8 of 22 telemetry subjects (16 of 44 nights). Fetch the remaining 28 ST PSG and hypnogram files into the sibling's read-only `data/sleep-edfx/` tree and verify every file against `SHA256SUMS.txt`. Read treatment assignment from the ST spreadsheet mapping, which is already parsed correctly by the sibling loader; never assume night 1 is placebo (ST-02's night 1 is temazepam). Cassette coverage stays as it is — the SC roster matters only if 1D approves the fallback, and a split rule over 78 subjects cannot be executed against a 10-subject partial download, so do not freeze one yet.
2. **Freeze the split.** Using roster IDs alone, sort the 22 ST subjects by SHA-256 of the UTF-8 string `EEG-v1|telemetry|<subject>` and reserve the first six for a descriptive final pilot; the remaining 16 are discovery. The roster is not contiguously numbered (01, 02, 04…22, 24), so index positions in the sorted roster, never subject numbers. Store the assignment and its manifest digest locally and never reshuffle after exclusions. Record that neither encoder was pretrained on Sleep-EDF, and that the sibling's dashboard has previously been pointed at eight of these subjects — the reserved six are sealed from *this* project's analyses, which is weaker than a pristine holdout and should be described that way.
3. **Build per-lead features.** Import the sibling's `sleep_edf` loader, `registry` and adapters rather than copying them; its caches are joint-lead and cannot be reused. For each night, embed each derivation in a separate forward pass and pool to **one vector per `(cohort, subject, night, lead, representation)`** — night grain, the analysis unit used everywhere downstream. Epoch-grain features are not persisted: re-extraction costs about four minutes, so the stage-stratified variant in 1C re-runs the build rather than paying a permanent storage and indexing cost. Hold the condition key in a separate file. Record the loader's preprocessing read from its own constants, the encoder weight SHA-256s, library versions, the sibling commit, and per-night epoch counts.

   One eligibility mask is shared by every representation and both leads: the stage mask intersected with the finite mask of all of them. Pooling each representation over its own mask would let one encoder's bad epoch shift only that representation, so F and P would average different physical windows and the difference would enter the lead shift `D` as an artefact.
4. **Prove lead isolation by construction.** Both derivations come from one EDF and are cut with one hypnogram-aligned index, so they cover the same physical windows by construction and need no alignment audit. What does need proving is that each feature vector saw only its own lead: perturb the *other* lead's samples and assert the output is bitwise identical. This test is what disqualified BENDR — with both leads supplied its output is unchanged from Pz-Oz alone, and with Fpz-Cz alone it raises, because FPZ is not among its 19 accepted channels.
5. **Encoders.** LaBraM and CBraMod, both frozen, both verified to accept a single lead. LaBraM has trained position embeddings for FPZ and PZ and so represents lead identity; CBraMod's channel positions are learned convolutionally with no name lookup, so it cannot represent which lead it saw. Keep both: the contrast is the point. Record sampling, units, window length, tiling and checkpoint version per encoder.
6. **Epoch eligibility.** Use the same scored 30-second epochs for both leads within each night, dropping wake, movement, unknown, missing and nonfinite windows; R&K stages 3 and 4 merge to N3. Every telemetry night carries 800–1100 scored epochs (N2 alone 353–622), so the previously proposed 30-epoch minimum never binds — log the counts, do not gate on them. Scoring annotations are an explicit shared input for this pilot and were derived from both derivations plus EOG and EMG, so this is a masked-feature experiment, not a fully masked one. Note also that stage composition itself responds to the drug, so stage-matched pooling is a design choice with consequences rather than a neutral control.

**Deliver** a coverage table with real denominators, the split digest, the lead-isolation test result and feature-build timings. Block treatment analyses on ambiguous labels or roster discrepancies. A standalone data-flow sketch is not produced: the README, the run manifest and the log already record the path from EDF to night vector, and a short prose description belongs in the final report rather than as a separate artifact.

Access control for the API research agent — opaque IDs, filtered discovery views, backend enforcement — belongs in 03, where that agent first exists. Phase 01 keeps only the frozen split file and one convention, which every analysis script from the geometry gate onward must follow:

> The feature store holds all 22 subjects, because structural completeness is checked across the whole roster. **Any discovery analysis opens by calling `split.assert_discovery(frame["subject_id"])`** and proceeds on the discovery rows alone. The guard raises if a reserved subject is present.

The store is deliberately not filtered at read time. Reserved features must exist for the coverage audit, and one explicit line at the top of each script is easier to verify in review than an implicit filter buried in a reader.

## 1B | Do the computations behave?

### Kickoff

> Implement the minimal numerical functions needed for 1B and 1C. Run deterministic synthetic checks, including nulls and a deliberate failure case. Save expected versus observed values and tests. Stop before empirical analysis.

For subject i, condition t in {0,1} and lead l in {0,1}, generate vectors

    x(i,t,l) = b_i + t a u + l c v + n_it + e_itl

Use 64 simulated subjects, 16 dimensions, seed 41, independent standard Gaussian subject offsets b, shared night noise n and lead-specific noise e. Start noise-free with a=1, c=2. Choose unit u and v with specified cosine using orthogonal basis vectors. The generator knows the truth. Estimation functions receive ordinary observations only.

The generator is `leadshift.synthetic`; the estimators under test are `leadshift.contrasts` (pairing, fold-local standardization, contrasts, geometry) and `leadshift.evaluate` (views, the raw and corrected rules, credit, the out-of-fold runner). The separation is the control: a check passes because the arithmetic recovers a planted quantity, not because both sides share a formula.

`a=1, c=2` encodes a guess that the lead shift is about twice the treatment shift. That is an assumption about the real data, not a fact, and the geometry gate below measures it. Treat these values as exercising the estimators across a plausible regime, not as calibration.

| Check | Expected result |
|---|---|
| Orthogonal effects | Paired contrasts recover a u and c v. Subtracting the signed lead shift restores the treatment contrast. |
| Cosine 0.8 | Projection orthogonal to v retains 0.6 of the treatment vector norm. Subtracting a known signed offset preserves the full effect. |
| Parallel effects | Projection erases the effect. This is a useful failure case. |
| Zero treatment, no noise | Corrected identical pairs tie. Undefined cosine returns missing with a reason. |
| Zero treatment, noisy nights | Across 100 seeds with noise SD 0.5 per coordinate on both the night and the lead noise term, the mean blinded score sits near 0.5. |
| Broken pairing | Duplicate keys, a missing lead or a held-out ID in a fit call must trigger explicit rejection or a logged exclusion. |

Use float64 and absolute tolerance 1e-6 for deterministic identities. Test that swapping input order reverses the signed score and that changing held-out values cannot affect fitted parameters. Save a compact control table and test report. Stop on a failed deterministic identity. Synthetic success validates arithmetic only.

Two points about how the null is read. The four views of one subject are strongly correlated, so a seed's accuracy is far noisier than its view count suggests and a hardcoded band would either raise false alarms or hide a real deviation; each null quantity is therefore banded at three standard errors of its own across-seed spread, with the spread reported alongside. Order leakage is not inferred from an elevated score at all: credit is provably invariant to presentation order, because the score is antisymmetric in the two nights and the correct answer swaps with them, so reversing every view must leave every credit bitwise unchanged. That identity is checked directly.

Broken pairing has one policy, applied in `contrasts.paired_set`. Duplicate `(subject, condition, lead)` keys are always fatal: two vectors claim one cell and no silent choice between them is defensible. An incomplete grid or a non-finite vector raises by default, or — when the caller asks — drops that **whole subject** with a logged exclusion, never the single cell, since a partial subject cannot form a paired contrast.

## Geometry gate | Is the blinded evaluation worth building?

### Kickoff

> On discovery subjects only, compute D, M, their norms and cos(D,M) for each representation. Report the ratio ‖D‖/‖M‖ with a leave-one-subject-out spread. Recommend whether to build the 1C evaluator, and stop for my decision.

The blinded apparatus in 1C is a substantial build, and one cheap measurement determines whether it can be informative. Using the per-lead night features from 1A and the contrast definitions in 1C, compute the mean lead shift `D` and the mean treatment shift `M` for each representation and report:

- `‖D‖ / ‖M‖` — how large the nuisance is relative to the effect.
- `cos(D, M)` — whether removing the lead shift also removes treatment information.
- Leave-one-subject-out spread on both, to show whether they are stable across subjects.

The feature store carries no condition column — the key is held separately — so every analysis from
here on obtains its paired grid through `features.read_paired_frame`, which attaches the label by an
explicit `(subject, night)` lookup and refuses a cohort where any subject lacks exactly one night of
each condition. Night order is never consulted: temazepam falls on night 1 for 10 of the 22 subjects.

Read it as follows. If `‖D‖` is comparable to `‖M‖` and `cos(D,M)` is small, the correction has room to work and 1C is worth building. If `‖D‖ ≫ ‖M‖`, cross-lead accuracy will sit near chance unless the correction is nearly exact, and the honest finding is about the size of the lead effect rather than about medication transfer. If `cos(D,M)` is large, the projection variant of the correction is self-defeating, since it removes treatment signal along with the lead direction.

Those three rules are necessary but not sufficient, and the run reports two further quantities that discriminate better. A fixed offset does not have to remove the whole lead shift, only to leave a residual small compared with the effect, so report **`mean ‖d_i − D‖ / ‖M‖`** — what a perfect mean correction leaves behind. And because the rule sees only a projection onto `M`, report the **contamination ratio** `mean |M·(d_i − D)| / mean |M·m_i|`: the nuisance a switched view carries after correction, against the signal a matched view carries. A ratio near or above 1 means switched views cannot be scored however the evaluator is built; a ratio well below 1 means they can, even when `‖D‖ ≫ ‖M‖`.

For the **signed subtraction** — the rule actually in scope — a large `cos(D,M)` is not by itself fatal. The subtraction removes one `D` from the night difference and leaves the treatment component untouched, so it damages the score only through the residual's alignment with `M`, which the contamination ratio already measures. 1B established that the projection and the signed subtraction are not interchangeable; this is that same distinction applied to the gate.

Report `‖M‖` against a **within-subject sign-flip null** as well. The norm of a mean vector is biased upward — 16 subjects in 200 dimensions give a positive norm from noise alone — so `‖M‖ > 0` is not evidence of a treatment shift until it clears that floor.

This is a stopping point, not a filter on results. Record the numbers and the recommendation either way; a gate that says "do not build 1C" is a finding, and 1D consumes it exactly as it would consume accuracies.

## 1C | Where does the signal break down? (about two hours)

### Kickoff

> Run 1C on discovery subjects only, after the geometry gate is approved. Evaluate the fixed spectral and embedding baselines with subject-level cross-validation. Produce the paired figures, uncertainty summaries and failure examples. Keep all final subjects sealed. Stop after logging findings.

### Representations

For each night and lead, average eligible epoch features with equal weights — one vector per `(subject, night, lead)`, which is the analysis unit throughout. Equal-weight mean is the only pooling in scope; the sibling's `max` and subject-grain variants serve its dashboard and are not used here. Use the same epoch mask for both representations. Start with raw encoder vectors under the encoder's prescribed preprocessing. For the spectral comparator, integrate Welch power per epoch in 0.5–4, 4–8, 8–12, 12–16 and 16–25 Hz bands. Use four-second Hann windows, 50% overlap, constant detrending, calibrated units and a documented positive floor before logging. The 100 Hz source puts Nyquist at 50 Hz, so the 16–25 Hz band is safely in range; the loader's shared 0.3 Hz high-pass sits below the 0.5 Hz lower edge. Note for the fallback only that the telemetry headers declare a 0.03–800 Hz amplifier band while cassette declares 0–50 Hz, so the two cohorts are not directly comparable on absolute power.

Treat these bands as fixed engineering choices and do not tune them on labels. They were specified in advance, and they happen to align with temazepam's known signature, which is a reason to expect the comparator to perform well rather than a licence to adjust it.

### Contrasts and geometry

Write x(i,t,l) for a night vector, t=0 placebo, t=1 treatment, l=0 F, l=1 P. For each representation use leave-one-subject-out folds on discovery only. Center and scale each coordinate using training observations only, dropping zero-variance coordinates. Apply the same transform to the excluded subject.

    d_i = mean over t of [x(i,t,1) - x(i,t,0)]
    m_i = mean over l of [x(i,1,l) - x(i,0,l)]
    h_i = [x(i,1,1) - x(i,1,0)] - [x(i,0,1) - x(i,0,0)]
    D, M = training-subject means of d_i, m_i

Measure transferable direction with cos(d_i,D) and cos(m_i,M) on excluded subjects. Report cos(D,M), shift norms and the size of the interaction h_i relative to d_i. A large interaction questions a constant correction. Missing directions require a flag. Never average vectors from different fold-specific coordinate systems. Use excluded-subject labels only for scoring and post-prediction diagnostics.

With one night per condition and two leads, h_i is exactly identified and has no residual degrees of freedom, so a single subject's h_i cannot be separated from that subject's night noise. Report it only as an across-subject variance decomposition — the spread of h_i relative to the spread of d_i — never as a per-subject estimate of interaction.

### Blinded paired task

For each excluded subject construct FF, PP, FP and PF views, where letters index placebo and treatment leads **inside the evaluator only**. Shuffle presentation independently using recorded random seeds. Strip condition, chronology, original filenames and assignment names. Give a scorer only the two feature vectors and their lead IDs. Score each view independently.

- Raw rule selects the night with larger dot product with M.
- Corrected rule first subtracts l D from each night vector and applies the same score. For equal leads the subtraction must cancel.
- When M is zero or scores tie within numerical tolerance, award half credit. Report missing data separately. Do not infer treatment from the lead or position.

Average FF and PP correctness within subject for same-lead accuracy. Average FP and PF for switched accuracy. Report the same-minus-switched gap and corrected-minus-raw switched gain. Compare like-for-like subjects across representations. Show both assignment directions separately to catch shortcuts.

**Deliver** one row per discovery subject per method, a paired accuracy plot, a geometry plot of individual alignment values and a compact table of gap and gain. Show denominators and missingness. Resample whole subjects with all their views together for 2,000 paired bootstrap draws, seed 41. Report 2.5th and 97.5th percentiles as descriptive variability of fixed out-of-fold scores. Overlapping training sets and selection uncertainty limit inference. Include a sensitivity check dropping each subject's score in turn. Avoid significance claims.

**Optional only if time permits.** Repeat within N2 only, which every telemetry night supports comfortably. Compare the same subjects under both masks. Flag changes as exploratory. Stage composition itself reflects treatment, so an N2-only result is not a cleaner version of the all-stage result — it answers a different question. Do not fit an elaborate correction or sweep encoders.

## 1D | Decide what 02 should contain

### Kickoff

> Read the 1A, 1B, geometry-gate and 1C artifacts. Write a one-page decision memo with actual denominators, estimates, uncertainty, a counterexample and the simplest plausible explanation. Recommend one target, a minimal tool list and a fixed baseline. Identify what evidence might reverse the recommendation. Update the log and wait for me. Do not draft 02 or open the final set.

| Discovery pattern | Recommendation for 02 |
|---|---|
| Same-lead performance looks promising, switching hurts, correction helps across subjects | Keep medication task. Provide paired cohort selection, contrast estimation, vector arithmetic and subject resampling. Compare with the fixed offset rule. |
| Offset fails and shift varies by stage or condition | Investigate a specific interaction with enough paired support. Add stratification only if the data support it. |
| Lead shift dominates the treatment shift, or the two are nearly parallel | The empirical problem is the lead shift itself, not medication transfer. Reframe around characterizing and correcting it, and say plainly that the medication task is not recoverable at this sample size. |
| Lead-aware and lead-blind encoders behave differently | That difference is the most agent-relevant finding available. Make representation choice an explicit object of investigation in 02. |
| Spectra transfer better than embeddings | Expected, given the band–drug alignment. Keep spectra as the primary comparator and ask whether representations add any incremental evidence over it. |
| Little switch penalty or a trivial rule solves the task | Report the simple result. Require an unresolved failure before adding agent complexity. |
| Both representations are inconclusive even with matching leads | Check labels, pairing and controls. Recommend the SC fallback if there is no practical treatment evaluation. A weak pilot cannot prove no drug effect. |
| Conclusions hinge on one subject or controls fail | Mark unresolved. Fix the smallest identified issue before expanding scope. |

Do not select a route from a single accuracy threshold. Use direction, consistency, uncertainty and cost. State which operations let the agent test competing hypotheses and which would simply give it the answer.

### Fallback contract if approved

Use SC discovery pairs only. Observe F on night one and P on night two. Predict the F-to-F change with F on night two hidden. Compare the raw P2 minus F1 with P2 minus D minus F1, where D is the average P-minus-F offset estimated on other subjects. Include a zero-change baseline. The evaluator computes RMSE per feature against F2 minus F1 in training-standardized coordinates, then averages across subjects. Reverse leads as a sensitivity check, changing the offset sign. Check if a stable average lead difference already solves the reconstruction. The target includes measurement error and says nothing about medication.

### Optional independent review prompt

> In a fresh context, review the discovery code, split checks and memo read-only. Trace one pair through fitting and scoring. Look for hidden lead mixing, label shortcuts, dependence between views, circular evaluation and simpler alternatives. Rank issues by their impact on the decision for 02. Do not inspect final participants.
