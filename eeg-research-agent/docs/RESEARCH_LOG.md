# Research log

**Current status** • 1A and 1B complete. Cohort downloaded and checksum-verified (22 subjects, 44 nights); split frozen at digest `9fddb911…`, 6 reserved / 16 discovery; per-lead night vectors built for LaBraM, CBraMod and the spectral comparator; all 9 lead-isolation checks pass (`results/20261224T191045Z-1a-audit`). All 35 synthetic numerical controls pass (`results/20261224T200902Z-1b-controls`). 110 tests pass, ruff clean. **No analysis has been performed** — no contrast, geometry or accuracy number from real recordings exists yet.

**Next action** • The geometry gate, using the kickoff in [01](01_DATA_AND_FEASIBILITY.md#geometry-gate--is-the-blinded-evaluation-worth-building): on discovery subjects only, compute `D`, `M`, `‖D‖/‖M‖` and `cos(D,M)` per representation with a leave-one-subject-out spread, then stop for the user's build/no-build decision on 1C. The store-to-label join it depends on is already built and tested (below).

Append one short entry per run or decision, including failures. Link machine-readable artifacts instead of copying large tables here. Keep participant identifiers and secrets out of this file. To avoid bloat, periodically scan for redundancies and any info that is not relevant for future decisions.

## Entry template

- Date, phase, run ID and owner
- Question and expected observation before running
- Command, commit, environment and manifest link
- Cohort, split digest, eligible subjects, exclusions and prior exposure
- Control checks and any deviations from plan
- Observations with denominators, paired estimates, uncertainty and artifact links
- Interpretation, strongest alternative explanation and one counterexample
- Decision, who made it, what remains sealed and next action

## 2026-12-24 • Phase 01 scoping • read-only exploration • owner: user + coding assistant

**Question.** Does the sibling infrastructure support a per-lead medication-transfer experiment, and are the research plan's premises accurate?

**Method.** Read-only inspection of `eeg-embedding-explorer` and `simple-tool-use`, plus in-memory probes against the local data and weights. No files written, nothing cached.

**Premises checked.**

| Premise | Outcome |
|---|---|
| 22 ST subjects, 44 nights, treatment independently recorded | Confirmed. Roster skips 03 and 23; ST-02 night 1 is temazepam, so night order genuinely varies. |
| Sibling caches may preserve each derivation | **False.** Both leads enter one forward pass and are mean-pooled over the channel axis. Caches are joint-lead and unusable for this experiment. Per-lead features must be rebuilt. |
| Prefer BENDR as the frozen encoder | **False.** FPZ is not among the 19 channels its checkpoint accepts. Fpz-Cz alone raises `ValueError`; with both leads supplied its output is unchanged from Pz-Oz alone. BENDR cannot participate in a lead comparison. |
| Local data covers the cohort | **False.** 8 of 22 ST subjects on disk (16 of 44 nights). Applying the 6-subject reservation to local data would have left 2 discovery subjects. |
| Sibling is usable as a local package dependency | **False.** It sets `[tool.uv] package = false` and is not installable. |
| Minimum 30 valid shared epochs per night | Non-binding. Every ST night has 800–1100 scored epochs (N2 alone 353–622). No night will be excluded. |
| Compute may constrain the phase | **False.** ~3 ms/epoch (LaBraM), ~4 ms/epoch (CBraMod), ~2.3 s per EDF load. Full cohort, both leads, both encoders ≈ 12 min. |

**Also observed.** LaBraM carries trained position embeddings for both FPZ and PZ and therefore represents lead identity; CBraMod learns channel positions convolutionally with no name lookup and cannot. The fixed spectral bands align closely with temazepam's known signature (reduced slow-wave activity, enhanced spindles, increased beta), so the comparator is expected to be strong on a matched lead.

**Decisions (user).**

1. Download all 22 ST subjects; defer the SC split, since a 78-subject rule cannot be executed against a 10-subject partial download.
2. Keep 6 subjects reserved, 16 discovery.
3. LaBraM + CBraMod + spectra; BENDR excluded on the evidence above. This exceeds the "one local frozen encoder" engineering boundary in CLAUDE.md by one encoder, approved on the grounds that the lead-aware / lead-blind contrast is nearly free and directly on-question.
4. Split environments — extraction in the sibling's, analysis in this project's own. No sibling modified.

**Methodological changes.** A geometry gate (‖D‖/‖M‖ and cos(D,M)) now sits between 1B and 1C as a go/no-go for building the blinded evaluator. Lead isolation is proven by a perturb-the-other-lead determinism test rather than a cache audit. The opaque-ID access layer moved to 03, where the API agent first exists. `max` and subject-grain pooling dropped.

**Strongest alternative explanation to watch.** If the geometry gate shows `‖D‖ ≫ ‖M‖`, near-chance cross-lead accuracy in 1C would reflect the size of the lead shift rather than anything about medication, and must not be reported as a medication-transfer result.

**Remains sealed.** Nothing yet — the split is not locked until 1A.

**Next action.** 1A: download, verify checksums, lock the split, build per-lead features, run the isolation test.

## 2026-12-24 • 1A • data acquisition, frozen split, scaffold • owner: coding assistant

**Question.** Is the telemetry cohort complete and correctly paired, and can the split be frozen before any outcome is computed?

**Commands.**

```
# download (sibling data tree, read-only thereafter)
cd eeg-embedding-explorer/data/sleep-edfx
wget -r -np -nH --cut-dirs=3 -nc -A 'ST7*.edf' \
  https://physionet.org/files/sleep-edfx/1.0.0/sleep-telemetry/
grep 'sleep-telemetry' SHA256SUMS.txt | sed 's/ /  /' | shasum -a 256 -c
```

**Observations.**

- 88 telemetry files fetched (44 PSG + 44 hypnogram), 1.1 GB. **All 88 checksums OK, zero failures.**
- Roster reconciles exactly: 44 nights, 22 subjects, every subject has exactly 2 nights, no duplicate record ids.
- Every night has a condition. Balance is 22 placebo / 22 temazepam.
- Temazepam falls on night 1 for 10 subjects and night 2 for 12, so **night order carries almost no information** and cannot act as a shortcut. This also confirms the loader reads the assignment per subject rather than assuming an order.
- Cassette coverage unchanged at 10 of 78 subjects; no SC split frozen, per the deferred fallback decision.

**Split frozen** before any feature was computed. Digest `9fddb911…`, 6 reserved / 16 discovery. Verified to reload and to be independent of input ordering. Stored locally in `splits/`, not committed.

**Correction made during implementation.** The first version of `read_split` verified only the digest, which commits to the roster and the reserved count — both of which survive a subject being moved across the split boundary. A tampered file would have loaded silently. `read_split` now re-derives the assignment and compares it element-by-element; tests cover both the swap and the drop case.

**Scope note on the isolation test.** Because the production path slices one derivation out *before* the encoder runs, the perturbation test proves the **pipeline wiring** isolates leads, not that an encoder is internally single-lead. That is the mistake actually worth guarding (wrong axis, wrong index, full array handed to an adapter). A companion check, `check_leads_differ`, catches the inverse failure of reading one derivation twice, which would pass isolation while making the study vacuous. Both are reported per representation.

**Code.** `src/leadshift/` — `roster`, `features`, `extract`, `isolation`, `runio`; `experiments/run_1a_audit.py`; 34 tests passing, ruff clean. Script import path verified under the sibling's interpreter.

**Next action.** Run the feature build (below).

## 2026-12-24 • 1A • feature build and lead-isolation audit • run `20261224T184632Z-1a-audit` • owner: user

**Command.**

```
PYTHONPATH=src:../eeg-embedding-explorer/src \
  uv --project ../eeg-embedding-explorer run python experiments/run_1a_audit.py
```

Commit `3ccef77`, tree dirty (1A code uncommitted at run time). Artifacts: `results/20261224T184632Z-1a-audit/`.

**Expected before running.** All six isolation checks identical; F and P materially different; every night far above any usable-epoch floor.

**Lead isolation — all 9 checks pass.** Corrupting the other derivation leaves every representation bitwise identical (max |diff| exactly 0.0 for LaBraM, CBraMod and spectral, both leads). The complement also passes: F and P differ materially in all three representations (relative max |diff| 0.21 LaBraM, 0.53 CBraMod, 0.13 spectral), and across all 44 nights there is **not one** night where the F and P vectors coincide. The per-lead path is sound in both directions.

**Coverage — 44 nights, 22 subjects, nothing excluded.**

| Set | Nights | Subjects | Eligible epochs (min / median / max) |
|---|---|---|---|
| Discovery | 32 | 16 | 489 / 892 / 1020 |
| Reserved | 12 | 6 | 777 / 861 / 994 |

42,471 epochs scored, 38,268 eligible after dropping wake. **Zero non-finite epochs dropped** across every representation and lead. No night falls below 489 eligible epochs, confirming that the previously proposed 30-epoch floor was never going to bind. Stage totals: N2 19,851; REM 8,349; N3 6,415; N1 3,653; W 4,203 (excluded).

**Feature store.** 264 night vectors — 22 subjects × 2 nights × 2 leads × 3 representations. LaBraM and CBraMod 200-d, spectral 5-d; all finite, all keys well formed.

**Timing.** 261 s total (~4.4 min), of which ~256 s is forward passes. The design doc's earlier 12-minute estimate has been corrected.

**Defect found and fixed after the run.** `runio._git` applied `.strip()` to the whole `git status --porcelain` output, which ate the leading space of the first status line and truncated the first dirty path by one character — visible in this run's manifest as `eg-research-agent/docs/00_RESEARCH_PLAN.md`. Provenance display only; no effect on any feature or result. Fixed to strip trailing newlines alone, with a regression test. **This run's manifest retains the truncated path**, which is left uncorrected because manifests are a record of what happened.

**Interpretation.** 1A establishes that the comparison can be constructed, and nothing more. Lead isolation and clean coverage are preconditions, not evidence about medication or transfer. Nothing here speaks to the research question.

**Strongest alternative explanation to watch.** The isolation test proves the *wiring* isolates leads, not that an encoder is internally single-lead — the slice removes the other derivation before the encoder runs. A frozen encoder could still represent F and P near-identically for reasons unrelated to scalp position; the F-vs-P magnitudes above show the representations differ, but not that they differ *meaningfully*. The geometry gate is what tests that.

**Remains sealed.** The 6 reserved subjects. Their features exist (structural completeness was checked across the whole roster) but only counts are reported, and no reserved outcome has been inspected.

**Next action.** Independent review of the 1A code, then re-run before 1B.

## 2026-12-24 • 1A • independent review and corrections • owner: coding assistant

**Method.** Independent read-only review of the 1A implementation against these documents, in a separate context. An initial attempt was stopped by model safeguards that read the sleep-medication framing as biology research; re-run successfully after stating the signal-processing scope explicitly.

**Confirmed.** The reviewer traced the per-lead path and found the data genuinely single-lead end to end. The features produced by the first run are correct; the defects below concern the *guards* and the *provenance*, not the stored numbers.

**Corrected.**

| Defect | Consequence if unfixed |
|---|---|
| The isolation audit called a copy of the per-lead path defined inside the script, not the production code | A slicing bug in `night_vectors` — full array to an adapter, wrong axis, wrong index — would corrupt every stored vector while the audit still reported PASS and the manifest recorded `lead_isolation_all_passed: true`. Now a single `extract.lead_features` serves both, so the audit cannot diverge from the build. |
| Lead names indexed the channel axis positionally with nothing asserting the mapping | If the sibling ever reordered `EEG_CHANNELS`, every F vector would hold Pz-Oz and LaBraM would be told the wrong electrode. **Neither isolation check can detect this** — both derive their index from the same constant, and `check_leads_differ` only requires inequality. Now asserted on every run, with tests. |
| Eligibility mask was computed per representation, contradicting three docstrings and the spec | One encoder's non-finite epoch would drop that epoch from only its own vector, so F and P would average different physical windows and the difference would enter `D` as an artefact. Now one mask shared across all representations and both leads. No effect on the completed run: zero non-finite epochs occurred. |
| `RECORD_LIMIT` wrote to the real store paths | A two-record smoke check silently overwrote the 44-night feature store and condition key, leaving a truncated store behind a manifest claiming 44 records. Limited runs are now labelled `1a-smoke` and write to a separate scratch path. |
| Empty isolation frame raised `KeyError` after all work completed | Verified fixed: a 4-record smoke run now exits with an explicit message. |
| Preprocessing constants hardcoded as literals in the manifest | The manifest could assert a preprocessing that did not happen. Now read from the loader's own constants. |
| Manifest recorded no library or sibling versions | A result could not be tied to the code that produced it. Now records torch/mne/braindecode/scipy/numpy/pandas versions, the sibling commit, encoder facts from the registry, and the split file hash. EDF hashes deliberately omitted: integrity is established upstream against PhysioNet's `SHA256SUMS`, which is stronger than a hash computed here. |
| `extract.py` had no tests; Welch window/overlap/detrend were unpinned | Both now covered. Mutation-checked: reverting the shared mask, ignoring the lead, and setting overlap to 0 each fail a specific test. |

**Decisions (user).** Store stays at night grain and the spec was corrected to match, since re-extraction costs ~4 minutes and epoch grain would add ~138 MB and an index to maintain. Split protection stays as one explicit `assert_discovery` line per analysis script rather than enforcement inside the reader, consistent with deferring real access control to 03; the convention is now written into 1A. Provenance limited to versions and the sibling commit.

**Not adopted.** Epoch-grain persistence and reader-level split enforcement, per the above.

**Verification.** 60 tests pass, ruff clean. Two smoke runs (`20261224T190659Z-1a-smoke`, `20261224T190800Z-1a-smoke`) exercise the corrected script against real recordings, including the guard firing when no discovery subject is reached. Isolation passes through the production path for all six representation/lead combinations.

**Data-flow sketch dropped** (user decision). The README, run manifest and log already record the path from EDF to night vector, nothing downstream depends on a separate diagram, and a short prose description belongs in the final report. The 1A deliverable list in [01](01_DATA_AND_FEASIBILITY.md) has been updated so the spec no longer asks for it.

**Next action.** Re-run 1A on the corrected code so the stored artifacts and manifest match reviewed code, then 1B.

## 2026-12-24 • 1B • numerical primitives and synthetic controls • owner: coding assistant

**Question.** Does the contrast arithmetic recover planted quantities, report undefined ones as missing, and refuse broken input — before any of it touches a recording?

**Built.** Three modules and one script, all synthetic-only and runnable in this project's own environment.

| Module | Contents |
|---|---|
| `src/leadshift/contrasts.py` | `(subject, condition, lead)` pairing with explicit rejection, leave-one-subject-out folds, fold-local standardization, the `d`/`m`/`h` contrasts, mean shifts, cosine and projection with missing-value reasons, the geometry-gate summary |
| `src/leadshift/evaluate.py` | FF/PP/FP/PF view construction with shuffled presentation, the raw and corrected scoring rules, credit, and `run_loso`, the out-of-fold runner that 1C and the geometry gate both call |
| `src/leadshift/synthetic.py` | The generator `x(i,t,l) = b_i + t a u + l c v + n_it + e_itl`, which knows the truth the estimators are not given |
| `experiments/run_1b_controls.py` | 35 controls: 21 deterministic identities, 9 rejection checks, 5 null bands |

**Deviations from the plan in [01](01_DATA_AND_FEASIBILITY.md#1b--do-the-computations-behave), all exploratory and documented there.**

1. *The null band is derived, not fixed.* A subject's four views are strongly correlated — measured agreement between FF and the other views is 68–76% under the null — so a seed's accuracy carries an across-seed SD of about 0.07, not the ~0.03 its 256 views would suggest. The spec's implicit fixed band would have produced false alarms. Each null quantity is now banded at three standard errors of its own observed spread, with the spread printed in the table.
2. *Order leakage is proven, not inspected.* Credit cannot depend on presentation order: the signed score is antisymmetric in the two nights and the correct answer swaps with them, so credit reduces to `1{M·c_i > 0}` either way. Comparing two noisy accuracies would have been a weak test of a strong identity. The control now reverses every view and requires bitwise-identical credit. The accuracy difference is still reported, descriptively.
3. *Broken pairing has a stated policy.* Duplicate keys are always fatal, including when dropping is permitted — two vectors claiming one cell is ambiguity, not incompleteness. An incomplete grid or non-finite vector drops the whole subject with a logged exclusion, never the single cell.
4. *`h_i` is structurally unexposed.* `run_loso` returns no per-subject interaction term at all; the caller must obtain it as an across-subject spread, which is the only admissible reading given it is exactly identified per subject.

**Verification.** 110 tests pass (50 new), ruff clean. The script was dry-verified with its writes redirected to a scratch directory so the recorded run would be the user's; the recorded run follows below and reproduced those numbers exactly.

**Interpretation.** Synthetic success validates arithmetic only. Nothing here says anything about EEG, electrodes or medication, and the `a=1, c=2` setting exercises the estimators in a plausible regime rather than calibrating them — the geometry gate is what measures the real ratio.

**Strongest alternative explanation to watch.** Every control is run against a generator that matches the estimators' additive model exactly. Real data can break that model in ways no synthetic check here can detect: a lead shift that varies with condition or stage, multiplicative rather than additive effects, or a treatment direction that is not shared across subjects. The 1C interaction spread and the per-subject `cos(m_i, M)` are the first measurements that can expose it.

**Remains sealed.** The 6 reserved subjects. 1B reads no feature store and no split file, so no subject of either kind was touched.

**Next action.** Run `experiments/run_1b_controls.py` and append the run entry.

## 2026-12-24 • 1B • numerical controls • run `20261224T200902Z-1b-controls` • owner: user

**Command.**

```
uv run python experiments/run_1b_controls.py
```

Commit `57fc985`, tree dirty (1B code uncommitted at run time). Artifacts: `results/20261224T200902Z-1b-controls/` — `controls.parquet`, `null_seeds.parquet`, `manifest.json`.

**Expected before running.** All 21 deterministic identities at or below 1e-6; all 9 malformed inputs rejected; the five null quantities inside their 3-SE bands.

**Observed — 35/35 controls pass in 0.8 s.** Identical to the dry verification, confirming the script is deterministic end to end.

| Group | Result |
|---|---|
| Orthogonal effects (8) | `D` and `M` recovered exactly (`max abs diff 0`); the corrected cross-lead contrast at 4.4e-16; `‖D‖/‖M‖ = 2` and `cos(D,M) = 0` as planted; out-of-fold corrected accuracy 1.0 |
| cos(u,v) = 0.8 (3) | Projection retains exactly 0.6 of the treatment norm; the signed subtraction retains all of it |
| Parallel effects (4) | Projection erases the effect entirely; the raw rule scores **0.0** on PF views while the corrected rule scores 1.0 |
| Zero treatment, no noise (4) | `‖M‖ = 0`, corrected tie rate 1.0, accuracy exactly 0.5, `cos(D,M)` returned missing with a reason |
| Zero treatment, noise SD 0.5, 100 seeds (5) | Corrected 0.5068, raw 0.5050, same 0.5070, switched 0.5065 — each within one SE of chance (across-seed SD ≈ 0.07, SE ≈ 0.007, band 0.021) |
| Estimator guards (4) | Antisymmetry, same-lead cancellation (8.9e-16), order invariance and held-out invariance all exact |
| Broken pairing (7) | Duplicate keys fatal in both modes; missing lead and non-finite vector rejected, or the whole subject dropped with a logged exclusion; held-out id in a fit call and unknown training subject both rejected |

**Interpretation.** The arithmetic behaves. The two results worth carrying forward are not pass/fail but structural: the **two corrections are not interchangeable** — when the lead and treatment directions overlap, projecting the lead direction away costs `sqrt(1 - cos²)` of the effect while subtracting the signed offset costs nothing — and with `c > a` and parallel shifts the **raw rule is systematically wrong in one switch direction**, not merely noisy. Both make the geometry gate's `cos(D,M)` the decisive number for 1C.

**Strongest alternative explanation.** Every control runs against a generator that satisfies the estimators' additive model exactly, so passing cannot detect a lead shift that varies by condition or stage, a multiplicative effect, or a treatment direction that differs across subjects. The null sits ~0.006 above chance across all five quantities, which is within one standard error and tracks a single shared draw of cohorts rather than five independent signals — not evidence of leakage, but the quantity to re-check if 1C's null-like comparisons also sit high.

**Counterexample to the reassurance.** The parallel case passes its controls *by confirming the method fails*. A green control table is not evidence the approach works on real data; it is evidence the code computes what it claims.

**Remains sealed.** The 6 reserved subjects. 1B opened no recording, feature store or split file.

**Decision.** 1B closed, no deviations from the implemented plan. Proceed to the geometry gate.

**Next action.** Geometry gate on discovery subjects only: `D`, `M`, `‖D‖/‖M‖`, `cos(D,M)` and a leave-one-subject-out spread for each of the three representations, then stop for the user's decision on whether to build 1C.

## 2026-12-24 • pre-gate • the condition join • owner: coding assistant

**Why.** 1B builds its own key frame, so the seam between the feature store and the treatment labels was the one untested step on the path to a number. It is also the step where an error is invisible: a drug night filed as placebo inverts every contrast, and no 1B control and no 1C accuracy could reveal it.

**Built.** `features.read_condition_key` and `features.read_paired_frame`. The label is attached by an explicit `(subject, night)` lookup rather than a join, so the frame cannot be reordered away from its row-aligned vectors, and a night missing from the key raises instead of becoming null. The key itself must give every subject exactly one placebo and one temazepam night; anything else blocks the treatment analysis rather than being averaged over.

**Tested.** Seven tests. The load-bearing one fixes a two-subject cohort whose treatment nights run in opposite chronological order and asserts that each vector lands at the condition index, never the night index. One test pins the real key read-only — ST-02 night 1 is temazepam, 22 subjects, 22/22 balance — and reads no feature vector, so it inspects no subject's outcome, reserved or discovery. It skips where 1A has not been run.

**Mutation-checked.** Deriving the condition from night order fails two tests; sorting the frame after reading, which silently breaks alignment with the vectors, fails the placement test. 117 tests pass, ruff clean.

**Next action.** The geometry gate.

## Phase 01 handoff to the user

Copy this block at the end of 1D and fill it in.

| Decision input | Evidence |
|---|---|
| Which leads, nights and features are usable? | Pending |
| Do synthetic controls and isolation tests pass? | Pending |
| How large is the lead shift relative to the treatment shift, and are they parallel? | Pending |
| Does switching leads hurt compared with matching them? | Pending |
| Does correction help and does the answer depend on representation? | Pending |
| Which observation most challenges the interpretation? | Pending |
| Proposed task, baseline and smallest useful tool set for 02 | Pending |
| The user's decision and rationale | Awaiting review |
