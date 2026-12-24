# 00 | Can an agent find a medication signature that survives an EEG lead change?

## Returning to this project

We have a candidate data source, two simultaneously measured EEG derivations and a sibling project with cached features. We have yet to establish that the cache preserves each derivation or that a medication-associated difference transfers across people.

**00 sets the test.** Can a method developed on other subjects identify which of two nights involved temazepam when the available EEG derivation changes between nights?

**01 gets the first evidence.** Verify separate, aligned features. Then compare the same subject's performance with the derivation held fixed versus switched. Check whether a simple correction learned from other subjects helps. Run the same comparison using conventional spectra.

**The decision before 02** is which empirical problem merits an agent's attention. A repeatable lead effect motivates paired contrasts. Stage-dependent failures motivate stratification. A weak intervention signal may justify switching to the repeat-night task. If a simple baseline solves the problem, report that and reconsider the need for an agent.

Start with the [kickoff prompt](01_DATA_AND_FEASIBILITY.md#kickoff). Check the [research log](RESEARCH_LOG.md) for the latest completed step.

## Why this task

Recent research in agent-driven clinical decision making (e.g., [MTBBench](https://jobs.ethz.ch/job/view/JOPG_ethz_u5aGbU2vplocHqdwkW)) motivates a broader question about reasoning over changing patient observations. EEG gives us a way to test one part of it. In our dataset, multiple signal derivations were recorded simultaneously. Thus, we can mask one and later check what an analysis inferred against an actual recording. This is a test of robustness to electrode location. It cannot establish transfer across hardware or predict disease progression.

The scientific question is how much medication-associated information remains recoverable under a change of derivation. The goal is to determine whether a research agent can devise a reproducible analysis that improves on straightforward baselines under the same information constraints. Later we can ask whether specialized representation tools add value.

## What counts as evidence

The [Sleep-EDF Expanded dataset](https://physionet.org/content/sleep-edfx/1.0.0/) describes 22 Sleep Telemetry participants with placebo and temazepam nights. Each night includes Fpz-Cz (F) and Pz-Oz (P). Verify actual usable counts. Medication assignment is independently recorded. Each condition occurs once per subject, so individual changes also include ordinary night differences. Anatomical differences between leads can carry real treatment information. Removing every lead effect could remove useful information.

For each unseen subject, hide condition labels and randomize night order independently of treatment. Give the method one derivation per night and the derivation names. Ask it to select the treatment night. Evaluate both cross-lead assignments and average within subject. Same-lead pairs provide a diagnostic reference. The evaluator runs each view separately without sharing observations or feedback. Both leads are represented during discovery. Claims concern new subject under a lead switch, not previously unseen lead types.

The primary score is mean subject-level cross-lead accuracy, with ties worth half and chance at 0.5. Report raw subject scores, matched differences versus fixed baselines and uncertainty. The same-minus-cross accuracy gap measures sensitivity to lead switching. Evaluate fixed spectral and embedding methods before attributing any improvement to agency. With few subjects, treat differences as pilot estimates. An imprecise null cannot establish equivalence.

## How the agent will work

The unit of investigation is a cohort. A direct API loop gives the agent labeled discovery data via predefined analysis tools. Ask it to propose competing explanations, choose a discriminating analysis, record the evidence and commit to a method. Keep the prompt neutral about our findings. The output is a validated recipe of approved operations with fit and predict steps. A separate evaluator refits on discovery subjects and applies the frozen recipe to blinded pairs. No free-form code execution in the first version.

Freeze the task, input schema, comparison methods, recipe, agent model and prompt, call budget, seeds and scoring rules before final evaluation. Record failed runs and invalid recipes. Never return final scores to a tuning loop. Separate evidence that a recipe worked from evidence that agents reliably discover it. One trajectory can demonstrate feasibility only.

## Implementation path

| Phase | Work | Decision |
|---|---|---|
| Step 1 | 01 audit, controls and discovery pilot | Choose target and minimum toolkit |
| Step 2 | 02 implement justified tools and baselines | Check that tools leave the inference to the agent |
| Step 3 | 03 run discovery investigations through a direct SDK | Review traces and freeze a reproducible recipe |
| Step 4 | 04 evaluate once and document results | State what changed, what failed and what remains uncertain |

Fallback uses Sleep Cassette repeat nights. Estimate the change on a fixed derivation when only the other derivation is observed on night two. Score against the hidden simultaneous recording. This tests reconstruction of measured change, which includes noise. Keep the two populations separate.

Leave multiple encoders, adaptive measurement requests, literature search, sandboxed Python and RL for later. Draft 02–04 only after the preceding findings justify their contents.
