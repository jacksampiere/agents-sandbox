[Start](../README.md) → **00 Research plan** → [01 Feasibility](01_FEASIBILITY.md) → [Findings](FINDINGS.md)

# Can an agent investigate a change in EEG?

Imagine two recordings from the same subject. The second looks different. The subject took a medication on one of the two nights, and the electrodes used to measure the signal changed too. What would convince you that a method can tell those changes apart?

We want to give an autonomous research agent this problem. It should formulate competing hypotheses, choose and execute analyses that distinguish them, and develop a reproducible method that works on subjects it has never seen.

## What might foundation models add?

A conventional analysis might describe how much power a signal contains in different frequency bands. A pretrained EEG encoder can instead describe the same recording with a vector of learned features. The **geometry** of those vectors describes how far recordings move and in which directions when something changes.

For example, the electrode change might move recordings in one direction while the medication difference points elsewhere. An agent that can measure those directions might discover when an apparent obstacle matters, or explain why a proposed correction fails.

Our second question is whether access to these measurements enables better scientific work than conventional signal processing and statistics alone. A useful investigation could conclude that simple spectra perform best. We would want to know whether the agent recognized this independently, supported its choice with evidence and checked for complementary information in the learned features.

## Why this experiment?

The two leads were recorded simultaneously. We can change which lead a method sees while holding the subject, night and time windows fixed. In discovery we can inspect both recordings to understand what changed. At prediction time the method gets one recording per night.

This lets us study a switch between two known EEG derivations in new subjects. It leaves open questions about unseen hardware, other medications and other populations. With one night per condition, ordinary night-to-night differences also contribute to each observed change.

## How the project progresses

| Phase | Question | Decision |
|---|---|---|
| **01 · Feasibility** | Is there a measurable signal, and where do simple methods struggle? | Identify a worthwhile investigation and credible baselines. |
| 02 · Tools and baselines | Which scientific operations let an agent test competing explanations? | Define fair tool comparisons and information limits. |
| 03 · Agent investigation | Can an agent use discovery evidence to develop a method? | Review its reasoning and freeze a reproducible procedure. |
| 04 · Evaluation | Does the procedure generalize, and what did access to representations add? | Report performance, failures and limits on the claims. |

Phase 1 identifies scientific questions worth investigating. Phase 2 asks which operations let an agent investigate them independently. Giving an agent our preferred diagnostic or conclusion as a ready-made tool could remove the very inference we want to study.

## What would count as evidence?

- **A useful method.** Compare the frozen procedure against fixed conventional and representation-based baselines on the same subjects under the same prediction constraints.
- **A useful investigation.** Examine whether the agent proposed alternatives, chose discriminating tests, responded to counterevidence and justified its final choice. A single successful trajectory establishes feasibility at most.
- **Added value from geometry.** Compare investigations with and without access to representation tools under comparable budgets and data access. Separate improvements due to the features themselves from improvements in how the agent used them.

The working design is a tool-based investigation on labeled discovery data. A separate evaluator would refit a validated procedure and score blinded pairs. Before final evaluation, freeze the methods, inputs, prompts, model, budgets, seeds and scoring rules. Retain failed attempts and invalid procedures. Keep final scores out of the development loop.

**Next** · [How the feasibility study works](01_FEASIBILITY.md)
