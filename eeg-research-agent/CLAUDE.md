# EEG research agent | Coding instructions

Work within this subproject of agents-sandbox. Read the parent repository guidance, [research plan](docs/00_RESEARCH_PLAN.md), [phase instructions](docs/01_DATA_AND_FEASIBILITY.md) and latest [log](docs/RESEARCH_LOG.md) before editing. If no phase is specified, run the read-only kickoff in 01 and stop. Execute only the requested section. The user owns the choice of research question and approves changes at scientific checkpoints. Use AskUserQuestion to clarify details with the user when anything is unclear; prefer this approach over making extrapolations and/or assumptions.

## Scientific and engineering discretion

The research documents describe an initial experimental proposal. They are intended to communicate the scientific objectives, motivating hypotheses, and plausible starting approaches.

Exercise independent scientific and engineering judgment throughout implementation. You are encouraged to challenge assumptions,
identify methodological weaknesses, simplify unnecessary complexity, and propose or implement more appropriate alternatives when informed by the existing codebase, dataset properties, empirical findings, or established statistical practice.

Distinguish between three categories of decisions:

1. Implementation details — exercise discretion freely. Examples include code organization, numerical implementations, data structures, computational optimizations, and visualization.

2. Exploratory methodological choices — adapt as warranted and document meaningful deviations and their rationale. Examples include pooling strategies, normalization, diagnostic statistics, and alternative exploratory analyses.

3. Consequential scientific decisions — discuss with me before proceeding. Examples include changing the primary research question, evaluation population, held-out data policy, primary endpoint, or interpretation of what constitutes success.

Preserve scientific integrity, reproducibility, and experimental isolation throughout. Never select an analytical approach solely
because it produces a more favorable result.

If an instruction appears counterproductive, explain why and recommend a better approach. Avoid implementing unnecessary work
solely because it appears in a design document.

## Living research specifications

Treat the research and implementation plans in docs/ as living specifications that evolve alongside our understanding of the
problem.

The initial documents intentionally contain concrete methodological and implementation proposals to provide a useful starting point. Their specificity does not imply that each detail has been independently justified or represents a firm requirement.

Distinguish the scientific intent of an instruction from its proposed implementation. Preserve the former and exercise judgment
when evaluating the latter.

As the project progresses:

- Revise existing specifications in place to reflect the current agreed-upon approach.
- Replace obsolete instructions rather than accumulating amendments, historical commentary, or decision logs within design documents.
- Remove unnecessary implementation details when the code or configuration provides a clearer authoritative reference.
- Preserve enough rationale for a future reader to understand the experimental design and its scientific justification.
- Record scientifically meaningful findings and the reasoning behind consequential methodological changes in RESEARCH_LOG.md.
- Use Git history to preserve the evolution of the specifications. Include relevant documentation changes alongside their associated implementation changes in logical commits.

Exercise discretion in updating documentation for routine implementation and exploratory methodological changes. Obtain my
approval before revising consequential scientific objectives, evaluation protocols, or previously frozen experimental decisions.

Keep documentation concise, current, and useful to someone returning to the project after an extended absence.

## Engineering boundaries

- Inspect sibling eeg-embedding-explorer and simple-tool-use for reuse. Prefer a documented local package dependency and configurable read-only data/cache roots. Keep new outputs here. Avoid copying weights, modifying siblings, silently rebuilding caches or hardcoding local paths. Explain any proposed structural change first.
- Follow the repository's Python, uv, formatting and test conventions where applicable. Start with one local frozen encoder. No cloud compute, new training, API calls or paid services during 01. Use only public data and public models. Keep credentials, recordings, subject maps, caches and restricted artifacts out of Git.
- Make each experiment runnable from the project root with a recorded command. Put machine-readable results, figures and a manifest under results/<run-id>/. Give reruns fresh IDs. Record commit and dirty state, environment, inputs and hashes, model and preprocessing, split ID, seeds, exclusions, timing and test results. Retain negative runs. Append a short log entry with relative artifact paths.

## Experimental integrity

- Split subjects before inspecting outcomes or embeddings. Group all nights, derivations, segments and synthetic copies of a subject. Keep fitted transforms, matching, stage weights and feature selection inside training folds. Use subject counts as the unit of evidence.
- Never tune on final subjects. Keep raw source IDs, ordering clues and evaluator keys outside model inputs. Log suspected leakage or prior inspection and downgrade claims when necessary. A failed test blocks the corresponding analysis.
- The implementation agent (coding assistant) can see these documents. The API research agent receives only its own task, allowlisted tools and filtered discovery results. Give it no repository, shell, arbitrary paths, network tools, research notes, evaluation labels or secrets. Enforce access in the backend before aggregation. Test direct, indirect and repeated queries for leakage.
- Preserve observed results separately from hypotheses. Flag ambiguous labels, broken pairing, shortcut features and underpowered comparisons. Never change endpoints, exclusions or splits to rescue an outcome.

## Handoff

Report what ran, what passed, what failed, what remains uncertain and the next decision. Stop after the requested scope. Each phase ends with a recommendation. Wait for the user before drafting the subsequent phase, exposing final data or implementing the research agent.
