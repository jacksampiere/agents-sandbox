# EEG research agent · project conventions

Read the parent [conventions](../CLAUDE.md), then follow the [README](README.md) through the [plan](docs/00_RESEARCH_PLAN.md), [study](docs/01_FEASIBILITY.md) and [findings](docs/FINDINGS.md). These are the current research record. The coding assistant works on the repository. The future experimental research agent must never receive these notes or their conclusions.

## Working agreements

- Work in this subproject. Use [reproduction commands](docs/REPRODUCIBILITY.md) and keep sibling code, data and weights read-only. No cloud, training, paid calls or agent runs in Phase 1.
- Preserve the frozen split. Use `data.discovery_pairs` for analysis. Limit reserved data to structural build checks and mechanical reproduction checks. Never inspect reserved outcomes, tune on them or expose labels, identifiers, chronology or other views to scorers.
- Fit on training subjects only. Keep all views together in resampling. Block affected analyses on failed checks. Keep recordings, maps, model weights and generated outputs out of Git. Retain historical and negative runs.
- Discuss changes to scientific questions, evaluation populations, endpoints, held-out policy and success criteria with the user before proceeding. Exercise judgment on engineering details. Keep future agent access confined to backend-filtered discovery tools.
- Keep the temporary handoff below brief and replace it as work changes. Remove it at project close and review the README, plan and findings for outdated progress language. Keep methodology in numbered documents, aggregate evidence and uncertainty in Findings, setup in Reproducibility and history in Git. Run tests and Ruff before handing off.

## Temporary handoff

The Phase 1 feature build and discovery geometry reproduced exactly after refactoring. Synthetic controls live in pytest. The six reserved subjects remain sealed for evaluation.

Await the user’s decision on [Phase 1C](docs/01_FEASIBILITY.md#planned-prediction-experiment-1c). No real pairs have been scored. Review the [discovery predictions](docs/FINDINGS.md#what-should-we-test-next). `evaluate.run_loso` already implements the two rules. Geometry passes `rules=()` to skip scoring. Remaining work is the discovery runner, paired summaries, uncertainty, plots and interpretation. Leave toolkit design open.
