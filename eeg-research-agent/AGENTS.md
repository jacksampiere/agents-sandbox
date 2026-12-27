# EEG research agent · project conventions

Read the parent [conventions](../CLAUDE.md), then follow the [README](README.md) and the per-phase reports under `docs/` (`01-phase1.md` through `05-heldout-evaluation.md` and `appendix-geometry.md`). These are the current research record. The coding assistant works on the repository. The future experimental research agent must never receive these notes or their conclusions.

## Working agreements

- Work in this subproject. Use the reproduction commands in the per-phase reports under `docs/` and keep sibling code, data and weights read-only. No cloud, training, paid calls or agent runs in Phase 1.
- Preserve the frozen split. Use `data.discovery_pairs` for analysis. Limit reserved data to structural build checks and mechanical reproduction checks. Never inspect reserved outcomes, tune on them or expose labels, identifiers, chronology or other views to scorers.
- Fit on training subjects only. Keep all views together in resampling. Block affected analyses on failed checks. Keep recordings, maps, model weights and run directories out of Git. Keep original runs in ignored `runs/`. Reviewed public discovery results under `results/` may retain original dataset IDs in evaluator records. Preserve the original files byte for byte. Keep private mappings, credentials and reserved data out of Git. Retain historical and negative runs.
- Discuss changes to scientific questions, evaluation populations, endpoints, held-out policy and success criteria with the user before proceeding. Exercise judgment on engineering details. Keep future agent access confined to backend-filtered discovery tools.
- Keep responses concise. Lead with the most important results, blockers and next steps. Prioritize details that affect a decision or verification. Use “subjects” for the study cohort.
- Keep methodology, aggregate evidence, uncertainty, and reproduction steps in `README.md` and the per-phase reports under `docs/`, and history in Git. Run tests and Ruff before handing off.
