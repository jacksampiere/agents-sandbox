# agents-sandbox

A collection of agentic engineering projects; each project lives in its own subdirectory.

## Claude Code configuration
`.claude/` contains repository-wide Claude Code configurations:
- `settings.json` + `hooks/`:
  - ruff format on Python file edits
  - bash safety checks (blocks destructive commands)
- `agents/`:
  - `code-reviewer.md`: sub-agent for code review
- `skills/`
  - `eda-report/`: skill for exploratory data analysis reports

## Projects

### eeg-research-agent
A controlled study testing whether autonomous LLM research agents can discover generalizable EEG signatures of a masked sleep medication (temazepam) across electrode-configuration shifts on Sleep-EDF Expanded, and whether access to frozen embeddings from pretrained encoders (LaBraM, CBraMod) helps. Agents iterate in a sandboxed Python/Docker environment and submit standalone `fit`/`predict` procedures evaluated on a held-out cohort with per-pair process isolation.

### eeg-embedding-explorer
A Streamlit dashboard for exploring embeddings from pretrained EEG foundation models (CBraMod, LaBraM, BENDR) on Sleep-EDF overnight recordings, colored by sleep stage, drug condition, age, and other labels at epoch, night, or subject level. Each model's input preparation and embedding extraction is checked against its original code, and PCA is always shown next to UMAP so apparent clusters aren't taken at face value.

### ml-experiment-explorer
Analyzes local ML experiment artifacts across a set of runs and produces a written report with recommended next steps. A deterministic extractor computes per-experiment signals (config diffs, convergence states, overfitting gaps), then passes compact summaries to an LLM that reasons across the full trajectory.

### phd-scout
*(standalone repo: [jacksampiere/phd-scout](https://github.com/jacksampiere/phd-scout))*
A scheduled agent that scrapes academic job boards, scores new listings against a private research profile with Claude, and emails a daily digest. It includes source-health reporting, retry-safe dedupe state, and a pipeline that is cheap to run and can be debugged one stage at a time.

### simple-tool-use
A lightweight implementation of the Anthropic tool use loop from scratch via the SDK. Demonstrates the full cycle of defining tools as JSON schemas, parsing tool calls from responses, executing them, and feeding results back to get a final answer.
