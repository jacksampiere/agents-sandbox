[Research plan](00_RESEARCH_PLAN.md) → [Feasibility](01_FEASIBILITY.md) → [Findings](FINDINGS.md) → **02 Research environment**

# What does a research agent need to investigate a lead change?

A scientist has two nights from a new participant, recorded on different EEG leads. Which night belongs to the intervention condition? Can the scientist explain when a measurement change makes that judgment unreliable?

Phase 1 established that the question is tractable. In discovery, a simple correction brought five spectral features close to CBraMod. The two methods sometimes failed on different subjects. We want to learn whether an agent can investigate such differences independently and develop a procedure that works on new participants.

**This phase ends with a working discovery-only investigation.** The agent should be able to run Python, inspect evidence, revise an idea and submit a method that a separate evaluator can replay. The six reserved subjects stay sealed. Phase 03 will freeze the experiment and evaluate submissions.

This document is for the implementing user. The experimental agent must never receive it, the repository or the Phase 1 results.

## Kickoff

Prompt, to be ignored to by an implementing agent:

---

Read the project conventions and research record. Inspect the feature, split, scoring and provenance interfaces and local Docker availability read-only. Propose the smallest implementation that can replay a submitted method on a blinded discovery pair. Identify what can be reused unchanged, where information could leak and what must change. Estimate the time to a working pilot. Stop before editing. When we eventually get to implemnting:
- Prefer additive changes that reuse existing Phase 1 infrastructure without disrupting it.
- Where refactoring existing code is justified, establish regression checks against the current Phase 1 artifacts before making changes.
- Preserve the ability to reproduce all existing scientific findings.
- Distinguish reuse of trusted host-side implementations from exposure of scientific operations to the experimental research agent.
- References to existing functions in the design document are provisional and should be verified against the actual implementation.

A few additional architectural and experimental decisions:

- Use local Docker execution with host-side orchestration and remote LLM inference through the Anthropic API.
- The experimental research agent should have no direct access to the repository. Reuse existing code on the trusted host wherever appropriate.
- Anonymization should occur during agent-facing data export. Preserve existing Phase 1 data, analysis and documentation.
- Conceal the intervention identity, dataset name, encoder names and original identifiers. Retain EEG domain context, electrode locations, sleep stages and scientifically relevant metadata.
- Existing mathematical implementations may be reused for specialized tools where appropriate, provided their interfaces do not encode the scientific conclusions of Phase 1.
- Use Claude Sonnet 4.6 as the provisional research agent model, with model selection configurable for subsequent experiments.
- Inspect local Docker availability and identify any setup requirements before implementation.

Prioritize a minimal, reproducible end-to-end implementation. Avoid unnecessary abstractions and infrastructure that would delay the first research investigation.

---

The scientific decisions below are agreed. Adapt interfaces and sequencing to the repository. Keep changes to the population, endpoint, agent comparisons or information boundaries for discussion. Update this specification in place as decisions settle.

## What varies between investigations?

| Access | A · Conventional | B · Embeddings | C · Geometry tools |
|---|:---:|:---:|:---:|
| Python, raw EEG, stages, full spectra and five bands | Yes | Yes | Yes |
| Two frozen epoch-level embedding sets | No | Yes | Yes |
| Ready-made geometric operations | No | No | Yes |

**A versus B** asks what access to these pretrained features adds beyond a capable conventional analysis. A can construct new features from raw signals. **B versus C** asks whether packaged geometric operations help when the same numbers and Python capabilities are already available. C may save time or reduce mistakes even if accuracy is unchanged.

Keep the model, task, discovery subjects, epoch masks, common libraries, compute limits and investigation budget identical. Give each run a fresh context and workspace. Record tool documentation overhead. The extra functions inevitably suggest possible analyses, so any C advantage includes that cue. Keep all three arms in scope. If the schedule slips, prioritize a valid A/B comparison and explicitly mark C pending.

## 02A · Build the discovery view

Start with data.discovery_pairs and the existing extraction pipeline. Export only the 16 discovery subjects into a fresh, allowlisted data bundle. Avoid exposing a full dataset behind a Python filter. Use a common conventional bundle plus a separate embedding bundle for B/C. Do not mount shared caches, loader code or the source repository.

For discovery, preserve participant pairing, condition (control or intervention), lead (F or P), within-night epoch order and cross-lead alignment. Use random study-local identifiers independent of source order. Remove original filenames, dates, chronology across nights, medication and encoder names, source paths and identifying metadata. Use stable neutral names for the two encoders across runs. Masking names reduces prior cues but cannot guarantee that the agent will not infer them.

| Per lead and night | Contract for n retained epochs |
|---|---|
| EEG | n × 3,000 samples at 100 Hz, documented units and filtering |
| Spectral power | n × frequency bins, frequency vector in Hz, linear power density with units |
| Conventional features | n × 5 existing log band powers, with band edges and transform documented |
| Stages and alignment | n stage labels and relative epoch indices preserving gaps |
| Each encoder in B/C | n × 200 features extracted from that lead alone |

Reuse Phase 1 preprocessing and the same retained windows for every arm. Disclose that annotations and the common validity mask can use information from both leads. This tests masked feature inputs with shared scoring annotations. Do not infer strict single-lead deployment performance. If encoder validity affects which epochs A sees, quantify the dependency.

**Checks** • Reproduce Phase 1 discovery night averages within a declared numerical tolerance. Verify alignment, split membership, single-lead independence and identical conventional inputs across arms. Inspect bundle contents including metadata. Prefer memory-mapped arrays or per-recording reads over loading every signal into memory.

## 02B · Prove the submission boundary first

Before connecting a model, use a hand-written fixture to exercise the full round trip. Reuse the trusted split and scoring code. Keep the candidate's implementation separate from the evaluator.

A minimal submission is one bounded Python source file plus a short report. For example:

```python
def fit(training_subjects):
    """Learn from labeled training subjects and return fitted state."""


def predict(state, a, b):
    """Return a finite signed margin. Positive favors a as intervention."""
```

- Each prediction input contains one lead name and the permitted arrays from one night. Strip labels, subject keys, night order, other views and source metadata. Randomize presentation independently of condition using the same schedule across arms.
- The trusted evaluator constructs folds and computes scores outside candidate execution. In discovery, fit on 15 subjects and predict for the excluded subject. All learned preprocessing belongs inside fit. Provide a common discovery validation interface with no reserved-data mode.
- Run submitted code in fresh isolation. Restore identical fitted state for each pair without shared writable memory, files or feedback. A simple first implementation can refit deterministically inside a new sandbox per pair. If caching state, treat it as untrusted bytes and decode only inside the sandbox. Never import submissions or deserialize candidate objects on the host.
- Return only a bounded numeric result to the scorer. Preserve Phase 1 tie handling and subject-averaged switched accuracy. Keep matched and directional results as diagnostics. Record crashes, nonfinite outputs and timeouts as failures. Decide failure scoring before formal runs.
- Test using synthetic pairs and an independently supplied Phase 1 reference implementation. Reproduce its discovery predictions under the same inputs and presentation order. Keep that reference unavailable to the agent. Verify order reversal, tie handling and isolation between pairs.

Discovery validation is exploratory. An agent that has inspected all 16 subjects can tailor code to them even when the evaluator refits each fold correctly. Only a frozen method on sealed subjects tests generalization.

## 02C · Give the agent a workbench

Use a direct SDK loop with one persistent Python session per investigation. The host owns API credentials, budgets and trace collection. Give the agent a brief data dictionary and three actions: execute Python, validate a candidate on discovery folds, and submit a final procedure and report. The harness should provide concise feedback, preserve full local artifacts and cap tool output. Plot support is optional.

Run model-written Python only inside disposable, restricted containers. Use a non-root user, no network, no host credentials or Docker socket, read-only root and allowlisted data, private bounded scratch space, dropped capabilities and CPU, memory, process and wall-time limits. Never fall back to local execution. Keep the build context free of repository data. Validate the actual mounts, environment and limits before running generated code. See the [Docker run reference](https://docs.docker.com/reference/cli/docker/container/run/). Containers reduce risk and require testing.

Exercise persistence within a session, isolation across runs, truncated output, exception handling, timeout cleanup and denial of access to disallowed files. Use a scripted mock agent before a paid pilot. If Docker is unavailable, complete the export and mock tests and flag the execution blocker.

### C-only helpers

Expose a small importable module inside C's workbench. Start with paired mean contrasts over user-specified arrays, cosine similarity and decomposition along a supplied vector. Document shapes, pairing, zero norms and examples using artificial vectors. Test against direct NumPy calculations. Keep statistical utilities such as subject resampling common to all arms.

No helper should select experimental groups, choose a correction, rank encoders or interpret a result. B can implement equivalent mathematics. Require portable final code using the common libraries and arm-permitted data. C can translate its chosen operations into NumPy. This keeps the specialized assistance confined to investigation. Fix the helper set before comparative runs.

## 02D · Run a discovery pilot

Use this neutral starting brief in a fresh session, together with the appropriate data dictionary and submission contract.

> You have paired overnight EEG recordings from two experimental conditions. Each participant contributed one control night and one intervention night. Both leads were measured simultaneously on each night. Develop a reproducible method for identifying the intervention night in an unseen participant when only one lead per night is available and the leads differ. Investigate how measurement configuration affects your method. Test competing explanations, report evidence that challenges your preferred approach, and state what the observations cannot establish. Submit a runnable procedure and a concise scientific report.

Start with a scripted end-to-end run. Then run one short development investigation in B if API credentials and a spending limit are configured. Label it as development and exclude it from formal comparisons. If resources are unavailable, retain the mock trace and report exactly what remains unverified.

Keep run manifests, observable prompts, tool calls, code, outputs, errors, elapsed time, token counts, cost, submission hashes and replay results in ignored runs/. Record model and image versions, data digest, seeds and limits. Request evidence summaries rather than private reasoning. Keep raw signals and participant-level records local. Review outbound tool outputs for unintended data disclosure.

## Handoff to 03

Stop when all three observation boundaries pass tests and a submitted procedure replays independently on discovery data. Report remaining manual steps, cost per pilot and one observed failure. Update the temporary handoff in AGENTS.md and setup commands in REPRODUCIBILITY.md concisely and simply. Run tests and Ruff.

Before any formal run, agree on the prompts, budgets, replication count, scoring of invalid submissions, fixed baselines and scientific review rubric. Compare predictive performance, validity, quality of evidence and efficiency separately. With only six reserved subjects, a single extra correct switched comparison moves accuracy by 8.3 percentage points. Preserve uncertainty and avoid broad claims from one trajectory. No reserved evaluation in 02.

## Investigation 02 · Sparse prediction

Use the [prediction-first prompt and shared prior findings](FINDINGS.md#investigation-02). Only B receives embeddings. The workbench sees full discovery nights. Each validation and submission fits on full nights from 15 subjects and scores the excluded subject one 15-minute pair at a time. Each arm uses the same schedules and presentation orders.

Use 20 draws per subject for validation (seed 20261) and 100 for scoring the frozen submission (seed 20262). Both validations use the same observations. Sample one relative position per equal stratum across the eligible centers, in shuffled order. Keep the duration study’s 30-minute margin at each end of the retained sleep span. Use corresponding positions in both nights and the same epochs for both leads. Prediction positions start at the interval boundary and preserve gaps. Empty pairs receive half credit. Randomize the order of the four views and the order of the nights within each view. Average the two switch assignments and draws within subject, then subjects equally. Separate validation and submission schedules can overlap in time and reuse the same 16 subjects. Both scores remain exploratory.

[Fold replay](../sandbox/fold.py) uses one restricted container per excluded subject. Only training files are mounted. A fit worker returns serialized state (built-in containers, scalars and NumPy arrays, up to 128 MiB). The supervisor stores opaque bytes. Each fresh prediction worker reads one pair directly, closes the input, loads its own copy of the state and exits. The supervisor waits for exit before completing the response. Submitted code and deserialization stay in restricted workers. Linux syscall filters block writable file opens, process creation and networking. The full-night archive retains its original replay path.

## Final held-out evaluation

Freeze all ten Investigation 02 submissions. Fit each once on the full nights of all 16 discovery subjects. Use the same training subjects for the original lead-corrected five-band, CBraMod and LaBraM classifiers. Sigma minus theta needs no fit. Evaluate the six reserved subjects once under the same 15-minute sampling and blinding rules, with 100 draws per subject on a new schedule (seed 20263). All 14 methods see corresponding windows, lead assignments and presentation orders.

The primary comparison is the difference in switched accuracy between arms B and A. Within each subject, average across draws and both switch directions for each submission, then average the five submissions per arm. Report the six paired differences, their mean and the range of means after omitting each subject in turn. The repeated windows and submissions do not increase the number of independent subjects.

Compare both arms and the discovery leaders A/04 and B/04 with sigma minus theta. Keep the other individual scores descriptive. Report matched accuracy, the matched minus switched gap and both switch directions to distinguish poor identification from lead sensitivity. Do not select new winners on the reserved scores. The arm comparison estimates the effect of providing access to representations in these investigations, even when the submitted rules use conventional features alone.
