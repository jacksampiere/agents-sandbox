"""Discovery investigations. Default is a local scripted session."""

import hashlib
import json
import time

from leadshift import PROJECT_ROOT, replay, runio, sandbox, sparse

LIVE = False
ARM = "B"
MODEL = "claude-sonnet-4-6"
RATES = {"claude-sonnet-4-6": (3, 15)}
BUDGET = 0.80
TURNS = 8
MAX_OUTPUT = 3000
SEED = 739102
EXPORT = None


class AgentFailure(Exception):
    """A completed attempt with no valid final submission."""


SPARSE_BRIEF = """You have paired overnight EEG recordings from two experimental conditions. Each subject contributed one control night and one intervention night. Both leads were measured simultaneously on each night.

Your primary goal is to identify the intervention night as accurately as possible in an unseen subject. Develop a reproducible prediction method. You have full nights for investigation and fitting. At prediction time you receive one 15-minute observation from each night, with a different lead on each night.

**Prior findings**

For each observation, a previous method averaged natural-log power in the 12–16 Hz band across retained sleep epochs and subtracted the corresponding average in the 4–8 Hz band. It predicted that the night with the higher score was the intervention night.

This rule uses no fitted parameters or lead-specific calibration. On the same 16 discovery subjects available to you, it achieved 100% switched-lead accuracy on full nights and approximately 75% on repeated 15-minute observations.

**Choosing your method**

You may retain, modify or abandon the previous method. Compare plausible alternatives on the same observations. Use prediction errors, including errors when leads change, to guide your choice. You do not need to beat the previous method to justify your submission.

Submit a runnable prediction procedure and a short scientific report. Give the evidence for your final choice, how it compared with the previous method, and the strongest limitation or counterevidence you found."""


def brief(arm, turns=TURNS, schedules=None):
    task = """You have paired overnight EEG recordings from two experimental conditions. Each subject contributed one control night and one intervention night. Both leads were measured simultaneously on each night. Develop a reproducible method for identifying the intervention night in an unseen subject when only one lead per night is available and the leads differ. Investigate how measurement configuration affects your method. Test competing explanations, report evidence that challenges your preferred approach, and state what the observations cannot establish."""
    if schedules:
        if arm not in ("A", "B"):
            raise ValueError("Investigation 02 has two arms")
        task = SPARSE_BRIEF
    text = f"""{task}
You have {turns} turns. Use execute_python to investigate. The penultimate turn is reserved for validation unless already validated. The final turn is reserved for submission. Submit a complete source string and short scientific report. Print concise aggregate evidence only. Do not print individual records or infer dataset or intervention identities. No external access. Use NumPy (np), scipy, pandas. State persists only for execute_python.
subjects is a list of 16 dicts. s['control' or 'intervention']['F' or 'P'] gives a recording dict. F=Fpz-Cz, P=Pz-Oz. Keys: lead ('F' or 'P'), eeg (n,3000) microvolts at 100 Hz, 0.3 Hz highpass, stage (n,) N1/N2/N3/REM, epoch (n,) 30s positions relative to first retained epoch with gaps, hz (201,), psd (n,201) Welch density in microvolts squared/Hz (4s Hann, half overlap), bands (n,5) natural log of integrated power using trapezoids, left inclusive, right exclusive, edges 0.5,4,8,12,16,25 Hz, floor 1e-12. Within-night epochs align. Stages and validity masks can use both leads."""
    if arm != "A":
        text += " z1 and z2 each hold (n,200) frozen pretrained EEG embeddings computed separately for each lead."
    if arm == "C":
        text += " Workbench only: import geometry for paired_mean_difference(a,b) over paired rows, cosine(a,b) for vectors (NaN for zero norm), decompose(x,direction) for parallel and residual components (zero direction returns zero,x)."
    if schedules:
        text += f"""
Training and workbench subjects contain full nights. Each prediction recording contains only retained epochs in one 15-minute elapsed interval. At prediction, epoch is relative to the interval start (0–29, gaps preserved). hz remains the frequency grid. Sampling uses corresponding relative positions across nights, stratified across centers at least 30 minutes from each end of the sleep span. If either interval is empty, the evaluator awards half credit without calling predict.
Up to two validations use the same {schedules["validation"]["draws"]} draws per subject. Submission uses a separate fixed schedule of {schedules["final"]["draws"]} draws per subject. Each draw tests both switch directions and both matching leads. Scores average draws and directions within each subject, then subjects equally. baseline_switched is the previous rule on identical windows and gain is your switched accuracy minus baseline_switched."""
    fitting = (
        "Fit once per fold. Return a pickleable state of built-in containers, scalars or NumPy arrays (128 MiB maximum). Each prediction runs in a fresh process with a copy of that state. Do not rely on fit setting globals."
        if schedules
        else "Independent refit for each comparison."
    )
    return (
        text
        + f"""
Submit standalone deterministic Python including imports. fit(training_subjects) receives 15 labeled subjects in this format and returns state. Fit all preprocessing there. predict(state,a,b) gets two unlabeled recording dicts in random order, one lead each. Return a finite signed number positive for a as intervention, negative for b, abs <=1e-12 ties. No file access or memorization. {fitting} Validation reports mean switched accuracy averaged within each excluded subject first, matched and directional diagnostics. This is exploratory discovery only. Use no workbench globals or helpers in submissions. 32 KB source maximum. Tool output capped at 4000 characters."""
    )


TOOLS = [
    {
        "name": n,
        "description": d,
        "input_schema": {
            "type": "object",
            "properties": {k: {"type": "string"} for k in keys},
            "required": keys,
            "additionalProperties": False,
        },
    }
    for n, d, keys in [
        ("execute_python", "Execute Python and print aggregate evidence.", ["code"]),
        ("validate", "Evaluate a complete method on discovery folds.", ["code"]),
        ("submit", "Freeze and independently replay the final method.", ["code", "report"]),
    ]
]


def scripted():
    source = (PROJECT_ROOT / "tests/reference_method.py").read_text()
    return [
        ("execute_python", {"code": "n=len(subjects); print(n)"}),
        (
            "execute_python",
            {"code": 'assert n==16; print(subjects[0]["control"]["F"]["bands"].shape[1])'},
        ),
        ("validate", {"code": source}),
        ("submit", {"code": source, "report": "Scripted reference only."}),
    ]


def run(live=LIVE, arm=ARM, *, run_id=None, config=None, prior_usd=0.0):
    batch = config is not None
    if batch != (run_id is not None):
        raise ValueError("Batch configuration and run ID must be supplied together")
    schedules = config.get("schedules") if batch else None
    turns = config["turns"] if batch else TURNS
    prompt = brief(arm, turns, schedules)
    budget = config["budget_usd"] if batch else BUDGET
    model = config["model"] if batch else MODEL
    seed = config["seed"] if batch else SEED
    export = config["export"] if batch else EXPORT
    folder = (
        runio.RUNS_ROOT / export
        if export
        else max(p.parent for p in runio.RUNS_ROOT.glob("*-discovery/manifest.json"))
    )
    if batch and (config["name"] == "investigation-02") != bool(schedules):
        raise ValueError("Unexpected evaluation protocol")
    aliases = replay.load_export(folder)
    image = sandbox.image_id()
    if batch and (
        image != config["image"]
        or runio.file_sha256(folder / "manifest.json") != config["data_sha256"]
        or prompt != config["prompts"][arm]
        or (
            schedules
            and any(
                runio.file_sha256(PROJECT_ROOT / name) != digest
                for name, digest in config["sources"].items()
            )
        )
        or runio.file_sha256(sandbox.BOOT / "runner.py") != config["sources"]["sandbox/runner.py"]
        or runio.file_sha256(sandbox.BOOT / "geometry.py")
        != config["sources"]["sandbox/geometry.py"]
    ):
        raise RuntimeError("Batch inputs changed during execution")
    rid = run_id or runio.new_run_id("development" if live else "mock")
    out = runio.run_dir(rid)
    print(out, flush=True)
    start = time.monotonic()
    meta = {
        "arm": arm,
        "development": not batch,
        "phase": 3 if batch else 2,
        "prior_usd": prior_usd,
        "model": model if live else "scripted",
        "image": image,
        "export": folder.name,
        "data_sha256": runio.file_sha256(folder / "manifest.json"),
        "seed": seed,
        "fit_seed": 123,
        "limits": {
            "turns": turns,
            "output": MAX_OUTPUT,
            "budget_usd": budget,
            "cpu": 1,
            "memory_gib": 2,
            "timeout_per_exchange": 45,
        },
        "estimated_usd": 0,
        "tools": TOOLS,
        "prompt": prompt,
        "status": "incomplete",
        "runner": runio.file_sha256(sandbox.BOOT / "runner.py"),
        "helpers": runio.file_sha256(sandbox.BOOT / "geometry.py") if arm == "C" else None,
        "tool_schema_bytes": len(json.dumps(TOOLS).encode()),
        "prompt_bytes": len(prompt.encode()),
        "source_hashes": {
            path.name: runio.file_sha256(path)
            for path in (
                PROJECT_ROOT / "experiments/investigate.py",
                PROJECT_ROOT / "src/leadshift/replay.py",
                PROJECT_ROOT / "src/leadshift/sandbox.py",
            )
        },
    }

    if schedules:
        meta["schedules"] = schedules
        for name in ("src/leadshift/sparse.py", "sandbox/fold.py"):
            meta["source_hashes"][(PROJECT_ROOT / name).name] = config["sources"][name]

    def log(**event):
        with (out / "trace.jsonl").open("a") as f:
            print(json.dumps(dict(elapsed=time.monotonic() - start, **event)), file=f)

    messages = [{"role": "user", "content": prompt}]
    try:
        if live:
            import anthropic

            client = anthropic.Anthropic(max_retries=0, timeout=120)
            meta["sdk"] = anthropic.__version__
            inp, output = RATES[model]
        else:
            script = scripted()
        checks = 0
        with sandbox.container(image, folder, arm, work=True) as exchange:
            if exchange() != "ready":
                raise RuntimeError("Workbench unavailable")
            for turn in range(turns):
                if live:
                    upper = (
                        len(
                            json.dumps(
                                [TOOLS, messages], default=lambda block: block.model_dump()
                            ).encode()
                        )
                        + 4096
                    )
                    reserve = (upper * inp + MAX_OUTPUT * output) / 1e6
                    if prior_usd + meta["estimated_usd"] + reserve > budget:
                        if prior_usd:
                            meta["status"] = "infrastructure_budget_limit"
                            raise RuntimeError("Remaining retry budget insufficient")
                        raise AgentFailure("Budget reached")
                    choice = {"type": "any", "disable_parallel_tool_use": True}
                    if turn == turns - 1 or (turn == turns - 2 and checks == 0):
                        choice.update(
                            type="tool", name="submit" if turn == turns - 1 else "validate"
                        )
                    log(turn=turn, choice=choice, reserve_usd=reserve)
                    response = client.messages.create(
                        model=model,
                        max_tokens=MAX_OUTPUT,
                        messages=messages,
                        tools=TOOLS,
                        tool_choice=choice,
                    )
                    u = response.usage
                    meta["estimated_usd"] += (u.input_tokens * inp + u.output_tokens * output) / 1e6
                    meta["returned_model"] = response.model
                    log(response=response.model_dump(mode="json"))
                    messages.append({"role": "assistant", "content": response.content})
                    calls = [b for b in response.content if b.type == "tool_use"]
                    if len(calls) != 1 or response.stop_reason != "tool_use":
                        raise AgentFailure("Expected one complete tool call")
                    call = calls[0]
                    action, args = call.name, call.input
                else:
                    action, args = script[turn]
                log(action=action, args=args)
                print(turn, action, flush=True)
                if (
                    not isinstance(args, dict)
                    or not isinstance(args.get("code"), str)
                    or (action == "submit" and not isinstance(args.get("report"), str))
                ):
                    raise AgentFailure("Malformed tool arguments")
                code = args["code"]
                if len(code.encode()) > 32000:
                    result = "Source exceeds limit"
                elif action == "execute_python":
                    try:
                        result = json.loads(
                            exchange((json.dumps(code) + "\n").encode(), limit=50000)
                        )
                    except (ValueError, RuntimeError, TimeoutError, BrokenPipeError) as exc:
                        raise AgentFailure("Workbench execution failed") from exc
                    if not isinstance(result, str):
                        raise AgentFailure("Invalid workbench output")
                    result = result[:4011]
                elif action in ("validate", "submit"):
                    final = action == "submit"
                    if final:
                        (out / "submission.py").write_text(code)
                        (out / "report.md").write_text(args["report"][:12000])
                        meta["submission_sha256"] = hashlib.sha256(code.encode()).hexdigest()
                    checks += int(not final)
                    if checks > 2 and not final:
                        result = "Validation limit reached. Submit your final method."
                    else:
                        try:
                            validate = sparse.validate if schedules else replay.validate
                            options = (
                                {"schedule": schedules["final" if final else "validation"]}
                                if schedules
                                else {}
                            )
                            scores = validate(
                                folder,
                                aliases,
                                arm,
                                code,
                                image,
                                out
                                / (
                                    "predictions.jsonl"
                                    if batch and final
                                    else f"{turn}-{action}.jsonl"
                                ),
                                seed,
                                **options,
                            )
                            result = json.dumps(scores)
                        except replay.InvalidSubmission as exc:
                            log(failure=type(exc).__name__)
                            if final:
                                raise AgentFailure("Invalid submission") from exc
                            result = "Replay failed. Check fit, predict and finite scalar output in the workbench."
                        if final:
                            log(scores=scores)
                            meta.update(status="complete", scores=scores)
                            print(scores, flush=True)
                            return out
                else:
                    raise AgentFailure("Invalid tool")
                log(result=result)
                if live:
                    messages.append(
                        {
                            "role": "user",
                            "content": [
                                {"type": "tool_result", "tool_use_id": call.id, "content": result}
                            ],
                        }
                    )
        raise AgentFailure("Turn budget exhausted")
    except AgentFailure as exc:
        meta.update(status="agent_failure", failure=str(exc))
        if not batch:
            raise
    except BaseException as exc:
        if meta["status"] != "infrastructure_budget_limit":
            meta["status"] = "infrastructure_failure"
        meta["failure"] = type(exc).__name__
        raise
    finally:
        meta["elapsed"] = time.monotonic() - start
        runio.write_manifest(rid, meta)


if __name__ == "__main__":
    run()
