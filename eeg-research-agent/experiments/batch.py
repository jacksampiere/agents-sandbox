"""Sequential, resumable Phase 3 discovery investigations. Running this file uses the API."""

import fcntl
import json
import os
import random
import sys
from importlib.metadata import version
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]
from experiments import investigate
from leadshift import replay, runio, sandbox

NAME = "investigation-01"
# Preserve original run IDs and hashes for archived batches.
ARCHIVES = {"investigation-01": "phase3/01-sonnet46-16t"}
MODEL = "claude-sonnet-4-6"
TURNS = 16
BUDGET = 1.50
REPLICATES = 3
ORDER_SEED = 3101
EXPORT = "20261225T172051432949Z-discovery"
SCORES = ("switched", "matched", "intervention_on_F", "intervention_on_P")
USAGE = (
    "elapsed_s",
    "estimated_usd",
    "unconfirmed_usd",
    "input_tokens",
    "output_tokens",
    "turns",
    "execute_python",
    "validate",
    "submit",
)


def run_root(name):
    if not name.startswith("investigation-") or not name.removeprefix("investigation-").isdigit():
        raise ValueError("Use an investigation number, e.g. investigation-01")
    return runio.RUNS_ROOT / ARCHIVES.get(name, name)


def configuration():
    order = [f"{arm}/{i:02}" for arm in "ABC" for i in range(1, REPLICATES + 1)]
    random.Random(ORDER_SEED).shuffle(order)
    export = runio.RUNS_ROOT / EXPORT
    replay.load_export(export)
    files = [
        Path(__file__).resolve(),
        ROOT / "experiments/investigate.py",
        ROOT / "uv.lock",
        *sorted((ROOT / "src/leadshift").glob("*.py")),
        *sorted((ROOT / "sandbox").glob("*.py")),
        ROOT / "sandbox/Dockerfile",
    ]
    return {
        "name": NAME,
        "phase": 3,
        "replicates_per_arm": REPLICATES,
        "discovery_only": True,
        "validation_limit": 2,
        "fit_seed": 123,
        "model": MODEL,
        "sdk": version("anthropic"),
        "rates_per_million": list(investigate.RATES[MODEL]),
        "turns": TURNS,
        "max_output": investigate.MAX_OUTPUT,
        "budget_usd": BUDGET,
        "seed": investigate.SEED,
        "order_seed": ORDER_SEED,
        "order": order,
        "export": EXPORT,
        "data_sha256": runio.file_sha256(export / "manifest.json"),
        "image": sandbox.image_id(),
        "sources": {str(p.relative_to(ROOT)): runio.file_sha256(p) for p in files},
        "prompts": {arm: investigate.brief(arm, TURNS) for arm in "ABC"},
        "tools": investigate.TOOLS,
    }


def write_json(path, record):
    pending = path.with_suffix(".tmp")
    pending.write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    pending.replace(path)


def attempt(path, config):
    manifest = path / "manifest.json"
    try:
        meta = json.loads(manifest.read_text()) if manifest.exists() else {}
    except json.JSONDecodeError:
        # The process stopped while writing the final manifest. Keep the trace for billing.
        meta = {"status": "infrastructure_failure", "failure": "interrupted_manifest"}
    if meta.get("development") or meta.get("model", config["model"]) != config["model"]:
        raise ValueError("Non-experimental run in batch")
    row = {k: 0 for k in USAGE}
    row.update(
        status=meta.get("status", "infrastructure_failure"),
        failure=meta.get("failure", "" if meta else "interrupted"),
        submission_sha256=meta.get("submission_sha256", ""),
    )
    if row["status"] == "complete":
        row.update(meta["scores"])
    trace = path / "trace.jsonl"
    if trace.exists():
        for line in trace.read_bytes().splitlines(keepends=True):
            if not line.endswith(b"\n"):
                break  # a process can stop partway through a response
            event = json.loads(line)
            row["elapsed_s"] = event["elapsed"]
            if "reserve_usd" in event:
                row["unconfirmed_usd"] = event["reserve_usd"]
            if "response" in event:
                usage = event["response"]["usage"]
                row["unconfirmed_usd"] = 0
                row["turns"] += 1
                for key in ("input_tokens", "output_tokens"):
                    row[key] += usage[key]
            if event.get("action") in ("execute_python", "validate", "submit"):
                row[event["action"]] += 1
    row["elapsed_s"] = meta.get("elapsed", row["elapsed_s"])
    inp, out = config["rates_per_million"]
    row["estimated_usd"] = (row["input_tokens"] * inp + row["output_tokens"] * out) / 1e6
    return row


def aggregate(root, *, output=None):
    """Rebuild both CSVs from the configured slots and their retries."""
    output = root if output is None else output
    config = json.loads((root / "config.json").read_text())
    rows = []
    for slot in config["order"]:
        current = root / slot
        previous = sorted((root / "infrastructure" / slot).glob("attempt-*"))
        attempts = [attempt(p, config) for p in previous]
        if current.exists():
            attempts.append(attempt(current, config))
        arm, rep = slot.split("/")
        row = {
            "slot": slot,
            "arm": arm,
            "replicate": int(rep),
            "attempts": len(attempts),
            "status": "pending",
            **dict.fromkeys(SCORES),
            "failure": "",
            "submission_sha256": "",
        }
        if attempts:
            row.update(attempts[-1])
        row["infrastructure_failures"] = sum(
            a["status"].startswith("infrastructure") for a in attempts
        )
        for key in USAGE:
            row[key] = sum(a[key] for a in attempts)
        rows.append(row)
    frame = pd.DataFrame(rows)
    summaries = []
    for arm, group in frame.groupby("arm"):
        valid = group[group.status == "complete"]
        n = len(valid)
        perfect = int((valid.switched == 1).sum())
        summary = {
            "arm": arm,
            "planned": len(group),
            "complete": n,
            "agent_failures": sum(group.status == "agent_failure"),
            "infrastructure_failures": int(group.infrastructure_failures.sum()),
            "pending": sum(group.status == "pending"),
            "perfect_switched": perfect,
            "perfect_fraction_completed": perfect / n if n else None,
        }
        for key in SCORES:
            summary[key + "_mean"] = valid[key].mean() if n else None
            summary[key + "_sd"] = valid[key].std() if n > 1 else None
        summary.update({key: group[key].sum() for key in USAGE})
        summaries.append(summary)
    for name, table in [("investigations", frame), ("summary", pd.DataFrame(summaries))]:
        pending = output / f"{name}.tmp"
        table.to_csv(pending, index=False, float_format="%.9g")
        pending.replace(output / f"{name}.csv")
    return rows


def execute(root, config):
    frozen = root / "config.json"
    if not frozen.exists():
        if any(p.name != ".lock" for p in root.iterdir()):
            raise ValueError("Missing config in nonempty batch")
        write_json(frozen, config)
    if json.loads(frozen.read_text()) != config:
        raise ValueError(
            "Batch configuration changed. Restore the original or use a new batch name."
        )
    for row in aggregate(root):
        if row["status"] in ("complete", "agent_failure", "infrastructure_budget_limit"):
            continue
        slot = row["slot"]
        dest = root / slot
        prior = row["estimated_usd"] + row["unconfirmed_usd"]
        if dest.exists():
            archive = root / "infrastructure" / slot / f"attempt-{row['attempts']:02}"
            archive.parent.mkdir(parents=True, exist_ok=True)
            dest.rename(archive)
        dest.mkdir(parents=True)
        rid = str(dest.relative_to(runio.RUNS_ROOT))
        write_json(
            dest / "manifest.json",
            {"status": "infrastructure_failure", "failure": "interrupted", "run_id": rid},
        )
        try:
            investigate.run(live=True, arm=row["arm"], run_id=rid, config=config, prior_usd=prior)
        finally:
            aggregate(root)
    print(root / "summary.csv")


def main():
    root = run_root(NAME)
    if NAME in ARCHIVES:
        print(f"{NAME} is archived at {root}. Choose a new NAME for a paid batch.")
        return
    if not os.getenv("ANTHROPIC_API_KEY"):
        raise RuntimeError("Set ANTHROPIC_API_KEY before starting the paid batch")
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        execute(root, configuration())


if __name__ == "__main__":
    main()
