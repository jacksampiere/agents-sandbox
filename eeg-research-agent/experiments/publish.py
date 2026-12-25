"""Publish the latest reviewed discovery analyses together. Never copy full runs."""

import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from experiments.predict import plot_accuracy, plot_subjects
from leadshift import PROJECT_ROOT, data, runio


def latest(label, phase, split):
    manifests = runio.RUNS_ROOT.glob(f"*-{label}/manifest.json")
    path = max(manifests, default=None)
    if path is None:
        raise FileNotFoundError(f"No completed {label} run")
    run = path.parent
    print(f"Selected {run.name}")
    manifest = json.loads(path.read_text())
    if manifest["run_id"] != run.name or manifest["phase"] != phase:
        raise ValueError(f"Unexpected manifest in {run}")
    if manifest["split"] != {"digest": split.digest, "n_discovery": len(split.discovery)}:
        raise ValueError(f"Wrong discovery split in {run}")
    return run, manifest


def input_hashes(manifest):
    # Older manifests predate the move of local build artifacts to runs/.
    return {
        path.replace("results/", "runs/", 1) if path.startswith("results/") else path: digest
        for path, digest in manifest["inputs"]["sha256"].items()
    }


def main():
    split = data.read_split(data.SPLIT_PATH)
    geometry, g = latest("geometry", "geometry", split)
    prediction, p = latest("predict", "1c", split)
    hashes = input_hashes(g)
    if not hashes or hashes != input_hashes(p):
        raise ValueError("Geometry and prediction used different inputs")
    if p["exclusions"]:
        raise ValueError("Expected the complete discovery cohort")

    table = pd.read_parquet(geometry / "geometry.parquet")
    summary = pd.read_csv(
        prediction / "summary.csv",
        float_precision="round_trip",
        index_col=["representation", "rule", "metric"],
    )
    counts = pd.read_csv(prediction / "switch_counts.csv")
    scores = pd.read_csv(prediction / "subjects.csv")
    if set(scores.subject_id) != set(split.discovery):
        raise ValueError("Unexpected discovery subjects")
    scores["subject_id"] = scores.subject_id.rank(method="dense").astype(int)
    scores = scores.set_index(["representation", "rule", "subject_id"]).sort_index()

    provenance = {
        "split": g["split"],
        "input_sha256": hashes,
        "geometry": {k: g[k] for k in ("run_id", "seeds", "n_flips")},
        "prediction": {
            k: p[k]
            for k in ("run_id", "seeds", "bootstrap_draws", "rules", "standardize", "tie_tolerance")
        },
    }
    out = PROJECT_ROOT / "results"
    out.mkdir(exist_ok=True)
    # Finish rendering before replacing any reviewed files.
    with TemporaryDirectory(dir=out) as tmp:
        stage = Path(tmp)
        (stage / "geometry").mkdir()
        pred = stage / "prediction"
        pred.mkdir()
        table.to_csv(stage / "geometry/summary.csv", index=False)
        summary.to_csv(pred / "summary.csv")
        counts.to_csv(pred / "switch_counts.csv", index=False)
        plot_accuracy(summary, pred / "accuracy.png")
        plot_subjects(scores, pred / "subjects.png")
        (stage / "provenance.json").write_text(
            json.dumps(provenance, indent=2, sort_keys=True) + "\n"
        )
        for path in list(stage.rglob("*")):
            if path.is_file():
                dest = out / path.relative_to(stage)
                dest.parent.mkdir(exist_ok=True)
                path.replace(dest)
    print(f"Published evidence in {out}")


if __name__ == "__main__":
    main()
