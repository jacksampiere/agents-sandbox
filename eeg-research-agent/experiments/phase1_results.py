"""Refresh only public Phase 1 files from the current discovery analysis."""

import json
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory

from leadshift import PROJECT_ROOT

RESULTS = PROJECT_ROOT / "results"
FILES = {
    "geometry": ("summary.csv",),
    "prediction": ("summary.csv", "switch_counts.csv", "accuracy.png", "subjects.png"),
}


def input_hashes(paths):
    """Compare input content across builds, ignoring the timestamped build directory."""
    return sorted(
        (Path(name).parts[-2:] if name.startswith("features/") else (Path(name).name,), digest)
        for name, digest in paths.items()
    )


@contextmanager
def public_results(run, analysis):
    reference = json.loads((RESULTS / "provenance.json").read_text())
    manifest = json.loads((run / "manifest.json").read_text())
    if manifest["split"] != reference["split"] or manifest.get("exclusions"):
        raise ValueError("Discovery cohort differs from the Phase 1 reference")
    if input_hashes(manifest["inputs"]["sha256"]) != input_hashes(reference["input_sha256"]):
        raise ValueError("Phase 1 inputs changed. Review the private run before updating results.")
    for key, value in reference[analysis].items():
        if key != "run_id" and manifest[key] != value:
            raise ValueError(f"Phase 1 setting changed: {key}")
    target = RESULTS / analysis
    target.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=run) as tmp:
        stage = Path(tmp)
        yield stage
        if {p.name for p in stage.iterdir()} != set(FILES[analysis]):
            raise ValueError("Unexpected public file list")
        for name in FILES[analysis]:
            (stage / name).replace(target / name)
