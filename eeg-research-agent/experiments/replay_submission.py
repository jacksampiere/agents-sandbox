"""Review a private reference submission against archived spectral predictions."""

import json
import secrets

import numpy as np
import pandas as pd

from leadshift import PROJECT_ROOT, replay, runio, sandbox, sparse


def replay_saved(run_id):
    """Recheck a frozen submission locally without calling the model."""
    source = runio.RUNS_ROOT / run_id
    meta = json.loads((source / "manifest.json").read_text())
    folder = runio.RUNS_ROOT / meta["export"]
    if (
        meta["status"] != "complete"
        or runio.file_sha256(folder / "manifest.json") != meta["data_sha256"]
        or runio.file_sha256(source / "submission.py") != meta["submission_sha256"]
        or runio.file_sha256(sandbox.BOOT / "runner.py") != meta["runner"]
        or sandbox.image_id() != meta["image"]
    ):
        raise ValueError("Incomplete run or changed replay inputs")
    aliases = replay.load_export(folder)
    rid = runio.new_run_id("replay")
    out = runio.run_dir(rid)
    path = out / "views.jsonl"
    validate = replay.validate
    options = {}
    fields = ["subject_id", "view", "treatment_first", "signed", "credit"]
    if "schedules" in meta:
        if any(
            runio.file_sha256(path) != meta["source_hashes"][path.name]
            for path in (
                PROJECT_ROOT / "src/leadshift/sparse.py",
                sandbox.BOOT / "fold.py",
                PROJECT_ROOT / "src/leadshift/replay.py",
                PROJECT_ROOT / "src/leadshift/sandbox.py",
            )
        ):
            raise ValueError("Sparse evaluator changed")
        validate = sparse.validate
        options["schedule"] = meta["schedules"]["final"]
        fields.extend(["draw", "starts", "empty", "baseline_signed", "baseline_credit"])
    scores = validate(
        folder,
        aliases,
        meta["arm"],
        (source / "submission.py").read_text(),
        meta["image"],
        path,
        meta["seed"],
        **options,
    )
    saved = source / "predictions.jsonl"
    if not saved.exists():
        (saved,) = source.glob("*-submit.jsonl")
    pd.testing.assert_frame_equal(
        pd.read_json(path, lines=True, precise_float=True)[fields],
        pd.read_json(saved, lines=True, precise_float=True)[fields],
        check_exact=True,
    )
    runio.write_manifest(
        rid,
        {
            "source_run": run_id,
            "image": meta["image"],
            "scores": scores,
            "submission_sha256": meta["submission_sha256"],
        },
    )
    print(out, scores)


def main():
    split, pairs = replay.discovery()
    image = sandbox.image_id()
    rid = runio.new_run_id("reference")
    out = runio.run_dir(rid)
    print(out, flush=True)
    aliases = {s: secrets.token_hex(6) for s in split.discovery}
    for s in pairs.subjects:
        d = out / "common" / aliases[s]
        d.mkdir(parents=True)
        for i, c in enumerate(replay.CONDITIONS):
            for j, l in enumerate("FP"):
                np.savez(d / f"{c}_{l}.npz", bands=pairs.subject(s)[i, j][None, :])
    code = (PROJECT_ROOT / "tests/reference_method.py").read_text()
    path = out / "views.jsonl"
    summary = replay.validate(out, aliases, "A", code, image, path, 41, reference=True)
    provenance = json.loads((PROJECT_ROOT / "results/provenance.json").read_text())
    original = pd.read_parquet(
        runio.RUNS_ROOT / provenance["prediction"]["run_id"] / "views.parquet"
    )
    expected = original.query("representation=='spectral' and rule=='raw'").reset_index(drop=True)
    actual = pd.read_json(path, lines=True, precise_float=True, dtype={"credit": float})
    pd.testing.assert_frame_equal(
        actual[expected.columns.intersection(actual.columns)],
        expected[expected.columns.intersection(actual.columns)],
        atol=1e-12,
        rtol=1e-12,
    )
    runio.write_manifest(
        rid,
        {
            "summary": summary,
            "seconds": actual.seconds.sum(),
            "median": actual.seconds.median(),
            "image": image,
            "seed": 41,
            "source": code,
            "provenance": provenance,
        },
    )
    print(summary, actual.seconds.describe())


if __name__ == "__main__":
    main()
