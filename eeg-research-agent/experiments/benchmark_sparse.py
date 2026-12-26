"""Offline only. Check archived predictions and time 15-minute predictions on discovery."""

import json
from time import monotonic

import numpy as np

from experiments import batch
from leadshift import contrasts, evaluate, replay, runio, sparse

ARCHIVE = batch.ROOT / "results/investigation-01"


def check_archive(folder, aliases, image):
    config = json.loads((ARCHIVE / "config.json").read_text())
    _, pairs = replay.discovery()
    checked = 0
    for slot in sorted(config["order"]):
        root = ARCHIVE / slot
        arm = slot[0]
        meta = json.loads((root / "manifest.json").read_text())
        source = root / "submission.py"
        if runio.file_sha256(source) != meta["submission_sha256"] or meta["image"] != image:
            raise ValueError("Archived inputs changed")
        answers = iter(
            json.loads(line) for line in (root / "predictions.jsonl").read_text().splitlines()
        )
        rng = np.random.default_rng(config["seed"])
        for fold in contrasts.loso_folds(pairs.subjects):
            with (
                replay.training(folder, aliases, fold, arm) as train,
                sparse.fitted(image, train, arm, source.read_text()) as predict,
            ):
                for v in evaluate.make_views(pairs.subject(fold.test), rng):
                    expected = next(answers)
                    assert (fold.test, v.name, v.treatment_first) == tuple(
                        expected[k] for k in ("subject_id", "view", "treatment_first")
                    )
                    signed, credit = predict(
                        replay.payload(folder, aliases[fold.test], v, arm), v.treatment_first
                    )
                    np.testing.assert_allclose(signed, expected["signed"], rtol=1e-12, atol=1e-12)
                    assert credit == expected["credit"]
                    checked += 1
        assert next(answers, None) is None
        print(slot, checked, "views checked", flush=True)
    return checked


def main():
    config = batch.configuration(batch.SPARSE_NAME)
    folder = runio.RUNS_ROOT / config["export"]
    aliases = replay.load_export(folder)
    rid = runio.new_run_id("sparse-benchmark")
    out = runio.run_dir(rid)
    print(out, flush=True)
    image = config["image"]
    timings = []
    for arm in "AB":
        # C/01's disclosed rule exercises both data paths with the same arithmetic.
        code = (ARCHIVE / "C/01/submission.py").read_text()
        for n in (20, 100):
            start = monotonic()
            path = out / f"{arm}-{n}.jsonl"
            scores = sparse.validate(
                folder,
                aliases,
                arm,
                code,
                image,
                path,
                config["seed"],
                schedule={"draws": n, "seed": 987},
            )
            seconds = monotonic() - start
            assert scores["gain"] == 0
            rows = [json.loads(line) for line in path.read_text().splitlines()]
            assert all(r["credit"] == r["baseline_credit"] for r in rows)
            timing = {
                "arm": arm,
                "draws": n,
                "seconds": seconds,
                "views": len(rows),
                "empty": sum(r["empty"] for r in rows),
            }
            timings.append(timing)
            print(timing, flush=True)
            batch.write_json(out / "timings.json", timings)
    checked = check_archive(folder, aliases, image)
    runio.write_manifest(
        rid, {"config": config, "timings": timings, "checked": checked, "benchmark_seed": 987}
    )


if __name__ == "__main__":
    main()
