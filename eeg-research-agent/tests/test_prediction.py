"""Exercise the prediction report with synthetic discovery subjects only."""

import json

import numpy as np
import pandas as pd
import pytest

from experiments import phase1_results, predict
from leadshift import data, evaluate, extract, prediction, runio
from tests import synthetic


def test_paired_scores_and_checks():
    pairs = synthetic.generate(n_subjects=4, cos_uv=1).pairs
    rows, _ = evaluate.run_loso(pairs, 41)
    views = pd.concat(
        [pd.DataFrame(rows).assign(representation=r) for r in extract.REPRESENTATIONS],
        ignore_index=True,
    )
    scores = prediction.subject_scores(views, pairs.subjects)
    summary = prediction.summarize(scores, 41, 2000)
    raw = summary.loc["spectral", "raw", :]
    assert raw.loc["FP", "mean"] == 1
    assert raw.loc["PF", "mean"] == 0
    assert raw.loc["gap", "mean"] == 0.5
    assert (summary.loc["spectral", "corrected", "gain"] == 0.5).all()
    with pytest.raises(ValueError, match="Incomplete"):
        prediction.subject_scores(views.iloc[1:], pairs.subjects)
    views.loc[0, "treatment_first"] = not views.loc[0, "treatment_first"]
    with pytest.raises(ValueError, match="Presentation"):
        prediction.subject_scores(views, pairs.subjects)


def test_resample_paired_differences_and_omit_one_subject():
    index = pd.MultiIndex.from_product(
        [extract.REPRESENTATIONS, prediction.RULES, ["A", "B", "C", "D"]]
    )
    scores = pd.DataFrame({"switched": [1, 1, 0, 0] * 6}, index=index).sort_index()
    scores.loc[("labram", "corrected", slice(None)), "switched"] = [0, 0, 1, 1]
    report = prediction.summarize(scores, 41, 2000)
    assert (report.loc["cbramod", "corrected", "vs_spectral"] == 0).all()
    gain = report.loc["labram", "corrected", "gain"]
    np.testing.assert_allclose(gain, [0, -1, 1, -1 / 3, 1 / 3])
    pd.testing.assert_series_equal(
        gain, report.loc["labram", "corrected", "vs_spectral"], check_names=False
    )


def test_synthetic_run(tmp_path, monkeypatch):
    split = data.make_split([f"S-{i:02}" for i in range(22)])
    monkeypatch.setattr(data, "SPLIT_PATH", data.write_split(split, tmp_path / "split.json"))
    monkeypatch.setattr(predict, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(runio, "RUNS_ROOT", tmp_path / "runs")
    key = tmp_path / "key"
    key.touch()
    monkeypatch.setattr(data, "current_store", lambda: (tmp_path, key))

    def synthetic_pairs(root, key, rep, split):
        pairs = synthetic.generate(
            n_subjects=22,
            a=0 if rep == "labram" else 1,
            night_sd=0 if rep == "labram" else 0.6,
            cos_uv=0.6,
        ).pairs
        return pairs.select(split.discovery)

    monkeypatch.setattr(data, "discovery_pairs", synthetic_pairs)
    public = tmp_path / "results"
    public.mkdir()
    monkeypatch.setattr(phase1_results, "RESULTS", public)
    reference = {
        "split": {"digest": split.digest, "n_discovery": len(split.discovery)},
        "input_sha256": {p.name: runio.file_sha256(p) for p in (key, data.SPLIT_PATH)},
        "prediction": {"tie_tolerance": evaluate.TIE_TOL},
    }
    (public / "provenance.json").write_text(json.dumps(reference))
    predict.main()
    assert {p.name for p in (public / "prediction").iterdir()} == {
        "summary.csv",
        "switch_counts.csv",
        "accuracy.png",
        "subjects.png",
    }
    (out,) = runio.RUNS_ROOT.iterdir()
    manifest = json.loads((out / "manifest.json").read_text())
    assert manifest["split"]["digest"] == split.digest
    views = pd.read_parquet(out / "views.parquet")
    assert len(views) == 384 and set(views.subject_id) == set(split.discovery)
    assert (views[views.representation == "labram"].credit == 0.5).all()
    assert (views.margin.gt(evaluate.TIE_TOL) == views.credit.eq(1)).all()
    for name in ["subjects.png", "accuracy.png"]:
        assert (out / name).read_bytes().startswith(b"\x89PNG")
