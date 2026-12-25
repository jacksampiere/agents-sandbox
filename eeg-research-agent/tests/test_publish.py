import json

import pytest

from experiments import publish
from leadshift import data, runio


def test_latest_skips_unfinished_runs_and_rejects_wrong_split(tmp_path, monkeypatch):
    monkeypatch.setattr(runio, "RUNS_ROOT", tmp_path)
    split = data.make_split([f"S{i}" for i in range(22)])
    runio.run_dir("3-predict")
    for name in ["1-predict", "2-predict"]:
        path = runio.run_dir(name) / "manifest.json"
        manifest = {
            "run_id": name,
            "phase": "1c",
            "split": {"digest": split.digest, "n_discovery": 16},
        }
        path.write_text(json.dumps(manifest))
    assert publish.latest("predict", "1c", split)[0].name == "2-predict"
    manifest["split"]["digest"] = "other"
    path.write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="split"):
        publish.latest("predict", "1c", split)


def test_legacy_build_paths_compare_equal_without_rewriting_history():
    hashes = {"results/build/conditions.parquet": "abc", "features/data": "def"}
    assert publish.input_hashes({"inputs": {"sha256": hashes}}) == {
        "runs/build/conditions.parquet": "abc",
        "features/data": "def",
    }
    assert "results/build/conditions.parquet" in hashes
