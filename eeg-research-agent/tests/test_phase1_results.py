import json

import pytest

from experiments import phase1_results as results


def test_refresh_only_reviewed_files(tmp_path, monkeypatch):
    monkeypatch.setattr(results, "RESULTS", tmp_path)
    reference = {
        "split": {"digest": "original", "n_discovery": 16},
        "input_sha256": {"features/old/spectral/F.parquet": "abc"},
        "geometry": {"run_id": "original", "n_flips": 2000},
    }
    (tmp_path / "provenance.json").write_text(json.dumps(reference))
    manifest = {
        "split": reference["split"],
        "inputs": {"sha256": {"features/new/spectral/F.parquet": "abc"}},
        "n_flips": 2000,
    }
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest))
    with results.public_results(tmp_path, "geometry") as stage:
        (stage / "summary.csv").write_text("original")

    with (
        pytest.raises(ValueError, match="file list"),
        results.public_results(tmp_path, "geometry") as stage,
    ):
        (stage / "summary.csv").write_text("changed")
        (stage / "subjects.csv").touch()

    for change in [
        {"split": {}},
        {"inputs": {"sha256": {"features/new/spectral/F.parquet": "other"}}},
        {"n_flips": 2},
    ]:
        path.write_text(json.dumps(manifest | change))
        with pytest.raises(ValueError), results.public_results(tmp_path, "geometry"):
            pytest.fail("Unreviewed inputs admitted")
    assert (tmp_path / "geometry/summary.csv").read_text() == "original"
    assert not (tmp_path / "geometry/subjects.csv").exists()
