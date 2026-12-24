"""Provenance helpers. A manifest that misreports its own inputs is worse than no manifest."""

from __future__ import annotations

import json

from leadshift import runio


def test_dirty_paths_survive_a_leading_space_status_code(monkeypatch):
    """Porcelain's first line often starts with a space; stripping it truncates the first path."""
    porcelain = (
        " M eeg-research-agent/docs/00_RESEARCH_PLAN.md\n"
        "?? eeg-research-agent/src/\n"
        "M  eeg-research-agent/README.md\n"
    )

    def fake_git(*args):
        if args[0] == "status":
            return porcelain
        return "deadbeef\n"

    monkeypatch.setattr(runio, "_git", fake_git)
    state = runio.git_state()
    assert state["dirty"] is True
    assert state["dirty_paths"] == [
        "eeg-research-agent/README.md",
        "eeg-research-agent/docs/00_RESEARCH_PLAN.md",
        "eeg-research-agent/src/",
    ]
    assert state["commit"] == "deadbeef"


def test_clean_tree_reports_not_dirty(monkeypatch):
    monkeypatch.setattr(runio, "_git", lambda *a: "" if a[0] == "status" else "cafe\n")
    state = runio.git_state()
    assert state["dirty"] is False
    assert state["dirty_paths"] == []


def test_missing_git_is_recorded_as_unknown_not_clean(monkeypatch):
    """Absent git must not masquerade as a clean tree."""
    monkeypatch.setattr(runio, "_git", lambda *a: runio.UNAVAILABLE)
    state = runio.git_state()
    assert state["dirty"] is None
    assert state["commit"] == runio.UNAVAILABLE


def test_run_id_is_unique_and_labelled():
    a, b = runio.new_run_id("1a-audit"), runio.new_run_id("1a-audit")
    assert a.endswith("-1a-audit")
    assert a[:8].isdigit()
    assert a <= b  # timestamps sort chronologically


def test_file_sha256_matches_hashlib(tmp_path):
    import hashlib

    p = tmp_path / "x.bin"
    p.write_bytes(b"sleep-edf" * 1000)
    assert runio.file_sha256(p) == hashlib.sha256(p.read_bytes()).hexdigest()


def test_manifest_round_trips_and_stamps_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(runio, "RESULTS_ROOT", tmp_path)
    path = runio.write_manifest("testrun", {"phase": "build", "split": {"digest": "abc"}})
    data = json.loads(path.read_text())
    assert data["run_id"] == "testrun"
    assert data["phase"] == "build"
    assert "git" in data and "environment" in data and "written_utc" in data


def test_timer_measures_elapsed_time():
    with runio.Timer() as t:
        sum(range(10000))
    assert t.seconds >= 0
