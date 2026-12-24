"""Split must be deterministic, order-independent, tamper-evident, and leak-proof."""

from __future__ import annotations

import json

import pytest

from leadshift import data

ROSTER = [f"ST-{n:02d}" for n in (*range(1, 3), *range(4, 23), 24)]


def test_roster_fixture_matches_real_cohort_size():
    assert len(ROSTER) == 22
    assert "ST-03" not in ROSTER and "ST-23" not in ROSTER


def test_split_is_deterministic_and_order_independent():
    a = data.make_split(ROSTER)
    b = data.make_split(list(reversed(ROSTER)))
    assert a == b
    assert a.digest == b.digest


def test_split_partitions_the_roster_exactly():
    s = data.make_split(ROSTER)
    assert len(s.reserved) == 6
    assert len(s.discovery) == 16
    assert set(s.reserved).isdisjoint(s.discovery)
    assert set(s.reserved) | set(s.discovery) == set(ROSTER)


def test_split_does_not_simply_take_the_first_six_by_number():
    """A SHA ordering must not coincide with roster order, or the 'split' is just a prefix."""
    s = data.make_split(ROSTER)
    assert tuple(sorted(s.reserved)) != tuple(sorted(ROSTER)[:6])


def test_wrong_roster_size_is_refused():
    with pytest.raises(ValueError, match="expected 22"):
        data.make_split(ROSTER[:8])


def test_duplicate_subject_is_refused():
    with pytest.raises(ValueError):
        data.make_split([*ROSTER, ROSTER[0]])


def test_round_trip_and_tamper_detection(tmp_path):
    s = data.make_split(ROSTER)
    path = data.write_split(s, tmp_path / "telemetry.json")
    assert data.read_split(path) == s

    # Swap one subject across the boundary, keeping the roster intact, so the digest check is
    # what fires rather than the roster-size check.
    tampered = json.loads(path.read_text())
    tampered["reserved"][0], tampered["discovery"][0] = (
        tampered["discovery"][0],
        tampered["reserved"][0],
    )
    assert len(tampered["reserved"]) + len(tampered["discovery"]) == 22
    path.write_text(json.dumps(tampered))
    with pytest.raises(ValueError, match="assignment mismatch"):
        data.read_split(path)


def test_dropping_a_subject_from_a_split_file_is_detected(tmp_path):
    s = data.make_split(ROSTER)
    path = data.write_split(s, tmp_path / "telemetry.json")
    tampered = json.loads(path.read_text())
    tampered["discovery"] = tampered["discovery"][:-1]
    path.write_text(json.dumps(tampered))
    with pytest.raises(ValueError):
        data.read_split(path)


def test_reserved_subjects_are_blocked_from_discovery_analyses():
    s = data.make_split(ROSTER)
    s.assert_discovery(s.discovery)  # must not raise
    with pytest.raises(AssertionError, match="reserved subjects"):
        s.assert_discovery([s.discovery[0], s.reserved[0]])


def test_freeze_rejects_changed_roster_without_overwriting(tmp_path, monkeypatch):
    path = tmp_path / "split.json"
    monkeypatch.setattr(data, "SPLIT_PATH", path)
    split = data.freeze_split(ROSTER)
    with pytest.raises(ValueError, match="roster differs"):
        data.freeze_split([*ROSTER[1:], "different"])
    assert data.read_split(path) == split
