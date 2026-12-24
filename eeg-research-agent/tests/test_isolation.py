"""Isolation guards, exercised against deliberately correct and deliberately broken wiring.

No weights or recordings needed: a fake representation stands in for an adapter, so these tests
verify that the guards actually fire on the mistakes they exist to catch.
"""

from __future__ import annotations

import numpy as np
import pytest

from leadshift import isolation

SFREQ = 100.0


def _epochs(seed: int = 0, n: int = 6, c: int = 2, t: int = 300) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return rng.standard_normal((n, c, t)).astype(np.float32)


def _good(lead_index: int):
    """Correct wiring: represent only the named lead."""

    def embed(e, channels, sfreq):
        return e[:, lead_index, :].mean(axis=1, keepdims=True)

    return embed


def _leaky(e, channels, sfreq):
    """Broken wiring: both leads reach the representation."""
    return e.mean(axis=(1, 2), keepdims=False)[:, None]


def _wrong_axis(e, channels, sfreq):
    """Broken wiring: reads the other lead entirely."""
    return e[:, 1, :].mean(axis=1, keepdims=True)


def test_isolation_passes_for_correct_wiring():
    r = isolation.check_lead_isolation(_good(0), _epochs(), "F", 0, ["EEG Fpz-Cz"], SFREQ, "fake")
    assert r.passed and r.bitwise_identical
    assert r.max_abs_diff == 0.0
    assert "isolates" in r.detail


def test_isolation_fails_when_the_other_lead_leaks_in():
    r = isolation.check_lead_isolation(_leaky, _epochs(), "F", 0, ["EEG Fpz-Cz"], SFREQ, "fake")
    assert not r.passed
    assert r.max_abs_diff > 0
    assert "blocked" in r.detail


def test_isolation_fails_when_wiring_reads_the_wrong_lead():
    r = isolation.check_lead_isolation(
        _wrong_axis, _epochs(), "F", 0, ["EEG Fpz-Cz"], SFREQ, "fake"
    )
    assert not r.passed


def test_isolation_detects_a_shape_change():
    def reshaper(e, channels, sfreq):
        # Output width depends on the data, so perturbation changes the shape.
        width = 1 + int(abs(e[:, 1, :]).max() > 10)
        return np.zeros((len(e), width))

    r = isolation.check_lead_isolation(reshaper, _epochs(), "F", 0, ["EEG Fpz-Cz"], SFREQ, "fake")
    assert not r.passed
    assert "shape changed" in r.detail


def test_isolation_needs_a_second_lead_to_perturb():
    with pytest.raises(ValueError, match="at least two leads"):
        isolation.check_lead_isolation(
            _good(0), _epochs(c=1), "F", 0, ["EEG Fpz-Cz"], SFREQ, "fake"
        )


def test_isolation_rejects_wrong_rank():
    with pytest.raises(ValueError, match=r"\(N, C, T\)"):
        isolation.check_lead_isolation(
            _good(0), np.zeros((4, 10)), "F", 0, ["EEG Fpz-Cz"], SFREQ, "fake"
        )


def test_leads_differ_passes_on_distinct_vectors():
    r = isolation.check_leads_differ(np.array([1.0, 2.0]), np.array([1.0, 2.5]), "fake")
    assert r.passed


def test_leads_differ_catches_reading_one_derivation_twice():
    v = np.array([1.0, 2.0, 3.0])
    r = isolation.check_leads_differ(v, v.copy(), "fake")
    assert not r.passed
    assert "vacuous" in r.detail


def test_leads_differ_is_scale_relative():
    """A tiny absolute difference on tiny vectors still counts as distinct."""
    r = isolation.check_leads_differ(np.array([1e-9]), np.array([2e-9]), "fake")
    assert r.passed
