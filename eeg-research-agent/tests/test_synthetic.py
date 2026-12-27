"""The generator itself: planted geometry, reproducibility and noise structure.

The controls are only meaningful if the generator plants what it claims, so its own properties are
checked here against the model written in ``docs/appendix-geometry.md``.
"""

from __future__ import annotations

import numpy as np
import pytest

from leadshift import contrasts
from tests import synthetic

ATOL = 1e-6


@pytest.mark.parametrize("cos_uv", [0.0, 0.5, 0.8, 1.0])
def test_unit_pair_has_the_requested_cosine(cos_uv):
    u, v = synthetic.unit_pair(16, cos_uv)
    assert contrasts.norm(u) == pytest.approx(1.0, abs=ATOL)
    assert contrasts.norm(v) == pytest.approx(1.0, abs=ATOL)
    value, reason = contrasts.cosine(u, v)
    assert value == pytest.approx(cos_uv, abs=ATOL)
    assert reason is None


def test_unit_pair_rejects_an_impossible_cosine():
    with pytest.raises(ValueError, match=r"\[-1, 1\]"):
        synthetic.unit_pair(16, 1.5)


def test_the_same_seed_gives_the_same_cohort():
    a = synthetic.generate(n_subjects=8)
    b = synthetic.generate(n_subjects=8)
    assert np.array_equal(a.pairs.x, b.pairs.x)
    assert not np.array_equal(a.pairs.x, synthetic.generate(n_subjects=8, seed=42).pairs.x)


def test_observations_match_the_written_model():
    """x(i, t, l) - x(i, 0, 0) must be exactly t*a*u + l*c*v when no noise is drawn."""
    s = synthetic.generate(n_subjects=8)
    base = s.pairs.x[:, 0, 0, :]
    for t in (0, 1):
        for lead_index in (0, 1):
            expected = t * s.treatment_shift + lead_index * s.lead_shift
            assert np.allclose(s.pairs.x[:, t, lead_index, :] - base, expected, atol=ATOL)


def test_subject_offsets_are_the_only_between_subject_variation_without_noise():
    s = synthetic.generate(n_subjects=8)
    spread = contrasts.spread(s.pairs.x[:, 0, 0, :])
    assert spread > 1.0  # standard Gaussian offsets over 16 coordinates
    assert contrasts.spread(contrasts.subject_contrasts(s.pairs.x).d) == pytest.approx(
        0.0, abs=ATOL
    )


def test_night_noise_is_shared_by_both_leads_and_lead_noise_is_not():
    """With lead noise off, the within-night lead difference is the planted shift exactly."""
    shared = synthetic.generate(n_subjects=8, night_sd=0.5, lead_sd=0.0)
    diff = shared.pairs.x[:, :, 1, :] - shared.pairs.x[:, :, 0, :]
    assert np.allclose(diff, shared.lead_shift, atol=ATOL)

    per_lead = synthetic.generate(n_subjects=8, night_sd=0.0, lead_sd=0.5)
    diff = per_lead.pairs.x[:, :, 1, :] - per_lead.pairs.x[:, :, 0, :]
    assert not np.allclose(diff, per_lead.lead_shift, atol=1e-3)


def test_long_form_preserves_keys_and_vectors():
    s = synthetic.generate(n_subjects=4)
    frame, vectors = synthetic.long_form(s.pairs)
    assert len(frame) == len(vectors) == 4 * 4
    assert set(frame["condition"]) == set(contrasts.CONDITIONS)
    row = frame.index[
        (frame.subject_id == "S-02") & (frame.condition == "temazepam") & (frame.lead == "P")
    ][0]
    assert np.array_equal(vectors[row], s.pairs.subject("S-02")[1, 1])
