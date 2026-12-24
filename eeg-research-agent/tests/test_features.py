"""Eligibility, Welch bands, pooling and the store — checked against known signals."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from leadshift import contrasts, data, features

SFREQ = 100.0
N_SAMP = 3000  # 30 s


def _sine(freq_hz: float, n_epochs: int = 4, amp: float = 10.0) -> np.ndarray:
    t = np.arange(N_SAMP) / SFREQ
    return np.tile(amp * np.sin(2 * np.pi * freq_hz * t), (n_epochs, 1))


def test_eligible_mask_drops_wake_only():
    stages = ["W", "N1", "N2", "N3", "REM", "W"]
    assert features.eligible_mask(stages).tolist() == [False, True, True, True, True, False]


def test_finite_mask_flags_nonfinite_rows():
    x = np.array([[1.0, 2.0], [np.nan, 1.0], [3.0, np.inf]])
    assert features.finite_mask(x).tolist() == [True, False, False]


@pytest.mark.parametrize(
    "freq,band",
    [(2.0, "delta"), (6.0, "theta"), (10.0, "alpha"), (14.0, "sigma"), (20.0, "beta")],
)
def test_welch_puts_a_pure_tone_in_the_right_band(freq, band):
    """A sine at the band centre must dominate that band and no other."""
    powers = features.welch_band_powers(_sine(freq), SFREQ)
    assert powers.shape == (4, 5)
    assert features.BAND_NAMES[int(np.argmax(powers[0]))] == band


def test_welch_is_monotone_in_amplitude():
    quiet = features.welch_band_powers(_sine(10.0, amp=1.0), SFREQ)
    loud = features.welch_band_powers(_sine(10.0, amp=10.0), SFREQ)
    # log power of a 10x amplitude signal is ~log(100) higher
    assert np.allclose(loud[:, 2] - quiet[:, 2], np.log(100.0), atol=0.05)


def test_welch_matches_the_documented_estimator_settings():
    """Pins window, overlap and detrend against the spec in 01_FEASIBILITY.md.

    The argmax and monotonicity tests above all still pass with noverlap=0, detrend='linear' or a
    2-second window, so without this the estimator settings are effectively unspecified in code.
    """
    captured = {}
    real_welch = features.welch

    def spy(x, **kwargs):
        captured.update(kwargs)
        return real_welch(x, **kwargs)

    features.welch = spy
    try:
        features.welch_band_powers(_sine(10.0), SFREQ)
    finally:
        features.welch = real_welch

    assert captured["fs"] == SFREQ
    assert captured["window"] == "hann"
    assert captured["nperseg"] == 400  # 4.0 s at 100 Hz
    assert captured["noverlap"] == 200  # 50% of nperseg
    assert captured["detrend"] == "constant"
    assert captured["axis"] == -1


def test_welch_recovers_white_noise_power_density():
    """An absolute check on scaling, sensitive to window length and normalization.

    Unit-variance white noise has a flat one-sided PSD of 2/sfreq uV^2/Hz, so an integrated band
    spans bandwidth * 2/sfreq. Verified on the widest band to keep the estimator variance low.
    """
    rng = np.random.default_rng(7)
    noise = rng.standard_normal((64, N_SAMP))
    powers = features.welch_band_powers(noise, SFREQ)
    beta_lo, beta_hi = features.BANDS_HZ[4]
    expected = np.log((beta_hi - beta_lo) * 2.0 / SFREQ)
    assert np.isclose(powers[:, 4].mean(), expected, atol=0.1)


def test_welch_rejects_band_above_nyquist():
    with pytest.raises(ValueError, match="Nyquist"):
        features.welch_band_powers(_sine(10.0), 40.0)


def test_welch_rejects_epoch_shorter_than_its_window():
    with pytest.raises(ValueError, match="exceeds"):
        features.welch_band_powers(np.zeros((2, 100)), SFREQ)


def test_welch_floor_keeps_silence_finite():
    powers = features.welch_band_powers(np.zeros((2, N_SAMP)), SFREQ)
    assert np.all(np.isfinite(powers))
    assert np.allclose(powers, np.log(features.POWER_FLOOR))


def test_pool_night_is_the_equal_weight_mean_of_eligible_epochs():
    feats = np.array([[0.0, 0.0], [2.0, 4.0], [4.0, 8.0], [100.0, 100.0]])
    mask = np.array([True, True, True, False])
    assert features.pool_night(feats, mask).tolist() == [2.0, 4.0]


def test_pooling_commutes_with_subtraction():
    """The property the contrast arithmetic depends on; max would violate it."""
    rng = np.random.default_rng(0)
    a, b = rng.standard_normal((7, 5)), rng.standard_normal((7, 5))
    mask = np.ones(7, dtype=bool)
    assert np.allclose(
        features.pool_night(a, mask) - features.pool_night(b, mask),
        features.pool_night(a - b, mask),
    )


def test_pool_night_refuses_an_empty_mask():
    with pytest.raises(ValueError, match="no eligible epochs"):
        features.pool_night(np.zeros((3, 2)), np.zeros(3, dtype=bool))


def test_pool_night_refuses_a_mismatched_mask():
    with pytest.raises(ValueError, match="mask length"):
        features.pool_night(np.zeros((3, 2)), np.ones(4, dtype=bool))


def test_store_round_trip_preserves_keys_and_vectors(tmp_path):
    rows = [
        {
            "cohort": "telemetry",
            "subject_id": "ST-01",
            "night": n,
            "lead": "F",
            "representation": "spectral",
        }
        for n in (1, 2)
    ]
    vectors = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
    features.write_night_features(tmp_path, "F", rows, vectors)
    frame, back = features.read_night_features(tmp_path, "F")
    assert np.allclose(back, vectors)
    assert frame["subject_id"].tolist() == ["ST-01", "ST-01"]
    assert "vector" not in frame.columns


def test_store_refuses_rows_missing_a_required_key(tmp_path):
    rows = [{"cohort": "telemetry", "subject_id": "ST-01", "night": 1, "lead": "F"}]
    with pytest.raises(ValueError, match="missing required keys"):
        features.write_night_features(tmp_path, "F", rows, np.zeros((1, 3)))


def test_store_refuses_a_row_vector_count_mismatch(tmp_path):
    rows = [
        {
            "cohort": "telemetry",
            "subject_id": "ST-01",
            "night": 1,
            "lead": "F",
            "representation": "spectral",
        }
    ]
    with pytest.raises(ValueError, match="rows but"):
        features.write_night_features(tmp_path, "F", rows, np.zeros((2, 3)))


# --- the condition join ------------------------------------------------------
#
# This is the seam between the feature store and the treatment labels. It is the one place where a
# silent error inverts the whole experiment: if a drug night's vector were filed as placebo, every
# contrast would change sign. Synthetic data alone cannot verify the real label mapping.

# Night 1 is placebo for ST-A and *temazepam* for ST-B, mirroring the real cohort, where temazepam
# falls on night 1 for 10 of 22 subjects (ST-02 among them) and night 2 for the other 12.
CONDITION_FIXTURE = [
    ("ST-A", 1, "placebo"),
    ("ST-A", 2, "temazepam"),
    ("ST-B", 1, "temazepam"),
    ("ST-B", 2, "placebo"),
]


def _tag(subject: str, night: int, lead: str) -> list[float]:
    """A vector that identifies its own cell, so a misfiled row is visible in the value."""
    return [
        float("AB".index(subject[-1])),
        float(night),
        float(contrasts.LEAD_INDEX[lead]),
        0.0,
        0.0,
    ]


def _write_store(root, conditions=CONDITION_FIXTURE, representation="spectral"):
    """Write a two-subject, two-lead store plus its condition key, as the build script would."""
    for lead in ("F", "P"):
        rows, vectors = [], []
        for subject, night, _ in conditions:
            rows.append(
                {
                    "cohort": "telemetry",
                    "subject_id": subject,
                    "night": night,
                    "lead": lead,
                    "representation": representation,
                }
            )
            vectors.append(_tag(subject, night, lead))
        features.write_night_features(root / representation, lead, rows, np.array(vectors))
    key = root / "conditions.parquet"
    pd.DataFrame(conditions, columns=["subject_id", "night", "condition"]).to_parquet(key)
    return key


def test_condition_join_attaches_the_label_to_the_right_night(tmp_path):
    key = _write_store(tmp_path)
    frame, vectors = features.read_paired_frame(tmp_path, "spectral", key)
    assert len(frame) == len(vectors) == 8
    attached = {(r.subject_id, r.night, r.lead): r.condition for r in frame.itertuples(index=False)}
    for subject, night, condition in CONDITION_FIXTURE:
        for lead in ("F", "P"):
            assert attached[(subject, night, lead)] == condition


def test_the_drug_night_lands_at_t_equals_one_even_when_it_is_night_one(tmp_path):
    """The assertion that matters: condition, not chronology, places a vector in the grid.

    ST-B's night 1 is temazepam, so its night-1 vector must appear at the treatment index and its
    night-2 vector at placebo — the reverse of ST-A, whose nights run the other way.
    """
    key = _write_store(tmp_path)
    frame, vectors = features.read_paired_frame(tmp_path, "spectral", key)
    pairs = contrasts.paired_set(frame, vectors)
    assert pairs.subjects == ("ST-A", "ST-B")

    for subject, night, condition in CONDITION_FIXTURE:
        for lead in ("F", "P"):
            t = contrasts.CONDITION_INDEX[condition]
            placed = pairs.subject(subject)[t, contrasts.LEAD_INDEX[lead]]
            assert placed.tolist() == _tag(subject, night, lead)

    # Stated the other way round: the two subjects' treatment nights differ in chronology, so a
    # night-order shortcut would put ST-B's vectors in the wrong cells.
    assert pairs.subject("ST-A")[1, 0][1] == 2.0  # ST-A treatment is night 2
    assert pairs.subject("ST-B")[1, 0][1] == 1.0  # ST-B treatment is night 1


def test_a_night_absent_from_the_condition_key_raises(tmp_path):
    key = _write_store(tmp_path)
    pd.DataFrame(CONDITION_FIXTURE[:-1], columns=["subject_id", "night", "condition"]).to_parquet(
        key
    )
    with pytest.raises(ValueError, match="exactly one night of each condition"):
        features.read_paired_frame(tmp_path, "spectral", key)


def test_a_duplicated_condition_row_raises(tmp_path):
    key = _write_store(tmp_path)
    doubled = [*CONDITION_FIXTURE, ("ST-A", 1, "temazepam")]
    pd.DataFrame(doubled, columns=["subject_id", "night", "condition"]).to_parquet(key)
    with pytest.raises(ValueError, match="duplicate"):
        features.read_paired_frame(tmp_path, "spectral", key)


def test_a_subject_with_two_nights_of_one_condition_raises(tmp_path):
    """An ambiguous label blocks the treatment analysis rather than being averaged over."""
    key = _write_store(tmp_path)
    broken = [("ST-A", 1, "placebo"), ("ST-A", 2, "placebo"), *CONDITION_FIXTURE[2:]]
    pd.DataFrame(broken, columns=["subject_id", "night", "condition"]).to_parquet(key)
    with pytest.raises(ValueError, match="exactly one night of each condition"):
        features.read_paired_frame(tmp_path, "spectral", key)


def test_a_mislabelled_shard_raises(tmp_path):
    """Guards the lead axis: shard ``P.parquet`` must not contain rows claiming lead F."""
    key = _write_store(tmp_path)
    path = features.store_path(tmp_path / "spectral", "P")
    frame = pd.read_parquet(path)
    frame["lead"] = "F"
    frame.to_parquet(path, index=False)
    with pytest.raises(ValueError, match="rows for another lead"):
        features.read_paired_frame(tmp_path, "spectral", key)


REAL_CONDITION_KEY = data.current_store()[1]


@pytest.mark.skipif(
    not REAL_CONDITION_KEY.exists(), reason="features have not been built on this machine"
)
def test_the_real_condition_key_pins_st_02_night_1_as_temazepam():
    """Labels only — no feature vector is read, so this inspects no outcome of any subject.

    ST-02 is the cohort's standing counterexample to "night 1 is placebo". If the ST spreadsheet
    were ever re-parsed by subject order instead of by subject id, this is what would catch it.
    """
    key = features.read_condition_key(REAL_CONDITION_KEY)
    assert key["subject_id"].nunique() == 22
    assert key["condition"].value_counts().to_dict() == {"placebo": 22, "temazepam": 22}
    st02 = key[key.subject_id == "ST-02"].set_index("night")["condition"].to_dict()
    assert st02 == {1: "temazepam", 2: "placebo"}


def test_discovery_loading_filters_both_key_and_vectors(tmp_path):
    key = _write_store(tmp_path)
    split = data.Split("telemetry", "fixture", ("ST-B",), ("ST-A",), "")
    labels = pd.read_parquet(key)
    labels.loc[labels.subject_id == "ST-B", "condition"] = "unavailable"
    labels.to_parquet(key)
    pairs = data.discovery_pairs(tmp_path, key, "spectral", split)
    assert pairs.subjects == ("ST-A",)
    np.testing.assert_array_equal(pairs.x[0, 1, 1], _tag("ST-A", 2, "P"))
