"""Eligibility, Welch bands, pooling and the store — checked against known signals."""

from __future__ import annotations

import numpy as np
import pytest

from leadshift import features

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
    """Pins window, overlap and detrend against the spec in 01_DATA_AND_FEASIBILITY.md.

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
