"""The per-lead extraction path — the most load-bearing code in the project.

Runs without torch, weights or recordings: a fake adapter stands in for an encoder, so the slicing,
keying and mask logic are pinned independently of any model.
"""

from __future__ import annotations

import numpy as np
import pytest

from leadshift import LEAD_CHANNELS, LEADS, extract

SFREQ = 100.0
N_SAMP = 3000
STAGES = ["W", "N2", "N2", "N3", "REM", "W", "N1"]


class FakeAdapter:
    """Emits a per-epoch summary of whatever channel it is given, so output tracks input."""

    def __init__(self, scale: float = 1.0):
        self.scale = scale
        self.seen_channels: list[list[str]] = []
        self.seen_shapes: list[tuple] = []

    def embed_epochs(self, epochs, channels, sfreq):
        self.seen_channels.append(list(channels))
        self.seen_shapes.append(tuple(np.shape(epochs)))
        return self.scale * np.asarray(epochs, dtype=np.float64).mean(axis=2)


def _epochs(n: int = len(STAGES), seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    # Distinct per-channel offsets so F and P are never accidentally equal.
    x = rng.standard_normal((n, 2, N_SAMP)).astype(np.float32)
    x[:, 0, :] += 10.0
    x[:, 1, :] -= 10.0
    return x


# --- lead_epochs -------------------------------------------------------------


@pytest.mark.parametrize("lead,index", [("F", 0), ("P", 1)])
def test_lead_epochs_slices_the_named_lead_and_keeps_rank(lead, index):
    x = _epochs()
    sliced, channels = extract.lead_epochs(x, lead)
    assert sliced.shape == (len(STAGES), 1, N_SAMP)
    assert channels == [LEAD_CHANNELS[lead]]
    assert np.array_equal(sliced[:, 0, :], x[:, index, :])


def test_lead_epochs_rejects_an_unknown_lead():
    with pytest.raises(ValueError):
        extract.lead_epochs(_epochs(), "Q")


# --- lead_features: the single production path --------------------------------


def test_lead_features_passes_only_the_named_channel_to_the_adapter():
    a = FakeAdapter()
    extract.lead_features(_epochs(), "F", "fake", {"fake": a}, SFREQ)
    assert a.seen_channels == [["EEG Fpz-Cz"]]
    assert a.seen_shapes == [(len(STAGES), 1, N_SAMP)]


def test_lead_features_is_unaffected_by_the_other_lead():
    """The property the whole study rests on."""
    a = FakeAdapter()
    x = _epochs()
    base = extract.lead_features(x, "F", "fake", {"fake": a}, SFREQ)
    corrupted = x.copy()
    corrupted[:, 1, :] = -999.0
    after = extract.lead_features(corrupted, "F", "fake", {"fake": a}, SFREQ)
    assert np.array_equal(base, after)


def test_lead_features_distinguishes_the_two_leads():
    a = FakeAdapter()
    x = _epochs()
    f = extract.lead_features(x, "F", "fake", {"fake": a}, SFREQ)
    p = extract.lead_features(x, "P", "fake", {"fake": a}, SFREQ)
    assert not np.allclose(f, p)


def test_lead_features_routes_spectral_without_an_adapter():
    out = extract.lead_features(_epochs(), "F", extract.SPECTRAL, {}, SFREQ)
    assert out.shape == (len(STAGES), 5)
    assert np.isfinite(out).all()


# --- night_vectors ------------------------------------------------------------


def test_night_vectors_covers_every_representation_and_lead():
    adapters = {"a": FakeAdapter(1.0), "b": FakeAdapter(2.0)}
    vectors, diag = extract.night_vectors(_epochs(), STAGES, SFREQ, adapters)
    assert set(vectors) == {(rep, lead) for rep in ("a", "b", extract.SPECTRAL) for lead in LEADS}
    assert all(v.ndim == 1 for v in vectors.values())
    assert diag["n_epochs_total"] == len(STAGES)
    assert diag["n_epochs_stage_eligible"] == 5  # two W epochs excluded
    assert diag["n_epochs_wake_excluded"] == 2
    assert diag["n_epochs_pooled"] == 5


def test_night_vectors_pools_only_non_wake_epochs():
    adapters = {"a": FakeAdapter()}
    x = _epochs()
    vectors, _ = extract.night_vectors(x, STAGES, SFREQ, adapters)
    expected = x[np.array(STAGES) != "W", 0, :].mean(axis=1).mean()
    assert np.isclose(vectors[("a", "F")][0], expected)


def test_night_vectors_shares_one_mask_across_representations():
    """A non-finite epoch in one representation must drop that epoch from ALL of them.

    Otherwise F and P are means over different windows and the difference contaminates the lead
    shift D with an artefact of which epochs were dropped.
    """

    class NanOnOneEpoch(FakeAdapter):
        def embed_epochs(self, epochs, channels, sfreq):
            out = super().embed_epochs(epochs, channels, sfreq)
            if channels == ["EEG Fpz-Cz"]:
                out[1] = np.nan  # epoch 1 is N2, i.e. otherwise eligible
            return out

    adapters = {"clean": FakeAdapter(), "dirty": NanOnOneEpoch()}
    x = _epochs()
    vectors, diag = extract.night_vectors(x, STAGES, SFREQ, adapters)

    assert diag["n_epochs_stage_eligible"] == 5
    assert diag["n_epochs_pooled"] == 4  # the NaN epoch is gone everywhere
    assert diag["nonfinite_dirty_F"] == 1
    assert diag["nonfinite_clean_F"] == 0

    # The clean representation must also have excluded that epoch.
    eligible = np.array(STAGES) != "W"
    shared = eligible.copy()
    shared[1] = False
    expected = x[shared, 0, :].mean(axis=1).mean()
    assert np.isclose(vectors[("clean", "F")][0], expected)
    assert np.isfinite(vectors[("dirty", "F")]).all()


def test_night_vectors_rejects_a_stage_length_mismatch():
    with pytest.raises(ValueError):
        extract.night_vectors(_epochs(), STAGES[:-1], SFREQ, {"a": FakeAdapter()})


# --- lead/channel order coupling ---------------------------------------------


def _fake_sleep_edf(monkeypatch, channels):
    """Inject a stand-in for the sibling loader module, which is imported lazily."""
    import sys
    import types

    mod = types.ModuleType("eeg_explorer.sleep_edf")
    mod.EEG_CHANNELS = channels
    pkg = types.ModuleType("eeg_explorer")
    pkg.sleep_edf = mod
    monkeypatch.setitem(sys.modules, "eeg_explorer", pkg)
    monkeypatch.setitem(sys.modules, "eeg_explorer.sleep_edf", mod)


def test_matching_channel_order_is_accepted(monkeypatch):
    _fake_sleep_edf(monkeypatch, ["EEG Fpz-Cz", "EEG Pz-Oz"])
    extract.assert_lead_channel_order()  # must not raise


def test_reordered_sibling_channels_are_refused(monkeypatch):
    """A silent swap here would invert the entire study; neither isolation check can see it."""
    _fake_sleep_edf(monkeypatch, ["EEG Pz-Oz", "EEG Fpz-Cz"])
    with pytest.raises(AssertionError, match="lead/channel mapping diverged"):
        extract.assert_lead_channel_order()


def test_extra_sibling_channel_is_refused(monkeypatch):
    _fake_sleep_edf(monkeypatch, ["EEG Fpz-Cz", "EEG Pz-Oz", "EOG horizontal"])
    with pytest.raises(AssertionError):
        extract.assert_lead_channel_order()


def test_lead_constants_are_self_consistent():
    assert set(LEADS) == set(LEAD_CHANNELS)
    assert len(LEADS) == 2


def test_build_publishes_only_after_success(tmp_path, monkeypatch):
    """Exercise the real build with synthetic records and an interrupted rerun."""
    import sys
    from types import SimpleNamespace

    import pandas as pd

    from experiments import build_features as build
    from leadshift import data, runio

    for module in (build, data):
        monkeypatch.setattr(module, "PROJECT_ROOT", tmp_path)
    monkeypatch.setattr(runio, "RESULTS_ROOT", tmp_path / "results")
    monkeypatch.setattr(data, "CURRENT", tmp_path / "features/current")
    monkeypatch.setattr(data, "SPLIT_PATH", tmp_path / "splits/telemetry.json")
    records = [
        SimpleNamespace(subject_id=f"S{i}", night=j, record_id=f"{i}-{j}")
        for i in range(22)
        for j in (1, 2)
    ]
    conditions = {(r.subject_id, r.night): ("placebo", "temazepam")[r.night - 1] for r in records}
    adapters = {name: FakeAdapter() for name in extract.ENCODERS}
    for adapter in adapters.values():
        adapter.facts = SimpleNamespace(
            embedding_dim=1,
            sampling_rate_hz=100,
            epoch_input_s=30,
            patch_s=1,
            expected_montage=None,
        )
    monkeypatch.setattr(extract, "telemetry_records", lambda: (records, conditions))
    monkeypatch.setattr(extract, "load_adapters", lambda: adapters)
    monkeypatch.setattr(extract, "encoder_weight_hashes", lambda _: {})
    monkeypatch.setattr(extract, "preprocessing_facts", dict)
    sample = (_epochs(), pd.DataFrame({"sleep_stage": STAGES}), SFREQ)
    loader = SimpleNamespace(load_record=lambda _: sample)
    monkeypatch.setitem(sys.modules, "eeg_explorer", SimpleNamespace(sleep_edf=loader))
    build.main()
    root, key = data.current_store()
    split = data.read_split(data.SPLIT_PATH)
    for rep in extract.REPRESENTATIONS:
        assert len(data.discovery_pairs(root, key, rep, split).subjects) == 16

    def interrupt(_):
        raise RuntimeError("interrupted")

    loader.load_record = interrupt
    with pytest.raises(RuntimeError, match="interrupted"):
        build.main()
    assert data.current_store() == (root, key)
