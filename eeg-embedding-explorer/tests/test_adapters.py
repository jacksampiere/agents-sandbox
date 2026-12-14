"""Real encoder adapters — plumbing checks with local weights (see README for the weight files).

Random input carries no structure: these assert loading (strict, local, CPU), shapes, finiteness,
and that tiling/pooling yields one vector per 30s epoch. They do not assert embedding quality.
"""

import numpy as np
import pytest
import torch

from eeg_explorer.adapters import bipolar_anchor, load_adapter, resample_epochs
from eeg_explorer.registry import load_registry

CHANNELS = ["EEG Fpz-Cz", "EEG Pz-Oz"]
SFREQ = 100.0


@pytest.fixture(scope="module")
def registry():
    return load_registry()


@pytest.fixture(scope="module")
def raw():
    # 3 epochs x 2 channels x 30s @ 100 Hz, EEG-like amplitude (tens of uV).
    return (np.random.default_rng(0).standard_normal((3, 2, 3000)) * 30).astype(np.float32)


def test_bipolar_anchor():
    assert bipolar_anchor("EEG Fpz-Cz") == "FPZ"
    assert bipolar_anchor("EEG Pz-Oz") == "PZ"
    assert bipolar_anchor("C3") == "C3"


def test_resample_lengths(raw):
    assert resample_epochs(raw, 100, 200).shape == (3, 2, 6000)
    assert resample_epochs(raw, 100, 256).shape == (3, 2, 7680)


@pytest.mark.parametrize("name", ["cbramod", "labram", "bendr"])
def test_adapter_smoke(name, registry, raw):
    adapter = load_adapter(name, registry)
    out = adapter.embed_epochs(raw, CHANNELS, SFREQ)
    assert out.shape == (3, registry[name].embedding_dim)
    assert out.dtype == np.float32
    assert np.isfinite(out).all()
    # Distinct inputs give distinct embeddings (the forward pass actually reads the signal).
    assert not np.allclose(out[0], out[1])
    # Batching does not change results: one epoch alone == the same epoch in a batch.
    alone = adapter.embed_epochs(raw[:1], CHANNELS, SFREQ)
    np.testing.assert_allclose(alone[0], out[0], rtol=1e-4, atol=1e-5)


def test_labram_epoch_is_mean_of_6s_tiles(registry, raw):
    """30s epoch = mean over five 6s windows, each embedded independently."""
    adapter = load_adapter("labram", registry)
    epoch_vec = adapter.embed_epochs(raw[:1], CHANNELS, SFREQ)[0]
    x = resample_epochs(raw[:1], SFREQ, 200) / 100.0
    with torch.no_grad():
        tiles = [
            adapter.model(
                torch.from_numpy(x[:, :, k * 1200 : (k + 1) * 1200]), ch_names=["FPZ", "PZ"]
            )
            for k in range(5)
        ]
    np.testing.assert_allclose(epoch_vec, torch.cat(tiles).mean(0).numpy(), rtol=1e-4, atol=1e-5)


def test_labram_rejects_untrained_channel_rows(registry, raw):
    adapter = load_adapter("labram", registry)
    with pytest.raises(ValueError, match="no trained LaBraM position embedding"):
        adapter.embed_epochs(raw, ["O1", "O2"], SFREQ)  # rows beyond the checkpoint's 64


def test_bendr_input_matches_dn3_layout(registry, raw):
    """dn3 pipeline: joint min-max over the Deep1010 EEG block, nearest upsampling, To1020.

    Equality with dn3's own transforms on real epochs was checked against the dn3 source when the
    adapter was written; this pins the properties that check established.
    """
    adapter = load_adapter("bendr", registry)
    x = adapter.model_input(raw, CHANNELS, SFREQ).numpy()
    assert x.shape == (3, 20, 7680)
    # Only PZ (To1020 index 14) and the scale channel (last) are populated; FPZ is not in To1020.
    used = np.flatnonzero(np.abs(x).sum(axis=(0, 2)))
    assert used.tolist() == [14, 19]
    assert x[:, 14].min() >= -1 and x[:, 14].max() <= 1
    # FPZ still shapes the normalization: PZ alone would span exactly [-1, 1].
    fpz_wider = np.abs(raw[:, 0]).max(axis=1) > np.abs(raw[:, 1]).max(axis=1)
    pz_span = x[:, 14].max(axis=1) - x[:, 14].min(axis=1)
    assert (pz_span[fpz_wider] < 2).all()
    # Sleep-EDF's configured max_scale (~8926, in volts) puts the scale channel at ~-1.
    np.testing.assert_allclose(x[:, 19], -1.0, atol=1e-6)
    # Nearest-neighbour upsampling 100 -> 256 Hz repeats source samples (no new values).
    assert len(np.unique(x[0, 14])) <= 3000
