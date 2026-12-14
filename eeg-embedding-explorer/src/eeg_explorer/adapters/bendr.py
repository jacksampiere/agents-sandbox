"""BENDR adapter — project-local architecture (no dn3), original encoder + contextualizer weights.

Input preparation reproduces the original dn3 pipeline BENDR was trained and evaluated with
(checked against the dn3 source, tag v0.2-alpha era, commit 4d477fe; BSD-3-Clause, SPOClab-ca):

1. ``MappingDeep1010`` (``dn3/transforms/instance.py``): each channel is placed at its Deep1010
   slot; the whole **EEG block** (77 slots, empty ones zero) is min-max scaled to [-1, 1] as one
   unit (``dn3/utils.py: min_max_normalize``); unused slots are re-zeroed; the scale slot gets
   ``2 * (min((x.max() - x.min()) / max_scale, 1) - 0.5)``, computed on the raw trial in volts
   (dn3 reads with ``raw.get_data()``) with ``max_scale = data_max - data_min`` from the dataset
   config.
2. ``TemporalInterpolation``: resampled to 256 Hz by **nearest-neighbour** interpolation
   (``torch.nn.functional.interpolate``, mode ``"nearest"``) — not polyphase filtering.
3. ``To1020``: keeps the 19 10-20 channels below plus the scale channel (last) -> 20 inputs,
   matching ``encoder.pt`` (``ConvEncoderBENDR(len(To1020.EEG_20_div) + 1, ...)`` in pretrain.py).

For Sleep-EDF this matches BENDR's own downstream config (``configs/downstream_datasets.yml``):
Fpz-Cz is renamed FPZ, Pz-Oz PZ. FPZ is not among the 19 ``To1020`` channels, so — exactly as in
the original evaluation — Fpz-Cz only influences the joint min-max range and is then dropped; the
encoder sees PZ plus the scale channel.

Extraction matches ``BENDRClassification.features_forward``: ``context[:, :, -1]`` (the last
position of the contextualizer output), a 512-d vector per 30s window (7680 samples, one pass).

Known deviations from the original Sleep-EDF evaluation: the loader's shared 0.3 Hz high-pass
(dn3's config applies none), and the scale is computed over the EEG channels passed in rather than
also the horizontal EOG channel dn3 loaded — the scale is ~-1 either way because Sleep-EDF's
configured ``max_scale`` is ~8926 (in volts).
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import torch
import torch.nn.functional as F

from eeg_explorer.adapters import Adapter, bipolar_anchor
from eeg_explorer.adapters.bendr_arch import BENDRContextualizer, ConvEncoderBENDR
from eeg_explorer.registry import EncoderFacts

BATCH_SIZE = 16
ENCODER_H = 512
CONTEXTUALIZER_HIDDEN = 3076
# dn3 DEEP_1010_CHS_LISTING, EEG block (indices 0-76).
DEEP1010_EEG = (
    "NZ", "FP1", "FPZ", "FP2", "AF7", "AF3", "AFZ", "AF4", "AF8",
    "F9", "F7", "F5", "F3", "F1", "FZ", "F2", "F4", "F6", "F8", "F10",
    "FT9", "FT7", "FC5", "FC3", "FC1", "FCZ", "FC2", "FC4", "FC6", "FT8", "FT10",
    "T9", "T7", "T3", "C5", "C3", "C1", "CZ", "C2", "C4", "C6", "T4", "T8", "T10",
    "TP9", "TP7", "CP5", "CP3", "CP1", "CPZ", "CP2", "CP4", "CP6", "TP8", "TP10",
    "P9", "P7", "T5", "P5", "P3", "P1", "PZ", "P2", "P4", "P6", "T6", "P8", "P10",
    "PO7", "PO3", "POZ", "PO4", "PO8", "O1", "OZ", "O2", "IZ",
)  # fmt: skip
# dn3 To1020.EEG_20_div; the scale channel follows as the 20th input.
TO1020_CHANNELS = (
    "FP1", "FP2", "F7", "F3", "FZ", "F4", "F8", "T7", "C3", "CZ",
    "C4", "T8", "T5", "P3", "PZ", "P4", "T6", "O1", "O2",
)  # fmt: skip
N_INPUT = len(TO1020_CHANNELS) + 1
# BENDR configs/downstream_datasets.yml, sleep-edf: data_max - data_min.
SLEEP_EDF_MAX_SCALE = 4460.6 - (-4465.7)


class BendrAdapter(Adapter):
    def __init__(self, facts: EncoderFacts):
        super().__init__(facts)
        self.sfreq = float(facts.sampling_rate_hz)
        self.n_times = int(facts.epoch_input_s * self.sfreq)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", FutureWarning)  # torch weight_norm deprecation
            self.encoder = ConvEncoderBENDR(N_INPUT, encoder_h=ENCODER_H)
            self.contextualizer = BENDRContextualizer(
                ENCODER_H, hidden_feedforward=CONTEXTUALIZER_HIDDEN
            )
            self.encoder.load(facts.weight_path("encoder"), strict=True)
            self.contextualizer.load(facts.weight_path("contextualizer"), strict=True)
        self.encoder.eval()
        self.contextualizer.eval()

    @staticmethod
    def _layout(channels: Sequence[str]) -> tuple[list[int], list[tuple[int, int]]]:
        """Source indices in the Deep1010 EEG block, and (source, input slot) pairs kept by To1020."""
        anchors = [bipolar_anchor(ch) for ch in channels]
        unmapped = [ch for ch, a in zip(channels, anchors) if a not in DEEP1010_EEG]
        if unmapped:
            warnings.warn(
                f"BENDR: {unmapped} not in the Deep1010 EEG layout; ignored", stacklevel=3
            )
        in_block = [i for i, a in enumerate(anchors) if a in DEEP1010_EEG]
        kept = [
            (i, TO1020_CHANNELS.index(anchors[i]))
            for i in in_block
            if anchors[i] in TO1020_CHANNELS
        ]
        if not kept:
            raise ValueError(f"BENDR: none of {list(channels)} map to its 10-20 input channels")
        return in_block, kept

    def model_input(self, raw_epochs: np.ndarray, channels: Sequence[str], sfreq: float):
        """``(N, C, T)`` microvolts at ``sfreq`` -> ``(N, 20, 7680)`` BENDR input tensor."""
        in_block, kept = self._layout(channels)
        x = np.asarray(raw_epochs, dtype=np.float64)
        n, _, t = x.shape
        if t != round(self.facts.epoch_input_s * sfreq):
            raise ValueError(f"BENDR expects {self.facts.epoch_input_s}s epochs, got {t / sfreq}s")

        # Scale channel: relative amplitude of the raw trial (volts) vs the dataset's range.
        range_volts = (x.max(axis=(1, 2)) - x.min(axis=(1, 2))) * 1e-6
        scale = 2 * (np.minimum(range_volts / SLEEP_EDF_MAX_SCALE, 1.0) - 0.5)

        # Joint min-max over the Deep1010 EEG block; its empty slots are zero, so 0 is in range.
        block = x[:, in_block, :]
        lo = np.minimum(block.min(axis=(1, 2)), 0.0)[:, None, None]
        hi = np.maximum(block.max(axis=(1, 2)), 0.0)[:, None, None]
        span = hi - lo
        norm = np.where(span > 0, 2 * (block - lo) / np.where(span > 0, span, 1.0) - 1, 0.0)

        out = np.zeros((n, N_INPUT, t), dtype=np.float32)
        for i, slot in kept:
            out[:, slot, :] = norm[:, in_block.index(i), :]
        out[:, -1, :] = scale[:, None]
        resampled = F.interpolate(torch.from_numpy(out), size=self.n_times, mode="nearest")
        return resampled

    @torch.no_grad()
    def embed_epochs(
        self, raw_epochs: np.ndarray, channels: Sequence[str], sfreq: float
    ) -> np.ndarray:
        x = self.model_input(raw_epochs, channels, sfreq)
        out = np.empty((len(x), self.embedding_dim), dtype=np.float32)
        with warnings.catch_warnings():
            # Original Dropout2d on 3D input; inactive in eval mode, but torch warns on shape.
            warnings.filterwarnings("ignore", message="dropout2d")
            for start in range(0, len(x), BATCH_SIZE):
                context = self.contextualizer(self.encoder(x[start : start + BATCH_SIZE]))
                out[start : start + BATCH_SIZE] = context[:, :, -1].numpy()
        return out
