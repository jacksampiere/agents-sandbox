"""Adapter contract, shared helpers, and the no-op dummy adapter.

The **adapter contract** is the interface every encoder implements: given raw 30s EEG epochs (in
microvolts, at the source sampling rate), resample to the model's rate, select/reorder channels to
its montage, scale to the model's expected input units, window/tile the 30s epoch per the model's
native window, run the forward pass on CPU, and intra-epoch pool sub-windows to one ``(D,)`` vector
per epoch.

Real adapters live in sibling modules and import torch lazily via :func:`load_adapter`, so the
synthetic path (and its tests) never needs to import torch.
"""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Sequence
from fractions import Fraction

import mne
import numpy as np

from eeg_explorer.registry import EncoderFacts, load_registry


class Adapter(ABC):
    """The interface every encoder implements. Facts come from the registry (registry.py)."""

    def __init__(self, facts: EncoderFacts):
        self.facts = facts

    @property
    def name(self) -> str:
        return self.facts.name

    @property
    def embedding_dim(self) -> int:
        return self.facts.embedding_dim

    @abstractmethod
    def embed_epochs(
        self, raw_epochs: np.ndarray, channels: Sequence[str], sfreq: float
    ) -> np.ndarray:
        """Map ``(N, C, T)`` raw 30s epochs in microvolts to ``(N, D)`` float32.

        ``channels`` names the C axis (the channels actually present in the source data) so the
        adapter can select/reorder to the model's montage; ``sfreq`` is the source sampling rate.
        The 30s epoch must be tiled/packed to the model's expected forward input (never
        center-cropped); multiple sub-window outputs are intra-epoch pooled (mean) to one vector.
        """


def resample_epochs(raw_epochs: np.ndarray, sfreq_in: float, sfreq_out: float) -> np.ndarray:
    """Polyphase-resample ``(N, C, T)`` along time. 100 Hz -> 200 Hz is up=2; -> 256 Hz is 64/25."""
    if sfreq_in == sfreq_out:
        return np.asarray(raw_epochs, dtype=np.float32)
    ratio = Fraction(sfreq_out / sfreq_in).limit_denominator(1000)
    out = mne.filter.resample(
        np.asarray(raw_epochs, dtype=np.float64),
        up=ratio.numerator,
        down=ratio.denominator,
        axis=-1,
        method="polyphase",
        verbose="error",
    )
    return out.astype(np.float32)


def bipolar_anchor(channel: str) -> str:
    """Electrode a bipolar derivation is placed at: ``"EEG Fpz-Cz"`` -> ``"FPZ"``.

    Source data here (Sleep-EDF) supplies bipolar derivations, not individually referenced
    electrodes. Each adapter places a derivation at its first (active) electrode — the same
    convention BENDR's own Sleep-EDF config uses (``FPZ: 'EEG Fpz-Cz'``, ``PZ: 'EEG Pz-Oz'``).
    """
    name = channel.upper().removeprefix("EEG").strip()
    return name.split("-")[0].strip()


class DummyAdapter(Adapter):
    """No-op adapter: emits seeded random embeddings of shape ``(N, D)``, ignoring raw content.

    Not a fake real model — a deliberate contract/pipeline probe. It carries no injected structure
    (that is the synthetic *fixture*'s job); it only proves shapes and plumbing.
    """

    def __init__(self, facts: EncoderFacts, seed: int = 0):
        super().__init__(facts)
        self._seed = seed

    def embed_epochs(
        self, raw_epochs: np.ndarray, channels: Sequence[str], sfreq: float
    ) -> np.ndarray:
        n = int(np.asarray(raw_epochs).shape[0])
        rng = np.random.default_rng(self._seed)
        return rng.standard_normal((n, self.embedding_dim)).astype(np.float32)


def dummy_adapter(
    encoder_name: str, registry: dict[str, EncoderFacts] | None = None, seed: int = 0
) -> DummyAdapter:
    reg = registry if registry is not None else load_registry()
    return DummyAdapter(reg[encoder_name], seed=seed)


def load_adapter(encoder_name: str, registry: dict[str, EncoderFacts] | None = None) -> Adapter:
    """Construct the real adapter for ``encoder_name`` (loads local weights; imports torch)."""
    reg = registry if registry is not None else load_registry()
    facts = reg[encoder_name]
    if encoder_name == "cbramod":
        from eeg_explorer.adapters.cbramod import CBraModAdapter

        return CBraModAdapter(facts)
    if encoder_name == "labram":
        from eeg_explorer.adapters.labram import LabramAdapter

        return LabramAdapter(facts)
    if encoder_name == "bendr":
        from eeg_explorer.adapters.bendr import BendrAdapter

        return BendrAdapter(facts)
    raise ValueError(f"no real adapter for {encoder_name!r}")
