"""Encoder registry — the facts each adapter and the dashboard need, in one place.

How each model's input preparation and embedding extraction were checked against its original code
is documented in the adapter modules (``adapters/cbramod.py``, ``labram.py``, ``bendr.py``); where
to download the weights is in the README.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

from eeg_explorer import REPO_ROOT


@dataclass(frozen=True)
class EncoderFacts:
    name: str
    embedding_dim: int
    sampling_rate_hz: int
    epoch_input_s: int  # raw span each adapter consumes per embedding (the shared 30s epoch)
    patch_s: int | None  # internal patch length, for patch-based models
    expected_montage: str  # short description, recorded in each cache's manifest.json
    pretraining_datasets: tuple[str, ...]  # drives the pretraining-overlap flag
    weights: dict[str, str]  # role -> path relative to the project root

    def weight_path(self, role: str = "model") -> Path:
        return REPO_ROOT / self.weights[role]


_REGISTRY = (
    EncoderFacts(
        name="cbramod",
        embedding_dim=200,
        sampling_rate_hz=200,
        epoch_input_s=30,
        patch_s=1,
        expected_montage="channel-adaptive (convolutional positional encoding over channels)",
        pretraining_datasets=("TUEG",),
        weights={"model": "weights/cbramod/pretrained_weights.pth"},
    ),
    EncoderFacts(
        name="labram",
        embedding_dim=200,
        sampling_rate_hz=200,
        epoch_input_s=30,
        patch_s=1,
        expected_montage="named channels; this checkpoint covers the first 64 of LaBraM's order",
        pretraining_datasets=(
            "BCI Competition IV-1",
            "Emobrain",
            "Grasp and Lift EEG Challenge",
            "Inria BCI Challenge",
            "EEG Motor Movement/Imagery",
            "Raw EEG Data",
            "Resting State EEG Data",
            "SEED series",
            "Siena Scalp EEG Database",
            "SPIS Resting State Dataset",
            "Target Versus Non-Target",
            "TUAR",
            "TUEP",
            "TUSZ",
            "TUSL",
            "self-collected EEG data",
        ),
        weights={"model": "weights/labram/braindecode_labram_base.pt"},
    ),
    EncoderFacts(
        name="bendr",
        embedding_dim=512,
        sampling_rate_hz=256,
        epoch_input_s=30,
        patch_s=None,
        expected_montage="19 10-20 channels + scale channel (dn3 Deep1010 -> To1020)",
        pretraining_datasets=("TUEG v1.1", "TUEG v1.2"),
        weights={
            "encoder": "weights/bendr/encoder.pt",
            "contextualizer": "weights/bendr/contextualizer.pt",
        },
    ),
)


def load_registry() -> dict[str, EncoderFacts]:
    """``{encoder_name: EncoderFacts}`` for every supported encoder."""
    return {facts.name: facts for facts in _REGISTRY}


def pretraining_overlap(viz_dataset: str, pretraining_datasets) -> bool:
    """Honesty guardrail: does the visualization dataset appear in the encoder's pretraining corpus?
    If so, apparent in-distribution separation may reflect memorization.

    Case-insensitive substring match either direction (e.g. ``"TUEG"`` vs ``"TUEG v1.1"``)."""
    v = viz_dataset.strip().lower()
    if not v:
        return False
    return any(v in d.lower() or d.lower() in v for d in pretraining_datasets)
