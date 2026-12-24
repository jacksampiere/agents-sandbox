"""Per-lead feature extraction over the telemetry cohort.

Requires the sibling project's environment, which pins torch, mne and braindecode. The sibling's
``data/`` and ``weights/`` trees are read-only here; its ``cache/`` is deliberately **not** reused,
because those embeddings pass both derivations through one forward pass and pool over the channel
axis, which erases the distinction this study is built on.

``eeg_explorer`` is imported inside functions so this module stays importable (and testable) under
this project's own lighter environment.
"""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np

from leadshift import LEAD_CHANNELS, LEADS
from leadshift.features import eligible_mask, finite_mask, pool_night, welch_band_powers

SIBLING_ROOT = Path(
    os.environ.get(
        "EEG_EXPLORER_ROOT",
        Path(__file__).resolve().parents[3] / "eeg-embedding-explorer",
    )
)
DATA_ROOT = Path(os.environ.get("EEG_DATA_ROOT", SIBLING_ROOT / "data" / "sleep-edfx"))

ENCODERS = ("labram", "cbramod")
SPECTRAL = "spectral"
REPRESENTATIONS = (*ENCODERS, SPECTRAL)


def telemetry_records():
    """Telemetry PSG/hypnogram pairs, and the ``(subject, night) -> condition`` mapping."""
    from eeg_explorer import sleep_edf

    assert_lead_channel_order()
    records = [r for r in sleep_edf.find_records(DATA_ROOT) if r.study == "telemetry"]
    _, conditions = sleep_edf.read_subject_table(DATA_ROOT)
    return records, conditions


def assert_lead_channel_order() -> None:
    """Fail loudly if lead names stop matching the loader's channel order.

    ``LEADS`` indexes the channel axis *positionally*, so this project's F/P labels are correct only
    while ``LEAD_CHANNELS`` agrees element-for-element with the sibling's ``EEG_CHANNELS``. The
    sibling is imported rather than vendored and is not version-pinned, so a reordering there would
    silently swap every label: F vectors would hold Pz-Oz, LaBraM would be told the wrong electrode,
    and the study would invert without any check noticing — neither isolation test can see it,
    because both derive their index from this same constant.
    """
    from eeg_explorer import sleep_edf

    expected = [LEAD_CHANNELS[lead] for lead in LEADS]
    if list(sleep_edf.EEG_CHANNELS) != expected:
        raise AssertionError(
            f"lead/channel mapping diverged: leads {LEADS} imply {expected}, but the loader "
            f"supplies {list(sleep_edf.EEG_CHANNELS)}. Every lead label would be wrong; fix "
            "LEAD_CHANNELS in leadshift/__init__.py before running anything."
        )


def preprocessing_facts() -> dict:
    """Preprocessing actually applied, read from the loader rather than copied as literals."""
    from eeg_explorer import sleep_edf

    return {
        "highpass_hz": sleep_edf.HIGHPASS_HZ,
        "epoch_s": sleep_edf.EPOCH_S,
        "wake_margin_min": sleep_edf.WAKE_MARGIN_MIN,
        "loader_channels": list(sleep_edf.EEG_CHANNELS),
    }


def load_adapters(encoders=ENCODERS) -> dict:
    """Frozen encoder adapters, keyed by name. Loads local weights; imports torch."""
    from eeg_explorer.adapters import load_adapter

    return {name: load_adapter(name) for name in encoders}


def encoder_weight_hashes(adapters: dict) -> dict:
    from eeg_explorer.precompute import _weights_sha256

    return {name: _weights_sha256(a.facts) for name, a in adapters.items()}


def lead_epochs(epochs: np.ndarray, lead: str) -> tuple[np.ndarray, list[str]]:
    """Slice one derivation out of ``(N, 2, T)``, keeping the channel axis.

    The slice preserves ``(N, 1, T)`` so adapters receive the same rank they expect and perform
    their own channel selection against the single name supplied.
    """
    i = LEADS.index(lead)
    return epochs[:, i : i + 1, :], [LEAD_CHANNELS[lead]]


def lead_features(
    epochs: np.ndarray, lead: str, representation: str, adapters: dict, sfreq: float
) -> np.ndarray:
    """Epoch-grain features for one lead and one representation.

    **This is the only place a derivation is selected and represented.** ``night_vectors`` and the
    1A isolation audit both call it, so the audit exercises the production path itself rather than a
    copy of it — a slicing bug cannot pass the audit while corrupting the stored features.
    """
    sliced, channels = lead_epochs(epochs, lead)
    if representation == SPECTRAL:
        return welch_band_powers(sliced[:, 0, :], sfreq)
    return adapters[representation].embed_epochs(sliced, channels, sfreq)


def night_vectors(
    epochs: np.ndarray,
    stages,
    sfreq: float,
    adapters: dict,
) -> tuple[dict[tuple[str, str], np.ndarray], dict]:
    """All per-lead night vectors for one record.

    Returns ``({(representation, lead): (D,) vector}, diagnostics)``.

    A single eligibility mask is shared by every representation and both leads: the stage mask
    intersected with the finite mask of *all* of them. Pooling each representation over its own
    finite mask would let one encoder's bad epoch shift only that representation's night vector, so
    F and P would be means over different physical windows and the difference would enter the lead
    shift ``D`` as an artefact of which epochs were dropped.
    """
    stage_ok = eligible_mask(stages)
    representations = (*adapters, SPECTRAL)

    epoch_features = {
        (rep, lead): lead_features(epochs, lead, rep, adapters, sfreq)
        for lead in LEADS
        for rep in representations
    }

    shared = stage_ok.copy()
    finite_drops: dict[str, int] = {}
    for (rep, lead), feats in epoch_features.items():
        ok = finite_mask(feats)
        finite_drops[f"{rep}:{lead}"] = int((stage_ok & ~ok).sum())
        shared &= ok

    vectors = {key: pool_night(feats, shared) for key, feats in epoch_features.items()}

    diagnostics = {
        "n_epochs_total": len(stage_ok),
        "n_epochs_stage_eligible": int(stage_ok.sum()),
        "n_epochs_wake_excluded": int((~stage_ok).sum()),
        # What was actually pooled, after the shared finite intersection.
        "n_epochs_pooled": int(shared.sum()),
        # Flat scalar columns: a dict column is awkward to query and risks a parquet surprise
        # at the end of a long run.
        **{f"nonfinite_{k.replace(':', '_')}": v for k, v in finite_drops.items()},
    }
    return vectors, diagnostics
