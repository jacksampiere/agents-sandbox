"""Shared epoch eligibility, spectral features, night pooling and keyed storage."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from scipy.signal import welch

# Stages excluded from every night vector. "W" is dropped because wake EEG is dominated by artifact
# and eyes-open alpha rather than the pharmacology of interest; the loader has already dropped
# movement and unscorable epochs.
EXCLUDED_STAGES = ("W",)
SLEEP_STAGES = ("N1", "N2", "N3", "REM")

# Fixed engineering choices, specified in advance. Do not tune on labels.
BANDS_HZ = ((0.5, 4.0), (4.0, 8.0), (8.0, 12.0), (12.0, 16.0), (16.0, 25.0))
BAND_NAMES = ("delta", "theta", "alpha", "sigma", "beta")
WELCH_WINDOW_S = 4.0
WELCH_OVERLAP = 0.5
# Positive floor applied to the *integrated* band power (uV^2) before taking logs, so a silent
# channel yields a finite value instead of -inf. Documented rather than tuned.
POWER_FLOOR = 1e-12

# Columns every night-grain store carries alongside its vector; verified on write.
STORE_KEYS = ("cohort", "subject_id", "night", "lead", "representation")


def eligible_mask(stages, exclude=EXCLUDED_STAGES) -> np.ndarray:
    """Boolean mask over epochs: scored sleep, excluding ``exclude``.

    The same mask is applied to every representation of a night, so encoder and spectral vectors
    always describe the identical set of physical windows.
    """
    s = np.asarray(stages, dtype=object)
    return ~np.isin(s, list(exclude))


def finite_mask(epoch_features: np.ndarray) -> np.ndarray:
    """Boolean mask over epochs whose feature vector is entirely finite."""
    return np.isfinite(np.asarray(epoch_features)).all(axis=1)


def welch_band_powers(epochs: np.ndarray, sfreq: float) -> np.ndarray:
    """``(N, T)`` single-lead epochs in uV -> ``(N, 5)`` log band powers.

    Four-second Hann windows at 50% overlap with constant detrending, integrated over each band by
    the trapezoid rule, floored and logged. At 100 Hz the Nyquist limit is 50 Hz, so the 16-25 Hz
    upper band is well inside range.
    """
    x = np.asarray(epochs, dtype=np.float64)
    if x.ndim != 2:
        raise ValueError(f"expected (N, T) single-lead epochs, got shape {x.shape}")
    nperseg = round(WELCH_WINDOW_S * sfreq)
    if nperseg > x.shape[1]:
        raise ValueError(f"Welch window {WELCH_WINDOW_S}s exceeds the {x.shape[1] / sfreq}s epoch")
    if BANDS_HZ[-1][1] > sfreq / 2:
        raise ValueError(f"band edge {BANDS_HZ[-1][1]} Hz exceeds Nyquist {sfreq / 2} Hz")

    freqs, psd = welch(
        x,
        fs=sfreq,
        window="hann",
        nperseg=nperseg,
        noverlap=round(nperseg * WELCH_OVERLAP),
        detrend="constant",
        axis=-1,
    )
    out = np.empty((x.shape[0], len(BANDS_HZ)), dtype=np.float64)
    for j, (lo, hi) in enumerate(BANDS_HZ):
        sel = (freqs >= lo) & (freqs < hi)
        if not sel.any():
            raise ValueError(f"no Welch bins fall in band {lo}-{hi} Hz")
        out[:, j] = np.trapezoid(psd[:, sel], freqs[sel], axis=-1)
    return np.log(np.maximum(out, POWER_FLOOR))


def pool_night(epoch_features: np.ndarray, mask: np.ndarray) -> np.ndarray:
    """Equal-weight mean of the eligible epochs -> one ``(D,)`` night vector."""
    feats = np.asarray(epoch_features, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if len(mask) != len(feats):
        raise ValueError(f"mask length {len(mask)} != {len(feats)} epochs")
    if not mask.any():
        raise ValueError("no eligible epochs to pool")
    return feats[mask].mean(axis=0)


def store_path(root: Path | str, shard: str) -> Path:
    """Path of one store shard. The layout is ``<root>/<representation>/<lead>.parquet``, so
    ``root`` names the representation and ``shard`` names the lead."""
    return Path(root) / f"{shard}.parquet"


def write_night_features(
    root: Path | str, shard: str, rows: list[dict], vectors: np.ndarray
) -> Path:
    """Write one night-grain store shard: keys + metadata + the vectors.

    Vectors are stored as a list column alongside their keys so a single file is self-describing
    and the condition key can be held separately.
    """
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    missing = [k for k in STORE_KEYS if k not in frame.columns]
    if missing:
        raise ValueError(f"store rows are missing required keys {missing}")
    if len(frame) != len(vectors):
        raise ValueError(f"{len(frame)} rows but {len(vectors)} vectors")
    frame["vector"] = [np.asarray(v, dtype=np.float64).tolist() for v in vectors]
    path = store_path(root, shard)
    frame.to_parquet(path, index=False)
    return path


def _read(path, subjects):
    filters = None if subjects is None else [("subject_id", "in", list(subjects))]
    return pd.read_parquet(path, filters=filters)


def read_night_features(root, shard, *, subjects=None):
    """Read aligned keys and vectors, restricting rows before materializing arrays."""
    frame = _read(store_path(root, shard), subjects)
    vectors = np.stack(frame.pop("vector")).astype(np.float64)
    return frame, vectors


def read_condition_key(path, *, subjects=None):
    """Each subject contributes exactly one night per condition."""
    key = _read(path, subjects)
    missing = [c for c in ("subject_id", "night", "condition") if c not in key.columns]
    if missing:
        raise ValueError(f"condition key at {path} is missing columns {missing}")
    dup = key.duplicated(subset=["subject_id", "night"], keep=False)
    if dup.any():
        raise ValueError(
            f"condition key has duplicate (subject, night) rows: "
            f"{sorted({tuple(r) for r in key.loc[dup, ['subject_id', 'night']].to_numpy()})}"
        )
    per_subject = key.groupby("subject_id")["condition"].apply(lambda s: tuple(sorted(s)))
    expected = ("placebo", "temazepam")
    bad = {s: labels for s, labels in per_subject.items() if labels != expected}
    if bad:
        raise ValueError(f"subjects without exactly one night of each condition: {bad}")
    return key


def read_paired_frame(
    feature_root: Path | str,
    representation: str,
    condition_path: Path | str,
    *,
    subjects=None,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Attach conditions by subject and night without disturbing vector order."""
    from leadshift import LEADS

    frames, vectors = [], []
    for lead in LEADS:
        frame, vecs = read_night_features(
            Path(feature_root) / representation, lead, subjects=subjects
        )
        if not (frame["lead"] == lead).all():
            raise ValueError(f"shard {lead!r} of {representation!r} holds rows for another lead")
        if not (frame["representation"] == representation).all():
            raise ValueError("Unexpected representation in shard")
        frames.append(frame)
        vectors.append(vecs)
    frame = pd.concat(frames, ignore_index=True)
    vectors = np.concatenate(vectors, axis=0)

    key = read_condition_key(condition_path, subjects=subjects)
    lookup = key.set_index(["subject_id", "night"])["condition"]
    index = pd.MultiIndex.from_frame(frame[["subject_id", "night"]])
    frame = frame.assign(condition=lookup.reindex(index).to_numpy())
    unlabelled = frame.loc[frame["condition"].isna(), ["subject_id", "night"]]
    if len(unlabelled):
        raise ValueError(
            f"nights absent from the condition key: "
            f"{sorted({tuple(r) for r in unlabelled.to_numpy()})}"
        )
    return frame, vectors
