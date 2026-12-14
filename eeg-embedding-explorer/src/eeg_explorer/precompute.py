"""Precompute — the build-time forward pass + pooling that populates the cache.

Run once to materialize embeddings; the dashboard then reads caches and projects on the fly. All
entry points write the *same* cache layout:

- ``build_sleep_edf_caches`` — real encoders over Sleep-EDF (the default ``DATASET``).
- ``build_synthetic_caches`` — the structured synthetic fixture per encoder (no data or weights
  needed; used by the tests and for trying the dashboard without downloads).
- ``precompute_from_adapter`` — run any :class:`~eeg_explorer.adapters.Adapter` over raw epochs.

Config lives in the constants below (edit, then run):
``PYTHONPATH=src uv run python -m eeg_explorer.precompute``.
"""

from __future__ import annotations

import hashlib
import shutil
import time
from collections.abc import Sequence
from dataclasses import asdict
from datetime import timezone
from pathlib import Path

import numpy as np
import pandas as pd

from eeg_explorer import REPO_ROOT, sleep_edf
from eeg_explorer.adapters import Adapter, load_adapter
from eeg_explorer.cache import cache_root, labels_path, list_encoders, write_cache, write_manifest
from eeg_explorer.labels import write_labels
from eeg_explorer.pooling import pool_embeddings
from eeg_explorer.registry import EncoderFacts, load_registry
from eeg_explorer.synthetic import DEFAULT_CONFIG, SyntheticConfig, generate_fixture

# --- config (edit here) ---
DATASET = "sleep-edf"  # "sleep-edf" | "synthetic"
DATA_ROOT = REPO_ROOT / "data" / "sleep-edfx"
ENCODERS: tuple[str, ...] = ("cbramod", "labram", "bendr")
RECORD_LIMIT: int | None = None  # e.g. 2 for a quick end-to-end check
POOLINGS_TO_BUILD: tuple[str, ...] = ("mean", "max")

SLEEP_EDF_NAME = "Sleep-EDF"  # drives the pretraining-overlap flag
_EPOCH_INDEX_COLS = ["epoch_id", "record_id", "subject_id"]


def _encoder_seed(base_seed: int, name: str) -> int:
    """Stable per-encoder offset so equal-dim encoders (CBraMod & LaBraM are both 200-D) differ."""
    return base_seed + (sum(ord(c) for c in name) % 997)


def _write_grain_caches(
    encoder: str,
    epoch_embeddings: np.ndarray,
    epoch_index: pd.DataFrame,
    root: Path,
    poolings: Sequence[str],
) -> None:
    write_cache(encoder, "epoch", epoch_embeddings, epoch_index[_EPOCH_INDEX_COLS], root=root)
    for grain in ("record", "subject"):
        for pooling in poolings:
            pooled, index = pool_embeddings(epoch_embeddings, epoch_index, grain, pooling)
            write_cache(encoder, grain, pooled, index, pooling=pooling, root=root)


def _clear_spaces(root: Path) -> None:
    """Remove previously built embedding spaces (only dirs holding a manifest.json) under root."""
    for name in list_encoders(root):
        shutil.rmtree(root / name)


def _manifest(
    facts: EncoderFacts, *, source_dataset: str, poolings: Sequence[str], extra: dict | None = None
) -> dict:
    manifest = {
        "encoder": facts.name,
        "embedding_dim": facts.embedding_dim,
        "source_dataset": source_dataset,
        "pretraining_datasets": list(facts.pretraining_datasets),
        "preprocessing": {
            "epoch_input_s": facts.epoch_input_s,
            "sampling_rate_hz": facts.sampling_rate_hz,
            "expected_montage": facts.expected_montage,
        },
        "poolings": list(poolings),
        "generated_utc": pd.Timestamp.now(tz=timezone.utc).isoformat(),
    }
    if extra:
        manifest.update(extra)
    return manifest


def _weights_sha256(facts: EncoderFacts) -> dict[str, str]:
    """SHA-256 of each weight file the encoder loads, keyed by file name."""
    hashes = {}
    for role in facts.weights:
        path = facts.weight_path(role)
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                digest.update(chunk)
        hashes[path.name] = digest.hexdigest()
    return hashes


def build_synthetic_caches(
    root: Path | str | None = None,
    labels_out: Path | str | None = None,
    config: SyntheticConfig = DEFAULT_CONFIG,
    poolings: Sequence[str] = POOLINGS_TO_BUILD,
) -> dict[str, EncoderFacts]:
    """Materialize the synthetic fixture into the cache for every registered encoder."""
    root = Path(root) if root is not None else cache_root()
    labels_out = Path(labels_out) if labels_out is not None else labels_path()
    registry = load_registry()

    labels_written = False
    for name, facts in registry.items():
        seed = _encoder_seed(config.seed, name)
        fixture = generate_fixture(facts.embedding_dim, config, seed=seed)
        _write_grain_caches(name, fixture.embeddings, fixture.epoch_index, root, poolings)
        extra = {
            "synthetic": True,
            "subset": "generated-from-seed",
            "synthetic_config": asdict(config),
            "seed": seed,
        }
        write_manifest(
            name,
            _manifest(facts, source_dataset="synthetic", poolings=poolings, extra=extra),
            root=root,
        )
        if not labels_written:  # labels are shared across encoders (same fixture metadata)
            labels_out.parent.mkdir(parents=True, exist_ok=True)
            write_labels(fixture.labels, labels_out)
            labels_written = True
    return registry


def build_sleep_edf_caches(
    data_root: Path | str = DATA_ROOT,
    encoders: Sequence[str] = ENCODERS,
    root: Path | str | None = None,
    labels_out: Path | str | None = None,
    poolings: Sequence[str] = POOLINGS_TO_BUILD,
    record_limit: int | None = RECORD_LIMIT,
    adapters: dict[str, Adapter] | None = None,
) -> pd.DataFrame:
    """Run each encoder over every Sleep-EDF record; write caches + labels. Returns epoch index.

    Records are processed one at a time (all encoders per record) so raw signal never has to be
    held in memory for the whole dataset. ``adapters`` may be injected (tests use dummies).
    """
    root = Path(root) if root is not None else cache_root()
    labels_out = Path(labels_out) if labels_out is not None else labels_path()
    registry = load_registry()
    records = sleep_edf.find_records(data_root)[:record_limit]
    if not records:
        raise FileNotFoundError(f"no Sleep-EDF records under {data_root} (see README)")
    subjects, conditions = sleep_edf.read_subject_table(data_root)
    if adapters is None:
        adapters = {name: load_adapter(name, registry) for name in encoders}

    embeddings: dict[str, list[np.ndarray]] = {name: [] for name in adapters}
    indices, labels, sfreqs = [], [], set()
    t0 = time.time()
    for i, rec in enumerate(records, 1):
        epochs, index, sfreq = sleep_edf.load_record(rec)
        for name, adapter in adapters.items():
            embeddings[name].append(adapter.embed_epochs(epochs, sleep_edf.EEG_CHANNELS, sfreq))
        indices.append(index)
        sfreqs.add(sfreq)
        labels.append(sleep_edf.record_labels(rec, index, conditions))
        print(
            f"[{i}/{len(records)}] {rec.record_id}: {len(index)} epochs "
            f"({time.time() - t0:.0f}s elapsed)",
            flush=True,
        )

    epoch_index = pd.concat(indices, ignore_index=True)
    all_labels = pd.concat(
        labels + [sleep_edf.subject_labels(subjects, epoch_index["subject_id"].unique())],
        ignore_index=True,
    )

    _clear_spaces(root)
    for name, adapter in adapters.items():
        _write_grain_caches(name, np.vstack(embeddings[name]), epoch_index, root, poolings)
        extra = {
            "synthetic": False,
            "subset": [r.record_id for r in records],
            "channels": sleep_edf.EEG_CHANNELS,
            "source_sfreq_hz": sorted(sfreqs),
            "highpass_hz": sleep_edf.HIGHPASS_HZ,
            "wake_margin_min": sleep_edf.WAKE_MARGIN_MIN,
            "weights_hash": _weights_sha256(adapter.facts),
        }
        write_manifest(
            name,
            _manifest(adapter.facts, source_dataset=SLEEP_EDF_NAME, poolings=poolings, extra=extra),
            root=root,
        )
    labels_out.parent.mkdir(parents=True, exist_ok=True)
    write_labels(all_labels, labels_out)
    return epoch_index


def precompute_from_adapter(
    adapter: Adapter,
    raw_epochs: np.ndarray,
    channels: Sequence[str],
    sfreq: float,
    epoch_index: pd.DataFrame,
    root: Path | str | None = None,
    poolings: Sequence[str] = POOLINGS_TO_BUILD,
    source_dataset: str = "unspecified",
    manifest_extra: dict | None = None,
) -> np.ndarray:
    """Run an adapter over raw 30s epochs and write all grain caches. Returns epoch embeddings."""
    root = Path(root) if root is not None else cache_root()
    epoch_embeddings = adapter.embed_epochs(raw_epochs, channels, sfreq)
    _write_grain_caches(adapter.name, epoch_embeddings, epoch_index, root, poolings)
    write_manifest(
        adapter.name,
        _manifest(
            adapter.facts, source_dataset=source_dataset, poolings=poolings, extra=manifest_extra
        ),
        root=root,
    )
    return epoch_embeddings


def main() -> None:
    if DATASET == "synthetic":
        build_synthetic_caches()
    elif DATASET == "sleep-edf":
        build_sleep_edf_caches()
    else:
        raise ValueError(f"unknown DATASET {DATASET!r}")
    print(f"Caches written to {cache_root()}; labels to {labels_path()}")


if __name__ == "__main__":
    main()
