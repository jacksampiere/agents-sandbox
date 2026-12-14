"""Sleep-EDF Expanded loader — raw 30s epochs + long-format labels for the real-data path.

Expected layout (see README for the download commands):

    data/sleep-edfx/SC-subjects.xls, ST-subjects.xls
    data/sleep-edfx/sleep-cassette/SC4ssN?0-PSG.edf + SC4ssN??-Hypnogram.edf
    data/sleep-edfx/sleep-telemetry/ST7ssN?0-PSG.edf + ST7ssN??-Hypnogram.edf

Per record: the two EEG derivations (Fpz-Cz, Pz-Oz; 100 Hz) are read, high-passed at 0.3 Hz to
remove drift, and cut into 30s epochs aligned to the hypnogram. Stages follow AASM (R&K stages 3
and 4 merged into N3; "Sleep stage ?" and "Movement time" epochs dropped). Long wake periods at the
ends of the ~20h cassette recordings are trimmed to ``WAKE_MARGIN_MIN`` around the sleep period.

Labels (all real, read or computed from the dataset — nothing synthesized):
- epoch: ``sleep_stage``
- record: ``night`` (1st/2nd), ``condition`` (telemetry: placebo / temazepam; cassette: none),
  ``total_sleep_h``, ``n3_pct``, ``rem_pct`` (computed from the trimmed hypnogram)
- subject: ``age``, ``sex``, ``study`` (cassette = healthy ageing study; telemetry = temazepam study)
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path

import mne
import numpy as np
import pandas as pd

from eeg_explorer.labels import LABEL_COLUMNS

EEG_CHANNELS = ["EEG Fpz-Cz", "EEG Pz-Oz"]
EPOCH_S = 30
HIGHPASS_HZ = 0.3
WAKE_MARGIN_MIN = 30
STAGE_MAP = {
    "Sleep stage W": "W",
    "Sleep stage 1": "N1",
    "Sleep stage 2": "N2",
    "Sleep stage 3": "N3",
    "Sleep stage 4": "N3",
    "Sleep stage R": "REM",
}
_PSG_RE = re.compile(r"^(?P<record>(?P<study>SC4|ST7)(?P<subject>\d{2})(?P<night>\d))..-PSG\.edf$")
_STUDY = {"SC4": "cassette", "ST7": "telemetry"}


@dataclass(frozen=True)
class Record:
    record_id: str  # e.g. "SC4001"
    subject_id: str  # e.g. "SC-00" (cassette and telemetry subjects are different people)
    study: str  # "cassette" | "telemetry"
    night: int
    psg: Path
    hypnogram: Path


def find_records(root: Path | str) -> list[Record]:
    """All PSG/hypnogram pairs under ``root``, sorted by record id."""
    records = []
    for psg in sorted(Path(root).glob("sleep-*/*-PSG.edf")):
        m = _PSG_RE.match(psg.name)
        if m is None:
            continue
        hyps = sorted(psg.parent.glob(f"{m['record']}*-Hypnogram.edf"))
        if len(hyps) != 1:
            raise FileNotFoundError(f"expected one hypnogram for {psg.name}, found {len(hyps)}")
        study = _STUDY[m["study"]]
        records.append(
            Record(
                record_id=m["record"],
                subject_id=f"{m['study'][:2]}-{m['subject']}",
                study=study,
                night=int(m["night"]),
                psg=psg,
                hypnogram=hyps[0],
            )
        )
    return records


def read_subject_table(root: Path | str) -> tuple[pd.DataFrame, dict[tuple[str, int], str]]:
    """Subject metadata ``[subject_id, age, sex, study]`` and telemetry ``(subject, night) -> drug``.

    The two spreadsheets code sex oppositely: cassette ``sex (F=1)`` (1=F, 2=M); telemetry
    ``M1/F2`` (1=M, 2=F).
    """
    root = Path(root)
    sc = pd.read_excel(root / "SC-subjects.xls")
    sc = sc.drop_duplicates("subject")
    sc_rows = pd.DataFrame(
        {
            "subject_id": [f"SC-{int(s):02d}" for s in sc["subject"]],
            "age": sc["age"].astype(int).to_numpy(),
            "sex": sc["sex (F=1)"].map({1: "F", 2: "M"}).to_numpy(),
            "study": "cassette",
        }
    )

    st = pd.read_excel(root / "ST-subjects.xls", header=None, skiprows=2)
    st.columns = ["nr", "age", "sex", "placebo_night", "placebo_lights_off", "temazepam_night", "x"]
    st = st.dropna(subset=["nr"])
    st_rows = pd.DataFrame(
        {
            "subject_id": [f"ST-{int(s):02d}" for s in st["nr"]],
            "age": st["age"].astype(int).to_numpy(),
            "sex": st["sex"].astype(int).map({1: "M", 2: "F"}).to_numpy(),
            "study": "telemetry",
        }
    )
    conditions: dict[tuple[str, int], str] = {}
    for _, row in st.iterrows():
        sid = f"ST-{int(row['nr']):02d}"
        conditions[(sid, int(row["placebo_night"]))] = "placebo"
        conditions[(sid, int(row["temazepam_night"]))] = "temazepam"
    return pd.concat([sc_rows, st_rows], ignore_index=True), conditions


def _stage_epochs(annotations: mne.Annotations) -> list[tuple[float, str]]:
    """``(onset_s, stage)`` for every scored 30s epoch, in time order."""
    out = []
    for onset, duration, desc in zip(
        annotations.onset, annotations.duration, annotations.description
    ):
        stage = STAGE_MAP.get(desc)
        if stage is None:
            continue
        for k in range(int(duration // EPOCH_S)):
            out.append((float(onset) + k * EPOCH_S, stage))
    return sorted(out)


def _trim_wake(stages: list[str]) -> slice:
    sleep = [i for i, s in enumerate(stages) if s != "W"]
    if not sleep:
        raise ValueError("record contains no scored sleep")
    margin = WAKE_MARGIN_MIN * 60 // EPOCH_S
    return slice(max(0, sleep[0] - margin), sleep[-1] + margin + 1)


def load_record(record: Record) -> tuple[np.ndarray, pd.DataFrame, float]:
    """Return ``(epochs (N, 2, 3000) float32 in uV, epoch index, sfreq)`` for one record.

    The epoch index carries ``[epoch_id, record_id, subject_id, sleep_stage]``.
    """
    raw = mne.io.read_raw_edf(record.psg, include=EEG_CHANNELS, preload=True, verbose="error")
    raw.filter(l_freq=HIGHPASS_HZ, h_freq=None, verbose="error")
    sfreq = float(raw.info["sfreq"])
    data = raw.get_data(picks=EEG_CHANNELS) * 1e6  # volts -> microvolts

    scored = _stage_epochs(mne.read_annotations(record.hypnogram))
    n_samp = int(EPOCH_S * sfreq)
    scored = [(t, s) for t, s in scored if int(round(t * sfreq)) + n_samp <= data.shape[1]]
    keep = scored[_trim_wake([s for _, s in scored])]

    starts = np.array([int(round(t * sfreq)) for t, _ in keep])
    epochs = np.stack([data[:, s : s + n_samp] for s in starts]).astype(np.float32)
    index = pd.DataFrame(
        {
            "epoch_id": [f"{record.record_id}-E{int(t // EPOCH_S):04d}" for t, _ in keep],
            "record_id": record.record_id,
            "subject_id": record.subject_id,
            "sleep_stage": [s for _, s in keep],
        }
    )
    return epochs, index, sfreq


def _rows(ids, granularity: str, attribute: str, values) -> pd.DataFrame:
    ids = list(ids)
    values = list(values) if not np.isscalar(values) else [values] * len(ids)
    return pd.DataFrame(
        {
            "id": ids,
            "granularity": granularity,
            "attribute_name": attribute,
            "value": [str(v) for v in values],
        }
    )


def record_labels(
    record: Record, epoch_index: pd.DataFrame, conditions: dict[tuple[str, int], str]
) -> pd.DataFrame:
    """Epoch- and record-level labels for one loaded record (long format)."""
    stages = epoch_index["sleep_stage"]
    asleep = stages != "W"
    n_sleep = int(asleep.sum())
    rid = [record.record_id]
    night = "1st night" if record.night == 1 else "2nd night"
    condition = conditions.get((record.subject_id, record.night), "none (cassette)")
    return pd.concat(
        [
            _rows(epoch_index["epoch_id"], "epoch", "sleep_stage", stages),
            _rows(rid, "record", "night", night),
            _rows(rid, "record", "condition", condition),
            _rows(rid, "record", "total_sleep_h", round(n_sleep * EPOCH_S / 3600, 2)),
            _rows(rid, "record", "n3_pct", round(100 * (stages == "N3").sum() / n_sleep, 1)),
            _rows(rid, "record", "rem_pct", round(100 * (stages == "REM").sum() / n_sleep, 1)),
        ],
        ignore_index=True,
    )[LABEL_COLUMNS]


def subject_labels(subjects: pd.DataFrame, subject_ids) -> pd.DataFrame:
    """Subject-level labels (age, sex, study) for the given subject ids (long format)."""
    sub = subjects[subjects["subject_id"].isin(set(subject_ids))]
    missing = set(subject_ids) - set(sub["subject_id"])
    if missing:
        raise KeyError(f"no subject metadata for {sorted(missing)}")
    return pd.concat(
        [_rows(sub["subject_id"], "subject", attr, sub[attr]) for attr in ("age", "sex", "study")],
        ignore_index=True,
    )[LABEL_COLUMNS]
