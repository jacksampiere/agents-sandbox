"""Sleep-EDF loader and real-data precompute path (needs data/sleep-edfx, see README)."""

import numpy as np
import pytest

from eeg_explorer import cache, sleep_edf
from eeg_explorer.adapters import dummy_adapter
from eeg_explorer.labels import available_labels_for_granularity, broadcast_labels, read_labels
from eeg_explorer.precompute import DATA_ROOT, build_sleep_edf_caches
from eeg_explorer.registry import load_registry


@pytest.fixture(scope="module")
def records():
    return sleep_edf.find_records(DATA_ROOT)


@pytest.fixture(scope="module")
def subject_table():
    return sleep_edf.read_subject_table(DATA_ROOT)


def test_find_records(records):
    ids = {r.record_id for r in records}
    assert len(records) == 36  # 10 cassette subjects x 2 nights + 8 telemetry subjects x 2
    assert {"SC4001", "SC4092", "ST7011", "ST7092"} <= ids
    sc = next(r for r in records if r.record_id == "SC4012")
    assert (sc.subject_id, sc.study, sc.night) == ("SC-01", "cassette", 2)


def test_subject_table_sex_coding(subject_table):
    subjects, conditions = subject_table
    by_id = subjects.set_index("subject_id")
    # Cassette codes 1=F; telemetry codes 1=M. Values checked against the spreadsheets.
    assert by_id.loc["SC-00", "sex"] == "F" and by_id.loc["SC-00", "age"] == 33
    assert by_id.loc["ST-01", "sex"] == "M" and by_id.loc["ST-01", "age"] == 60
    assert by_id.loc["ST-02", "sex"] == "F"
    assert conditions[("ST-01", 1)] == "placebo" and conditions[("ST-01", 2)] == "temazepam"
    assert conditions[("ST-02", 1)] == "temazepam"


def test_subject_labels_rejects_unknown_subject(subject_table):
    subjects, _ = subject_table
    with pytest.raises(KeyError, match="SC-99"):
        sleep_edf.subject_labels(subjects, ["SC-00", "SC-99"])


def test_trim_wake_keeps_margin_and_rejects_all_wake():
    margin = sleep_edf.WAKE_MARGIN_MIN * 60 // sleep_edf.EPOCH_S
    stages = ["W"] * 100 + ["N2"] * 10 + ["W"] * 100
    kept = stages[sleep_edf._trim_wake(stages)]
    assert len(kept) == 10 + 2 * margin
    with pytest.raises(ValueError, match="no scored sleep"):
        sleep_edf._trim_wake(["W"] * 10)


def test_load_record(records):
    rec = next(r for r in records if r.record_id == "SC4001")
    epochs, index, sfreq = sleep_edf.load_record(rec)
    assert sfreq == 100.0
    assert epochs.shape == (len(index), 2, 3000)
    assert epochs.dtype == np.float32 and np.isfinite(epochs).all()
    assert set(index["sleep_stage"]) == {"W", "N1", "N2", "N3", "REM"}
    assert index["epoch_id"].is_unique
    # Wake trimming: at most WAKE_MARGIN_MIN of wake before the first sleep epoch.
    first_sleep = int(np.argmax(index["sleep_stage"].to_numpy() != "W"))
    assert first_sleep <= sleep_edf.WAKE_MARGIN_MIN * 2
    # Microvolt scale (not volts).
    assert 5 < np.median(np.abs(epochs)) < 200


def test_build_sleep_edf_caches_with_dummy_adapters(tmp_path, records):
    registry = load_registry()
    adapters = {n: dummy_adapter(n, registry) for n in ("cbramod", "bendr")}
    labels_out = tmp_path / "labels.parquet"
    index = build_sleep_edf_caches(
        root=tmp_path / "cache", labels_out=labels_out, record_limit=2, adapters=adapters
    )
    root = tmp_path / "cache"
    assert sorted(cache.list_encoders(root)) == ["bendr", "cbramod"]
    emb, idx = cache.read_cache("bendr", "epoch", root=root)
    assert emb.shape == (len(index), 512)
    rec, _ = cache.read_cache("cbramod", "record", pooling="mean", root=root)
    sub, _ = cache.read_cache("cbramod", "subject", pooling="max", root=root)
    assert rec.shape[0] == 2 and sub.shape[0] == 1  # SC4001 + SC4002 = one subject, two nights
    assert cache.read_manifest("cbramod", root)["source_dataset"] == "Sleep-EDF"

    labels = read_labels(labels_out)
    epoch_labels = set(available_labels_for_granularity(labels, "epoch"))
    assert {"sleep_stage", "night", "condition", "age", "sex", "study"} <= epoch_labels
    assert available_labels_for_granularity(labels, "subject") == ["age", "sex", "study"]
    # Every epoch row joins to a stage label and (broadcast) to its subject's age.
    assert broadcast_labels(labels, idx, "sleep_stage").notna().all()
    assert (broadcast_labels(labels, idx, "age") == "33").all()
