"""Encoder registry invariants and the pretraining-overlap guardrail."""

import pytest

from eeg_explorer import REPO_ROOT
from eeg_explorer.registry import EncoderFacts, load_registry, pretraining_overlap


@pytest.fixture(scope="module")
def registry() -> dict[str, EncoderFacts]:
    return load_registry()


def test_three_encoders_present(registry):
    assert set(registry) == {"cbramod", "bendr", "labram"}


def test_epoch_windowing_is_consistent(registry):
    for facts in registry.values():
        assert facts.epoch_input_s == 30  # the shared epoch unit
        if facts.patch_s is not None:
            assert facts.epoch_input_s % facts.patch_s == 0


def test_weight_paths_resolve_inside_weights_dir(registry):
    for facts in registry.values():
        assert facts.weights
        for role in facts.weights:
            path = facts.weight_path(role)
            assert path.is_relative_to(REPO_ROOT / "weights")
            assert path.is_file(), f"{facts.name}/{role}: download to {path} (see README)"


def test_pretraining_datasets_listed(registry):
    for facts in registry.values():
        assert facts.pretraining_datasets
        assert not pretraining_overlap("Sleep-EDF", facts.pretraining_datasets)


def test_pretraining_overlap():
    assert pretraining_overlap("TUEG", ["TUEG v1.1"])  # either direction, case-insensitive
    assert pretraining_overlap("tueg v1.2", ["TUEG"])
    assert not pretraining_overlap("Sleep-EDF", ["TUEG", "SEED series"])
    assert not pretraining_overlap("", ["TUEG"])
