"""Roster and the frozen subject split.

The split is a *pre-registration* device: it must be computed from roster identifiers alone, before
any outcome, embedding or quality summary is inspected, and never recomputed afterwards. It is
therefore deliberately dull — a SHA-256 ordering of canonical subject ids with no inputs that could
carry information about results.

The telemetry roster is not contiguously numbered (it skips 03 and 23), so positions are taken in
the *sorted roster*, never from subject numbers.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

SPLIT_VERSION = "EEG-v1"
# Reserved for a descriptive final pilot; the remainder is discovery.
N_RESERVED = {"telemetry": 6}
EXPECTED_ROSTER_SIZE = {"telemetry": 22}


@dataclass(frozen=True)
class Split:
    cohort: str
    version: str
    reserved: tuple[str, ...]
    discovery: tuple[str, ...]
    digest: str

    def assert_discovery(self, subject_ids) -> None:
        """Guard: raise if any reserved subject appears where discovery data is expected."""
        leaked = sorted(set(subject_ids) & set(self.reserved))
        if leaked:
            raise AssertionError(f"reserved subjects present in a discovery analysis: {leaked}")


def _sort_key(cohort: str, subject_id: str) -> str:
    """SHA-256 of ``EEG-v1|cohort|subject``. Stable across machines and Python versions."""
    payload = f"{SPLIT_VERSION}|{cohort}|{subject_id}".encode()
    return hashlib.sha256(payload).hexdigest()


def make_split(subject_ids, cohort: str = "telemetry") -> Split:
    """Deterministic split of a roster. Order depends only on the subject ids themselves."""
    subjects = sorted(set(subject_ids))
    expected = EXPECTED_ROSTER_SIZE.get(cohort)
    if expected is not None and len(subjects) != expected:
        raise ValueError(
            f"{cohort} roster has {len(subjects)} subjects, expected {expected}; "
            "resolve the discrepancy before freezing a split"
        )
    if len(subjects) != len(list(subject_ids)):
        raise ValueError("duplicate subject ids in roster")

    ordered = sorted(subjects, key=lambda s: _sort_key(cohort, s))
    n = N_RESERVED[cohort]
    reserved, discovery = tuple(ordered[:n]), tuple(ordered[n:])

    # The digest commits to the whole assignment, so a later reshuffle is detectable.
    digest = hashlib.sha256(
        json.dumps(
            {"version": SPLIT_VERSION, "cohort": cohort, "ordered": ordered, "n_reserved": n},
            sort_keys=True,
        ).encode()
    ).hexdigest()
    return Split(cohort, SPLIT_VERSION, reserved, discovery, digest)


def write_split(split: Split, path: Path | str) -> Path:
    """Persist the assignment locally. Never committed — see .gitignore."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        json.dumps(
            {
                "version": split.version,
                "cohort": split.cohort,
                "reserved": list(split.reserved),
                "discovery": list(split.discovery),
                "digest": split.digest,
            },
            indent=2,
        )
    )
    return path


def read_split(path: Path | str) -> Split:
    """Load a frozen split and re-derive it from its own roster, refusing any discrepancy.

    The digest alone is not sufficient: it commits to the roster and the reserved count, both of
    which survive a subject being moved across the boundary. The stored assignment is therefore
    compared element-by-element against the recomputed one, so an edited split file cannot be used.
    """
    d = json.loads(Path(path).read_text())
    split = Split(
        d["cohort"], d["version"], tuple(d["reserved"]), tuple(d["discovery"]), d["digest"]
    )
    if split.version != SPLIT_VERSION:
        raise ValueError(
            f"split at {path} has version {split.version!r}, this code writes {SPLIT_VERSION!r}"
        )
    recomputed = make_split([*split.reserved, *split.discovery], split.cohort)
    if recomputed.digest != split.digest:
        raise ValueError(
            f"split digest mismatch for {path}: stored {split.digest[:12]}, "
            f"recomputed {recomputed.digest[:12]} — the roster has been altered"
        )
    if (recomputed.reserved, recomputed.discovery) != (split.reserved, split.discovery):
        raise ValueError(
            f"split assignment mismatch for {path}: the stored reserved/discovery sets are not "
            f"what {SPLIT_VERSION} derives from this roster — subjects have been moved"
        )
    return split
