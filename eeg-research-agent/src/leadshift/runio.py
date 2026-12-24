"""Run identity and provenance.

Every experiment writes ``results/<run-id>/manifest.json`` recording enough to reconstruct what
produced a number: commit and dirty state, environment, input hashes, encoder and preprocessing
versions, split digest, seeds, exclusions and timing. Reruns get fresh ids; nothing is overwritten.
"""

from __future__ import annotations

import hashlib
import json
import platform
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

from leadshift import PROJECT_ROOT

RESULTS_ROOT = PROJECT_ROOT / "results"
UNAVAILABLE = "unavailable"


def new_run_id(label: str) -> str:
    """``20261224T143000000000Z-build`` — sorts chronologically, names the step."""
    stamp = datetime.now(tz=UTC).strftime("%Y%m%dT%H%M%S%fZ")
    return f"{stamp}-{label}"


def run_dir(run_id: str) -> Path:
    d = RESULTS_ROOT / run_id
    d.mkdir(parents=True, exist_ok=True)
    return d


def _git(*args: str) -> str:
    try:
        return subprocess.run(
            ["git", *args],
            cwd=PROJECT_ROOT,
            capture_output=True,
            text=True,
            check=True,
        ).stdout
    except (subprocess.CalledProcessError, FileNotFoundError):
        return UNAVAILABLE


def _git_line(*args: str) -> str:
    """Single-line git output, trimmed. Safe for values that cannot begin with whitespace."""
    out = _git(*args)
    return out if out == UNAVAILABLE else out.strip()


def git_state() -> dict:
    """Commit and whether the tree was dirty. A dirty run is still recorded, flagged as such.

    Porcelain status lines begin with a two-character code that is often ``" M"`` — a *leading
    space*. Stripping the whole output would eat that space on the first line only and silently
    truncate the first path by one character, so trailing newlines are removed and nothing else.
    """
    status = _git("status", "--porcelain")
    known = status != UNAVAILABLE
    lines = status.rstrip("\n").splitlines() if known else []
    return {
        "commit": _git_line("rev-parse", "HEAD"),
        "branch": _git_line("rev-parse", "--abbrev-ref", "HEAD"),
        "dirty": bool(lines) if known else None,
        # Codes occupy columns 0-1 and a separator sits at column 2; the path is everything after.
        "dirty_paths": sorted(line[3:] for line in lines if len(line) > 3),
    }


def file_sha256(path: Path | str) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


# Libraries whose version can change a number. Absent ones are reported as null rather than
# omitted, so a manifest distinguishes "not installed" from "not recorded".
TRACKED_LIBRARIES = (
    "numpy",
    "scipy",
    "pandas",
    "pyarrow",
    "torch",
    "mne",
    "braindecode",
)


def library_versions() -> dict:
    """Installed versions of the libraries a result depends on, without importing them."""
    from importlib.metadata import PackageNotFoundError, version

    out = {}
    for name in TRACKED_LIBRARIES:
        try:
            out[name] = version(name)
        except PackageNotFoundError:
            out[name] = None
    return out


def sibling_commit(sibling_root: Path | str) -> str:
    """Commit of the sibling checkout supplying the loader and encoder adapters.

    That code is imported rather than vendored, so without this a manifest cannot say which
    version of the loader or adapters produced its features.
    """
    root = Path(sibling_root)
    if not root.exists():
        return UNAVAILABLE
    try:
        return subprocess.run(
            ["git", "-C", str(root), "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return UNAVAILABLE


def environment() -> dict:
    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "machine": platform.machine(),
        "libraries": library_versions(),
    }


def write_manifest(run_id: str, manifest: dict) -> Path:
    """Write the run manifest, stamping identity and environment onto whatever the caller passed."""
    path = run_dir(run_id) / "manifest.json"
    full = {
        "run_id": run_id,
        "written_utc": datetime.now(tz=UTC).isoformat(),
        "git": git_state(),
        "environment": environment(),
        **manifest,
    }
    path.write_text(json.dumps(full, indent=2, sort_keys=True, default=str))
    return path


class Timer:
    """``with Timer() as t: ...`` then ``t.seconds``. Timings go in the manifest."""

    def __enter__(self):
        self._t0 = time.perf_counter()
        return self

    def __exit__(self, *exc):
        self.seconds = time.perf_counter() - self._t0
        return False
