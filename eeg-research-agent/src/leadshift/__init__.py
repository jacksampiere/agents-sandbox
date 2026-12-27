"""Paired EEG analysis. See docs/01-phase1.md."""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Lead codes used throughout. F and P index the two simultaneously recorded derivations.
LEADS = ("F", "P")
LEAD_CHANNELS = {"F": "EEG Fpz-Cz", "P": "EEG Pz-Oz"}
