"""Does a medication-associated EEG difference survive a change of electrode derivation?

Phase 01 modules. See ``docs/01_DATA_AND_FEASIBILITY.md`` for the experimental design and
``docs/RESEARCH_LOG.md`` for what has actually been run.
"""

from __future__ import annotations

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Lead codes used throughout. F and P index the two simultaneously recorded derivations.
LEADS = ("F", "P")
LEAD_CHANNELS = {"F": "EEG Fpz-Cz", "P": "EEG Pz-Oz"}
