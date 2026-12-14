"""EEG Embedding Explorer — qualitative explorer for pretrained EEG foundation-model embeddings.

Real encoder adapters (``adapters/``), the Sleep-EDF loader, precompute, and the analysis pieces the
dashboard (``src/app.py``) uses. See the README for usage.
"""

from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]  # src/eeg_explorer/__init__.py -> project root
