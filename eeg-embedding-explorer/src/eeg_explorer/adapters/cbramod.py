"""CBraMod adapter — 30s epoch in one forward pass as 30 one-second patches per channel.

Input conventions, from the original repository (https://github.com/wjq-learning/CBraMod):
- 200 Hz; shape ``(batch, n_channels, 30, 200)`` (``models/model_for_isruc.py`` feeds sleep epochs
  exactly this way).
- Units: microvolts / 100 (``pretrain_trainer.py``: ``x / 100``; the downstream datasets likewise
  return ``data / 100``). Pretraining kept only samples with max |x| < 100 uV.
- Embeddings: ``model.proj_out = nn.Identity()`` (the repo's documented recipe) exposes the
  encoder's per-(channel, patch) features ``(batch, C, 30, 200)``.

Intra-epoch pooling: mean over channels and patches -> one 200-d vector per 30s epoch.
Channel positions are learned via a convolution over the channel axis (ACPE), so no channel-name
lookup is needed; channels are passed in the order the source provides.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import torch
from torch import nn

from eeg_explorer.adapters import Adapter, resample_epochs
from eeg_explorer.adapters.cbramod_arch import CBraMod
from eeg_explorer.registry import EncoderFacts

BATCH_SIZE = 64
UV_DIVISOR = 100.0


class CBraModAdapter(Adapter):
    def __init__(self, facts: EncoderFacts):
        super().__init__(facts)
        model = CBraMod()
        state = torch.load(facts.weight_path(), map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.proj_out = nn.Identity()
        self.model = model.eval()
        self.sfreq = float(facts.sampling_rate_hz)
        self.patch_len = int(round(facts.patch_s * self.sfreq))
        self.n_patches = int(round(facts.epoch_input_s / facts.patch_s))

    @torch.no_grad()
    def embed_epochs(
        self, raw_epochs: np.ndarray, channels: Sequence[str], sfreq: float
    ) -> np.ndarray:
        x = resample_epochs(raw_epochs, sfreq, self.sfreq) / UV_DIVISOR
        n, c, t = x.shape
        expected = self.n_patches * self.patch_len
        if t != expected:
            raise ValueError(f"CBraMod expects {expected} samples per epoch, got {t}")
        x = x.reshape(n, c, self.n_patches, self.patch_len)

        out = np.empty((n, self.embedding_dim), dtype=np.float32)
        for start in range(0, n, BATCH_SIZE):
            batch = torch.from_numpy(x[start : start + BATCH_SIZE])
            feats = self.model(batch)  # (b, C, 30, 200)
            out[start : start + BATCH_SIZE] = feats.mean(dim=(1, 2)).numpy()
        return out
