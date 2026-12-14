"""LaBraM adapter — braindecode ``Labram`` with the braindecode-format Base checkpoint.

Checkpoint facts (inspected from ``weights/labram/braindecode_labram_base.pt``; they constrain the
windowing):
- ``temporal_embedding`` holds **9** trained time slots (saved by an older braindecode as
  "one slot per patch plus one" for an 8-patch model), so one forward pass can cover at most 9
  one-second patches with trained time embeddings. A 30s epoch therefore cannot be fed in a single
  pass. It is **tiled into 5 x 6s windows** (each using trained slots 0-5), run as one batched
  forward call, and the 5 window vectors are mean-pooled to one 30s vector — the project rule
  ("tile the native window + pool").
- ``position_embedding`` holds **65** rows ([CLS] + 64 channels) where braindecode 2.1 expects 129
  ([CLS] + 128 canonical channels). The 64 rows are taken to be the first 64 entries of the channel
  order; the first 64 of braindecode's ``LABRAM_CHANNEL_ORDER`` are identical to the original
  ``utils.standard_1020`` (checked against the LaBraM repo). That the braindecode file kept exactly
  those rows is inferred from its shape, not confirmed tensor-by-tensor. Rows 65+ keep their
  initialization and are never used — the adapter refuses channels that would
  need them. Sleep-EDF's FPZ (row 2) and PZ (row 64) fall inside the trained range.
- The checkpoint's ``fc_norm`` is at its initialization (weight 1, bias 0) and ``final_layer`` is a
  4-way stub head. The embedding is braindecode's default readout ``fc_norm(mean(patch tokens))``
  with ``final_layer`` replaced by identity — the original LaBraM fine-tuning readout.

Input: microvolts / 100, at 200 Hz. Verified against the original repo
(https://github.com/935963004/LaBraM, commit c431221): the README's preprocessing sets units to uV,
and every training path divides by 100 (``engine_for_pretraining.py``, ``engine_for_finetuning.py``,
``engine_for_vqnsp.py``). The readout matches ``modeling_finetune.py`` with ``use_mean_pooling``
(the fine-tuning default): ``fc_norm(mean of patch tokens)``. The repo recommends a 0.1-75 Hz
bandpass and 50 Hz notch; Sleep-EDF is 100 Hz, so nothing exists above 50 Hz, and the loader's
shared high-pass is 0.3 Hz.
"""

from __future__ import annotations

import warnings
from collections.abc import Sequence

import numpy as np
import torch
from braindecode.models import Labram
from braindecode.models.labram import LABRAM_CHANNEL_ORDER
from torch import nn

from eeg_explorer.adapters import Adapter, bipolar_anchor, resample_epochs
from eeg_explorer.registry import EncoderFacts

BATCH_SIZE = 32  # epochs per forward call (x5 windows each)
UV_DIVISOR = 100.0
TILE_S = 6  # 30s = 5 x 6s; 6 patches <= the checkpoint's 9 trained time slots
N_TRAINED_CHANNEL_ROWS = 64  # checkpoint position_embedding rows, excluding [CLS]


class LabramAdapter(Adapter):
    def __init__(self, facts: EncoderFacts):
        super().__init__(facts)
        self.sfreq = float(facts.sampling_rate_hz)
        self.tile_len = int(TILE_S * self.sfreq)
        self.n_tiles = int(facts.epoch_input_s // TILE_S)

        state = torch.load(facts.weight_path(), map_location="cpu", weights_only=True)
        with warnings.catch_warnings():
            warnings.simplefilter(
                "ignore"
            )  # non-canonical chs_info notice; ch_names given per call
            model = Labram(n_times=self.tile_len, n_chans=2, n_outputs=4, sfreq=self.sfreq)

        pos = model.position_embedding.detach().clone()
        n_rows = state["position_embedding"].shape[1]
        if n_rows != N_TRAINED_CHANNEL_ROWS + 1:
            raise ValueError(f"unexpected LaBraM position_embedding rows: {n_rows}")
        pos[:, :n_rows] = state["position_embedding"]
        state["position_embedding"] = pos
        # Not used in tokenizer mode by braindecode 2.1 (learned_patcher=False).
        state.pop("patch_embed.segment_patch.patcher.weight", None)
        state.pop("patch_embed.segment_patch.patcher.bias", None)
        model.load_state_dict(state, strict=True)
        model.final_layer = nn.Identity()
        self.model = model.eval()

    def _model_channels(self, channels: Sequence[str]) -> list[str]:
        names = [bipolar_anchor(ch) for ch in channels]
        order = [c.upper() for c in LABRAM_CHANNEL_ORDER]
        for name in names:
            if name not in order or order.index(name) >= N_TRAINED_CHANNEL_ROWS:
                raise ValueError(
                    f"channel {name!r} has no trained LaBraM position embedding in this checkpoint"
                )
        return names

    @torch.no_grad()
    def embed_epochs(
        self, raw_epochs: np.ndarray, channels: Sequence[str], sfreq: float
    ) -> np.ndarray:
        names = self._model_channels(channels)
        x = resample_epochs(raw_epochs, sfreq, self.sfreq) / UV_DIVISOR
        n, c, t = x.shape
        if t != self.n_tiles * self.tile_len:
            raise ValueError(f"LaBraM expects {self.n_tiles * self.tile_len} samples, got {t}")
        # (N, C, 5*1200) -> (N*5, C, 1200): consecutive non-overlapping 6s tiles of each epoch.
        tiles = x.reshape(n, c, self.n_tiles, self.tile_len).transpose(0, 2, 1, 3)
        tiles = np.ascontiguousarray(tiles.reshape(n * self.n_tiles, c, self.tile_len))

        out = np.empty((n, self.embedding_dim), dtype=np.float32)
        step = BATCH_SIZE * self.n_tiles
        for start in range(0, n * self.n_tiles, step):
            batch = torch.from_numpy(tiles[start : start + step])
            vecs = self.model(batch, ch_names=names).reshape(-1, self.n_tiles, self.embedding_dim)
            e0 = start // self.n_tiles
            out[e0 : e0 + len(vecs)] = vecs.mean(dim=1).numpy()
        return out
