"""Minimal BENDR architecture needed to load original encoder/contextualizer checkpoints.

This file intentionally avoids dn3. It keeps the module names needed by the original
BENDR state_dicts while omitting training (masking, layer drop, freezing) and dataset code.
Inference only: call ``.eval()`` before ``forward``.
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Iterable

import torch
from torch import nn


def _load_state(module: nn.Module, filename: str | Path, strict: bool = True) -> None:
    state_dict = torch.load(filename, map_location="cpu", weights_only=True)
    module.load_state_dict(state_dict, strict=strict)


class Permute(nn.Module):
    """Small local replacement for dn3.trainable.layers.Permute."""

    def __init__(self, dims: Iterable[int]) -> None:
        super().__init__()
        self.dims = tuple(dims)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x.permute(*self.dims)


class ConvEncoderBENDR(nn.Module):
    """BENDR convolutional encoder compatible with original encoder.pt checkpoints."""

    def __init__(
        self,
        in_features: int,
        encoder_h: int = 256,
        enc_width: tuple[int, ...] = (3, 2, 2, 2, 2, 2),
        dropout: float = 0.0,
        projection_head: bool = False,
        enc_downsample: tuple[int, ...] = (3, 2, 2, 2, 2, 2),
    ) -> None:
        super().__init__()

        if len(enc_width) != len(enc_downsample):
            raise ValueError("enc_width and enc_downsample must have the same length")

        # Original implementation forces odd convolution widths.
        widths = tuple(width if width % 2 else width + 1 for width in enc_width)

        self.encoder = nn.Sequential()
        current_features = in_features

        for idx, (width, downsample) in enumerate(zip(widths, enc_downsample)):
            self.encoder.add_module(
                f"Encoder_{idx}",
                nn.Sequential(
                    nn.Conv1d(
                        current_features,
                        encoder_h,
                        width,
                        stride=downsample,
                        padding=width // 2,
                    ),
                    nn.Dropout2d(dropout),
                    nn.GroupNorm(encoder_h // 2, encoder_h),
                    nn.GELU(),
                ),
            )
            current_features = encoder_h

        if projection_head:
            self.encoder.add_module(
                "projection-1",
                nn.Sequential(
                    nn.Conv1d(current_features, current_features, 1),
                    nn.Dropout2d(dropout * 2),
                    nn.GroupNorm(current_features // 2, current_features),
                    nn.GELU(),
                ),
            )

    def load(self, filename: str | Path, strict: bool = True) -> None:
        _load_state(self, filename, strict)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input: (batch, channels, time)
        # Output: (batch, encoder_h, encoded_time)
        return self.encoder(x)


class _Hax(nn.Module):
    """Identity layer used where the original BENDR code removes transformer norms."""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x


class BENDRContextualizer(nn.Module):
    """BENDR transformer contextualizer compatible with original contextualizer.pt."""

    def __init__(
        self,
        in_features: int,
        hidden_feedforward: int = 3076,
        heads: int = 8,
        layers: int = 8,
        dropout: float = 0.15,
        activation: str = "gelu",
        position_encoder: int = 25,
        start_token: float | None = -5,
    ) -> None:
        super().__init__()

        self._transformer_dim = in_features * 3
        self.start_token = start_token

        encoder_layer = nn.TransformerEncoderLayer(
            d_model=self._transformer_dim,
            nhead=heads,
            dim_feedforward=hidden_feedforward,
            dropout=dropout,
            activation=activation,
        )
        encoder_layer.norm1 = _Hax()
        encoder_layer.norm2 = _Hax()

        self.norm = nn.LayerNorm(self._transformer_dim)
        self.transformer_layers = nn.ModuleList(
            [copy.deepcopy(encoder_layer) for _ in range(layers)]
        )

        # Unused at inference, but a key in the checkpoint's state_dict.
        self.mask_replacement = nn.Parameter(
            torch.normal(0, in_features**-0.5, size=(in_features,)),
            requires_grad=True,
        )

        self.position_encoder = position_encoder > 0
        if self.position_encoder:
            conv = nn.Conv1d(
                in_features,
                in_features,
                position_encoder,
                padding=position_encoder // 2,
                groups=16,
            )
            nn.init.normal_(conv.weight, mean=0, std=2 / self._transformer_dim)
            nn.init.constant_(conv.bias, 0)
            conv = nn.utils.weight_norm(conv, dim=2)
            self.relative_position = nn.Sequential(conv, nn.GELU())

        self.input_conditioning = nn.Sequential(
            Permute([0, 2, 1]),
            nn.LayerNorm(in_features),
            nn.Dropout(dropout),
            Permute([0, 2, 1]),
            nn.Conv1d(in_features, self._transformer_dim, 1),
            Permute([2, 0, 1]),
        )

        self.output_layer = nn.Conv1d(self._transformer_dim, in_features, 1)
        self.apply(self._init_bert_params)

    def _init_bert_params(self, module: nn.Module) -> None:
        if isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight.data)
            if module.bias is not None:
                module.bias.data.zero_()
            module.weight.data = 0.67 * len(self.transformer_layers) ** (-0.25) * module.weight.data

    def load(self, filename: str | Path, strict: bool = True) -> None:
        _load_state(self, filename, strict)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # Input: (batch, in_features, encoded_time)
        # Output: (batch, in_features, encoded_time + 1) when start_token is enabled.
        # Inference only (call eval()); training-time masking is intentionally omitted.
        if self.position_encoder:
            x = x + self.relative_position(x)

        x = self.input_conditioning(x)  # (encoded_time, batch, transformer_dim)

        if self.start_token is not None:
            start = torch.full(
                (1, x.shape[1], x.shape[2]),
                float(self.start_token),
                dtype=x.dtype,
                device=x.device,
            )
            x = torch.cat([start, x], dim=0)

        for layer in self.transformer_layers:
            x = layer(x)

        return self.output_layer(x.permute(1, 2, 0))
