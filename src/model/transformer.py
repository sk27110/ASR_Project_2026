import math

import torch
from torch import nn


class TransformerCTC(nn.Module):
    """Transformer encoder with convolutional subsampling for character CTC."""

    def __init__(self, n_feats, n_tokens, width=128, heads=4, layers=3):
        super().__init__()
        self.subsample = nn.Conv1d(n_feats, width, kernel_size=3, stride=2, padding=1)
        self.register_buffer(
            "frequencies",
            torch.exp(torch.arange(0, width, 2) * (-math.log(10000) / width)),
        )
        layer = nn.TransformerEncoderLayer(
            width, heads, dim_feedforward=4 * width, batch_first=True, norm_first=True
        )
        self.encoder = nn.TransformerEncoder(
            layer, layers, norm=nn.LayerNorm(width), enable_nested_tensor=False
        )
        self.classifier = nn.Linear(width, n_tokens)

    def forward(self, spectrogram, spectrogram_length, **batch):
        positions = torch.arange(spectrogram.size(-1), device=spectrogram.device)
        input_mask = positions >= spectrogram_length.to(spectrogram.device)[:, None]
        features = torch.log1p(spectrogram.clamp_min(0)).masked_fill(input_mask[:, None], 0)
        hidden = self.subsample(features).transpose(1, 2)

        lengths = (spectrogram_length + 1) // 2
        positions = positions[: hidden.size(1)]
        padding = positions >= lengths.to(hidden.device)[:, None]
        angles = positions[:, None] * self.frequencies
        encoding = torch.stack((angles.sin(), angles.cos()), dim=-1).flatten(1)
        hidden = self.encoder(
            hidden + encoding.to(hidden.dtype), src_key_padding_mask=padding
        )
        return {
            "log_probs": self.classifier(hidden).log_softmax(dim=-1),
            "log_probs_length": lengths,
        }
