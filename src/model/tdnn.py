import torch
from torch import nn


class TDNN(nn.Module):
    """Residual time-delay network with dilated convolutions for character CTC."""

    def __init__(self, n_feats, n_tokens, channels=96, dilations=(1, 2, 4, 8)):
        super().__init__()
        self.input_projection = nn.Conv1d(n_feats, channels, kernel_size=1)
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(channels, channels, 3, padding=d, dilation=d, groups=channels),
                nn.Conv1d(channels, channels, 1),
                nn.ReLU(),
            )
            for d in dilations
        )
        self.classifier = nn.Conv1d(channels, n_tokens, kernel_size=1)

    def forward(self, spectrogram, spectrogram_length, **batch):
        positions = torch.arange(spectrogram.size(-1), device=spectrogram.device)
        valid = positions < spectrogram_length.to(spectrogram.device)[:, None]
        mask = valid.unsqueeze(1)
        hidden = self.input_projection(torch.log1p(spectrogram.clamp_min(0))) * mask
        for block in self.blocks:
            hidden = (hidden + block(hidden)) * mask
        logits = self.classifier(hidden).transpose(1, 2)
        return {
            "log_probs": logits.log_softmax(dim=-1),
            "log_probs_length": spectrogram_length,
        }
