"""Five-day temporal residual at the WSTS U-Net bottleneck."""
import torch
from torch import nn

from .unet import UNET


class ConvGRU(nn.Module):
    def __init__(self, width=16):
        super().__init__()
        self.gates = nn.Conv2d(2*width, 2*width, 3, padding=1)
        self.candidate = nn.Conv2d(2*width, width, 3, padding=1)

    def forward(self, sequence):
        h = torch.zeros_like(sequence[:, 0])
        for day in sequence.unbind(1):
            reset, update = self.gates(torch.cat((day, h), 1)).sigmoid().chunk(2, 1)
            proposal = self.candidate(torch.cat((day, reset*h), 1)).tanh()
            h = h + update*(proposal-h)
        return h


class TemporalResidualUNet(UNET):
    """Preserve the baseline spatial path and mix only fire masks in the temporal branch."""
    def __init__(self, mode="gru"):
        super().__init__(in_channels=10, features=(16, 32, 64))
        self.mode = mode
        self.daily = nn.Sequential(
            nn.Conv2d(1, 8, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(8, 16, 3, stride=2, padding=1), nn.ReLU(),
            nn.Conv2d(16, 16, 3, stride=2, padding=1), nn.ReLU(),
        )
        if mode == "gru":
            self.mix = ConvGRU()
        elif mode == "mean":
            self.mix = nn.Sequential(nn.Conv2d(16, 48, 3, padding=1), nn.ReLU(),
                                     nn.Conv2d(48, 16, 3, padding=1))
        elif mode == "concat":
            self.mix = nn.Sequential(nn.Conv2d(80, 143, 1), nn.ReLU(), nn.Conv2d(143, 16, 1))
        else:
            raise ValueError(mode)
        self.project = nn.Conv2d(16, 128, 1, bias=False)
        nn.init.zeros_(self.project.weight)

    def temporal(self, x, reverse=False):
        # Input order is today, distance, t-4 through t-1, then weather and spare.
        masks = x[:, [2, 3, 4, 5, 0]]
        seq = self.daily(masks.flatten(0, 1).unsqueeze(1)).unflatten(0, (len(x), 5))
        if reverse:
            seq = seq.flip(1)
        if self.mode == "mean":
            seq = seq.mean(1)
        elif self.mode == "concat":
            seq = seq.flatten(1, 2)
        return self.mix(seq)

    def forward(self, x, *, reverse=False):
        if x.shape[-1] % 8 or x.shape[-2] % 8:
            raise ValueError("WSTS dimensions must be divisible by eight.")
        residual = self.project(self.temporal(x, reverse))
        skips = []
        for block in self.downs:
            skips.append(block(x))
            x = self.pool(skips[-1])
        x = self.bottleneck(x) + residual
        for i, skip in enumerate(reversed(skips)):
            x = self.ups[2*i](x)
            x = self.ups[2*i+1](torch.cat((skip, x), 1))
        return self.final_conv(x)
