"""ResNet18 encoder and compact bilinear U-Net decoder for normalized NDWS."""

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import ResNet18_Weights, resnet18

from ..constants import N_CHANNELS


def adapt_input_weight(weight: torch.Tensor) -> torch.Tensor:
    """Replicate the RGB mean with 3/C scaling; no physical channel is treated as RGB."""
    if weight.ndim != 4 or weight.shape[1] != 3:
        raise ValueError("Expected RGB convolution weights (out, 3, H, W)")
    return weight.mean(1, keepdim=True).repeat(1, N_CHANNELS, 1, 1) * (3 / N_CHANNELS)


class DecoderBlock(nn.Module):
    def __init__(self, incoming: int, outgoing: int):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv2d(incoming, outgoing, 3, padding=1, bias=False),
            nn.BatchNorm2d(outgoing), nn.ReLU(inplace=True),
            nn.Conv2d(outgoing, outgoing, 3, padding=1, bias=False),
            nn.BatchNorm2d(outgoing), nn.ReLU(inplace=True),
        )

    def forward(self, x, skip):
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.layers(torch.cat((x, skip), dim=1))


class ResNetUNet(nn.Module):
    """One architecture; weights and early-stage freezing are independent policies.

    freeze_early freezes layer1/layer2, including their BatchNorm statistics.
    The adapted stem remains trainable to accommodate the physical input domain.
    Reconstruct the same policy when loading state_dict checkpoints.
    """

    def __init__(self, weights: ResNet18_Weights | None = None, freeze_early: bool = False):
        super().__init__()
        self.encoder = resnet18(weights=weights)
        original = self.encoder.conv1
        self.encoder.conv1 = nn.Conv2d(N_CHANNELS, 64, 7, stride=2, padding=3, bias=False)
        # Consume the same random draws in all variants before initializing the decoder.
        nn.init.kaiming_normal_(self.encoder.conv1.weight, mode="fan_out", nonlinearity="relu")
        if weights is not None:
            with torch.no_grad():
                self.encoder.conv1.weight.copy_(adapt_input_weight(original.weight))
        self.encoder.fc = nn.Identity()
        self.decoder = nn.ModuleList([DecoderBlock(512 + 256, 128), DecoderBlock(128 + 128, 64),
                                      DecoderBlock(64 + 64, 32), DecoderBlock(32 + 64, 32)])
        self.head = nn.Conv2d(32, 1, 1)
        self.frozen_names = ("layer1", "layer2") if freeze_early else ()
        for name in self.frozen_names:
            getattr(self.encoder, name).requires_grad_(False)
        self.train()

    def train(self, mode: bool = True):
        super().train(mode)
        for name in self.frozen_names:
            getattr(self.encoder, name).eval()
        return self

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != N_CHANNELS or x.shape[0] < 1 or min(x.shape[-2:]) < 32:
            raise ValueError(f"Expected nonempty (B,{N_CHANNELS},H,W) with H,W >=32")
        if not x.is_floating_point():
            raise TypeError("Expected normalized floating-point NDWS input")
        if self.training and x.shape[0] == 1 and max(x.shape[-2:]) <= 32:
            raise ValueError("Training 32x32 with batch size 1 gives a 1x1 BatchNorm map; use B>=2 or eval()")
        e = self.encoder
        stem = e.relu(e.bn1(e.conv1(x)))
        a = e.layer1(e.maxpool(stem))
        b = e.layer2(a)
        c = e.layer3(b)
        z = e.layer4(c)
        for block, skip in zip(self.decoder, (c, b, a, stem)):
            z = block(z, skip)
        return F.interpolate(self.head(z), size=x.shape[-2:], mode="bilinear", align_corners=False)
