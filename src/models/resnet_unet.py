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


class Stride16Refinement(nn.Module):
    """Add global token mixing and local spatial features to the stride-16 skip."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Linear(256, 64)
        self.position = nn.Parameter(torch.empty(1, 16, 64))
        nn.init.normal_(self.position, std=.02)
        self.attention_norm = nn.LayerNorm(64)
        self.attention = nn.MultiheadAttention(64, 4, batch_first=True)
        self.ffn_norm = nn.LayerNorm(64)
        self.ffn = nn.Sequential(nn.Linear(64, 128), nn.GELU(), nn.Linear(128, 64))
        self.global_output = nn.Linear(64, 256)
        self.local = nn.Sequential(nn.Conv2d(256, 256, 3, padding=1, groups=256),
                                   nn.GELU(), nn.Conv2d(256, 256, 1))

    def forward(self, feature):
        if feature.shape[1:] != (256, 4, 4):
            raise ValueError("Hybrid refinement requires a 256-channel 4x4 feature map.")
        tokens = self.embedding(feature.flatten(2).transpose(1, 2))
        query = self.attention_norm(tokens + self.position)
        tokens = tokens + self.attention(query, query, query, need_weights=False)[0]
        tokens = tokens + self.ffn(self.ffn_norm(tokens))
        global_features = self.global_output(tokens).transpose(1, 2).reshape_as(feature)
        return feature + .1 * (global_features + self.local(feature))


class ResNetUNet(nn.Module):
    """One architecture; weights and early-stage freezing are independent policies.

    freeze_early freezes layer1/layer2, including their BatchNorm statistics.
    The adapted stem remains trainable to accommodate the physical input domain.
    Reconstruct the same policy when loading state_dict checkpoints.
    """

    def __init__(self, weights: ResNet18_Weights | None = None, freeze_early: bool = False, *,
                 hybrid: bool = False):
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
        # Construct the added block only after all shared parameters have been initialized.
        self.skip_refinement = Stride16Refinement() if hybrid else nn.Identity()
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
        for block, skip in zip(self.decoder, (self.skip_refinement(c), b, a, stem)):
            z = block(z, skip)
        return F.interpolate(self.head(z), size=x.shape[-2:], mode="bilinear", align_corners=False)
