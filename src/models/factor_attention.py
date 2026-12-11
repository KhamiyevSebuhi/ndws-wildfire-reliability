"""Fuse separate environmental factors using the observed fire as the query."""

import math

import torch
from torch import nn
import torch.nn.functional as F

from src.constants import N_CHANNELS, PREV_FIRE_IDX
from .unet import UNET


class FactorFusionUNet(nn.Module):
    """Compare raw concatenation, a matched learned fusion, and fire-query attention."""

    MODES = ("fire_only", "concat", "matched_concat", "attention")

    def __init__(self, mode, features=(16, 32, 64), embedding=4):
        super().__init__()
        if mode not in self.MODES:
            raise ValueError(f"Unknown factor fusion mode: {mode}.")
        self.mode = mode
        self.embedding = embedding
        self.factors = N_CHANNELS - 1
        self.unet = UNET(in_channels=N_CHANNELS + embedding, features=features)
        if mode in ("matched_concat", "attention"):
            self.encode_factors = nn.Conv2d(self.factors, self.factors * 2 * embedding, 3,
                                            padding=1, groups=self.factors)
            self.fire_query = nn.Conv2d(1, embedding, 3, padding=1)
            nn.init.zeros_(self.fire_query.weight)
            nn.init.zeros_(self.fire_query.bias)
            self.project = nn.Conv2d(self.factors * embedding, embedding, 1)

    def forward(self, x):
        return self.unet(self.fused_inputs(x))

    def fused_inputs(self, x):
        fire = x[:, PREV_FIRE_IDX:PREV_FIRE_IDX + 1]
        batch, _, height, width = fire.shape
        context = x.new_zeros((batch, self.embedding, height, width))
        if self.mode == "fire_only":
            x = torch.cat((x[:, :PREV_FIRE_IDX] * 0, fire, x[:, PREV_FIRE_IDX + 1:] * 0), dim=1)
        elif self.mode in ("matched_concat", "attention"):
            factors = torch.cat((x[:, :PREV_FIRE_IDX], x[:, PREV_FIRE_IDX + 1:]), dim=1)
            encoded = self.encode_factors(F.avg_pool2d(factors, 2))
            keys, values = encoded.reshape(batch, self.factors, 2, self.embedding, *encoded.shape[-2:]).unbind(2)
            if self.mode == "attention":
                query = self.fire_query(F.max_pool2d(fire, 2)).unsqueeze(1)
                logits = (keys * query).sum(dim=2, dtype=torch.float32) / math.sqrt(self.embedding)
                weights = logits.softmax(dim=1).to(values.dtype) * self.factors
                values = values * weights.unsqueeze(2)
            context = self.project(values.flatten(1, 2))
            context = F.interpolate(context, size=(height, width), mode="bilinear", align_corners=False)
        return torch.cat((x, context), dim=1)
