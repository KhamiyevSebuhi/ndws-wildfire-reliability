"""Fuse five VIIRS observations with masked per-pixel temporal attention."""

import math

import torch
from torch import nn

from .wsts_static_environment import BASE_CHANNELS, environment_model


DAYS = 5
FRAME_CHANNELS = 3
WIDTH = 8


class VegetationAttentionUNet(nn.Module):
    def __init__(self, include_changes=False):
        super().__init__()
        self.include_changes = include_changes
        self.unet = environment_model(extra=WIDTH + 1)
        self.query = nn.Conv2d(FRAME_CHANNELS + 2, WIDTH, kernel_size=1)
        self.key = nn.Conv2d(FRAME_CHANNELS, WIDTH, kernel_size=1)
        self.value = nn.Conv2d(FRAME_CHANNELS, WIDTH, kernel_size=1)
        self.time_bias = nn.Parameter(torch.zeros(DAYS))
        if include_changes:
            self.key = self.with_change_inputs(self.key)
            self.value = self.with_change_inputs(self.value)

    @staticmethod
    def with_change_inputs(projection):
        expanded = nn.Conv2d(2 * FRAME_CHANNELS, WIDTH, kernel_size=1)
        with torch.no_grad():
            expanded.weight.zero_()
            expanded.weight[:, :FRAME_CHANNELS].copy_(projection.weight)
            expanded.bias.copy_(projection.bias)
        return expanded

    def fuse_history(self, history, fire_context, changes=None):
        batch, days, _, height, width = history.shape
        valid = history[:, :, 2] > 0
        frames = history
        if changes is not None:
            # A difference belongs to the later day. The oldest day has no incoming difference.
            changes = torch.cat((torch.zeros_like(history[:, :1]), changes), dim=1)
            frames = torch.cat((history, changes), dim=2)
        frames = frames.flatten(0, 1)
        query = self.query(torch.cat((history[:, -1], fire_context), dim=1))
        keys = self.key(frames).reshape(batch, days, WIDTH, height, width)
        values = self.value(frames).reshape_as(keys)
        logits = (query[:, None] * keys).sum(dim=2, dtype=torch.float32) / math.sqrt(WIDTH)
        logits = logits + self.time_bias[None, :, None, None]
        weights = logits.masked_fill(~valid, torch.finfo(logits.dtype).min).softmax(dim=1) * valid
        context = (weights.to(values.dtype)[:, :, None] * values).sum(dim=1)
        return torch.cat((context, valid.any(dim=1, keepdim=True).to(context.dtype)), dim=1)

    def forward(self, inputs):
        base = inputs[:, :BASE_CHANNELS]
        end_of_history = BASE_CHANNELS + DAYS * FRAME_CHANNELS
        history = inputs[:, BASE_CHANNELS:end_of_history].unflatten(1, (DAYS, FRAME_CHANNELS))
        changes = inputs[:, end_of_history:].unflatten(1, (DAYS - 1, FRAME_CHANNELS)) if self.include_changes else None
        context = self.fuse_history(history, base[:, :2], changes)
        return self.unet(torch.cat((base, context), dim=1))
