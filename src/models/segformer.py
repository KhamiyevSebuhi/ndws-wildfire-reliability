"""Canonical MiT-B0 with the Hugging Face SegFormer decoder, trained from scratch."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from ..constants import N_CHANNELS


class SegFormerB0(nn.Module):
    """Normalized NDWS tensors -> one raw logit per input pixel.

    Only the input channels and binary classifier differ from canonical B0.
    No image processor, pretrained weights, internal loss, or output activation.
    """

    def __init__(self) -> None:
        super().__init__()
        config = SegformerConfig(
            num_channels=N_CHANNELS,
            num_labels=1,
            num_encoder_blocks=4,
            hidden_sizes=[32, 64, 160, 256],
            depths=[2, 2, 2, 2],
            num_attention_heads=[1, 2, 5, 8],
            sr_ratios=[8, 4, 2, 1],
            patch_sizes=[7, 3, 3, 3],
            strides=[4, 2, 2, 2],
            mlp_ratios=[4, 4, 4, 4],
            decoder_hidden_size=256,
        )
        self.model = SegformerForSemanticSegmentation(config)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.ndim != 4 or x.shape[1] != N_CHANNELS or x.shape[0] == 0:
            raise ValueError(f"Expected nonempty (B, {N_CHANNELS}, H, W) input; got {tuple(x.shape)}")
        if not x.is_floating_point():
            raise TypeError("SegFormerB0 expects normalized floating-point inputs from the NDWS DataLoader")
        # Padded stride-4 embedding needs ceil(H/4), ceil(W/4) >= 8.
        # Subsequent stride-2 stages then satisfy their unchanged reduction ratios.
        if min(x.shape[-2:]) < 29:
            raise ValueError(
                "Canonical SegFormer-B0 requires H and W >= 29 for spatial-reduction attention; "
                f"got {tuple(x.shape[-2:])}. Use full 64x64 NDWS tiles with crop_size=None."
            )
        logits = self.model(pixel_values=x, return_dict=True).logits
        if logits.shape[-2:] != x.shape[-2:]:
            logits = F.interpolate(logits, size=x.shape[-2:], mode="bilinear", align_corners=False)
        return logits
