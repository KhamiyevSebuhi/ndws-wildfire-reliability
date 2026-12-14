"""Canonical MiT-B0 with the Hugging Face SegFormer decoder, trained from scratch."""

import hashlib
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F
from transformers import SegformerConfig, SegformerForSemanticSegmentation

from ..constants import N_CHANNELS
from .resnet_unet import adapt_input_weight

MIT_B0_REVISION = "e60a9a037d1e59053ba06f2eff21344e9524176b"
MIT_B0_SHA256 = "4af8348c2a802bf76115d34797ff5ce1d9f110bb8593c22d9b66d8bd7fa227fc"
MIT_B0_CACHE = Path(".torch-cache/mit-b0") / MIT_B0_REVISION / "pytorch_model.bin"
MIT_B0_STEM = "encoder.patch_embeddings.0.proj.weight"


def load_imagenet_encoder(encoder: nn.Module, path: Path) -> None:
    """Load the pinned classifier artifact, transferring only verified encoder tensors."""
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != MIT_B0_SHA256:
            raise ValueError(f"MiT-B0 checkpoint SHA-256 mismatch: {path}")
        stream.seek(0)
        source = torch.load(stream, map_location="cpu", weights_only=True)
    expected = encoder.state_dict()
    prefix = "segformer."
    classifier = {"classifier.weight": (1000, 256), "classifier.bias": (1000,)}
    required = {prefix + name for name in expected} | classifier.keys()
    if source.keys() != required or any(source[k].shape != shape for k, shape in classifier.items()):
        raise ValueError("Unexpected tensors in the pinned MiT-B0 classification checkpoint.")

    transferred = {}
    for name, destination in expected.items():
        tensor = source[prefix + name]
        shape = (32, 3, 7, 7) if name == MIT_B0_STEM else destination.shape
        if tensor.shape != shape or tensor.dtype != destination.dtype or not torch.isfinite(tensor).all():
            raise ValueError(f"Invalid pretrained encoder tensor: {name}")
        transferred[name] = adapt_input_weight(tensor) if name == MIT_B0_STEM else tensor
    encoder.load_state_dict(transferred, strict=True)


class SegFormerB0(nn.Module):
    """Normalized NDWS tensors -> one raw logit per input pixel.

    Only the input channels and binary classifier differ from canonical B0.
    Uses the normalized NDWS input directly, with external loss and activation.
    """

    def __init__(self, *, imagenet_path: Path | None = None) -> None:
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
        if imagenet_path is not None:
            load_imagenet_encoder(self.model.segformer, imagenet_path)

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
