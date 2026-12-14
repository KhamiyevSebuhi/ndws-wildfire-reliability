"""Initialize only the body of a torchvision ResNet18 encoder from pinned weights."""

import hashlib
from pathlib import Path

import torch


IMAGENET_SHA256 = "f37072fd47e89c5e827621c5baffa7500819f7896bbacec160b1a16c560e07ec"
SENTINEL_REVISION = "5b8cddc9a14f3844350b7f40b85bcd32aed75918"
SENTINEL_SHA256 = "59bfdff99c7af41adfa2557e684ec59aec79f4cf6bb1a2e9714b802f08e2222e"
SENTINEL_FILENAME = "resnet18_sentinel2_all_moco-59bfdff9.pth"
BODY_SOURCES = {
    "resnet18_unet_imagenet_body": "imagenet1k_v1_body",
    "resnet18_unet_sentinel2_body": "ssl4eo_s12_sentinel2_l1c_moco_body",
}


def checkpoint_spec(model_name):
    if BODY_SOURCES[model_name] == "imagenet1k_v1_body":
        return Path(torch.hub.get_dir(), "checkpoints/resnet18-f37072fd.pth"), IMAGENET_SHA256
    return Path(".torch-cache/ssl4eo-r18", SENTINEL_REVISION, SENTINEL_FILENAME), SENTINEL_SHA256


def verified_weights(path, expected_sha256):
    with path.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != expected_sha256:
            raise ValueError(f"ResNet18 source checkpoint SHA-256 mismatch: {path}")
        stream.seek(0)
        return torch.load(stream, map_location="cpu", weights_only=True)


def load_encoder_body(encoder, weights, *, model_name):
    """Keep the fresh stem and explicitly handle the legacy ImageNet BN counters."""
    imagenet = BODY_SOURCES[model_name] == "imagenet1k_v1_body"
    destination = encoder.state_dict()
    stem = "conv1.weight"
    body = set(destination) - {stem}
    counters = {name for name in body if name.endswith(".num_batches_tracked")}
    missing = counters if imagenet else set()
    discarded = {stem: (64, 3 if imagenet else 13, 7, 7)}
    if imagenet:
        discarded.update({"fc.weight": (1000, 512), "fc.bias": (1000,)})
    transfer = body - missing
    required = transfer | discarded.keys()
    if not isinstance(weights, dict) or weights.keys() != required:
        raise ValueError("Unexpected key set in the pinned ResNet18 source.")
    for name, tensor in weights.items():
        shape, dtype = (discarded[name], torch.float32) if name in discarded else (
            destination[name].shape, destination[name].dtype)
        if not isinstance(tensor, torch.Tensor) or tensor.shape != shape or tensor.dtype != dtype:
            raise ValueError(f"Unexpected shape or dtype for pretrained tensor {name}.")
        if not torch.isfinite(tensor).all():
            raise ValueError(f"Non-finite pretrained tensor {name}.")
    for name in transfer:
        destination[name] = weights[name]
    encoder.load_state_dict(destination, strict=True)
    return {"transferred": sorted(transfer), "discarded": sorted(discarded),
            "retained_fresh_encoder_state": sorted(missing | {stem})}
