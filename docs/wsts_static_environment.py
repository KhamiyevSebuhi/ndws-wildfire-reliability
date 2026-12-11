"""Compare terrain and annual land cover inputs with the fixed WSTS baseline."""

import argparse
from functools import partial
from pathlib import Path

import torch
from torch import nn

from .wsts_far_ranking import MODEL, run_comparison
from .wsts_static_environment_data import COVER_CLASSES, DATA, TERRAIN_CHANNELS


OUT = Path("runs/wsts_static_environment")
TERRAIN_NAMES = ("elevation", "slope", "aspect_sin", "aspect_cos", "valid")
BASE_CHANNELS = 10


def environment_model(extra=TERRAIN_CHANNELS + len(COVER_CLASSES)):
    model = MODEL()
    first = model.downs[0].conv[0]
    expanded = nn.Conv2d(first.in_channels + extra, first.out_channels, first.kernel_size,
                         stride=first.stride, padding=first.padding, bias=False)
    with torch.no_grad():
        expanded.weight.zero_()
        expanded.weight[:, :first.in_channels].copy_(first.weight)
    model.downs[0].conv[0] = expanded
    return model


def mask_other_group(data, *, retained):
    """Zero the excluded channels in the comparison's freshly loaded inputs."""
    inputs, _, _ = data
    first_cover = BASE_CHANNELS + TERRAIN_CHANNELS
    excluded = slice(first_cover, None) if retained == "terrain" else slice(BASE_CHANNELS, first_cover)
    inputs[:, excluded] = 0
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ablation", choices=("terrain", "land_cover"))
    selected = parser.parse_args().ablation
    variant = f"{selected}_only" if selected else "terrain_land_cover"
    output = OUT / variant if selected else OUT
    transform = partial(mask_other_group, retained=selected) if selected else None
    run_comparison(
        output, variant,
        {"terrain_channels": list(TERRAIN_NAMES) if selected != "land_cover" else [],
         "land_cover_classes": list(COVER_CLASSES) if selected != "terrain" else [],
         "new_channel_weights": "zero_initialization"},
        variant_model=environment_model, static_dir=DATA, transform=transform,
    )


if __name__ == "__main__":
    main()
