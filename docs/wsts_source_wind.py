"""Test a channel that combines downwind influence from today's active fires."""

from pathlib import Path

import numpy as np
from scipy.signal import fftconvolve

from .wsts_far_ranking import run_comparison


OUT = Path("runs/wsts_source_wind")
DIRECTIONS = 8
DECAY_PIXELS = 12
RADIUS_PIXELS = 36


def directional_kernels():
    offsets = np.arange(-RADIUS_PIXELS, RADIUS_PIXELS + 1, dtype=np.float32)
    row, col = np.meshgrid(offsets, offsets, indexing="ij")
    distance = np.hypot(row, col)
    radial = np.where(distance <= RADIUS_PIXELS, np.exp(-distance / DECAY_PIXELS) / (1 + distance), 0)
    angles = np.arange(DIRECTIONS) * (2 * np.pi / DIRECTIONS)
    projection = np.cos(angles)[:, None, None] * row + np.sin(angles)[:, None, None] * col
    cosine = projection / np.maximum(distance, 1)
    return (np.maximum(cosine, 0) ** 2 * radial).astype(np.float32)


def downwind_influence(active, wind_row, wind_col, wind_valid, kernels):
    row, col = np.nonzero(active & wind_valid)
    u, v = wind_row[row, col], wind_col[row, col]
    speed = np.hypot(u, v)
    sector = np.mod(np.arctan2(v, u) * (DIRECTIONS / (2 * np.pi)), DIRECTIONS)
    lower = np.floor(sector).astype(np.intp)
    fraction = sector - lower
    sources = np.zeros((DIRECTIONS, *active.shape), dtype=np.float32)
    sources[lower % DIRECTIONS, row, col] = speed * (1 - fraction)
    sources[(lower + 1) % DIRECTIONS, row, col] = speed * fraction
    influence = np.zeros(active.shape, dtype=np.float32)
    for source, kernel in zip(sources, kernels, strict=True):
        if source.any():
            # Clip FFT rounding noise before accumulating the nonnegative contributions.
            influence += np.maximum(fftconvolve(source, kernel, mode="same"), 0)
    return np.log1p(influence)


def add_source_wind(data):
    inputs, labels, events = data
    inputs = inputs.copy()
    kernels = directional_kernels()
    for tile in inputs:
        tile[-1] = downwind_influence(tile[0] > 0, tile[6], tile[7], tile[8] > 0, kernels)
    return inputs, labels, events


if __name__ == "__main__":
    run_comparison(OUT, "source_wind", {"directions": DIRECTIONS, "decay_pixels": DECAY_PIXELS,
                                       "radius_pixels": RADIUS_PIXELS}, transform=add_source_wind)
