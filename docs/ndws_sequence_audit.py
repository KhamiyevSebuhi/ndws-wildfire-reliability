"""Look for candidate links in NDWS train/val. These are not verified temporal sequences."""

from collections import defaultdict
from hashlib import blake2b

import numpy as np

from src.constants import INPUT_CHANNELS, PREV_FIRE_IDX
from src.data import load_split


def audit(split):
    x, labels = load_split(split)
    groups = defaultdict(list)
    static_channels = [INPUT_CHANNELS.index(name) for name in ("elevation", "population")]
    for index, tile in enumerate(x):
        signature = blake2b(tile[static_channels].tobytes(), digest_size=16).digest()
        groups[signature].append(index)

    repeated = [indices for indices in groups.values() if len(indices) > 1]
    single = multiple = 0
    predecessors = defaultdict(list)
    for indices in repeated:
        previous_masks = defaultdict(list)
        for index in indices:
            previous_masks[x[index, PREV_FIRE_IDX].astype(np.int8).tobytes()].append(index)
        for index in indices:
            tomorrow = labels[index].astype(np.int8).tobytes()
            candidates = [other for other in previous_masks[tomorrow] if other != index]
            single += len(candidates) == 1
            multiple += len(candidates) > 1
            for other in candidates:
                predecessors[other].append(index)

    print(f"{split}: {len(labels):,} tiles, {len(repeated):,} repeated raster groups, "
          f"{sum(map(len, repeated)):,} tiles in those groups")
    print(f"  {single:,} tiles with exactly one forward mask match, "
          f"{multiple:,} with multiple forward matches, "
          f"{sum(len(matches) > 1 for matches in predecessors.values()):,} with multiple reverse matches")


if __name__ == "__main__":
    for split in ("train", "val"):
        audit(split)
