"""Find translated matches covering at least half a tile, using only raw inputs."""

from collections import defaultdict
import numpy as np

from src.constants import INPUT_CHANNELS, TMMX_IDX


def _keys(x, rows, cols):
    # Screening only. Exact equality across the entire intersection is mandatory.
    def bits(channel):
        # Normalize signed zero to match the numerical comparison below.
        return (x[:, channel, rows, cols] + np.float32(0)).view(np.uint32)

    a = bits(INPUT_CHANNELS.index("elevation"))
    b = bits(TMMX_IDX)
    c = bits(INPUT_CHANNELS.index("NDVI"))
    d = bits(INPUT_CHANNELS.index("population"))
    return ((a.astype(np.uint64) << 32) | b) ^ (c.astype(np.uint64) * 2654435761 + d)


def _slices(n, offset):
    return slice(max(-offset, 0), min(n-offset, n)), slice(max(offset, 0), min(n+offset, n))


def translated_pairs(x, other=None):
    """Yield (tile, matched tile, row shift, column shift, pixels) once per pair.

    A half-area intersection spans at least half the rows AND half the columns.
    An anchor in each quadrant guarantees a candidate for every such shift.
    Same materialized NDWS float32 values are required in all channels.
    """
    n = x.shape[-1]
    if n % 4 or x.shape[2:] != (n, n) or x.dtype != np.float32:
        raise ValueError("Expected square float32 tiles with side divisible by four")
    within = other is None
    other = x if within else other
    if x.shape[1:] != other.shape[1:] or x.dtype != other.dtype:
        raise ValueError("Incompatible tiles")
    anchors = defaultdict(list)
    for r in (n//4, 3*n//4):
        for c in (n//4, 3*n//4):
            for i, key in enumerate(_keys(x, r, c)):
                anchors[int(key)].append((i, r, c))
    codes = np.array(list(anchors), dtype=np.uint64)
    for start in range(0, len(other), 128):
        keys = _keys(other[start:start+128], slice(None), slice(None))
        seen, found = set(), set()
        for k, u, v in zip(*np.nonzero(np.isin(keys, codes))):
            j = start + int(k)
            for i, r, c in anchors[int(keys[k, u, v])]:
                if (within and i >= j) or (i, j) in found:
                    continue
                dy, dx = int(u)-r, int(v)-c
                pixels = (n-abs(dy)) * (n-abs(dx))
                if pixels*2 < n*n or (i, j, dy, dx) in seen:
                    continue
                seen.add((i, j, dy, dx))
                yr, ys = _slices(n, dy)
                xr, xs = _slices(n, dx)
                if np.array_equal(x[i, :, yr, xr], other[j, :, ys, xs]):
                    found.add((i, j))
                    yield i, j, dy, dx, pixels


def separate(x, fit, assess):
    """Keep assessment tiles fixed and drop their connected components from fit."""
    return separate_pairs(len(x), fit, assess, list(translated_pairs(x)))


def separate_pairs(n_tiles, fit, assess, edges):
    """Apply the same component screen to raw or precomputed input matches."""
    fit, assess = np.asarray(fit), np.asarray(assess)
    if (not len(assess) or not np.array_equal(np.sort(np.r_[fit, assess]), np.arange(n_tiles))):
        raise ValueError("Expected an exhaustive disjoint partition")
    parent = list(range(n_tiles))

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i, j, *_ in edges:
        parent[root(j)] = root(i)
    groups = np.array([root(i) for i in range(n_tiles)])
    held = groups[assess]
    cleaned = fit[~np.isin(groups[fit], held)]
    if not len(cleaned):
        raise ValueError("No unlinked fit tiles")
    left = set(fit)
    cross = [(i, j) if i in left else (j, i) for i, j, *_ in edges if (i in left) != (j in left)]
    report = dict(area_min=0.5, pairs=len(edges), components=len(set(groups)),
                  fit_initial=len(fit), assessment=len(assess), fit_retained=len(cleaned),
                  assessment_components=len(set(held)), cross_pairs=len(cross),
                  fit_direct_matches=len({i for i, _ in cross}),
                  assessment_direct_matches=len({j for _, j in cross}),
                  assessment_linked_tiles=int(np.isin(held, groups[fit]).sum()),
                  assessment_linked_components=len(set(held) & set(groups[fit])))
    return cleaned, groups, report


def grouped_folds(initial, assess, groups, seed, folds=5):
    """Partition assessment components. Exclude each fold's relatives from fit."""
    held = groups[assess]
    order = np.random.default_rng(seed).permutation(np.unique(held))
    if not 2 <= folds <= len(order):
        raise ValueError("Not enough assessment groups")
    for chosen in np.array_split(order, folds):
        train = initial[~np.isin(groups[initial], chosen)]
        if not len(train):
            raise ValueError("No unlinked fit tiles for this fold")
        yield train, np.isin(held, chosen)


def matched_windows(x, assess, components):
    """Choose one pair per component, using only input geometry.

    Maximize locations changing between central and outer zones. Exclude a
    one-pixel rim in both views to preserve the logistic control's 3x3 context.
    Break ties by the first pair in the deterministic scan.
    """
    return windows_from_pairs(x.shape[-1], assess, components, translated_pairs(x))


def windows_from_pairs(n, assess, components, edges):
    center = np.zeros((n, n), bool)
    center[n // 4:3 * n // 4, n // 4:3 * n // 4] = True
    interior = np.zeros_like(center)
    interior[1:-1, 1:-1] = True
    held = set(assess)
    cases = {}
    for i, j, dy, dx, _ in edges:
        if i not in held or j not in held:
            continue
        yr, ys = _slices(n, dy)
        xr, xs = _slices(n, dx)
        changed = ((center[yr, xr] != center[ys, xs])
                   & interior[yr, xr] & interior[ys, xs])
        group = components[i]
        if changed.any() and (group not in cases or changed.sum() > cases[group][2].sum()):
            cases[group] = ((i, yr, xr), (j, ys, xs), changed, center[yr, xr])
    return list(cases.values())


def matched_counts(cases, previous, target, scores, threshold):
    """Pair identical observed targets with a clear prior in both views."""
    rows = []
    for left, right, changed, center in cases:
        if not np.array_equal(target[left], target[right]):
            raise ValueError("Aligned labels differ, inspect the input pairing")
        keep = changed & (previous[left] == 0) & (previous[right] == 0) & (target[left] != -1)
        fire = target[left][keep] == 1
        a = scores[left][keep].astype(float) >= threshold
        b = scores[right][keep].astype(float) >= threshold
        inner = np.where(center[keep], a, b)
        outer = np.where(center[keep], b, a)
        rows.append([len(fire), fire.sum(), (fire & inner).sum(), (fire & outer).sum(),
                     (~fire & inner).sum(), (~fire & outer).sum()])
    return np.array(rows, dtype=np.int64)
