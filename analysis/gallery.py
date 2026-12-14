"""Illustrative validation extremes for the Phase 6A Standard U-Net, seed 42.

Use an independently supplied threshold fitted on the selection tiles.
Each panel is a full tile in its original pixel coordinates. Adjacent
tiles can overlap, so examples must not be counted as distinct incidents.
"""

from pathlib import Path

import numpy as np

from src.metrics import scores_from_counts
from .reliability import validate, write_csv


MIN_FIRE = 10
PANELS = 6
RUN = "phase4_unet_focal_fp32_seed42"


def _select(labels, scores, assess, threshold):
    """Rank by per-tile F1, breaking ties by ascending validation index."""
    ids = np.asarray(assess)
    if (ids.ndim != 1 or ids.dtype.kind not in "iu" or len(np.unique(ids)) != len(ids)
            or np.any(ids < 0) or np.any(ids >= len(labels))):
        raise ValueError("Expected unique, in-range validation indices")
    if not np.isfinite(threshold) or not 0 <= threshold <= 1:
        raise ValueError("Expected a finite threshold in [0,1]")

    eligible = []
    for index in sorted(ids.tolist()):
        y = labels[index]
        fire = int(np.count_nonzero(y == 1))
        if fire < MIN_FIRE:
            continue
        # Compare in float64 to match the team's diagnostic threshold sweep.
        alert = scores[index].astype(np.float64) >= threshold
        tp = int(np.count_nonzero(alert & (y == 1)))
        fp = int(np.count_nonzero(alert & (y == 0)))
        fn = fire - tp
        valid = int(np.count_nonzero(y != -1))
        eligible.append({
            "run_id": RUN, "tile_index": index, "threshold": float(threshold),
            "min_fire": MIN_FIRE, "assessed_tiles": len(ids), "fire_pixels": fire,
            "observed_pixels": valid, "unknown_pixels": y.size - valid,
            "tp": tp, "fp": fp, "fn": fn, "tn": valid - tp - fp - fn,
            **scores_from_counts(tp, fp, fn),
        })
    if len(eligible) < 2 * PANELS:
        raise ValueError("Fewer than 12 eligible tiles for disjoint extremes")
    # Stable sorts retain ascending tile ID in a tie, even when every F1 is zero.
    top = sorted(eligible, key=lambda r: -r["f1"])[:PANELS]
    used = {r["tile_index"] for r in top}
    bottom = sorted([r for r in eligible if r["tile_index"] not in used],
                    key=lambda r: r["f1"])[:PANELS]
    return [{"group": group, "rank": rank, "eligible_tiles": len(eligible), **row}
            for group, rows in (("best", top), ("worst", bottom))
            for rank, row in enumerate(rows, start=1)]


def _decisions(labels, scores, threshold):
    """Color codes for TN, TP, FP, FN and unknown, respectively."""
    alert = scores.astype(np.float64) >= threshold
    return np.select([labels == -1, alert & (labels == 1), alert, labels == 1],
                     [4, 1, 2, 3], default=0)


def _plot(path, rows, previous, labels, scores):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.colors import ListedColormap
    from matplotlib.patches import Rectangle

    first = rows[0]
    threshold = first["threshold"]
    ink, muted, rule = "#15324B", "#476076", "#DCE5E9"
    clear, fire, unknown = "#102538", "#FFD169", "#8B99A6"
    hit, false_alarm, miss = "#24D9BD", "#A291FF", "#FF7956"
    observed = ListedColormap([unknown, clear, fire])
    mistakes = ListedColormap([clear, hit, false_alarm, miss, unknown])
    # Each full 64×64 raster occupies 256×256 output pixels, without smoothing.
    width, height, dpi = 3072, 2160, 192
    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor="white")

    def text(x, y, value, size=10, *, bold=False, right=False):
        fig.text(x / width, 1 - y / height, value, ha="right" if right else "left",
                 color=ink if bold else muted, weight="bold" if bold else "normal", fontsize=size)

    def line(x, y, w, h, color):
        fig.add_artist(Rectangle((x / width, 1 - (y + h) / height), w / width, h / height,
                                 transform=fig.transFigure, facecolor=color, edgecolor="none"))

    text(50, 83, "Where next-day fire predictions succeed and fail", 20, bold=True)
    text(50, 145, f"NDWS validation     /     Standard U-Net     /     seed 42     /     FP16 scores"
         f"     /     threshold {threshold:.8f}     /     {first['eligible_tiles']} of "
         f"{first['assessed_tiles']} tiles eligible", 11.8)
    legend = [(50, fire, "Fire"), (200, clear, "Clear"), (365, unknown, "Unknown"),
              (615, hit, "Hit (TP)"), (820, false_alarm, "False alert (FP)"), (1110, miss, "Miss (FN)")]
    for x, color, caption in legend:
        line(x, 192, 24, 24, color)
        text(x + 39, 215, caption, 10.7)
    text(1590, 215, "Model score", 10.7)
    text(1815, 215, "0", 10.7)
    scale = fig.add_axes((1860 / width, 1 - 216 / height, 525 / width, 24 / height))
    scale.imshow(np.linspace(0, 1, 256)[None, :], aspect="auto", cmap="inferno",
                 extent=(0, 1, 0, 1), interpolation="nearest")
    scale.set_axis_off()
    text(2405, 215, "1", 10.7)
    line(50, 255, width - 100, 2, rule)
    line(width // 2, 290, 2, 1765, rule)
    for offset, end, subset in ((50, "Highest", rows[:PANELS]), (1590, "Lowest", rows[PANELS:])):
        text(offset, 331, f"{end} tile F1", 14, bold=True)
        for col, name in enumerate(("Today", "Model score", "Tomorrow", "Decisions")):
            text(offset + 272 * col, 397, name, 10.8, bold=True)
        text(offset + 1105, 397, "Tile and counts", 10.8, bold=True)
        for n, row in enumerate(subset):
            i = row["tile_index"]
            y = 426 + n * 272
            panels = [(previous[i], observed, -1, 1), (scores[i].astype(float), "inferno", 0, 1),
                      (labels[i], observed, -1, 1), (_decisions(labels[i], scores[i], threshold), mistakes, 0, 4)]
            for col, (values, cmap, lo, hi) in enumerate(panels):
                ax = fig.add_axes(((offset + col * 272) / width, 1 - (y + 256) / height,
                                   256 / width, 256 / height))
                ax.imshow(values, cmap=cmap, vmin=lo, vmax=hi, interpolation="nearest")
                ax.set_axis_off()
            text(offset + 1105, y + 42, f"#{i}   F1 {row['f1']:.3f}", 11.5, bold=True)
            for j, (caption, key) in enumerate([("Fire pixels", "fire_pixels"), ("Hits", "tp"),
                                                 ("False alerts", "fp"), ("Missed", "fn")]):
                pos = y + 99 + j * 43
                text(offset + 1105, pos, caption)
                text(offset + 1400, pos, str(row[key]), right=True)
            if n < PANELS - 1:
                line(offset + 1105, y + 263, 295, 2, rule)
    text(50, 2112, f"At least {MIN_FIRE} observed fire pixels tomorrow. Unknown targets excluded.", 10.5)
    text(1590, 2112, "Zero-based tile IDs. Overlapping tiles may depict the same fire.", 10.5)
    fig.savefig(path, dpi=dpi)
    plt.close(fig)


def make_gallery(out, previous, labels, scores, assess, threshold):
    """Write one figure with 6 highest and 6 lowest tiles, plus an audit table."""
    scores = validate(scores, labels, previous)
    rows = _select(labels, scores, assess, threshold)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    _plot(out / "gallery.png", rows, previous, labels, scores)
    write_csv(out / "gallery.csv", rows)
