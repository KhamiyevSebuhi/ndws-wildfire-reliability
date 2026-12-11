"""Run from the repo root: python docs/ndws_spatial_audit.py (CPU, train/val only)."""
from pathlib import Path
import sys

import numpy as np
from scipy.ndimage import distance_transform_edt


ROOT = Path(__file__).resolve().parents[1] / "data" / "processed"
row, col = np.indices((64, 64))
radius = np.hypot(row - 31.5, col - 31.5).astype(int) // 2
distance_edges = [1, 1.42, 2, 3, 5, 8, 12, 16, 24, 32, 48]
count_edges = [1, 3, 8, 16, 32, 64, 128, 256]


def local_fire_count(fire, radius_px):
    padded = np.pad(fire, radius_px)
    integral = np.pad(padded.cumsum(0).cumsum(1), ((1, 0), (1, 0)))
    width = 2 * radius_px + 1
    return integral[width:, width:] - integral[:-width, width:] - integral[width:, :-width] + integral[:-width, :-width]


def summarize(split):
    inputs = np.load(ROOT / f"{split}_x.npy", mmap_mode="r")
    labels = np.load(ROOT / f"{split}_y.npy", mmap_mode="r")
    counts = {}
    center = (row >= 16) & (row < 48) & (col >= 16) & (col < 48)
    zones = np.zeros((2, 2), dtype=int)
    eligible_map = np.zeros(center.shape, dtype=int)
    positive_map = np.zeros_like(eligible_map)
    for tile, target in zip(inputs, labels):
        today = tile[11]
        target = target.reshape(today.shape)
        valid = (today == 0) & (target != -1)
        fire = today == 1
        distance = distance_transform_edt(~fire) if fire.any() else np.full(fire.shape, np.inf)
        d = np.searchsorted(distance_edges, distance)
        size = np.searchsorted(count_edges, fire.sum())
        joint = d * 9 + size
        density = np.searchsorted([0, 1, 4, 12, 32, 80], local_fire_count(fire, 8))
        keys = {"radius": radius, "row+col": row * 64 + col, "distance": d, "distance+size": joint,
                "distance+size+local_count": joint * 7 + density,
                "distance+radius": d * 24 + radius,
                "distance+size+radius": joint * 24 + radius}
        positive = valid & (target == 1)
        eligible_map += valid
        positive_map += positive
        for i, mask in enumerate((center, ~center)):
            zones[i] += [(mask & valid).sum(), (mask & positive).sum()]
        for name, key in keys.items():
            if name not in counts:
                counts[name] = np.zeros((3, 4096), dtype=np.int64)
            for acc, mask in zip(counts[name], (valid, positive, positive & (distance > 5))):
                local = np.bincount(key[mask])
                acc[:len(local)] += local
    print(split, "central32, outer: eligible, positives", zones.tolist(), flush=True)
    print("central 2x2 eligible and positives", eligible_map[31:33, 31:33].tolist(),
          positive_map[31:33, 31:33].tolist(), flush=True)
    return counts


def evaluate(training, validation):
    n, p, _ = training
    scores = (p + 20 * p.sum() / n.sum()) / (n + 20)
    # Merge identical scores so AP equals non-interpolated, pixel-level average precision.
    _, group = np.unique(-scores, return_inverse=True)
    total, positive, far = [np.bincount(group, weights=a) for a in validation]
    used = total > 0
    total, positive, far = (a[used] for a in (total, positive, far))
    cum = total.cumsum()
    ap = np.sum(positive * positive.cumsum() / cum) / positive.sum()
    budget = int(total.sum() * 0.01)
    fraction = np.clip((budget - cum + total) / total, 0, 1)
    print(f"AP {ap:.5f}, top1% expected hits {fraction @ positive:.1f}, far {fraction @ far:.1f}")


if __name__ == "__main__":
    train = summarize("train")
    val = summarize("val")
    for key in train:
        print(key, end=" ")
        evaluate(train[key], val[key])
    if "--plot" in sys.argv:
        from matplotlib import pyplot as plt
        from matplotlib.colors import LogNorm
        from matplotlib.ticker import FuncFormatter
        from matplotlib.patches import Rectangle

        fig, axes = plt.subplots(1, 2, figsize=(9, 4.3), layout="constrained")
        for ax, sample, title in zip(axes, (train, val), ("Train · 14 979 xəritə", "Validasiya · 1 877 xəritə")):
            n, p, _ = sample["row+col"]
            rate = (100 * p / n).reshape(64, 64)
            im = ax.imshow(np.maximum(rate, 0.1), cmap="inferno",
                           norm=LogNorm(vmin=0.1, vmax=100), interpolation="nearest")
            ax.add_patch(Rectangle((15.5, 15.5), 32, 32, fill=False, lw=1, ls="--", ec="white"))
            ax.set(title=title, xlabel="Sütun", ylabel="Sətir")
        cb = fig.colorbar(im, ax=axes, ticks=[0.1, 1, 10, 100], format=FuncFormatter(lambda v, _: f"{v:g}%"))
        cb.set_label("Yeni yanğın tezliyi (0,1%-dən aşağı dəyərlər eyni rəngdədir)")
        fig.suptitle("Sabah yeni yanğın müşahidəsinin xəritədə mövqeyə görə tezliyi")
        fig.savefig(Path(__file__).with_name("ndws_center_prior.png"), dpi=180)
